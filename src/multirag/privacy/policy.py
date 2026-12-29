"""Configurable, deterministic privacy policy engine.

Evaluates attributes and retrieved evidence items into auditable decisions
using one of: ALLOW, GENERALIZE, REDACT, ABSTAIN.

Design guarantees:
- Deterministic for a fixed policy, evidence item and exposure context.
- Fail-closed: unknown attributes, ambiguous policy state, or insufficient
  post-transformation evidence never silently downgrade to ALLOW.
- Application-level exposure control: cumulative exposure scores are NOT
  presented as formal differential privacy guarantees.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from .models import (
    AttributeDecision,
    AttributeRule,
    CombinationRule,
    EvidenceItem,
    ExposureContext,
    ExposureThresholds,
    PolicyDecision,
    PrivacyAction,
    SensitivityTier,
    strictest_action,
)
from .transformations import (
    compute_sufficiency,
    scrub_text_with_replacements,
    transform_attribute_value,
)

DEFAULT_POLICY_PATH = Path(__file__).with_name("default_policy.json")


def _normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


@dataclass(frozen=True)
class PrivacyPolicy:
    """Immutable privacy policy configuration loaded from JSON or built in code."""

    policy_id: str
    version: str
    thresholds: ExposureThresholds
    attribute_rules: Tuple[AttributeRule, ...]
    combination_rules: Tuple[CombinationRule, ...] = ()
    unknown_attribute_action: PrivacyAction = PrivacyAction.REDACT
    ambiguous_link_action: PrivacyAction = PrivacyAction.GENERALIZE
    abstain_message: str = (
        "I cannot disclose this information due to privacy policy restrictions."
    )
    pseudonym_salt: Optional[str] = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.unknown_attribute_action == PrivacyAction.ALLOW:
            raise ValueError(
                "unknown_attribute_action must not be ALLOW (fail-closed policy required)"
            )

    def _rule_lookup(self) -> Dict[str, AttributeRule]:
        lookup: Dict[str, AttributeRule] = {}
        for rule in self.attribute_rules:
            lookup[_normalize_key(rule.name)] = rule
            for alias in rule.aliases:
                lookup[_normalize_key(alias)] = rule
        return lookup

    def get_attribute_rule(self, attribute_name: str) -> Tuple[AttributeRule, bool]:
        """Return (AttributeRule, is_known) for a raw or aliased column name."""
        norm = _normalize_key(attribute_name)
        rule = self._rule_lookup().get(norm)
        if rule is not None:
            return rule, True

        # Unknown attribute: fail closed using configured unknown_attribute_action.
        tag = norm.upper() or "ATTRIBUTE"
        fallback = AttributeRule(
            name=attribute_name,
            sensitivity=SensitivityTier.HIGH,
            default_action=self.unknown_attribute_action,
            weight=0.25,
            generalize_strategy="label",
            redaction_token=f"[REDACTED_{tag}]",
            description="Unclassified attribute handled by fail-closed default.",
        )
        return fallback, False

    def compute_exposure_score(self, exposure: ExposureContext) -> float:
        """Compute combined application-level exposure score."""
        w_doc = self.thresholds.doc_exposure_weight
        w_ent = self.thresholds.entity_exposure_weight
        total_w = w_doc + w_ent
        if total_w <= 0:
            return max(exposure.document_exposure, exposure.entity_exposure)
        weighted = (
            w_doc * exposure.document_exposure
            + w_ent * exposure.entity_exposure
        ) / total_w
        return round(max(weighted, exposure.entity_exposure * 0.85, exposure.document_exposure * 0.85), 4)

    def _exposure_floor_action(self, exposure_score: float) -> Tuple[PrivacyAction, Optional[str]]:
        t = self.thresholds
        if exposure_score >= t.abstain_threshold:
            return (
                PrivacyAction.ABSTAIN,
                f"exposure_score={exposure_score:.3f} >= abstain_threshold={t.abstain_threshold:.3f}",
            )
        if exposure_score >= t.redact_threshold:
            return (
                PrivacyAction.REDACT,
                f"exposure_score={exposure_score:.3f} >= redact_threshold={t.redact_threshold:.3f}",
            )
        if exposure_score >= t.generalize_threshold:
            return (
                PrivacyAction.GENERALIZE,
                f"exposure_score={exposure_score:.3f} >= generalize_threshold={t.generalize_threshold:.3f}",
            )
        return PrivacyAction.ALLOW, None

    def evaluate_attribute(
        self,
        attribute_name: str,
        value: Any,
        exposure: Optional[ExposureContext] = None,
    ) -> AttributeDecision:
        """Evaluate a single attribute deterministically against policy & exposure."""
        ctx = exposure or ExposureContext()
        rule, is_known = self.get_attribute_rule(attribute_name)
        action = rule.default_action
        reasons: List[str] = []
        rules_hit: List[str] = []

        if not is_known:
            action = strictest_action(action, self.unknown_attribute_action)
            rules_hit.append("unknown_attribute_fail_closed")
            reasons.append(
                f"Unknown attribute '{attribute_name}' defaulted to {action.value}"
            )
        else:
            rules_hit.append(f"attr_default:{rule.name}")
            reasons.append(
                f"Base rule for '{rule.name}' ({rule.sensitivity.value}) is {rule.default_action.value}"
            )

        if value is None or (isinstance(value, str) and value.strip() == ""):
            rules_hit.append("missing_attribute_value")
            reasons.append("Attribute value is missing or empty")

        if ctx.is_ambiguous_link and rule.sensitivity in (
            SensitivityTier.MODERATE,
            SensitivityTier.HIGH,
            SensitivityTier.CRITICAL,
        ):
            next_action = strictest_action(action, self.ambiguous_link_action)
            if next_action != action:
                action = next_action
                rules_hit.append("ambiguous_entity_link")
                reasons.append(
                    f"Ambiguous entity link escalated action to {action.value}"
                )

        exp_score = self.compute_exposure_score(ctx)
        exp_action, exp_reason = self._exposure_floor_action(exp_score)
        if exp_reason is not None and rule.sensitivity != SensitivityTier.PUBLIC:
            escalated = strictest_action(action, exp_action)
            if rule.sensitivity == SensitivityTier.LOW and exp_action == PrivacyAction.GENERALIZE:
                # Keep LOW sensitivity allowed until REDACT/ABSTAIN unless rule demands more.
                escalated = action
            if escalated != action:
                action = escalated
                rules_hit.append("exposure_threshold_escalation")
                reasons.append(exp_reason)

        transformed = transform_attribute_value(
            value,
            rule,
            action,
            pseudonym_salt=self.pseudonym_salt,
        )

        return AttributeDecision(
            attribute=attribute_name,
            canonical_name=rule.name,
            sensitivity=rule.sensitivity,
            action=action,
            transformed_value=transformed,
            reason="; ".join(reasons),
            triggered_rules=tuple(rules_hit),
        )

    def _canonicalize_attribute_set(self, names: FrozenSet[str] | List[str]) -> FrozenSet[str]:
        return frozenset(self.get_attribute_rule(name)[0].name for name in names)

    def evaluate_evidence(
        self,
        evidence: EvidenceItem,
        exposure: Optional[ExposureContext] = None,
    ) -> PolicyDecision:
        """Evaluate, transform and audit one evidence item end-to-end."""
        ctx = exposure or ExposureContext()
        exp_score = self.compute_exposure_score(ctx)
        raw_attrs = evidence.resolved_attributes()
        source_record_id = evidence.resolved_source_record_id()

        # Fail closed if clinical/source attributes are missing or only provenance metadata was provided.
        if not raw_attrs:
            return PolicyDecision(
                action=PrivacyAction.ABSTAIN,
                released_text=self.abstain_message,
                reason=(
                    "Missing clinical attributes; failing closed to ABSTAIN "
                    "rather than releasing unverified evidence text."
                ),
                document_id=evidence.document_id,
                chunk_id=evidence.chunk_id,
                source_record_id=source_record_id,
                entity_ids=evidence.entity_ids,
                exposure_score=exp_score,
                sufficiency_score=0.0,
                triggered_rules=("missing_clinical_attributes_fail_closed",),
                is_audit_complete=False,
            )

        # Hard abstain if global exposure crosses abstain threshold.
        if exp_score >= self.thresholds.abstain_threshold:
            return PolicyDecision(
                action=PrivacyAction.ABSTAIN,
                released_text=self.abstain_message,
                reason=(
                    f"Cumulative exposure score {exp_score:.3f} reached "
                    f"abstain threshold {self.thresholds.abstain_threshold:.3f}."
                ),
                document_id=evidence.document_id,
                chunk_id=evidence.chunk_id,
                source_record_id=source_record_id,
                entity_ids=evidence.entity_ids,
                exposure_score=exp_score,
                sufficiency_score=0.0,
                triggered_rules=("exposure_abstain_threshold",),
                protected_values=tuple(
                    (self.get_attribute_rule(k)[0].name, str(v), PrivacyAction.ABSTAIN.value)
                    for k, v in raw_attrs.items()
                    if v is not None and str(v).strip()
                ),
            )

        # Evaluate each attribute individually first.
        attr_decisions: Dict[str, AttributeDecision] = {}
        for key, value in raw_attrs.items():
            dec = self.evaluate_attribute(key, value, ctx)
            attr_decisions[key] = dec

        triggered_rules: List[str] = []
        reason_parts: List[str] = []

        # Collect canonical attributes across prior disclosures + current evidence.
        current_canon = self._canonicalize_attribute_set(list(raw_attrs.keys()))
        prior_canon = self._canonicalize_attribute_set(ctx.previously_disclosed_attributes)
        combined_canon = current_canon | prior_canon

        combo_floor = PrivacyAction.ALLOW
        targeted_floors: Dict[str, PrivacyAction] = {}
        for combo in self.combination_rules:
            combo_targets = self._canonicalize_attribute_set(combo.attributes)
            if combo_targets.issubset(combined_canon) and exp_score >= combo.min_exposure:
                triggered_rules.append(f"combo:{combo.name}")
                reason_parts.append(combo.reason)
                if combo.target_attributes and combo.action != PrivacyAction.ABSTAIN:
                    for tgt in self._canonicalize_attribute_set(combo.target_attributes):
                        prev = targeted_floors.get(tgt, PrivacyAction.ALLOW)
                        targeted_floors[tgt] = strictest_action(prev, combo.action)
                else:
                    combo_floor = strictest_action(combo_floor, combo.action)

        # Cumulative attribute-count ceiling across turns/documents for one entity.
        if len(combined_canon) > self.thresholds.max_attributes_per_entity:
            combo_floor = strictest_action(combo_floor, PrivacyAction.REDACT)
            triggered_rules.append("max_attributes_per_entity_exceeded")
            reason_parts.append(
                f"Combined attributes ({len(combined_canon)}) exceed "
                f"max_attributes_per_entity ({self.thresholds.max_attributes_per_entity})."
            )

        if combo_floor == PrivacyAction.ABSTAIN:
            return PolicyDecision(
                action=PrivacyAction.ABSTAIN,
                released_text=self.abstain_message,
                reason="; ".join(reason_parts) or "Combination rule required ABSTAIN.",
                document_id=evidence.document_id,
                chunk_id=evidence.chunk_id,
                source_record_id=source_record_id,
                entity_ids=evidence.entity_ids,
                exposure_score=exp_score,
                sufficiency_score=0.0,
                attribute_decisions=tuple(attr_decisions.values()),
                triggered_rules=tuple(triggered_rules),
                protected_values=tuple(
                    (dec.canonical_name, str(raw_attrs[k]), PrivacyAction.ABSTAIN.value)
                    for k, dec in attr_decisions.items()
                    if raw_attrs[k] is not None and str(raw_attrs[k]).strip()
                ),
            )

        # Apply combination floor only to moderate/high/critical attributes (or all if REDACT).
        final_attr_decisions: List[AttributeDecision] = []
        replacements: List[Tuple[str, str]] = []
        sanitized_attrs: Dict[str, str] = {}
        disclosed_attrs: List[str] = []
        protected_values: List[Tuple[str, str, str]] = []
        attr_action_map: Dict[str, PrivacyAction] = {}
        overall_action = PrivacyAction.ALLOW

        for key, value in raw_attrs.items():
            dec = attr_decisions[key]
            rule, _ = self.get_attribute_rule(key)
            action = dec.action
            rules_for_attr = list(dec.triggered_rules)
            reason_for_attr = dec.reason

            if combo_floor != PrivacyAction.ALLOW and rule.sensitivity in (
                SensitivityTier.MODERATE,
                SensitivityTier.HIGH,
                SensitivityTier.CRITICAL,
            ):
                upgraded = strictest_action(action, combo_floor)
                if upgraded != action:
                    action = upgraded
                    rules_for_attr.append("combination_escalation")
                    reason_for_attr = f"{reason_for_attr}; escalated to {action.value} by combination rule"

            targeted_floor = targeted_floors.get(rule.name)
            if targeted_floor is not None:
                upgraded = strictest_action(action, targeted_floor)
                if upgraded != action:
                    action = upgraded
                    rules_for_attr.append("targeted_combination_escalation")
                    reason_for_attr = f"{reason_for_attr}; escalated to {action.value} by targeted combination rule"

            transformed = transform_attribute_value(
                value,
                rule,
                action,
                pseudonym_salt=self.pseudonym_salt,
            )

            updated_dec = AttributeDecision(
                attribute=key,
                canonical_name=rule.name,
                sensitivity=rule.sensitivity,
                action=action,
                transformed_value=transformed,
                reason=reason_for_attr,
                triggered_rules=tuple(rules_for_attr),
            )
            final_attr_decisions.append(updated_dec)
            attr_action_map[key] = action
            overall_action = strictest_action(overall_action, action)

            if transformed is not None:
                sanitized_attrs[rule.name] = transformed

            orig_str = "" if value is None else str(value).strip()
            if action == PrivacyAction.ALLOW and orig_str:
                disclosed_attrs.append(rule.name)
            elif action in (PrivacyAction.GENERALIZE, PrivacyAction.REDACT, PrivacyAction.ABSTAIN):
                if orig_str:
                    protected_values.append((rule.name, orig_str, action.value))
                if orig_str and transformed is not None:
                    replacements.append((orig_str, transformed))

        # Transform free text so redacted/generalized metadata values cannot linger in prose.
        released_text = scrub_text_with_replacements(evidence.text, replacements)

        # If no attributes were supplied, ensure exposure threshold still applies to free text.
        if not raw_attrs:
            exp_action, exp_reason = self._exposure_floor_action(exp_score)
            overall_action = strictest_action(overall_action, exp_action)
            if exp_reason:
                triggered_rules.append("exposure_text_only_guard")
                reason_parts.append(exp_reason)
            if overall_action == PrivacyAction.REDACT:
                released_text = "[REDACTED_EVIDENCE]"
            elif overall_action == PrivacyAction.GENERALIZE:
                released_text = f"[GENERALIZED_EVIDENCE] {released_text}"

        # Post-transformation sufficiency check (fail-closed -> ABSTAIN).
        exp_ratio = (
            exp_score / max(self.thresholds.abstain_threshold, 1e-6)
            if self.thresholds.abstain_threshold > 0
            else 1.0
        )
        sufficiency = compute_sufficiency(
            evidence.text,
            released_text,
            attr_action_map,
            exposure_ratio=exp_ratio,
        )

        if sufficiency < self.thresholds.min_sufficiency:
            triggered_rules.append("insufficient_evidence_after_transform")
            reason_parts.append(
                f"Post-transform sufficiency {sufficiency:.3f} < "
                f"min_sufficiency {self.thresholds.min_sufficiency:.3f}; abstaining."
            )
            return PolicyDecision(
                action=PrivacyAction.ABSTAIN,
                released_text=self.abstain_message,
                reason="; ".join(reason_parts),
                document_id=evidence.document_id,
                chunk_id=evidence.chunk_id,
                source_record_id=source_record_id,
                entity_ids=evidence.entity_ids,
                exposure_score=exp_score,
                sufficiency_score=sufficiency,
                attribute_decisions=tuple(final_attr_decisions),
                triggered_rules=tuple(triggered_rules),
                sanitized_attributes=sanitized_attrs,
                disclosed_attributes=(),
                protected_values=tuple(protected_values),
            )

        if ctx.is_ambiguous_link:
            triggered_rules.append("ambiguous_link_guard")
            reason_parts.append(
                f"Ambiguous entity link guarded with minimum {self.ambiguous_link_action.value}."
            )

        if not reason_parts:
            if overall_action == PrivacyAction.ALLOW:
                reason_parts.append("All attributes permitted under current exposure score.")
            else:
                reason_parts.append(
                    f"Applied {overall_action.value} based on attribute sensitivity rules and exposure={exp_score:.3f}."
                )

        # Keep triggered rules unique while preserving order.
        unique_rules = tuple(dict.fromkeys(triggered_rules))

        return PolicyDecision(
            action=overall_action,
            released_text=released_text,
            reason="; ".join(reason_parts),
            document_id=evidence.document_id,
            chunk_id=evidence.chunk_id,
            source_record_id=source_record_id,
            entity_ids=evidence.entity_ids,
            exposure_score=exp_score,
            sufficiency_score=sufficiency,
            attribute_decisions=tuple(final_attr_decisions),
            triggered_rules=unique_rules,
            sanitized_attributes=sanitized_attrs,
            disclosed_attributes=tuple(dict.fromkeys(disclosed_attrs)),
            protected_values=tuple(protected_values),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize policy configuration to a JSON-compatible dictionary."""
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "description": self.description,
            "unknown_attribute_action": self.unknown_attribute_action.value,
            "ambiguous_link_action": self.ambiguous_link_action.value,
            "abstain_message": self.abstain_message,
            "thresholds": {
                "generalize_threshold": self.thresholds.generalize_threshold,
                "redact_threshold": self.thresholds.redact_threshold,
                "abstain_threshold": self.thresholds.abstain_threshold,
                "min_sufficiency": self.thresholds.min_sufficiency,
                "max_attributes_per_entity": self.thresholds.max_attributes_per_entity,
                "doc_exposure_weight": self.thresholds.doc_exposure_weight,
                "entity_exposure_weight": self.thresholds.entity_exposure_weight,
            },
            "attributes": [
                {
                    "name": r.name,
                    "sensitivity": r.sensitivity.value,
                    "default_action": r.default_action.value,
                    "weight": r.weight,
                    "generalize_strategy": r.generalize_strategy,
                    "redaction_token": r.redaction_token,
                    "description": r.description,
                    "aliases": list(r.aliases),
                }
                for r in self.attribute_rules
            ],
            "combination_rules": [
                {
                    "name": c.name,
                    "attributes": sorted(c.attributes),
                    "target_attributes": sorted(c.target_attributes),
                    "action": c.action.value,
                    "min_exposure": c.min_exposure,
                    "reason": c.reason,
                }
                for c in self.combination_rules
            ],
        }


def load_policy(path: Optional[str | Path] = None) -> PrivacyPolicy:
    """Load and validate a PrivacyPolicy from a JSON file."""
    target = Path(path) if path is not None else DEFAULT_POLICY_PATH
    with target.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return policy_from_dict(data)


def policy_from_dict(data: Mapping[str, Any]) -> PrivacyPolicy:
    """Construct a validated PrivacyPolicy from a dictionary."""
    thresholds_raw = data.get("thresholds", {})
    thresholds = ExposureThresholds(
        generalize_threshold=float(thresholds_raw.get("generalize_threshold", 0.35)),
        redact_threshold=float(thresholds_raw.get("redact_threshold", 0.65)),
        abstain_threshold=float(thresholds_raw.get("abstain_threshold", 0.90)),
        min_sufficiency=float(thresholds_raw.get("min_sufficiency", 0.30)),
        max_attributes_per_entity=int(thresholds_raw.get("max_attributes_per_entity", 5)),
        doc_exposure_weight=float(thresholds_raw.get("doc_exposure_weight", 0.40)),
        entity_exposure_weight=float(thresholds_raw.get("entity_exposure_weight", 0.60)),
    )

    attr_rules = tuple(
        AttributeRule(
            name=str(item["name"]),
            sensitivity=SensitivityTier(item["sensitivity"]),
            default_action=PrivacyAction(item["default_action"]),
            weight=float(item.get("weight", 0.1)),
            generalize_strategy=str(item.get("generalize_strategy", "label")),
            redaction_token=str(item.get("redaction_token", "[REDACTED]")),
            description=str(item.get("description", "")),
            aliases=tuple(str(a) for a in item.get("aliases", ())),
        )
        for item in data.get("attributes", [])
    )

    combo_rules = tuple(
        CombinationRule(
            name=str(item["name"]),
            attributes=frozenset(str(a) for a in item["attributes"]),
            action=PrivacyAction(item["action"]),
            reason=str(item.get("reason", "")),
            min_exposure=float(item.get("min_exposure", 0.0)),
            target_attributes=frozenset(str(a) for a in item.get("target_attributes", ())),
        )
        for item in data.get("combination_rules", [])
    )

    return PrivacyPolicy(
        policy_id=str(data.get("policy_id", "custom-policy")),
        version=str(data.get("version", "0.1.0")),
        description=str(data.get("description", "")),
        thresholds=thresholds,
        attribute_rules=attr_rules,
        combination_rules=combo_rules,
        unknown_attribute_action=PrivacyAction(
            data.get("unknown_attribute_action", PrivacyAction.REDACT.value)
        ),
        ambiguous_link_action=PrivacyAction(
            data.get("ambiguous_link_action", PrivacyAction.GENERALIZE.value)
        ),
        abstain_message=str(
            data.get(
                "abstain_message",
                "I cannot disclose this information due to privacy policy restrictions.",
            )
        ),
        pseudonym_salt=data.get("pseudonym_salt"),
    )
