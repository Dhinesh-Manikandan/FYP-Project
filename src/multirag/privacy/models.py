"""Shared data models and enums for privacy policy evaluation and screening.

The cross-entity exposure fields represent application-level heuristic scores
used for policy gating and auditability. They are NOT formal differential
privacy (epsilon, delta)-DP guarantees.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple


class SensitivityTier(str, Enum):
    """Sensitivity classification tiers for dataset attributes."""

    PUBLIC = "PUBLIC"
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class PrivacyAction(str, Enum):
    """Ordered policy actions from least restrictive to most restrictive."""

    ALLOW = "ALLOW"
    GENERALIZE = "GENERALIZE"
    REDACT = "REDACT"
    ABSTAIN = "ABSTAIN"


ACTION_SEVERITY: Dict[PrivacyAction, int] = {
    PrivacyAction.ALLOW: 0,
    PrivacyAction.GENERALIZE: 1,
    PrivacyAction.REDACT: 2,
    PrivacyAction.ABSTAIN: 3,
}


def strictest_action(first: PrivacyAction, second: PrivacyAction) -> PrivacyAction:
    """Return the more restrictive of two privacy actions."""
    return first if ACTION_SEVERITY[first] >= ACTION_SEVERITY[second] else second


@dataclass(frozen=True)
class AttributeRule:
    """Policy rule governing a single dataset attribute."""

    name: str
    sensitivity: SensitivityTier
    default_action: PrivacyAction
    weight: float = 0.1
    generalize_strategy: str = "label"
    redaction_token: str = "[REDACTED]"
    description: str = ""
    aliases: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.weight < 0.0:
            raise ValueError(f"AttributeRule weight must be >= 0, got {self.weight}")


@dataclass(frozen=True)
class CombinationRule:
    """Escalation rule triggered when a set of attributes appear together.

    Evaluated over the union of previously disclosed attributes (for the same
    linked entity/session) and attributes present in the current evidence item.
    When ``target_attributes`` is non-empty, only those attributes are
    escalated; otherwise all MODERATE+ attributes are escalated.
    """

    name: str
    attributes: FrozenSet[str]
    action: PrivacyAction
    reason: str
    min_exposure: float = 0.0
    target_attributes: FrozenSet[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class ExposureThresholds:
    """Configurable application-level exposure and sufficiency thresholds.

    All exposure thresholds operate on an application-level combined score
    computed from document-level and entity-level exposure trackers.
    """

    generalize_threshold: float = 0.35
    redact_threshold: float = 0.65
    abstain_threshold: float = 0.90
    min_sufficiency: float = 0.30
    max_attributes_per_entity: int = 8
    doc_exposure_weight: float = 0.40
    entity_exposure_weight: float = 0.60

    def __post_init__(self) -> None:
        if not (0.0 <= self.generalize_threshold <= self.redact_threshold <= self.abstain_threshold):
            raise ValueError(
                "Thresholds must satisfy 0 <= generalize <= redact <= abstain"
            )
        if not (0.0 <= self.min_sufficiency <= 1.0):
            raise ValueError(f"min_sufficiency must be in [0, 1], got {self.min_sufficiency}")
        if self.max_attributes_per_entity < 1:
            raise ValueError("max_attributes_per_entity must be >= 1")
        if self.doc_exposure_weight < 0.0 or self.entity_exposure_weight < 0.0:
            raise ValueError("Exposure weights must be >= 0")


class EntityLinkStatus(str, Enum):
    """Privacy-side mirror of ``multirag.entities.schema.LinkStatus``.

    Kept decoupled (no import from ``multirag.entities``) with identical
    string values so downstream integrations convert losslessly.
    """

    CONFIRMED = "CONFIRMED"
    PROVISIONAL = "PROVISIONAL"
    AMBIGUOUS = "AMBIGUOUS"
    UNLINKED = "UNLINKED"


@dataclass(frozen=True)
class ExposureContext:
    """Cumulative exposure state supplied by accounting/ledger components.

    Status precedence contract:
    - ``link_status`` represents the primary/target entity status.
    - ``entity_link_statuses`` represents statuses for individual entity IDs.
    - Neither field silently overrides the other. When multiple distinct or
      contradictory statuses are present across both fields, callers preserve
      both for audit and avoid unsafe blanket escalation.
    - ``is_ambiguous_link`` remains an independent legacy compatibility flag.
    """

    document_exposure: float = 0.0
    entity_exposure: float = 0.0
    turn_count: int = 0
    previously_disclosed_attributes: FrozenSet[str] = field(default_factory=frozenset)
    is_ambiguous_link: bool = False
    link_status: Optional[EntityLinkStatus] = None
    entity_link_statuses: Mapping[str, EntityLinkStatus] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.document_exposure < 0.0 or self.entity_exposure < 0.0:
            raise ValueError("Exposure values must be >= 0")
        if self.turn_count < 0:
            raise ValueError("turn_count must be >= 0")
        if self.link_status is not None and not isinstance(
            self.link_status, EntityLinkStatus
        ):
            raise TypeError(
                "link_status must be None or an EntityLinkStatus instance, "
                f"got {type(self.link_status).__name__}"
            )
        if isinstance(self.entity_link_statuses, (str, bytes)) or not isinstance(
            self.entity_link_statuses, Mapping
        ):
            raise TypeError(
                "entity_link_statuses must be a Mapping[str, EntityLinkStatus]"
            )
        copied: Dict[str, EntityLinkStatus] = {}
        for entity_id, status in self.entity_link_statuses.items():
            if not isinstance(entity_id, str) or not entity_id.strip():
                raise ValueError(
                    "entity_link_statuses keys must be non-empty strings"
                )
            if not isinstance(status, EntityLinkStatus):
                raise TypeError(
                    f"entity_link_statuses value for {entity_id!r} must be an "
                    f"EntityLinkStatus instance, got {type(status).__name__}"
                )
            copied[entity_id] = status
        object.__setattr__(self, "entity_link_statuses", MappingProxyType(copied))

    @property
    def has_ambiguous_link(self) -> bool:
        """Return True if legacy flag or any status indicates AMBIGUOUS."""
        return (
            self.is_ambiguous_link
            or self.link_status == EntityLinkStatus.AMBIGUOUS
            or EntityLinkStatus.AMBIGUOUS in self.entity_link_statuses.values()
        )

    @property
    def has_provisional_link(self) -> bool:
        """Return True if link_status or any entity status is PROVISIONAL."""
        return (
            self.link_status == EntityLinkStatus.PROVISIONAL
            or EntityLinkStatus.PROVISIONAL in self.entity_link_statuses.values()
        )

    @property
    def has_unlinked_entity(self) -> bool:
        """Return True if link_status or any entity status is UNLINKED."""
        return (
            self.link_status == EntityLinkStatus.UNLINKED
            or EntityLinkStatus.UNLINKED in self.entity_link_statuses.values()
        )


TECHNICAL_METADATA_KEYS: FrozenSet[str] = frozenset(
    {
        "document_id",
        "chunk_id",
        "chunk_index",
        "source_record_id",
        "source_file",
        "source_row",
        "dataset_version",
        "patient_id",
    }
)


@dataclass(frozen=True)
class EvidenceItem:
    """Input evidence unit passed into policy evaluation and transformation.

    Clinical/source fields belong in ``attributes``; technical provenance
    (``document_id``, ``chunk_id``, ``source_record_id``, etc.) belongs in
    ``metadata`` and the dedicated ID fields. Compatible with the shared
    ``HealthcareDocument`` / ``DocumentChunk`` shapes in ``docs/interfaces.md``.
    """

    document_id: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    source_record_id: Optional[str] = None
    patient_id: Optional[str] = None
    entity_ids: Tuple[str, ...] = ()
    chunk_id: Optional[str] = None
    attributes: Optional[Mapping[str, Any]] = None
    expected_attributes: Tuple[str, ...] = ()
    missing_attributes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("expected_attributes", "missing_attributes"):
            value = getattr(self, field_name)
            if isinstance(value, (str, bytes)):
                raise TypeError(
                    f"{field_name} must be a sequence of attribute names, "
                    f"not {type(value).__name__}"
                )
            object.__setattr__(self, field_name, tuple(value))

    def resolved_source_record_id(self) -> Optional[str]:
        """Return explicit source_record_id, or provenance metadata value if present."""
        if self.source_record_id:
            return self.source_record_id
        meta_val = self.metadata.get("source_record_id")
        return str(meta_val) if meta_val is not None and str(meta_val).strip() else None

    def technical_metadata(self) -> Dict[str, Any]:
        """Return technical provenance metadata kept separate from clinical rules."""
        tech: Dict[str, Any] = {
            key: value
            for key, value in self.metadata.items()
            if key in TECHNICAL_METADATA_KEYS
        }
        tech.setdefault("document_id", self.document_id)
        if self.chunk_id is not None:
            tech.setdefault("chunk_id", self.chunk_id)
        sr_id = self.resolved_source_record_id()
        if sr_id is not None:
            tech.setdefault("source_record_id", sr_id)
        if self.patient_id is not None:
            tech.setdefault("patient_id", self.patient_id)
        return tech

    def resolved_attributes(self) -> Dict[str, Any]:
        """Return clinical/source attributes only, excluding technical metadata.

        If ``attributes`` is supplied, technical provenance keys are filtered
        out while preserving explicit empty dicts (so policy evaluation fails
        closed). Otherwise falls back to non-technical entries in ``metadata``
        so provenance-only metadata never passes as clinical attributes.
        """
        source = self.attributes if self.attributes is not None else self.metadata
        return {
            key: value
            for key, value in source.items()
            if key not in TECHNICAL_METADATA_KEYS
        }


@dataclass(frozen=True)
class AttributeDecision:
    """Auditable policy decision for a single attribute."""

    attribute: str
    canonical_name: str
    sensitivity: SensitivityTier
    action: PrivacyAction
    transformed_value: Optional[str]
    reason: str
    triggered_rules: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DisclosureRecord:
    """Structured provenance record for one evaluated clinical attribute.

    Pre-screening ``PolicyDecision.disclosure_records`` may temporarily retain
    permitted ``ALLOW`` values in ``transformed_value`` so ``screen_response()``
    can check whether those values actually appeared in the final text.
    Post-screening ``ScreeningResult.disclosure_records`` clear
    ``transformed_value`` to ``None`` for ``ALLOW`` records so raw clinical
    values are not retained after release detection. Concrete generalized
    values (e.g. ``"40-49"``, ``"2023-Q2"``) may remain because they are
    already transformed/coarsened.
    """

    attribute: str
    source_record_id: Optional[str]
    document_id: str
    chunk_id: Optional[str]
    entity_ids: Tuple[str, ...]
    applied_action: PrivacyAction
    transformed_value: Optional[str]
    released_in_response: bool = False
    value_was_missing: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.attribute, str) or not self.attribute.strip():
            raise ValueError("DisclosureRecord attribute must be a non-empty string")
        if self.source_record_id is not None and (
            not isinstance(self.source_record_id, str)
            or not self.source_record_id.strip()
        ):
            raise ValueError(
                "DisclosureRecord source_record_id must be None or a non-empty string"
            )
        if not isinstance(self.document_id, str):
            raise TypeError(
                f"DisclosureRecord document_id must be a str, got {type(self.document_id).__name__}"
            )
        if self.chunk_id is not None and (
            not isinstance(self.chunk_id, str) or not self.chunk_id.strip()
        ):
            raise ValueError(
                "DisclosureRecord chunk_id must be None or a non-empty string"
            )
        if isinstance(self.entity_ids, (str, bytes)):
            raise TypeError(
                "DisclosureRecord entity_ids must be a sequence of entity ID strings, "
                f"not {type(self.entity_ids).__name__}"
            )
        normalized_entities = tuple(self.entity_ids)
        for entity_id in normalized_entities:
            if not isinstance(entity_id, str) or not entity_id.strip():
                raise ValueError(
                    "DisclosureRecord entity_ids entries must be non-empty strings"
                )
        object.__setattr__(self, "entity_ids", normalized_entities)
        if not isinstance(self.applied_action, PrivacyAction):
            raise TypeError(
                "DisclosureRecord applied_action must be a PrivacyAction instance, "
                f"got {type(self.applied_action).__name__}"
            )
        if self.transformed_value is not None and not isinstance(
            self.transformed_value, str
        ):
            raise TypeError(
                "DisclosureRecord transformed_value must be None or a str, "
                f"got {type(self.transformed_value).__name__}"
            )
        if not isinstance(self.released_in_response, bool):
            raise TypeError("DisclosureRecord released_in_response must be a bool")
        if not isinstance(self.value_was_missing, bool):
            raise TypeError("DisclosureRecord value_was_missing must be a bool")
        if self.applied_action == PrivacyAction.ABSTAIN and self.transformed_value is not None:
            raise ValueError(
                "DisclosureRecord transformed_value must be None when applied_action is ABSTAIN"
            )
        if self.released_in_response and self.applied_action in (
            PrivacyAction.REDACT,
            PrivacyAction.ABSTAIN,
        ):
            raise ValueError(
                f"DisclosureRecord cannot be released_in_response when applied_action is {self.applied_action.value}"
            )
        if self.released_in_response and self.value_was_missing:
            raise ValueError(
                "DisclosureRecord cannot be released_in_response when value_was_missing is True"
            )


@dataclass(frozen=True)
class PolicyDecision:
    """Final auditable privacy decision for one retrieved evidence item.

    Extends the minimal handoff shape in docs/interfaces.md (`action`,
    `released_text`, `reason`) with structured audit metadata.
    """

    action: PrivacyAction
    released_text: str
    reason: str
    document_id: str = ""
    chunk_id: Optional[str] = None
    source_record_id: Optional[str] = None
    entity_ids: Tuple[str, ...] = ()
    exposure_score: float = 0.0
    sufficiency_score: float = 1.0
    attribute_decisions: Tuple[AttributeDecision, ...] = ()
    triggered_rules: Tuple[str, ...] = ()
    sanitized_attributes: Dict[str, str] = field(default_factory=dict)
    disclosed_attributes: Tuple[str, ...] = ()
    protected_values: Tuple[Tuple[str, str, str], ...] = ()  # (canonical_name, original_val, action)
    is_audit_complete: bool = True
    disclosure_records: Tuple[DisclosureRecord, ...] = ()

    def to_handoff_dict(self) -> Dict[str, Any]:
        """Return the minimal cross-module contract defined in docs/interfaces.md."""
        return {
            "action": self.action.value,
            "released_text": self.released_text,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ScreeningFinding:
    """Single potential leak or policy violation detected during screening."""

    rule: str
    severity: PrivacyAction
    attribute: Optional[str]
    matched_text: str
    replacement: str
    message: str


@dataclass(frozen=True)
class ScreeningResult:
    """Output of screening a generated assistant response before release."""

    approved: bool
    action: PrivacyAction
    original_text: str
    screened_text: str
    reason: str
    findings: Tuple[ScreeningFinding, ...] = ()
    disclosed_attributes: Tuple[str, ...] = ()
    abstained: bool = False
    disclosure_records: Tuple[DisclosureRecord, ...] = ()
