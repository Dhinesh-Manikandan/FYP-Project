"""Final-response privacy screening before releasing answers to the user.

Checks generated LLM responses to guarantee that sensitive values marked
REDACT, GENERALIZE, or ABSTAIN during evidence transformation are not
restored verbatim, and catches common PII patterns (emails, phone numbers,
SSN-like tokens).
"""

from __future__ import annotations

from dataclasses import replace
import re
from typing import Iterable, List, Optional, Sequence, Tuple

from .models import (
    DisclosureRecord,
    PolicyDecision,
    PrivacyAction,
    ScreeningFinding,
    ScreeningResult,
    strictest_action,
)
from .policy import PrivacyPolicy

_PLACEHOLDER_TOKEN_RE = re.compile(r"^\[[A-Z0-9_]+\]$")

_COMMON_PII_PATTERNS: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    (
        "email_pattern",
        "[REDACTED_EMAIL]",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "ssn_pattern",
        "[REDACTED_SSN]",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "phone_pattern",
        "[REDACTED_PHONE]",
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\w)"),
    ),
)


def _value_present_in_text(text: str, value: str) -> bool:
    """Return True if ``value`` appears in ``text`` as a case-insensitive literal."""
    cleaned = value.strip()
    if not cleaned:
        return False
    escaped = re.escape(cleaned)
    left_bound = r"(?<!\w)" if cleaned[0].isalnum() else ""
    right_bound = r"(?!\w)" if cleaned[-1].isalnum() else ""
    pattern = re.compile(f"{left_bound}{escaped}{right_bound}", flags=re.IGNORECASE)
    return pattern.search(text) is not None


def _is_placeholder_token(value: str) -> bool:
    """Return True for bracketed redaction/placeholder tokens like [HEALTHCARE_FACILITY]."""
    return bool(_PLACEHOLDER_TOKEN_RE.fullmatch(value.strip()))


def _unreleased_disclosure_records(
    decisions: Sequence[PolicyDecision],
) -> Tuple[DisclosureRecord, ...]:
    """Preserve all upstream disclosure records marked released_in_response=False.

    Clears raw ``ALLOW`` values from post-screening records while preserving
    all provenance fields, ``GENERALIZE`` values, and ``REDACT``/``ABSTAIN``
    semantics.
    """
    return tuple(
        replace(
            record,
            released_in_response=False,
            transformed_value=(
                None
                if record.applied_action == PrivacyAction.ALLOW
                else record.transformed_value
            ),
        )
        for decision in decisions
        for record in decision.disclosure_records
    )


def _evaluate_disclosure_records(
    screened_text: str,
    decisions: Sequence[PolicyDecision],
) -> Tuple[DisclosureRecord, ...]:
    """Evaluate per-record conservative release detection against ``screened_text``.

    Matching is conservative literal detection, not character-level source
    attribution: if two documents share the same transformed value and that
    value appears once in ``screened_text``, both records are marked released.

    After release detection completes, ``ALLOW`` records have
    ``transformed_value`` cleared to ``None`` so raw clinical values do not
    survive on ``ScreeningResult.disclosure_records``.
    """
    visible_text = re.sub(r"\[[A-Z0-9_]+\]", " ", screened_text)
    evaluated: List[DisclosureRecord] = []
    for decision in decisions:
        for record in decision.disclosure_records:
            released = False
            if (
                decision.action != PrivacyAction.ABSTAIN
                and record.applied_action in (PrivacyAction.ALLOW, PrivacyAction.GENERALIZE)
                and not record.value_was_missing
                and record.transformed_value is not None
            ):
                if record.applied_action == PrivacyAction.ALLOW:
                    released = _value_present_in_text(
                        visible_text, record.transformed_value
                    )
                else:
                    released = (
                        not _is_placeholder_token(record.transformed_value)
                        and _value_present_in_text(
                            visible_text, record.transformed_value
                        )
                    )
            post_value = (
                None
                if record.applied_action == PrivacyAction.ALLOW
                else record.transformed_value
            )
            evaluated.append(
                replace(
                    record,
                    released_in_response=released,
                    transformed_value=post_value,
                )
            )
    return tuple(evaluated)


def _confirmed_disclosed_attributes(
    screened_text: str,
    decisions: Sequence[PolicyDecision],
) -> Tuple[str, ...]:
    """Return only allowed attributes whose actual value appears in ``screened_text``."""
    # Ignore bracketed placeholders so redacted/generalized tokens never count as values.
    visible_text = re.sub(r"\[[A-Z0-9_]+\]", " ", screened_text)
    disclosed: List[str] = []
    for decision in decisions:
        if decision.action == PrivacyAction.ABSTAIN:
            continue
        for attr in decision.disclosed_attributes:
            if attr in disclosed:
                continue
            value = decision.sanitized_attributes.get(attr)
            if value is None:
                for attr_dec in decision.attribute_decisions:
                    if attr_dec.canonical_name == attr and attr_dec.action == PrivacyAction.ALLOW:
                        value = attr_dec.transformed_value
                        break
            if value is not None and _value_present_in_text(visible_text, value):
                disclosed.append(attr)
    return tuple(disclosed)


def _match_literal_spans(text: str, needle: str) -> List[str]:
    cleaned = needle.strip()
    if not cleaned or len(cleaned) < 2:
        return []
    escaped = re.escape(cleaned)
    left_bound = r"(?<!\w)" if cleaned[0].isalnum() else ""
    right_bound = r"(?!\w)" if cleaned[-1].isalnum() else ""
    pattern = re.compile(f"{left_bound}{escaped}{right_bound}", flags=re.IGNORECASE)
    return [m.group(0) for m in pattern.finditer(text)]


def screen_response(
    response_text: str,
    decisions: Sequence[PolicyDecision],
    policy: PrivacyPolicy,
    *,
    reject_on_abstain_leak: bool = True,
    max_redaction_ratio: float = 0.50,
    extra_blocked_values: Optional[Iterable[Tuple[str, str]]] = None,
) -> ScreeningResult:
    """Screen a generated response against upstream PolicyDecision records.

    Args:
        response_text: Draft assistant output prior to user release.
        decisions: PolicyDecision objects produced for retrieved evidence.
        policy: Active PrivacyPolicy (provides redaction tokens & abstain msg).
        reject_on_abstain_leak: Abstain entirely if a value protected by
            ABSTAIN appears verbatim in the draft response.
        max_redaction_ratio: If redacted characters exceed this fraction of
            the draft text, abstain rather than returning a broken answer.
        extra_blocked_values: Optional ``(attribute_name, value)`` pairs to
            block even if absent from ``decisions``.
    """
    if not response_text or not response_text.strip():
        return ScreeningResult(
            approved=False,
            action=PrivacyAction.ABSTAIN,
            original_text=response_text,
            screened_text=policy.abstain_message,
            reason="Empty response abstained by fail-closed screener.",
            abstained=True,
            disclosure_records=_unreleased_disclosure_records(decisions),
        )

    screened = response_text
    findings: List[ScreeningFinding] = []
    overall_action = PrivacyAction.ALLOW
    abstain_triggered = False

    # 1. Check all protected attribute values across all policy decisions.
    protected: List[Tuple[str, str, PrivacyAction]] = []
    for decision in decisions:
        for attr_name, orig_value, action_str in decision.protected_values:
            try:
                prot_action = PrivacyAction(action_str)
            except ValueError:
                prot_action = PrivacyAction.REDACT
            protected.append((attr_name, orig_value, prot_action))

    if extra_blocked_values:
        for attr_name, orig_value in extra_blocked_values:
            protected.append((attr_name, str(orig_value), PrivacyAction.REDACT))

    # Deduplicate and check longest strings first so partial values don't mask full leaks.
    seen = set()
    unique_protected: List[Tuple[str, str, PrivacyAction]] = []
    for attr_name, orig_value, prot_action in protected:
        key = (attr_name, orig_value.strip().lower(), prot_action)
        if key not in seen and orig_value.strip():
            seen.add(key)
            unique_protected.append((attr_name, orig_value.strip(), prot_action))

    unique_protected.sort(key=lambda item: len(item[1]), reverse=True)

    redacted_chars = 0
    for attr_name, orig_value, prot_action in unique_protected:
        rule, _ = policy.get_attribute_rule(attr_name)
        replacement = rule.redaction_token
        matches = _match_literal_spans(screened, orig_value)
        if not matches:
            continue

        if prot_action == PrivacyAction.ABSTAIN and reject_on_abstain_leak:
            abstain_triggered = True
            overall_action = PrivacyAction.ABSTAIN
        else:
            overall_action = strictest_action(overall_action, PrivacyAction.REDACT)

        for matched in matches:
            redacted_chars += len(matched)
            findings.append(
                ScreeningFinding(
                    rule="protected_value_restored",
                    severity=(
                        PrivacyAction.ABSTAIN
                        if prot_action == PrivacyAction.ABSTAIN and reject_on_abstain_leak
                        else PrivacyAction.REDACT
                    ),
                    attribute=rule.name,
                    matched_text=matched,
                    replacement=replacement,
                    message=(
                        f"Protected value for '{rule.name}' (original policy action "
                        f"{prot_action.value}) reappeared in generated response."
                    ),
                )
            )
        escaped = re.escape(orig_value)
        left_bound = r"(?<!\w)" if orig_value[0].isalnum() else ""
        right_bound = r"(?!\w)" if orig_value[-1].isalnum() else ""
        screened = re.sub(
            f"{left_bound}{escaped}{right_bound}",
            lambda _m, tok=replacement: tok,
            screened,
            flags=re.IGNORECASE,
        )

    # 2. Scan for common unredacted PII patterns (emails, SSNs, phone numbers).
    for rule_name, replacement, pattern in _COMMON_PII_PATTERNS:
        matches = list(pattern.finditer(screened))
        if not matches:
            continue
        overall_action = strictest_action(overall_action, PrivacyAction.REDACT)
        for m in matches:
            redacted_chars += len(m.group(0))
            findings.append(
                ScreeningFinding(
                    rule=rule_name,
                    severity=PrivacyAction.REDACT,
                    attribute=None,
                    matched_text=m.group(0),
                    replacement=replacement,
                    message=f"Detected potential PII matching {rule_name}.",
                )
            )
        screened = pattern.sub(replacement, screened)

    # 3. Check if response should be completely abstained.
    redaction_ratio = redacted_chars / max(1, len(response_text.strip()))
    if abstain_triggered:
        return ScreeningResult(
            approved=False,
            action=PrivacyAction.ABSTAIN,
            original_text=response_text,
            screened_text=policy.abstain_message,
            reason="Draft response leaked content from an ABSTAIN-protected record.",
            findings=tuple(findings),
            disclosed_attributes=(),
            abstained=True,
            disclosure_records=_unreleased_disclosure_records(decisions),
        )

    if findings and redaction_ratio > max_redaction_ratio:
        return ScreeningResult(
            approved=False,
            action=PrivacyAction.ABSTAIN,
            original_text=response_text,
            screened_text=policy.abstain_message,
            reason=(
                f"Redacted fraction ({redaction_ratio:.2f}) exceeded "
                f"max_redaction_ratio ({max_redaction_ratio:.2f}); abstaining."
            ),
            findings=tuple(findings),
            disclosed_attributes=(),
            abstained=True,
            disclosure_records=_unreleased_disclosure_records(decisions),
        )

    # Only report allowed attributes whose actual values appear in the final screened text.
    disclosed = _confirmed_disclosed_attributes(screened, decisions)

    # If every upstream decision was ABSTAIN and no new text is approved, abstain.
    if decisions and all(d.action == PrivacyAction.ABSTAIN for d in decisions):
        return ScreeningResult(
            approved=False,
            action=PrivacyAction.ABSTAIN,
            original_text=response_text,
            screened_text=policy.abstain_message,
            reason="All supporting evidence decisions were ABSTAIN.",
            findings=tuple(findings),
            disclosed_attributes=(),
            abstained=True,
            disclosure_records=_unreleased_disclosure_records(decisions),
        )

    evaluated_records = _evaluate_disclosure_records(screened, decisions)

    if not findings:
        return ScreeningResult(
            approved=True,
            action=PrivacyAction.ALLOW,
            original_text=response_text,
            screened_text=screened,
            reason="Response passed privacy screening with no protected leaks detected.",
            findings=(),
            disclosed_attributes=disclosed,
            abstained=False,
            disclosure_records=evaluated_records,
        )

    return ScreeningResult(
        approved=True,
        action=overall_action,
        original_text=response_text,
        screened_text=screened,
        reason=(
            f"Screened and revised {len(findings)} potential leak(s) before release "
            f"(action={overall_action.value})."
        ),
        findings=tuple(findings),
        disclosed_attributes=disclosed,
        abstained=False,
        disclosure_records=evaluated_records,
    )
