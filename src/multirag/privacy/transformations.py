"""Deterministic evidence transformations for ALLOW, GENERALIZE and REDACT.

Adapted conceptually from DP-MultiRAG's controlled evidence utilization
(dp_multirag.evidence: redaction and coarse type abstraction), redesigned for
structured healthcare attributes and fail-closed redaction without claiming
formal differential privacy guarantees for heuristic bucketing.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from .models import AttributeRule, PrivacyAction

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%Y-%m-%d %H:%M:%S",
)

_COARSE_LABEL_BY_STRATEGY = {
    "label": lambda rule: f"[{_sanitize_tag(rule.name)}]",
    "doctor_role": lambda _rule: "[ATTENDING_PHYSICIAN]",
    "hospital_label": lambda _rule: "[HEALTHCARE_FACILITY]",
    "insurance_label": lambda _rule: "[INSURANCE_PROVIDER]",
    "pseudo_label": lambda _rule: "[PATIENT]",
}


def _sanitize_tag(name: str) -> str:
    tag = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_").upper()
    return tag or "ATTRIBUTE"


def _parse_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = re.sub(r"[$,\s]", "", str(value))
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def generalize_age(value: Any) -> str:
    """Map an exact age to a 10-year band (fails closed to coarse label)."""
    num = _parse_number(value)
    if num is None or num < 0:
        return "[AGE_BAND]"
    age = int(num)
    if age < 18:
        return "0-17"
    if age >= 80:
        return "80+"
    lower = (age // 10) * 10
    return f"{lower}-{lower + 9}"


def generalize_billing(value: Any) -> str:
    """Map an exact billing amount to a coarse range bucket."""
    num = _parse_number(value)
    if num is None:
        return "[BILLING_RANGE]"
    if num < 0:
        return "adjustment(<$0)"
    if num < 10_000:
        return "$0-$10k"
    if num < 20_000:
        return "$10k-$20k"
    if num < 30_000:
        return "$20k-$30k"
    if num < 40_000:
        return "$30k-$40k"
    if num < 50_000:
        return "$40k-$50k"
    return "$50k+"


def generalize_date(value: Any) -> str:
    """Map a date string to YYYY-Q# (fails closed to [DATE_PERIOD])."""
    if value is None:
        return "[DATE_PERIOD]"
    text = str(value).strip()
    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(text, fmt)
            quarter = ((dt.month - 1) // 3) + 1
            return f"{dt.year}-Q{quarter}"
        except ValueError:
            continue
    year_match = re.search(r"\b(19|20)\d{2}\b", text)
    if year_match:
        return year_match.group(0)
    return "[DATE_PERIOD]"


def generalize_room(value: Any) -> str:
    """Map an exact room number to a floor indicator."""
    num = _parse_number(value)
    if num is None or num < 0:
        return "[FLOOR]"
    room = int(num)
    floor = room // 100
    if floor <= 0:
        return "Floor 1"
    return f"Floor {floor}"


def generalize_blood_type(value: Any) -> str:
    """Strip Rh factor (+/-) from blood type (e.g. AB+ -> Group AB)."""
    if value is None:
        return "[BLOOD_GROUP]"
    text = str(value).strip().upper()
    match = re.fullmatch(r"(AB|A|B|O)[+-]?", text)
    if not match:
        return "[BLOOD_GROUP]"
    return f"Group {match.group(1)}"


def pseudonymize(value: Any, *, salt: str = "multirag-v1", prefix: str = "ID") -> str:
    """Create a deterministic non-reversible pseudonym token for internal use."""
    raw = f"{salt}:{'' if value is None else str(value).strip().lower()}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:8].upper()
    return f"{prefix}_{digest}"


def transform_attribute_value(
    value: Any,
    rule: AttributeRule,
    action: PrivacyAction,
    *,
    pseudonym_salt: Optional[str] = None,
) -> Optional[str]:
    """Transform one attribute value according to the selected PrivacyAction."""
    if action == PrivacyAction.ABSTAIN:
        return None
    if action == PrivacyAction.REDACT:
        return rule.redaction_token
    if value is None or str(value).strip() == "":
        return "[MISSING]"
    if action == PrivacyAction.ALLOW:
        return str(value)

    # GENERALIZE
    strategy = rule.generalize_strategy
    if strategy == "age_band":
        return generalize_age(value)
    if strategy == "billing_band":
        return generalize_billing(value)
    if strategy == "year_quarter":
        return generalize_date(value)
    if strategy == "room_floor":
        return generalize_room(value)
    if strategy == "blood_group":
        return generalize_blood_type(value)
    if strategy == "pseudo_label" and pseudonym_salt is not None:
        return pseudonymize(value, salt=pseudonym_salt, prefix="PATIENT")

    label_fn = _COARSE_LABEL_BY_STRATEGY.get(strategy)
    if label_fn is not None:
        return label_fn(rule)
    return f"[{_sanitize_tag(rule.name)}]"


def _replace_case_insensitive_literal(text: str, needle: str, replacement: str) -> str:
    """Replace literal occurrences of needle safely using word-aware boundaries."""
    needle = needle.strip()
    if not needle:
        return text
    escaped = re.escape(needle)
    left_bound = r"(?<!\w)" if needle[0].isalnum() else ""
    right_bound = r"(?!\w)" if needle[-1].isalnum() else ""
    pattern = re.compile(f"{left_bound}{escaped}{right_bound}", flags=re.IGNORECASE)
    return pattern.sub(lambda _m: replacement, text)


def scrub_text_with_replacements(
    text: str,
    replacements: Iterable[Tuple[str, str]],
) -> str:
    """Replace known sensitive values in free text, longest match first.

    Sorting longest-first prevents partial replacements from leaving remnants
    of multi-word sensitive spans (e.g., full names or hospital names).
    """
    if not text:
        return ""
    ordered = sorted(
        ((orig, repl) for orig, repl in replacements if orig and str(orig).strip()),
        key=lambda pair: len(str(pair[0])),
        reverse=True,
    )
    output = text
    for original, replacement in ordered:
        output = _replace_case_insensitive_literal(output, str(original), replacement)
    return output


def compute_sufficiency(
    original_text: str,
    transformed_text: str,
    attribute_actions: Mapping[str, PrivacyAction],
    *,
    exposure_ratio: float = 0.0,
) -> float:
    """Compute post-transformation evidence sufficiency in [0.0, 1.0].

    Adapted conceptually from DP-MultiRAG's ``sufficiency()`` helper in
    ``dp_multirag.evidence``: rewards preserved content tokens and penalizes
    heavy redaction, generalization, and elevated exposure ratio.
    """
    if not transformed_text or not transformed_text.strip():
        return 0.0

    # Strip bracketed placeholder tokens such as [REDACTED_NAME] before measuring utility.
    cleaned_transformed = re.sub(r"\[[A-Z0-9_]+\]", " ", transformed_text)
    orig_tokens = {t for t in re.findall(r"[a-zA-Z0-9]+", original_text.lower()) if len(t) > 2}
    kept_tokens = {
        t for t in re.findall(r"[a-zA-Z0-9]+", cleaned_transformed.lower()) if len(t) > 2
    }

    if not orig_tokens:
        retention = 1.0 if kept_tokens else 0.0
    else:
        retention = len(orig_tokens & kept_tokens) / len(orig_tokens)

    if attribute_actions:
        n_attr = len(attribute_actions)
        n_abstain = sum(1 for a in attribute_actions.values() if a == PrivacyAction.ABSTAIN)
        if n_abstain == n_attr:
            return 0.0
        mask_penalty = sum(
            1.0 if a == PrivacyAction.ABSTAIN
            else 0.65 if a == PrivacyAction.REDACT
            else 0.25 if a == PrivacyAction.GENERALIZE
            else 0.0
            for a in attribute_actions.values()
        ) / n_attr
    else:
        mask_penalty = 0.0

    exp_penalty = min(1.0, max(0.0, exposure_ratio)) * 0.25
    score = 0.65 * retention + 0.35 * (1.0 - mask_penalty) - exp_penalty
    return max(0.0, min(1.0, round(score, 4)))
