"""Shared data models and enums for privacy policy evaluation and screening.

The cross-entity exposure fields represent application-level heuristic scores
used for policy gating and auditability. They are NOT formal differential
privacy (epsilon, delta)-DP guarantees.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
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
    max_attributes_per_entity: int = 5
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


@dataclass(frozen=True)
class ExposureContext:
    """Cumulative exposure state supplied by accounting/ledger components."""

    document_exposure: float = 0.0
    entity_exposure: float = 0.0
    turn_count: int = 0
    previously_disclosed_attributes: FrozenSet[str] = field(default_factory=frozenset)
    is_ambiguous_link: bool = False

    def __post_init__(self) -> None:
        if self.document_exposure < 0.0 or self.entity_exposure < 0.0:
            raise ValueError("Exposure values must be >= 0")
        if self.turn_count < 0:
            raise ValueError("turn_count must be >= 0")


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
