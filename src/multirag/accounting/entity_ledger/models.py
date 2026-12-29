"""Immutable models for the Entity-Level Privacy Ledger (Phase 5A).

Implements application-level exposure tracking and audit accounting per
canonical/provisional/occurrence entity bucket. This is NOT a formal
Differential Privacy (DP) implementation:
- No Gaussian or Laplace noise is added.
- No DP-SGD or formal DP mechanism is implemented.
- No (epsilon, delta)-DP guarantee is claimed.
- Heuristic exposure scores and reserved future epsilon fields do NOT constitute
  mathematical privacy guarantees.

Dataset limitation note:
- Under the current Kaggle healthcare v2 dataset (no ``Subject ID``), the 16
  ``CONFIRMED`` canonical entities (``DIAGNOSIS``, ``MEDICATION``,
  ``INSURANCE_PROVIDER``) represent vocabulary-level concepts, NOT individual
  patients. Never describe concept-level exposure as individual patient exposure.
- ``DOCTOR`` and ``HOSPITAL`` remain ``PROVISIONAL`` and are partitioned
  separately from ``CONFIRMED`` entities.
- ``PATIENT`` occurrences never receive a canonical ``entity_id``.
- The 9 non-entity metadata columns remain ``UNATTRIBUTED`` and never enter
  entity aggregation state.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ..document_ledger.models import (
    BLOCKED_ACTIONS,
    DEFAULT_SOURCE_ATTRIBUTION_MODE,
    LedgerError,
    SCHEMA_VERSION,
    VALID_APPLIED_ACTIONS,
    _CANONICAL_ACTION_ORDER,
    _normalize_action_counts,
    _normalize_str_sequence,
    _reject_unexpected_keys,
    _require_bool,
    _require_keys,
    _require_non_negative_finite_float,
    _require_non_negative_int,
    _require_optional_finite_float,
    _require_positive_int,
    normalize_utc_timestamp,
    require_non_empty_str,
    require_optional_non_empty_str,
)

ENTITY_LINK_STATUSES: frozenset[str] = frozenset(
    {"CONFIRMED", "PROVISIONAL", "AMBIGUOUS", "UNLINKED", "UNATTRIBUTED"}
)
AGGREGATED_ENTITY_STATUSES: frozenset[str] = frozenset({"CONFIRMED", "PROVISIONAL"})
OCCURRENCE_ONLY_STATUSES: frozenset[str] = frozenset({"AMBIGUOUS", "UNLINKED"})

ENTITY_TYPES: frozenset[str] = frozenset(
    {
        "PATIENT",
        "DOCTOR",
        "HOSPITAL",
        "DIAGNOSIS",
        "MEDICATION",
        "INSURANCE_PROVIDER",
    }
)
LINK_METHODS: frozenset[str] = frozenset(
    {"EXACT_CONTROLLED_VOCAB", "EXACT_NORMALIZED", "NONE"}
)
RESOLUTION_STATUSES: frozenset[str] = frozenset(
    {
        "RESOLVED",
        "NO_OCCURRENCE",
        "MULTI_MATCH_AMBIGUOUS",
        "MISSING_SOURCE_RECORD_ID",
    }
)

# Exact deterministic alias mapping (no fuzzy matching) aligning privacy
# policy canonical/alias names to exact CSV dataset column names.
DEFAULT_ATTRIBUTE_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "name": "Name",
        "patient_name": "Name",
        "full_name": "Name",
        "age": "Age",
        "patient_age": "Age",
        "gender": "Gender",
        "sex": "Gender",
        "blood_type": "Blood Type",
        "bloodtype": "Blood Type",
        "blood group": "Blood Type",
        "medical_condition": "Medical Condition",
        "condition": "Medical Condition",
        "diagnosis": "Medical Condition",
        "date_of_admission": "Date of Admission",
        "admission_date": "Date of Admission",
        "discharge_date": "Discharge Date",
        "doctor": "Doctor",
        "physician": "Doctor",
        "hospital": "Hospital",
        "facility": "Hospital",
        "insurance_provider": "Insurance Provider",
        "insurance": "Insurance Provider",
        "billing_amount": "Billing Amount",
        "billing": "Billing Amount",
        "cost": "Billing Amount",
        "room_number": "Room Number",
        "room": "Room Number",
        "admission_type": "Admission Type",
        "medication": "Medication",
        "drug": "Medication",
        "test_results": "Test Results",
        "test_result": "Test Results",
    }
)

UNATTRIBUTED_METADATA_COLUMNS: frozenset[str] = frozenset(
    {
        "Age",
        "Gender",
        "Blood Type",
        "Date of Admission",
        "Discharge Date",
        "Room Number",
        "Admission Type",
        "Billing Amount",
        "Test Results",
    }
)

_ENTITY_EVENT_REQUIRED_KEYS: tuple[str, ...] = (
    "event_id",
    "source_document_event_id",
    "sequence_number",
    "recorded_at",
    "dataset_version",
    "document_id",
    "source_record_id",
    "chunk_id",
    "occurrence_id",
    "entity_id",
    "entity_type",
    "link_status",
    "link_method",
    "resolution_status",
    "attribute",
    "applied_action",
    "released_in_response",
    "value_was_missing",
    "exposure_delta",
    "session_id",
    "turn_id",
    "source_attribution_mode",
)

_ENTITY_STATE_REQUIRED_KEYS: tuple[str, ...] = (
    "dataset_version",
    "link_status",
    "entity_id",
    "entity_type",
    "state_key",
    "source_record_ids",
    "document_ids",
    "chunk_ids",
    "occurrence_ids",
    "event_count",
    "released_event_count",
    "blocked_event_count",
    "released_attributes",
    "evaluated_attributes",
    "action_counts",
    "last_event_id",
    "last_updated_at",
    "cumulative_exposure",
    "n_ret",
    "n_ctx",
    "n_align",
    "retrieval_epsilon_used",
    "transformation_epsilon_used",
    "generation_epsilon_used",
    "normalized_exposure",
    "remaining_budget",
)

_ENTITY_MANIFEST_REQUIRED_KEYS: tuple[str, ...] = (
    "schema_version",
    "store_type",
    "event_count",
    "state_count",
    "last_sequence_number",
    "last_event_id",
    "updated_at",
    "attribution_version",
    "last_document_sequence_number",
)


def derive_entity_event_id(
    source_document_event_id: str,
    attribution_index: int,
) -> str:
    """Derive a deterministic entity event ID from document event ID & index.

    Never uses sensitive healthcare values, transformed values, or raw text.
    """
    clean_doc_evt = require_non_empty_str(
        source_document_event_id, "source_document_event_id"
    )
    clean_idx = _require_non_negative_int(attribution_index, "attribution_index")
    payload = json.dumps(
        [clean_doc_evt, clean_idx],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()
    return f"EEVT_{digest[:24]}"


def _validate_attribution_invariants(
    *,
    link_status: str,
    entity_id: str | None,
    entity_type: str | None,
    occurrence_id: str | None,
    link_method: str | None,
    resolution_status: str,
    source_record_id: str | None,
) -> None:
    if link_status not in ENTITY_LINK_STATUSES:
        raise ValueError(
            f"link_status must be one of {sorted(ENTITY_LINK_STATUSES)}, "
            f"got {link_status!r}."
        )
    if resolution_status not in RESOLUTION_STATUSES:
        raise ValueError(
            f"resolution_status must be one of {sorted(RESOLUTION_STATUSES)}, "
            f"got {resolution_status!r}."
        )
    if entity_type is not None and entity_type not in ENTITY_TYPES:
        raise ValueError(
            f"entity_type must be None or one of {sorted(ENTITY_TYPES)}, "
            f"got {entity_type!r}."
        )
    if link_method is not None and link_method not in LINK_METHODS:
        raise ValueError(
            f"link_method must be None or one of {sorted(LINK_METHODS)}, "
            f"got {link_method!r}."
        )
    if entity_type == "PATIENT" and entity_id is not None:
        raise ValueError(
            "PATIENT must never carry a canonical entity_id without a reliable "
            "patient identifier."
        )

    if resolution_status == "MISSING_SOURCE_RECORD_ID":
        if source_record_id is not None:
            raise ValueError(
                "source_record_id must be None when resolution_status is "
                "MISSING_SOURCE_RECORD_ID."
            )
    elif source_record_id is None:
        raise ValueError(
            f"source_record_id is required when resolution_status is {resolution_status}."
        )

    if link_status == "UNATTRIBUTED":
        if entity_id is not None or occurrence_id is not None:
            raise ValueError(
                "UNATTRIBUTED records must not carry entity_id or occurrence_id."
            )
        if resolution_status == "RESOLVED":
            raise ValueError(
                "UNATTRIBUTED records must not use resolution_status='RESOLVED'."
            )
        return

    # Non-UNATTRIBUTED records must be backed by a RESOLVED occurrence.
    if resolution_status != "RESOLVED":
        raise ValueError(
            f"link_status={link_status} requires resolution_status='RESOLVED', "
            f"got {resolution_status!r}."
        )
    if occurrence_id is None:
        raise ValueError(
            f"occurrence_id is required when link_status is {link_status}."
        )
    if entity_type is None:
        raise ValueError(
            f"entity_type is required when link_status is {link_status}."
        )
    if link_status in AGGREGATED_ENTITY_STATUSES:
        if entity_id is None:
            raise ValueError(
                f"entity_id is required when link_status is {link_status}."
            )
        if entity_type == "PATIENT":
            raise ValueError(
                f"PATIENT cannot have link_status={link_status}."
            )
    elif link_status in OCCURRENCE_ONLY_STATUSES:
        if entity_id is not None:
            raise ValueError(
                f"{link_status} records must not carry a canonical entity_id."
            )


@dataclass(frozen=True)
class AttributeEntityAttribution:
    """Validated read-only mapping from ``(dataset_version, source_record_id, attribute)``."""

    dataset_version: str
    source_record_id: str | None
    source_attribute: str
    occurrence_id: str | None
    entity_id: str | None
    entity_type: str | None
    link_status: str
    link_method: str | None
    resolution_status: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "dataset_version",
            require_non_empty_str(self.dataset_version, "dataset_version"),
        )
        source_record_id = require_optional_non_empty_str(
            self.source_record_id, "source_record_id"
        )
        object.__setattr__(self, "source_record_id", source_record_id)
        object.__setattr__(
            self,
            "source_attribute",
            require_non_empty_str(self.source_attribute, "source_attribute"),
        )
        occurrence_id = require_optional_non_empty_str(
            self.occurrence_id, "occurrence_id"
        )
        entity_id = require_optional_non_empty_str(self.entity_id, "entity_id")
        entity_type = require_optional_non_empty_str(
            self.entity_type, "entity_type"
        )
        link_status = require_non_empty_str(self.link_status, "link_status")
        link_method = require_optional_non_empty_str(
            self.link_method, "link_method"
        )
        resolution_status = require_non_empty_str(
            self.resolution_status, "resolution_status"
        )
        _validate_attribution_invariants(
            link_status=link_status,
            entity_id=entity_id,
            entity_type=entity_type,
            occurrence_id=occurrence_id,
            link_method=link_method,
            resolution_status=resolution_status,
            source_record_id=source_record_id,
        )
        object.__setattr__(self, "occurrence_id", occurrence_id)
        object.__setattr__(self, "entity_id", entity_id)
        object.__setattr__(self, "entity_type", entity_type)
        object.__setattr__(self, "link_status", link_status)
        object.__setattr__(self, "link_method", link_method)
        object.__setattr__(self, "resolution_status", resolution_status)


@dataclass(frozen=True)
class EntityExposureEvent:
    """Immutable append-only audit event projected from one ``DocumentExposureEvent``.

    Never persists raw values, transformed values, concrete ``GENERALIZE`` bands,
    original text, matched text, screening findings, or protected values.
    """

    event_id: str
    source_document_event_id: str
    sequence_number: int
    recorded_at: str
    dataset_version: str
    document_id: str
    source_record_id: str | None
    chunk_id: str | None
    occurrence_id: str | None
    entity_id: str | None
    entity_type: str | None
    link_status: str
    link_method: str | None
    resolution_status: str
    attribute: str
    applied_action: str
    released_in_response: bool
    value_was_missing: bool
    exposure_delta: float = 0.0
    session_id: str | None = None
    turn_id: str | None = None
    source_attribution_mode: str = DEFAULT_SOURCE_ATTRIBUTION_MODE

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "event_id", require_non_empty_str(self.event_id, "event_id")
        )
        object.__setattr__(
            self,
            "source_document_event_id",
            require_non_empty_str(
                self.source_document_event_id, "source_document_event_id"
            ),
        )
        object.__setattr__(
            self,
            "sequence_number",
            _require_positive_int(self.sequence_number, "sequence_number"),
        )
        object.__setattr__(
            self,
            "recorded_at",
            normalize_utc_timestamp(self.recorded_at, "recorded_at"),
        )
        object.__setattr__(
            self,
            "dataset_version",
            require_non_empty_str(self.dataset_version, "dataset_version"),
        )
        object.__setattr__(
            self,
            "document_id",
            require_non_empty_str(self.document_id, "document_id"),
        )
        source_record_id = require_optional_non_empty_str(
            self.source_record_id, "source_record_id"
        )
        object.__setattr__(self, "source_record_id", source_record_id)
        object.__setattr__(
            self,
            "chunk_id",
            require_optional_non_empty_str(self.chunk_id, "chunk_id"),
        )
        occurrence_id = require_optional_non_empty_str(
            self.occurrence_id, "occurrence_id"
        )
        entity_id = require_optional_non_empty_str(self.entity_id, "entity_id")
        entity_type = require_optional_non_empty_str(
            self.entity_type, "entity_type"
        )
        link_status = require_non_empty_str(self.link_status, "link_status")
        link_method = require_optional_non_empty_str(
            self.link_method, "link_method"
        )
        resolution_status = require_non_empty_str(
            self.resolution_status, "resolution_status"
        )
        _validate_attribution_invariants(
            link_status=link_status,
            entity_id=entity_id,
            entity_type=entity_type,
            occurrence_id=occurrence_id,
            link_method=link_method,
            resolution_status=resolution_status,
            source_record_id=source_record_id,
        )
        object.__setattr__(self, "occurrence_id", occurrence_id)
        object.__setattr__(self, "entity_id", entity_id)
        object.__setattr__(self, "entity_type", entity_type)
        object.__setattr__(self, "link_status", link_status)
        object.__setattr__(self, "link_method", link_method)
        object.__setattr__(self, "resolution_status", resolution_status)

        object.__setattr__(
            self, "attribute", require_non_empty_str(self.attribute, "attribute")
        )
        action = require_non_empty_str(self.applied_action, "applied_action")
        if action not in VALID_APPLIED_ACTIONS:
            raise ValueError(
                f"applied_action must be one of {sorted(VALID_APPLIED_ACTIONS)}, "
                f"got {action!r}."
            )
        object.__setattr__(self, "applied_action", action)
        released = _require_bool(
            self.released_in_response, "released_in_response"
        )
        missing = _require_bool(self.value_was_missing, "value_was_missing")
        if released and action in BLOCKED_ACTIONS:
            raise ValueError(
                f"released_in_response cannot be True when applied_action is {action}."
            )
        if released and missing:
            raise ValueError(
                "released_in_response cannot be True when value_was_missing is True."
            )
        object.__setattr__(
            self,
            "exposure_delta",
            _require_non_negative_finite_float(
                self.exposure_delta, "exposure_delta"
            ),
        )
        object.__setattr__(
            self,
            "session_id",
            require_optional_non_empty_str(self.session_id, "session_id"),
        )
        object.__setattr__(
            self,
            "turn_id",
            require_optional_non_empty_str(self.turn_id, "turn_id"),
        )
        object.__setattr__(
            self,
            "source_attribution_mode",
            require_non_empty_str(
                self.source_attribution_mode, "source_attribution_mode"
            ),
        )

    @property
    def is_blocked(self) -> bool:
        """Return True for ``REDACT`` or ``ABSTAIN`` actions."""
        return self.applied_action in BLOCKED_ACTIONS

    @property
    def state_key(self) -> str | None:
        """Return the partitioned state key, or ``None`` for ``UNATTRIBUTED``."""
        if self.link_status == "UNATTRIBUTED":
            return None
        if self.link_status in AGGREGATED_ENTITY_STATUSES:
            return self.entity_id
        return self.occurrence_id

    @property
    def composite_state_key(self) -> tuple[str, str, str] | None:
        """Return ``(dataset_version, link_status, state_key)`` or ``None``."""
        key = self.state_key
        if key is None:
            return None
        return (self.dataset_version, self.link_status, key)

    def idempotency_payload(self) -> dict[str, Any]:
        """Return fields compared to detect idempotency/attribution conflicts."""
        return {
            "source_document_event_id": self.source_document_event_id,
            "dataset_version": self.dataset_version,
            "document_id": self.document_id,
            "source_record_id": self.source_record_id,
            "chunk_id": self.chunk_id,
            "occurrence_id": self.occurrence_id,
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "link_status": self.link_status,
            "link_method": self.link_method,
            "resolution_status": self.resolution_status,
            "attribute": self.attribute,
            "applied_action": self.applied_action,
            "released_in_response": self.released_in_response,
            "value_was_missing": self.value_was_missing,
            "exposure_delta": self.exposure_delta,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "source_attribution_mode": self.source_attribution_mode,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize this event to a JSON-compatible dictionary."""
        return {
            "event_id": self.event_id,
            "source_document_event_id": self.source_document_event_id,
            "sequence_number": self.sequence_number,
            "recorded_at": self.recorded_at,
            "dataset_version": self.dataset_version,
            "document_id": self.document_id,
            "source_record_id": self.source_record_id,
            "chunk_id": self.chunk_id,
            "occurrence_id": self.occurrence_id,
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "link_status": self.link_status,
            "link_method": self.link_method,
            "resolution_status": self.resolution_status,
            "attribute": self.attribute,
            "applied_action": self.applied_action,
            "released_in_response": self.released_in_response,
            "value_was_missing": self.value_was_missing,
            "exposure_delta": self.exposure_delta,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "source_attribution_mode": self.source_attribution_mode,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        context: str = "entity_exposure_events.jsonl",
    ) -> EntityExposureEvent:
        """Deserialize and strictly validate a persisted entity exposure event."""
        if not isinstance(data, Mapping):
            raise LedgerError(f"Expected JSON object in {context}.")
        _reject_unexpected_keys(data, _ENTITY_EVENT_REQUIRED_KEYS, context)
        _require_keys(data, _ENTITY_EVENT_REQUIRED_KEYS, context)
        return cls(
            event_id=data["event_id"],
            source_document_event_id=data["source_document_event_id"],
            sequence_number=data["sequence_number"],
            recorded_at=data["recorded_at"],
            dataset_version=data["dataset_version"],
            document_id=data["document_id"],
            source_record_id=data["source_record_id"],
            chunk_id=data["chunk_id"],
            occurrence_id=data["occurrence_id"],
            entity_id=data["entity_id"],
            entity_type=data["entity_type"],
            link_status=data["link_status"],
            link_method=data["link_method"],
            resolution_status=data["resolution_status"],
            attribute=data["attribute"],
            applied_action=data["applied_action"],
            released_in_response=data["released_in_response"],
            value_was_missing=data["value_was_missing"],
            exposure_delta=data["exposure_delta"],
            session_id=data["session_id"],
            turn_id=data["turn_id"],
            source_attribution_mode=data["source_attribution_mode"],
        )


@dataclass(frozen=True)
class EntityExposureState:
    """Immutable materialized state keyed by ``(dataset_version, link_status, state_key)``.

    ``UNATTRIBUTED`` events never enter entity exposure state.
    ``PROVISIONAL`` entities are partitioned separately from ``CONFIRMED``.
    ``AMBIGUOUS`` and ``UNLINKED`` entries are keyed strictly at occurrence scope.

    Reserved future reference-ledger fields (``n_ret``, ``n_ctx``, ``n_align``,
    ``retrieval_epsilon_used``, ``transformation_epsilon_used``,
    ``generation_epsilon_used``, ``normalized_exposure``, ``remaining_budget``)
    remain inactive and do NOT represent formal Differential Privacy guarantees.
    """

    dataset_version: str
    link_status: str
    entity_id: str | None
    entity_type: str | None
    state_key: str
    source_record_ids: tuple[str, ...] = ()
    document_ids: tuple[str, ...] = ()
    chunk_ids: tuple[str, ...] = ()
    occurrence_ids: tuple[str, ...] = ()
    event_count: int = 0
    released_event_count: int = 0
    blocked_event_count: int = 0
    released_attributes: frozenset[str] = field(default_factory=frozenset)
    evaluated_attributes: frozenset[str] = field(default_factory=frozenset)
    action_counts: Mapping[str, int] = field(default_factory=dict)
    last_event_id: str | None = None
    last_updated_at: str | None = None
    cumulative_exposure: float = 0.0
    # Reserved future reference-ledger fields (inactive in Phase 5A-5D).
    n_ret: int = 0
    n_ctx: int = 0
    n_align: int = 0
    retrieval_epsilon_used: float = 0.0
    transformation_epsilon_used: float = 0.0
    generation_epsilon_used: float = 0.0
    normalized_exposure: float | None = None
    remaining_budget: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "dataset_version",
            require_non_empty_str(self.dataset_version, "dataset_version"),
        )
        link_status = require_non_empty_str(self.link_status, "link_status")
        if link_status == "UNATTRIBUTED":
            raise ValueError(
                "UNATTRIBUTED events must never create an EntityExposureState."
            )
        if link_status not in (AGGREGATED_ENTITY_STATUSES | OCCURRENCE_ONLY_STATUSES):
            raise ValueError(
                f"Invalid EntityExposureState link_status: {link_status!r}."
            )
        object.__setattr__(self, "link_status", link_status)

        entity_id = require_optional_non_empty_str(self.entity_id, "entity_id")
        entity_type = require_optional_non_empty_str(
            self.entity_type, "entity_type"
        )
        if entity_type is not None and entity_type not in ENTITY_TYPES:
            raise ValueError(f"Invalid entity_type: {entity_type!r}.")
        state_key = require_non_empty_str(self.state_key, "state_key")
        if link_status in AGGREGATED_ENTITY_STATUSES:
            if entity_id is None:
                raise ValueError(
                    f"entity_id is required for {link_status} EntityExposureState."
                )
            if entity_type == "PATIENT":
                raise ValueError(
                    f"PATIENT cannot have a {link_status} EntityExposureState."
                )
            if state_key != entity_id:
                raise ValueError(
                    f"state_key must equal entity_id for {link_status} state."
                )
        else:
            if entity_id is not None:
                raise ValueError(
                    f"{link_status} EntityExposureState must not carry a canonical entity_id."
                )
        object.__setattr__(self, "entity_id", entity_id)
        object.__setattr__(self, "entity_type", entity_type)
        object.__setattr__(self, "state_key", state_key)

        object.__setattr__(
            self,
            "source_record_ids",
            _normalize_str_sequence(
                self.source_record_ids, "source_record_ids", dedupe=True
            ),
        )
        object.__setattr__(
            self,
            "document_ids",
            _normalize_str_sequence(
                self.document_ids, "document_ids", dedupe=True
            ),
        )
        object.__setattr__(
            self,
            "chunk_ids",
            _normalize_str_sequence(self.chunk_ids, "chunk_ids", dedupe=True),
        )
        object.__setattr__(
            self,
            "occurrence_ids",
            _normalize_str_sequence(
                self.occurrence_ids, "occurrence_ids", dedupe=True
            ),
        )
        event_count = _require_non_negative_int(self.event_count, "event_count")
        released_count = _require_non_negative_int(
            self.released_event_count, "released_event_count"
        )
        blocked_count = _require_non_negative_int(
            self.blocked_event_count, "blocked_event_count"
        )
        if released_count + blocked_count > event_count:
            raise ValueError(
                "released_event_count + blocked_event_count cannot exceed event_count."
            )
        object.__setattr__(self, "event_count", event_count)
        object.__setattr__(self, "released_event_count", released_count)
        object.__setattr__(self, "blocked_event_count", blocked_count)

        released_attrs = frozenset(
            _normalize_str_sequence(
                self.released_attributes, "released_attributes", dedupe=True
            )
        )
        evaluated_attrs = frozenset(
            _normalize_str_sequence(
                self.evaluated_attributes, "evaluated_attributes", dedupe=True
            )
        )
        if not released_attrs.issubset(evaluated_attrs):
            raise ValueError(
                "released_attributes must be a subset of evaluated_attributes."
            )
        object.__setattr__(self, "released_attributes", released_attrs)
        object.__setattr__(self, "evaluated_attributes", evaluated_attrs)
        object.__setattr__(
            self, "action_counts", _normalize_action_counts(self.action_counts)
        )
        object.__setattr__(
            self,
            "last_event_id",
            require_optional_non_empty_str(self.last_event_id, "last_event_id"),
        )
        if self.last_updated_at is not None:
            object.__setattr__(
                self,
                "last_updated_at",
                normalize_utc_timestamp(self.last_updated_at, "last_updated_at"),
            )
        object.__setattr__(
            self,
            "cumulative_exposure",
            _require_non_negative_finite_float(
                self.cumulative_exposure, "cumulative_exposure"
            ),
        )
        object.__setattr__(
            self, "n_ret", _require_non_negative_int(self.n_ret, "n_ret")
        )
        object.__setattr__(
            self, "n_ctx", _require_non_negative_int(self.n_ctx, "n_ctx")
        )
        object.__setattr__(
            self, "n_align", _require_non_negative_int(self.n_align, "n_align")
        )
        object.__setattr__(
            self,
            "retrieval_epsilon_used",
            _require_non_negative_finite_float(
                self.retrieval_epsilon_used, "retrieval_epsilon_used"
            ),
        )
        object.__setattr__(
            self,
            "transformation_epsilon_used",
            _require_non_negative_finite_float(
                self.transformation_epsilon_used, "transformation_epsilon_used"
            ),
        )
        object.__setattr__(
            self,
            "generation_epsilon_used",
            _require_non_negative_finite_float(
                self.generation_epsilon_used, "generation_epsilon_used"
            ),
        )
        object.__setattr__(
            self,
            "normalized_exposure",
            _require_optional_finite_float(
                self.normalized_exposure, "normalized_exposure"
            ),
        )
        object.__setattr__(
            self,
            "remaining_budget",
            _require_optional_finite_float(
                self.remaining_budget, "remaining_budget"
            ),
        )

    @property
    def composite_key(self) -> tuple[str, str, str]:
        """Composite state key ``(dataset_version, link_status, state_key)``."""
        return (self.dataset_version, self.link_status, self.state_key)

    @classmethod
    def empty(
        cls,
        *,
        dataset_version: str,
        link_status: str,
        state_key: str,
        entity_id: str | None = None,
        entity_type: str | None = None,
    ) -> EntityExposureState:
        """Return a zero-count initial state snapshot."""
        resolved_entity_id = (
            state_key
            if link_status in AGGREGATED_ENTITY_STATUSES and entity_id is None
            else entity_id
        )
        return cls(
            dataset_version=dataset_version,
            link_status=link_status,
            entity_id=resolved_entity_id,
            entity_type=entity_type,
            state_key=state_key,
        )

    def apply_event(self, event: EntityExposureEvent) -> EntityExposureState:
        """Fold one validated non-UNATTRIBUTED event into a new state snapshot."""
        if event.composite_state_key != self.composite_key:
            raise ValueError(
                f"Cannot apply event for {event.composite_state_key!r} to state "
                f"for {self.composite_key!r}."
            )
        if (
            self.entity_type is not None
            and event.entity_type is not None
            and self.entity_type != event.entity_type
        ):
            raise ValueError(
                f"Conflicting entity_type for state {self.composite_key!r}: "
                f"{self.entity_type!r} != {event.entity_type!r}."
            )

        source_records = list(self.source_record_ids)
        if (
            event.source_record_id is not None
            and event.source_record_id not in source_records
        ):
            source_records.append(event.source_record_id)

        documents = list(self.document_ids)
        if event.document_id not in documents:
            documents.append(event.document_id)

        chunks = list(self.chunk_ids)
        if event.chunk_id is not None and event.chunk_id not in chunks:
            chunks.append(event.chunk_id)

        occurrences = list(self.occurrence_ids)
        if event.occurrence_id is not None and event.occurrence_id not in occurrences:
            occurrences.append(event.occurrence_id)

        action_counts = dict(self.action_counts)
        action_counts[event.applied_action] = (
            action_counts.get(event.applied_action, 0) + 1
        )

        evaluated = self.evaluated_attributes | {event.attribute}
        released = (
            self.released_attributes | {event.attribute}
            if event.released_in_response
            else self.released_attributes
        )

        return EntityExposureState(
            dataset_version=self.dataset_version,
            link_status=self.link_status,
            entity_id=self.entity_id,
            entity_type=self.entity_type or event.entity_type,
            state_key=self.state_key,
            source_record_ids=tuple(source_records),
            document_ids=tuple(documents),
            chunk_ids=tuple(chunks),
            occurrence_ids=tuple(occurrences),
            event_count=self.event_count + 1,
            released_event_count=(
                self.released_event_count + (1 if event.released_in_response else 0)
            ),
            blocked_event_count=(
                self.blocked_event_count + (1 if event.is_blocked else 0)
            ),
            released_attributes=released,
            evaluated_attributes=evaluated,
            action_counts=action_counts,
            last_event_id=event.event_id,
            last_updated_at=event.recorded_at,
            cumulative_exposure=self.cumulative_exposure + event.exposure_delta,
            n_ret=self.n_ret,
            n_ctx=self.n_ctx,
            n_align=self.n_align,
            retrieval_epsilon_used=self.retrieval_epsilon_used,
            transformation_epsilon_used=self.transformation_epsilon_used,
            generation_epsilon_used=self.generation_epsilon_used,
            normalized_exposure=self.normalized_exposure,
            remaining_budget=self.remaining_budget,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this state deterministically to a JSON-compatible dictionary."""
        return {
            "dataset_version": self.dataset_version,
            "link_status": self.link_status,
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "state_key": self.state_key,
            "source_record_ids": list(self.source_record_ids),
            "document_ids": list(self.document_ids),
            "chunk_ids": list(self.chunk_ids),
            "occurrence_ids": list(self.occurrence_ids),
            "event_count": self.event_count,
            "released_event_count": self.released_event_count,
            "blocked_event_count": self.blocked_event_count,
            "released_attributes": sorted(self.released_attributes),
            "evaluated_attributes": sorted(self.evaluated_attributes),
            "action_counts": {
                action: self.action_counts.get(action, 0)
                for action in _CANONICAL_ACTION_ORDER
            },
            "last_event_id": self.last_event_id,
            "last_updated_at": self.last_updated_at,
            "cumulative_exposure": self.cumulative_exposure,
            "n_ret": self.n_ret,
            "n_ctx": self.n_ctx,
            "n_align": self.n_align,
            "retrieval_epsilon_used": self.retrieval_epsilon_used,
            "transformation_epsilon_used": self.transformation_epsilon_used,
            "generation_epsilon_used": self.generation_epsilon_used,
            "normalized_exposure": self.normalized_exposure,
            "remaining_budget": self.remaining_budget,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        context: str = "entity_exposure_state.jsonl",
    ) -> EntityExposureState:
        """Deserialize and strictly validate a stored entity-state JSON object."""
        if not isinstance(data, Mapping):
            raise LedgerError(f"Expected JSON object in {context}.")
        _reject_unexpected_keys(data, _ENTITY_STATE_REQUIRED_KEYS, context)
        _require_keys(data, _ENTITY_STATE_REQUIRED_KEYS, context)
        return cls(
            dataset_version=data["dataset_version"],
            link_status=data["link_status"],
            entity_id=data["entity_id"],
            entity_type=data["entity_type"],
            state_key=data["state_key"],
            source_record_ids=data["source_record_ids"],
            document_ids=data["document_ids"],
            chunk_ids=data["chunk_ids"],
            occurrence_ids=data["occurrence_ids"],
            event_count=data["event_count"],
            released_event_count=data["released_event_count"],
            blocked_event_count=data["blocked_event_count"],
            released_attributes=data["released_attributes"],
            evaluated_attributes=data["evaluated_attributes"],
            action_counts=data["action_counts"],
            last_event_id=data["last_event_id"],
            last_updated_at=data["last_updated_at"],
            cumulative_exposure=data["cumulative_exposure"],
            n_ret=data["n_ret"],
            n_ctx=data["n_ctx"],
            n_align=data["n_align"],
            retrieval_epsilon_used=data["retrieval_epsilon_used"],
            transformation_epsilon_used=data["transformation_epsilon_used"],
            generation_epsilon_used=data["generation_epsilon_used"],
            normalized_exposure=data["normalized_exposure"],
            remaining_budget=data["remaining_budget"],
        )


@dataclass(frozen=True)
class EntityLedgerManifest:
    """Metadata summary for a persisted entity-level privacy ledger store."""

    event_count: int
    state_count: int
    last_sequence_number: int
    last_event_id: str | None
    updated_at: str | None
    attribution_version: str
    schema_version: str = SCHEMA_VERSION
    store_type: str = "jsonl_entity_ledger"
    last_document_sequence_number: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "schema_version",
            require_non_empty_str(self.schema_version, "schema_version"),
        )
        object.__setattr__(
            self,
            "store_type",
            require_non_empty_str(self.store_type, "store_type"),
        )
        object.__setattr__(
            self,
            "event_count",
            _require_non_negative_int(self.event_count, "event_count"),
        )
        object.__setattr__(
            self,
            "state_count",
            _require_non_negative_int(self.state_count, "state_count"),
        )
        object.__setattr__(
            self,
            "last_sequence_number",
            _require_non_negative_int(
                self.last_sequence_number, "last_sequence_number"
            ),
        )
        object.__setattr__(
            self,
            "last_event_id",
            require_optional_non_empty_str(self.last_event_id, "last_event_id"),
        )
        if self.updated_at is not None:
            object.__setattr__(
                self,
                "updated_at",
                normalize_utc_timestamp(self.updated_at, "updated_at"),
            )
        object.__setattr__(
            self,
            "attribution_version",
            require_non_empty_str(self.attribution_version, "attribution_version"),
        )
        object.__setattr__(
            self,
            "last_document_sequence_number",
            _require_non_negative_int(
                self.last_document_sequence_number,
                "last_document_sequence_number",
            ),
        )

    @classmethod
    def empty(
        cls,
        *,
        attribution_version: str = "uninitialized",
    ) -> EntityLedgerManifest:
        """Return an empty manifest for an uninitialized entity ledger store."""
        return cls(
            event_count=0,
            state_count=0,
            last_sequence_number=0,
            last_event_id=None,
            updated_at=None,
            attribution_version=attribution_version,
            last_document_sequence_number=0,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this manifest to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "store_type": self.store_type,
            "event_count": self.event_count,
            "state_count": self.state_count,
            "last_sequence_number": self.last_sequence_number,
            "last_event_id": self.last_event_id,
            "updated_at": self.updated_at,
            "attribution_version": self.attribution_version,
            "last_document_sequence_number": self.last_document_sequence_number,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        context: str = "manifest.json",
    ) -> EntityLedgerManifest:
        """Deserialize and strictly validate an entity ledger manifest JSON object."""
        if not isinstance(data, Mapping):
            raise LedgerError(f"Expected JSON object in {context}.")
        _reject_unexpected_keys(data, _ENTITY_MANIFEST_REQUIRED_KEYS, context)
        _require_keys(data, _ENTITY_MANIFEST_REQUIRED_KEYS, context)
        return cls(
            schema_version=data["schema_version"],
            store_type=data["store_type"],
            event_count=data["event_count"],
            state_count=data["state_count"],
            last_sequence_number=data["last_sequence_number"],
            last_event_id=data["last_event_id"],
            updated_at=data["updated_at"],
            attribution_version=data["attribution_version"],
            last_document_sequence_number=data["last_document_sequence_number"],
        )
