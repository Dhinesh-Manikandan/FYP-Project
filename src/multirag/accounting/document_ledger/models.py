"""Immutable models and cost-model protocol for the Document-Level Privacy Ledger.

This module implements application-level exposure tracking and audit accounting
for the proposed Multi-RAG architecture. It is NOT a formal Differential Privacy
(DP) implementation:
- No Gaussian or Laplace noise is added.
- No DP-SGD or formal DP mechanism is implemented.
- No (epsilon, delta)-DP guarantee is claimed.
- Heuristic exposure scores and reserved future epsilon fields do NOT constitute
  mathematical privacy guarantees.

Design boundaries:
- Uses Python standard library only; no imports from ``multirag.entities``.
- Never stores raw attribute values, transformed values, original text, or
  matched screening text.
- ``entity_ids`` are preserved verbatim as evidence-level associations; this
  module does not infer attribute-to-entity ownership or aggregate across
  entities.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Mapping, Protocol, Sequence

SCHEMA_VERSION = "1.0.0"

DEFAULT_SOURCE_ATTRIBUTION_MODE = "conservative_literal_match"

PERMITTED_ACTIONS: frozenset[str] = frozenset({"ALLOW", "GENERALIZE"})
BLOCKED_ACTIONS: frozenset[str] = frozenset({"REDACT", "ABSTAIN"})
VALID_APPLIED_ACTIONS: frozenset[str] = PERMITTED_ACTIONS | BLOCKED_ACTIONS

_CANONICAL_ACTION_ORDER: tuple[str, ...] = (
    "ALLOW",
    "GENERALIZE",
    "REDACT",
    "ABSTAIN",
)

_EVENT_REQUIRED_KEYS: tuple[str, ...] = (
    "event_id",
    "sequence_number",
    "recorded_at",
    "dataset_version",
    "document_id",
    "source_record_id",
    "chunk_id",
    "attribute",
    "applied_action",
    "released_in_response",
    "value_was_missing",
    "entity_ids",
    "exposure_delta",
    "session_id",
    "turn_id",
    "source_attribution_mode",
)

_STATE_REQUIRED_KEYS: tuple[str, ...] = (
    "dataset_version",
    "document_id",
    "source_record_ids",
    "chunk_ids",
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

_MANIFEST_REQUIRED_KEYS: tuple[str, ...] = (
    "schema_version",
    "store_type",
    "event_count",
    "state_count",
    "last_sequence_number",
    "last_event_id",
    "updated_at",
    "source_attribution_mode",
)


class LedgerError(ValueError):
    """Base exception for document privacy ledger validation and integrity errors."""


class IdempotencyConflictError(LedgerError):
    """Raised when an idempotency key or event ID is reused with different content."""


class DerivedStatePersistenceError(RuntimeError):
    """Raised when derived state or manifest updates fail AFTER event commit.

    Event-log persistence (``document_exposure_events.jsonl``) is the
    source-of-truth commit point. When this error is raised, the committed
    events are NOT rolled back; callers should recover by invoking
    ``rebuild_states()`` to regenerate derived files from the event log.
    """

    def __init__(
        self,
        message: str,
        *,
        committed_event_ids: Sequence[str],
        recovery_hint: str = (
            "Events were committed to document_exposure_events.jsonl; "
            "run rebuild_states() to recover derived state and manifest."
        ),
    ) -> None:
        super().__init__(message)
        self.committed_event_ids: tuple[str, ...] = tuple(committed_event_ids)
        self.recovery_hint: str = recovery_hint


def require_non_empty_str(value: Any, field_name: str) -> str:
    """Validate that ``value`` is a non-empty, non-whitespace string."""
    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} must be a string, got {type(value).__name__}."
        )
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


def require_optional_non_empty_str(value: Any, field_name: str) -> str | None:
    """Validate that ``value`` is ``None`` or a non-empty string."""
    if value is None:
        return None
    return require_non_empty_str(value, field_name)


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{field_name} must be an integer, got {type(value).__name__}."
        )
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}.")
    return value


def _require_positive_int(value: Any, field_name: str) -> int:
    parsed = _require_non_negative_int(value, field_name)
    if parsed < 1:
        raise ValueError(f"{field_name} must be >= 1, got {parsed}.")
    return parsed


def _require_non_negative_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field_name} must be a number, got {type(value).__name__}."
        )
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    if parsed < 0.0:
        raise ValueError(f"{field_name} must be >= 0.0, got {parsed}.")
    return parsed


def _require_optional_finite_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field_name} must be a number or None, got {type(value).__name__}."
        )
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    return parsed


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(
            f"{field_name} must be a bool, got {type(value).__name__}."
        )
    return value


def _normalize_str_sequence(
    value: Any,
    field_name: str,
    *,
    dedupe: bool = False,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError(
            f"{field_name} must be a sequence of strings, not {type(value).__name__}."
        )
    try:
        items = list(value)
    except TypeError as exc:
        raise TypeError(
            f"{field_name} must be a sequence of strings."
        ) from exc

    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = require_non_empty_str(item, f"{field_name} entry")
        if dedupe:
            if text in seen:
                continue
            seen.add(text)
        normalized.append(text)
    return tuple(normalized)


def normalize_utc_timestamp(
    value: str | datetime,
    field_name: str = "recorded_at",
) -> str:
    """Validate a timezone-aware timestamp and normalize to UTC ISO-8601 (``Z``)."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp.")
        parse_input = f"{stripped[:-1]}+00:00" if stripped.endswith("Z") else stripped
        try:
            dt = datetime.fromisoformat(parse_input)
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must be a valid ISO-8601 timestamp, got {value!r}."
            ) from exc
    else:
        raise TypeError(
            f"{field_name} must be a datetime or ISO-8601 string, "
            f"got {type(value).__name__}."
        )

    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC).")

    utc_dt = dt.astimezone(timezone.utc)
    return utc_dt.isoformat().replace("+00:00", "Z")


def derive_event_id(idempotency_key: str, record_index: int) -> str:
    """Derive a deterministic event ID from ``idempotency_key`` and record order.

    Never uses sensitive healthcare values, transformed values, or raw text.
    Callers must preserve the ordering of ``ScreeningResult.disclosure_records``
    when replaying the same screening operation.
    """
    clean_key = require_non_empty_str(idempotency_key, "idempotency_key")
    clean_idx = _require_non_negative_int(record_index, "record_index")
    payload = json.dumps(
        [clean_key, clean_idx],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()
    return f"EVT_{digest[:24]}"


def _reject_unexpected_keys(
    data: Mapping[str, Any],
    allowed_keys: Sequence[str],
    context: str,
) -> None:
    allowed = set(allowed_keys)
    extra = sorted(str(k) for k in data.keys() if k not in allowed)
    if extra:
        raise LedgerError(
            f"Unexpected field(s) {extra} in {context}; "
            "persisting extra or sensitive fields is forbidden."
        )


def _require_keys(
    data: Mapping[str, Any],
    required_keys: Sequence[str],
    context: str,
) -> None:
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise LedgerError(f"Missing required field(s) {missing} in {context}.")


class ExposureCostModel(Protocol):
    """Protocol for pluggable application-level exposure-delta calculation.

    NOTE: Exposure deltas produced by implementations of this protocol are
    heuristic accounting values for policy gating and audit tracking. They are
    NOT formal Differential Privacy costs or (epsilon, delta)-DP guarantees.
    """

    def compute_delta(
        self,
        *,
        attribute: str,
        applied_action: str,
        released_in_response: bool,
        value_was_missing: bool,
    ) -> float:
        """Return a finite non-negative exposure delta for one evaluated event."""


class ZeroExposureCostModel:
    """Audit-only default cost model returning ``0.0`` for every event."""

    def compute_delta(
        self,
        *,
        attribute: str,
        applied_action: str,
        released_in_response: bool,
        value_was_missing: bool,
    ) -> float:
        del attribute, applied_action, released_in_response, value_was_missing
        return 0.0


@dataclass(frozen=True)
class DocumentExposureEvent:
    """Immutable, append-only audit event derived from one ``DisclosureRecord``.

    Distinguishes evaluated events, policy-permitted actions (``ALLOW`` /
    ``GENERALIZE``), blocked actions (``REDACT`` / ``ABSTAIN``), and actual
    detected releases (``released_in_response=True``). Does NOT persist raw
    values, transformed values, original text, or screening match snippets.

    Mixed-status limitation:
    - ``entity_ids`` are evidence-level associations preserved verbatim from
      ``DisclosureRecord.entity_ids``. They do not establish
      attribute-to-entity ownership and must not be used to infer per-entity
      exposure in this ledger.
    """

    event_id: str
    sequence_number: int
    recorded_at: str
    dataset_version: str
    document_id: str
    source_record_id: str | None
    chunk_id: str | None
    attribute: str
    applied_action: str
    released_in_response: bool
    value_was_missing: bool
    entity_ids: tuple[str, ...] = ()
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
        object.__setattr__(
            self,
            "source_record_id",
            require_optional_non_empty_str(
                self.source_record_id, "source_record_id"
            ),
        )
        object.__setattr__(
            self,
            "chunk_id",
            require_optional_non_empty_str(self.chunk_id, "chunk_id"),
        )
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
            "entity_ids",
            _normalize_str_sequence(self.entity_ids, "entity_ids", dedupe=False),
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
    def document_key(self) -> tuple[str, str]:
        """Composite identity key ``(dataset_version, document_id)``."""
        return (self.dataset_version, self.document_id)

    @property
    def is_blocked(self) -> bool:
        """Return True for ``REDACT`` or ``ABSTAIN`` policy actions."""
        return self.applied_action in BLOCKED_ACTIONS

    @property
    def is_policy_permitted(self) -> bool:
        """Return True for ``ALLOW`` or ``GENERALIZE`` policy actions."""
        return self.applied_action in PERMITTED_ACTIONS

    def idempotency_payload(self) -> dict[str, Any]:
        """Return content fields used to detect idempotency-key conflicts.

        Excludes ``sequence_number`` and ``recorded_at`` so replaying the exact
        same screening operation at a later time remains idempotent. Includes
        ``dataset_version`` and all document/attribute/action/release fields so
        reusing a key with different provenance or content raises a conflict.
        """
        return {
            "dataset_version": self.dataset_version,
            "document_id": self.document_id,
            "source_record_id": self.source_record_id,
            "chunk_id": self.chunk_id,
            "attribute": self.attribute,
            "applied_action": self.applied_action,
            "released_in_response": self.released_in_response,
            "value_was_missing": self.value_was_missing,
            "entity_ids": list(self.entity_ids),
            "exposure_delta": self.exposure_delta,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "source_attribution_mode": self.source_attribution_mode,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize this event to a JSON-compatible dictionary."""
        return {
            "event_id": self.event_id,
            "sequence_number": self.sequence_number,
            "recorded_at": self.recorded_at,
            "dataset_version": self.dataset_version,
            "document_id": self.document_id,
            "source_record_id": self.source_record_id,
            "chunk_id": self.chunk_id,
            "attribute": self.attribute,
            "applied_action": self.applied_action,
            "released_in_response": self.released_in_response,
            "value_was_missing": self.value_was_missing,
            "entity_ids": list(self.entity_ids),
            "exposure_delta": self.exposure_delta,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "source_attribution_mode": self.source_attribution_mode,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        context: str = "document_exposure_events.jsonl",
    ) -> DocumentExposureEvent:
        """Deserialize and strictly validate a stored event JSON object."""
        if not isinstance(data, Mapping):
            raise LedgerError(f"Expected JSON object in {context}.")
        _reject_unexpected_keys(data, _EVENT_REQUIRED_KEYS, context)
        _require_keys(data, _EVENT_REQUIRED_KEYS, context)
        return cls(
            event_id=data["event_id"],
            sequence_number=data["sequence_number"],
            recorded_at=data["recorded_at"],
            dataset_version=data["dataset_version"],
            document_id=data["document_id"],
            source_record_id=data["source_record_id"],
            chunk_id=data["chunk_id"],
            attribute=data["attribute"],
            applied_action=data["applied_action"],
            released_in_response=data["released_in_response"],
            value_was_missing=data["value_was_missing"],
            entity_ids=data["entity_ids"],
            exposure_delta=data["exposure_delta"],
            session_id=data["session_id"],
            turn_id=data["turn_id"],
            source_attribution_mode=data["source_attribution_mode"],
        )


def _normalize_action_counts(raw: Mapping[str, Any] | None) -> Mapping[str, int]:
    counts: dict[str, int] = {action: 0 for action in _CANONICAL_ACTION_ORDER}
    if raw is None:
        return MappingProxyType(counts)
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Mapping):
        raise TypeError("action_counts must be a Mapping[str, int].")
    for key, value in raw.items():
        if key not in VALID_APPLIED_ACTIONS:
            raise ValueError(
                f"Invalid action key {key!r} in action_counts; "
                f"expected one of {sorted(VALID_APPLIED_ACTIONS)}."
            )
        counts[key] = _require_non_negative_int(
            value, f"action_counts[{key!r}]"
        )
    return MappingProxyType(counts)


@dataclass(frozen=True)
class DocumentExposureState:
    """Immutable materialized exposure state for ``(dataset_version, document_id)``.

    Reserved fields (``n_ret``, ``n_ctx``, ``n_align``,
    ``retrieval_epsilon_used``, ``transformation_epsilon_used``,
    ``generation_epsilon_used``, ``normalized_exposure``, ``remaining_budget``)
    accommodate future architecture phases. They are NOT populated from
    screening records and do NOT represent active Differential Privacy charging
    or formal (epsilon, delta)-DP guarantees.
    """

    dataset_version: str
    document_id: str
    source_record_ids: tuple[str, ...] = ()
    chunk_ids: tuple[str, ...] = ()
    event_count: int = 0
    released_event_count: int = 0
    blocked_event_count: int = 0
    released_attributes: frozenset[str] = field(default_factory=frozenset)
    evaluated_attributes: frozenset[str] = field(default_factory=frozenset)
    action_counts: Mapping[str, int] = field(default_factory=dict)
    last_event_id: str | None = None
    last_updated_at: str | None = None
    cumulative_exposure: float = 0.0
    # Reserved future reference-ledger counters (inactive in Phase 4A-4C).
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
        object.__setattr__(
            self,
            "document_id",
            require_non_empty_str(self.document_id, "document_id"),
        )
        object.__setattr__(
            self,
            "source_record_ids",
            _normalize_str_sequence(
                self.source_record_ids, "source_record_ids", dedupe=True
            ),
        )
        object.__setattr__(
            self,
            "chunk_ids",
            _normalize_str_sequence(self.chunk_ids, "chunk_ids", dedupe=True),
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
                normalize_utc_timestamp(
                    self.last_updated_at, "last_updated_at"
                ),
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
    def document_key(self) -> tuple[str, str]:
        """Composite identity key ``(dataset_version, document_id)``."""
        return (self.dataset_version, self.document_id)

    @classmethod
    def empty(
        cls,
        dataset_version: str,
        document_id: str,
    ) -> DocumentExposureState:
        """Return a zero-count initial state for an unseen document."""
        return cls(dataset_version=dataset_version, document_id=document_id)

    def apply_event(self, event: DocumentExposureEvent) -> DocumentExposureState:
        """Fold one validated event into a new immutable state snapshot."""
        if event.document_key != self.document_key:
            raise ValueError(
                f"Cannot apply event for {event.document_key!r} to state for "
                f"{self.document_key!r}."
            )

        source_records = list(self.source_record_ids)
        if (
            event.source_record_id is not None
            and event.source_record_id not in source_records
        ):
            source_records.append(event.source_record_id)

        chunks = list(self.chunk_ids)
        if event.chunk_id is not None and event.chunk_id not in chunks:
            chunks.append(event.chunk_id)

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

        return DocumentExposureState(
            dataset_version=self.dataset_version,
            document_id=self.document_id,
            source_record_ids=tuple(source_records),
            chunk_ids=tuple(chunks),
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
            "document_id": self.document_id,
            "source_record_ids": list(self.source_record_ids),
            "chunk_ids": list(self.chunk_ids),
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
        context: str = "document_exposure_state.jsonl",
    ) -> DocumentExposureState:
        """Deserialize and strictly validate a stored document-state JSON object."""
        if not isinstance(data, Mapping):
            raise LedgerError(f"Expected JSON object in {context}.")
        _reject_unexpected_keys(data, _STATE_REQUIRED_KEYS, context)
        _require_keys(data, _STATE_REQUIRED_KEYS, context)
        return cls(
            dataset_version=data["dataset_version"],
            document_id=data["document_id"],
            source_record_ids=data["source_record_ids"],
            chunk_ids=data["chunk_ids"],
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
class DocumentLedgerManifest:
    """Metadata summary for a persisted document-level privacy ledger store."""

    event_count: int
    state_count: int
    last_sequence_number: int
    last_event_id: str | None
    updated_at: str | None
    schema_version: str = SCHEMA_VERSION
    store_type: str = "jsonl_document_ledger"
    source_attribution_mode: str = DEFAULT_SOURCE_ATTRIBUTION_MODE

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
            self, "event_count", _require_non_negative_int(self.event_count, "event_count")
        )
        object.__setattr__(
            self, "state_count", _require_non_negative_int(self.state_count, "state_count")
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
            "source_attribution_mode",
            require_non_empty_str(
                self.source_attribution_mode, "source_attribution_mode"
            ),
        )

    @classmethod
    def empty(cls) -> DocumentLedgerManifest:
        """Return an empty manifest for an uninitialized ledger store."""
        return cls(
            event_count=0,
            state_count=0,
            last_sequence_number=0,
            last_event_id=None,
            updated_at=None,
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
            "source_attribution_mode": self.source_attribution_mode,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        context: str = "manifest.json",
    ) -> DocumentLedgerManifest:
        """Deserialize and strictly validate a ledger manifest JSON object."""
        if not isinstance(data, Mapping):
            raise LedgerError(f"Expected JSON object in {context}.")
        _reject_unexpected_keys(data, _MANIFEST_REQUIRED_KEYS, context)
        _require_keys(data, _MANIFEST_REQUIRED_KEYS, context)
        return cls(
            schema_version=data["schema_version"],
            store_type=data["store_type"],
            event_count=data["event_count"],
            state_count=data["state_count"],
            last_sequence_number=data["last_sequence_number"],
            last_event_id=data["last_event_id"],
            updated_at=data["updated_at"],
            source_attribution_mode=data["source_attribution_mode"],
        )
