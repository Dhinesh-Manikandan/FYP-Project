"""Document-Level Privacy Ledger service (Phase 4A-4C).

Consumes **only** ``ScreeningResult.disclosure_records`` to record immutable
document-level audit events and maintain rebuildable per-document exposure
state keyed by ``(dataset_version, document_id)``.

Never inspects or persists:
- raw ``PolicyDecision`` objects
- ``protected_values`` or ``sanitized_attributes``
- ``original_text``, ``screened_text``, or ``findings[*].matched_text``
- ``DisclosureRecord.transformed_value`` (including concrete ``GENERALIZE`` values)

Important clarifications:
- This service performs application-level exposure tracking and audit
  accounting. It is NOT a Differential Privacy implementation and provides NO
  formal (epsilon, delta)-DP guarantee.
- ``DisclosureRecord.entity_ids`` are evidence-level associations preserved
  verbatim; this ledger does not infer attribute-to-entity ownership or
  aggregate exposure across entities.
- Callers must preserve the ordering of ``ScreeningResult.disclosure_records``
  when replaying a screening operation with the same ``idempotency_key``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from multirag.privacy.models import ExposureContext, ScreeningResult

from .models import (
    DEFAULT_SOURCE_ATTRIBUTION_MODE,
    DocumentExposureEvent,
    DocumentExposureState,
    DocumentLedgerManifest,
    ExposureCostModel,
    IdempotencyConflictError,
    ZeroExposureCostModel,
    derive_event_id,
    normalize_utc_timestamp,
    require_non_empty_str,
    require_optional_non_empty_str,
)
from .storage import DocumentLedgerStore


class DocumentPrivacyLedger:
    """Service recording disclosure events and querying document exposure state."""

    def __init__(
        self,
        store: DocumentLedgerStore,
        *,
        cost_model: ExposureCostModel | None = None,
        clock: Callable[[], datetime] | None = None,
        source_attribution_mode: str = DEFAULT_SOURCE_ATTRIBUTION_MODE,
    ) -> None:
        self._store = store
        self._cost_model: ExposureCostModel = (
            cost_model if cost_model is not None else ZeroExposureCostModel()
        )
        self._clock: Callable[[], datetime] = (
            clock if clock is not None else lambda: datetime.now(timezone.utc)
        )
        self._source_attribution_mode = require_non_empty_str(
            source_attribution_mode, "source_attribution_mode"
        )

    @property
    def store(self) -> DocumentLedgerStore:
        """Expose the backing ``DocumentLedgerStore``."""
        return self._store

    def record_screening_result(
        self,
        screening_result: ScreeningResult,
        *,
        dataset_version: str,
        idempotency_key: str,
        session_id: str | None = None,
        turn_id: str | None = None,
        recorded_at: str | datetime | None = None,
    ) -> tuple[DocumentExposureEvent, ...]:
        """Record events from ``screening_result.disclosure_records`` idempotently.

        Requires a stable caller-provided ``idempotency_key`` and assumes the
        caller preserves ``disclosure_records`` ordering on retry. Deterministic
        event IDs are derived solely from ``(idempotency_key, record_index)``
        and never from sensitive values.

        If ``idempotency_key`` is replayed with the exact same record sequence,
        dataset version, and provenance fields, no duplicate events are written
        and the originally persisted events are returned. If the key is reused
        with different content, a different batch length, or a different
        ``dataset_version``, ``IdempotencyConflictError`` is raised before any
        write occurs.

        A single ``ScreeningResult`` may contain records from multiple
        documents; each record is recorded independently using its own
        ``applied_action`` and ``released_in_response`` rather than the overall
        ``ScreeningResult.action``.
        """
        if not isinstance(screening_result, ScreeningResult):
            raise TypeError(
                "record_screening_result requires a ScreeningResult instance "
                f"(never a raw PolicyDecision), got {type(screening_result).__name__}."
            )

        clean_version = require_non_empty_str(dataset_version, "dataset_version")
        clean_key = require_non_empty_str(idempotency_key, "idempotency_key")
        clean_session = require_optional_non_empty_str(session_id, "session_id")
        clean_turn = require_optional_non_empty_str(turn_id, "turn_id")
        timestamp = normalize_utc_timestamp(
            recorded_at if recorded_at is not None else self._clock(),
            "recorded_at",
        )

        records = screening_result.disclosure_records
        if not records:
            return ()

        start_seq = self._store.next_sequence_number()
        candidates: list[DocumentExposureEvent] = []
        for idx, record in enumerate(records):
            doc_id = require_non_empty_str(record.document_id, "document_id")
            action_value = record.applied_action.value
            delta = float(
                self._cost_model.compute_delta(
                    attribute=record.attribute,
                    applied_action=action_value,
                    released_in_response=record.released_in_response,
                    value_was_missing=record.value_was_missing,
                )
            )
            candidates.append(
                DocumentExposureEvent(
                    event_id=derive_event_id(clean_key, idx),
                    sequence_number=start_seq + idx,
                    recorded_at=timestamp,
                    dataset_version=clean_version,
                    document_id=doc_id,
                    source_record_id=record.source_record_id,
                    chunk_id=record.chunk_id,
                    attribute=record.attribute,
                    applied_action=action_value,
                    released_in_response=record.released_in_response,
                    value_was_missing=record.value_was_missing,
                    entity_ids=record.entity_ids,
                    exposure_delta=delta,
                    session_id=clean_session,
                    turn_id=clean_turn,
                    source_attribution_mode=self._source_attribution_mode,
                )
            )

        existing_events: list[DocumentExposureEvent] = []
        missing_count = 0
        for candidate in candidates:
            prior = self._store.get_event(candidate.event_id)
            if prior is not None:
                if prior.idempotency_payload() != candidate.idempotency_payload():
                    raise IdempotencyConflictError(
                        f"Idempotency conflict for key {clean_key!r} at "
                        f"event_id {candidate.event_id!r}: existing event content "
                        "differs from incoming payload."
                    )
                existing_events.append(prior)
            else:
                missing_count += 1

        if existing_events and missing_count > 0:
            raise IdempotencyConflictError(
                f"Idempotency conflict for key {clean_key!r}: incoming batch "
                "length or order differs from previously committed events."
            )

        if len(existing_events) == len(candidates):
            extra_event = self._store.get_event(
                derive_event_id(clean_key, len(candidates))
            )
            if extra_event is not None:
                raise IdempotencyConflictError(
                    f"Idempotency conflict for key {clean_key!r}: previously "
                    "committed batch contains additional event(s) beyond "
                    f"index {len(candidates) - 1}."
                )
            return tuple(existing_events)

        self._store.append_events(candidates)
        return tuple(candidates)

    def get_document_state(
        self,
        document_id: str,
        *,
        dataset_version: str,
    ) -> DocumentExposureState:
        """Return persisted state for ``(dataset_version, document_id)`` or empty state."""
        clean_version = require_non_empty_str(dataset_version, "dataset_version")
        clean_doc_id = require_non_empty_str(document_id, "document_id")
        state = self._store.get_state(clean_doc_id, dataset_version=clean_version)
        if state is None:
            return DocumentExposureState.empty(clean_version, clean_doc_id)
        return state

    def get_exposure_context(
        self,
        document_id: str,
        *,
        dataset_version: str,
        entity_exposure: float = 0.0,
        turn_count: int = 0,
    ) -> ExposureContext:
        """Build a read-only ``ExposureContext`` from persisted document state.

        Passes only actually released attributes (``released_attributes``) into
        ``previously_disclosed_attributes``; unused policy-permitted or blocked
        attributes are never included. Under the default
        ``ZeroExposureCostModel``, ``document_exposure`` remains ``0.0``.
        """
        state = self.get_document_state(
            document_id, dataset_version=dataset_version
        )
        return ExposureContext(
            document_exposure=state.cumulative_exposure,
            entity_exposure=entity_exposure,
            turn_count=turn_count,
            previously_disclosed_attributes=state.released_attributes,
        )

    def get_history(
        self,
        document_id: str | None = None,
        *,
        dataset_version: str | None = None,
        released_only: bool = False,
    ) -> tuple[DocumentExposureEvent, ...]:
        """Return ordered audit events matching the optional filters."""
        return self._store.list_events(
            document_id,
            dataset_version=dataset_version,
            released_only=released_only,
        )

    def list_states(
        self,
        *,
        dataset_version: str | None = None,
    ) -> tuple[DocumentExposureState, ...]:
        """Return materialized document exposure states."""
        return self._store.list_states(dataset_version=dataset_version)

    def rebuild_states(self) -> dict[tuple[str, str], DocumentExposureState]:
        """Rebuild derived state snapshots and manifest from the event log."""
        return self._store.rebuild_states()

    def load_manifest(self) -> DocumentLedgerManifest:
        """Load the current ledger manifest."""
        return self._store.load_manifest()
