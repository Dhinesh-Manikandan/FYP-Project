"""Entity-Level Privacy Ledger service (Phase 5C-5D).

Projects committed ``DocumentExposureEvent`` records from the Document-Level
Privacy Ledger into immutable, idempotent ``EntityExposureEvent`` records using
an explicit read-only ``EntityAttributionResolver``.

Key invariants:
- The Document Ledger is authoritative for screened disclosure events. This
  service NEVER ingests ``ScreeningResult`` or ``PolicyDecision`` directly.
- Never infers attribute ownership from evidence-level ``entity_ids``.
- ``CONFIRMED`` entities aggregate by canonical ``entity_id`` (representing
  vocabulary-level concepts under Kaggle v2, NOT individual patients).
- ``PROVISIONAL`` entities (e.g., ``DOCTOR``, ``HOSPITAL``) are partitioned
  separately and never merged into ``CONFIRMED`` state.
- ``AMBIGUOUS`` and ``UNLINKED`` occurrences stay at occurrence scope only.
- ``UNATTRIBUTED`` events (including the 9 non-entity metadata columns) remain
  in the event log only and never create entity exposure state.
- ``get_entity_state()`` returns ``CONFIRMED`` state only by default.
- Application-level exposure tracking only; NOT a formal Differential Privacy
  implementation and provides NO (epsilon, delta)-DP guarantee.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Callable, Iterable

from multirag.privacy.models import AttributeExposureContext, EntityLinkStatus

from .attribution import EntityAttributionResolver
from .models import (
    AttributeEntityAttribution,
    EntityExposureEvent,
    EntityExposureState,
    EntityLedgerManifest,
    OCCURRENCE_ONLY_STATUSES,
    derive_entity_event_id,
)
from .storage import EntityLedgerStore
from ..document_ledger.models import (
    DocumentExposureEvent,
    ExposureCostModel,
    IdempotencyConflictError,
    ZeroExposureCostModel,
    normalize_utc_timestamp,
    require_non_empty_str,
)
from ..document_ledger.storage import DocumentLedgerStore


class EntityPrivacyLedger:
    """Service projecting document exposure events into partitioned entity state."""

    def __init__(
        self,
        store: EntityLedgerStore,
        resolver: EntityAttributionResolver,
        *,
        cost_model: ExposureCostModel | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._store = store
        self._resolver = resolver
        self._cost_model: ExposureCostModel = (
            cost_model if cost_model is not None else ZeroExposureCostModel()
        )
        self._clock: Callable[[], datetime] = (
            clock if clock is not None else lambda: datetime.now(timezone.utc)
        )

    @property
    def store(self) -> EntityLedgerStore:
        """Expose the backing ``EntityLedgerStore``."""
        return self._store

    @property
    def resolver(self) -> EntityAttributionResolver:
        """Expose the backing read-only ``EntityAttributionResolver``."""
        return self._resolver

    def _fallback_unattributed(
        self,
        doc_event: DocumentExposureEvent,
    ) -> AttributeEntityAttribution:
        if doc_event.source_record_id is None:
            return AttributeEntityAttribution(
                dataset_version=doc_event.dataset_version,
                source_record_id=None,
                source_attribute=doc_event.attribute,
                occurrence_id=None,
                entity_id=None,
                entity_type=None,
                link_status="UNATTRIBUTED",
                link_method=None,
                resolution_status="MISSING_SOURCE_RECORD_ID",
            )
        return AttributeEntityAttribution(
            dataset_version=doc_event.dataset_version,
            source_record_id=doc_event.source_record_id,
            source_attribute=doc_event.attribute,
            occurrence_id=None,
            entity_id=None,
            entity_type=None,
            link_status="UNATTRIBUTED",
            link_method=None,
            resolution_status="NO_OCCURRENCE",
        )

    def record_document_events(
        self,
        document_events: Iterable[DocumentExposureEvent],
        *,
        recorded_at: str | datetime | None = None,
    ) -> tuple[EntityExposureEvent, ...]:
        """Project committed ``DocumentExposureEvent`` records idempotently.

        Per-document-event idempotency allows full document-log replay even
        after additional document events have arrived: already-projected
        document events are verified for payload identity and skipped, while
        unprojected document events are appended sequentially. Reusing an
        existing ``source_document_event_id`` with a different attribution
        payload or attribution count raises ``IdempotencyConflictError`` before
        any write occurs.
        """
        incoming_docs = tuple(document_events)
        if not incoming_docs:
            return ()

        for doc_event in incoming_docs:
            if not isinstance(doc_event, DocumentExposureEvent):
                raise TypeError(
                    "record_document_events requires DocumentExposureEvent instances "
                    "(never ScreeningResult or PolicyDecision), "
                    f"got {type(doc_event).__name__}."
                )

        timestamp = normalize_utc_timestamp(
            recorded_at if recorded_at is not None else self._clock(),
            "recorded_at",
        )

        # Group candidate events by source_document_event_id to verify
        # per-source-event idempotency without blocking catch-up replays.
        ordered_candidates: list[EntityExposureEvent] = []
        candidates_by_doc_id: dict[str, list[EntityExposureEvent]] = defaultdict(list)
        doc_max_seq = max(event.sequence_number for event in incoming_docs)

        seen_doc_ids: set[str] = set()
        placeholder_seq = self._store.next_sequence_number()
        for doc_event in incoming_docs:
            if doc_event.event_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_event.event_id)

            attributions = self._resolver.resolve(
                doc_event.dataset_version,
                doc_event.source_record_id,
                doc_event.attribute,
            )
            if not attributions:
                attributions = (self._fallback_unattributed(doc_event),)

            delta = float(
                self._cost_model.compute_delta(
                    attribute=doc_event.attribute,
                    applied_action=doc_event.applied_action,
                    released_in_response=doc_event.released_in_response,
                    value_was_missing=doc_event.value_was_missing,
                )
            )
            for idx, attr in enumerate(attributions):
                candidate = EntityExposureEvent(
                    event_id=derive_entity_event_id(doc_event.event_id, idx),
                    source_document_event_id=doc_event.event_id,
                    sequence_number=placeholder_seq,
                    recorded_at=timestamp,
                    dataset_version=doc_event.dataset_version,
                    document_id=doc_event.document_id,
                    source_record_id=doc_event.source_record_id,
                    chunk_id=doc_event.chunk_id,
                    occurrence_id=attr.occurrence_id,
                    entity_id=attr.entity_id,
                    entity_type=attr.entity_type,
                    link_status=attr.link_status,
                    link_method=attr.link_method,
                    resolution_status=attr.resolution_status,
                    attribute=doc_event.attribute,
                    applied_action=doc_event.applied_action,
                    released_in_response=doc_event.released_in_response,
                    value_was_missing=doc_event.value_was_missing,
                    exposure_delta=delta,
                    session_id=doc_event.session_id,
                    turn_id=doc_event.turn_id,
                    source_attribution_mode=doc_event.source_attribution_mode,
                )
                placeholder_seq += 1
                ordered_candidates.append(candidate)
                candidates_by_doc_id[doc_event.event_id].append(candidate)

        resolved_results: dict[str, EntityExposureEvent] = {}
        to_append: list[EntityExposureEvent] = []
        next_seq = self._store.next_sequence_number()

        for doc_event_id, group in candidates_by_doc_id.items():
            matched: list[EntityExposureEvent] = []
            missing = 0
            for candidate in group:
                prior = self._store.get_event(candidate.event_id)
                if prior is not None:
                    if prior.idempotency_payload() != candidate.idempotency_payload():
                        raise IdempotencyConflictError(
                            f"Idempotency conflict for source_document_event_id "
                            f"{doc_event_id!r} at event_id {candidate.event_id!r}: "
                            "attribution or event payload differs from committed history."
                        )
                    matched.append(prior)
                else:
                    missing += 1

            if matched and missing > 0:
                raise IdempotencyConflictError(
                    f"Idempotency conflict for source_document_event_id "
                    f"{doc_event_id!r}: attribution count differs from committed history."
                )

            if len(matched) == len(group):
                extra = self._store.get_event(
                    derive_entity_event_id(doc_event_id, len(group))
                )
                if extra is not None:
                    raise IdempotencyConflictError(
                        f"Idempotency conflict for source_document_event_id "
                        f"{doc_event_id!r}: committed history contains additional "
                        f"attribution event(s) beyond index {len(group) - 1}."
                    )
                for prior in matched:
                    resolved_results[prior.event_id] = prior
            else:
                for candidate in group:
                    sequenced = EntityExposureEvent(
                        **{**candidate.to_dict(), "sequence_number": next_seq}
                    )
                    next_seq += 1
                    to_append.append(sequenced)
                    resolved_results[sequenced.event_id] = sequenced

        if to_append:
            self._store.append_events(
                to_append,
                attribution_version=self._resolver.attribution_version,
                last_document_sequence_number=doc_max_seq,
            )

        return tuple(
            resolved_results[candidate.event_id] for candidate in ordered_candidates
        )

    def replay_from_document_store(
        self,
        document_store: DocumentLedgerStore,
        *,
        full_replay: bool = False,
        recorded_at: str | datetime | None = None,
    ) -> tuple[EntityExposureEvent, ...]:
        """Project unprojected (or all) committed events from ``document_store``.

        Uses ``manifest.last_document_sequence_number`` as the incremental
        catch-up watermark when ``full_replay=False``. Setting
        ``full_replay=True`` replays the entire document event log safely and
        idempotently with zero duplicates.
        """
        all_doc_events = document_store.list_events()
        if not all_doc_events:
            return ()

        if full_replay:
            selected = all_doc_events
        else:
            watermark = self.load_manifest().last_document_sequence_number
            selected = tuple(
                event for event in all_doc_events if event.sequence_number > watermark
            )

        if not selected:
            return ()

        return self.record_document_events(selected, recorded_at=recorded_at)

    def get_entity_state(
        self,
        entity_id: str,
        *,
        dataset_version: str,
    ) -> EntityExposureState:
        """Return ``CONFIRMED`` canonical entity state only (empty if unseen).

        Never merges or returns ``PROVISIONAL`` state; use
        ``get_provisional_state()`` for provisional entities.
        """
        clean_version = require_non_empty_str(dataset_version, "dataset_version")
        clean_entity_id = require_non_empty_str(entity_id, "entity_id")
        state = self._store.get_state(
            dataset_version=clean_version,
            link_status="CONFIRMED",
            state_key=clean_entity_id,
        )
        if state is None:
            return EntityExposureState.empty(
                dataset_version=clean_version,
                link_status="CONFIRMED",
                state_key=clean_entity_id,
                entity_id=clean_entity_id,
            )
        return state

    def get_provisional_state(
        self,
        entity_id: str,
        *,
        dataset_version: str,
    ) -> EntityExposureState:
        """Return ``PROVISIONAL`` entity state only (kept separate from ``CONFIRMED``)."""
        clean_version = require_non_empty_str(dataset_version, "dataset_version")
        clean_entity_id = require_non_empty_str(entity_id, "entity_id")
        state = self._store.get_state(
            dataset_version=clean_version,
            link_status="PROVISIONAL",
            state_key=clean_entity_id,
        )
        if state is None:
            return EntityExposureState.empty(
                dataset_version=clean_version,
                link_status="PROVISIONAL",
                state_key=clean_entity_id,
                entity_id=clean_entity_id,
            )
        return state

    def get_occurrence_state(
        self,
        occurrence_id: str,
        *,
        dataset_version: str,
        link_status: str,
    ) -> EntityExposureState:
        """Return occurrence-scoped state for ``AMBIGUOUS`` or ``UNLINKED`` entries."""
        clean_version = require_non_empty_str(dataset_version, "dataset_version")
        clean_occ_id = require_non_empty_str(occurrence_id, "occurrence_id")
        clean_status = require_non_empty_str(link_status, "link_status")
        if clean_status not in OCCURRENCE_ONLY_STATUSES:
            raise ValueError(
                f"link_status must be one of {sorted(OCCURRENCE_ONLY_STATUSES)}, "
                f"got {clean_status!r}."
            )
        state = self._store.get_state(
            dataset_version=clean_version,
            link_status=clean_status,
            state_key=clean_occ_id,
        )
        if state is None:
            return EntityExposureState.empty(
                dataset_version=clean_version,
                link_status=clean_status,
                state_key=clean_occ_id,
                entity_id=None,
            )
        return state

    def build_attribute_contexts(
        self,
        dataset_version: str,
        source_record_id: str | None,
        attributes: Iterable[str],
        *,
        policy_canonicalizer: Callable[[str], str] | None = None,
    ) -> dict[str, AttributeExposureContext]:
        """Build read-only per-attribute entity exposure contexts.

        Resolves each requested attribute strictly from persisted
        ``EntityOccurrence`` ownership via ``self._resolver.resolve()`` and
        reads only the matching partitioned state:
        - ``CONFIRMED`` -> ``get_entity_state()`` (vocabulary concept only;
          never treated as individual patient identity)
        - ``PROVISIONAL`` -> ``get_provisional_state()``
        - ``AMBIGUOUS`` / ``UNLINKED`` -> ``get_occurrence_state()``
        - ``UNATTRIBUTED`` / missing / multi-match -> empty unattributed context

        Never writes to the Entity Ledger and never borrows another
        attribute's entity history. Pass ``policy_canonicalizer`` (e.g.,
        ``lambda name: policy.get_attribute_rule(name)[0].name``) to resolve
        policy aliases deterministically before attribution lookup.
        """
        clean_version = require_non_empty_str(dataset_version, "dataset_version")
        if isinstance(attributes, (str, bytes)):
            raise TypeError(
                "attributes must be an iterable of attribute name strings, "
                f"not {type(attributes).__name__}."
            )

        contexts: dict[str, AttributeExposureContext] = {}
        for attr_name in attributes:
            clean_attr = require_non_empty_str(attr_name, "attribute")
            lookup_attr = (
                require_non_empty_str(
                    policy_canonicalizer(clean_attr),
                    "canonicalized attribute",
                )
                if policy_canonicalizer is not None
                else clean_attr
            )
            attributions = self._resolver.resolve(
                clean_version, source_record_id, lookup_attr
            )
            if len(attributions) != 1:
                res_status = (
                    "MULTI_MATCH_AMBIGUOUS"
                    if len(attributions) > 1
                    else "NO_OCCURRENCE"
                )
                contexts[clean_attr] = AttributeExposureContext(
                    occurrence_id=None,
                    entity_id=None,
                    entity_type=None,
                    link_status=None,
                    resolution_status=res_status,
                    entity_exposure=0.0,
                    previously_disclosed_attributes=frozenset(),
                )
                continue

            attribution = attributions[0]
            if (
                attribution.link_status == "UNATTRIBUTED"
                or attribution.resolution_status != "RESOLVED"
            ):
                contexts[clean_attr] = AttributeExposureContext(
                    occurrence_id=None,
                    entity_id=None,
                    entity_type=None,
                    link_status=None,
                    resolution_status=attribution.resolution_status,
                    entity_exposure=0.0,
                    previously_disclosed_attributes=frozenset(),
                )
                continue

            if attribution.link_status == "CONFIRMED":
                assert attribution.entity_id is not None
                state = self.get_entity_state(
                    attribution.entity_id,
                    dataset_version=clean_version,
                )
                contexts[clean_attr] = AttributeExposureContext(
                    occurrence_id=attribution.occurrence_id,
                    entity_id=attribution.entity_id,
                    entity_type=attribution.entity_type,
                    link_status=EntityLinkStatus.CONFIRMED,
                    resolution_status=attribution.resolution_status,
                    entity_exposure=state.cumulative_exposure,
                    previously_disclosed_attributes=state.released_attributes,
                )
            elif attribution.link_status == "PROVISIONAL":
                assert attribution.entity_id is not None
                state = self.get_provisional_state(
                    attribution.entity_id,
                    dataset_version=clean_version,
                )
                contexts[clean_attr] = AttributeExposureContext(
                    occurrence_id=attribution.occurrence_id,
                    entity_id=attribution.entity_id,
                    entity_type=attribution.entity_type,
                    link_status=EntityLinkStatus.PROVISIONAL,
                    resolution_status=attribution.resolution_status,
                    entity_exposure=state.cumulative_exposure,
                    previously_disclosed_attributes=state.released_attributes,
                )
            else:
                assert attribution.occurrence_id is not None
                state = self.get_occurrence_state(
                    attribution.occurrence_id,
                    dataset_version=clean_version,
                    link_status=attribution.link_status,
                )
                contexts[clean_attr] = AttributeExposureContext(
                    occurrence_id=attribution.occurrence_id,
                    entity_id=None,
                    entity_type=attribution.entity_type,
                    link_status=EntityLinkStatus(attribution.link_status),
                    resolution_status=attribution.resolution_status,
                    entity_exposure=state.cumulative_exposure,
                    previously_disclosed_attributes=state.released_attributes,
                )

        return contexts

    def get_history(
        self,
        *,
        entity_id: str | None = None,
        dataset_version: str | None = None,
        link_status: str | None = None,
        occurrence_id: str | None = None,
        released_only: bool = False,
    ) -> tuple[EntityExposureEvent, ...]:
        """Return ordered entity exposure audit events matching optional filters."""
        return self._store.list_events(
            entity_id=entity_id,
            dataset_version=dataset_version,
            link_status=link_status,
            occurrence_id=occurrence_id,
            released_only=released_only,
        )

    def list_states(
        self,
        *,
        dataset_version: str | None = None,
        link_status: str | None = None,
    ) -> tuple[EntityExposureState, ...]:
        """Return materialized entity states matching optional filters."""
        return self._store.list_states(
            dataset_version=dataset_version,
            link_status=link_status,
        )

    def rebuild_states(
        self,
        *,
        last_document_sequence_number: int | None = None,
    ) -> dict[tuple[str, str, str], EntityExposureState]:
        """Rebuild derived entity state snapshot and manifest from the event log."""
        return self._store.rebuild_states(
            attribution_version=self._resolver.attribution_version,
            last_document_sequence_number=last_document_sequence_number,
        )

    def load_manifest(self) -> EntityLedgerManifest:
        """Load the current entity ledger manifest."""
        return self._store.load_manifest()
