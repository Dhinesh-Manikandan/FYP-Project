"""Storage protocol and JSONL backend for the Entity-Level Privacy Ledger (Phase 5C).

Persistence layout under ``output_dir`` (default ``data/artifacts/entity_ledger/``):
- ``entity_exposure_events.jsonl`` — append-only source-of-truth event log.
- ``entity_exposure_state.jsonl`` — rebuildable materialized state snapshot
  (excludes ``UNATTRIBUTED`` events; partitions ``PROVISIONAL`` separately from
  ``CONFIRMED``; keeps ``AMBIGUOUS`` / ``UNLINKED`` at occurrence scope).
- ``manifest.json`` — schema version, counts, ``attribution_version``, and
  ``last_document_sequence_number`` watermark.

Guarantees & boundaries:
- Does NOT reuse ``JsonlEntityStore`` (which is a full-snapshot replacement
  store for entity extraction outputs).
- Individual file writes use temp-file staging + ``flush`` + ``fsync`` +
  ``os.replace``.
- **No multi-file transactional atomicity is claimed.** If derived state or
  manifest persistence fails after committing ``entity_exposure_events.jsonl``,
  ``DerivedStatePersistenceError`` is raised without rolling back committed
  events, and ``rebuild_states()`` recovers derived files deterministically.
- **Single-writer limitation:** concurrent writers require a transactional
  database backend (e.g., PostgreSQL).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .models import (
    EntityExposureEvent,
    EntityExposureState,
    EntityLedgerManifest,
)
from ..document_ledger.models import (
    DerivedStatePersistenceError,
    IdempotencyConflictError,
    LedgerError,
    SCHEMA_VERSION,
    require_non_empty_str,
)

DEFAULT_ENTITY_LEDGER_DIR = Path("data") / "artifacts" / "entity_ledger"
ENTITY_EVENTS_FILENAME = "entity_exposure_events.jsonl"
ENTITY_STATES_FILENAME = "entity_exposure_state.jsonl"
ENTITY_MANIFEST_FILENAME = "manifest.json"


def fold_entity_events_to_states(
    events: Sequence[EntityExposureEvent],
) -> dict[tuple[str, str, str], EntityExposureState]:
    """Deterministically fold ordered entity events into partitioned states.

    ``UNATTRIBUTED`` events remain in the event log only and never create a
    state entry.
    """
    states: dict[tuple[str, str, str], EntityExposureState] = {}
    ordered = sorted(events, key=lambda event: event.sequence_number)
    for event in ordered:
        key = event.composite_state_key
        if key is None:
            continue
        current = states.get(key)
        if current is None:
            current = EntityExposureState.empty(
                dataset_version=event.dataset_version,
                link_status=event.link_status,
                state_key=key[2],
                entity_id=event.entity_id,
                entity_type=event.entity_type,
            )
        states[key] = current.apply_event(event)
    return dict(sorted(states.items(), key=lambda item: item[0]))


def _build_entity_manifest(
    events: Sequence[EntityExposureEvent],
    states: Mapping[tuple[str, str, str], EntityExposureState],
    *,
    attribution_version: str,
    last_document_sequence_number: int,
) -> EntityLedgerManifest:
    if not events:
        return EntityLedgerManifest.empty(
            attribution_version=attribution_version,
        )
    last_event = max(events, key=lambda event: event.sequence_number)
    return EntityLedgerManifest(
        schema_version=SCHEMA_VERSION,
        store_type="jsonl_entity_ledger",
        event_count=len(events),
        state_count=len(states),
        last_sequence_number=last_event.sequence_number,
        last_event_id=last_event.event_id,
        updated_at=last_event.recorded_at,
        attribution_version=attribution_version,
        last_document_sequence_number=last_document_sequence_number,
    )


class EntityLedgerStore(Protocol):
    """Storage-agnostic contract for entity-level exposure event persistence."""

    def append_events(
        self,
        events: Sequence[EntityExposureEvent],
        *,
        attribution_version: str,
        last_document_sequence_number: int | None = None,
    ) -> int:
        """Persist entity events idempotently; return count newly committed."""

    def next_sequence_number(self) -> int:
        """Return the next monotonic 1-based sequence number."""

    def get_event(self, event_id: str) -> EntityExposureEvent | None:
        """Return the event with ``event_id``, or None."""

    def get_state(
        self,
        *,
        dataset_version: str,
        link_status: str,
        state_key: str,
    ) -> EntityExposureState | None:
        """Return state for ``(dataset_version, link_status, state_key)``."""

    def list_events(
        self,
        *,
        entity_id: str | None = None,
        dataset_version: str | None = None,
        link_status: str | None = None,
        occurrence_id: str | None = None,
        released_only: bool = False,
    ) -> tuple[EntityExposureEvent, ...]:
        """Return persisted entity events ordered by ``sequence_number``."""

    def list_states(
        self,
        *,
        dataset_version: str | None = None,
        link_status: str | None = None,
    ) -> tuple[EntityExposureState, ...]:
        """Return materialized entity states ordered by composite key."""

    def rebuild_states(
        self,
        *,
        attribution_version: str | None = None,
        last_document_sequence_number: int | None = None,
    ) -> dict[tuple[str, str, str], EntityExposureState]:
        """Rebuild derived state and manifest from the event-log source of truth."""

    def load_manifest(self) -> EntityLedgerManifest:
        """Load and validate the persisted entity ledger manifest."""


class JsonlEntityLedgerStore:
    """Single-writer JSONL implementation of ``EntityLedgerStore``."""

    def __init__(
        self,
        output_dir: str | Path = DEFAULT_ENTITY_LEDGER_DIR,
        *,
        default_attribution_version: str = "uninitialized",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.default_attribution_version = require_non_empty_str(
            default_attribution_version, "default_attribution_version"
        )

    @property
    def events_path(self) -> Path:
        return self.output_dir / ENTITY_EVENTS_FILENAME

    @property
    def states_path(self) -> Path:
        return self.output_dir / ENTITY_STATES_FILENAME

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / ENTITY_MANIFEST_FILENAME

    def _atomic_write_jsonl(
        self,
        target_path: Path,
        items: Sequence[Any],
    ) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self.output_dir,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                for item in items:
                    line = json.dumps(
                        item.to_dict(),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    handle.write(f"{line}\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _atomic_write_json(
        self,
        target_path: Path,
        payload: Mapping[str, Any],
    ) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self.output_dir,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _load_events_internal(self) -> list[EntityExposureEvent]:
        if not self.events_path.exists():
            return []
        events: list[EntityExposureEvent] = []
        seen_ids: set[str] = set()
        seen_seqs: set[int] = set()
        with self.events_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                context = f"{ENTITY_EVENTS_FILENAME}:{line_num}"
                try:
                    data = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise LedgerError(
                        f"Corrupted JSON at {context}: {exc.msg}."
                    ) from exc
                event = EntityExposureEvent.from_dict(data, context=context)
                if event.event_id in seen_ids:
                    raise LedgerError(
                        f"Duplicate event_id {event.event_id!r} detected at {context}."
                    )
                if event.sequence_number in seen_seqs:
                    raise LedgerError(
                        f"Duplicate sequence_number {event.sequence_number} "
                        f"detected at {context}."
                    )
                seen_ids.add(event.event_id)
                seen_seqs.add(event.sequence_number)
                events.append(event)
        events.sort(key=lambda item: item.sequence_number)
        return events

    def _load_states_internal(
        self,
    ) -> dict[tuple[str, str, str], EntityExposureState]:
        if not self.states_path.exists():
            return {}
        states: dict[tuple[str, str, str], EntityExposureState] = {}
        with self.states_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                context = f"{ENTITY_STATES_FILENAME}:{line_num}"
                try:
                    data = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise LedgerError(
                        f"Corrupted JSON at {context}. Run rebuild_states() to recover."
                    ) from exc
                state = EntityExposureState.from_dict(data, context=context)
                key = state.composite_key
                if key in states:
                    raise LedgerError(
                        f"Duplicate state key {key!r} detected at {context}. "
                        "Run rebuild_states() to recover."
                    )
                states[key] = state
        return dict(sorted(states.items(), key=lambda item: item[0]))

    def _try_existing_manifest(self) -> EntityLedgerManifest | None:
        if not self.manifest_path.exists():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return EntityLedgerManifest.from_dict(
                data, context=ENTITY_MANIFEST_FILENAME
            )
        except Exception:
            return None

    def _write_states_file(
        self,
        states: Mapping[tuple[str, str, str], EntityExposureState],
    ) -> None:
        ordered = [states[key] for key in sorted(states)]
        self._atomic_write_jsonl(self.states_path, ordered)

    def _write_manifest_file(
        self,
        manifest: EntityLedgerManifest,
    ) -> None:
        self._atomic_write_json(self.manifest_path, manifest.to_dict())

    def _write_derived_files(
        self,
        events: Sequence[EntityExposureEvent],
        *,
        attribution_version: str,
        last_document_sequence_number: int,
    ) -> dict[tuple[str, str, str], EntityExposureState]:
        states = fold_entity_events_to_states(events)
        manifest = _build_entity_manifest(
            events,
            states,
            attribution_version=attribution_version,
            last_document_sequence_number=last_document_sequence_number,
        )
        self._write_states_file(states)
        self._write_manifest_file(manifest)
        return states

    def next_sequence_number(self) -> int:
        events = self._load_events_internal()
        if not events:
            return 1
        return events[-1].sequence_number + 1

    def get_event(self, event_id: str) -> EntityExposureEvent | None:
        clean_id = require_non_empty_str(event_id, "event_id")
        for event in self._load_events_internal():
            if event.event_id == clean_id:
                return event
        return None

    def append_events(
        self,
        events: Sequence[EntityExposureEvent],
        *,
        attribution_version: str,
        last_document_sequence_number: int | None = None,
    ) -> int:
        incoming = tuple(events)
        clean_attr_version = require_non_empty_str(
            attribution_version, "attribution_version"
        )
        if not incoming:
            return 0

        for event in incoming:
            if not isinstance(event, EntityExposureEvent):
                raise TypeError(
                    "events entries must be EntityExposureEvent instances, "
                    f"got {type(event).__name__}."
                )

        batch_seen: set[str] = set()
        for event in incoming:
            if event.event_id in batch_seen:
                raise IdempotencyConflictError(
                    f"Duplicate event_id {event.event_id!r} within incoming batch."
                )
            batch_seen.add(event.event_id)

        existing = self._load_events_internal()
        existing_by_id = {event.event_id: event for event in existing}

        matched_count = 0
        new_events: list[EntityExposureEvent] = []
        for event in incoming:
            prior = existing_by_id.get(event.event_id)
            if prior is not None:
                if prior.idempotency_payload() != event.idempotency_payload():
                    raise IdempotencyConflictError(
                        f"Idempotency conflict for event_id {event.event_id!r}: "
                        "existing entity event content differs from incoming payload."
                    )
                matched_count += 1
            else:
                new_events.append(event)

        if matched_count == len(incoming):
            return 0
        if matched_count > 0:
            raise IdempotencyConflictError(
                "Partial idempotency overlap detected: batch mixes already-committed "
                "event IDs with new event IDs."
            )

        expected_next = existing[-1].sequence_number + 1 if existing else 1
        batch_seqs = [event.sequence_number for event in new_events]
        if len(set(batch_seqs)) != len(batch_seqs):
            raise LedgerError("Duplicate sequence_number within incoming batch.")
        if batch_seqs != sorted(batch_seqs):
            raise LedgerError(
                "Incoming events must have strictly ascending sequence_number values."
            )
        if batch_seqs[0] < expected_next:
            raise LedgerError(
                f"Incoming sequence_number {batch_seqs[0]} must be >= next "
                f"available sequence_number {expected_next}."
            )

        prior_manifest = self._try_existing_manifest()
        prior_watermark = (
            prior_manifest.last_document_sequence_number
            if prior_manifest is not None
            else 0
        )
        new_watermark = (
            max(prior_watermark, last_document_sequence_number)
            if last_document_sequence_number is not None
            else prior_watermark
        )

        # Source-of-truth commit point: replace event log with prior + new lines.
        all_events = [*existing, *new_events]
        self._atomic_write_jsonl(self.events_path, all_events)

        # Derived state & manifest update happens AFTER event log commit.
        try:
            self._write_derived_files(
                all_events,
                attribution_version=clean_attr_version,
                last_document_sequence_number=new_watermark,
            )
        except Exception as exc:
            raise DerivedStatePersistenceError(
                f"Events were committed to {ENTITY_EVENTS_FILENAME}, but updating "
                f"derived state/manifest failed ({type(exc).__name__}: {exc}). "
                "Run rebuild_states() to recover.",
                committed_event_ids=tuple(event.event_id for event in new_events),
                recovery_hint=(
                    "Events were committed to entity_exposure_events.jsonl; "
                    "run rebuild_states() to recover derived state and manifest."
                ),
            ) from exc

        return len(new_events)

    def get_state(
        self,
        *,
        dataset_version: str,
        link_status: str,
        state_key: str,
    ) -> EntityExposureState | None:
        clean_version = require_non_empty_str(dataset_version, "dataset_version")
        clean_status = require_non_empty_str(link_status, "link_status")
        clean_key = require_non_empty_str(state_key, "state_key")
        return self._load_states_internal().get(
            (clean_version, clean_status, clean_key)
        )

    def list_events(
        self,
        *,
        entity_id: str | None = None,
        dataset_version: str | None = None,
        link_status: str | None = None,
        occurrence_id: str | None = None,
        released_only: bool = False,
    ) -> tuple[EntityExposureEvent, ...]:
        events = self._load_events_internal()
        return tuple(
            event
            for event in events
            if (entity_id is None or event.entity_id == entity_id)
            and (dataset_version is None or event.dataset_version == dataset_version)
            and (link_status is None or event.link_status == link_status)
            and (occurrence_id is None or event.occurrence_id == occurrence_id)
            and (not released_only or event.released_in_response)
        )

    def list_states(
        self,
        *,
        dataset_version: str | None = None,
        link_status: str | None = None,
    ) -> tuple[EntityExposureState, ...]:
        states = self._load_states_internal()
        return tuple(
            state
            for (_ver, _status, _key), state in sorted(states.items())
            if (dataset_version is None or state.dataset_version == dataset_version)
            and (link_status is None or state.link_status == link_status)
        )

    def rebuild_states(
        self,
        *,
        attribution_version: str | None = None,
        last_document_sequence_number: int | None = None,
    ) -> dict[tuple[str, str, str], EntityExposureState]:
        """Deterministically rebuild state snapshot and manifest from event log."""
        events = self._load_events_internal()
        prior_manifest = self._try_existing_manifest()
        resolved_version = (
            require_non_empty_str(attribution_version, "attribution_version")
            if attribution_version is not None
            else (
                prior_manifest.attribution_version
                if prior_manifest is not None
                else self.default_attribution_version
            )
        )
        resolved_watermark = (
            last_document_sequence_number
            if last_document_sequence_number is not None
            else (
                prior_manifest.last_document_sequence_number
                if prior_manifest is not None
                else 0
            )
        )
        return self._write_derived_files(
            events,
            attribution_version=resolved_version,
            last_document_sequence_number=resolved_watermark,
        )

    def load_manifest(self) -> EntityLedgerManifest:
        if not self.manifest_path.exists():
            if not self.events_path.exists():
                return EntityLedgerManifest.empty(
                    attribution_version=self.default_attribution_version
                )
            raise LedgerError(
                f"Missing {ENTITY_MANIFEST_FILENAME} while {ENTITY_EVENTS_FILENAME} "
                "exists. Run rebuild_states() to recover."
            )
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise LedgerError(
                f"Corrupted JSON in {ENTITY_MANIFEST_FILENAME}. "
                "Run rebuild_states() to recover."
            ) from exc
        return EntityLedgerManifest.from_dict(data, context=ENTITY_MANIFEST_FILENAME)
