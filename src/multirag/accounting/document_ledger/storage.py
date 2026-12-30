"""Storage protocol and JSONL backend for the Document-Level Privacy Ledger.

Architecture & guarantees:
- ``DocumentLedgerStore`` is a storage-agnostic ``Protocol`` so this temporary
  JSONL store can be replaced later with a transactional database backend
  (e.g., PostgreSQL) without changing ledger callers.
- Does NOT reuse ``JsonlEntityStore`` directly because entity storage is a
  full-snapshot replacement store with sibling backup rotation, whereas this
  ledger is logically append-oriented.

Persistence semantics (``JsonlDocumentLedgerStore``):
- ``document_exposure_events.jsonl`` is the **source-of-truth commit point**.
- ``document_exposure_state.jsonl`` and ``manifest.json`` are rebuildable
  derived artifacts updated in a separate step after the event log is committed.
- Each file update is staged to a temporary file in ``output_dir``, flushed,
  ``fsync``ed, and atomically replaced with ``os.replace`` so individual files
  are not left torn on write failure.
- **No multi-file transactional atomicity is claimed.** If derived state or
  manifest persistence fails after the event log has been replaced, the event
  commit is NOT rolled back; ``DerivedStatePersistenceError`` is raised so
  callers can recover cleanly via ``rebuild_states()``.
- **Single-writer limitation:** ``JsonlDocumentLedgerStore`` is intended for
  single-writer development and evaluation workflows. Concurrent multi-writer
  deployments require a transactional database backend.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .models import (
    DEFAULT_SOURCE_ATTRIBUTION_MODE,
    DerivedStatePersistenceError,
    DocumentExposureEvent,
    DocumentExposureState,
    DocumentLedgerManifest,
    IdempotencyConflictError,
    LedgerError,
    SCHEMA_VERSION,
    require_non_empty_str,
)

DEFAULT_DOCUMENT_LEDGER_DIR = Path("data") / "artifacts" / "document_ledger"
EVENTS_FILENAME = "document_exposure_events.jsonl"
STATES_FILENAME = "document_exposure_state.jsonl"
MANIFEST_FILENAME = "manifest.json"


def fold_events_to_states(
    events: Sequence[DocumentExposureEvent],
) -> dict[tuple[str, str], DocumentExposureState]:
    """Deterministically fold ordered events into document exposure states."""
    states: dict[tuple[str, str], DocumentExposureState] = {}
    ordered = sorted(events, key=lambda event: event.sequence_number)
    for event in ordered:
        key = event.document_key
        current = states.get(key)
        if current is None:
            current = DocumentExposureState.empty(
                dataset_version=event.dataset_version,
                document_id=event.document_id,
            )
        states[key] = current.apply_event(event)
    return dict(sorted(states.items(), key=lambda item: item[0]))


def _build_manifest(
    events: Sequence[DocumentExposureEvent],
    states: Mapping[tuple[str, str], DocumentExposureState],
    *,
    source_attribution_mode: str = DEFAULT_SOURCE_ATTRIBUTION_MODE,
) -> DocumentLedgerManifest:
    if not events:
        return DocumentLedgerManifest.empty()
    last_event = max(events, key=lambda event: event.sequence_number)
    return DocumentLedgerManifest(
        schema_version=SCHEMA_VERSION,
        store_type="jsonl_document_ledger",
        event_count=len(events),
        state_count=len(states),
        last_sequence_number=last_event.sequence_number,
        last_event_id=last_event.event_id,
        updated_at=last_event.recorded_at,
        source_attribution_mode=source_attribution_mode,
    )


class DocumentLedgerStore(Protocol):
    """Storage-agnostic contract for document-level exposure event persistence."""

    def append_event(self, event: DocumentExposureEvent) -> bool:
        """Persist one event; return False on exact idempotent replay."""

    def append_events(self, events: Sequence[DocumentExposureEvent]) -> int:
        """Persist a batch of events; return count of newly committed events."""

    def next_sequence_number(self) -> int:
        """Return the next monotonic 1-based event sequence number."""

    def get_event(self, event_id: str) -> DocumentExposureEvent | None:
        """Return the persisted event matching ``event_id``, or None."""

    def get_state(
        self,
        document_id: str,
        *,
        dataset_version: str,
    ) -> DocumentExposureState | None:
        """Return materialized state for ``(dataset_version, document_id)``."""

    def list_events(
        self,
        document_id: str | None = None,
        *,
        dataset_version: str | None = None,
        released_only: bool = False,
    ) -> tuple[DocumentExposureEvent, ...]:
        """Return persisted events ordered by ``sequence_number``."""

    def list_states(
        self,
        *,
        dataset_version: str | None = None,
    ) -> tuple[DocumentExposureState, ...]:
        """Return materialized document states ordered by composite key."""

    def rebuild_states(self) -> dict[tuple[str, str], DocumentExposureState]:
        """Rebuild derived state and manifest from the event-log source of truth."""

    def load_manifest(self) -> DocumentLedgerManifest:
        """Load and validate the persisted ledger manifest."""


class JsonlDocumentLedgerStore:
    """Single-writer JSONL implementation of ``DocumentLedgerStore``.

    Directory layout under ``output_dir``:
    - ``document_exposure_events.jsonl`` (source of truth, append-only logically)
    - ``document_exposure_state.jsonl`` (rebuildable materialized state)
    - ``manifest.json`` (schema version and summary counts)

    Individual file writes use staged temp files + ``fsync`` + ``os.replace``.
    Multi-file transactional atomicity is NOT claimed: if writing derived
    state or manifest fails after committing ``document_exposure_events.jsonl``,
    ``DerivedStatePersistenceError`` is raised without rolling back the event
    log, and ``rebuild_states()`` recovers the derived artifacts.
    """

    def __init__(
        self,
        output_dir: str | Path = DEFAULT_DOCUMENT_LEDGER_DIR,
        *,
        source_attribution_mode: str = DEFAULT_SOURCE_ATTRIBUTION_MODE,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.source_attribution_mode = require_non_empty_str(
            source_attribution_mode, "source_attribution_mode"
        )

    @property
    def events_path(self) -> Path:
        return self.output_dir / EVENTS_FILENAME

    @property
    def states_path(self) -> Path:
        return self.output_dir / STATES_FILENAME

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / MANIFEST_FILENAME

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

    def _load_events_internal(self) -> list[DocumentExposureEvent]:
        if not self.events_path.exists():
            return []
        events: list[DocumentExposureEvent] = []
        seen_ids: set[str] = set()
        seen_seqs: set[int] = set()
        with self.events_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                context = f"{EVENTS_FILENAME}:{line_num}"
                try:
                    data = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise LedgerError(
                        f"Corrupted JSON at {context}: {exc.msg}."
                    ) from exc
                event = DocumentExposureEvent.from_dict(data, context=context)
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
    ) -> dict[tuple[str, str], DocumentExposureState]:
        if not self.states_path.exists():
            return {}
        states: dict[tuple[str, str], DocumentExposureState] = {}
        with self.states_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                context = f"{STATES_FILENAME}:{line_num}"
                try:
                    data = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise LedgerError(
                        f"Corrupted JSON at {context}. Run rebuild_states() to recover."
                    ) from exc
                state = DocumentExposureState.from_dict(data, context=context)
                key = state.document_key
                if key in states:
                    raise LedgerError(
                        f"Duplicate state key {key!r} detected at {context}. "
                        "Run rebuild_states() to recover."
                    )
                states[key] = state
        return dict(sorted(states.items(), key=lambda item: item[0]))

    def _write_states_file(
        self,
        states: Mapping[tuple[str, str], DocumentExposureState],
    ) -> None:
        ordered_states = [states[key] for key in sorted(states)]
        self._atomic_write_jsonl(self.states_path, ordered_states)

    def _write_manifest_file(
        self,
        manifest: DocumentLedgerManifest,
    ) -> None:
        self._atomic_write_json(self.manifest_path, manifest.to_dict())

    def _write_derived_files(
        self,
        events: Sequence[DocumentExposureEvent],
    ) -> dict[tuple[str, str], DocumentExposureState]:
        states = fold_events_to_states(events)
        manifest = _build_manifest(
            events,
            states,
            source_attribution_mode=self.source_attribution_mode,
        )
        self._write_states_file(states)
        self._write_manifest_file(manifest)
        return states

    def next_sequence_number(self) -> int:
        events = self._load_events_internal()
        if not events:
            return 1
        return events[-1].sequence_number + 1

    def get_event(self, event_id: str) -> DocumentExposureEvent | None:
        clean_id = require_non_empty_str(event_id, "event_id")
        for event in self._load_events_internal():
            if event.event_id == clean_id:
                return event
        return None

    def append_event(self, event: DocumentExposureEvent) -> bool:
        return self.append_events((event,)) > 0

    def append_events(self, events: Sequence[DocumentExposureEvent]) -> int:
        """Commit new events to the event log, then update derived artifacts.

        Returns the number of newly persisted events (``0`` on exact replay).
        Raises ``IdempotencyConflictError`` before any write if any event ID
        conflicts in content or if a batch only partially overlaps existing IDs.
        Raises ``DerivedStatePersistenceError`` if derived state or manifest
        persistence fails AFTER the event log commit point.
        """
        incoming = tuple(events)
        if not incoming:
            return 0

        for event in incoming:
            if not isinstance(event, DocumentExposureEvent):
                raise TypeError(
                    "events entries must be DocumentExposureEvent instances, "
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
        new_events: list[DocumentExposureEvent] = []
        for event in incoming:
            prior = existing_by_id.get(event.event_id)
            if prior is not None:
                if prior.idempotency_payload() != event.idempotency_payload():
                    raise IdempotencyConflictError(
                        f"Idempotency conflict for event_id {event.event_id!r}: "
                        "existing event content differs from incoming payload."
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

        # Source-of-truth commit point: replace event log with prior + new lines.
        all_events = [*existing, *new_events]
        self._atomic_write_jsonl(self.events_path, all_events)

        # Derived state & manifest update happens AFTER event log commit.
        # Do NOT claim or attempt rollback of the committed event log on failure.
        try:
            self._write_derived_files(all_events)
        except Exception as exc:
            raise DerivedStatePersistenceError(
                f"Events were committed to {EVENTS_FILENAME}, but updating derived "
                f"state/manifest failed ({type(exc).__name__}: {exc}). "
                "Run rebuild_states() to recover.",
                committed_event_ids=tuple(event.event_id for event in new_events),
            ) from exc

        return len(new_events)

    def get_state(
        self,
        document_id: str,
        *,
        dataset_version: str,
    ) -> DocumentExposureState | None:
        clean_version = require_non_empty_str(dataset_version, "dataset_version")
        clean_doc_id = require_non_empty_str(document_id, "document_id")
        return self._load_states_internal().get((clean_version, clean_doc_id))

    def list_events(
        self,
        document_id: str | None = None,
        *,
        dataset_version: str | None = None,
        released_only: bool = False,
    ) -> tuple[DocumentExposureEvent, ...]:
        clean_doc_id = (
            require_non_empty_str(document_id, "document_id")
            if document_id is not None
            else None
        )
        clean_version = (
            require_non_empty_str(dataset_version, "dataset_version")
            if dataset_version is not None
            else None
        )
        events = self._load_events_internal()
        filtered = [
            event
            for event in events
            if (clean_doc_id is None or event.document_id == clean_doc_id)
            and (clean_version is None or event.dataset_version == clean_version)
            and (not released_only or event.released_in_response)
        ]
        return tuple(filtered)

    def list_states(
        self,
        *,
        dataset_version: str | None = None,
    ) -> tuple[DocumentExposureState, ...]:
        clean_version = (
            require_non_empty_str(dataset_version, "dataset_version")
            if dataset_version is not None
            else None
        )
        states = self._load_states_internal()
        return tuple(
            state
            for (_ver, _doc), state in sorted(states.items())
            if clean_version is None or state.dataset_version == clean_version
        )

    def rebuild_states(self) -> dict[tuple[str, str], DocumentExposureState]:
        """Deterministically rebuild state snapshot and manifest from event log."""
        events = self._load_events_internal()
        return self._write_derived_files(events)

    def load_manifest(self) -> DocumentLedgerManifest:
        if not self.manifest_path.exists():
            if not self.events_path.exists():
                return DocumentLedgerManifest.empty()
            raise LedgerError(
                f"Missing {MANIFEST_FILENAME} while {EVENTS_FILENAME} exists. "
                "Run rebuild_states() to recover."
            )
        try:
            with self.manifest_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise LedgerError(
                f"Corrupted JSON in {MANIFEST_FILENAME}. Run rebuild_states() to recover."
            ) from exc
        return DocumentLedgerManifest.from_dict(data, context=MANIFEST_FILENAME)
