"""Persistence abstraction and atomic JSONL entity store (Phase 6A).

Provides a storage-agnostic ``EntityStore`` protocol and a temporary
``JsonlEntityStore`` implementation suitable for future replacement with a
``PostgresEntityStore`` without altering Phase 3–5 extraction, normalization,
or linking logic.

Storage layout under ``output_dir``:
    - ``source_records.jsonl``
    - ``entity_occurrences.jsonl``
    - ``canonical_entities.jsonl``
    - ``skipped_fields.jsonl``
    - ``manifest.json``

All files are serialized directly from the existing dataclasses in
``multirag.entities.schema`` using UTF-8 encoding and atomic file replacement.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence, TypeVar

from .schema import (
    CanonicalEntity,
    EntityOccurrence,
    EntityType,
    ExtractionResult,
    LinkMethod,
    LinkStatus,
    SkippedField,
    SourceRecord,
)

SOURCE_RECORDS_FILENAME = "source_records.jsonl"
ENTITY_OCCURRENCES_FILENAME = "entity_occurrences.jsonl"
CANONICAL_ENTITIES_FILENAME = "canonical_entities.jsonl"
SKIPPED_FIELDS_FILENAME = "skipped_fields.jsonl"
MANIFEST_FILENAME = "manifest.json"

JSONL_FILENAMES: Mapping[str, str] = MappingProxyType(
    {
        "records": SOURCE_RECORDS_FILENAME,
        "occurrences": ENTITY_OCCURRENCES_FILENAME,
        "canonical_entities": CANONICAL_ENTITIES_FILENAME,
        "skipped_fields": SKIPPED_FIELDS_FILENAME,
    }
)

_T = TypeVar("_T")


def _require_keys(
    data: Mapping[str, Any],
    required_keys: Sequence[str],
    context: str,
) -> None:
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(f"Missing required field(s) {missing} in {context}.")


def _require_str(data: Mapping[str, Any], key: str, context: str) -> str:
    value = data[key]
    if not isinstance(value, str):
        raise ValueError(f"Field {key!r} must be a string in {context}.")
    return value


def _require_optional_str(
    data: Mapping[str, Any],
    key: str,
    context: str,
) -> str | None:
    value = data[key]
    if value is not None and not isinstance(value, str):
        raise ValueError(f"Field {key!r} must be a string or null in {context}.")
    return value


def _require_int(data: Mapping[str, Any], key: str, context: str) -> int:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Field {key!r} must be an integer in {context}.")
    return value


def _require_optional_int(
    data: Mapping[str, Any],
    key: str,
    context: str,
) -> int | None:
    value = data[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Field {key!r} must be an integer or null in {context}.")
    return value


def _require_optional_float(
    data: Mapping[str, Any],
    key: str,
    context: str,
) -> float | None:
    value = data[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Field {key!r} must be a float or null in {context}.")
    return float(value)


def _require_int_mapping(
    data: Mapping[str, Any],
    key: str,
    context: str,
) -> dict[str, int]:
    raw = data[key]
    if not isinstance(raw, Mapping):
        raise ValueError(f"Field {key!r} must be a JSON object in {context}.")
    result: dict[str, int] = {}
    for map_key, map_val in raw.items():
        if not isinstance(map_key, str):
            raise ValueError(f"Keys in {key!r} must be strings in {context}.")
        if isinstance(map_val, bool) or not isinstance(map_val, int):
            raise ValueError(f"Values in {key!r} must be integers in {context}.")
        result[map_key] = map_val
    return result


def _deserialize_source_record(data: Mapping[str, Any], context: str) -> SourceRecord:
    _require_keys(
        data,
        ("source_record_id", "row_index", "source_file", "source_row_hash", "metadata"),
        context,
    )
    raw_metadata = data["metadata"]
    if not isinstance(raw_metadata, Mapping):
        raise ValueError(f"Field 'metadata' must be a JSON object in {context}.")
    metadata: dict[str, str] = {}
    for key, value in raw_metadata.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(
                f"Field 'metadata' must map strings to strings in {context}."
            )
        metadata[key] = value

    return SourceRecord(
        source_record_id=_require_str(data, "source_record_id", context),
        row_index=_require_int(data, "row_index", context),
        source_file=_require_optional_str(data, "source_file", context),
        source_row_hash=_require_str(data, "source_row_hash", context),
        metadata=metadata,
    )


def _deserialize_entity_occurrence(
    data: Mapping[str, Any],
    context: str,
) -> EntityOccurrence:
    _require_keys(
        data,
        (
            "occurrence_id",
            "entity_id",
            "entity_type",
            "original_value",
            "normalized_value",
            "source_record_id",
            "source_attribute",
            "source_file",
            "extraction_method",
            "mention_index",
            "char_start",
            "char_end",
            "link_status",
            "link_method",
            "link_confidence",
            "link_notes",
        ),
        context,
    )
    return EntityOccurrence(
        occurrence_id=_require_str(data, "occurrence_id", context),
        entity_id=_require_optional_str(data, "entity_id", context),
        entity_type=EntityType(_require_str(data, "entity_type", context)),
        original_value=_require_str(data, "original_value", context),
        normalized_value=_require_str(data, "normalized_value", context),
        source_record_id=_require_str(data, "source_record_id", context),
        source_attribute=_require_str(data, "source_attribute", context),
        source_file=_require_optional_str(data, "source_file", context),
        extraction_method=_require_str(data, "extraction_method", context),
        mention_index=_require_int(data, "mention_index", context),
        char_start=_require_optional_int(data, "char_start", context),
        char_end=_require_optional_int(data, "char_end", context),
        link_status=LinkStatus(_require_str(data, "link_status", context)),
        link_method=LinkMethod(_require_str(data, "link_method", context)),
        link_confidence=_require_optional_float(data, "link_confidence", context),
        link_notes=_require_optional_str(data, "link_notes", context),
    )


def _deserialize_canonical_entity(
    data: Mapping[str, Any],
    context: str,
) -> CanonicalEntity:
    _require_keys(
        data,
        (
            "entity_id",
            "entity_type",
            "canonical_value",
            "observed_values",
            "occurrence_count",
            "source_record_count",
            "link_status",
            "link_method",
            "link_confidence",
            "notes",
        ),
        context,
    )
    raw_observed = data["observed_values"]
    if not isinstance(raw_observed, list) or not all(
        isinstance(item, str) for item in raw_observed
    ):
        raise ValueError(
            f"Field 'observed_values' must be a list of strings in {context}."
        )

    return CanonicalEntity(
        entity_id=_require_str(data, "entity_id", context),
        entity_type=EntityType(_require_str(data, "entity_type", context)),
        canonical_value=_require_str(data, "canonical_value", context),
        observed_values=tuple(raw_observed),
        occurrence_count=_require_int(data, "occurrence_count", context),
        source_record_count=_require_int(data, "source_record_count", context),
        link_status=LinkStatus(_require_str(data, "link_status", context)),
        link_method=LinkMethod(_require_str(data, "link_method", context)),
        link_confidence=_require_optional_float(data, "link_confidence", context),
        notes=_require_optional_str(data, "notes", context),
    )


def _deserialize_skipped_field(data: Mapping[str, Any], context: str) -> SkippedField:
    _require_keys(
        data,
        ("source_record_id", "source_attribute", "entity_type", "raw_value", "reason"),
        context,
    )
    return SkippedField(
        source_record_id=_require_str(data, "source_record_id", context),
        source_attribute=_require_str(data, "source_attribute", context),
        entity_type=EntityType(_require_str(data, "entity_type", context)),
        raw_value=_require_optional_str(data, "raw_value", context),
        reason=_require_str(data, "reason", context),
    )


@dataclass(frozen=True)
class StorageManifest:
    """Aggregate-only manifest describing a persisted ``ExtractionResult``."""

    schema_version: str
    source_file: str | None
    generated_at: str
    total_source_records: int
    total_entity_occurrences: int
    total_canonical_entities: int
    total_skipped_fields: int
    occurrence_counts_by_type: Mapping[str, int]
    occurrence_counts_by_link_status: Mapping[str, int]
    canonical_counts_by_type: Mapping[str, int]
    canonical_counts_by_link_status: Mapping[str, int]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "occurrence_counts_by_type",
            MappingProxyType(dict(sorted(self.occurrence_counts_by_type.items()))),
        )
        object.__setattr__(
            self,
            "occurrence_counts_by_link_status",
            MappingProxyType(dict(sorted(self.occurrence_counts_by_link_status.items()))),
        )
        object.__setattr__(
            self,
            "canonical_counts_by_type",
            MappingProxyType(dict(sorted(self.canonical_counts_by_type.items()))),
        )
        object.__setattr__(
            self,
            "canonical_counts_by_link_status",
            MappingProxyType(dict(sorted(self.canonical_counts_by_link_status.items()))),
        )

    @classmethod
    def from_result(
        cls,
        result: ExtractionResult,
        *,
        source_file: str | None = None,
        generated_at: str | None = None,
    ) -> StorageManifest:
        """Build an aggregate-only manifest directly from an ``ExtractionResult``."""
        resolved_source = source_file
        if resolved_source is None and result.records:
            unique_sources = {
                rec.source_file for rec in result.records if rec.source_file is not None
            }
            if len(unique_sources) == 1:
                resolved_source = next(iter(unique_sources))
        if resolved_source is not None:
            resolved_source = Path(resolved_source).name

        timestamp = (
            datetime.now(timezone.utc).isoformat()
            if generated_at is None
            else generated_at
        )

        occ_by_type = Counter(occ.entity_type.value for occ in result.occurrences)
        occ_by_status = Counter(occ.link_status.value for occ in result.occurrences)
        canon_by_type = Counter(
            ent.entity_type.value for ent in result.canonical_entities
        )
        canon_by_status = Counter(
            ent.link_status.value for ent in result.canonical_entities
        )

        return cls(
            schema_version=result.schema_version,
            source_file=resolved_source,
            generated_at=timestamp,
            total_source_records=len(result.records),
            total_entity_occurrences=len(result.occurrences),
            total_canonical_entities=len(result.canonical_entities),
            total_skipped_fields=len(result.skipped_fields),
            occurrence_counts_by_type=dict(sorted(occ_by_type.items())),
            occurrence_counts_by_link_status=dict(sorted(occ_by_status.items())),
            canonical_counts_by_type=dict(sorted(canon_by_type.items())),
            canonical_counts_by_link_status=dict(sorted(canon_by_status.items())),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], context: str = MANIFEST_FILENAME) -> StorageManifest:
        """Deserialize a ``StorageManifest`` from a parsed JSON dictionary."""
        _require_keys(
            data,
            (
                "schema_version",
                "source_file",
                "generated_at",
                "total_source_records",
                "total_entity_occurrences",
                "total_canonical_entities",
                "total_skipped_fields",
                "occurrence_counts_by_type",
                "occurrence_counts_by_link_status",
                "canonical_counts_by_type",
                "canonical_counts_by_link_status",
            ),
            context,
        )
        return cls(
            schema_version=_require_str(data, "schema_version", context),
            source_file=_require_optional_str(data, "source_file", context),
            generated_at=_require_str(data, "generated_at", context),
            total_source_records=_require_int(data, "total_source_records", context),
            total_entity_occurrences=_require_int(
                data, "total_entity_occurrences", context
            ),
            total_canonical_entities=_require_int(
                data, "total_canonical_entities", context
            ),
            total_skipped_fields=_require_int(data, "total_skipped_fields", context),
            occurrence_counts_by_type=_require_int_mapping(
                data, "occurrence_counts_by_type", context
            ),
            occurrence_counts_by_link_status=_require_int_mapping(
                data, "occurrence_counts_by_link_status", context
            ),
            canonical_counts_by_type=_require_int_mapping(
                data, "canonical_counts_by_type", context
            ),
            canonical_counts_by_link_status=_require_int_mapping(
                data, "canonical_counts_by_link_status", context
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize the manifest to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "source_file": self.source_file,
            "generated_at": self.generated_at,
            "total_source_records": self.total_source_records,
            "total_entity_occurrences": self.total_entity_occurrences,
            "total_canonical_entities": self.total_canonical_entities,
            "total_skipped_fields": self.total_skipped_fields,
            "occurrence_counts_by_type": dict(self.occurrence_counts_by_type),
            "occurrence_counts_by_link_status": dict(
                self.occurrence_counts_by_link_status
            ),
            "canonical_counts_by_type": dict(self.canonical_counts_by_type),
            "canonical_counts_by_link_status": dict(
                self.canonical_counts_by_link_status
            ),
        }


class EntityStore(Protocol):
    """Storage abstraction decoupled from extraction, normalization and linking.

    Designed so a future ``PostgresEntityStore`` can satisfy the same contract
    without changing the entity pipeline.
    """

    def save(
        self,
        result: ExtractionResult,
        *,
        source_file: str | None = None,
    ) -> StorageManifest:
        """Persist an ``ExtractionResult`` and return its aggregate manifest."""
        ...

    def load_records(self) -> tuple[SourceRecord, ...]:
        """Load persisted ``SourceRecord`` entries."""
        ...

    def load_occurrences(self) -> tuple[EntityOccurrence, ...]:
        """Load persisted ``EntityOccurrence`` entries."""
        ...

    def load_canonical_entities(self) -> tuple[CanonicalEntity, ...]:
        """Load persisted ``CanonicalEntity`` entries."""
        ...

    def load_skipped_fields(self) -> tuple[SkippedField, ...]:
        """Load persisted ``SkippedField`` entries."""
        ...

    def load_manifest(self) -> StorageManifest:
        """Load the persisted aggregate manifest."""
        ...

    def load_result(self) -> ExtractionResult:
        """Load the full persisted ``ExtractionResult``."""
        ...


class JsonlEntityStore:
    """UTF-8 JSONL persistence backend with atomic file replacement.

    On ``save()``, all four JSONL files and ``manifest.json`` are written to
    temporary files inside ``output_dir`` and flushed before any destination
    file is replaced. If staging fails, no destination files are modified and
    temporary files are cleaned up. During replacement, any prior
    ``manifest.json`` is removed before replacing JSONL targets and the new
    ``manifest.json`` is moved into place **last**, preventing a manifest from
    falsely certifying a partial export.
    """

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    @property
    def records_path(self) -> Path:
        return self.output_dir / SOURCE_RECORDS_FILENAME

    @property
    def occurrences_path(self) -> Path:
        return self.output_dir / ENTITY_OCCURRENCES_FILENAME

    @property
    def canonical_entities_path(self) -> Path:
        return self.output_dir / CANONICAL_ENTITIES_FILENAME

    @property
    def skipped_fields_path(self) -> Path:
        return self.output_dir / SKIPPED_FIELDS_FILENAME

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / MANIFEST_FILENAME

    def _stage_jsonl(self, target_path: Path, items: Sequence[Any]) -> Path:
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
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return tmp_path

    def _stage_json(self, target_path: Path, payload: Mapping[str, Any]) -> Path:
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
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return tmp_path

    def save(
        self,
        result: ExtractionResult,
        *,
        source_file: str | None = None,
    ) -> StorageManifest:
        """Atomically save all four JSONL files and ``manifest.json``."""
        manifest = StorageManifest.from_result(result, source_file=source_file)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        staged_pairs: list[tuple[Path, Path]] = []
        manifest_tmp: Path | None = None
        try:
            staged_pairs.append(
                (self._stage_jsonl(self.records_path, result.records), self.records_path)
            )
            staged_pairs.append(
                (
                    self._stage_jsonl(self.occurrences_path, result.occurrences),
                    self.occurrences_path,
                )
            )
            staged_pairs.append(
                (
                    self._stage_jsonl(
                        self.canonical_entities_path, result.canonical_entities
                    ),
                    self.canonical_entities_path,
                )
            )
            staged_pairs.append(
                (
                    self._stage_jsonl(self.skipped_fields_path, result.skipped_fields),
                    self.skipped_fields_path,
                )
            )
            manifest_tmp = self._stage_json(self.manifest_path, manifest.to_dict())

            # Remove any stale manifest immediately before swapping data files so
            # an interruption mid-swap cannot leave a manifest claiming success.
            self.manifest_path.unlink(missing_ok=True)
            for tmp_path, target_path in staged_pairs:
                os.replace(tmp_path, target_path)
            os.replace(manifest_tmp, self.manifest_path)
            manifest_tmp = None
        finally:
            for tmp_path, _ in staged_pairs:
                tmp_path.unlink(missing_ok=True)
            if manifest_tmp is not None:
                manifest_tmp.unlink(missing_ok=True)

        return manifest

    def _load_jsonl(
        self,
        path: Path,
        parser: Callable[[Mapping[str, Any], str], _T],
    ) -> tuple[_T, ...]:
        if not path.exists():
            raise FileNotFoundError(f"JSONL store file not found: {path.name}.")
        items: list[_T] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                context = f"{path.name}:{line_number}"
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {context}: {exc.msg}.") from exc
                if not isinstance(parsed, Mapping):
                    raise ValueError(f"Expected JSON object in {context}.")
                items.append(parser(parsed, context))
        return tuple(items)

    def load_records(self) -> tuple[SourceRecord, ...]:
        """Load persisted ``SourceRecord`` entries from ``source_records.jsonl``."""
        return self._load_jsonl(self.records_path, _deserialize_source_record)

    def load_occurrences(self) -> tuple[EntityOccurrence, ...]:
        """Load persisted ``EntityOccurrence`` entries from ``entity_occurrences.jsonl``."""
        return self._load_jsonl(self.occurrences_path, _deserialize_entity_occurrence)

    def load_canonical_entities(self) -> tuple[CanonicalEntity, ...]:
        """Load persisted ``CanonicalEntity`` entries from ``canonical_entities.jsonl``."""
        return self._load_jsonl(
            self.canonical_entities_path, _deserialize_canonical_entity
        )

    def load_skipped_fields(self) -> tuple[SkippedField, ...]:
        """Load persisted ``SkippedField`` entries from ``skipped_fields.jsonl``."""
        return self._load_jsonl(self.skipped_fields_path, _deserialize_skipped_field)

    def load_manifest(self) -> StorageManifest:
        """Load and validate ``manifest.json``."""
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {self.manifest_path.name}.")
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            try:
                parsed = json.load(handle)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {self.manifest_path.name}: {exc.msg}."
                ) from exc
        if not isinstance(parsed, Mapping):
            raise ValueError(f"Expected JSON object in {self.manifest_path.name}.")
        return StorageManifest.from_dict(parsed, context=self.manifest_path.name)

    def load_result(self) -> ExtractionResult:
        """Load the full ``ExtractionResult`` from the JSONL directory."""
        manifest = self.load_manifest()
        return ExtractionResult(
            schema_version=manifest.schema_version,
            records=self.load_records(),
            occurrences=self.load_occurrences(),
            canonical_entities=self.load_canonical_entities(),
            skipped_fields=self.load_skipped_fields(),
        )
