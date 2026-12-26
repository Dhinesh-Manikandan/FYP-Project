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
import shutil
import tempfile
import uuid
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

GENERATION_FILENAMES: tuple[str, ...] = (
    SOURCE_RECORDS_FILENAME,
    ENTITY_OCCURRENCES_FILENAME,
    CANONICAL_ENTITIES_FILENAME,
    SKIPPED_FIELDS_FILENAME,
    MANIFEST_FILENAME,
)

JSONL_FILENAMES: Mapping[str, str] = MappingProxyType(
    {
        "records": SOURCE_RECORDS_FILENAME,
        "occurrences": ENTITY_OCCURRENCES_FILENAME,
        "canonical_entities": CANONICAL_ENTITIES_FILENAME,
        "skipped_fields": SKIPPED_FIELDS_FILENAME,
    }
)

_T = TypeVar("_T")


class _BackupRotationRollbackError(RuntimeError):
    """Internal error raised when backup rotation and its rollback both fail."""

    def __init__(
        self,
        *,
        rotation_error: OSError,
        restore_error: OSError,
        old_backup_dir: Path,
        staged_backup_dir: Path,
    ) -> None:
        super().__init__(str(rotation_error))
        self.rotation_error = rotation_error
        self.restore_error = restore_error
        self.old_backup_dir = old_backup_dir
        self.staged_backup_dir = staged_backup_dir


def _default_backup_dir(output_dir: Path) -> Path:
    """Return the sibling ``<name>_backup`` directory next to ``output_dir``."""
    if output_dir.name:
        return output_dir.parent / f"{output_dir.name}_backup"
    resolved = output_dir.resolve()
    if not resolved.name:
        raise ValueError(
            f"Cannot derive a sibling backup directory for root path: {output_dir}"
        )
    return resolved.parent / f"{resolved.name}_backup"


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
    """UTF-8 JSONL persistence backend with backup-and-rollback replacement.

    On ``save()``, all four JSONL files and ``manifest.json`` are staged to
    temporary files inside ``output_dir`` and flushed before any destination
    file is modified. Existing target files are then copied to ephemeral backup
    files inside ``output_dir`` for rollback. When ``output_dir`` already holds
    a valid generation (all five files present, parseable, and matching
    ``manifest.json``), those five files are also copied and validated in a
    temporary sibling staging directory and rotated into ``backup_dir``
    (defaulting to the sibling ``<output_dir.name>_backup`` directory, e.g.
    ``data/intermediate/entities_backup/``). Only the single immediately
    previous valid generation is retained.

    If any ``os.replace()`` fails during active-generation promotion, replaced
    files are restored from ephemeral backups (and newly created first-time
    outputs are removed) while the existing persistent backup remains untouched.
    If backup rotation fails after promotion, the previous persistent backup
    (if moved) and the previous active generation are both restored. If any
    rollback itself fails, remaining backup files/directories are preserved for
    manual recovery and all errors are reported.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        backup_dir: str | Path | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.backup_dir = (
            _default_backup_dir(self.output_dir)
            if backup_dir is None
            else Path(backup_dir)
        )
        resolved_output = self.output_dir.resolve()
        resolved_backup = self.backup_dir.resolve()
        if resolved_backup == resolved_output or resolved_output in resolved_backup.parents:
            raise ValueError(
                "Backup directory must be outside output_dir "
                f"(got output_dir={self.output_dir}, backup_dir={self.backup_dir})."
            )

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

    def _create_backup(self, target_path: Path) -> Path:
        fd, bak_name = tempfile.mkstemp(
            dir=self.output_dir,
            prefix=f".{target_path.name}.",
            suffix=".bak",
        )
        os.close(fd)
        bak_path = Path(bak_name)
        try:
            shutil.copy2(target_path, bak_path)
        except Exception:
            bak_path.unlink(missing_ok=True)
            raise
        return bak_path

    def _backup_existing_files(self, targets: Sequence[Path]) -> dict[Path, Path]:
        backups: dict[Path, Path] = {}
        try:
            for target_path in targets:
                if target_path.exists():
                    backups[target_path] = self._create_backup(target_path)
        except Exception:
            for bak_path in backups.values():
                bak_path.unlink(missing_ok=True)
            raise
        return backups

    def _stage_outputs(
        self,
        result: ExtractionResult,
        manifest: StorageManifest,
    ) -> list[tuple[Path, Path]]:
        staged_pairs: list[tuple[Path, Path]] = []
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
            staged_pairs.append(
                (self._stage_json(self.manifest_path, manifest.to_dict()), self.manifest_path)
            )
        except Exception:
            for tmp_path, _ in staged_pairs:
                tmp_path.unlink(missing_ok=True)
            raise
        return staged_pairs

    def _restore_after_failure(
        self,
        replaced_targets: Sequence[Path],
        manifest_unlinked: bool,
        backups: Mapping[Path, Path],
    ) -> tuple[list[str], set[Path]]:
        rollback_errors: list[str] = []
        preserved_backups: set[Path] = set()
        data_restore_failed = False

        # Restore or remove data files first (never restore manifest over mixed data).
        for target_path in reversed(replaced_targets):
            if target_path == self.manifest_path:
                continue
            bak_path = backups.get(target_path)
            if bak_path is not None:
                try:
                    os.replace(bak_path, target_path)
                except OSError as exc:
                    data_restore_failed = True
                    preserved_backups.add(bak_path)
                    rollback_errors.append(
                        f"failed to restore {target_path.name}: {exc}"
                    )
            else:
                try:
                    target_path.unlink(missing_ok=True)
                except OSError as exc:
                    data_restore_failed = True
                    rollback_errors.append(
                        f"failed to remove partial {target_path.name}: {exc}"
                    )

        manifest_bak = backups.get(self.manifest_path)
        if manifest_bak is not None and (
            manifest_unlinked or self.manifest_path in replaced_targets
        ):
            if data_restore_failed:
                # Keep manifest absent and preserve its backup for manual recovery.
                preserved_backups.add(manifest_bak)
                rollback_errors.append(
                    f"skipped restoring {self.manifest_path.name} because data file "
                    "rollback failed; backup preserved for manual recovery"
                )
            else:
                try:
                    os.replace(manifest_bak, self.manifest_path)
                except OSError as exc:
                    preserved_backups.add(manifest_bak)
                    rollback_errors.append(
                        f"failed to restore {self.manifest_path.name}: {exc}"
                    )
        elif self.manifest_path in replaced_targets:
            try:
                self.manifest_path.unlink(missing_ok=True)
            except OSError as exc:
                rollback_errors.append(
                    f"failed to remove partial {self.manifest_path.name}: {exc}"
                )

        # Preserve unused backups only when rollback failed so manual recovery is possible.
        if rollback_errors:
            for target_path, bak_path in backups.items():
                if bak_path.exists():
                    preserved_backups.add(bak_path)

        return rollback_errors, preserved_backups

    def _validate_generation_dir(self, directory: Path) -> bool:
        """Return True only when all 5 generation files exist, parse, and match manifest."""
        if not directory.is_dir():
            return False
        for filename in GENERATION_FILENAMES:
            if not (directory / filename).is_file():
                return False
        try:
            manifest = self._load_manifest_from(directory / MANIFEST_FILENAME)
        except (OSError, ValueError):
            return False

        checks = (
            (SOURCE_RECORDS_FILENAME, manifest.total_source_records),
            (ENTITY_OCCURRENCES_FILENAME, manifest.total_entity_occurrences),
            (CANONICAL_ENTITIES_FILENAME, manifest.total_canonical_entities),
            (SKIPPED_FIELDS_FILENAME, manifest.total_skipped_fields),
        )
        for filename, expected_count in checks:
            path = directory / filename
            actual_count = 0
            try:
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        parsed = json.loads(stripped)
                        if not isinstance(parsed, Mapping):
                            return False
                        actual_count += 1
            except (OSError, ValueError):
                return False
            if actual_count != expected_count:
                return False
        return True

    def _stage_persistent_backup(self, backups: Mapping[Path, Path]) -> Path:
        """Copy the 5 validated ephemeral backup files into a sibling staging dir."""
        if self.backup_dir.exists() and not self.backup_dir.is_dir():
            raise NotADirectoryError(
                f"Backup path exists and is not a directory: {self.backup_dir}"
            )
        backup_parent = self.backup_dir.parent
        backup_parent.mkdir(parents=True, exist_ok=True)
        staged_backup_dir = Path(
            tempfile.mkdtemp(
                dir=backup_parent,
                prefix=f".{self.backup_dir.name}.",
                suffix=".tmp",
            )
        )
        try:
            for filename in GENERATION_FILENAMES:
                src_path = backups[self.output_dir / filename]
                dst_path = staged_backup_dir / filename
                shutil.copy2(src_path, dst_path)
                with dst_path.open("r+b") as handle:
                    handle.flush()
                    os.fsync(handle.fileno())
            if not self._validate_generation_dir(staged_backup_dir):
                raise ValueError(
                    "Staged persistent backup failed integrity validation."
                )
        except Exception:
            shutil.rmtree(staged_backup_dir, ignore_errors=True)
            raise
        return staged_backup_dir

    def _rotate_persistent_backup(self, staged_backup_dir: Path) -> Path | None:
        """Promote ``staged_backup_dir`` to ``self.backup_dir`` safely.

        Returns the displaced previous backup directory path (if one existed)
        so the caller deletes it only after promotion succeeds.
        """
        old_backup_dir: Path | None = None
        if self.backup_dir.exists():
            if not self.backup_dir.is_dir():
                raise NotADirectoryError(
                    f"Backup path exists and is not a directory: {self.backup_dir}"
                )
            candidate = (
                self.backup_dir.parent
                / f".{self.backup_dir.name}.{uuid.uuid4().hex}.old"
            )
            os.replace(self.backup_dir, candidate)
            old_backup_dir = candidate

        try:
            os.replace(staged_backup_dir, self.backup_dir)
        except OSError as exc:
            if old_backup_dir is not None:
                try:
                    os.replace(old_backup_dir, self.backup_dir)
                except OSError as restore_exc:
                    raise _BackupRotationRollbackError(
                        rotation_error=exc,
                        restore_error=restore_exc,
                        old_backup_dir=old_backup_dir,
                        staged_backup_dir=staged_backup_dir,
                    ) from exc
            raise

        return old_backup_dir

    def save(
        self,
        result: ExtractionResult,
        *,
        source_file: str | None = None,
    ) -> StorageManifest:
        """Save all four JSONL files and ``manifest.json`` with backup and rollback safety."""
        manifest = StorageManifest.from_result(result, source_file=source_file)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        staged_pairs = self._stage_outputs(result, manifest)
        targets = tuple(target_path for _, target_path in staged_pairs)
        has_valid_active = self._validate_generation_dir(self.output_dir)

        backups: dict[Path, Path] = {}
        staged_backup_dir: Path | None = None
        try:
            backups = self._backup_existing_files(targets)
            if has_valid_active:
                if not all(target in backups for target in targets):
                    raise OSError(
                        "Active generation changed while preparing ephemeral backups; "
                        "aborting promotion."
                    )
                staged_backup_dir = self._stage_persistent_backup(backups)
        except Exception:
            if staged_backup_dir is not None:
                shutil.rmtree(staged_backup_dir, ignore_errors=True)
            for bak_path in backups.values():
                bak_path.unlink(missing_ok=True)
            for tmp_path, _ in staged_pairs:
                tmp_path.unlink(missing_ok=True)
            raise

        replaced_targets: list[Path] = []
        manifest_unlinked = False
        preserved_backups: set[Path] = set()
        old_backup_dir: Path | None = None
        preserve_staged_backup = False
        preserve_old_backup = False

        try:
            # Remove stale manifest immediately before swapping data files so an
            # interruption mid-swap cannot leave a manifest certifying mixed data.
            if self.manifest_path.exists():
                self.manifest_path.unlink()
                manifest_unlinked = True
            for tmp_path, target_path in staged_pairs:
                os.replace(tmp_path, target_path)
                replaced_targets.append(target_path)
        except OSError as replace_exc:
            rollback_errors, preserved_backups = self._restore_after_failure(
                replaced_targets=replaced_targets,
                manifest_unlinked=manifest_unlinked,
                backups=backups,
            )
            if rollback_errors:
                raise RuntimeError(
                    f"Save failed ({replace_exc}) and rollback encountered errors: "
                    + "; ".join(rollback_errors)
                    + ". Remaining backup files were preserved for manual recovery."
                ) from replace_exc
            raise
        else:
            if staged_backup_dir is not None:
                try:
                    old_backup_dir = self._rotate_persistent_backup(staged_backup_dir)
                    staged_backup_dir = None
                except _BackupRotationRollbackError as rot_exc:
                    preserve_staged_backup = True
                    preserve_old_backup = True
                    staged_backup_dir = rot_exc.staged_backup_dir
                    old_backup_dir = rot_exc.old_backup_dir
                    rollback_errors, preserved_backups = self._restore_after_failure(
                        replaced_targets=replaced_targets,
                        manifest_unlinked=manifest_unlinked,
                        backups=backups,
                    )
                    all_errors = [
                        "failed to restore previous persistent backup: "
                        f"{rot_exc.restore_error}"
                    ] + rollback_errors
                    raise RuntimeError(
                        f"Backup rotation failed ({rot_exc.rotation_error}) and rollback "
                        "encountered errors: "
                        + "; ".join(all_errors)
                        + ". Remaining backup files and directories were preserved "
                        "for manual recovery."
                    ) from rot_exc.rotation_error
                except OSError as rot_exc:
                    rollback_errors, preserved_backups = self._restore_after_failure(
                        replaced_targets=replaced_targets,
                        manifest_unlinked=manifest_unlinked,
                        backups=backups,
                    )
                    if rollback_errors:
                        raise RuntimeError(
                            f"Backup rotation failed ({rot_exc}) and active generation "
                            "rollback encountered errors: "
                            + "; ".join(rollback_errors)
                            + ". Remaining backup files were preserved for manual recovery."
                        ) from rot_exc
                    raise
        finally:
            for tmp_path, _ in staged_pairs:
                tmp_path.unlink(missing_ok=True)
            for bak_path in backups.values():
                if bak_path not in preserved_backups:
                    bak_path.unlink(missing_ok=True)
            if staged_backup_dir is not None and not preserve_staged_backup:
                shutil.rmtree(staged_backup_dir, ignore_errors=True)

        if old_backup_dir is not None and not preserve_old_backup:
            try:
                shutil.rmtree(old_backup_dir)
            except OSError as cleanup_exc:
                raise RuntimeError(
                    "Export and persistent backup rotation succeeded, but failed to "
                    f"remove superseded backup directory {old_backup_dir}: {cleanup_exc}"
                ) from cleanup_exc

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

    def _load_manifest_from(self, path: Path) -> StorageManifest:
        if not path.exists():
            raise FileNotFoundError(f"Manifest file not found: {path.name}.")
        with path.open("r", encoding="utf-8") as handle:
            try:
                parsed = json.load(handle)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name}: {exc.msg}."
                ) from exc
        if not isinstance(parsed, Mapping):
            raise ValueError(f"Expected JSON object in {path.name}.")
        return StorageManifest.from_dict(parsed, context=path.name)

    def load_manifest(self) -> StorageManifest:
        """Load and validate ``manifest.json``."""
        return self._load_manifest_from(self.manifest_path)

    def load_result(self) -> ExtractionResult:
        """Load the full ``ExtractionResult`` and verify counts against ``manifest.json``."""
        manifest = self.load_manifest()
        records = self.load_records()
        occurrences = self.load_occurrences()
        canonical_entities = self.load_canonical_entities()
        skipped_fields = self.load_skipped_fields()

        expected_counts = (
            ("source_records", manifest.total_source_records, len(records)),
            ("entity_occurrences", manifest.total_entity_occurrences, len(occurrences)),
            (
                "canonical_entities",
                manifest.total_canonical_entities,
                len(canonical_entities),
            ),
            ("skipped_fields", manifest.total_skipped_fields, len(skipped_fields)),
        )
        mismatches = [
            f"{name}: expected {expected}, found {actual}"
            for name, expected, actual in expected_counts
            if actual != expected
        ]
        if mismatches:
            raise ValueError(
                f"Manifest count mismatch in {self.manifest_path.name}: "
                + "; ".join(mismatches)
                + "."
            )

        return ExtractionResult(
            schema_version=manifest.schema_version,
            records=records,
            occurrences=occurrences,
            canonical_entities=canonical_entities,
            skipped_fields=skipped_fields,
        )
