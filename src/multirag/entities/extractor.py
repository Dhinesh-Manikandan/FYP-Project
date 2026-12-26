"""Column-rule entity extraction for structured healthcare CSV datasets.

Operates directly on the original Kaggle CSV (``prasad22/healthcare-dataset`` v2,
15 columns without ``Subject ID``) with no dependency on Member 1's document
conversion or RAG pipeline.

Dataset discrepancy note:
    ``Reports/FYP Report.pdf`` Table 5.3 lists 16 attributes including
    ``Subject ID``, whereas the actual CSV contains 15 columns and no
    ``Subject ID``. This module never fabricates a patient identifier.

Phase 3 scope boundary:
    Performs raw extraction and source-record provenance capture only.
    Normalization (Phase 4), entity linking / near-duplicate diagnostics
    (Phase 5), privacy ledgers, knowledge graphs, and privacy policies are
    intentionally excluded.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Protocol, Sequence

from .schema import (
    DEFAULT_DATASET_VERSION,
    EntityType,
    IdCollisionGuard,
    RawEntityMention,
    SkippedField,
    SourceRecord,
    build_occurrence_id,
    compute_source_row_hash,
    format_source_record_id,
)

DEFAULT_ENTITY_COLUMNS: Mapping[str, EntityType] = MappingProxyType(
    {
        "Name": EntityType.PATIENT,
        "Doctor": EntityType.DOCTOR,
        "Hospital": EntityType.HOSPITAL,
        "Medical Condition": EntityType.DIAGNOSIS,
        "Medication": EntityType.MEDICATION,
        "Insurance Provider": EntityType.INSURANCE_PROVIDER,
    }
)

DEFAULT_METADATA_COLUMNS: tuple[str, ...] = (
    "Age",
    "Gender",
    "Blood Type",
    "Date of Admission",
    "Discharge Date",
    "Room Number",
    "Admission Type",
    "Billing Amount",
    "Test Results",
)

DEFAULT_INVALID_PLACEHOLDERS: frozenset[str] = frozenset(
    {"n/a", "na", "none", "null", "nan", "unknown", "-", "--", "?"}
)


@dataclass(frozen=True)
class RawExtractionBatch:
    """Output of Phase 3 raw extraction prior to normalization and linking."""

    records: tuple[SourceRecord, ...]
    mentions: tuple[RawEntityMention, ...]
    skipped_fields: tuple[SkippedField, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize the extraction batch to a JSON-compatible dictionary."""
        return {
            "records": [record.to_dict() for record in self.records],
            "mentions": [mention.to_dict() for mention in self.mentions],
            "skipped_fields": [skipped.to_dict() for skipped in self.skipped_fields],
        }


class EntityExtractor(Protocol):
    """Extensible extractor interface for column-based rules or future NER models."""

    def extract(
        self,
        items: Sequence[tuple[SourceRecord, Mapping[str, str | None]]],
    ) -> tuple[tuple[RawEntityMention, ...], tuple[SkippedField, ...]]:
        """Extract raw entity mentions and skipped fields from source rows."""
        ...


class ColumnRuleEntityExtractor:
    """Deterministic column-rule extractor for tabular healthcare CSV data.

    Preserves every non-skipped cell value verbatim as ``original_value``,
    keeps non-entity columns verbatim in ``SourceRecord.metadata``, and records
    every missing, empty, or invalid placeholder entity cell in ``skipped_fields``.
    """

    extraction_method = "column_rule"

    def __init__(
        self,
        entity_columns: Mapping[str, EntityType] | None = None,
        metadata_columns: Sequence[str] | None = None,
        invalid_placeholders: frozenset[str] | None = None,
        strict_metadata_columns: bool = True,
        allow_extra_columns: bool = True,
        dataset_version: str = DEFAULT_DATASET_VERSION,
    ) -> None:
        if not isinstance(dataset_version, str) or not dataset_version.strip():
            raise ValueError(
                f"dataset_version must be a non-empty string, got {dataset_version!r}."
            )
        self.entity_columns: Mapping[str, EntityType] = MappingProxyType(
            dict(DEFAULT_ENTITY_COLUMNS if entity_columns is None else entity_columns)
        )
        if not self.entity_columns:
            raise ValueError("entity_columns must define at least one column mapping.")

        self.metadata_columns: tuple[str, ...] = tuple(
            DEFAULT_METADATA_COLUMNS if metadata_columns is None else metadata_columns
        )
        overlap = set(self.entity_columns).intersection(self.metadata_columns)
        if overlap:
            raise ValueError(
                f"Columns cannot be mapped as both entity and metadata: {sorted(overlap)}."
            )

        self.invalid_placeholders: frozenset[str] = (
            DEFAULT_INVALID_PLACEHOLDERS
            if invalid_placeholders is None
            else frozenset(p.strip().casefold() for p in invalid_placeholders)
        )
        self.strict_metadata_columns = strict_metadata_columns
        self.allow_extra_columns = allow_extra_columns
        self.dataset_version = dataset_version

    def _normalize_and_validate_header(
        self,
        header: Sequence[str],
    ) -> tuple[tuple[str, ...], list[str]]:
        if not header:
            raise ValueError("CSV file is empty or missing a header row.")

        normalized = tuple(col.strip() for col in header)
        if any(not col for col in normalized):
            raise ValueError("CSV header contains an empty column name.")

        seen: set[str] = set()
        duplicates: list[str] = []
        for col in normalized:
            if col in seen:
                duplicates.append(col)
            seen.add(col)
        if duplicates:
            raise ValueError(f"Duplicate column names in CSV header: {duplicates}.")

        header_set = set(normalized)
        missing_entity_cols = [
            col for col in self.entity_columns if col not in header_set
        ]
        if missing_entity_cols:
            raise ValueError(
                f"Missing required entity column(s) in CSV header: {missing_entity_cols}."
            )

        if self.strict_metadata_columns:
            missing_meta_cols = [
                col for col in self.metadata_columns if col not in header_set
            ]
            if missing_meta_cols:
                raise ValueError(
                    "Missing required metadata column(s) in CSV header: "
                    f"{missing_meta_cols}."
                )

        known_cols = set(self.entity_columns).union(self.metadata_columns)
        extra_cols = [col for col in normalized if col not in known_cols]
        if extra_cols and not self.allow_extra_columns:
            raise ValueError(f"Unexpected extra column(s) in CSV header: {extra_cols}.")

        return normalized, extra_cols

    def validate_header(self, header: Sequence[str]) -> list[str]:
        """Validate CSV header columns and return the list of extra columns."""
        _, extra_cols = self._normalize_and_validate_header(header)
        return extra_cols

    def _classify_invalid(self, raw_value: str | None) -> str | None:
        if raw_value is None:
            return "missing_or_empty"
        stripped = raw_value.strip()
        if not stripped:
            return "missing_or_empty"
        if stripped.casefold() in self.invalid_placeholders:
            return "invalid_placeholder"
        return None

    def extract_from_row(
        self,
        record: SourceRecord,
        raw_row: Mapping[str, str | None],
        guard: IdCollisionGuard | None = None,
    ) -> tuple[list[RawEntityMention], list[SkippedField]]:
        """Extract raw entity mentions and skipped fields from one source row."""
        mentions: list[RawEntityMention] = []
        skipped: list[SkippedField] = []

        for column_name, entity_type in self.entity_columns.items():
            raw_value = raw_row.get(column_name)
            invalid_reason = self._classify_invalid(raw_value)
            if invalid_reason is not None:
                skipped.append(
                    SkippedField(
                        source_record_id=record.source_record_id,
                        source_attribute=column_name,
                        entity_type=entity_type,
                        raw_value=raw_value,
                        reason=invalid_reason,
                    )
                )
                continue

            assert raw_value is not None  # Narrowed by _classify_invalid above.
            occurrence_id = build_occurrence_id(
                source_record_id=record.source_record_id,
                source_attribute=column_name,
                entity_type=entity_type,
                mention_index=0,
                guard=guard,
            )
            mentions.append(
                RawEntityMention(
                    occurrence_id=occurrence_id,
                    entity_type=entity_type,
                    original_value=raw_value,
                    source_record_id=record.source_record_id,
                    source_attribute=column_name,
                    source_file=record.source_file,
                    extraction_method=self.extraction_method,
                    mention_index=0,
                )
            )

        return mentions, skipped

    def extract(
        self,
        items: Sequence[tuple[SourceRecord, Mapping[str, str | None]]],
    ) -> tuple[tuple[RawEntityMention, ...], tuple[SkippedField, ...]]:
        """Extract raw entity mentions from a sequence of ``(SourceRecord, row)`` pairs."""
        guard = IdCollisionGuard()
        all_mentions: list[RawEntityMention] = []
        all_skipped: list[SkippedField] = []

        for record, raw_row in items:
            mentions, skipped = self.extract_from_row(record, raw_row, guard=guard)
            all_mentions.extend(mentions)
            all_skipped.extend(skipped)

        return tuple(all_mentions), tuple(all_skipped)

    def extract_csv(
        self,
        csv_path: str | Path,
        encoding: str = "utf-8-sig",
    ) -> RawExtractionBatch:
        """Read a structured CSV file and return source records, mentions and skips.

        Only the file basename is recorded in ``source_file`` to avoid leaking
        local filesystem paths. Exact duplicate rows are preserved with distinct
        ``source_record_id`` values and identical ``source_row_hash`` digests.
        """
        path = Path(csv_path)
        source_file = path.name
        guard = IdCollisionGuard()

        records: list[SourceRecord] = []
        mentions: list[RawEntityMention] = []
        skipped: list[SkippedField] = []

        with path.open("r", encoding=encoding, newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"CSV file {source_file!r} is empty or missing a header.")
            headers, extra_cols = self._normalize_and_validate_header(reader.fieldnames)
            reader.fieldnames = list(headers)
            metadata_cols = tuple(
                col for col in self.metadata_columns if col in headers
            ) + tuple(extra_cols)

            record_number = 0
            for row in reader:
                if row is None:
                    continue
                if None in row:
                    raise ValueError(
                        f"Malformed CSV row {reader.line_num} in {source_file!r}: "
                        "has more fields than its header."
                    )
                if all(value is None or not value.strip() for value in row.values()):
                    continue
                if any(row.get(header) is None for header in headers):
                    raise ValueError(
                        f"Malformed CSV row {reader.line_num} in {source_file!r}: "
                        "has fewer fields than its header."
                    )

                row_map = {header: row[header] for header in headers}
                if not any(value.strip() for value in row_map.values()):
                    continue

                record_number += 1
                row_values = [row_map[header] for header in headers]
                source_record_id = format_source_record_id(
                    record_number,
                    dataset_version=self.dataset_version,
                )
                row_hash = compute_source_row_hash(row_values)
                metadata = {col: row_map[col] for col in metadata_cols}

                record = SourceRecord(
                    source_record_id=source_record_id,
                    row_index=record_number,
                    source_file=source_file,
                    source_row_hash=row_hash,
                    metadata=metadata,
                )
                records.append(record)

                row_mentions, row_skipped = self.extract_from_row(
                    record, row_map, guard=guard
                )
                mentions.extend(row_mentions)
                skipped.extend(row_skipped)

        return RawExtractionBatch(
            records=tuple(records),
            mentions=tuple(mentions),
            skipped_fields=tuple(skipped),
        )
