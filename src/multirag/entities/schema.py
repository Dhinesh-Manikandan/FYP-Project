"""Core schemas and deterministic ID helpers for Member 3 entity extraction.

Implements the finalized Phase 2 schema documented in ``docs/entity-schema.md``.
No ``document_id`` field is stored on ``SourceRecord`` or ``EntityOccurrence``;
future mapping to Member 1's RAG documents uses ``RecordDocumentLink``.
No ``EXTERNAL_ID`` link method is defined because the target dataset
(``prasad22/healthcare-dataset`` v2, 15 columns) does not include ``Subject ID``
or any other persistent patient identifier.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping, Sequence

SCHEMA_VERSION = "1.0.0"

DEFAULT_DATASET_VERSION = "2"

HASH_PREFIX_LENGTH = 16


class EntityType(str, Enum):
    """Supported entity types derived from verified CSV columns."""

    PATIENT = "PATIENT"
    DOCTOR = "DOCTOR"
    HOSPITAL = "HOSPITAL"
    DIAGNOSIS = "DIAGNOSIS"
    MEDICATION = "MEDICATION"
    INSURANCE_PROVIDER = "INSURANCE_PROVIDER"


ENTITY_TYPE_CODES: Mapping[EntityType, str] = MappingProxyType(
    {
        EntityType.PATIENT: "PAT",
        EntityType.DOCTOR: "DOC",
        EntityType.HOSPITAL: "HOSP",
        EntityType.DIAGNOSIS: "DIAG",
        EntityType.MEDICATION: "MED",
        EntityType.INSURANCE_PROVIDER: "INS",
    }
)


class LinkStatus(str, Enum):
    """Linking certainty level preserved across downstream consumers."""

    CONFIRMED = "CONFIRMED"
    PROVISIONAL = "PROVISIONAL"
    AMBIGUOUS = "AMBIGUOUS"
    UNLINKED = "UNLINKED"


class LinkMethod(str, Enum):
    """Method used to determine an entity link (if any)."""

    EXACT_CONTROLLED_VOCAB = "EXACT_CONTROLLED_VOCAB"
    EXACT_NORMALIZED = "EXACT_NORMALIZED"
    NONE = "NONE"


class IdCollisionGuard:
    """Fail-loud registry ensuring truncated SHA-256 IDs never collide silently."""

    def __init__(self) -> None:
        self._id_to_key: dict[str, tuple[object, ...]] = {}

    def register(self, generated_id: str, source_key: tuple[object, ...]) -> str:
        """Register ``generated_id`` for ``source_key`` or raise on collision."""
        existing = self._id_to_key.get(generated_id)
        if existing is not None and existing != source_key:
            raise ValueError(
                f"SHA-256 truncated ID collision detected for {generated_id!r}: "
                f"existing key {existing!r} != new key {source_key!r}."
            )
        self._id_to_key[generated_id] = source_key
        return generated_id


def _sha256_hex(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()


def format_source_record_id(
    row_index: int,
    dataset_version: str = DEFAULT_DATASET_VERSION,
) -> str:
    """Format a snapshot-bound source record ID from a 1-based CSV row index.

    Matches Member 1's shared contract in ``docs/interfaces.md``:
    ``healthcare-v{dataset_version}-row-{row_index:06d}``.
    This identifier is valid only for a fixed CSV version and row ordering.
    """
    if isinstance(row_index, bool) or row_index < 1:
        raise ValueError(f"row_index must be a positive integer, got {row_index!r}.")
    if not isinstance(dataset_version, str) or not dataset_version.strip():
        raise ValueError(
            f"dataset_version must be a non-empty string, got {dataset_version!r}."
        )
    return f"healthcare-v{dataset_version}-row-{row_index:06d}"


def compute_source_row_hash(row_values: Sequence[str]) -> str:
    """Compute a full SHA-256 digest over ordered raw CSV row values.

    Uses canonical JSON array serialization so cell boundaries are unambiguous.
    """
    canonical_json = json.dumps(
        list(row_values),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def build_occurrence_id(
    source_record_id: str,
    source_attribute: str,
    entity_type: EntityType,
    mention_index: int = 0,
    guard: IdCollisionGuard | None = None,
) -> str:
    """Build a snapshot-bound deterministic occurrence ID with collision checking."""
    if mention_index < 0:
        raise ValueError(f"mention_index must be >= 0, got {mention_index!r}.")
    key = (source_record_id, source_attribute, entity_type.value, mention_index)
    payload = f"{source_record_id}|{source_attribute}|{entity_type.value}|{mention_index}"
    occurrence_id = f"OCC_{_sha256_hex(payload)[:HASH_PREFIX_LENGTH]}"
    if guard is not None:
        return guard.register(occurrence_id, key)
    return occurrence_id


def build_entity_id(
    entity_type: EntityType,
    normalized_value: str,
    guard: IdCollisionGuard | None = None,
) -> str:
    """Build an order-independent deterministic canonical entity ID.

    Refuses to generate canonical IDs for ``PATIENT`` because the dataset has
    no reliable patient identifier and name-only patient linking is disallowed.
    """
    if entity_type == EntityType.PATIENT:
        raise ValueError(
            "Cannot generate a canonical entity_id for PATIENT without a reliable "
            "patient identifier."
        )
    if not normalized_value:
        raise ValueError("normalized_value must be non-empty when generating entity_id.")
    type_code = ENTITY_TYPE_CODES[entity_type]
    key = (entity_type.value, normalized_value)
    payload = f"{entity_type.value}:{normalized_value}"
    entity_id = f"ENT_{type_code}_{_sha256_hex(payload)[:HASH_PREFIX_LENGTH]}"
    if guard is not None:
        return guard.register(entity_id, key)
    return entity_id


@dataclass(frozen=True)
class SourceRecord:
    """Immutable provenance record representing one physical CSV data row.

    ``source_record_id`` is snapshot-bound to row position. ``source_row_hash``
    is content-bound and detects exact duplicates and row reordering.
    """

    source_record_id: str
    row_index: int
    source_file: str | None
    source_row_hash: str
    metadata: Mapping[str, str]

    def __post_init__(self) -> None:
        if isinstance(self.row_index, bool) or self.row_index < 1:
            raise ValueError(f"row_index must be >= 1, got {self.row_index!r}.")
        if not self.source_record_id:
            raise ValueError("source_record_id must be non-empty.")
        if not self.source_row_hash:
            raise ValueError("source_row_hash must be non-empty.")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, object]:
        """Serialize this record to a JSON-compatible dictionary."""
        return {
            "source_record_id": self.source_record_id,
            "row_index": self.row_index,
            "source_file": self.source_file,
            "source_row_hash": self.source_row_hash,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RawEntityMention:
    """Pre-normalization entity mention emitted by an ``EntityExtractor``."""

    occurrence_id: str
    entity_type: EntityType
    original_value: str
    source_record_id: str
    source_attribute: str
    source_file: str | None = None
    extraction_method: str = "column_rule"
    mention_index: int = 0
    char_start: int | None = None
    char_end: int | None = None

    def __post_init__(self) -> None:
        if not self.occurrence_id:
            raise ValueError("occurrence_id must be non-empty.")
        if not self.original_value:
            raise ValueError("original_value must be non-empty.")
        if self.mention_index < 0:
            raise ValueError(f"mention_index must be >= 0, got {self.mention_index!r}.")
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must both be set or both be None.")
        if self.char_start is not None and self.char_end is not None:
            if self.char_start < 0 or self.char_end < self.char_start:
                raise ValueError(
                    f"Invalid character span ({self.char_start}, {self.char_end})."
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize this raw mention to a JSON-compatible dictionary."""
        return {
            "occurrence_id": self.occurrence_id,
            "entity_type": self.entity_type.value,
            "original_value": self.original_value,
            "source_record_id": self.source_record_id,
            "source_attribute": self.source_attribute,
            "source_file": self.source_file,
            "extraction_method": self.extraction_method,
            "mention_index": self.mention_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }


@dataclass(frozen=True)
class EntityOccurrence:
    """Normalized and linked entity occurrence with full source provenance."""

    occurrence_id: str
    entity_id: str | None
    entity_type: EntityType
    original_value: str
    normalized_value: str
    source_record_id: str
    source_attribute: str
    source_file: str | None = None
    extraction_method: str = "column_rule"
    mention_index: int = 0
    char_start: int | None = None
    char_end: int | None = None
    link_status: LinkStatus = LinkStatus.UNLINKED
    link_method: LinkMethod = LinkMethod.NONE
    link_confidence: float | None = None
    link_notes: str | None = None

    def __post_init__(self) -> None:
        if not self.occurrence_id:
            raise ValueError("occurrence_id must be non-empty.")
        if not self.original_value:
            raise ValueError("original_value must be non-empty.")
        if not self.normalized_value:
            raise ValueError("normalized_value must be non-empty.")
        if self.mention_index < 0:
            raise ValueError(f"mention_index must be >= 0, got {self.mention_index!r}.")
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must both be set or both be None.")
        if self.char_start is not None and self.char_end is not None:
            if self.char_start < 0 or self.char_end < self.char_start:
                raise ValueError(
                    f"Invalid character span ({self.char_start}, {self.char_end})."
                )
        if self.link_status in (LinkStatus.CONFIRMED, LinkStatus.PROVISIONAL):
            if not self.entity_id:
                raise ValueError(
                    f"entity_id is required when link_status is {self.link_status.value}."
                )
        elif self.entity_id is not None:
            raise ValueError(
                f"entity_id must be None when link_status is {self.link_status.value}."
            )
        if self.entity_type == EntityType.PATIENT and self.entity_id is not None:
            raise ValueError(
                "PATIENT occurrences must not have a canonical entity_id without a "
                "reliable patient identifier."
            )
        if self.link_confidence is not None and not (0.0 <= self.link_confidence <= 1.0):
            raise ValueError(
                f"link_confidence must be between 0.0 and 1.0, got {self.link_confidence!r}."
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize this occurrence to a JSON-compatible dictionary."""
        return {
            "occurrence_id": self.occurrence_id,
            "entity_id": self.entity_id,
            "entity_type": self.entity_type.value,
            "original_value": self.original_value,
            "normalized_value": self.normalized_value,
            "source_record_id": self.source_record_id,
            "source_attribute": self.source_attribute,
            "source_file": self.source_file,
            "extraction_method": self.extraction_method,
            "mention_index": self.mention_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "link_status": self.link_status.value,
            "link_method": self.link_method.value,
            "link_confidence": self.link_confidence,
            "link_notes": self.link_notes,
        }


@dataclass(frozen=True)
class CanonicalEntity:
    """Canonical entity entry created only for CONFIRMED or PROVISIONAL links."""

    entity_id: str
    entity_type: EntityType
    canonical_value: str
    observed_values: tuple[str, ...]
    occurrence_count: int
    source_record_count: int
    link_status: LinkStatus
    link_method: LinkMethod
    link_confidence: float | None
    notes: str | None = None

    def __post_init__(self) -> None:
        if not self.entity_id:
            raise ValueError("entity_id must be non-empty.")
        if self.entity_type == EntityType.PATIENT:
            raise ValueError(
                "CanonicalEntity entries must not be created for PATIENT without a "
                "reliable patient identifier."
            )
        if self.link_status not in (LinkStatus.CONFIRMED, LinkStatus.PROVISIONAL):
            raise ValueError(
                "CanonicalEntity link_status must be CONFIRMED or PROVISIONAL, "
                f"got {self.link_status.value}."
            )
        if self.link_method == LinkMethod.NONE:
            raise ValueError("CanonicalEntity link_method must not be NONE.")
        if self.occurrence_count < 0 or self.source_record_count < 0:
            raise ValueError("occurrence_count and source_record_count must be >= 0.")
        if self.source_record_count > self.occurrence_count:
            raise ValueError("source_record_count cannot exceed occurrence_count.")
        if self.link_confidence is not None and not (0.0 <= self.link_confidence <= 1.0):
            raise ValueError(
                f"link_confidence must be between 0.0 and 1.0, got {self.link_confidence!r}."
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize this canonical entity to a JSON-compatible dictionary."""
        return {
            "entity_id": self.entity_id,
            "entity_type": self.entity_type.value,
            "canonical_value": self.canonical_value,
            "observed_values": list(self.observed_values),
            "occurrence_count": self.occurrence_count,
            "source_record_count": self.source_record_count,
            "link_status": self.link_status.value,
            "link_method": self.link_method.value,
            "link_confidence": self.link_confidence,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class SkippedField:
    """Audit record for a missing, empty, or invalid entity cell."""

    source_record_id: str
    source_attribute: str
    entity_type: EntityType
    raw_value: str | None
    reason: str

    def to_dict(self) -> dict[str, object]:
        """Serialize this skipped-field entry to a JSON-compatible dictionary."""
        return {
            "source_record_id": self.source_record_id,
            "source_attribute": self.source_attribute,
            "entity_type": self.entity_type.value,
            "raw_value": self.raw_value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RecordDocumentLink:
    """External contract mapping CSV source records to future RAG document IDs.

    Supports 0, 1:1, 1:N (optionally scoped by ``source_attribute``), N:1, and
    M:N relationships without coupling Member 3 schemas to Member 1's document
    ID format.
    """

    source_record_id: str
    document_id: str
    source_attribute: str | None = None

    def __post_init__(self) -> None:
        if not self.source_record_id:
            raise ValueError("source_record_id must be non-empty.")
        if not self.document_id:
            raise ValueError("document_id must be non-empty.")

    def to_dict(self) -> dict[str, object]:
        """Serialize this link entry to a JSON-compatible dictionary."""
        return {
            "source_record_id": self.source_record_id,
            "document_id": self.document_id,
            "source_attribute": self.source_attribute,
        }


@dataclass(frozen=True)
class ExtractionResult:
    """Top-level output container for the extraction, normalization and linking pipeline."""

    records: tuple[SourceRecord, ...]
    occurrences: tuple[EntityOccurrence, ...]
    canonical_entities: tuple[CanonicalEntity, ...]
    skipped_fields: tuple[SkippedField, ...]
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        """Serialize the full result to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "records": [record.to_dict() for record in self.records],
            "occurrences": [occ.to_dict() for occ in self.occurrences],
            "canonical_entities": [ent.to_dict() for ent in self.canonical_entities],
            "skipped_fields": [skipped.to_dict() for skipped in self.skipped_fields],
        }
