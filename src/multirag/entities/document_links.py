"""Validated integration bridge connecting Member 3 entities to Member 1 manifests.

Derives in-memory mappings on demand from Member 1's existing CSV manifests
(``document_manifest.csv`` and ``chunk_manifest.csv``) and optional
attribute-to-chunk provenance JSONL (``chunk_attributes.jsonl``) without
modifying any entity/document schemas or existing generated outputs.

Design boundaries:
    - ``RecordDocumentLink`` remains strictly ``source_record_id (+ optional
      source_attribute) -> document_id``.
    - ``DocumentChunkLink`` remains separate: ``document_id -> chunk_id`` with
      1-based ``chunk_index`` ordering.
    - ``ChunkAttributeLink`` records which source CSV column(s) contributed text
      to each chunk (provenance only, not character-level entity spans).
    - When ``chunk_attribute_links`` is omitted, ``chunks_for_occurrence()``
      preserves Phase 6.2 fallback behavior by returning all ordered chunks
      belonging to the occurrence's mapped document(s).
    - Uses Python standard library only. Validation errors never echo
      healthcare record values.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from .schema import EntityOccurrence, RecordDocumentLink

DOCUMENT_MANIFEST_REQUIRED_COLUMNS: tuple[str, ...] = (
    "source_record_id",
    "document_id",
)
CHUNK_MANIFEST_REQUIRED_COLUMNS: tuple[str, ...] = (
    "chunk_id",
    "document_id",
    "source_record_id",
    "chunk_index",
)
CHUNK_ATTRIBUTES_REQUIRED_FIELDS: tuple[str, ...] = (
    "chunk_id",
    "document_id",
    "source_record_id",
    "source_attributes",
)


@dataclass(frozen=True)
class DocumentChunkLink:
    """Immutable link representing a single ordered chunk within a document."""

    document_id: str
    chunk_id: str
    chunk_index: int
    source_record_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string.")
        if isinstance(self.chunk_index, bool) or not isinstance(self.chunk_index, int):
            raise ValueError(
                f"chunk_index must be an integer, got {type(self.chunk_index).__name__}."
            )
        if self.chunk_index < 1:
            raise ValueError(f"chunk_index must be >= 1, got {self.chunk_index}.")
        if self.source_record_id is not None and (
            not isinstance(self.source_record_id, str)
            or not self.source_record_id.strip()
        ):
            raise ValueError("source_record_id must be a non-empty string or None.")

    def to_dict(self) -> dict[str, object]:
        """Serialize this chunk link to a JSON-compatible dictionary."""
        return {
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "source_record_id": self.source_record_id,
        }


@dataclass(frozen=True)
class ChunkAttributeLink:
    """Immutable provenance mapping one chunk back to its source CSV attributes."""

    chunk_id: str
    document_id: str
    source_record_id: str
    source_attributes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string.")
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        if (
            not isinstance(self.source_record_id, str)
            or not self.source_record_id.strip()
        ):
            raise ValueError("source_record_id must be a non-empty string.")
        if isinstance(self.source_attributes, (str, bytes)):
            raise ValueError(
                "source_attributes must be a sequence of attribute name strings."
            )
        attrs = tuple(self.source_attributes)
        seen: set[str] = set()
        for attr in attrs:
            if not isinstance(attr, str) or not attr.strip():
                raise ValueError(
                    "source_attributes entries must be non-empty strings."
                )
            if attr in seen:
                raise ValueError(
                    f"Duplicate attribute {attr!r} for chunk_id {self.chunk_id!r}."
                )
            seen.add(attr)
        object.__setattr__(self, "source_attributes", attrs)

    def to_dict(self) -> dict[str, object]:
        """Serialize this chunk attribute link to a JSON-compatible dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source_record_id": self.source_record_id,
            "source_attributes": list(self.source_attributes),
        }


def _validate_manifest_headers(
    headers: Sequence[str] | None,
    required_columns: Sequence[str],
    source_name: str,
) -> tuple[str, ...]:
    if not headers:
        raise ValueError(f"Manifest {source_name!r} is empty or missing a header row.")

    normalized = tuple(col.strip() for col in headers)
    if any(not col for col in normalized):
        raise ValueError(f"Manifest {source_name!r} contains an empty column name.")

    seen: set[str] = set()
    duplicates: list[str] = []
    for col in normalized:
        if col in seen:
            duplicates.append(col)
        seen.add(col)
    if duplicates:
        raise ValueError(
            f"Manifest {source_name!r} contains duplicate column names: {duplicates}."
        )

    missing = [col for col in required_columns if col not in seen]
    if missing:
        raise ValueError(
            f"Manifest {source_name!r} is missing required column(s): {missing}."
        )

    return normalized


def _iter_manifest_rows(
    csv_path: str | Path,
    required_columns: Sequence[str],
    *,
    encoding: str = "utf-8-sig",
) -> list[tuple[int, dict[str, str]]]:
    path = Path(csv_path)
    source_name = path.name
    rows: list[tuple[int, dict[str, str]]] = []

    with path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.DictReader(handle)
        headers = _validate_manifest_headers(
            reader.fieldnames, required_columns, source_name
        )
        reader.fieldnames = list(headers)

        for row in reader:
            if row is None:
                continue
            if None in row:
                raise ValueError(
                    f"Malformed CSV row {reader.line_num} in {source_name!r}: "
                    "has more fields than its header."
                )
            if all(value is None or not value.strip() for value in row.values()):
                continue
            if any(row.get(header) is None for header in headers):
                raise ValueError(
                    f"Malformed CSV row {reader.line_num} in {source_name!r}: "
                    "has fewer fields than its header."
                )
            rows.append((reader.line_num, {header: row[header] for header in headers}))

    return rows


def _require_non_empty_id(
    row: Mapping[str, str],
    column: str,
    line_num: int,
    source_name: str,
) -> str:
    value = row[column].strip()
    if not value:
        raise ValueError(
            f"Empty {column!r} at CSV row {line_num} in {source_name!r}."
        )
    return value


def _parse_chunk_index(raw_value: str, line_num: int, source_name: str) -> int:
    stripped = raw_value.strip()
    if not stripped:
        raise ValueError(
            f"Empty 'chunk_index' at CSV row {line_num} in {source_name!r}."
        )
    try:
        parsed = int(stripped)
    except ValueError as exc:
        raise ValueError(
            f"Invalid non-integer 'chunk_index' at CSV row {line_num} in {source_name!r}."
        ) from exc
    if parsed < 1:
        raise ValueError(
            f"Invalid non-positive 'chunk_index' ({parsed}) at CSV row {line_num} "
            f"in {source_name!r}."
        )
    return parsed


def _validate_contiguous_chunk_indexes(
    links: Sequence[DocumentChunkLink],
    source_name: str,
) -> None:
    indexes_by_doc: dict[str, list[int]] = defaultdict(list)
    for link in links:
        indexes_by_doc[link.document_id].append(link.chunk_index)

    for document_id in sorted(indexes_by_doc):
        indexes = sorted(indexes_by_doc[document_id])
        if len(set(indexes)) != len(indexes):
            raise ValueError(
                f"Duplicate chunk_index detected for document {document_id!r} "
                f"in {source_name!r}."
            )
        expected = list(range(1, len(indexes) + 1))
        if indexes != expected:
            raise ValueError(
                f"Non-contiguous chunk_index sequence for document {document_id!r} "
                f"in {source_name!r}: expected 1..{len(indexes)}, found {indexes}."
            )


def load_record_document_links(
    document_manifest_path: str | Path,
    *,
    encoding: str = "utf-8-sig",
) -> tuple[RecordDocumentLink, ...]:
    """Load and validate ``RecordDocumentLink`` entries from a document manifest CSV."""
    path = Path(document_manifest_path)
    source_name = path.name
    rows = _iter_manifest_rows(
        path, DOCUMENT_MANIFEST_REQUIRED_COLUMNS, encoding=encoding
    )

    links: list[RecordDocumentLink] = []
    seen_keys: set[tuple[str, str, str | None]] = set()
    for line_num, row in rows:
        source_record_id = _require_non_empty_id(
            row, "source_record_id", line_num, source_name
        )
        document_id = _require_non_empty_id(row, "document_id", line_num, source_name)

        source_attribute: str | None = None
        if "source_attribute" in row:
            raw_attr = row["source_attribute"].strip()
            source_attribute = raw_attr if raw_attr else None

        key = (source_record_id, document_id, source_attribute)
        if key in seen_keys:
            raise ValueError(
                f"Duplicate record-to-document link at CSV row {line_num} in {source_name!r} "
                f"for source_record_id={source_record_id!r}, document_id={document_id!r}."
            )
        seen_keys.add(key)

        links.append(
            RecordDocumentLink(
                source_record_id=source_record_id,
                document_id=document_id,
                source_attribute=source_attribute,
            )
        )

    return tuple(links)


def load_document_chunk_links(
    chunk_manifest_path: str | Path,
    *,
    encoding: str = "utf-8-sig",
) -> tuple[DocumentChunkLink, ...]:
    """Load and validate ``DocumentChunkLink`` entries from a chunk manifest CSV."""
    path = Path(chunk_manifest_path)
    source_name = path.name
    rows = _iter_manifest_rows(
        path, CHUNK_MANIFEST_REQUIRED_COLUMNS, encoding=encoding
    )

    links: list[DocumentChunkLink] = []
    seen_chunk_ids: set[str] = set()
    for line_num, row in rows:
        chunk_id = _require_non_empty_id(row, "chunk_id", line_num, source_name)
        document_id = _require_non_empty_id(row, "document_id", line_num, source_name)
        source_record_id = _require_non_empty_id(
            row, "source_record_id", line_num, source_name
        )
        chunk_index = _parse_chunk_index(row["chunk_index"], line_num, source_name)

        if chunk_id in seen_chunk_ids:
            raise ValueError(
                f"Duplicate chunk_id {chunk_id!r} at CSV row {line_num} in {source_name!r}."
            )
        seen_chunk_ids.add(chunk_id)

        links.append(
            DocumentChunkLink(
                document_id=document_id,
                chunk_id=chunk_id,
                chunk_index=chunk_index,
                source_record_id=source_record_id,
            )
        )

    _validate_contiguous_chunk_indexes(links, source_name)
    return tuple(links)


def _require_non_empty_json_str(
    payload: Mapping[str, object],
    field: str,
    line_num: int,
    source_name: str,
) -> str:
    value = payload[field]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Invalid or empty {field!r} at JSONL line {line_num} in {source_name!r}."
        )
    return value.strip()


def load_chunk_attribute_links(
    chunk_attributes_path: str | Path,
    *,
    encoding: str = "utf-8-sig",
) -> tuple[ChunkAttributeLink, ...]:
    """Load and validate ``ChunkAttributeLink`` entries from ``chunk_attributes.jsonl``."""
    path = Path(chunk_attributes_path)
    source_name = path.name
    links: list[ChunkAttributeLink] = []
    seen_chunk_ids: set[str] = set()

    with path.open("r", encoding=encoding) as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON at line {line_num} in {source_name!r}."
                ) from exc

            if not isinstance(payload, dict):
                raise ValueError(
                    f"Expected JSON object at line {line_num} in {source_name!r}."
                )

            missing = [
                field for field in CHUNK_ATTRIBUTES_REQUIRED_FIELDS if field not in payload
            ]
            if missing:
                raise ValueError(
                    f"Missing required field(s) {missing} at line {line_num} "
                    f"in {source_name!r}."
                )

            chunk_id = _require_non_empty_json_str(
                payload, "chunk_id", line_num, source_name
            )
            document_id = _require_non_empty_json_str(
                payload, "document_id", line_num, source_name
            )
            source_record_id = _require_non_empty_json_str(
                payload, "source_record_id", line_num, source_name
            )

            raw_attributes = payload["source_attributes"]
            if not isinstance(raw_attributes, list):
                raise ValueError(
                    f"Field 'source_attributes' must be a JSON array at line {line_num} "
                    f"in {source_name!r}."
                )

            seen_attrs: set[str] = set()
            validated_attrs: list[str] = []
            for attr in raw_attributes:
                if not isinstance(attr, str) or not attr.strip():
                    raise ValueError(
                        f"Invalid or empty attribute name in 'source_attributes' "
                        f"at line {line_num} in {source_name!r}."
                    )
                if attr in seen_attrs:
                    raise ValueError(
                        f"Duplicate attribute {attr!r} for chunk_id {chunk_id!r} "
                        f"at line {line_num} in {source_name!r}."
                    )
                seen_attrs.add(attr)
                validated_attrs.append(attr)

            if chunk_id in seen_chunk_ids:
                raise ValueError(
                    f"Duplicate chunk_id {chunk_id!r} at line {line_num} "
                    f"in {source_name!r}."
                )
            seen_chunk_ids.add(chunk_id)

            links.append(
                ChunkAttributeLink(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    source_record_id=source_record_id,
                    source_attributes=tuple(validated_attrs),
                )
            )

    return tuple(links)


def _dedupe_preserve_order(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return tuple(ordered)


class EntityDocumentIndex:
    """Validated bidirectional in-memory index across records, documents and chunks.

    Supports 0, 1:1, 1:N (whole-row or attribute-scoped), N:1, and M:N
    record-to-document mappings as well as 1:N ordered document-to-chunk
    mappings and optional chunk-level attribute provenance. ``PATIENT``
    occurrences resolve purely via ``source_record_id`` even when ``entity_id``
    is ``None``.

    Fallback behavior:
        When ``chunk_attribute_links`` is not supplied,
        ``chunks_for_occurrence()`` preserves Phase 6.2 behavior by returning
        all ordered chunks associated with the occurrence's mapped document(s),
        unless ``require_attribute_match=True`` is requested.
    """

    def __init__(
        self,
        record_document_links: Sequence[RecordDocumentLink],
        document_chunk_links: Sequence[DocumentChunkLink],
        *,
        chunk_attribute_links: Sequence[ChunkAttributeLink] | None = None,
        attribute_aliases: Mapping[str, str] | None = None,
    ) -> None:
        doc_links = tuple(record_document_links)
        chunk_links = tuple(document_chunk_links)

        seen_doc_links: set[tuple[str, str, str | None]] = set()
        record_to_links: dict[str, list[RecordDocumentLink]] = defaultdict(list)
        doc_to_records: dict[str, list[str]] = defaultdict(list)
        for link in doc_links:
            key = (link.source_record_id, link.document_id, link.source_attribute)
            if key in seen_doc_links:
                raise ValueError(
                    "Duplicate record-to-document link for "
                    f"source_record_id={link.source_record_id!r}, "
                    f"document_id={link.document_id!r}."
                )
            seen_doc_links.add(key)
            record_to_links[link.source_record_id].append(link)
            doc_to_records[link.document_id].append(link.source_record_id)

        known_docs = set(doc_to_records)
        doc_to_record_sets = {
            doc_id: set(rec_ids) for doc_id, rec_ids in doc_to_records.items()
        }

        seen_chunk_ids: set[str] = set()
        chunks_by_doc: dict[str, list[DocumentChunkLink]] = defaultdict(list)
        chunk_to_record: dict[str, str] = {}
        chunk_to_doc: dict[str, str] = {}
        chunk_to_index: dict[str, int] = {}
        for chunk in chunk_links:
            if chunk.chunk_id in seen_chunk_ids:
                raise ValueError(f"Duplicate chunk_id {chunk.chunk_id!r}.")
            seen_chunk_ids.add(chunk.chunk_id)

            if chunk.document_id not in known_docs:
                raise ValueError(
                    f"Orphan chunk {chunk.chunk_id!r} references unknown "
                    f"document_id {chunk.document_id!r}."
                )

            mapped_records = doc_to_record_sets[chunk.document_id]
            if chunk.source_record_id is not None:
                if chunk.source_record_id not in mapped_records:
                    raise ValueError(
                        f"Chunk {chunk.chunk_id!r} references conflicting "
                        f"source_record_id {chunk.source_record_id!r} for "
                        f"document_id {chunk.document_id!r}."
                    )
                resolved_record_id = chunk.source_record_id
            elif len(mapped_records) == 1:
                resolved_record_id = next(iter(mapped_records))
            else:
                raise ValueError(
                    f"Chunk {chunk.chunk_id!r} omits source_record_id for "
                    f"multi-record document {chunk.document_id!r}."
                )

            chunks_by_doc[chunk.document_id].append(chunk)
            chunk_to_record[chunk.chunk_id] = resolved_record_id
            chunk_to_doc[chunk.chunk_id] = chunk.document_id
            chunk_to_index[chunk.chunk_id] = chunk.chunk_index

        _validate_contiguous_chunk_indexes(chunk_links, "EntityDocumentIndex")

        validated_aliases: dict[str, str] = {}
        if attribute_aliases is not None:
            for src_name, dst_name in attribute_aliases.items():
                if not isinstance(src_name, str) or not src_name.strip():
                    raise ValueError(
                        "attribute_aliases keys must be non-empty strings."
                    )
                if not isinstance(dst_name, str) or not dst_name.strip():
                    raise ValueError(
                        "attribute_aliases values must be non-empty strings."
                    )
                validated_aliases[src_name] = dst_name

        has_attribute_mapping = chunk_attribute_links is not None
        attr_links: tuple[ChunkAttributeLink, ...] = ()
        chunk_to_attributes: dict[str, tuple[str, ...]] = {}
        doc_record_attr_lists: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        doc_attr_lists: dict[tuple[str, str], list[str]] = defaultdict(list)
        if chunk_attribute_links is not None:
            attr_links = tuple(chunk_attribute_links)
            seen_attr_chunks: set[str] = set()
            for attr_link in attr_links:
                if attr_link.chunk_id in seen_attr_chunks:
                    raise ValueError(
                        f"Duplicate attribute mapping for chunk_id {attr_link.chunk_id!r}."
                    )
                seen_attr_chunks.add(attr_link.chunk_id)

                if attr_link.chunk_id not in chunk_to_doc:
                    raise ValueError(
                        f"Unknown chunk_id {attr_link.chunk_id!r} in attribute mapping."
                    )
                if attr_link.document_id != chunk_to_doc[attr_link.chunk_id]:
                    raise ValueError(
                        f"Mismatched document_id {attr_link.document_id!r} for "
                        f"chunk_id {attr_link.chunk_id!r} in attribute mapping."
                    )
                if attr_link.source_record_id != chunk_to_record[attr_link.chunk_id]:
                    raise ValueError(
                        f"Mismatched source_record_id {attr_link.source_record_id!r} for "
                        f"chunk_id {attr_link.chunk_id!r} in attribute mapping."
                    )

                chunk_to_attributes[attr_link.chunk_id] = attr_link.source_attributes
                for attr_name in attr_link.source_attributes:
                    doc_record_attr_lists[
                        (attr_link.document_id, attr_link.source_record_id, attr_name)
                    ].append(attr_link.chunk_id)
                    doc_attr_lists[(attr_link.document_id, attr_name)].append(
                        attr_link.chunk_id
                    )

        self._record_document_links: tuple[RecordDocumentLink, ...] = doc_links
        self._document_chunk_links: tuple[DocumentChunkLink, ...] = chunk_links
        self._has_attribute_mapping: bool = has_attribute_mapping
        self._chunk_attribute_links: tuple[ChunkAttributeLink, ...] = attr_links
        self._attribute_aliases: Mapping[str, str] = MappingProxyType(validated_aliases)
        self._record_to_links: Mapping[str, tuple[RecordDocumentLink, ...]] = (
            MappingProxyType(
                {rec_id: tuple(items) for rec_id, items in record_to_links.items()}
            )
        )
        self._doc_to_records: Mapping[str, tuple[str, ...]] = MappingProxyType(
            {
                doc_id: _dedupe_preserve_order(rec_ids)
                for doc_id, rec_ids in doc_to_records.items()
            }
        )
        self._doc_to_chunks: Mapping[str, tuple[str, ...]] = MappingProxyType(
            {
                doc_id: tuple(
                    c.chunk_id for c in sorted(items, key=lambda c: c.chunk_index)
                )
                for doc_id, items in chunks_by_doc.items()
            }
        )
        self._chunk_to_record: Mapping[str, str] = MappingProxyType(chunk_to_record)
        self._chunk_to_attributes: Mapping[str, tuple[str, ...]] = MappingProxyType(
            chunk_to_attributes
        )
        self._doc_record_attr_to_chunks: Mapping[
            tuple[str, str, str], tuple[str, ...]
        ] = MappingProxyType(
            {
                key: _dedupe_preserve_order(
                    sorted(items, key=lambda cid: chunk_to_index[cid])
                )
                for key, items in doc_record_attr_lists.items()
            }
        )
        self._doc_attr_to_chunks: Mapping[tuple[str, str], tuple[str, ...]] = (
            MappingProxyType(
                {
                    key: _dedupe_preserve_order(
                        sorted(items, key=lambda cid: chunk_to_index[cid])
                    )
                    for key, items in doc_attr_lists.items()
                }
            )
        )

    def _resolve_attribute(self, source_attribute: str) -> str:
        return self._attribute_aliases.get(source_attribute, source_attribute)

    @property
    def record_document_links(self) -> tuple[RecordDocumentLink, ...]:
        return self._record_document_links

    @property
    def document_chunk_links(self) -> tuple[DocumentChunkLink, ...]:
        return self._document_chunk_links

    @property
    def has_attribute_mapping(self) -> bool:
        """Return ``True`` when chunk-level attribute provenance is loaded."""
        return self._has_attribute_mapping

    @property
    def chunk_attribute_links(self) -> tuple[ChunkAttributeLink, ...]:
        """Return loaded ``ChunkAttributeLink`` entries (empty if absent)."""
        return self._chunk_attribute_links

    @property
    def source_record_ids(self) -> frozenset[str]:
        return frozenset(self._record_to_links)

    @property
    def document_ids(self) -> frozenset[str]:
        return frozenset(self._doc_to_records)

    @property
    def chunk_ids(self) -> frozenset[str]:
        return frozenset(self._chunk_to_record)

    def attributes_for_chunk(self, chunk_id: str) -> tuple[str, ...]:
        """Return ordered unique ``source_attribute`` names present in ``chunk_id``."""
        if chunk_id not in self._chunk_to_record:
            raise KeyError(f"Unknown chunk_id: {chunk_id!r}.")
        return self._chunk_to_attributes.get(chunk_id, ())

    def chunks_for_attribute(
        self,
        document_id: str,
        source_attribute: str,
        source_record_id: str | None = None,
    ) -> tuple[str, ...]:
        """Return ordered ``chunk_id`` values containing ``source_attribute``.

        Raises ``ValueError`` if no attribute-to-chunk mapping was loaded.
        When ``source_record_id`` is provided, restricts matches to chunks owned
        by that source record (useful for N:1 merged documents).
        """
        if not self._has_attribute_mapping:
            raise ValueError("Attribute-to-chunk mapping is not loaded.")
        resolved_attribute = self._resolve_attribute(source_attribute)
        if source_record_id is not None:
            return self._doc_record_attr_to_chunks.get(
                (document_id, source_record_id, resolved_attribute), ()
            )
        return self._doc_attr_to_chunks.get((document_id, resolved_attribute), ())

    def documents_for_record(
        self,
        source_record_id: str,
        source_attribute: str | None = None,
    ) -> tuple[str, ...]:
        """Return ordered unique ``document_id`` values mapped from ``source_record_id``.

        When ``source_attribute`` is ``None``, returns all documents linked to
        the record. When ``source_attribute`` is provided, returns links scoped
        to the entire row (``link.source_attribute is None``) or to that exact
        attribute.
        """
        links = self._record_to_links.get(source_record_id)
        if not links:
            return ()
        if source_attribute is None:
            return _dedupe_preserve_order(link.document_id for link in links)
        return _dedupe_preserve_order(
            link.document_id
            for link in links
            if link.source_attribute is None or link.source_attribute == source_attribute
        )

    def chunks_for_document(self, document_id: str) -> tuple[str, ...]:
        """Return ``chunk_id`` values for ``document_id`` ordered by ``chunk_index``."""
        return self._doc_to_chunks.get(document_id, ())

    def documents_for_occurrence(self, occurrence: EntityOccurrence) -> tuple[str, ...]:
        """Resolve an ``EntityOccurrence`` (including ``PATIENT``) to document IDs."""
        return self.documents_for_record(
            occurrence.source_record_id,
            source_attribute=occurrence.source_attribute,
        )

    def chunks_for_occurrence(
        self,
        occurrence: EntityOccurrence,
        *,
        require_attribute_match: bool = False,
    ) -> tuple[str, ...]:
        """Resolve an ``EntityOccurrence`` to ordered chunk IDs across its documents.

        When attribute mapping is loaded, returns only chunks tagged with
        ``(occurrence.source_record_id, occurrence.source_attribute)`` ordered by
        ``chunk_index``.

        When attribute mapping is unavailable:
            - Default (``require_attribute_match=False``): preserves Phase 6.2
              fallback by returning all ordered chunks for the mapped document(s).
            - ``require_attribute_match=True``: raises ``ValueError`` instead of
              falling back.
        """
        doc_ids = self.documents_for_occurrence(occurrence)
        if not self._has_attribute_mapping:
            if require_attribute_match:
                raise ValueError(
                    "Attribute-to-chunk mapping is required but not loaded."
                )
            return _dedupe_preserve_order(
                chunk_id
                for doc_id in doc_ids
                for chunk_id in self._doc_to_chunks.get(doc_id, ())
            )

        resolved_attribute = self._resolve_attribute(occurrence.source_attribute)
        return _dedupe_preserve_order(
            chunk_id
            for doc_id in doc_ids
            for chunk_id in self._doc_record_attr_to_chunks.get(
                (doc_id, occurrence.source_record_id, resolved_attribute), ()
            )
        )

    def source_records_for_document(self, document_id: str) -> tuple[str, ...]:
        """Return ordered unique ``source_record_id`` values linked to ``document_id``."""
        return self._doc_to_records.get(document_id, ())

    def source_record_for_chunk(self, chunk_id: str) -> str:
        """Return the ``source_record_id`` associated with ``chunk_id``."""
        if chunk_id not in self._chunk_to_record:
            raise KeyError(f"Unknown chunk_id: {chunk_id!r}.")
        return self._chunk_to_record[chunk_id]


def build_entity_document_index(
    document_manifest_path: str | Path,
    chunk_manifest_path: str | Path,
    *,
    chunk_attributes_path: str | Path | None = None,
    attribute_aliases: Mapping[str, str] | None = None,
    expected_source_record_ids: Iterable[str] | None = None,
    strict: bool = False,
    encoding: str = "utf-8-sig",
) -> EntityDocumentIndex:
    """Build a validated ``EntityDocumentIndex`` from Member 1's manifests.

    Default mode (``strict=False``):
        Validates CSV manifests (and optional ``chunk_attributes.jsonl``) and
        all internal record/document/chunk relationships without requiring
        Member 3's source record IDs or complete chunk attribute coverage.

    Strict mode (``strict=True``):
        Requires ``expected_source_record_ids`` (for example, Member 3's loaded
        ``SourceRecord.source_record_id`` values) and raises ``ValueError`` if
        either side contains unmatched IDs. When ``chunk_attributes_path`` is
        also provided, requires every ``chunk_id`` in ``chunk_manifest.csv`` to
        have an attribute mapping entry.
    """
    doc_links = load_record_document_links(document_manifest_path, encoding=encoding)
    chunk_links = load_document_chunk_links(chunk_manifest_path, encoding=encoding)
    attr_links = (
        load_chunk_attribute_links(chunk_attributes_path, encoding=encoding)
        if chunk_attributes_path is not None
        else None
    )
    index = EntityDocumentIndex(
        doc_links,
        chunk_links,
        chunk_attribute_links=attr_links,
        attribute_aliases=attribute_aliases,
    )

    if strict:
        if expected_source_record_ids is None:
            raise ValueError(
                "expected_source_record_ids is required when strict=True."
            )
        expected_set = set(expected_source_record_ids)
        manifest_set = index.source_record_ids
        manifest_only = manifest_set - expected_set
        expected_only = expected_set - manifest_set
        if manifest_only or expected_only:
            raise ValueError(
                "Source record ID mismatch between manifests and expected entity records: "
                f"{len(manifest_only)} manifest-only ID(s), "
                f"{len(expected_only)} entity-only ID(s)."
            )
        if attr_links is not None:
            mapped_chunk_ids = {link.chunk_id for link in attr_links}
            missing_chunk_ids = index.chunk_ids - mapped_chunk_ids
            if missing_chunk_ids:
                raise ValueError(
                    "Incomplete attribute-to-chunk mapping: "
                    f"{len(missing_chunk_ids)} chunk(s) missing from chunk attributes file."
                )

    return index
