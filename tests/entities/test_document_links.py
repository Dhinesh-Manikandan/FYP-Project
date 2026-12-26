"""Unit tests for Phase 6.2 RecordDocumentLink and DocumentChunkLink integration."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from multirag.entities import (
    ChunkAttributeLink,
    DocumentChunkLink,
    EntityDocumentIndex,
    EntityOccurrence,
    EntityType,
    LinkMethod,
    LinkStatus,
    RecordDocumentLink,
    build_entity_document_index,
    build_entity_id,
    build_occurrence_id,
    load_chunk_attribute_links,
    load_document_chunk_links,
    load_record_document_links,
)


def _write_jsonl(path: Path, entries: list[object]) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return path


def _write_csv(path: Path, headers: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return path


def _occurrence(
    source_record_id: str,
    entity_type: EntityType,
    attr: str,
    original: str,
    normalized: str,
) -> EntityOccurrence:
    if entity_type == EntityType.PATIENT:
        entity_id = None
        status = LinkStatus.UNLINKED
        method = LinkMethod.NONE
        confidence = None
    else:
        entity_id = build_entity_id(entity_type, normalized)
        status = LinkStatus.CONFIRMED
        method = LinkMethod.EXACT_CONTROLLED_VOCAB
        confidence = 1.0
    return EntityOccurrence(
        occurrence_id=build_occurrence_id(source_record_id, attr, entity_type),
        entity_id=entity_id,
        entity_type=entity_type,
        original_value=original,
        normalized_value=normalized,
        source_record_id=source_record_id,
        source_attribute=attr,
        link_status=status,
        link_method=method,
        link_confidence=confidence,
    )


def test_one_to_one_record_document_chunk_and_patient_resolution(tmp_path: Path) -> None:
    doc_csv = _write_csv(
        tmp_path / "document_manifest.csv",
        ["source_record_id", "document_id", "patient_id"],
        [["healthcare-v2-row-000001", "doc-healthcare-v2-row-000001", ""]],
    )
    chunk_csv = _write_csv(
        tmp_path / "chunk_manifest.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [
            [
                "doc-healthcare-v2-row-000001-chunk-0001",
                "doc-healthcare-v2-row-000001",
                "healthcare-v2-row-000001",
                "1",
            ]
        ],
    )

    index = build_entity_document_index(doc_csv, chunk_csv)
    diag_occ = _occurrence(
        "healthcare-v2-row-000001",
        EntityType.DIAGNOSIS,
        "Medical Condition",
        "Arthritis",
        "arthritis",
    )
    pat_occ = _occurrence(
        "healthcare-v2-row-000001",
        EntityType.PATIENT,
        "Name",
        "Synthetic One",
        "synthetic one",
    )

    assert index.documents_for_record("healthcare-v2-row-000001") == (
        "doc-healthcare-v2-row-000001",
    )
    assert index.chunks_for_document("doc-healthcare-v2-row-000001") == (
        "doc-healthcare-v2-row-000001-chunk-0001",
    )
    assert index.documents_for_occurrence(diag_occ) == ("doc-healthcare-v2-row-000001",)
    assert index.chunks_for_occurrence(diag_occ) == (
        "doc-healthcare-v2-row-000001-chunk-0001",
    )
    # PATIENT occurrences with entity_id=None still resolve via source_record_id.
    assert pat_occ.entity_id is None
    assert index.documents_for_occurrence(pat_occ) == ("doc-healthcare-v2-row-000001",)
    assert index.chunks_for_occurrence(pat_occ) == (
        "doc-healthcare-v2-row-000001-chunk-0001",
    )
    # Reverse lookups.
    assert index.source_records_for_document("doc-healthcare-v2-row-000001") == (
        "healthcare-v2-row-000001",
    )
    assert (
        index.source_record_for_chunk("doc-healthcare-v2-row-000001-chunk-0001")
        == "healthcare-v2-row-000001"
    )
    with pytest.raises(KeyError):
        index.source_record_for_chunk("missing-chunk")


def test_one_document_to_multiple_chunks_ordered_by_chunk_index(tmp_path: Path) -> None:
    doc_csv = _write_csv(
        tmp_path / "document_manifest.csv",
        ["source_record_id", "document_id"],
        [["healthcare-v2-row-000001", "doc-1"]],
    )
    # Intentionally written out of order; index must order by chunk_index.
    chunk_csv = _write_csv(
        tmp_path / "chunk_manifest.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [
            ["doc-1-chunk-0003", "doc-1", "healthcare-v2-row-000001", "3"],
            ["doc-1-chunk-0001", "doc-1", "healthcare-v2-row-000001", "1"],
            ["doc-1-chunk-0002", "doc-1", "healthcare-v2-row-000001", "2"],
        ],
    )

    index = build_entity_document_index(doc_csv, chunk_csv)
    assert index.chunks_for_document("doc-1") == (
        "doc-1-chunk-0001",
        "doc-1-chunk-0002",
        "doc-1-chunk-0003",
    )


def test_one_record_to_multiple_documents_and_attribute_scoping(tmp_path: Path) -> None:
    doc_csv = _write_csv(
        tmp_path / "document_manifest.csv",
        ["source_record_id", "document_id", "source_attribute"],
        [
            ["healthcare-v2-row-000001", "doc-clinical", "Medical Condition"],
            ["healthcare-v2-row-000001", "doc-billing", "Insurance Provider"],
            ["healthcare-v2-row-000001", "doc-full", ""],
        ],
    )
    chunk_csv = _write_csv(
        tmp_path / "chunk_manifest.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [
            ["doc-clinical-c1", "doc-clinical", "healthcare-v2-row-000001", "1"],
            ["doc-billing-c1", "doc-billing", "healthcare-v2-row-000001", "1"],
            ["doc-full-c1", "doc-full", "healthcare-v2-row-000001", "1"],
        ],
    )

    index = build_entity_document_index(doc_csv, chunk_csv)
    assert index.documents_for_record("healthcare-v2-row-000001") == (
        "doc-clinical",
        "doc-billing",
        "doc-full",
    )
    assert index.documents_for_record(
        "healthcare-v2-row-000001", source_attribute="Medical Condition"
    ) == ("doc-clinical", "doc-full")
    assert index.documents_for_record("unmapped-record") == ()

    med_occ = _occurrence(
        "healthcare-v2-row-000001",
        EntityType.MEDICATION,
        "Medication",
        "Aspirin",
        "aspirin",
    )
    # Whole-row doc-full matches any attribute; attribute-scoped docs do not.
    assert index.documents_for_occurrence(med_occ) == ("doc-full",)
    assert index.chunks_for_occurrence(med_occ) == ("doc-full-c1",)


def test_multiple_records_to_one_document(tmp_path: Path) -> None:
    doc_csv = _write_csv(
        tmp_path / "document_manifest.csv",
        ["source_record_id", "document_id"],
        [
            ["healthcare-v2-row-000001", "doc-merged"],
            ["healthcare-v2-row-000002", "doc-merged"],
        ],
    )
    chunk_csv = _write_csv(
        tmp_path / "chunk_manifest.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [["doc-merged-c1", "doc-merged", "healthcare-v2-row-000001", "1"]],
    )

    index = build_entity_document_index(doc_csv, chunk_csv)
    assert index.source_records_for_document("doc-merged") == (
        "healthcare-v2-row-000001",
        "healthcare-v2-row-000002",
    )
    assert index.source_record_for_chunk("doc-merged-c1") == "healthcare-v2-row-000001"


def test_validation_rejects_duplicates_orphans_conflicts_and_bad_indexes(
    tmp_path: Path,
) -> None:
    # Duplicate record-document link.
    dup_doc = _write_csv(
        tmp_path / "dup_doc.csv",
        ["source_record_id", "document_id"],
        [["r1", "d1"], ["r1", "d1"]],
    )
    with pytest.raises(ValueError, match="Duplicate record-to-document link"):
        load_record_document_links(dup_doc)

    # Duplicate chunk_id.
    dup_chunk = _write_csv(
        tmp_path / "dup_chunk.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [["c1", "d1", "r1", "1"], ["c1", "d1", "r1", "2"]],
    )
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        load_document_chunk_links(dup_chunk)

    # Duplicate chunk_index within a document.
    dup_idx = _write_csv(
        tmp_path / "dup_idx.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [["c1", "d1", "r1", "1"], ["c2", "d1", "r1", "1"]],
    )
    with pytest.raises(ValueError, match="Duplicate chunk_index"):
        load_document_chunk_links(dup_idx)

    # Non-contiguous chunk_index.
    gap_idx = _write_csv(
        tmp_path / "gap_idx.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [["c1", "d1", "r1", "1"], ["c2", "d1", "r1", "3"]],
    )
    with pytest.raises(ValueError, match="Non-contiguous chunk_index"):
        load_document_chunk_links(gap_idx)

    # Invalid chunk_index (non-integer and zero).
    bad_idx_text = _write_csv(
        tmp_path / "bad_idx_text.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [["c1", "d1", "r1", "abc"]],
    )
    with pytest.raises(ValueError, match="non-integer"):
        load_document_chunk_links(bad_idx_text)

    bad_idx_zero = _write_csv(
        tmp_path / "bad_idx_zero.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [["c1", "d1", "r1", "0"]],
    )
    with pytest.raises(ValueError, match="non-positive"):
        load_document_chunk_links(bad_idx_zero)

    # Orphan chunk referencing unknown document_id.
    with pytest.raises(ValueError, match="Orphan chunk"):
        EntityDocumentIndex(
            [RecordDocumentLink("r1", "d1")],
            [DocumentChunkLink("unknown-doc", "c1", 1, "r1")],
        )

    # Conflicting source_record_id on chunk for a document.
    with pytest.raises(ValueError, match="conflicting source_record_id"):
        EntityDocumentIndex(
            [RecordDocumentLink("r1", "d1")],
            [DocumentChunkLink("d1", "c1", 1, "r-other")],
        )


def test_validation_rejects_bad_headers_empty_ids_and_malformed_rows(
    tmp_path: Path,
) -> None:
    # Missing required column.
    missing_col = _write_csv(tmp_path / "missing_col.csv", ["source_record_id"], [["r1"]])
    with pytest.raises(ValueError, match="missing required column"):
        load_record_document_links(missing_col)

    # Empty header.
    empty_hdr = _write_csv(
        tmp_path / "empty_hdr.csv", ["source_record_id", "document_id", "  "], [["r1", "d1", "x"]]
    )
    with pytest.raises(ValueError, match="empty column name"):
        load_record_document_links(empty_hdr)

    # Duplicate header after stripping whitespace.
    dup_hdr = _write_csv(
        tmp_path / "dup_hdr.csv",
        ["source_record_id", "document_id", " document_id "],
        [["r1", "d1", "d2"]],
    )
    with pytest.raises(ValueError, match="duplicate column names"):
        load_record_document_links(dup_hdr)

    # Empty ID never echoes unrelated values.
    empty_id = _write_csv(
        tmp_path / "empty_id.csv",
        ["source_record_id", "document_id"],
        [["", "SECRET_DOC_VALUE"]],
    )
    with pytest.raises(ValueError, match="Empty 'source_record_id'") as exc:
        load_record_document_links(empty_id)
    assert "SECRET_DOC_VALUE" not in str(exc.value)

    # Malformed row width does not echo values.
    jagged = _write_csv(
        tmp_path / "jagged.csv",
        ["source_record_id", "document_id"],
        [["SECRET_ROW_VALUE"]],
    )
    with pytest.raises(ValueError, match="fewer fields") as exc2:
        load_record_document_links(jagged)
    assert "SECRET_ROW_VALUE" not in str(exc2.value)


def test_strict_source_record_matching_and_empty_manifests(tmp_path: Path) -> None:
    empty_docs = _write_csv(
        tmp_path / "empty_docs.csv", ["source_record_id", "document_id"], []
    )
    empty_chunks = _write_csv(
        tmp_path / "empty_chunks.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [],
    )
    empty_index = build_entity_document_index(empty_docs, empty_chunks)
    assert empty_index.source_record_ids == frozenset()
    assert empty_index.chunk_ids == frozenset()

    doc_csv = _write_csv(
        tmp_path / "docs.csv",
        ["source_record_id", "document_id"],
        [["healthcare-v2-row-000001", "doc-1"]],
    )
    chunk_csv = _write_csv(
        tmp_path / "chunks.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [["doc-1-chunk-0001", "doc-1", "healthcare-v2-row-000001", "1"]],
    )

    # Matching strict check passes.
    index = build_entity_document_index(
        doc_csv,
        chunk_csv,
        expected_source_record_ids=["healthcare-v2-row-000001"],
        strict=True,
    )
    assert index.document_ids == frozenset({"doc-1"})

    # Strict without expected IDs fails explicitly.
    with pytest.raises(ValueError, match="expected_source_record_ids is required"):
        build_entity_document_index(doc_csv, chunk_csv, strict=True)

    # Mismatch fails explicitly with counts.
    with pytest.raises(ValueError, match="1 manifest-only ID.*1 entity-only ID"):
        build_entity_document_index(
            doc_csv,
            chunk_csv,
            expected_source_record_ids=["healthcare-v2-row-999999"],
            strict=True,
        )


def test_attribute_aware_resolution_multi_chunk_spanning_and_identical_values(
    tmp_path: Path,
) -> None:
    doc_csv = _write_csv(
        tmp_path / "document_manifest.csv",
        ["source_record_id", "document_id"],
        [["healthcare-v2-row-000001", "doc-1"]],
    )
    chunk_csv = _write_csv(
        tmp_path / "chunk_manifest.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [
            ["doc-1-chunk-0003", "doc-1", "healthcare-v2-row-000001", "3"],
            ["doc-1-chunk-0001", "doc-1", "healthcare-v2-row-000001", "1"],
            ["doc-1-chunk-0002", "doc-1", "healthcare-v2-row-000001", "2"],
            ["doc-1-chunk-0004", "doc-1", "healthcare-v2-row-000001", "4"],
        ],
    )
    attr_jsonl = _write_jsonl(
        tmp_path / "chunk_attributes.jsonl",
        [
            {
                "chunk_id": "doc-1-chunk-0001",
                "document_id": "doc-1",
                "source_record_id": "healthcare-v2-row-000001",
                "source_attributes": ["Name"],
            },
            {
                "chunk_id": "doc-1-chunk-0002",
                "document_id": "doc-1",
                "source_record_id": "healthcare-v2-row-000001",
                "source_attributes": ["Medical Condition"],
            },
            {
                "chunk_id": "doc-1-chunk-0003",
                "document_id": "doc-1",
                "source_record_id": "healthcare-v2-row-000001",
                "source_attributes": ["Medical Condition", "Medication"],
            },
            {
                "chunk_id": "doc-1-chunk-0004",
                "document_id": "doc-1",
                "source_record_id": "healthcare-v2-row-000001",
                "source_attributes": ["Doctor", "Note: A, B"],
            },
        ],
    )

    index = build_entity_document_index(
        doc_csv,
        chunk_csv,
        chunk_attributes_path=attr_jsonl,
        expected_source_record_ids=["healthcare-v2-row-000001"],
        strict=True,
    )
    assert index.has_attribute_mapping is True
    assert len(index.chunk_attribute_links) == 4
    assert index.attributes_for_chunk("doc-1-chunk-0003") == (
        "Medical Condition",
        "Medication",
    )
    assert index.chunks_for_attribute("doc-1", "Medical Condition") == (
        "doc-1-chunk-0002",
        "doc-1-chunk-0003",
    )
    assert index.chunks_for_attribute("doc-1", "Note: A, B") == ("doc-1-chunk-0004",)
    assert index.chunks_for_attribute("doc-1", "Hospital") == ()
    with pytest.raises(KeyError):
        index.attributes_for_chunk("unknown-chunk")

    # PATIENT with entity_id=None resolves strictly to chunk 1.
    pat_occ = _occurrence(
        "healthcare-v2-row-000001",
        EntityType.PATIENT,
        "Name",
        "Synthetic One",
        "synthetic one",
    )
    assert pat_occ.entity_id is None
    assert index.chunks_for_occurrence(pat_occ) == ("doc-1-chunk-0001",)

    # Attribute spanning multiple chunks resolves to both in chunk_index order.
    diag_occ = _occurrence(
        "healthcare-v2-row-000001",
        EntityType.DIAGNOSIS,
        "Medical Condition",
        "Arthritis",
        "arthritis",
    )
    assert index.chunks_for_occurrence(diag_occ) == (
        "doc-1-chunk-0002",
        "doc-1-chunk-0003",
    )

    # Identical value in Medication vs Doctor resolves strictly by source_attribute.
    med_occ = _occurrence(
        "healthcare-v2-row-000001",
        EntityType.MEDICATION,
        "Medication",
        "SharedValue",
        "sharedvalue",
    )
    doc_occ = _occurrence(
        "healthcare-v2-row-000001",
        EntityType.DOCTOR,
        "Doctor",
        "SharedValue",
        "sharedvalue",
    )
    assert index.chunks_for_occurrence(med_occ) == ("doc-1-chunk-0003",)
    assert index.chunks_for_occurrence(doc_occ) == ("doc-1-chunk-0004",)


def test_attribute_aliases_and_multi_record_document_scoping(tmp_path: Path) -> None:
    doc_csv = _write_csv(
        tmp_path / "document_manifest.csv",
        ["source_record_id", "document_id"],
        [["r1", "doc-shared"], ["r2", "doc-shared"]],
    )
    chunk_csv = _write_csv(
        tmp_path / "chunk_manifest.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [
            ["c1", "doc-shared", "r1", "1"],
            ["c2", "doc-shared", "r2", "2"],
        ],
    )
    attr_jsonl = _write_jsonl(
        tmp_path / "chunk_attributes.jsonl",
        [
            {
                "chunk_id": "c1",
                "document_id": "doc-shared",
                "source_record_id": "r1",
                "source_attributes": ["Medication"],
            },
            {
                "chunk_id": "c2",
                "document_id": "doc-shared",
                "source_record_id": "r2",
                "source_attributes": ["Medication"],
            },
        ],
    )

    index = build_entity_document_index(
        doc_csv,
        chunk_csv,
        chunk_attributes_path=attr_jsonl,
        attribute_aliases={"Drug": "Medication"},
    )
    assert index.chunks_for_attribute("doc-shared", "Medication") == ("c1", "c2")
    assert index.chunks_for_attribute(
        "doc-shared", "Medication", source_record_id="r2"
    ) == ("c2",)
    assert index.chunks_for_attribute(
        "doc-shared", "Drug", source_record_id="r1"
    ) == ("c1",)

    aliased_occ = _occurrence(
        "r1",
        EntityType.MEDICATION,
        "Drug",
        "Aspirin",
        "aspirin",
    )
    assert index.chunks_for_occurrence(aliased_occ) == ("c1",)

    unmapped_occ = _occurrence(
        "r1",
        EntityType.HOSPITAL,
        "Hospital",
        "Synthetic Clinic",
        "synthetic clinic",
    )
    assert index.chunks_for_occurrence(unmapped_occ) == ()


def test_backward_compatibility_and_require_attribute_match(tmp_path: Path) -> None:
    doc_csv = _write_csv(
        tmp_path / "document_manifest.csv",
        ["source_record_id", "document_id"],
        [["r1", "doc-1"]],
    )
    chunk_csv = _write_csv(
        tmp_path / "chunk_manifest.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [
            ["c1", "doc-1", "r1", "1"],
            ["c2", "doc-1", "r1", "2"],
        ],
    )

    index = build_entity_document_index(doc_csv, chunk_csv)
    assert index.has_attribute_mapping is False
    assert index.chunk_attribute_links == ()

    occ = _occurrence("r1", EntityType.DIAGNOSIS, "Medical Condition", "Asthma", "asthma")
    assert index.chunks_for_occurrence(occ) == ("c1", "c2")
    with pytest.raises(ValueError, match="required but not loaded"):
        index.chunks_for_occurrence(occ, require_attribute_match=True)
    with pytest.raises(ValueError, match="not loaded"):
        index.chunks_for_attribute("doc-1", "Medical Condition")


def test_chunk_attribute_validation_errors(tmp_path: Path) -> None:
    # Malformed JSON.
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON at line 1"):
        load_chunk_attribute_links(bad_json)

    # Non-object JSON line.
    non_obj = _write_jsonl(tmp_path / "non_obj.jsonl", [["c1", "d1"]])
    with pytest.raises(ValueError, match="Expected JSON object"):
        load_chunk_attribute_links(non_obj)

    # Missing required field.
    missing_field = _write_jsonl(
        tmp_path / "missing.jsonl",
        [{"chunk_id": "c1", "document_id": "d1", "source_record_id": "r1"}],
    )
    with pytest.raises(ValueError, match="Missing required field"):
        load_chunk_attribute_links(missing_field)

    # Empty attribute name.
    empty_attr = _write_jsonl(
        tmp_path / "empty_attr.jsonl",
        [
            {
                "chunk_id": "c1",
                "document_id": "d1",
                "source_record_id": "r1",
                "source_attributes": ["Name", "  "],
            }
        ],
    )
    with pytest.raises(ValueError, match="Invalid or empty attribute name"):
        load_chunk_attribute_links(empty_attr)

    # Duplicate attribute name in same chunk.
    dup_attr = _write_jsonl(
        tmp_path / "dup_attr.jsonl",
        [
            {
                "chunk_id": "c1",
                "document_id": "d1",
                "source_record_id": "r1",
                "source_attributes": ["Name", "Name"],
            }
        ],
    )
    with pytest.raises(ValueError, match="Duplicate attribute"):
        load_chunk_attribute_links(dup_attr)

    # Duplicate chunk_id in file.
    dup_chunk = _write_jsonl(
        tmp_path / "dup_chunk.jsonl",
        [
            {
                "chunk_id": "c1",
                "document_id": "d1",
                "source_record_id": "r1",
                "source_attributes": ["Name"],
            },
            {
                "chunk_id": "c1",
                "document_id": "d1",
                "source_record_id": "r1",
                "source_attributes": ["Age"],
            },
        ],
    )
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        load_chunk_attribute_links(dup_chunk)

    # Dataclass rejects bare string as source_attributes.
    with pytest.raises(ValueError, match="sequence of attribute name strings"):
        ChunkAttributeLink("c1", "d1", "r1", "Name")  # type: ignore[arg-type]

    # Unknown chunk_id, mismatched document_id, mismatched source_record_id.
    doc_links = [RecordDocumentLink("r1", "d1")]
    chunk_links = [DocumentChunkLink("d1", "c1", 1, "r1")]
    with pytest.raises(ValueError, match="Unknown chunk_id"):
        EntityDocumentIndex(
            doc_links,
            chunk_links,
            chunk_attribute_links=[ChunkAttributeLink("c-missing", "d1", "r1", ("Name",))],
        )
    with pytest.raises(ValueError, match="Mismatched document_id"):
        EntityDocumentIndex(
            doc_links,
            chunk_links,
            chunk_attribute_links=[ChunkAttributeLink("c1", "d-other", "r1", ("Name",))],
        )
    with pytest.raises(ValueError, match="Mismatched source_record_id"):
        EntityDocumentIndex(
            doc_links,
            chunk_links,
            chunk_attribute_links=[ChunkAttributeLink("c1", "d1", "r-other", ("Name",))],
        )

    # Strict mode rejects incomplete chunk coverage.
    doc_csv = _write_csv(
        tmp_path / "docs.csv",
        ["source_record_id", "document_id"],
        [["r1", "d1"]],
    )
    chunk_csv = _write_csv(
        tmp_path / "chunks.csv",
        ["chunk_id", "document_id", "source_record_id", "chunk_index"],
        [["c1", "d1", "r1", "1"], ["c2", "d1", "r1", "2"]],
    )
    partial_attr = _write_jsonl(
        tmp_path / "partial.jsonl",
        [
            {
                "chunk_id": "c1",
                "document_id": "d1",
                "source_record_id": "r1",
                "source_attributes": ["Name"],
            }
        ],
    )
    with pytest.raises(ValueError, match="1 chunk\\(s\\) missing"):
        build_entity_document_index(
            doc_csv,
            chunk_csv,
            chunk_attributes_path=partial_attr,
            expected_source_record_ids=["r1"],
            strict=True,
        )
