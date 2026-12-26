"""Unit tests for Phase 2 schemas and deterministic ID generation helpers."""

from __future__ import annotations

import pytest

from multirag.entities import (
    ENTITY_TYPE_CODES,
    SCHEMA_VERSION,
    CanonicalEntity,
    EntityOccurrence,
    EntityType,
    ExtractionResult,
    IdCollisionGuard,
    LinkMethod,
    LinkStatus,
    RecordDocumentLink,
    SkippedField,
    SourceRecord,
    build_entity_id,
    build_occurrence_id,
    compute_source_row_hash,
    format_source_record_id,
)


def test_enums_match_finalized_phase2_schema() -> None:
    assert [t.value for t in EntityType] == [
        "PATIENT",
        "DOCTOR",
        "HOSPITAL",
        "DIAGNOSIS",
        "MEDICATION",
        "INSURANCE_PROVIDER",
    ]
    assert [s.value for s in LinkStatus] == [
        "CONFIRMED",
        "PROVISIONAL",
        "AMBIGUOUS",
        "UNLINKED",
    ]
    assert [m.value for m in LinkMethod] == [
        "EXACT_CONTROLLED_VOCAB",
        "EXACT_NORMALIZED",
        "NONE",
    ]
    assert "EXTERNAL_ID" not in LinkMethod.__members__
    assert set(ENTITY_TYPE_CODES) == set(EntityType)


def test_source_record_and_occurrence_omit_document_id() -> None:
    record = SourceRecord(
        source_record_id="healthcare-v2-row-000001",
        row_index=1,
        source_file="synthetic.csv",
        source_row_hash=compute_source_row_hash(["a", "b"]),
        metadata={"Age": "30"},
    )
    occurrence = EntityOccurrence(
        occurrence_id=build_occurrence_id("healthcare-v2-row-000001", "Name", EntityType.PATIENT),
        entity_id=None,
        entity_type=EntityType.PATIENT,
        original_value="Synthetic Patient",
        normalized_value="synthetic patient",
        source_record_id="healthcare-v2-row-000001",
        source_attribute="Name",
        source_file="synthetic.csv",
    )

    assert "document_id" not in record.to_dict()
    assert "document_id" not in occurrence.to_dict()
    with pytest.raises(TypeError):
        record.metadata["Age"] = "99"  # type: ignore[index]


def test_source_row_hash_is_unambiguous_and_order_sensitive() -> None:
    hash_a = compute_source_row_hash(["a,b", "c"])
    hash_b = compute_source_row_hash(["a", "b,c"])
    hash_same = compute_source_row_hash(["a,b", "c"])

    assert len(hash_a) == 64
    assert hash_a == hash_same
    assert hash_a != hash_b


def test_id_generation_is_deterministic_and_blocks_patient_entity_id() -> None:
    assert format_source_record_id(1) == "healthcare-v2-row-000001"
    assert format_source_record_id(2) == "healthcare-v2-row-000002"
    assert format_source_record_id(55500) == "healthcare-v2-row-055500"
    assert format_source_record_id(1, dataset_version="3") == "healthcare-v3-row-000001"
    assert format_source_record_id(1) == format_source_record_id(1)
    with pytest.raises(ValueError):
        format_source_record_id(0)
    with pytest.raises(ValueError, match="dataset_version"):
        format_source_record_id(1, dataset_version="  ")

    diag_id_1 = build_entity_id(EntityType.DIAGNOSIS, "arthritis")
    diag_id_2 = build_entity_id(EntityType.DIAGNOSIS, "arthritis")
    assert diag_id_1 == diag_id_2
    assert diag_id_1.startswith("ENT_DIAG_")
    assert len(diag_id_1) == len("ENT_DIAG_") + 16
    assert "arthritis" not in diag_id_1.lower()

    doc_id = build_entity_id(EntityType.DOCTOR, "dr. example alpha")
    assert doc_id.startswith("ENT_DOC_")
    assert doc_id != diag_id_1

    with pytest.raises(ValueError, match="PATIENT"):
        build_entity_id(EntityType.PATIENT, "synthetic patient")


def test_id_collision_guard_raises_on_conflict() -> None:
    guard = IdCollisionGuard()
    assert guard.register("OCC_ABC", ("healthcare-v2-row-000001", "Name", "PATIENT", 0)) == "OCC_ABC"
    # Re-registering the exact same key is allowed.
    assert guard.register("OCC_ABC", ("healthcare-v2-row-000001", "Name", "PATIENT", 0)) == "OCC_ABC"
    with pytest.raises(ValueError, match="collision"):
        guard.register("OCC_ABC", ("healthcare-v2-row-000002", "Name", "PATIENT", 0))


def test_entity_occurrence_and_canonical_entity_invariants() -> None:
    # UNLINKED/AMBIGUOUS cannot carry entity_id.
    with pytest.raises(ValueError):
        EntityOccurrence(
            occurrence_id="OCC_1",
            entity_id="ENT_DOC_0123456789ABCDEF",
            entity_type=EntityType.DOCTOR,
            original_value="Example Doc",
            normalized_value="example doc",
            source_record_id="healthcare-v2-row-000001",
            source_attribute="Doctor",
            link_status=LinkStatus.UNLINKED,
        )

    # CONFIRMED/PROVISIONAL require entity_id.
    with pytest.raises(ValueError):
        EntityOccurrence(
            occurrence_id="OCC_2",
            entity_id=None,
            entity_type=EntityType.DIAGNOSIS,
            original_value="Asthma",
            normalized_value="asthma",
            source_record_id="healthcare-v2-row-000001",
            source_attribute="Medical Condition",
            link_status=LinkStatus.CONFIRMED,
            link_method=LinkMethod.EXACT_CONTROLLED_VOCAB,
        )

    # CanonicalEntity cannot be created for PATIENT or non-linked statuses.
    with pytest.raises(ValueError, match="PATIENT"):
        CanonicalEntity(
            entity_id="ENT_PAT_0123456789ABCDEF",
            entity_type=EntityType.PATIENT,
            canonical_value="synthetic patient",
            observed_values=("Synthetic Patient",),
            occurrence_count=1,
            source_record_count=1,
            link_status=LinkStatus.PROVISIONAL,
            link_method=LinkMethod.EXACT_NORMALIZED,
            link_confidence=None,
        )

    with pytest.raises(ValueError, match="CONFIRMED or PROVISIONAL"):
        CanonicalEntity(
            entity_id="ENT_DOC_0123456789ABCDEF",
            entity_type=EntityType.DOCTOR,
            canonical_value="dr. example alpha",
            observed_values=("Dr. Example Alpha",),
            occurrence_count=1,
            source_record_count=1,
            link_status=LinkStatus.AMBIGUOUS,
            link_method=LinkMethod.EXACT_NORMALIZED,
            link_confidence=None,
        )

    entity = CanonicalEntity(
        entity_id=build_entity_id(EntityType.DOCTOR, "dr. example alpha"),
        entity_type=EntityType.DOCTOR,
        canonical_value="dr. example alpha",
        observed_values=("Dr. Example Alpha",),
        occurrence_count=2,
        source_record_count=2,
        link_status=LinkStatus.PROVISIONAL,
        link_method=LinkMethod.EXACT_NORMALIZED,
        link_confidence=None,
        notes="Provisional exact-normalized name match.",
    )
    assert entity.to_dict()["link_status"] == "PROVISIONAL"
    assert entity.to_dict()["link_confidence"] is None


def test_record_document_link_and_extraction_result_serialization() -> None:
    link_whole = RecordDocumentLink("healthcare-v2-row-000001", "doc-a")
    link_attr = RecordDocumentLink("healthcare-v2-row-000001", "doc-b", source_attribute="Medication")
    link_merged = RecordDocumentLink("healthcare-v2-row-000002", "doc-a")
    assert link_whole.to_dict()["source_attribute"] is None
    assert link_attr.to_dict()["source_attribute"] == "Medication"
    assert link_merged.to_dict()["document_id"] == "doc-a"

    result = ExtractionResult(
        records=(),
        occurrences=(),
        canonical_entities=(),
        skipped_fields=(
            SkippedField(
                source_record_id="healthcare-v2-row-000001",
                source_attribute="Medication",
                entity_type=EntityType.MEDICATION,
                raw_value="",
                reason="missing_or_empty",
            ),
        ),
    )
    payload = result.to_dict()
    assert payload["schema_version"] == SCHEMA_VERSION
    assert len(payload["skipped_fields"]) == 1
