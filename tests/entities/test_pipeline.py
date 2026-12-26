"""End-to-end tests for the Phase 3 → 4 → 5 entity pipeline."""

from __future__ import annotations

from pathlib import Path

from multirag.entities import (
    SCHEMA_VERSION,
    EntityType,
    LinkMethod,
    LinkStatus,
    run_entity_extraction_pipeline,
    run_entity_extraction_with_diagnostics,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_healthcare.csv"


def test_full_pipeline_on_synthetic_fixture() -> None:
    result, diagnostics = run_entity_extraction_with_diagnostics(FIXTURE_PATH)

    assert result.schema_version == SCHEMA_VERSION
    assert len(result.records) == 4
    assert len(result.occurrences) == 20
    assert len(result.skipped_fields) == 4

    # Exact duplicate rows (1 & 2) are detected and preserved separately.
    assert diagnostics is not None
    assert len(diagnostics.exact_duplicate_groups) == 1
    assert diagnostics.exact_duplicate_groups[0].source_record_ids == (
        "healthcare-v2-row-000001",
        "healthcare-v2-row-000002",
    )

    # Zero PATIENT canonical entities and every PATIENT occurrence has entity_id=None.
    patient_occs = [o for o in result.occurrences if o.entity_type == EntityType.PATIENT]
    assert len(patient_occs) == 4
    assert all(o.entity_id is None for o in patient_occs)
    assert all(o.link_method == LinkMethod.NONE for o in patient_occs)
    assert all(c.entity_type != EntityType.PATIENT for c in result.canonical_entities)

    # Rows 1 & 2 share normalized patient name -> AMBIGUOUS; rows 3 & 4 -> UNLINKED.
    pat_by_rec = {o.source_record_id: o for o in patient_occs}
    assert pat_by_rec["healthcare-v2-row-000001"].link_status == LinkStatus.AMBIGUOUS
    assert pat_by_rec["healthcare-v2-row-000002"].link_status == LinkStatus.AMBIGUOUS
    assert pat_by_rec["healthcare-v2-row-000003"].link_status == LinkStatus.UNLINKED
    assert pat_by_rec["healthcare-v2-row-000004"].link_status == LinkStatus.UNLINKED
    assert "exact duplicate" in (pat_by_rec["healthcare-v2-row-000001"].link_notes or "")

    # Confirmed controlled-vocab vs provisional DOCTOR/HOSPITAL statuses preserved.
    for ent in result.canonical_entities:
        if ent.entity_type in (
            EntityType.DIAGNOSIS,
            EntityType.MEDICATION,
            EntityType.INSURANCE_PROVIDER,
        ):
            assert ent.link_status == LinkStatus.CONFIRMED
            assert ent.link_method == LinkMethod.EXACT_CONTROLLED_VOCAB
            assert ent.link_confidence == 1.0
        else:
            assert ent.link_status == LinkStatus.PROVISIONAL
            assert ent.link_method == LinkMethod.EXACT_NORMALIZED
            assert ent.link_confidence is None

    # Serialization excludes document_id everywhere.
    payload = result.to_dict()
    assert all("document_id" not in r for r in payload["records"])
    assert all("document_id" not in o for o in payload["occurrences"])


def test_pipeline_without_diagnostics_keeps_linking_identical() -> None:
    res_with = run_entity_extraction_pipeline(FIXTURE_PATH, include_diagnostics=True)
    res_without = run_entity_extraction_pipeline(FIXTURE_PATH, include_diagnostics=False)

    assert res_with.canonical_entities == res_without.canonical_entities
    for a, b in zip(res_with.occurrences, res_without.occurrences):
        assert a.entity_id == b.entity_id
        assert a.link_status == b.link_status
        assert a.link_method == b.link_method
        assert a.link_confidence == b.link_confidence


def test_pipeline_entity_ids_and_row_hashes_invariant_across_dataset_version() -> None:
    res_v2 = run_entity_extraction_pipeline(FIXTURE_PATH, dataset_version="2")
    res_v3 = run_entity_extraction_pipeline(FIXTURE_PATH, dataset_version="3")

    assert res_v2.records[0].source_record_id == "healthcare-v2-row-000001"
    assert res_v3.records[0].source_record_id == "healthcare-v3-row-000001"
    assert [r.source_row_hash for r in res_v2.records] == [
        r.source_row_hash for r in res_v3.records
    ]
    assert res_v2.canonical_entities == res_v3.canonical_entities
    assert [o.entity_id for o in res_v2.occurrences] == [
        o.entity_id for o in res_v3.occurrences
    ]
