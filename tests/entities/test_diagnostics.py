"""Unit tests for standalone duplicate and near-duplicate diagnostics."""

from __future__ import annotations

from multirag.entities import (
    ConservativeEntityLinker,
    EntityType,
    NormalizedEntityMention,
    SourceRecord,
    build_occurrence_id,
    compute_source_row_hash,
    find_duplicate_diagnostics,
)


def _make_record(
    record_id: str,
    row_index: int,
    age: str,
    billing: str = "100.00",
    gender: str = "Female",
) -> tuple[SourceRecord, NormalizedEntityMention]:
    raw_row = ["Synthetic One", age, gender, billing]
    record = SourceRecord(
        source_record_id=record_id,
        row_index=row_index,
        source_file="synthetic.csv",
        source_row_hash=compute_source_row_hash(raw_row),
        metadata={"Age": age, "Billing Amount": billing, "Gender": gender},
    )
    mention = NormalizedEntityMention(
        occurrence_id=build_occurrence_id(record_id, "Name", EntityType.PATIENT),
        entity_type=EntityType.PATIENT,
        original_value="Synthetic One",
        normalized_value="synthetic one",
        source_record_id=record_id,
        source_attribute="Name",
        source_file="synthetic.csv",
    )
    return record, mention


def test_detects_exact_duplicates_and_age_perturbed_near_duplicates_separately() -> None:
    r1, m1 = _make_record("healthcare-v2-row-000001", 1, age="30")
    r2, m2 = _make_record("healthcare-v2-row-000002", 2, age="30")  # Exact duplicate of r1
    r3, m3 = _make_record("healthcare-v2-row-000003", 3, age="32")  # Near-duplicate (Age diff 2)
    r4, m4 = _make_record("healthcare-v2-row-000004", 4, age="30", billing="999.99")  # Unrelated billing

    diag = find_duplicate_diagnostics([r1, r2, r3, r4], [m1, m2, m3, m4])

    assert len(diag.exact_duplicate_groups) == 1
    assert diag.exact_duplicate_groups[0].source_record_ids == (
        "healthcare-v2-row-000001",
        "healthcare-v2-row-000002",
    )
    assert len(diag.near_duplicate_groups) == 1
    near = diag.near_duplicate_groups[0]
    assert near.source_record_ids == ("healthcare-v2-row-000001", "healthcare-v2-row-000002", "healthcare-v2-row-000003")
    assert near.age_spread == 2
    assert near.non_numeric_age_difference is False

    # Diagnostic notes are advisory and non-committal.
    assert any("unconfirmed" in n for n in diag.record_notes["healthcare-v2-row-000003"])
    assert "healthcare-v2-row-000004" not in diag.record_notes


def test_handles_non_numeric_age_difference_safely() -> None:
    r1, m1 = _make_record("healthcare-v2-row-000001", 1, age="30")
    r2, m2 = _make_record("healthcare-v2-row-000002", 2, age="thirty")

    diag = find_duplicate_diagnostics([r1, r2], [m1, m2])
    assert len(diag.near_duplicate_groups) == 1
    assert diag.near_duplicate_groups[0].age_spread is None
    assert diag.near_duplicate_groups[0].non_numeric_age_difference is True


def test_diagnostics_never_alter_linking_decisions() -> None:
    r1, m1 = _make_record("healthcare-v2-row-000001", 1, age="30")
    r2, m2 = _make_record("healthcare-v2-row-000002", 2, age="33")
    diag = find_duplicate_diagnostics([r1, r2], [m1, m2])

    linker = ConservativeEntityLinker()
    occs_without, canon_without = linker.link([m1, m2], records=[r1, r2])
    occs_with, canon_with = linker.link(
        [m1, m2], records=[r1, r2], advisory_notes=diag.record_notes
    )

    assert canon_without == canon_with == ()
    for a, b in zip(occs_without, occs_with):
        assert a.entity_id == b.entity_id is None
        assert a.link_status == b.link_status
        assert a.link_method == b.link_method
        assert a.link_confidence == b.link_confidence
    assert any("potential near-duplicate" in (o.link_notes or "") for o in occs_with)
