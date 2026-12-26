"""Unit tests for Phase 5 conservative entity linking."""

from __future__ import annotations

import pytest

from multirag.entities import (
    ConservativeEntityLinker,
    EntityType,
    IdCollisionGuard,
    LinkMethod,
    LinkStatus,
    NormalizedEntityMention,
    SourceRecord,
    build_entity_id,
    build_occurrence_id,
    compute_source_row_hash,
)


def _mention(
    record_id: str,
    attr: str,
    entity_type: EntityType,
    original: str,
    normalized: str,
    mention_index: int = 0,
) -> NormalizedEntityMention:
    return NormalizedEntityMention(
        occurrence_id=build_occurrence_id(record_id, attr, entity_type, mention_index),
        entity_type=entity_type,
        original_value=original,
        normalized_value=normalized,
        source_record_id=record_id,
        source_attribute=attr,
        source_file="synthetic.csv",
        mention_index=mention_index,
    )


def _record(record_id: str, row_index: int, **metadata: str) -> SourceRecord:
    ordered = [record_id] + [metadata[k] for k in sorted(metadata)]
    return SourceRecord(
        source_record_id=record_id,
        row_index=row_index,
        source_file="synthetic.csv",
        source_row_hash=compute_source_row_hash(ordered),
        metadata=metadata,
    )


def test_controlled_vocab_types_are_confirmed_and_keep_observed_values() -> None:
    mentions = [
        _mention("healthcare-v2-row-000001", "Medical Condition", EntityType.DIAGNOSIS, "Arthritis", "arthritis"),
        _mention("healthcare-v2-row-000002", "Medical Condition", EntityType.DIAGNOSIS, "  arthritis  ", "arthritis"),
        _mention("healthcare-v2-row-000001", "Medication", EntityType.MEDICATION, "Aspirin", "aspirin"),
        _mention("healthcare-v2-row-000002", "Insurance Provider", EntityType.INSURANCE_PROVIDER, "Blue Cross", "blue cross"),
    ]
    occurrences, canonical = ConservativeEntityLinker().link(mentions)

    assert all(occ.link_status == LinkStatus.CONFIRMED for occ in occurrences)
    assert all(occ.link_method == LinkMethod.EXACT_CONTROLLED_VOCAB for occ in occurrences)
    assert all(occ.link_confidence == 1.0 for occ in occurrences)
    assert occurrences[0].entity_id == occurrences[1].entity_id

    diag_ent = next(c for c in canonical if c.entity_type == EntityType.DIAGNOSIS)
    assert diag_ent.entity_id == build_entity_id(EntityType.DIAGNOSIS, "arthritis")
    assert diag_ent.observed_values == ("  arthritis  ", "Arthritis")
    assert diag_ent.occurrence_count == 2
    assert diag_ent.source_record_count == 2
    assert diag_ent.link_status == LinkStatus.CONFIRMED
    assert diag_ent.link_confidence == 1.0


@pytest.mark.parametrize(
    ("entity_type", "attr", "original", "normalized"),
    [
        (EntityType.DIAGNOSIS, "Medical Condition", "Unlisted Condition", "unlisted condition"),
        (EntityType.MEDICATION, "Medication", "Unlisted Med", "unlisted med"),
        (
            EntityType.INSURANCE_PROVIDER,
            "Insurance Provider",
            "Unlisted Insurer",
            "unlisted insurer",
        ),
    ],
)
def test_out_of_vocabulary_values_fall_back_to_provisional(
    entity_type: EntityType,
    attr: str,
    original: str,
    normalized: str,
) -> None:
    mention = _mention("healthcare-v2-row-000001", attr, entity_type, original, normalized)
    occurrences, canonical = ConservativeEntityLinker().link([mention])

    occ = occurrences[0]
    ent = canonical[0]
    assert occ.link_status == LinkStatus.PROVISIONAL
    assert occ.link_method == LinkMethod.EXACT_NORMALIZED
    assert occ.link_confidence is None
    assert occ.link_notes is not None and "controlled vocabulary" in occ.link_notes
    assert ent.link_status == LinkStatus.PROVISIONAL
    assert ent.link_method == LinkMethod.EXACT_NORMALIZED
    assert ent.link_confidence is None


def test_doctor_and_hospital_remain_provisional_and_preserve_titles_suffixes() -> None:
    mentions = [
        _mention("healthcare-v2-row-000001", "Doctor", EntityType.DOCTOR, "Dr. Example Alpha", "dr. example alpha"),
        _mention("healthcare-v2-row-000002", "Doctor", EntityType.DOCTOR, "Example Alpha", "example alpha"),
        _mention("healthcare-v2-row-000003", "Doctor", EntityType.DOCTOR, "Example Alpha Jr.", "example alpha jr."),
        _mention("healthcare-v2-row-000001", "Hospital", EntityType.HOSPITAL, "Example Clinic, LLC", "example clinic, llc"),
        _mention("healthcare-v2-row-000002", "Hospital", EntityType.HOSPITAL, "Example Clinic LLC", "example clinic llc"),
    ]
    occurrences, canonical = ConservativeEntityLinker().link(mentions)

    assert all(occ.link_status == LinkStatus.PROVISIONAL for occ in occurrences)
    assert all(occ.link_method == LinkMethod.EXACT_NORMALIZED for occ in occurrences)
    assert all(occ.link_confidence is None for occ in occurrences)
    # None of the distinct titles/suffixes/punctuation forms are merged.
    assert len({c.entity_id for c in canonical if c.entity_type == EntityType.DOCTOR}) == 3
    assert len({c.entity_id for c in canonical if c.entity_type == EntityType.HOSPITAL}) == 2


def test_doctor_across_multiple_hospitals_stays_single_provisional_entity() -> None:
    mentions = [
        _mention("healthcare-v2-row-000001", "Doctor", EntityType.DOCTOR, "Dr. Example Alpha", "dr. example alpha"),
        _mention("healthcare-v2-row-000001", "Hospital", EntityType.HOSPITAL, "Example Hospital One", "example hospital one"),
        _mention("healthcare-v2-row-000002", "Doctor", EntityType.DOCTOR, "dr. example alpha", "dr. example alpha"),
        _mention("healthcare-v2-row-000002", "Hospital", EntityType.HOSPITAL, "Example Hospital Two", "example hospital two"),
    ]
    occurrences, canonical = ConservativeEntityLinker().link(mentions)

    doctor_occs = [o for o in occurrences if o.entity_type == EntityType.DOCTOR]
    doctor_ents = [c for c in canonical if c.entity_type == EntityType.DOCTOR]

    assert len(doctor_ents) == 1
    doc_ent = doctor_ents[0]
    assert doctor_occs[0].entity_id == doctor_occs[1].entity_id == doc_ent.entity_id
    assert doc_ent.link_status == LinkStatus.PROVISIONAL
    assert doc_ent.link_method == LinkMethod.EXACT_NORMALIZED
    assert doc_ent.link_confidence is None
    assert doc_ent.occurrence_count == 2
    assert doc_ent.source_record_count == 2
    assert doc_ent.observed_values == ("Dr. Example Alpha", "dr. example alpha")
    assert doc_ent.notes is not None
    assert "2 distinct hospitals" in doc_ent.notes
    assert "not split or merged" in doc_ent.notes
    assert "not a verified real-world identity" in doc_ent.notes


def test_patient_mentions_are_never_linked_or_given_canonical_entities() -> None:
    records = [
        _record("healthcare-v2-row-000001", 1, Age="30", Gender="Female", **{"Blood Type": "O+"}),
        _record("healthcare-v2-row-000002", 2, Age="52", Gender="Male", **{"Blood Type": "A-"}),
        _record("healthcare-v2-row-000003", 3, Age="40", Gender="Female", **{"Blood Type": "B+"}),
    ]
    mentions = [
        _mention("healthcare-v2-row-000001", "Name", EntityType.PATIENT, "sYnThEtIc OnE", "synthetic one"),
        _mention("healthcare-v2-row-000002", "Name", EntityType.PATIENT, "Synthetic One", "synthetic one"),
        _mention("healthcare-v2-row-000003", "Name", EntityType.PATIENT, "Synthetic Unique", "synthetic unique"),
    ]
    occurrences, canonical = ConservativeEntityLinker().link(mentions, records=records)

    assert canonical == ()
    assert all(occ.entity_id is None for occ in occurrences)
    assert all(occ.link_method == LinkMethod.NONE for occ in occurrences)
    assert all(occ.link_confidence is None for occ in occurrences)

    occ1, occ2, occ3 = occurrences
    assert occ1.link_status == LinkStatus.AMBIGUOUS
    assert occ2.link_status == LinkStatus.AMBIGUOUS
    assert occ3.link_status == LinkStatus.UNLINKED
    assert occ1.link_notes is not None
    assert "Gender" in occ1.link_notes
    assert "Blood Type" in occ1.link_notes
    assert "Age" in occ1.link_notes
    assert "not linked or merged" in occ1.link_notes


def test_cross_type_same_normalized_string_never_collides() -> None:
    mentions = [
        _mention("healthcare-v2-row-000001", "Name", EntityType.PATIENT, "Example Name", "example name"),
        _mention("healthcare-v2-row-000001", "Doctor", EntityType.DOCTOR, "Example Name", "example name"),
        _mention("healthcare-v2-row-000001", "Hospital", EntityType.HOSPITAL, "Example Name", "example name"),
    ]
    occurrences, canonical = ConservativeEntityLinker().link(mentions)

    pat_occ, doc_occ, hosp_occ = occurrences
    assert pat_occ.entity_id is None
    assert doc_occ.entity_id != hosp_occ.entity_id
    assert doc_occ.entity_id is not None and doc_occ.entity_id.startswith("ENT_DOC_")
    assert hosp_occ.entity_id is not None and hosp_occ.entity_id.startswith("ENT_HOSP_")
    assert all(c.entity_type != EntityType.PATIENT for c in canonical)


def test_canonical_entity_ids_are_order_independent() -> None:
    m1 = _mention("healthcare-v2-row-000001", "Medical Condition", EntityType.DIAGNOSIS, "Diabetes", "diabetes")
    m2 = _mention("healthcare-v2-row-000002", "Doctor", EntityType.DOCTOR, "Dr. Alpha", "dr. alpha")
    m3 = _mention("healthcare-v2-row-000003", "Hospital", EntityType.HOSPITAL, "Clinic One", "clinic one")

    _, canonical_fwd = ConservativeEntityLinker().link([m1, m2, m3])
    _, canonical_rev = ConservativeEntityLinker().link([m3, m2, m1])
    assert canonical_fwd == canonical_rev


def test_occurrence_count_vs_source_record_count_for_multi_mention_record() -> None:
    mentions = [
        _mention("healthcare-v2-row-000001", "Medical Condition", EntityType.DIAGNOSIS, "Asthma", "asthma", mention_index=0),
        _mention("healthcare-v2-row-000001", "Medical Condition", EntityType.DIAGNOSIS, "asthma", "asthma", mention_index=1),
    ]
    _, canonical = ConservativeEntityLinker().link(mentions)

    assert len(canonical) == 1
    assert canonical[0].occurrence_count == 2
    assert canonical[0].source_record_count == 1
    assert canonical[0].observed_values == ("Asthma", "asthma")


def test_hash_collision_guard_error_propagates_from_linker() -> None:
    guard = IdCollisionGuard()
    existing_id = build_entity_id(EntityType.DIAGNOSIS, "asthma")
    guard.register(existing_id, ("DIAGNOSIS", "other-value"))

    linker = ConservativeEntityLinker(id_guard=guard)
    mention = _mention("healthcare-v2-row-000001", "Medical Condition", EntityType.DIAGNOSIS, "Asthma", "asthma")
    with pytest.raises(ValueError, match="collision"):
        linker.link([mention])
