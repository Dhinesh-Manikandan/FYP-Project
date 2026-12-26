"""Unit tests for Phase 4 non-destructive entity normalization."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from multirag.entities import (
    ColumnRuleEntityExtractor,
    EntityType,
    NormalizedEntityMention,
    RawEntityMention,
    StandardEntityNormalizer,
    normalize_mention,
    normalize_mentions,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_healthcare.csv"


@pytest.mark.parametrize(
    ("entity_type", "raw", "expected"),
    [
        (EntityType.PATIENT, "  sYnThEtIc   PaTiEnT oNe  ", "synthetic patient one"),
        (EntityType.PATIENT, "Mr.\tExample-O'Neil\u00a0Jr.", "mr. example-o'neil jr."),
        (EntityType.DOCTOR, "Dr. Example Alpha", "dr. example alpha"),
        (EntityType.DOCTOR, "Example Alpha, MD", "example alpha, md"),
        (EntityType.HOSPITAL, "Example Clinic, LLC", "example clinic, llc"),
        (EntityType.HOSPITAL, "and Example   Health,\n", "and example health,"),
        (EntityType.DIAGNOSIS, "  Arthritis  ", "arthritis"),
        (EntityType.DIAGNOSIS, "Type-2 Diabetes", "type-2 diabetes"),
        (EntityType.MEDICATION, "  Aspirin\t", "aspirin"),
        (EntityType.MEDICATION, "Lipitor", "lipitor"),
        (EntityType.INSURANCE_PROVIDER, "Blue   Cross", "blue cross"),
        (EntityType.INSURANCE_PROVIDER, "UnitedHealthcare", "unitedhealthcare"),
    ],
)
def test_normalize_all_six_entity_types(
    entity_type: EntityType,
    raw: str,
    expected: str,
) -> None:
    normalizer = StandardEntityNormalizer()
    assert normalizer.normalize(raw, entity_type) == expected


def test_unicode_nfc_applied_before_and_after_casefold() -> None:
    normalizer = StandardEntityNormalizer()
    composed = "Example \u00c9lise"       # NFC: 'É'
    decomposed = "Example E\u0301lise"    # NFD: 'E' + combining acute accent

    norm_composed = normalizer.normalize(composed, EntityType.PATIENT)
    norm_decomposed = normalizer.normalize(decomposed, EntityType.PATIENT)
    assert norm_composed == norm_decomposed
    assert unicodedata.is_normalized("NFC", norm_composed)

    # Casefolding a string with combining mark stays in NFC form.
    mixed_with_dot = "\u0130stanbul"  # 'İ' -> casefold produces 'i' + combining dot above
    norm_dot = normalizer.normalize(mixed_with_dot, EntityType.HOSPITAL)
    assert unicodedata.is_normalized("NFC", norm_dot)

    # NFKC-distinct superscripts are NOT destructively folded to plain digits.
    sup_two = "Clinic \u00b2"
    plain_two = "Clinic 2"
    assert normalizer.normalize(sup_two, EntityType.HOSPITAL) != normalizer.normalize(
        plain_two, EntityType.HOSPITAL
    )


def test_non_destructive_rules_do_not_collapse_distinct_surface_forms() -> None:
    normalizer = StandardEntityNormalizer()

    # Doctor titles and suffixes remain distinct.
    assert normalizer.normalize("Dr. Example Alpha", EntityType.DOCTOR) != (
        normalizer.normalize("Example Alpha", EntityType.DOCTOR)
    )
    assert normalizer.normalize("Example Alpha Jr.", EntityType.DOCTOR) != (
        normalizer.normalize("Example Alpha, MD", EntityType.DOCTOR)
    )

    # Hospital punctuation, legal suffixes, and Faker 'and' prefixes remain distinct.
    assert normalizer.normalize("Example Clinic, LLC", EntityType.HOSPITAL) != (
        normalizer.normalize("Example Clinic LLC", EntityType.HOSPITAL)
    )
    assert normalizer.normalize("Example Clinic LLC", EntityType.HOSPITAL) != (
        normalizer.normalize("Example Clinic Ltd", EntityType.HOSPITAL)
    )
    assert normalizer.normalize("and Example Health", EntityType.HOSPITAL) != (
        normalizer.normalize("Example Health", EntityType.HOSPITAL)
    )

    # Insurance provider word boundaries remain distinct.
    assert normalizer.normalize(
        "UnitedHealthcare", EntityType.INSURANCE_PROVIDER
    ) != normalizer.normalize("United Healthcare", EntityType.INSURANCE_PROVIDER)

    # Patient punctuation/titles remain distinct.
    assert normalizer.normalize("Example-One", EntityType.PATIENT) != (
        normalizer.normalize("Example One", EntityType.PATIENT)
    )


def test_determinism_and_idempotency() -> None:
    normalizer = StandardEntityNormalizer()
    samples = [
        (EntityType.PATIENT, "  sYnThEtIc   PaTiEnT  "),
        (EntityType.DOCTOR, "Dr. Placeholder Beta Jr."),
        (EntityType.HOSPITAL, "and Example  Clinic, LLC"),
        (EntityType.DIAGNOSIS, "Hypertension"),
        (EntityType.MEDICATION, "Paracetamol"),
        (EntityType.INSURANCE_PROVIDER, "Blue  Cross"),
    ]
    for entity_type, value in samples:
        first = normalizer.normalize(value, entity_type)
        second = normalizer.normalize(value, entity_type)
        once_more = normalizer.normalize(first, entity_type)
        assert first == second == once_more


@pytest.mark.parametrize("bad_value", ["", "   ", "\t\n\u00a0"])
def test_empty_or_whitespace_only_raises_value_error(bad_value: str) -> None:
    normalizer = StandardEntityNormalizer()
    with pytest.raises(ValueError, match="empty"):
        normalizer.normalize(bad_value, EntityType.PATIENT)


def test_non_string_input_raises_type_error() -> None:
    normalizer = StandardEntityNormalizer()
    with pytest.raises(TypeError, match="Expected str"):
        normalizer.normalize(123, EntityType.PATIENT)  # type: ignore[arg-type]


def test_normalize_mention_preserves_original_value_and_provenance() -> None:
    raw = RawEntityMention(
        occurrence_id="OCC_0123456789ABCDEF",
        entity_type=EntityType.PATIENT,
        original_value="  sYnThEtIc   PaTiEnT  ",
        source_record_id="healthcare-v2-row-000001",
        source_attribute="Name",
        source_file="synthetic.csv",
        extraction_method="ner",
        mention_index=2,
        char_start=5,
        char_end=28,
    )
    normalized = normalize_mention(raw)

    assert isinstance(normalized, NormalizedEntityMention)
    assert normalized.original_value == "  sYnThEtIc   PaTiEnT  "
    assert normalized.normalized_value == "synthetic patient"
    assert normalized.occurrence_id == raw.occurrence_id
    assert normalized.entity_type == raw.entity_type
    assert normalized.source_record_id == raw.source_record_id
    assert normalized.source_attribute == raw.source_attribute
    assert normalized.source_file == raw.source_file
    assert normalized.extraction_method == raw.extraction_method
    assert normalized.mention_index == raw.mention_index
    assert normalized.char_start == raw.char_start
    assert normalized.char_end == raw.char_end

    # No linking fields exist on NormalizedEntityMention.
    payload = normalized.to_dict()
    assert "entity_id" not in payload
    assert "link_status" not in payload
    assert "link_method" not in payload
    assert "document_id" not in payload


def test_phase3_to_phase4_synthetic_fixture_pipeline() -> None:
    batch = ColumnRuleEntityExtractor().extract_csv(FIXTURE_PATH)
    normalized = normalize_mentions(batch.mentions)

    assert len(normalized) == len(batch.mentions) == 20
    rec1_name = next(
        m
        for m in normalized
        if m.source_record_id == "healthcare-v2-row-000001" and m.source_attribute == "Name"
    )
    assert rec1_name.original_value == "sYnThEtIc PaTiEnT oNe"
    assert rec1_name.normalized_value == "synthetic patient one"

    rec4_name = next(
        m
        for m in normalized
        if m.source_record_id == "healthcare-v2-row-000004" and m.source_attribute == "Name"
    )
    assert rec4_name.original_value == "  Synthetic Patient Three  "
    assert rec4_name.normalized_value == "synthetic patient three"
