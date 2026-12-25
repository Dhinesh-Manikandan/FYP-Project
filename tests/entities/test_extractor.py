"""Unit tests for Phase 3 column-rule CSV entity extraction."""

from __future__ import annotations

from pathlib import Path

import pytest

from multirag.entities import (
    DEFAULT_METADATA_COLUMNS,
    ColumnRuleEntityExtractor,
    EntityType,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_healthcare.csv"


def test_extract_csv_preserves_provenance_raw_values_and_duplicates() -> None:
    extractor = ColumnRuleEntityExtractor()
    batch = extractor.extract_csv(FIXTURE_PATH)

    assert len(batch.records) == 4
    # Rows 1 and 2 are exact duplicates: distinct source_record_id, same source_row_hash.
    rec1, rec2, rec3, rec4 = batch.records
    assert rec1.source_record_id == "REC_000001"
    assert rec2.source_record_id == "REC_000002"
    assert rec1.source_row_hash == rec2.source_row_hash
    assert rec1.source_row_hash != rec3.source_row_hash
    # Only the basename is recorded as source_file.
    assert rec1.source_file == "synthetic_healthcare.csv"

    # All 9 non-entity columns are preserved verbatim in metadata.
    assert tuple(rec3.metadata.keys()) == DEFAULT_METADATA_COLUMNS
    assert rec3.metadata["Billing Amount"] == "-125.50"

    # 4 rows * 6 entity columns = 24 cells; row 4 has 4 skipped entity cells.
    assert len(batch.mentions) == 20
    assert len(batch.skipped_fields) == 4

    # Mixed casing and surrounding whitespace are preserved verbatim (no normalization yet).
    rec1_name = next(
        m
        for m in batch.mentions
        if m.source_record_id == "REC_000001" and m.source_attribute == "Name"
    )
    assert rec1_name.original_value == "sYnThEtIc PaTiEnT oNe"
    assert rec1_name.entity_type == EntityType.PATIENT
    assert rec1_name.extraction_method == "column_rule"

    rec3_hospital = next(
        m
        for m in batch.mentions
        if m.source_record_id == "REC_000003" and m.source_attribute == "Hospital"
    )
    assert rec3_hospital.original_value == "Example Clinic, LLC"

    rec4_name = next(
        m
        for m in batch.mentions
        if m.source_record_id == "REC_000004" and m.source_attribute == "Name"
    )
    assert rec4_name.original_value == "  Synthetic Patient Three  "

    # Skipped fields capture exact reasons without dropping the source record.
    skipped_by_attr = {s.source_attribute: s for s in batch.skipped_fields}
    assert set(skipped_by_attr) == {
        "Medical Condition",
        "Doctor",
        "Hospital",
        "Medication",
    }
    assert skipped_by_attr["Medical Condition"].reason == "invalid_placeholder"
    assert skipped_by_attr["Hospital"].reason == "invalid_placeholder"
    assert skipped_by_attr["Doctor"].reason == "missing_or_empty"
    assert skipped_by_attr["Medication"].reason == "missing_or_empty"

    # Repeated extraction produces identical occurrence IDs.
    batch_repeat = extractor.extract_csv(FIXTURE_PATH)
    assert [m.occurrence_id for m in batch.mentions] == [
        m.occurrence_id for m in batch_repeat.mentions
    ]
    assert len({m.occurrence_id for m in batch.mentions}) == len(batch.mentions)
    assert rec4.source_record_id == "REC_000004"


def test_extract_csv_preserves_extra_columns_by_default_and_can_reject_them(
    tmp_path: Path,
) -> None:
    csv_file = tmp_path / "extra_col.csv"
    header = (
        "Name,Age,Gender,Blood Type,Medical Condition,Date of Admission,"
        "Doctor,Hospital,Insurance Provider,Billing Amount,Room Number,"
        "Admission Type,Discharge Date,Medication,Test Results,Custom Note\n"
    )
    row = (
        "Synthetic One,30,Male,O+,Asthma,2024-01-01,Dr. Test,Test Hospital,"
        "Aetna,100.00,101,Elective,2024-01-02,Aspirin,Normal,extra-value\n"
    )
    csv_file.write_text(header + row, encoding="utf-8")

    batch = ColumnRuleEntityExtractor().extract_csv(csv_file)
    assert batch.records[0].metadata["Custom Note"] == "extra-value"

    strict_extractor = ColumnRuleEntityExtractor(allow_extra_columns=False)
    with pytest.raises(ValueError, match="Unexpected extra column"):
        strict_extractor.extract_csv(csv_file)


def test_extract_csv_rejects_malformed_headers_and_jagged_rows(tmp_path: Path) -> None:
    missing_entity = tmp_path / "missing_entity.csv"
    missing_entity.write_text(
        "Name,Age,Gender,Blood Type,Date of Admission,Doctor,Hospital,"
        "Insurance Provider,Billing Amount,Room Number,Admission Type,"
        "Discharge Date,Medication,Test Results\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing required entity column"):
        ColumnRuleEntityExtractor().extract_csv(missing_entity)

    dup_header = tmp_path / "dup_header.csv"
    dup_header.write_text(
        "Name,Name,Age,Gender,Blood Type,Medical Condition,Date of Admission,"
        "Doctor,Hospital,Insurance Provider,Billing Amount,Room Number,"
        "Admission Type,Discharge Date,Medication,Test Results\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate column names"):
        ColumnRuleEntityExtractor().extract_csv(dup_header)

    jagged = tmp_path / "jagged.csv"
    jagged.write_text(
        "Name,Age,Gender,Blood Type,Medical Condition,Date of Admission,"
        "Doctor,Hospital,Insurance Provider,Billing Amount,Room Number,"
        "Admission Type,Discharge Date,Medication,Test Results\n"
        "Synthetic One,30,Male\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Malformed CSV row 1"):
        ColumnRuleEntityExtractor().extract_csv(jagged)


def test_extract_csv_handles_header_only_empty_dataset(tmp_path: Path) -> None:
    empty_data = tmp_path / "empty.csv"
    empty_data.write_text(
        "Name,Age,Gender,Blood Type,Medical Condition,Date of Admission,"
        "Doctor,Hospital,Insurance Provider,Billing Amount,Room Number,"
        "Admission Type,Discharge Date,Medication,Test Results\n",
        encoding="utf-8",
    )
    batch = ColumnRuleEntityExtractor().extract_csv(empty_data)
    assert batch.records == ()
    assert batch.mentions == ()
    assert batch.skipped_fields == ()


def test_extract_protocol_accepts_none_values_in_memory() -> None:
    extractor = ColumnRuleEntityExtractor()
    batch = extractor.extract_csv(FIXTURE_PATH)
    first_record = batch.records[0]

    row_with_none = {
        "Name": None,
        "Doctor": "Dr. Example Alpha",
        "Hospital": "Example Hospital",
        "Medical Condition": "Arthritis",
        "Medication": None,
        "Insurance Provider": "Aetna",
    }
    mentions, skipped = extractor.extract([(first_record, row_with_none)])
    assert len(mentions) == 4
    assert len(skipped) == 2
    assert {s.source_attribute for s in skipped} == {"Name", "Medication"}
    assert all(s.reason == "missing_or_empty" for s in skipped)
