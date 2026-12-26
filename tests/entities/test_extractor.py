"""Unit tests for Phase 3 column-rule CSV entity extraction."""

from __future__ import annotations

from pathlib import Path

import pytest

from multirag.data.dataset import DatasetSchemaError, iter_records
from multirag.entities import (
    DEFAULT_METADATA_COLUMNS,
    ColumnRuleEntityExtractor,
    EntityType,
)

FULL_HEADER = (
    "Name,Age,Gender,Blood Type,Medical Condition,Date of Admission,"
    "Doctor,Hospital,Insurance Provider,Billing Amount,Room Number,"
    "Admission Type,Discharge Date,Medication,Test Results"
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_healthcare.csv"


def test_extract_csv_preserves_provenance_raw_values_and_duplicates() -> None:
    extractor = ColumnRuleEntityExtractor()
    batch = extractor.extract_csv(FIXTURE_PATH)

    assert len(batch.records) == 4
    # Rows 1 and 2 are exact duplicates: distinct source_record_id, same source_row_hash.
    rec1, rec2, rec3, rec4 = batch.records
    assert rec1.source_record_id == "healthcare-v2-row-000001"
    assert rec2.source_record_id == "healthcare-v2-row-000002"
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
        if m.source_record_id == "healthcare-v2-row-000001" and m.source_attribute == "Name"
    )
    assert rec1_name.original_value == "sYnThEtIc PaTiEnT oNe"
    assert rec1_name.entity_type == EntityType.PATIENT
    assert rec1_name.extraction_method == "column_rule"

    rec3_hospital = next(
        m
        for m in batch.mentions
        if m.source_record_id == "healthcare-v2-row-000003" and m.source_attribute == "Hospital"
    )
    assert rec3_hospital.original_value == "Example Clinic, LLC"

    rec4_name = next(
        m
        for m in batch.mentions
        if m.source_record_id == "healthcare-v2-row-000004" and m.source_attribute == "Name"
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
    assert rec4.source_record_id == "healthcare-v2-row-000004"


def test_extract_csv_supports_custom_dataset_version_without_changing_row_hashes() -> None:
    batch_v2 = ColumnRuleEntityExtractor().extract_csv(FIXTURE_PATH)
    batch_v3 = ColumnRuleEntityExtractor(dataset_version="3").extract_csv(FIXTURE_PATH)

    assert [r.source_record_id for r in batch_v2.records] == [
        "healthcare-v2-row-000001",
        "healthcare-v2-row-000002",
        "healthcare-v2-row-000003",
        "healthcare-v2-row-000004",
    ]
    assert [r.source_record_id for r in batch_v3.records] == [
        "healthcare-v3-row-000001",
        "healthcare-v3-row-000002",
        "healthcare-v3-row-000003",
        "healthcare-v3-row-000004",
    ]
    assert [r.source_row_hash for r in batch_v2.records] == [
        r.source_row_hash for r in batch_v3.records
    ]
    assert [m.occurrence_id for m in batch_v2.mentions] != [
        m.occurrence_id for m in batch_v3.mentions
    ]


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
    with pytest.raises(ValueError, match="Malformed CSV row 2.*fewer fields"):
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


def test_header_whitespace_stripping_empty_and_duplicate_after_strip(
    tmp_path: Path,
) -> None:
    # Whitespace-padded headers are normalized and matched cleanly.
    padded = tmp_path / "padded.csv"
    padded_header = (
        " Name , Age ,Gender,Blood Type, Medical Condition ,Date of Admission,"
        "Doctor,Hospital,Insurance Provider,Billing Amount,Room Number,"
        "Admission Type,Discharge Date,Medication,Test Results, Extra Note \n"
    )
    row = (
        "Synthetic One,30,Male,O+,Asthma,2024-01-01,Dr. Test,Test Hospital,"
        "Aetna,100.00,101,Elective,2024-01-02,Aspirin,Normal,kept\n"
    )
    padded.write_text(padded_header + row, encoding="utf-8")
    batch = ColumnRuleEntityExtractor().extract_csv(padded)
    assert len(batch.records) == 1
    assert batch.records[0].metadata["Extra Note"] == "kept"
    assert batch.records[0].metadata["Age"] == "30"

    # Empty header name is rejected.
    empty_hdr = tmp_path / "empty_hdr.csv"
    empty_hdr.write_text(FULL_HEADER + ",   \n" + row, encoding="utf-8")
    with pytest.raises(ValueError, match="empty column name"):
        ColumnRuleEntityExtractor().extract_csv(empty_hdr)

    # Duplicate header after stripping whitespace is rejected.
    dup_stripped = tmp_path / "dup_stripped.csv"
    dup_stripped.write_text(FULL_HEADER + ", Name \n" + row, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate column names"):
        ColumnRuleEntityExtractor().extract_csv(dup_stripped)


def test_blank_and_whitespace_rows_are_skipped_without_incrementing_ids(
    tmp_path: Path,
) -> None:
    csv_file = tmp_path / "blanks.csv"
    row_a = (
        "Synthetic Alpha,35,Female,A+,Arthritis,2024-01-01,Dr. Alpha,"
        "Alpha Hospital,Cigna,200.00,101,Elective,2024-01-03,Aspirin,Normal\n"
    )
    whitespace_row = "   ,  ,\t, , , , , , , , , , , , \n"
    row_b = (
        "Synthetic Beta,42,Male,O-,Diabetes,2024-02-01,Dr. Beta,"
        "Beta Hospital,Aetna,300.00,202,Urgent,2024-02-04,Lipitor,Abnormal\n"
    )
    csv_file.write_text(
        FULL_HEADER + "\n\n" + row_a + whitespace_row + "\n" + row_b,
        encoding="utf-8",
    )

    batch = ColumnRuleEntityExtractor().extract_csv(csv_file)
    assert len(batch.records) == 2
    assert [r.source_record_id for r in batch.records] == [
        "healthcare-v2-row-000001",
        "healthcare-v2-row-000002",
    ]
    assert [r.row_index for r in batch.records] == [1, 2]
    assert len(batch.mentions) == 12
    assert batch.skipped_fields == ()

    # Custom dataset version still works with skipped blank rows.
    batch_v3 = ColumnRuleEntityExtractor(dataset_version="3").extract_csv(csv_file)
    assert [r.source_record_id for r in batch_v3.records] == [
        "healthcare-v3-row-000001",
        "healthcare-v3-row-000002",
    ]


def test_malformed_rows_fail_without_exposing_values(tmp_path: Path) -> None:
    valid_row = (
        "Synthetic SecretValue,30,Male,O+,Asthma,2024-01-01,Dr. Private,"
        "Private Hospital,Aetna,100.00,101,Elective,2024-01-02,Aspirin,Normal\n"
    )
    short_row = "Synthetic LeakCheck,30,Male\n"
    extra_row = (
        "Synthetic LeakCheck,30,Male,O+,Asthma,2024-01-01,Dr. Private,"
        "Private Hospital,Aetna,100.00,101,Elective,2024-01-02,Aspirin,Normal,SECRET_EXTRA_CELL\n"
    )

    short_csv = tmp_path / "short.csv"
    short_csv.write_text(FULL_HEADER + "\n" + valid_row + short_row + valid_row, encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed CSV row 3.*fewer fields") as short_exc:
        ColumnRuleEntityExtractor().extract_csv(short_csv)
    assert "LeakCheck" not in str(short_exc.value)
    assert "SecretValue" not in str(short_exc.value)

    extra_csv = tmp_path / "extra.csv"
    extra_csv.write_text(FULL_HEADER + "\n" + valid_row + extra_row + valid_row, encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed CSV row 3.*more fields") as extra_exc:
        ColumnRuleEntityExtractor().extract_csv(extra_csv)
    assert "LeakCheck" not in str(extra_exc.value)
    assert "SECRET_EXTRA_CELL" not in str(extra_exc.value)


def test_cross_pipeline_csv_parity_with_member1(tmp_path: Path) -> None:
    valid_csv = tmp_path / "parity.csv"
    header = FULL_HEADER + ", Extra Note \n"
    row_1 = (
        "Synthetic One,31,Female,A+,Arthritis,2024-01-05,Dr. One,"
        "One Hospital,Cigna,150.00,101,Elective,2024-01-07,Aspirin,Normal,note-1\n"
    )
    ws_row = " , , , , , , , , , , , , , , , \n"
    row_2 = (
        "Synthetic Two,44,Male,B-,Cancer,2024-02-05,Dr. Two,"
        "Two Hospital,Medicare,250.00,202,Urgent,2024-02-09,Lipitor,Abnormal,note-2\n"
    )
    row_3 = (
        "Synthetic One,31,Female,A+,Arthritis,2024-01-05,Dr. One,"
        "One Hospital,Cigna,150.00,101,Elective,2024-01-07,Aspirin,Normal,note-1\n"
    )
    valid_csv.write_text(header + "\n" + row_1 + ws_row + row_2 + "\n" + row_3, encoding="utf-8")

    m1_records = list(iter_records(valid_csv))
    m3_batch = ColumnRuleEntityExtractor().extract_csv(valid_csv)

    m1_ids = [rec.source_record_id for rec in m1_records]
    m3_ids = [rec.source_record_id for rec in m3_batch.records]
    assert len(m1_records) == len(m3_batch.records) == 3
    assert m1_ids == m3_ids == [
        "healthcare-v2-row-000001",
        "healthcare-v2-row-000002",
        "healthcare-v2-row-000003",
    ]
    assert m1_ids[0] == m3_ids[0]
    assert m1_ids[-1] == m3_ids[-1]
    assert [r.metadata["Extra Note"] for r in m3_batch.records] == [
        "note-1",
        "note-2",
        "note-1",
    ]
    # Duplicate row order is preserved verbatim.
    assert m3_batch.records[0].source_row_hash == m3_batch.records[2].source_row_hash

    # Malformed CSV fails in both pipelines without echoing values.
    malformed_csv = tmp_path / "malformed_parity.csv"
    malformed_csv.write_text(
        FULL_HEADER + "\nSynthetic Hidden,20,Male\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetSchemaError) as m1_err:
        list(iter_records(malformed_csv))
    with pytest.raises(ValueError) as m3_err:
        ColumnRuleEntityExtractor().extract_csv(malformed_csv)
    assert "Hidden" not in str(m1_err.value)
    assert "Hidden" not in str(m3_err.value)
