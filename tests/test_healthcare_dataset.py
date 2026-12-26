import csv
import json

import pytest

from multirag.data.dataset import (
    DatasetSchemaError,
    HealthcareRecord,
    iter_records,
)
from multirag.data.build import build_dataset
from multirag.data.documents import chunk_document, chunk_record, record_to_document
from multirag.data.profile import profile_csv


def _write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def test_iter_records_validates_required_headers_and_preserves_extra_columns(tmp_path):
    csv_path = tmp_path / "records.csv"
    _write_csv(
        csv_path,
        ["Name", "Age", "Source note"],
        [["Example Patient", "42", "kept"]],
    )

    records = list(
        iter_records(csv_path, expected_columns=("Name", "Age"))
    )

    assert len(records) == 1
    assert records[0].record_id == "healthcare-v2-row-000001"
    assert records[0].fields == {
        "Name": "Example Patient",
        "Age": "42",
        "Source note": "kept",
    }
    assert records[0].patient_id is None


def test_iter_records_rejects_missing_required_header(tmp_path):
    csv_path = tmp_path / "records.csv"
    _write_csv(csv_path, ["Name"], [["Example Patient"]])

    with pytest.raises(DatasetSchemaError, match="missing required columns"):
        list(iter_records(csv_path, expected_columns=("Name", "Age")))


def test_iter_records_rejects_rows_with_wrong_width_without_echoing_values(tmp_path):
    csv_path = tmp_path / "records.csv"
    _write_csv(csv_path, ["Name", "Age"], [["Example Patient", "42", "extra"]])

    with pytest.raises(DatasetSchemaError, match="more fields"):
        list(iter_records(csv_path, expected_columns=("Name", "Age")))


def test_record_to_document_keeps_record_fields_and_does_not_make_patient_id():
    record = HealthcareRecord(
        source_record_id="healthcare-v2-row-000001",
        source_file="records.csv",
        source_row=1,
        fields={"Name": "Example Patient", "Age": "42"},
    )

    document = record_to_document(record)

    assert document.document_id == "doc-healthcare-v2-row-000001"
    assert document.text == "Name: Example Patient\nAge: 42"
    assert document.metadata["patient_id"] is None
    assert document.metadata["source_row"] == 1
    assert document.metadata["dataset_version"] == "2"
    assert document.metadata["source_record_id"] == record.source_record_id


def test_profile_reports_aggregate_counts_without_cell_values(tmp_path):
    csv_path = tmp_path / "records.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Name", "Age"])
        writer.writerow(["Example Patient", "42"])
        writer.writerow(["Example Patient", "42"])
        writer.writerow([])
        writer.writerow(["Another Patient", ""])

    report = profile_csv(csv_path)

    assert report["rows"] == 3
    assert report["blank_rows"] == 1
    assert report["duplicate_full_rows_after_first_occurrence"] == 1
    assert report["columns"]["Age"]["missing"] == 1
    assert report["distinct_normalized_names"] == 2
    assert "Example Patient" not in repr(report)


def test_chunk_document_preserves_text_and_links_stable_chunk_ids():
    from multirag.data.documents import HealthcareDocument

    document = HealthcareDocument(
        document_id="doc-123",
        text="First: abcde\nSecond: fghij",
        metadata={"source_row": 1},
    )

    chunks = chunk_document(document, max_chars=12)

    assert [chunk.chunk_id for chunk in chunks] == [
        "doc-123-chunk-0001",
        "doc-123-chunk-0002",
        "doc-123-chunk-0003",
    ]
    assert all(len(chunk.text) <= 12 for chunk in chunks)
    assert all(chunk.document_id == document.document_id for chunk in chunks)
    assert all(chunk.metadata["source_row"] == 1 for chunk in chunks)
    assert "".join(chunk.text.replace("\n", "") for chunk in chunks) == (
        document.text.replace("\n", "")
    )


def test_chunk_document_rejects_non_positive_chunk_size():
    from multirag.data.documents import HealthcareDocument

    document = HealthcareDocument("doc-123", "Text", {})

    with pytest.raises(ValueError, match="positive"):
        chunk_document(document, max_chars=0)


def test_iter_records_skips_blank_lines_and_rejects_short_rows(tmp_path):
    csv_path = tmp_path / "records.csv"
    _write_csv(
        csv_path,
        ["Name", "Age"],
        [["", ""], ["Example Patient", "42"], ["Incomplete"]],
    )

    with pytest.raises(DatasetSchemaError, match="fewer fields"):
        list(iter_records(csv_path, expected_columns=("Name", "Age")))


def test_build_dataset_writes_record_mapping_and_chunk_metadata(tmp_path):
    csv_path = tmp_path / "records.csv"
    output_dir = tmp_path / "processed"
    _write_csv(
        csv_path,
        ["Name", "Age"],
        [["Example Patient", "42"], ["Second Patient", "37"]],
    )

    report = build_dataset(
        csv_path,
        output_dir,
        chunk_size=20,
        expected_columns=("Name", "Age"),
        build_index=False,
    )

    with (output_dir / "document_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        documents = list(csv.DictReader(stream))
    with (output_dir / "chunk_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        chunks = list(csv.DictReader(stream))
    chunk_entries = [
        json.loads(line)
        for line in (output_dir / "document_chunks.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert report["documents"] == 2
    assert [row["source_record_id"] for row in documents] == [
        "healthcare-v2-row-000001",
        "healthcare-v2-row-000002",
    ]
    assert [row["document_id"] for row in documents] == [
        "doc-healthcare-v2-row-000001",
        "doc-healthcare-v2-row-000002",
    ]
    assert documents[0]["patient_id"] == ""
    assert chunks[0]["source_record_id"] == documents[0]["source_record_id"]
    assert chunks[0]["document_id"] == documents[0]["document_id"]
    assert chunk_entries[0]["metadata"]["source_record_id"] == (
        documents[0]["source_record_id"]
    )
    chunk_attr_entries = [
        json.loads(line)
        for line in (output_dir / "chunk_attributes.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert report["chunk_attributes"] == str(output_dir / "chunk_attributes.jsonl")
    assert len(chunk_attr_entries) == len(chunk_entries)
    assert [entry["chunk_id"] for entry in chunk_attr_entries] == [
        entry["chunk_id"] for entry in chunk_entries
    ]
    assert chunk_attr_entries[0]["document_id"] == documents[0]["document_id"]
    assert chunk_attr_entries[0]["source_record_id"] == documents[0]["source_record_id"]
    assert "Example Patient" not in json.dumps(chunk_attr_entries)
    assert report["faiss_index"] is None


def test_chunk_record_matches_chunk_document_and_tracks_attributes():
    record = HealthcareRecord(
        source_record_id="healthcare-v2-row-000001",
        source_file="synthetic.csv",
        source_row=1,
        fields={
            "Name": "Synthetic One",
            "Medical Condition": "Long Synthetic Condition Description Spanning Multiple Chunks",
            "Medication": "SampleMed",
            "Doctor": "SampleMed",
            "Hospital": "",
            "Note: A, B": "Line one\nAge: 99\n\nLine three",
        },
    )

    for max_chars in (10, 20, 35, 64, 512):
        expected = chunk_document(record_to_document(record), max_chars=max_chars)
        actual = chunk_record(record, max_chars=max_chars)

        assert [item.chunk for item in actual] == expected

    detailed = chunk_record(record, max_chars=25)
    # Every attribute in CSV order is present across chunks, deduplicated per chunk.
    seen_attrs = set()
    for item in detailed:
        assert len(item.source_attributes) == len(set(item.source_attributes))
        seen_attrs.update(item.source_attributes)
    assert seen_attrs == set(record.fields.keys())

    # Long Medical Condition spans more than one chunk.
    med_cond_chunks = [
        item.chunk.chunk_id
        for item in detailed
        if "Medical Condition" in item.source_attributes
    ]
    assert len(med_cond_chunks) >= 2

    # Embedded newline content containing "Age: 99" belongs to "Note: A, B".
    note_chunks = [
        item for item in detailed if "Age: 99" in item.chunk.text
    ]
    assert len(note_chunks) == 1
    assert "Note: A, B" in note_chunks[0].source_attributes
    assert "Age" not in note_chunks[0].source_attributes

    # Empty Hospital field still emits "Hospital: " and is tracked faithfully.
    hosp_chunks = [
        item for item in detailed if "Hospital: " in item.chunk.text
    ]
    assert len(hosp_chunks) == 1
    assert "Hospital" in hosp_chunks[0].source_attributes


def test_chunk_record_empty_fields_and_invalid_max_chars():
    empty_record = HealthcareRecord(
        source_record_id="healthcare-v2-row-000002",
        source_file="synthetic.csv",
        source_row=2,
        fields={},
    )
    expected = chunk_document(record_to_document(empty_record), max_chars=16)
    actual = chunk_record(empty_record, max_chars=16)
    assert [item.chunk for item in actual] == expected
    assert actual[0].source_attributes == ()

    with pytest.raises(ValueError, match="positive"):
        chunk_record(empty_record, max_chars=0)


def test_build_dataset_writes_chunk_attributes_with_special_column_names(tmp_path):
    csv_path = tmp_path / "synthetic.csv"
    output_dir = tmp_path / "out"
    _write_csv(
        csv_path,
        ["Name", "Medical Condition", "Medication", "Note: A, B"],
        [["Synthetic Patient", "Synthetic Condition", "SampleMed", "Alpha\nBeta"]],
    )

    build_dataset(
        csv_path,
        output_dir,
        chunk_size=30,
        expected_columns=("Name", "Medical Condition", "Medication", "Note: A, B"),
        build_index=False,
    )

    attr_lines = [
        json.loads(line)
        for line in (output_dir / "chunk_attributes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(attr_lines) >= 2
    assert all(
        set(entry.keys())
        == {"chunk_id", "document_id", "source_record_id", "source_attributes"}
        for entry in attr_lines
    )
    all_attrs = [attr for entry in attr_lines for attr in entry["source_attributes"]]
    assert "Note: A, B" in all_attrs
    # Ensure no raw cell values appear in chunk_attributes.jsonl.
    raw_text = (output_dir / "chunk_attributes.jsonl").read_text(encoding="utf-8")
    for forbidden in ("Synthetic Patient", "Synthetic Condition", "SampleMed", "Alpha", "Beta"):
        assert forbidden not in raw_text
