import csv
import json

import pytest

from multirag.data.dataset import (
    DatasetSchemaError,
    HealthcareRecord,
    iter_records,
)
from multirag.data.build import build_dataset
from multirag.data.documents import chunk_document, record_to_document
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
    assert report["faiss_index"] is None
