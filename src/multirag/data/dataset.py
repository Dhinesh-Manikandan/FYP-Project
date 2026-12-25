"""Schema-aware loading for the Kaggle healthcare dataset."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence


EXPECTED_COLUMNS = (
    "Name",
    "Age",
    "Gender",
    "Blood Type",
    "Medical Condition",
    "Date of Admission",
    "Doctor",
    "Hospital",
    "Insurance Provider",
    "Billing Amount",
    "Room Number",
    "Admission Type",
    "Discharge Date",
    "Medication",
    "Test Results",
)


class DatasetSchemaError(ValueError):
    """Raised when a source CSV cannot be mapped to the agreed schema."""


@dataclass(frozen=True)
class HealthcareRecord:
    """One source row; a patient ID is absent unless the source provides one."""

    source_record_id: str
    source_file: str
    source_row: int
    fields: Mapping[str, str]
    dataset_version: str = "2"
    patient_id: str | None = None

    @property
    def record_id(self) -> str:
        """Compatibility alias for the source_record_id identifier."""
        return self.source_record_id


def _validate_headers(
    headers: Sequence[str] | None,
    expected_columns: Sequence[str] | None,
) -> tuple[str, ...]:
    if not headers:
        raise DatasetSchemaError("CSV is missing a header row.")

    normalized = tuple(header.strip() for header in headers)
    if any(not header for header in normalized):
        raise DatasetSchemaError("CSV contains an empty column name.")
    if len(set(normalized)) != len(normalized):
        raise DatasetSchemaError("CSV contains duplicate column names.")

    if expected_columns is not None:
        missing = sorted(set(expected_columns) - set(normalized))
        if missing:
            raise DatasetSchemaError(
                "CSV is missing required columns: " + ", ".join(missing)
            )

    return normalized


def iter_records(
    csv_path: str | Path,
    *,
    expected_columns: Sequence[str] | None = EXPECTED_COLUMNS,
    dataset_version: str = "2",
) -> Iterator[HealthcareRecord]:
    """Yield validated records while preserving all source columns.

    Additional columns are retained rather than discarded. Rows with an
    inconsistent number of fields raise an error containing the row number,
    but never echo source data.
    """
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = _validate_headers(reader.fieldnames, expected_columns)
        reader.fieldnames = list(headers)
        record_number = 0

        for row in reader:
            if row is None:
                continue
            if None in row:
                raise DatasetSchemaError(
                    f"CSV row {reader.line_num} has more fields than its header."
                )
            if all(value is None or not value.strip() for value in row.values()):
                continue
            if any(row.get(header) is None for header in headers):
                raise DatasetSchemaError(
                    f"CSV row {reader.line_num} has fewer fields than its header."
                )

            fields = {
                header: row[header]
                for header in headers
            }
            if not any(value.strip() for value in fields.values()):
                continue

            record_number += 1
            yield HealthcareRecord(
                source_record_id=(
                    f"healthcare-v{dataset_version}-row-{record_number:06d}"
                ),
                source_file=path.name,
                source_row=record_number,
                fields=fields,
                dataset_version=dataset_version,
            )
