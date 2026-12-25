"""Privacy-conscious aggregate profiling of a CSV dataset."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from collections import Counter
from pathlib import Path
from typing import Any


_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y", "%Y/%m/%d")


def _value_type(value: str) -> str:
    candidate = value.strip()
    if not candidate:
        return "missing"
    if candidate.lstrip("+-").isdigit():
        return "integer"
    try:
        float(candidate.replace(",", ""))
    except ValueError:
        pass
    else:
        return "decimal"

    for date_format in _DATE_FORMATS:
        try:
            dt.datetime.strptime(candidate, date_format)
        except ValueError:
            continue
        return "date"
    return "text"


def profile_csv(csv_path: str | Path) -> dict[str, Any]:
    """Return column and row-quality counts without exposing cell values."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        headers = next(reader, None)
        if not headers:
            raise ValueError("CSV is missing a header row.")
        if len(set(headers)) != len(headers):
            raise ValueError("CSV contains duplicate column names.")

        columns = {
            header: {
                "missing": 0,
                "non_empty": 0,
                "distinct_values": set(),
                "value_types": Counter(),
            }
            for header in headers
        }
        name_header = next(
            (header for header in headers if header.strip().casefold() == "name"),
            None,
        )
        normalized_names: set[str] = set()
        repeated_name_rows = 0
        seen_rows: set[tuple[str, ...]] = set()
        rows = blank_rows = duplicate_rows = malformed_rows = short_rows = 0

        for row_values in reader:
            if not row_values or not any(value.strip() for value in row_values):
                blank_rows += 1
                continue

            if len(row_values) > len(headers):
                malformed_rows += 1
            if len(row_values) < len(headers):
                short_rows += 1
            row_values = row_values[: len(headers)]
            row_values += [""] * (len(headers) - len(row_values))
            values = tuple(value.strip() for value in row_values)
            rows += 1
            if values in seen_rows:
                duplicate_rows += 1
            else:
                seen_rows.add(values)

            for header, value in zip(headers, values):
                column = columns[header]
                if not value:
                    column["missing"] += 1
                    column["value_types"]["missing"] += 1
                    continue
                column["non_empty"] += 1
                column["distinct_values"].add(value)
                column["value_types"][_value_type(value)] += 1

                if header == name_header:
                    normalized = " ".join(value.casefold().split())
                    if normalized in normalized_names:
                        repeated_name_rows += 1
                    else:
                        normalized_names.add(normalized)

    return {
        "file_name": path.name,
        "rows": rows,
        "blank_rows": blank_rows,
        "duplicate_full_rows_after_first_occurrence": duplicate_rows,
        "rows_with_extra_fields": malformed_rows,
        "rows_with_missing_fields": short_rows,
        "headers": headers,
        "columns": {
            header: {
                "non_empty": values["non_empty"],
                "missing": values["missing"],
                "distinct_non_empty": len(values["distinct_values"]),
                "inferred_value_types": dict(values["value_types"]),
            }
            for header, values in columns.items()
        },
        "name_field": name_header,
        "distinct_normalized_names": len(normalized_names),
        "repeated_name_rows_after_first_occurrence": repeated_name_rows,
        "note": (
            "Aggregate counts only; no row values are emitted. "
            "Repeated names do not establish patient identity."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print aggregate CSV schema and quality counts."
    )
    parser.add_argument("csv_path", type=Path, help="Path to the local CSV file.")
    args = parser.parse_args()
    print(json.dumps(profile_csv(args.csv_path), indent=2))


if __name__ == "__main__":
    main()
