"""Unit tests for the Phase 6A JSONL export CLI."""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

from multirag.entities import (
    CANONICAL_ENTITIES_FILENAME,
    ENTITY_OCCURRENCES_FILENAME,
    MANIFEST_FILENAME,
    SKIPPED_FIELDS_FILENAME,
    SOURCE_RECORDS_FILENAME,
    JsonlEntityStore,
)
from multirag.entities.cli import main

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_healthcare.csv"


def test_cli_help_explains_arguments() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "multirag.entities.cli", "export", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--input" in proc.stdout
    assert "--output" in proc.stdout
    assert "--encoding" in proc.stdout
    assert "--no-diagnostics" in proc.stdout


def test_cli_export_synthetic_fixture_and_no_entity_values_printed(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "entities_out"
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = main(
        ["export", "--input", str(FIXTURE_PATH), "--output", str(output_dir)],
        stdout=stdout,
        stderr=stderr,
    )

    assert code == 0
    assert stderr.getvalue() == ""

    for filename in (
        SOURCE_RECORDS_FILENAME,
        ENTITY_OCCURRENCES_FILENAME,
        CANONICAL_ENTITIES_FILENAME,
        SKIPPED_FIELDS_FILENAME,
        MANIFEST_FILENAME,
    ):
        assert (output_dir / filename).is_file()

    out = stdout.getvalue()
    assert "Records written: 4" in out
    assert "Occurrences written: 20" in out
    assert "Skipped fields written: 4" in out
    assert "Occurrences by entity type:" in out
    assert "Occurrences by link status:" in out

    # No individual entity values may appear in CLI output.
    for forbidden in (
        "sYnThEtIc",
        "Synthetic Patient",
        "Example Alpha",
        "Placeholder Beta",
        "Example Clinic",
        "Example General Hospital",
        "Arthritis",
        "Aspirin",
    ):
        assert forbidden not in out

    # Verify files load back accurately and match manifest counts.
    store = JsonlEntityStore(output_dir)
    manifest = store.load_manifest()
    loaded = store.load_result()
    assert len(loaded.records) == manifest.total_source_records == 4
    assert len(loaded.occurrences) == manifest.total_entity_occurrences == 20
    assert len(loaded.canonical_entities) == manifest.total_canonical_entities
    assert len(loaded.skipped_fields) == manifest.total_skipped_fields == 4


def test_cli_returns_nonzero_for_missing_or_malformed_input(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    stdout = io.StringIO()
    stderr = io.StringIO()

    missing_code = main(
        ["export", "--input", str(tmp_path / "does_not_exist.csv"), "--output", str(output_dir)],
        stdout=stdout,
        stderr=stderr,
    )
    assert missing_code != 0
    assert "not found" in stderr.getvalue().lower()
    assert not output_dir.exists()

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("WrongCol1,WrongCol2\nval1,val2\n", encoding="utf-8")
    stderr2 = io.StringIO()
    bad_code = main(
        ["export", "--input", str(bad_csv), "--output", str(output_dir)],
        stdout=io.StringIO(),
        stderr=stderr2,
    )
    assert bad_code != 0
    assert "export failed" in stderr2.getvalue().lower()
    assert "val1" not in stderr2.getvalue()


def test_cli_module_invocation_via_python_m(tmp_path: Path) -> None:
    output_dir = tmp_path / "cli_subproc_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "multirag.entities.cli",
            "export",
            "--input",
            str(FIXTURE_PATH),
            "--output",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert (output_dir / MANIFEST_FILENAME).is_file()
    assert "Records written: 4" in proc.stdout
