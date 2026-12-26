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
    assert "--dataset-version" in proc.stdout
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
    assert loaded.records[0].source_record_id == "healthcare-v2-row-000001"
    assert loaded.records[-1].source_record_id == "healthcare-v2-row-000004"
    assert len(loaded.occurrences) == manifest.total_entity_occurrences == 20
    assert len(loaded.canonical_entities) == manifest.total_canonical_entities
    assert len(loaded.skipped_fields) == manifest.total_skipped_fields == 4


def test_cli_export_accepts_custom_dataset_version(tmp_path: Path) -> None:
    output_dir = tmp_path / "entities_v3"
    code = main(
        [
            "export",
            "--input",
            str(FIXTURE_PATH),
            "--output",
            str(output_dir),
            "--dataset-version",
            "3",
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert code == 0
    records = JsonlEntityStore(output_dir).load_records()
    assert records[0].source_record_id == "healthcare-v3-row-000001"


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


def test_cli_export_automatic_backup_lifecycle_and_failure_safety(
    tmp_path: Path,
) -> None:
    intermediate = tmp_path / "data" / "intermediate"
    active_dir = intermediate / "entities"
    backup_dir = intermediate / "entities_backup"
    historical_dir = intermediate / "entities_backup_pre_phase5"
    historical_dir.mkdir(parents=True)
    historical_file = historical_dir / MANIFEST_FILENAME
    historical_file.write_text('{"marker":"pre_phase5"}\n', encoding="utf-8")
    historical_bytes = historical_file.read_bytes()

    bad_csv = tmp_path / "invalid.csv"
    bad_csv.write_text("WrongCol1,WrongCol2\nval1,val2\n", encoding="utf-8")

    def _snapshot(directory: Path) -> dict[str, bytes]:
        return {
            name: (directory / name).read_bytes()
            for name in (
                SOURCE_RECORDS_FILENAME,
                ENTITY_OCCURRENCES_FILENAME,
                CANONICAL_ENTITIES_FILENAME,
                SKIPPED_FIELDS_FILENAME,
                MANIFEST_FILENAME,
            )
        }

    # First generation: no backup created.
    out1 = io.StringIO()
    code1 = main(
        [
            "export",
            "--input",
            str(FIXTURE_PATH),
            "--output",
            str(active_dir),
            "--dataset-version",
            "1",
        ],
        stdout=out1,
        stderr=io.StringIO(),
    )
    assert code1 == 0
    assert not backup_dir.exists()
    assert "none (no previous valid generation)" in out1.getvalue()
    gen1_bytes = _snapshot(active_dir)

    # Second generation: first generation backed up automatically.
    out2 = io.StringIO()
    code2 = main(
        [
            "export",
            "--input",
            str(FIXTURE_PATH),
            "--output",
            str(active_dir),
            "--dataset-version",
            "2",
        ],
        stdout=out2,
        stderr=io.StringIO(),
    )
    assert code2 == 0
    assert backup_dir.is_dir()
    assert _snapshot(backup_dir) == gen1_bytes
    assert backup_dir.as_posix() in out2.getvalue()
    gen2_bytes = _snapshot(active_dir)

    # Third generation: backup replaced with second generation only.
    code3 = main(
        [
            "export",
            "--input",
            str(FIXTURE_PATH),
            "--output",
            str(active_dir),
            "--dataset-version",
            "3",
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert code3 == 0
    assert _snapshot(backup_dir) == gen2_bytes
    gen3_bytes = _snapshot(active_dir)

    # Generation failure preserves active (gen3) and backup (gen2).
    err4 = io.StringIO()
    code4 = main(
        ["export", "--input", str(bad_csv), "--output", str(active_dir)],
        stdout=io.StringIO(),
        stderr=err4,
    )
    assert code4 != 0
    assert _snapshot(active_dir) == gen3_bytes
    assert _snapshot(backup_dir) == gen2_bytes

    # Exactly three sibling directories exist, and historical backup is untouched.
    assert sorted(p.name for p in intermediate.iterdir()) == [
        "entities",
        "entities_backup",
        "entities_backup_pre_phase5",
    ]
    assert historical_file.read_bytes() == historical_bytes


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
