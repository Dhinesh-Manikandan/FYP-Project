"""Mocked unit and CLI tests for automatic Kaggle dataset download."""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path

import pytest

from multirag.__main__ import main as cli_main
from multirag.data.download import (
    DEFAULT_DATASET_HANDLE,
    DatasetDownloadError,
    download_dataset,
)

_SAMPLE_CSV = b"Name,Age,Gender\nAlex Example,42,Female\n"


def _install_fake_kagglehub(monkeypatch: pytest.MonkeyPatch, dataset_download):
    fake_mod = types.ModuleType("kagglehub")
    fake_mod.dataset_download = dataset_download
    monkeypatch.setitem(sys.modules, "kagglehub", fake_mod)
    return fake_mod


def test_missing_csv_triggers_download_and_copies_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "kaggle_cache"
    cache_dir.mkdir()
    cached_csv = cache_dir / "healthcare_dataset.csv"
    cached_csv.write_bytes(_SAMPLE_CSV)

    calls: list[str] = []

    def fake_download(handle: str) -> str:
        calls.append(handle)
        return str(cache_dir)

    _install_fake_kagglehub(monkeypatch, fake_download)
    dest = tmp_path / "data" / "raw" / "healthcare_dataset.csv"

    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = cli_main(
        ["download-dataset", "--output", str(dest)],
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 0
    assert stderr.getvalue() == ""
    assert calls == [DEFAULT_DATASET_HANDLE]
    assert dest.exists()
    assert dest.read_bytes() == _SAMPLE_CSV
    assert f"Dataset downloaded successfully to {dest.as_posix()}" in stdout.getvalue()


def test_existing_non_empty_csv_skips_kagglehub_and_never_overwrites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest = tmp_path / "data" / "raw" / "healthcare_dataset.csv"
    dest.parent.mkdir(parents=True)
    original_content = b"Name,Age\nKeep Me,99\n"
    dest.write_bytes(original_content)

    called = False

    def fail_if_called(handle: str) -> str:
        nonlocal called
        called = True
        raise AssertionError(f"kagglehub should not be called ({handle})")

    _install_fake_kagglehub(monkeypatch, fail_if_called)

    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = cli_main(
        ["download-dataset", "--output", str(dest)],
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 0
    assert stderr.getvalue() == ""
    assert called is False
    assert dest.read_bytes() == original_content
    assert (
        stdout.getvalue()
        == f"Dataset already exists at {dest.as_posix()}. Skipping download.\n"
    )


def test_default_skip_message_matches_exact_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    default_dest = tmp_path / "data" / "raw" / "healthcare_dataset.csv"
    default_dest.parent.mkdir(parents=True)
    default_dest.write_bytes(_SAMPLE_CSV)

    # Even if kagglehub is absent, skipping must succeed without importing it.
    monkeypatch.setitem(sys.modules, "kagglehub", None)

    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = cli_main(["download-dataset"], stdout=stdout, stderr=stderr)

    assert exit_code == 0
    assert stderr.getvalue() == ""
    assert (
        stdout.getvalue()
        == "Dataset already exists at data/raw/healthcare_dataset.csv. Skipping download.\n"
    )


@pytest.mark.parametrize("bad_content", [b"", b"   \r\n\t  "])
def test_empty_or_whitespace_existing_csv_errors_without_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_content: bytes,
) -> None:
    dest = tmp_path / "data" / "raw" / "healthcare_dataset.csv"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(bad_content)

    called = False

    def fail_if_called(_handle: str) -> str:
        nonlocal called
        called = True
        raise AssertionError("kagglehub should not be called")

    _install_fake_kagglehub(monkeypatch, fail_if_called)

    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = cli_main(
        ["download-dataset", "--output", str(dest)],
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 1
    assert stdout.getvalue() == ""
    assert "empty" in stderr.getvalue().lower()
    assert called is False
    assert dest.read_bytes() == bad_content


def test_existing_directory_at_destination_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest = tmp_path / "data" / "raw" / "healthcare_dataset.csv"
    dest.mkdir(parents=True)
    monkeypatch.setitem(sys.modules, "kagglehub", None)

    with pytest.raises(DatasetDownloadError, match="not a file"):
        download_dataset(dest)


def test_missing_csv_inside_downloaded_dataset_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_cache = tmp_path / "kaggle_empty"
    empty_cache.mkdir()
    (empty_cache / "other_file.txt").write_text("unrelated", encoding="utf-8")

    _install_fake_kagglehub(monkeypatch, lambda _handle: str(empty_cache))
    dest = tmp_path / "data" / "raw" / "healthcare_dataset.csv"

    with pytest.raises(DatasetDownloadError, match="Could not find"):
        download_dataset(dest)
    assert not dest.exists()


def test_download_failure_handled_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(_handle: str) -> str:
        raise ConnectionError("network unreachable")

    _install_fake_kagglehub(monkeypatch, boom)
    dest = tmp_path / "data" / "raw" / "healthcare_dataset.csv"

    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = cli_main(
        ["download-dataset", "--output", str(dest)],
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 1
    assert stdout.getvalue() == ""
    assert "network unreachable" in stderr.getvalue()
    assert not dest.exists()


def test_download_does_not_trigger_processing_or_artifact_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "kaggle_cache"
    cache_dir.mkdir()
    (cache_dir / "healthcare_dataset.csv").write_bytes(_SAMPLE_CSV)
    _install_fake_kagglehub(monkeypatch, lambda _handle: str(cache_dir))

    monkeypatch.chdir(tmp_path)
    result = download_dataset()

    assert result.skipped is False
    assert result.destination == Path("data") / "raw" / "healthcare_dataset.csv"
    assert (tmp_path / "data" / "raw" / "healthcare_dataset.csv").exists()
    # Must NOT create data/processed or data/artifacts or run downstream modules.
    assert not (tmp_path / "data" / "processed").exists()
    assert not (tmp_path / "data" / "artifacts").exists()
