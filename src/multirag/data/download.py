"""Automatic public Kaggle dataset downloader using KaggleHub.

Downloads ``prasad22/healthcare-dataset`` and copies ``healthcare_dataset.csv``
into ``data/raw/healthcare_dataset.csv`` without triggering any downstream
processing, chunking, entity extraction, Knowledge Graph, or ledger commands.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATASET_HANDLE = "prasad22/healthcare-dataset"
DEFAULT_DATASET_FILENAME = "healthcare_dataset.csv"
DEFAULT_OUTPUT_PATH = Path("data") / "raw" / DEFAULT_DATASET_FILENAME


class DatasetDownloadError(RuntimeError):
    """Raised when validating, downloading, locating, or copying the dataset fails."""


@dataclass(frozen=True)
class DatasetDownloadResult:
    """Outcome summary for a dataset download invocation."""

    destination: Path
    skipped: bool
    size_bytes: int
    source_path: Path | None = None


def _check_existing_destination(destination: Path) -> int | None:
    """Return existing file size if valid and non-empty, or ``None`` if absent.

    Raises ``DatasetDownloadError`` if ``destination`` exists as a directory,
    cannot be read, is empty (0 bytes), or contains only whitespace.
    """
    if not destination.exists():
        return None

    display_path = destination.as_posix()
    if not destination.is_file():
        raise DatasetDownloadError(
            f"Existing path at {display_path} is not a file. "
            "Please remove or move it before downloading."
        )

    try:
        size_bytes = destination.stat().st_size
    except OSError as exc:
        raise DatasetDownloadError(
            f"Unable to inspect existing dataset file at {display_path}: {exc}"
        ) from exc

    if size_bytes == 0:
        raise DatasetDownloadError(
            f"Existing dataset file at {display_path} is empty (0 bytes). "
            "Remove the empty file before re-running the download command."
        )

    try:
        with destination.open("rb") as handle:
            sample = handle.read(4096)
    except OSError as exc:
        raise DatasetDownloadError(
            f"Existing dataset file at {display_path} is unreadable: {exc}"
        ) from exc

    if not sample or (size_bytes <= 4096 and not sample.strip()):
        raise DatasetDownloadError(
            f"Existing dataset file at {display_path} is empty or invalid. "
            "Remove it before re-running the download command."
        )

    return size_bytes


def _locate_dataset_csv(dataset_dir: Path, filename: str) -> Path:
    """Locate ``filename`` within the directory returned by KaggleHub."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise DatasetDownloadError(
            f"Downloaded dataset path is missing or not a directory: {dataset_dir}"
        )

    direct = dataset_dir / filename
    if direct.exists() and direct.is_file():
        return direct

    matches = sorted(p for p in dataset_dir.rglob(filename) if p.is_file())
    if not matches:
        raise DatasetDownloadError(
            f"Could not find {filename!r} inside downloaded dataset directory: "
            f"{dataset_dir}"
        )
    if len(matches) > 1:
        raise DatasetDownloadError(
            f"Multiple files named {filename!r} found inside downloaded dataset "
            f"directory: {dataset_dir}"
        )
    return matches[0]


def _copy_verified(source: Path, destination: Path) -> int:
    """Copy ``source`` into ``destination`` atomically and verify non-empty output."""
    if not source.exists() or not source.is_file():
        raise DatasetDownloadError(f"Source dataset file does not exist: {source}")
    source_size = source.stat().st_size
    if source_size == 0:
        raise DatasetDownloadError(
            f"Downloaded dataset file is empty (0 bytes): {source}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(source, tmp_path)
        copied_size = tmp_path.stat().st_size
        if copied_size == 0 or copied_size != source_size:
            raise DatasetDownloadError(
                f"Copied dataset file failed integrity check "
                f"(expected {source_size} bytes, got {copied_size} bytes)."
            )
        if destination.exists():
            raise DatasetDownloadError(
                f"Destination file appeared while downloading: {destination.as_posix()}. "
                "Refusing to overwrite."
            )
        os.replace(tmp_path, destination)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    final_size = destination.stat().st_size
    if not destination.exists() or final_size == 0:
        raise DatasetDownloadError(
            f"Verification failed: destination file is missing or empty at "
            f"{destination.as_posix()}."
        )
    return final_size


def download_dataset(
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    dataset_handle: str = DEFAULT_DATASET_HANDLE,
    filename: str = DEFAULT_DATASET_FILENAME,
) -> DatasetDownloadResult:
    """Download the public Kaggle dataset CSV if not already present locally.

    Never contacts KaggleHub or overwrites an existing valid file at
    ``output_path``. Never runs downstream data processing or artifact builders.
    """
    destination = Path(output_path)
    existing_size = _check_existing_destination(destination)
    if existing_size is not None:
        return DatasetDownloadResult(
            destination=destination,
            skipped=True,
            size_bytes=existing_size,
        )

    try:
        import kagglehub
    except ImportError as exc:
        raise DatasetDownloadError(
            "The 'kagglehub' package is required to download the dataset. "
            'Install project dependencies with: python -m pip install -e ".[dev]"'
        ) from exc

    try:
        downloaded_path = kagglehub.dataset_download(dataset_handle)
    except Exception as exc:
        raise DatasetDownloadError(
            f"Failed to download Kaggle dataset {dataset_handle!r}: {exc}"
        ) from exc

    if not downloaded_path:
        raise DatasetDownloadError(
            f"KaggleHub returned an empty path for dataset {dataset_handle!r}."
        )

    source_csv = _locate_dataset_csv(Path(downloaded_path), filename)
    final_size = _copy_verified(source_csv, destination)
    return DatasetDownloadResult(
        destination=destination,
        skipped=False,
        size_bytes=final_size,
        source_path=source_csv,
    )
