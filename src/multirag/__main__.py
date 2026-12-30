"""Top-level command-line entry point for ``python -m multirag``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence, TextIO

from .data.download import (
    DEFAULT_DATASET_HANDLE,
    DEFAULT_OUTPUT_PATH,
    DatasetDownloadError,
    download_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``multirag`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m multirag",
        description="Cross-Entity-Aware Multi-RAG utility commands.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    dl_parser = subparsers.add_parser(
        "download-dataset",
        help=(
            "Download the public Kaggle healthcare dataset CSV into "
            "data/raw/healthcare_dataset.csv using KaggleHub."
        ),
    )
    dl_parser.add_argument(
        "--output",
        dest="output_path",
        default=str(DEFAULT_OUTPUT_PATH),
        help=(
            "Destination CSV file path "
            f"(default: {DEFAULT_OUTPUT_PATH.as_posix()})."
        ),
    )
    dl_parser.add_argument(
        "--dataset",
        dest="dataset_handle",
        default=DEFAULT_DATASET_HANDLE,
        help=f"Kaggle dataset handle (default: {DEFAULT_DATASET_HANDLE}).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute the requested CLI subcommand and return a process exit code."""
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    args = build_parser().parse_args(argv)

    if args.command == "download-dataset":
        destination = Path(args.output_path)
        try:
            result = download_dataset(
                destination,
                dataset_handle=args.dataset_handle,
            )
        except DatasetDownloadError as exc:
            err.write(f"Error: {exc}\n")
            return 1

        display_path = result.destination.as_posix()
        if result.skipped:
            out.write(
                f"Dataset already exists at {display_path}. Skipping download.\n"
            )
        else:
            out.write(
                f"Dataset downloaded successfully to {display_path} "
                f"({result.size_bytes} bytes).\n"
            )
        return 0

    err.write(f"Error: Unsupported command: {args.command}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
