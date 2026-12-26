"""Command-line entry point for local JSONL entity export (Phase 6A).

Example usage:
    python -m multirag.entities.cli export \\
        --input path/to/healthcare_dataset.csv \\
        --output data/intermediate/entities/

Only aggregate statistics are printed to stdout. No individual healthcare
records or entity values are ever printed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence, TextIO

from .pipeline import run_entity_extraction_pipeline
from .schema import DEFAULT_DATASET_VERSION
from .storage import JsonlEntityStore, StorageManifest

DEFAULT_OUTPUT_DIR = Path("data") / "intermediate" / "entities"


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the entity extraction CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m multirag.entities.cli",
        description=(
            "Run the Member 3 healthcare entity extraction, normalization, and "
            "conservative linking pipeline and export outputs to local JSONL files."
        ),
        epilog=(
            "Example:\n"
            "  python -m multirag.entities.cli export "
            "--input path/to/healthcare_dataset.csv "
            "--output data/intermediate/entities/"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser(
        "export",
        help="Extract, normalize, link, and export entities from a CSV file to JSONL.",
        description=(
            "Execute CSV extraction -> entity normalization -> conservative entity "
            "linking -> atomic JSONL + manifest export. Prints aggregate counts only."
        ),
    )
    export_parser.add_argument(
        "--input",
        dest="input_path",
        required=True,
        help="Path to the input healthcare CSV dataset.",
    )
    export_parser.add_argument(
        "--output",
        dest="output_dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=(
            "Directory where JSONL files and manifest.json will be written "
            f"(default: {DEFAULT_OUTPUT_DIR.as_posix()})."
        ),
    )
    export_parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="Input CSV text encoding (default: utf-8-sig).",
    )
    export_parser.add_argument(
        "--dataset-version",
        default=DEFAULT_DATASET_VERSION,
        help=(
            "Dataset version embedded in source_record_id "
            f"(default: {DEFAULT_DATASET_VERSION})."
        ),
    )
    export_parser.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="Skip standalone duplicate/near-duplicate advisory notes.",
    )
    return parser


def _print_manifest_summary(
    manifest: StorageManifest,
    output_dir: Path,
    backup_dir: Path,
    stream: TextIO,
) -> None:
    backup_line = (
        f"Previous backup directory: {backup_dir.as_posix()}"
        if backup_dir.is_dir()
        else "Previous backup directory: none (no previous valid generation)"
    )
    lines = [
        "Export completed successfully.",
        f"Output directory: {output_dir.as_posix()}",
        backup_line,
        f"Schema version: {manifest.schema_version}",
        f"Source file: {manifest.source_file}",
        f"Generated at: {manifest.generated_at}",
        f"Records written: {manifest.total_source_records}",
        f"Occurrences written: {manifest.total_entity_occurrences}",
        f"Canonical entities written: {manifest.total_canonical_entities}",
        f"Skipped fields written: {manifest.total_skipped_fields}",
        f"Occurrences by entity type: {dict(manifest.occurrence_counts_by_type)}",
        "Occurrences by link status: "
        f"{dict(manifest.occurrence_counts_by_link_status)}",
        f"Canonical entities by type: {dict(manifest.canonical_counts_by_type)}",
        "Canonical entities by link status: "
        f"{dict(manifest.canonical_counts_by_link_status)}",
    ]
    stream.write("\n".join(lines) + "\n")


def _run_export(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        stderr.write(f"Error: input CSV file not found: {input_path}\n")
        return 1
    if not input_path.is_file():
        stderr.write(f"Error: input path is not a file: {input_path}\n")
        return 1

    store = JsonlEntityStore(output_dir)
    try:
        result = run_entity_extraction_pipeline(
            input_path,
            include_diagnostics=not args.no_diagnostics,
            encoding=args.encoding,
            dataset_version=args.dataset_version,
        )
        manifest = store.save(
            result,
            source_file=input_path.name,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        stderr.write(f"Error: export failed: {exc}\n")
        return 1

    _print_manifest_summary(manifest, output_dir, store.backup_dir, stdout)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """CLI entrypoint returning an exit code (0 on success, non-zero on error)."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return 0 if code is None else int(code)

    if args.command == "export":
        return _run_export(args, out_stream, err_stream)

    err_stream.write(f"Error: unsupported command: {args.command}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
