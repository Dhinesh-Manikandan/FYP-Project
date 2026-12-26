"""Build document/chunk manifests and an optional FAISS index."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from multirag.data.dataset import EXPECTED_COLUMNS, iter_records
from multirag.data.documents import (
    DocumentChunk,
    chunk_record,
)


DOCUMENT_FIELDS = (
    "source_record_id",
    "document_id",
    "dataset_version",
    "source_file",
    "source_row",
    "patient_id",
)
CHUNK_FIELDS = (
    "chunk_id",
    "document_id",
    "source_record_id",
    "dataset_version",
    "source_file",
    "source_row",
    "patient_id",
    "chunk_index",
)


def _batches(
    values: Iterable[DocumentChunk],
    batch_size: int,
) -> Iterator[list[DocumentChunk]]:
    iterator = iter(values)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def build_dataset(
    csv_path: str | Path,
    output_dir: str | Path,
    *,
    chunk_size: int = 512,
    embedding_batch_size: int = 128,
    expected_columns: Sequence[str] | None = EXPECTED_COLUMNS,
    build_index: bool = False,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> dict[str, int | str | None]:
    """Write source-to-document mapping, chunk metadata and optional FAISS index."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    if embedding_batch_size < 1:
        raise ValueError("embedding_batch_size must be positive.")

    source_path = Path(csv_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    document_manifest = destination / "document_manifest.csv"
    chunk_manifest = destination / "chunk_manifest.csv"
    chunk_records = destination / "document_chunks.jsonl"
    chunk_attributes = destination / "chunk_attributes.jsonl"
    index_path = destination / "healthcare.faiss"

    index = None
    if build_index:
        from multirag.retrieval.embeddings import SentenceTransformerEmbedder
        from multirag.retrieval.faiss_index import FaissVectorIndex

        index = FaissVectorIndex(SentenceTransformerEmbedder(model_name))

    document_count = 0
    chunk_count = 0
    with (
        document_manifest.open("w", encoding="utf-8", newline="") as document_stream,
        chunk_manifest.open("w", encoding="utf-8", newline="") as chunk_stream,
        chunk_records.open("w", encoding="utf-8") as chunk_jsonl_stream,
        chunk_attributes.open("w", encoding="utf-8") as chunk_attributes_stream,
    ):
        document_writer = csv.DictWriter(
            document_stream,
            fieldnames=DOCUMENT_FIELDS,
        )
        chunk_writer = csv.DictWriter(
            chunk_stream,
            fieldnames=CHUNK_FIELDS,
        )
        document_writer.writeheader()
        chunk_writer.writeheader()

        def chunks() -> Iterator[DocumentChunk]:
            nonlocal document_count, chunk_count
            for record in iter_records(
                source_path,
                expected_columns=expected_columns,
            ):
                document_id = f"doc-{record.source_record_id}"
                document_count += 1
                document_writer.writerow(
                    {
                        "source_record_id": record.source_record_id,
                        "document_id": document_id,
                        "dataset_version": record.dataset_version,
                        "source_file": record.source_file,
                        "source_row": record.source_row,
                        "patient_id": record.patient_id or "",
                    }
                )
                for attributed in chunk_record(record, max_chars=chunk_size):
                    chunk = attributed.chunk
                    chunk_count += 1
                    chunk_writer.writerow(
                        {
                            "chunk_id": chunk.chunk_id,
                            "document_id": chunk.document_id,
                            "source_record_id": record.source_record_id,
                            "dataset_version": record.dataset_version,
                            "source_file": record.source_file,
                            "source_row": record.source_row,
                            "patient_id": record.patient_id or "",
                            "chunk_index": chunk.metadata["chunk_index"],
                        }
                    )
                    chunk_jsonl_stream.write(
                        json.dumps(
                            {
                                "chunk_id": chunk.chunk_id,
                                "document_id": chunk.document_id,
                                "text": chunk.text,
                                "metadata": dict(chunk.metadata),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    chunk_attributes_stream.write(
                        json.dumps(
                            {
                                "chunk_id": chunk.chunk_id,
                                "document_id": chunk.document_id,
                                "source_record_id": record.source_record_id,
                                "source_attributes": list(
                                    attributed.source_attributes
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    yield chunk

        if index is None:
            for _ in chunks():
                pass
        else:
            for batch in _batches(chunks(), embedding_batch_size):
                index.add(batch)

    if index is not None:
        index.save(index_path)

    return {
        "source_file": source_path.name,
        "documents": document_count,
        "chunks": chunk_count,
        "document_manifest": str(document_manifest),
        "chunk_manifest": str(chunk_manifest),
        "chunk_records": str(chunk_records),
        "chunk_attributes": str(chunk_attributes),
        "faiss_index": str(index_path) if index is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build stable healthcare document/chunk processing outputs."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/healthcare_dataset.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--embedding-batch-size", type=int, default=128)
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    args = parser.parse_args()
    report = build_dataset(
        args.input,
        args.output_dir,
        chunk_size=args.chunk_size,
        embedding_batch_size=args.embedding_batch_size,
        build_index=args.build_index,
        model_name=args.model,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
