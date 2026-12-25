"""Conversion of source records into retrieval-ready documents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping

from .dataset import HealthcareRecord


@dataclass(frozen=True)
class HealthcareDocument:
    """A record-level document with source and linking metadata."""

    document_id: str
    text: str
    metadata: Mapping[str, str | int | None]


@dataclass(frozen=True)
class DocumentChunk:
    """A stable chunk linked back to its source document."""

    chunk_id: str
    document_id: str
    text: str
    metadata: Mapping[str, str | int | None]


def record_to_document(record: HealthcareRecord) -> HealthcareDocument:
    """Render one complete source record without inventing a patient key."""
    text = "\n".join(
        f"{field}: {value.strip()}"
        for field, value in record.fields.items()
    )
    return HealthcareDocument(
        document_id=f"doc-{record.source_record_id}",
        text=text,
        metadata={
            "source_record_id": record.source_record_id,
            "source_file": record.source_file,
            "source_row": record.source_row,
            "dataset_version": record.dataset_version,
            "patient_id": record.patient_id,
        },
    )


def chunk_document(
    document: HealthcareDocument,
    *,
    max_chars: int = 512,
) -> list[DocumentChunk]:
    """Split a record document at line boundaries where possible.

    Character length is used to keep chunking dependency-free. Long individual
    fields are split into bounded pieces; each chunk retains source metadata.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be a positive integer.")

    chunks: list[DocumentChunk] = []
    current_lines: list[str] = []
    current_length = 0

    def add_chunk() -> None:
        chunk_index = len(chunks) + 1
        chunk_id = f"{document.document_id}-chunk-{chunk_index:04d}"
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=document.document_id,
                text="\n".join(current_lines),
                metadata={
                    **document.metadata,
                    "document_id": document.document_id,
                    "chunk_index": chunk_index,
                    "chunk_id": chunk_id,
                },
            )
        )

    for line in document.text.splitlines() or [""]:
        pieces = [
            line[start : start + max_chars]
            for start in range(0, len(line), max_chars)
        ] or [""]
        for piece in pieces:
            added_length = len(piece) + (1 if current_lines else 0)
            if current_lines and current_length + added_length > max_chars:
                add_chunk()
                current_lines = []
                current_length = 0
                added_length = len(piece)
            current_lines.append(piece)
            current_length += added_length

    if current_lines:
        add_chunk()
    return chunks


def records_to_documents(
    records: Iterable[HealthcareRecord],
) -> Iterator[HealthcareDocument]:
    """Convert a record stream without materializing the full dataset."""
    for record in records:
        yield record_to_document(record)
