"""Shared result types for baseline retrieval."""

from __future__ import annotations

from dataclasses import dataclass

from multirag.data.documents import DocumentChunk


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved chunk and its method-specific relevance score."""

    chunk: DocumentChunk
    score: float
    method: str
