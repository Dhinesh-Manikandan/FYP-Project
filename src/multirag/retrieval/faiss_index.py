"""Exact cosine-similarity search backed by a FAISS flat index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import faiss
import numpy as np

from multirag.data.documents import DocumentChunk
from multirag.retrieval.models import RetrievalResult


class TextEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into a two-dimensional vector matrix."""


class FaissVectorIndex:
    """Store normalized embeddings in FAISS IndexFlatIP for cosine search."""

    def __init__(self, encoder: TextEncoder) -> None:
        self._encoder = encoder
        self._index: faiss.Index | None = None
        self._chunks: list[DocumentChunk] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.asarray(self._encoder.encode(texts), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError(
                "Encoder must return one vector row for each input text."
            )
        if vectors.shape[1] == 0:
            raise ValueError("Encoder returned vectors with no dimensions.")
        if not np.isfinite(vectors).all():
            raise ValueError("Encoder returned NaN or infinite vector values.")
        vectors = np.ascontiguousarray(vectors)
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms == 0):
            raise ValueError("Encoder returned a zero-length vector.")
        faiss.normalize_L2(vectors)
        return vectors

    def add(self, chunks: Iterable[DocumentChunk]) -> None:
        """Encode and append chunks; empty input is a no-op."""
        new_chunks = list(chunks)
        if not new_chunks:
            return
        existing_ids = {chunk.chunk_id for chunk in self._chunks}
        new_ids = [chunk.chunk_id for chunk in new_chunks]
        if len(set(new_ids)) != len(new_ids) or existing_ids.intersection(new_ids):
            raise ValueError("Chunk IDs must be unique within the index.")
        if any(not chunk.text.strip() for chunk in new_chunks):
            raise ValueError("Cannot index a chunk with empty text.")

        vectors = self._encode([chunk.text for chunk in new_chunks])
        if self._index is not None and vectors.shape[1] != self._index.d:
            raise ValueError(
                "Embedding dimensions do not match the existing FAISS index."
            )

        index = (
            self._index
            if self._index is not None
            else faiss.IndexFlatIP(vectors.shape[1])
        )
        index.add(vectors)
        self._index = index
        self._chunks.extend(new_chunks)

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalResult]:
        """Return up to ``top_k`` chunks ordered by cosine similarity."""
        if top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if not query.strip():
            raise ValueError("query must not be empty.")
        if self._index is None or not self._chunks:
            return []

        query_vector = self._encode([query])
        if query_vector.shape[1] != self._index.d:
            raise ValueError(
                "Query embedding dimension does not match the FAISS index."
            )

        scores, indices = self._index.search(
            query_vector,
            min(top_k, self._index.ntotal),
        )
        return [
            RetrievalResult(
                chunk=self._chunks[int(index)],
                score=float(score),
                method="faiss_cosine",
            )
            for score, index in zip(scores[0], indices[0])
            if index >= 0
        ]

    def save(self, index_path: str | Path) -> None:
        """Persist the FAISS vectors and matching chunk metadata as JSON."""
        if self._index is None or not self._chunks:
            raise ValueError("Cannot save an empty FAISS index.")

        path = Path(index_path)
        metadata_path = path.with_suffix(path.suffix + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path))
        with metadata_path.open("w", encoding="utf-8") as stream:
            json.dump(
                [
                    {
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "text": chunk.text,
                        "metadata": dict(chunk.metadata),
                    }
                    for chunk in self._chunks
                ],
                stream,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(
        cls,
        index_path: str | Path,
        *,
        encoder: TextEncoder,
    ) -> FaissVectorIndex:
        """Load a locally saved index and verify vector/metadata counts."""
        path = Path(index_path)
        metadata_path = path.with_suffix(path.suffix + ".json")
        index = faiss.read_index(str(path))
        with metadata_path.open("r", encoding="utf-8") as stream:
            entries = json.load(stream)

        chunks = [
            DocumentChunk(
                chunk_id=entry["chunk_id"],
                document_id=entry["document_id"],
                text=entry["text"],
                metadata=entry["metadata"],
            )
            for entry in entries
        ]
        if index.ntotal != len(chunks):
            raise ValueError(
                "Saved FAISS index and chunk metadata have different sizes."
            )

        result = cls(encoder)
        result._index = index
        result._chunks = chunks
        return result
