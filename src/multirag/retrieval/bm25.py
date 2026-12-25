"""Dependency-light BM25 baseline retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

from multirag.data.documents import DocumentChunk
from multirag.retrieval.models import RetrievalResult


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


class BM25Retriever:
    """Rank chunks with the standard BM25 term-frequency score."""

    def __init__(
        self,
        chunks: Iterable[DocumentChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive.")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")

        self._chunks = list(chunks)
        self._tokenized = [_tokens(chunk.text) for chunk in self._chunks]
        self._k1 = k1
        self._b = b
        self._average_length = (
            sum(map(len, self._tokenized)) / len(self._tokenized)
            if self._tokenized
            else 0.0
        )
        self._document_frequency = Counter(
            token
            for document in self._tokenized
            for token in set(document)
        )

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalResult]:
        """Return matching chunks sorted by descending BM25 score."""
        if top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        query_tokens = _tokens(query)
        if not query_tokens or not self._chunks or self._average_length == 0:
            return []

        document_count = len(self._chunks)
        scores: list[tuple[float, int]] = []
        for index, tokens in enumerate(self._tokenized):
            term_counts = Counter(tokens)
            score = 0.0
            for token in query_tokens:
                frequency = term_counts[token]
                if frequency == 0:
                    continue
                document_frequency = self._document_frequency[token]
                inverse_frequency = math.log(
                    1
                    + (document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = frequency + self._k1 * (
                    1 - self._b
                    + self._b * len(tokens) / self._average_length
                )
                score += (
                    inverse_frequency
                    * frequency
                    * (self._k1 + 1)
                    / denominator
                )
            if score > 0:
                scores.append((score, index))

        scores.sort(key=lambda result: (-result[0], result[1]))
        return [
            RetrievalResult(
                chunk=self._chunks[index],
                score=score,
                method="bm25",
            )
            for score, index in scores[:top_k]
        ]
