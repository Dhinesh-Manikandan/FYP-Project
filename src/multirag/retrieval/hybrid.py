"""Reciprocal-rank fusion for lexical and dense baseline retrieval."""

from __future__ import annotations

from typing import Protocol

from multirag.retrieval.models import RetrievalResult


class Retriever(Protocol):
    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalResult]:
        """Return ranked chunks for a query."""


class HybridRetriever:
    """Fuse ranked retriever outputs using reciprocal-rank fusion."""

    def __init__(
        self,
        lexical: Retriever,
        dense: Retriever,
        *,
        rank_constant: int = 60,
        lexical_weight: float = 1.5,
        dense_weight: float = 1.0,
    ) -> None:
        if rank_constant < 1:
            raise ValueError("rank_constant must be positive.")
        if lexical_weight <= 0 or dense_weight <= 0:
            raise ValueError("retriever weights must be positive.")
        self._lexical = lexical
        self._dense = dense
        self._rank_constant = rank_constant
        self._lexical_weight = lexical_weight
        self._dense_weight = dense_weight

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalResult]:
        """Return unique chunks ordered by summed reciprocal ranks."""
        if top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        fused: dict[str, tuple[float, int, RetrievalResult]] = {}
        insertion_order = 0
        for retriever, weight in (
            (self._lexical, self._lexical_weight),
            (self._dense, self._dense_weight),
        ):
            for rank, result in enumerate(
                retriever.search(query, top_k=top_k),
                start=1,
            ):
                chunk_id = result.chunk.chunk_id
                reciprocal_rank = weight / (self._rank_constant + rank)
                if chunk_id in fused:
                    score, order, existing = fused[chunk_id]
                    fused[chunk_id] = (
                        score + reciprocal_rank,
                        order,
                        existing,
                    )
                else:
                    fused[chunk_id] = (
                        reciprocal_rank,
                        insertion_order,
                        result,
                    )
                    insertion_order += 1

        ranked = sorted(
            fused.values(),
            key=lambda item: (-item[0], item[1]),
        )
        return [
            RetrievalResult(
                chunk=result.chunk,
                score=score,
                method="rrf_hybrid",
            )
            for score, _, result in ranked[:top_k]
        ]
