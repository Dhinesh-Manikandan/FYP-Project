"""Composable baseline RAG orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from multirag.retrieval.models import RetrievalResult


NO_EVIDENCE_ANSWER = "No relevant evidence was retrieved."


class Retriever(Protocol):
    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalResult]:
        """Return ranked evidence chunks for a query."""


AnswerGenerator = Callable[..., str]


@dataclass(frozen=True)
class BaselineAnswer:
    answer: str
    context: str
    sources: tuple[RetrievalResult, ...]


class BaselineRAG:
    """Retrieve evidence, then delegate answer generation to an injected LLM."""

    def __init__(
        self,
        retriever: Retriever,
        answer_generator: AnswerGenerator,
    ) -> None:
        self._retriever = retriever
        self._answer_generator = answer_generator

    def answer(self, query: str, *, top_k: int = 5) -> BaselineAnswer:
        if not query.strip():
            raise ValueError("query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        sources = tuple(self._retriever.search(query, top_k=top_k))
        if not sources:
            return BaselineAnswer(
                answer=NO_EVIDENCE_ANSWER,
                context="",
                sources=(),
            )

        context = "\n\n".join(
            f"[Source {index}]\n{result.chunk.text}"
            for index, result in enumerate(sources, start=1)
        )
        answer = self._answer_generator(query=query, context=context)
        return BaselineAnswer(answer=answer, context=context, sources=sources)
