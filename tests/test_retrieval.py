import sys
from types import ModuleType

import numpy as np
import pytest

from multirag.data.documents import DocumentChunk
from multirag.retrieval.baseline import NO_EVIDENCE_ANSWER, BaselineRAG
from multirag.retrieval.bm25 import BM25Retriever
from multirag.retrieval.embeddings import SentenceTransformerEmbedder
from multirag.retrieval.faiss_index import FaissVectorIndex
from multirag.retrieval.hybrid import HybridRetriever
from multirag.retrieval.models import RetrievalResult


class KeywordEncoder:
    def encode(self, texts):
        vectors = []
        for text in texts:
            normalized = text.casefold()
            if "diabetes" in normalized:
                vectors.append([1.0, 0.0])
            elif "asthma" in normalized:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([1.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def _chunk(chunk_id, text):
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        text=text,
        metadata={"source_row": 1},
    )


def test_faiss_index_returns_nearest_chunk_and_caps_top_k():
    index = FaissVectorIndex(KeywordEncoder())
    index.add(
        [
            _chunk("diabetes", "Diabetes care"),
            _chunk("asthma", "Asthma care"),
        ]
    )

    results = index.search("diabetes", top_k=10)

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "diabetes"
    assert results[0].method == "faiss_cosine"
    assert results[0].score == pytest.approx(1.0)


def test_faiss_index_round_trips_vectors_and_metadata(tmp_path):
    index = FaissVectorIndex(KeywordEncoder())
    index.add([_chunk("diabetes", "Diabetes care")])
    index_path = tmp_path / "records.faiss"

    index.save(index_path)
    loaded = FaissVectorIndex.load(index_path, encoder=KeywordEncoder())

    result = loaded.search("diabetes")[0]
    assert result.chunk.chunk_id == "diabetes"
    assert result.chunk.metadata["source_row"] == 1


def test_faiss_index_rejects_duplicate_chunk_ids():
    index = FaissVectorIndex(KeywordEncoder())
    chunk = _chunk("same-id", "Diabetes care")
    index.add([chunk])

    with pytest.raises(ValueError, match="unique"):
        index.add([chunk])


def test_faiss_index_rejects_zero_vectors():
    class ZeroEncoder:
        def encode(self, texts):
            return np.zeros((len(texts), 2), dtype=np.float32)

    index = FaissVectorIndex(ZeroEncoder())
    with pytest.raises(ValueError, match="zero-length"):
        index.add([_chunk("empty-vector", "Any text")])


def test_sentence_transformer_adapter_uses_configured_model(monkeypatch):
    class FakeModel:
        def __init__(self, model_name):
            self.model_name = model_name

        def encode(self, texts, **kwargs):
            assert texts == ["first", "second"]
            assert kwargs["convert_to_numpy"] is True
            return [[1, 0], [0, 1]]

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = SentenceTransformerEmbedder("test/model")
    vectors = embedder.encode(["first", "second"])

    assert embedder.model_name == "test/model"
    assert vectors.shape == (2, 2)
    assert vectors.dtype == np.float32


def test_bm25_retrieves_matching_chunk():
    retriever = BM25Retriever(
        [
            _chunk("diabetes", "diabetes treatment and medication"),
            _chunk("asthma", "asthma inhaler and medication"),
        ]
    )

    results = retriever.search("diabetes treatment")

    assert results[0].chunk.chunk_id == "diabetes"
    assert results[0].method == "bm25"


def test_baseline_rag_passes_retrieved_context_to_generator():
    retriever = BM25Retriever([_chunk("diabetes", "diabetes treatment")])
    calls = []

    def answer_generator(*, query, context):
        calls.append((query, context))
        return "Use the supplied evidence."

    rag = BaselineRAG(retriever, answer_generator)

    result = rag.answer("diabetes treatment")

    assert result.answer == "Use the supplied evidence."
    assert result.sources[0].chunk.chunk_id == "diabetes"
    assert calls == [
        ("diabetes treatment", "[Source 1]\ndiabetes treatment")
    ]


def test_baseline_rag_does_not_call_generator_without_retrieval():
    retriever = BM25Retriever([_chunk("diabetes", "diabetes treatment")])
    calls = []
    rag = BaselineRAG(
        retriever,
        lambda **kwargs: calls.append(kwargs) or "answer",
    )

    result = rag.answer("unrelated term")

    assert result.answer == NO_EVIDENCE_ANSWER
    assert result.context == ""
    assert result.sources == ()
    assert calls == []


def test_hybrid_retriever_fuses_ranks_and_deduplicates_chunks():
    class FixedRetriever:
        def __init__(self, results):
            self.results = results
            self.queries = []

        def search(self, query, *, top_k=5):
            self.queries.append(query)
            return self.results[:top_k]

    lexical = FixedRetriever(
        [
            RetrievalResult(_chunk("shared", "shared evidence"), 10.0, "bm25"),
            RetrievalResult(_chunk("lexical", "lexical evidence"), 8.0, "bm25"),
        ]
    )
    dense = FixedRetriever(
        [
            RetrievalResult(_chunk("shared", "shared evidence"), 0.9, "faiss"),
            RetrievalResult(_chunk("dense", "dense evidence"), 0.8, "faiss"),
        ]
    )

    results = HybridRetriever(lexical, dense).search("evidence", top_k=3)

    assert [result.chunk.chunk_id for result in results] == [
        "shared",
        "lexical",
        "dense",
    ]
    assert results[0].method == "rrf_hybrid"


def test_hybrid_retriever_rejects_non_positive_weights():
    class EmptyRetriever:
        def search(self, query, *, top_k=5):
            del query, top_k
            return []

    with pytest.raises(ValueError, match="weights must be positive"):
        HybridRetriever(
            EmptyRetriever(),
            EmptyRetriever(),
            lexical_weight=0,
        )
