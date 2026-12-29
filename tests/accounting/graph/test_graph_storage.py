"""Tests for Phase 6C atomic JSONL Knowledge Graph persistence."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from multirag.accounting.graph.graph_builder import build_knowledge_graph
from multirag.accounting.graph.graph_schema import GraphError
from multirag.accounting.graph.graph_storage import (
    GRAPH_EDGES_FILENAME,
    GRAPH_MANIFEST_FILENAME,
    GRAPH_NODES_FILENAME,
    JsonlGraphStore,
)

from dataclasses import dataclass

from multirag.entities.document_links import (
    ChunkAttributeLink,
    DocumentChunkLink,
    EntityDocumentIndex,
)
from multirag.entities.schema import (
    CanonicalEntity,
    EntityOccurrence,
    EntityType,
    LinkMethod,
    LinkStatus,
    RecordDocumentLink,
    SourceRecord,
)


@dataclass(frozen=True)
class _FakeManifest:
    schema_version: str = "1.0.0"
    generated_at: str = "2026-12-29T10:00:00+00:00"
    source_file: str = "synthetic.csv"


class _FakeEntityStore:
    def __init__(self, records, occurrences, canonicals):
        self._records = records
        self._occurrences = occurrences
        self._canonicals = canonicals

    def load_records(self):
        return self._records

    def load_occurrences(self):
        return self._occurrences

    def load_canonical_entities(self):
        return self._canonicals

    def load_manifest(self):
        return _FakeManifest()


def _synthetic_fixture():
    r1 = "healthcare-v2-row-000001"
    r2 = "healthcare-v2-row-000002"
    records = (
        SourceRecord(r1, 1, "syn.csv", "hash1", {"Age": "45"}),
        SourceRecord(r2, 2, "syn.csv", "hash2", {"Age": "45"}),
    )
    occurrences = (
        EntityOccurrence(
            occurrence_id="OCC_DIAG_1",
            entity_id="ENT_DIAG_1",
            entity_type=EntityType.DIAGNOSIS,
            original_value="Diabetes",
            normalized_value="diabetes",
            source_record_id=r1,
            source_attribute="Medical Condition",
            link_status=LinkStatus.CONFIRMED,
            link_method=LinkMethod.EXACT_CONTROLLED_VOCAB,
            link_confidence=1.0,
        ),
        EntityOccurrence(
            occurrence_id="OCC_DOC_1",
            entity_id="ENT_DOC_1",
            entity_type=EntityType.DOCTOR,
            original_value="Dr. Syn",
            normalized_value="dr. syn",
            source_record_id=r1,
            source_attribute="Doctor",
            link_status=LinkStatus.PROVISIONAL,
            link_method=LinkMethod.EXACT_NORMALIZED,
            link_confidence=None,
        ),
        EntityOccurrence(
            occurrence_id="OCC_PAT_1",
            entity_id=None,
            entity_type=EntityType.PATIENT,
            original_value="Secret Person",
            normalized_value="secret person",
            source_record_id=r1,
            source_attribute="Name",
            link_status=LinkStatus.AMBIGUOUS,
            link_method=LinkMethod.NONE,
            link_confidence=None,
        ),
        EntityOccurrence(
            occurrence_id="OCC_PAT_2",
            entity_id=None,
            entity_type=EntityType.PATIENT,
            original_value="Secret Person",
            normalized_value="secret person",
            source_record_id=r2,
            source_attribute="Name",
            link_status=LinkStatus.AMBIGUOUS,
            link_method=LinkMethod.NONE,
            link_confidence=None,
        ),
    )
    canonicals = (
        CanonicalEntity(
            entity_id="ENT_DIAG_1",
            entity_type=EntityType.DIAGNOSIS,
            canonical_value="diabetes",
            observed_values=("Diabetes",),
            occurrence_count=1,
            source_record_count=1,
            link_status=LinkStatus.CONFIRMED,
            link_method=LinkMethod.EXACT_CONTROLLED_VOCAB,
            link_confidence=1.0,
        ),
        CanonicalEntity(
            entity_id="ENT_DOC_1",
            entity_type=EntityType.DOCTOR,
            canonical_value="dr. syn",
            observed_values=("Dr. Syn",),
            occurrence_count=1,
            source_record_count=1,
            link_status=LinkStatus.PROVISIONAL,
            link_method=LinkMethod.EXACT_NORMALIZED,
            link_confidence=None,
        ),
    )
    index = EntityDocumentIndex(
        (RecordDocumentLink(r1, "doc-1"), RecordDocumentLink(r2, "doc-2")),
        (
            DocumentChunkLink("doc-1", "doc-1-chunk-0001", 1, r1),
            DocumentChunkLink("doc-1", "doc-1-chunk-0002", 2, r1),
            DocumentChunkLink("doc-2", "doc-2-chunk-0001", 1, r2),
        ),
        chunk_attribute_links=(
            ChunkAttributeLink("doc-1-chunk-0001", "doc-1", r1, ("Name", "Medical Condition")),
            ChunkAttributeLink("doc-1-chunk-0002", "doc-1", r1, ("Doctor",)),
            ChunkAttributeLink("doc-2-chunk-0001", "doc-2", r2, ("Name",)),
        ),
    )
    return _FakeEntityStore(records, occurrences, canonicals), index

UTC_T0 = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
UTC_T1 = datetime(2026, 12, 29, 13, 0, 0, tzinfo=timezone.utc)


def test_graph_save_load_roundtrip_and_privacy(tmp_path: Path) -> None:
    ent_store, doc_index = _synthetic_fixture()
    built = build_knowledge_graph(
        ent_store, doc_index, dataset_version="2", built_at=UTC_T0
    )
    store = JsonlGraphStore(tmp_path / "knowledge_graph")
    assert not store.exists()

    store.save(built)
    assert store.exists()

    reloaded = store.load(
        expected_dataset_version="2",
        expected_source_entity_generated_at="2026-12-29T10:00:00+00:00",
        expected_schema_version="1.0.0",
    )
    assert reloaded.nodes == built.nodes
    assert reloaded.edges == built.edges
    assert reloaded.manifest == built.manifest

    # Confirm zero raw/canonical/observed values written to disk.
    for filename in (
        GRAPH_NODES_FILENAME,
        GRAPH_EDGES_FILENAME,
        GRAPH_MANIFEST_FILENAME,
    ):
        raw = (store.output_dir / filename).read_text(encoding="utf-8")
        for forbidden in (
            "Secret Person",
            "Diabetes",
            "Dr. Syn",
            "original_value",
            "canonical_value",
            "observed_values",
            "cumulative_exposure",
        ):
            assert forbidden not in raw


def test_graph_missing_corrupt_and_incompatible_detection(tmp_path: Path) -> None:
    store = JsonlGraphStore(tmp_path / "missing_kg")
    with pytest.raises(GraphError, match="Missing persisted graph"):
        store.load()

    ent_store, doc_index = _synthetic_fixture()
    built = build_knowledge_graph(
        ent_store, doc_index, dataset_version="2", built_at=UTC_T0
    )
    store.save(built)

    # Incompatible dataset version rejected on load.
    with pytest.raises(GraphError, match="dataset_version mismatch"):
        store.load(expected_dataset_version="3")

    # Incompatible entity generation rejected on load.
    with pytest.raises(GraphError, match="source entity generation mismatch"):
        store.load(expected_source_entity_generated_at="2025-01-01T00:00:00+00:00")

    # Corrupt manifest rejected.
    store.manifest_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(GraphError, match="Corrupted graph manifest"):
        store.load()

    # Manifest count mismatch rejected.
    store.save(built)
    bad_manifest = built.manifest.to_dict()
    bad_manifest["node_count"] = 999
    bad_manifest["node_counts_by_type"]["DOCUMENT"] += 999 - built.manifest.node_count
    store.manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(GraphError, match="node counts do not match"):
        store.load()


def test_graph_mid_replacement_failure_rolls_back_previous_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ent_store, doc_index = _synthetic_fixture()
    v1 = build_knowledge_graph(
        ent_store, doc_index, dataset_version="2", built_at=UTC_T0
    )
    v2 = build_knowledge_graph(
        ent_store, doc_index, dataset_version="2", built_at=UTC_T1
    )
    store = JsonlGraphStore(tmp_path / "rollback_kg")
    store.save(v1)

    calls = {"count": 0}
    real_replace = os.replace

    def _fail_on_second(src: Path, dst: Path) -> None:
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("simulated mid-replacement failure")
        real_replace(src, dst)

    monkeypatch.setattr(store, "_replace_file", _fail_on_second)
    with pytest.raises(OSError, match="simulated mid-replacement failure"):
        store.save(v2)

    monkeypatch.undo()
    # Original v1 snapshot remains completely intact and valid.
    recovered = store.load()
    assert recovered.manifest == v1.manifest
    assert recovered.nodes == v1.nodes
    assert recovered.edges == v1.edges
    # No stray temp or backup files remain.
    leftover = [p.name for p in store.output_dir.iterdir() if p.name.startswith(".")]
    assert leftover == []
