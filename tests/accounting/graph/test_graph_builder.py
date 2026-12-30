"""Tests for Phase 6B deterministic Knowledge Graph builder."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pytest

from multirag.accounting.graph.graph_builder import build_knowledge_graph
from multirag.accounting.graph.graph_schema import (
    EdgeType,
    GraphError,
    NodeType,
)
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

UTC_T0 = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class _FakeManifest:
    schema_version: str = "1.0.0"
    generated_at: str = "2026-12-29T10:00:00+00:00"
    source_file: str = "synthetic.csv"


class _FakeEntityStore:
    def __init__(
        self,
        records: tuple[SourceRecord, ...],
        occurrences: tuple[EntityOccurrence, ...],
        canonical_entities: tuple[CanonicalEntity, ...],
        manifest: _FakeManifest | None = None,
    ) -> None:
        self._records = records
        self._occurrences = occurrences
        self._canonical_entities = canonical_entities
        self._manifest = manifest or _FakeManifest()

    def load_records(self) -> tuple[SourceRecord, ...]:
        return self._records

    def load_occurrences(self) -> tuple[EntityOccurrence, ...]:
        return self._occurrences

    def load_canonical_entities(self) -> tuple[CanonicalEntity, ...]:
        return self._canonical_entities

    def load_manifest(self) -> _FakeManifest:
        return self._manifest


def _synthetic_fixture(
    *,
    include_attr_mapping: bool = True,
) -> tuple[_FakeEntityStore, EntityDocumentIndex]:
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
    doc_links = (
        RecordDocumentLink(r1, "doc-1"),
        RecordDocumentLink(r2, "doc-2"),
    )
    chunk_links = (
        DocumentChunkLink("doc-1", "doc-1-chunk-0001", 1, r1),
        DocumentChunkLink("doc-1", "doc-1-chunk-0002", 2, r1),
        DocumentChunkLink("doc-2", "doc-2-chunk-0001", 1, r2),
    )
    attr_links = (
        (
            ChunkAttributeLink("doc-1-chunk-0001", "doc-1", r1, ("Name", "Medical Condition")),
            ChunkAttributeLink("doc-1-chunk-0002", "doc-1", r1, ("Doctor",)),
            ChunkAttributeLink("doc-2-chunk-0001", "doc-2", r2, ("Name",)),
        )
        if include_attr_mapping
        else None
    )
    index = EntityDocumentIndex(doc_links, chunk_links, chunk_attribute_links=attr_links)
    return _FakeEntityStore(records, occurrences, canonicals), index


def test_build_knowledge_graph_deterministic_and_privacy_safe() -> None:
    store, index = _synthetic_fixture()
    res1 = build_knowledge_graph(
        store, index, dataset_version="2", require_attribute_match=True, built_at=UTC_T0
    )
    res2 = build_knowledge_graph(
        store, index, dataset_version="2", require_attribute_match=True, built_at=UTC_T0
    )
    assert res1.nodes == res2.nodes
    assert res1.edges == res2.edges
    assert res1.manifest == res2.manifest

    # Counts: 2 SOURCE_RECORD + 2 DOCUMENT + 3 CHUNK + 4 OCC + 2 CANONICAL = 13 nodes.
    assert res1.manifest.node_count == 13
    # Zero canonical PATIENT nodes.
    canonical_nodes = [n for n in res1.nodes if n.node_type == NodeType.CANONICAL_ENTITY]
    assert {n.properties["entity_type"] for n in canonical_nodes} == {"DIAGNOSIS", "DOCTOR"}
    # Only the 5 approved edge types.
    assert {e.edge_type for e in res1.edges} == {
        EdgeType.GENERATES,
        EdgeType.CONTAINS,
        EdgeType.HAS_OCCURRENCE,
        EdgeType.LINKED_TO,
        EdgeType.MENTIONS_OCCURRENCE,
    }
    # Zero LINKED_TO edges for PATIENT occurrences.
    linked_sources = {e.source_node_id for e in res1.edges if e.edge_type == EdgeType.LINKED_TO}
    assert linked_sources == {"ENTITY_OCCURRENCE:OCC_DIAG_1", "ENTITY_OCCURRENCE:OCC_DOC_1"}
    # Attribute-scoped MENTIONS_OCCURRENCE: Doctor maps only to chunk-0002.
    doc_mentions = [
        e.source_node_id
        for e in res1.edges
        if e.edge_type == EdgeType.MENTIONS_OCCURRENCE
        and e.target_node_id == "ENTITY_OCCURRENCE:OCC_DOC_1"
    ]
    assert doc_mentions == ["CHUNK:doc-1-chunk-0002"]

    # Zero sensitive raw/canonical/observed values serialized.
    serialized = " ".join(str(n.to_dict()) for n in res1.nodes)
    for forbidden in ("Secret Person", "Diabetes", "Dr. Syn", "diabetes", "dr. syn"):
        assert forbidden not in serialized


def test_builder_rejects_missing_attr_mapping_and_snapshot_mismatch() -> None:
    store, index_no_attr = _synthetic_fixture(include_attr_mapping=False)
    with pytest.raises(GraphError, match="Attribute-to-chunk"):
        build_knowledge_graph(
            store, index_no_attr, dataset_version="2", require_attribute_match=True
        )

    # Dataset version mismatch fails closed.
    _, index = _synthetic_fixture()
    with pytest.raises(GraphError, match="dataset_version"):
        build_knowledge_graph(store, index, dataset_version="3")

    # Mismatched source record IDs between entity_store and document_index fail closed.
    extra_rec_store = _FakeEntityStore(
        records=(
            *store.load_records(),
            SourceRecord("healthcare-v2-row-000099", 99, "syn.csv", "hash99", {}),
        ),
        occurrences=store.load_occurrences(),
        canonical_entities=store.load_canonical_entities(),
    )
    with pytest.raises(GraphError, match="Incompatible source snapshots"):
        build_knowledge_graph(extra_rec_store, index, dataset_version="2")
