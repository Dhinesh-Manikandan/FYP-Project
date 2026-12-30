"""Tests for Phase 6D Knowledge Graph query engine, reuse lifecycle, and overlay."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest

from multirag.accounting import (
    DocumentExposureEvent,
    DocumentPrivacyLedger,
    EntityPrivacyLedger,
    InMemoryEntityAttributionResolver,
    JsonlDocumentLedgerStore,
    JsonlEntityLedgerStore,
)
from multirag.accounting.graph import (
    EdgeType,
    GraphError,
    JsonlGraphStore,
    NodeType,
    build_and_save_knowledge_graph,
    load_knowledge_graph,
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
            occurrence_id="OCC_DIAG_2",
            entity_id="ENT_DIAG_1",
            entity_type=EntityType.DIAGNOSIS,
            original_value="Diabetes",
            normalized_value="diabetes",
            source_record_id=r2,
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
            occurrence_count=2,
            source_record_count=2,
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
            ChunkAttributeLink("doc-2-chunk-0001", "doc-2", r2, ("Name", "Medical Condition")),
        ),
    )
    return _FakeEntityStore(records, occurrences, canonicals), index


def test_build_once_load_reuse_and_no_disk_read_during_queries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kg_dir = tmp_path / "knowledge_graph"
    ent_store, doc_index = _synthetic_fixture()

    # Loading before explicit build raises GraphError (no silent rebuild).
    with pytest.raises(GraphError, match="Missing persisted graph"):
        load_knowledge_graph(kg_dir)

    built_kg = build_and_save_knowledge_graph(
        ent_store, doc_index, kg_dir, dataset_version="2", built_at=UTC_T0
    )

    # Subsequent startup loads persisted graph without rebuilding.
    reloaded_kg = load_knowledge_graph(
        kg_dir,
        expected_dataset_version="2",
        expected_source_entity_generated_at="2026-12-29T10:00:00+00:00",
    )
    assert reloaded_kg.manifest == built_kg.manifest
    assert reloaded_kg.node_count == built_kg.node_count
    assert reloaded_kg.edge_count == built_kg.edge_count

    # Queries must NOT reload or touch JSONL files on disk.
    def _forbid_disk_load(*_args, **_kwargs):
        raise AssertionError("Graph query attempted to read JSONL from disk")

    monkeypatch.setattr(JsonlGraphStore, "load", _forbid_disk_load)

    for kg in (built_kg, reloaded_kg):
        assert kg.documents_for_entity("ENT_DIAG_1") == ("doc-1", "doc-2")
        assert kg.chunks_for_entity("ENT_DIAG_1") == (
            "doc-1-chunk-0001",
            "doc-2-chunk-0001",
        )
        assert kg.chunks_for_entity("ENT_DOC_1") == ("doc-1-chunk-0002",)
        assert kg.source_records_for_entity("ENT_DIAG_1") == (
            "healthcare-v2-row-000001",
            "healthcare-v2-row-000002",
        )
        assert len(kg.occurrences_for_entity("ENT_DIAG_1")) == 2
        assert {
            n.raw_id for n in kg.entities_for_document("doc-1")
        } == {"ENT_DIAG_1", "ENT_DOC_1"}
        assert {
            n.raw_id for n in kg.entities_for_document("doc-1", link_status="CONFIRMED")
        } == {"ENT_DIAG_1"}
        assert {
            n.raw_id for n in kg.entities_for_document("doc-1", link_status="PROVISIONAL")
        } == {"ENT_DOC_1"}
        assert [n.raw_id for n in kg.entities_for_chunk("doc-1-chunk-0001")] == [
            "ENT_DIAG_1"
        ]
        assert [n.raw_id for n in kg.entities_for_chunk("doc-1-chunk-0002")] == [
            "ENT_DOC_1"
        ]
        # Reverse/forward neighbors.
        assert kg.get_node("doc-1", node_type=NodeType.DOCUMENT) is not None
        assert len(
            kg.neighbors(
                "DOCUMENT:doc-1", edge_type=EdgeType.CONTAINS, direction="out"
            )
        ) == 2
        # Inferred co-occurrence explicitly labeled.
        co = kg.co_occurring_entities("ENT_DIAG_1")
        assert len(co) == 1
        assert co[0].entity_id == "ENT_DOC_1"
        assert co[0].link_status == "PROVISIONAL"
        assert co[0].is_inferred is True
        assert co[0].relationship_kind == "co_occurs_in_source_record"
        assert co[0].shared_source_record_ids == ("healthcare-v2-row-000001",)


def test_read_only_privacy_overlay_reads_live_ledgers(tmp_path: Path) -> None:
    kg_dir = tmp_path / "knowledge_graph"
    ent_store, doc_index = _synthetic_fixture()
    kg = build_and_save_knowledge_graph(
        ent_store, doc_index, kg_dir, dataset_version="2", built_at=UTC_T0
    )

    doc_store = JsonlDocumentLedgerStore(tmp_path / "document_ledger")
    doc_ledger = DocumentPrivacyLedger(doc_store, clock=lambda: UTC_T0)
    r1 = "healthcare-v2-row-000001"
    e_diag = DocumentExposureEvent(
        event_id="EVT_1",
        sequence_number=1,
        recorded_at=UTC_T0,
        dataset_version="2",
        document_id="doc-1",
        source_record_id=r1,
        chunk_id="doc-1-chunk-0001",
        attribute="Medical Condition",
        applied_action="ALLOW",
        released_in_response=True,
        value_was_missing=False,
    )
    e_doc = DocumentExposureEvent(
        event_id="EVT_2",
        sequence_number=2,
        recorded_at=UTC_T0,
        dataset_version="2",
        document_id="doc-1",
        source_record_id=r1,
        chunk_id="doc-1-chunk-0002",
        attribute="Doctor",
        applied_action="GENERALIZE",
        released_in_response=True,
        value_was_missing=False,
    )
    doc_store.append_events([e_diag, e_doc])

    resolver = InMemoryEntityAttributionResolver(
        dataset_version="2",
        occurrences=[
            {
                "occurrence_id": "OCC_DIAG_1",
                "entity_id": "ENT_DIAG_1",
                "entity_type": "DIAGNOSIS",
                "source_record_id": r1,
                "source_attribute": "Medical Condition",
                "link_status": "CONFIRMED",
                "link_method": "EXACT_CONTROLLED_VOCAB",
            },
            {
                "occurrence_id": "OCC_DOC_1",
                "entity_id": "ENT_DOC_1",
                "entity_type": "DOCTOR",
                "source_record_id": r1,
                "source_attribute": "Doctor",
                "link_status": "PROVISIONAL",
                "link_method": "EXACT_NORMALIZED",
            },
        ],
    )
    ent_ledger = EntityPrivacyLedger(
        JsonlEntityLedgerStore(tmp_path / "entity_ledger"), resolver, clock=lambda: UTC_T0
    )
    ent_ledger.replay_from_document_store(doc_store)

    doc_state = kg.get_privacy_overlay(
        "DOCUMENT:doc-1", document_ledger=doc_ledger, entity_ledger=ent_ledger
    )
    assert doc_state.released_event_count == 2

    diag_state = kg.get_privacy_overlay(
        "CANONICAL_ENTITY:ENT_DIAG_1",
        document_ledger=doc_ledger,
        entity_ledger=ent_ledger,
    )
    assert diag_state.link_status == "CONFIRMED"
    assert diag_state.released_event_count == 1

    prov_state = kg.get_privacy_overlay(
        "CANONICAL_ENTITY:ENT_DOC_1",
        document_ledger=doc_ledger,
        entity_ledger=ent_ledger,
    )
    assert prov_state.link_status == "PROVISIONAL"
    assert prov_state.released_event_count == 1

    # Confirm unknown node raises GraphError.
    with pytest.raises(GraphError, match="Unknown graph node_id"):
        kg.get_privacy_overlay("DOCUMENT:does-not-exist", document_ledger=doc_ledger)
