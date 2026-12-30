"""Tests for Phase 6A Knowledge Graph schema and invariant validation."""

from __future__ import annotations

import pytest

from multirag.accounting.graph import (
    EdgeType,
    GraphEdge,
    GraphError,
    GraphManifest,
    GraphNode,
    NodeType,
    make_graph_edge_id,
    make_graph_node_id,
    validate_graph_invariants,
)


def _node_record(raw_id: str = "healthcare-v2-row-000001", dv: str = "2") -> GraphNode:
    return GraphNode(
        node_id=make_graph_node_id(NodeType.SOURCE_RECORD, raw_id),
        node_type=NodeType.SOURCE_RECORD,
        dataset_version=dv,
        properties={"source_record_id": raw_id, "row_index": 1},
    )


def _node_doc(raw_id: str = "doc-healthcare-v2-row-000001", dv: str = "2") -> GraphNode:
    return GraphNode(
        node_id=make_graph_node_id(NodeType.DOCUMENT, raw_id),
        node_type=NodeType.DOCUMENT,
        dataset_version=dv,
        properties={"document_id": raw_id},
    )


def _node_occ(
    raw_id: str,
    *,
    entity_type: str = "DIAGNOSIS",
    link_status: str = "CONFIRMED",
    link_method: str = "EXACT_CONTROLLED_VOCAB",
    dv: str = "2",
) -> GraphNode:
    return GraphNode(
        node_id=make_graph_node_id(NodeType.ENTITY_OCCURRENCE, raw_id),
        node_type=NodeType.ENTITY_OCCURRENCE,
        dataset_version=dv,
        properties={
            "occurrence_id": raw_id,
            "entity_type": entity_type,
            "source_record_id": "healthcare-v2-row-000001",
            "source_attribute": "Medical Condition" if entity_type == "DIAGNOSIS" else "Name",
            "mention_index": 0,
            "link_status": link_status,
            "link_method": link_method,
            "link_confidence": 1.0 if link_status == "CONFIRMED" else None,
        },
    )


def _node_entity(
    raw_id: str,
    *,
    entity_type: str = "DIAGNOSIS",
    link_status: str = "CONFIRMED",
    link_method: str = "EXACT_CONTROLLED_VOCAB",
    dv: str = "2",
) -> GraphNode:
    return GraphNode(
        node_id=make_graph_node_id(NodeType.CANONICAL_ENTITY, raw_id),
        node_type=NodeType.CANONICAL_ENTITY,
        dataset_version=dv,
        properties={
            "entity_id": raw_id,
            "entity_type": entity_type,
            "link_status": link_status,
            "link_method": link_method,
            "link_confidence": 1.0 if link_status == "CONFIRMED" else None,
            "occurrence_count": 1,
            "source_record_count": 1,
        },
    )


def test_deterministic_ids_and_forbidden_properties() -> None:
    nid_a = make_graph_node_id(NodeType.DOCUMENT, "doc-1")
    nid_b = make_graph_node_id(NodeType.DOCUMENT, "doc-1")
    assert nid_a == nid_b == "DOCUMENT:doc-1"

    eid_a = make_graph_edge_id(
        EdgeType.GENERATES,
        "SOURCE_RECORD:sr-1",
        "DOCUMENT:doc-1",
    )
    eid_b = make_graph_edge_id(
        EdgeType.GENERATES,
        "SOURCE_RECORD:sr-1",
        "DOCUMENT:doc-1",
    )
    assert eid_a == eid_b

    for forbidden in (
        "original_value",
        "canonical_value",
        "observed_values",
        "patient_name",
        "text",
        "chunk_text",
        "cumulative_exposure",
        "epsilon",
    ):
        with pytest.raises(GraphError, match="Forbidden"):
            GraphNode(
                node_id="DOCUMENT:doc-1",
                node_type=NodeType.DOCUMENT,
                dataset_version="2",
                properties={"document_id": "doc-1", forbidden: "secret"},
            )


def test_patient_and_unsupported_edge_rejection() -> None:
    with pytest.raises(GraphError, match="PATIENT"):
        _node_entity("ENT_PAT_1", entity_type="PATIENT")

    with pytest.raises(GraphError, match="PATIENT"):
        _node_occ("OCC_PAT_1", entity_type="PATIENT", link_status="CONFIRMED")

    with pytest.raises(GraphError, match="Unsupported edge_type"):
        GraphEdge.from_dict(
            {
                "edge_id": "EDGE_BAD",
                "edge_type": "WORKS_AT",
                "source_node_id": "CANONICAL_ENTITY:ENT_DOC_1",
                "target_node_id": "CANONICAL_ENTITY:ENT_HOSP_1",
                "dataset_version": "2",
                "properties": {},
            }
        )

    # Wrong endpoint type rejected.
    with pytest.raises(GraphError, match="source must be"):
        GraphEdge(
            edge_id="EDGE_WRONG",
            edge_type=EdgeType.GENERATES,
            source_node_id="DOCUMENT:doc-1",
            target_node_id="DOCUMENT:doc-2",
            dataset_version="2",
            properties={},
        )


def test_validate_graph_invariants_duplicates_orphans_and_status_isolation() -> None:
    sr = _node_record()
    doc = _node_doc()
    occ_conf = _node_occ("OCC_1", entity_type="DIAGNOSIS", link_status="CONFIRMED")
    ent_prov = _node_entity(
        "ENT_DIAG_1",
        entity_type="DIAGNOSIS",
        link_status="PROVISIONAL",
        link_method="EXACT_NORMALIZED",
    )
    occ_unl = _node_occ(
        "OCC_PAT_1",
        entity_type="PATIENT",
        link_status="UNLINKED",
        link_method="NONE",
    )

    gen = GraphEdge(
        edge_id=make_graph_edge_id(EdgeType.GENERATES, sr.node_id, doc.node_id),
        edge_type=EdgeType.GENERATES,
        source_node_id=sr.node_id,
        target_node_id=doc.node_id,
        dataset_version="2",
        properties={"source_attribute": None},
    )
    validate_graph_invariants([sr, doc], [gen])

    # Duplicate node.
    with pytest.raises(GraphError, match="Duplicate node_id"):
        validate_graph_invariants([sr, sr], [])

    # Duplicate edge.
    with pytest.raises(GraphError, match="Duplicate edge_id"):
        validate_graph_invariants([sr, doc], [gen, gen])

    # Orphan edge.
    with pytest.raises(GraphError, match="Orphan edge"):
        validate_graph_invariants([sr], [gen])

    # CONFIRMED occurrence linked to PROVISIONAL entity rejected.
    bad_link = GraphEdge(
        edge_id="EDGE_BAD_STATUS",
        edge_type=EdgeType.LINKED_TO,
        source_node_id=occ_conf.node_id,
        target_node_id=ent_prov.node_id,
        dataset_version="2",
        properties={"link_status": "PROVISIONAL"},
    )
    with pytest.raises(GraphError, match="isolated"):
        validate_graph_invariants([occ_conf, ent_prov], [bad_link])

    # UNLINKED occurrence cannot link to a canonical entity.
    bad_pat_link = GraphEdge(
        edge_id="EDGE_BAD_PAT",
        edge_type=EdgeType.LINKED_TO,
        source_node_id=occ_unl.node_id,
        target_node_id=ent_prov.node_id,
        dataset_version="2",
        properties={"link_status": "PROVISIONAL"},
    )
    with pytest.raises(GraphError, match="PATIENT"):
        validate_graph_invariants([occ_unl, ent_prov], [bad_pat_link])


def test_graph_manifest_roundtrip_and_counts() -> None:
    manifest = GraphManifest(
        schema_version="1.0.0",
        dataset_version="2",
        built_at="2026-12-29T12:00:00Z",
        node_count=2,
        edge_count=1,
        node_counts_by_type={"SOURCE_RECORD": 1, "DOCUMENT": 1},
        edge_counts_by_type={"GENERATES": 1},
        source_entity_schema_version="1.0.0",
        source_entity_generated_at="2026-12-26T07:27:26Z",
        source_entity_file="healthcare_dataset.csv",
    )
    assert GraphManifest.from_dict(manifest.to_dict()) == manifest

    with pytest.raises(GraphError, match="node_counts_by_type sum"):
        GraphManifest(
            schema_version="1.0.0",
            dataset_version="2",
            built_at="2026-12-29T12:00:00Z",
            node_count=99,
            edge_count=1,
            node_counts_by_type={"SOURCE_RECORD": 1, "DOCUMENT": 1},
            edge_counts_by_type={"GENERATES": 1},
        )
