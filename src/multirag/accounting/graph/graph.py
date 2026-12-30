"""Read-only adjacency-based Knowledge Graph query engine (Stage 6D).

Lifecycle:
- Build once explicitly via ``build_and_save_knowledge_graph(...)`` or
  ``py -m multirag.accounting.graph.graph_builder``.
- Load once at application startup via ``load_knowledge_graph(...)``.
- Reuse the returned in-memory ``KnowledgeGraph`` for all subsequent queries
  (zero disk reads during queries, zero silent rebuilds).

Design invariants:
- Pure Python standard-library forward and reverse adjacency indexes.
- Public query APIs never mutate graph state.
- ``co_occurring_entities()`` explicitly labels inferred relationships with
  ``is_inferred=True`` and ``relationship_kind="co_occurs_in_source_record"``.
- Optional ``get_privacy_overlay()`` reads live exposure state directly from
  the authoritative Document/Entity Privacy Ledgers without copying or
  calculating exposure inside the graph.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .graph_builder import GraphBuildResult, build_knowledge_graph
from .graph_schema import (
    EdgeType,
    GraphEdge,
    GraphError,
    GraphManifest,
    GraphNode,
    NodeType,
    make_graph_node_id,
    validate_graph_invariants,
)
from .graph_storage import JsonlGraphStore


@dataclass(frozen=True)
class CoOccurrenceRelation:
    """Explicitly labeled inferred co-occurrence over shared source records.

    NOT a factual relationship such as ``WORKS_AT``, ``HAS_DIAGNOSIS``, or
    ``TAKES``.
    """

    entity_id: str
    entity_type: str
    link_status: str
    shared_source_record_ids: tuple[str, ...]
    relationship_kind: str = "co_occurs_in_source_record"
    is_inferred: bool = True


class KnowledgeGraph:
    """Immutable, in-memory adjacency-indexed Knowledge Graph query engine."""

    def __init__(self, build_result: GraphBuildResult) -> None:
        validate_graph_invariants(build_result.nodes, build_result.edges)
        self._manifest: GraphManifest = build_result.manifest
        self._nodes: dict[str, GraphNode] = {
            node.node_id: node for node in build_result.nodes
        }
        out_edges: dict[str, list[GraphEdge]] = defaultdict(list)
        in_edges: dict[str, list[GraphEdge]] = defaultdict(list)
        for edge in build_result.edges:
            out_edges[edge.source_node_id].append(edge)
            in_edges[edge.target_node_id].append(edge)

        self._out_edges: dict[str, tuple[GraphEdge, ...]] = {
            nid: tuple(sorted(items, key=lambda e: (e.edge_type.value, e.target_node_id, e.edge_id)))
            for nid, items in out_edges.items()
        }
        self._in_edges: dict[str, tuple[GraphEdge, ...]] = {
            nid: tuple(sorted(items, key=lambda e: (e.edge_type.value, e.source_node_id, e.edge_id)))
            for nid, items in in_edges.items()
        }

    @property
    def manifest(self) -> GraphManifest:
        return self._manifest

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return sum(len(items) for items in self._out_edges.values())

    def _resolve_node_id(
        self,
        node_id: str,
        node_type: NodeType | None = None,
    ) -> str:
        if node_type is not None and not node_id.startswith(f"{node_type.value}:"):
            return make_graph_node_id(node_type, node_id)
        return node_id

    def get_node(
        self,
        node_id: str,
        *,
        node_type: NodeType | None = None,
    ) -> GraphNode | None:
        """Return the ``GraphNode`` matching ``node_id`` (or ``None`` if absent)."""
        return self._nodes.get(self._resolve_node_id(node_id, node_type))

    def neighbors(
        self,
        node_id: str,
        *,
        edge_type: EdgeType | None = None,
        direction: str = "out",
        node_type: NodeType | None = None,
    ) -> tuple[GraphNode, ...]:
        """Return deterministic neighbor nodes along ``out``, ``in``, or ``both`` edges."""
        if direction not in ("out", "in", "both"):
            raise ValueError(
                f"direction must be 'out', 'in', or 'both', got {direction!r}."
            )
        resolved_id = self._resolve_node_id(node_id, node_type)
        if resolved_id not in self._nodes:
            return ()

        neighbor_ids: set[str] = set()
        if direction in ("out", "both"):
            for edge in self._out_edges.get(resolved_id, ()):
                if edge_type is None or edge.edge_type == edge_type:
                    neighbor_ids.add(edge.target_node_id)
        if direction in ("in", "both"):
            for edge in self._in_edges.get(resolved_id, ()):
                if edge_type is None or edge.edge_type == edge_type:
                    neighbor_ids.add(edge.source_node_id)

        return tuple(self._nodes[nid] for nid in sorted(neighbor_ids))

    def occurrences_for_entity(self, entity_id: str) -> tuple[GraphNode, ...]:
        """Return ``ENTITY_OCCURRENCE`` nodes linked to canonical/provisional ``entity_id``."""
        ent_nid = self._resolve_node_id(entity_id, NodeType.CANONICAL_ENTITY)
        return self.neighbors(ent_nid, edge_type=EdgeType.LINKED_TO, direction="in")

    def source_records_for_entity(self, entity_id: str) -> tuple[str, ...]:
        """Return sorted unique ``source_record_id`` values referencing ``entity_id``."""
        record_ids: set[str] = set()
        for occ_node in self.occurrences_for_entity(entity_id):
            for rec_node in self.neighbors(
                occ_node.node_id,
                edge_type=EdgeType.HAS_OCCURRENCE,
                direction="in",
            ):
                record_ids.add(rec_node.raw_id)
        return tuple(sorted(record_ids))

    def documents_for_entity(self, entity_id: str) -> tuple[str, ...]:
        """Return sorted unique ``document_id`` values referencing ``entity_id``."""
        doc_ids: set[str] = set()
        for rec_id in self.source_records_for_entity(entity_id):
            rec_nid = make_graph_node_id(NodeType.SOURCE_RECORD, rec_id)
            for doc_node in self.neighbors(
                rec_nid,
                edge_type=EdgeType.GENERATES,
                direction="out",
            ):
                doc_ids.add(doc_node.raw_id)
        return tuple(sorted(doc_ids))

    def chunks_for_entity(self, entity_id: str) -> tuple[str, ...]:
        """Return unique ``chunk_id`` values containing ``entity_id`` ordered stably."""
        chunk_nodes: dict[str, GraphNode] = {}
        for occ_node in self.occurrences_for_entity(entity_id):
            for chunk_node in self.neighbors(
                occ_node.node_id,
                edge_type=EdgeType.MENTIONS_OCCURRENCE,
                direction="in",
            ):
                chunk_nodes[chunk_node.raw_id] = chunk_node
        ordered = sorted(
            chunk_nodes.values(),
            key=lambda n: (
                str(n.properties.get("document_id", "")),
                int(n.properties.get("chunk_index", 0)),
                n.raw_id,
            ),
        )
        return tuple(node.raw_id for node in ordered)

    def entities_for_document(
        self,
        document_id: str,
        *,
        link_status: str | None = None,
    ) -> tuple[GraphNode, ...]:
        """Return ``CANONICAL_ENTITY`` nodes referenced by ``document_id``."""
        doc_nid = self._resolve_node_id(document_id, NodeType.DOCUMENT)
        if doc_nid not in self._nodes:
            return ()
        ent_nodes: dict[str, GraphNode] = {}
        for rec_node in self.neighbors(
            doc_nid, edge_type=EdgeType.GENERATES, direction="in"
        ):
            for occ_node in self.neighbors(
                rec_node.node_id, edge_type=EdgeType.HAS_OCCURRENCE, direction="out"
            ):
                for ent_node in self.neighbors(
                    occ_node.node_id, edge_type=EdgeType.LINKED_TO, direction="out"
                ):
                    if (
                        link_status is None
                        or ent_node.properties.get("link_status") == link_status
                    ):
                        ent_nodes[ent_node.node_id] = ent_node
        return tuple(ent_nodes[nid] for nid in sorted(ent_nodes))

    def entities_for_chunk(
        self,
        chunk_id: str,
        *,
        link_status: str | None = None,
    ) -> tuple[GraphNode, ...]:
        """Return ``CANONICAL_ENTITY`` nodes mentioned by ``chunk_id`` (column provenance)."""
        chunk_nid = self._resolve_node_id(chunk_id, NodeType.CHUNK)
        if chunk_nid not in self._nodes:
            return ()
        ent_nodes: dict[str, GraphNode] = {}
        for occ_node in self.neighbors(
            chunk_nid, edge_type=EdgeType.MENTIONS_OCCURRENCE, direction="out"
        ):
            for ent_node in self.neighbors(
                occ_node.node_id, edge_type=EdgeType.LINKED_TO, direction="out"
            ):
                if (
                    link_status is None
                    or ent_node.properties.get("link_status") == link_status
                ):
                    ent_nodes[ent_node.node_id] = ent_node
        return tuple(ent_nodes[nid] for nid in sorted(ent_nodes))

    def co_occurring_entities(
        self,
        entity_id: str,
        *,
        link_status: str | None = None,
    ) -> tuple[CoOccurrenceRelation, ...]:
        """Return inferred entity co-occurrences sharing source record(s).

        Results are explicitly marked ``is_inferred=True`` and
        ``relationship_kind="co_occurs_in_source_record"``. Does NOT assert
        employment, diagnosis ownership, or treatment relationships.
        """
        ent_nid = self._resolve_node_id(entity_id, NodeType.CANONICAL_ENTITY)
        if ent_nid not in self._nodes:
            return ()
        shared: dict[str, set[str]] = defaultdict(set)
        for rec_id in self.source_records_for_entity(ent_nid):
            rec_nid = make_graph_node_id(NodeType.SOURCE_RECORD, rec_id)
            for occ_node in self.neighbors(
                rec_nid, edge_type=EdgeType.HAS_OCCURRENCE, direction="out"
            ):
                for other_node in self.neighbors(
                    occ_node.node_id, edge_type=EdgeType.LINKED_TO, direction="out"
                ):
                    if other_node.node_id == ent_nid:
                        continue
                    if (
                        link_status is not None
                        and other_node.properties.get("link_status") != link_status
                    ):
                        continue
                    shared[other_node.node_id].add(rec_id)

        relations: list[CoOccurrenceRelation] = []
        for other_nid in sorted(shared):
            other = self._nodes[other_nid]
            relations.append(
                CoOccurrenceRelation(
                    entity_id=other.raw_id,
                    entity_type=str(other.properties["entity_type"]),
                    link_status=str(other.properties["link_status"]),
                    shared_source_record_ids=tuple(sorted(shared[other_nid])),
                    relationship_kind="co_occurs_in_source_record",
                    is_inferred=True,
                )
            )
        return tuple(relations)

    def get_privacy_overlay(
        self,
        node_id: str,
        *,
        document_ledger: Any = None,
        entity_ledger: Any = None,
    ) -> Any:
        """Read-only live ledger lookup for a graph node (never copies state)."""
        node = self.get_node(node_id)
        if node is None:
            raise GraphError(f"Unknown graph node_id: {node_id!r}.")
        dv = node.dataset_version
        if node.node_type == NodeType.DOCUMENT:
            if document_ledger is None:
                return None
            return document_ledger.get_document_state(node.raw_id, dataset_version=dv)
        if node.node_type == NodeType.CANONICAL_ENTITY:
            if entity_ledger is None:
                return None
            status = node.properties["link_status"]
            if status == "CONFIRMED":
                return entity_ledger.get_entity_state(node.raw_id, dataset_version=dv)
            return entity_ledger.get_provisional_state(node.raw_id, dataset_version=dv)
        if node.node_type == NodeType.ENTITY_OCCURRENCE:
            if entity_ledger is None:
                return None
            status = node.properties["link_status"]
            if status in ("AMBIGUOUS", "UNLINKED"):
                return entity_ledger.get_occurrence_state(
                    node.raw_id, dataset_version=dv, link_status=status
                )
            return None
        return None


def load_knowledge_graph(
    graph_dir: str | Path,
    *,
    expected_dataset_version: str | None = None,
    expected_source_entity_generated_at: str | None = None,
    expected_schema_version: str | None = None,
) -> KnowledgeGraph:
    """Load and validate an existing persisted Knowledge Graph without rebuilding."""
    store = JsonlGraphStore(graph_dir)
    result = store.load(
        expected_dataset_version=expected_dataset_version,
        expected_source_entity_generated_at=expected_source_entity_generated_at,
        expected_schema_version=expected_schema_version,
    )
    return KnowledgeGraph(result)


def build_and_save_knowledge_graph(
    entity_store: Any,
    document_index: Any,
    output_dir: str | Path,
    *,
    dataset_version: str,
    require_attribute_match: bool = True,
    record_id_prefix: str | None = None,
    built_at: str | datetime | None = None,
) -> KnowledgeGraph:
    """Explicitly build, validate, persist, and return a ``KnowledgeGraph``."""
    result = build_knowledge_graph(
        entity_store,
        document_index,
        dataset_version=dataset_version,
        require_attribute_match=require_attribute_match,
        record_id_prefix=record_id_prefix,
        built_at=built_at,
    )
    store = JsonlGraphStore(output_dir)
    store.save(result)
    return KnowledgeGraph(result)
