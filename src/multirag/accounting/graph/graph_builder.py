"""Deterministic Knowledge Graph builder (Stage 6B).

Constructs a validated, privacy-minimized Knowledge Graph from existing
Member 3 entity artifacts (``EntityStore``) and Member 1/3 mapping artifacts
(``EntityDocumentIndex``).

Guarantees:
- Only builds the 5 approved node types and 5 direct edge types.
- Never persists ``original_value``, ``canonical_value``, ``observed_values``,
  ``normalized_value``, patient names, chunk text, or exposure counters.
- Enforces source-snapshot parity between entity records and document manifests.
- Requires attribute-level chunk provenance for ``MENTIONS_OCCURRENCE`` when
  ``require_attribute_match=True``.
- Never infers ``HAS_DIAGNOSIS``, ``TAKES``, or ``WORKS_AT`` edges.
- Never creates ``CANONICAL_ENTITY`` nodes for ``PATIENT``, ``AMBIGUOUS``, or
  ``UNLINKED`` entries.

Explicit CLI build / rebuild:
    py -m multirag.accounting.graph.graph_builder \\
        --entities-dir data/artifacts/entities \\
        --document-manifest data/processed/document_manifest.csv \\
        --chunk-manifest data/processed/chunk_manifest.csv \\
        --chunk-attributes data/processed/chunk_attributes.jsonl \\
        --output-dir data/artifacts/knowledge_graph \\
        --dataset-version 2
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .graph_schema import (
    GRAPH_SCHEMA_VERSION,
    EdgeType,
    GraphEdge,
    GraphError,
    GraphManifest,
    GraphNode,
    NodeType,
    make_graph_edge_id,
    make_graph_node_id,
    normalize_utc_timestamp,
    require_non_empty_str,
    validate_graph_invariants,
)

_SNAPSHOT_PREFIX_RE = re.compile(r"^healthcare-v([^-\s]+)-row-\d+$")


@dataclass(frozen=True)
class GraphBuildResult:
    """Validated output of deterministic Knowledge Graph construction."""

    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    manifest: GraphManifest


def _enum_or_str(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _check_dataset_version_consistency(
    *,
    records: tuple[Any, ...],
    entity_manifest: Any,
    dataset_version: str,
    record_id_prefix: str | None,
) -> None:
    manifest_dv = getattr(entity_manifest, "dataset_version", None)
    if manifest_dv is not None:
        if str(manifest_dv) != dataset_version:
            raise GraphError(
                f"Entity manifest dataset_version mismatch: expected "
                f"{dataset_version!r}, got {manifest_dv!r}."
            )
        return

    if not records:
        raise GraphError(
            "Cannot verify dataset_version: entity store is empty and manifest "
            "lacks dataset_version."
        )

    for rec in records:
        rec_id = rec.source_record_id
        if record_id_prefix is not None:
            if not rec_id.startswith(record_id_prefix):
                raise GraphError(
                    f"Source record ID {rec_id!r} does not match expected prefix "
                    f"{record_id_prefix!r}."
                )
        else:
            match = _SNAPSHOT_PREFIX_RE.match(rec_id)
            if match is None or match.group(1) != dataset_version:
                raise GraphError(
                    f"Source record ID {rec_id!r} does not match expected "
                    f"dataset_version={dataset_version!r}."
                )


def build_knowledge_graph(
    entity_store: Any,
    document_index: Any,
    *,
    dataset_version: str,
    require_attribute_match: bool = True,
    record_id_prefix: str | None = None,
    built_at: str | datetime | None = None,
) -> GraphBuildResult:
    """Deterministically build and validate a privacy-safe Knowledge Graph.

    Raises ``GraphError`` if source snapshots disagree, required attribute-to-chunk
    provenance is missing (when ``require_attribute_match=True``), or any graph
    invariant fails.
    """
    clean_version = require_non_empty_str(dataset_version, "dataset_version")
    timestamp = normalize_utc_timestamp(
        built_at if built_at is not None else datetime.now(timezone.utc),
        "built_at",
    )

    if require_attribute_match and not getattr(
        document_index, "has_attribute_mapping", False
    ):
        raise GraphError(
            "Attribute-to-chunk provenance mapping is required when "
            "require_attribute_match=True, but document_index has none loaded."
        )

    entity_manifest = entity_store.load_manifest()
    records = tuple(entity_store.load_records())
    occurrences = tuple(entity_store.load_occurrences())
    canonical_entities = tuple(entity_store.load_canonical_entities())

    _check_dataset_version_consistency(
        records=records,
        entity_manifest=entity_manifest,
        dataset_version=clean_version,
        record_id_prefix=record_id_prefix,
    )

    entity_record_ids = {rec.source_record_id for rec in records}
    index_record_ids = set(document_index.source_record_ids)
    if entity_record_ids != index_record_ids:
        entity_only = len(entity_record_ids - index_record_ids)
        index_only = len(index_record_ids - entity_record_ids)
        raise GraphError(
            "Incompatible source snapshots between entity_store and document_index: "
            f"{entity_only} entity-only record ID(s), {index_only} manifest-only record ID(s)."
        )

    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    seen_nodes: set[str] = set()
    seen_edges: set[str] = set()

    def add_node(node: GraphNode) -> None:
        if node.node_id in seen_nodes:
            raise GraphError(f"Duplicate node_id detected during build: {node.node_id!r}.")
        seen_nodes.add(node.node_id)
        nodes.append(node)

    def add_edge(edge: GraphEdge) -> None:
        if edge.edge_id in seen_edges:
            return
        seen_edges.add(edge.edge_id)
        edges.append(edge)

    # 1. SOURCE_RECORD nodes (no raw metadata / cell values).
    for rec in records:
        add_node(
            GraphNode(
                node_id=make_graph_node_id(NodeType.SOURCE_RECORD, rec.source_record_id),
                node_type=NodeType.SOURCE_RECORD,
                dataset_version=clean_version,
                properties={
                    "source_record_id": rec.source_record_id,
                    "row_index": rec.row_index,
                    "source_file": rec.source_file,
                    "source_row_hash": rec.source_row_hash,
                },
            )
        )

    # 2. DOCUMENT nodes and GENERATES edges.
    doc_ids_seen: set[str] = set()
    for link in document_index.record_document_links:
        doc_nid = make_graph_node_id(NodeType.DOCUMENT, link.document_id)
        if link.document_id not in doc_ids_seen:
            doc_ids_seen.add(link.document_id)
            add_node(
                GraphNode(
                    node_id=doc_nid,
                    node_type=NodeType.DOCUMENT,
                    dataset_version=clean_version,
                    properties={"document_id": link.document_id},
                )
            )
        src_nid = make_graph_node_id(NodeType.SOURCE_RECORD, link.source_record_id)
        qualifier = link.source_attribute or ""
        add_edge(
            GraphEdge(
                edge_id=make_graph_edge_id(
                    EdgeType.GENERATES, src_nid, doc_nid, qualifier
                ),
                edge_type=EdgeType.GENERATES,
                source_node_id=src_nid,
                target_node_id=doc_nid,
                dataset_version=clean_version,
                properties={"source_attribute": link.source_attribute},
            )
        )

    # 3. CHUNK nodes and CONTAINS edges (column names only, no prose).
    has_attr_map = bool(getattr(document_index, "has_attribute_mapping", False))
    for clink in document_index.document_chunk_links:
        chunk_nid = make_graph_node_id(NodeType.CHUNK, clink.chunk_id)
        doc_nid = make_graph_node_id(NodeType.DOCUMENT, clink.document_id)
        attrs = (
            tuple(document_index.attributes_for_chunk(clink.chunk_id))
            if has_attr_map
            else ()
        )
        add_node(
            GraphNode(
                node_id=chunk_nid,
                node_type=NodeType.CHUNK,
                dataset_version=clean_version,
                properties={
                    "chunk_id": clink.chunk_id,
                    "document_id": clink.document_id,
                    "chunk_index": clink.chunk_index,
                    "source_record_id": clink.source_record_id,
                    "source_attributes": attrs,
                },
            )
        )
        add_edge(
            GraphEdge(
                edge_id=make_graph_edge_id(EdgeType.CONTAINS, doc_nid, chunk_nid),
                edge_type=EdgeType.CONTAINS,
                source_node_id=doc_nid,
                target_node_id=chunk_nid,
                dataset_version=clean_version,
                properties={"chunk_index": clink.chunk_index},
            )
        )

    # 4. CANONICAL_ENTITY nodes (never PATIENT; no canonical_value / observed_values).
    for ent in canonical_entities:
        ent_type = _enum_or_str(ent.entity_type)
        link_status = _enum_or_str(ent.link_status)
        link_method = _enum_or_str(ent.link_method)
        add_node(
            GraphNode(
                node_id=make_graph_node_id(NodeType.CANONICAL_ENTITY, ent.entity_id),
                node_type=NodeType.CANONICAL_ENTITY,
                dataset_version=clean_version,
                properties={
                    "entity_id": ent.entity_id,
                    "entity_type": ent_type,
                    "link_status": link_status,
                    "link_method": link_method,
                    "link_confidence": ent.link_confidence,
                    "occurrence_count": ent.occurrence_count,
                    "source_record_count": ent.source_record_count,
                },
            )
        )

    # 5. ENTITY_OCCURRENCE nodes + HAS_OCCURRENCE + LINKED_TO + MENTIONS_OCCURRENCE.
    provenance_basis = "chunk_attribute" if has_attr_map else "document_fallback"
    for occ in occurrences:
        occ_nid = make_graph_node_id(NodeType.ENTITY_OCCURRENCE, occ.occurrence_id)
        src_nid = make_graph_node_id(NodeType.SOURCE_RECORD, occ.source_record_id)
        ent_type = _enum_or_str(occ.entity_type)
        link_status = _enum_or_str(occ.link_status)
        link_method = _enum_or_str(occ.link_method)
        add_node(
            GraphNode(
                node_id=occ_nid,
                node_type=NodeType.ENTITY_OCCURRENCE,
                dataset_version=clean_version,
                properties={
                    "occurrence_id": occ.occurrence_id,
                    "entity_type": ent_type,
                    "source_record_id": occ.source_record_id,
                    "source_attribute": occ.source_attribute,
                    "mention_index": occ.mention_index,
                    "link_status": link_status,
                    "link_method": link_method,
                    "link_confidence": occ.link_confidence,
                },
            )
        )
        add_edge(
            GraphEdge(
                edge_id=make_graph_edge_id(
                    EdgeType.HAS_OCCURRENCE,
                    src_nid,
                    occ_nid,
                    f"{occ.source_attribute}:{occ.mention_index}",
                ),
                edge_type=EdgeType.HAS_OCCURRENCE,
                source_node_id=src_nid,
                target_node_id=occ_nid,
                dataset_version=clean_version,
                properties={
                    "source_attribute": occ.source_attribute,
                    "mention_index": occ.mention_index,
                },
            )
        )
        if occ.entity_id is not None:
            ent_nid = make_graph_node_id(NodeType.CANONICAL_ENTITY, occ.entity_id)
            add_edge(
                GraphEdge(
                    edge_id=make_graph_edge_id(EdgeType.LINKED_TO, occ_nid, ent_nid),
                    edge_type=EdgeType.LINKED_TO,
                    source_node_id=occ_nid,
                    target_node_id=ent_nid,
                    dataset_version=clean_version,
                    properties={
                        "link_status": link_status,
                        "link_method": link_method,
                        "link_confidence": occ.link_confidence,
                    },
                )
            )
        for chunk_id in document_index.chunks_for_occurrence(
            occ, require_attribute_match=require_attribute_match
        ):
            chunk_nid = make_graph_node_id(NodeType.CHUNK, chunk_id)
            add_edge(
                GraphEdge(
                    edge_id=make_graph_edge_id(
                        EdgeType.MENTIONS_OCCURRENCE,
                        chunk_nid,
                        occ_nid,
                        occ.source_attribute,
                    ),
                    edge_type=EdgeType.MENTIONS_OCCURRENCE,
                    source_node_id=chunk_nid,
                    target_node_id=occ_nid,
                    dataset_version=clean_version,
                    properties={
                        "source_attribute": occ.source_attribute,
                        "provenance_basis": provenance_basis,
                    },
                )
            )

    # Sort deterministically by ID so repeated rebuilds produce identical outputs.
    sorted_nodes = tuple(sorted(nodes, key=lambda n: n.node_id))
    sorted_edges = tuple(sorted(edges, key=lambda e: e.edge_id))

    validate_graph_invariants(sorted_nodes, sorted_edges)

    node_counts = dict(sorted(Counter(n.node_type.value for n in sorted_nodes).items()))
    edge_counts = dict(sorted(Counter(e.edge_type.value for e in sorted_edges).items()))
    manifest = GraphManifest(
        schema_version=GRAPH_SCHEMA_VERSION,
        dataset_version=clean_version,
        built_at=timestamp,
        node_count=len(sorted_nodes),
        edge_count=len(sorted_edges),
        node_counts_by_type=node_counts,
        edge_counts_by_type=edge_counts,
        source_entity_schema_version=getattr(entity_manifest, "schema_version", None),
        source_entity_generated_at=getattr(entity_manifest, "generated_at", None),
        source_entity_file=getattr(entity_manifest, "source_file", None),
        require_attribute_match=require_attribute_match,
        has_attribute_mapping=has_attr_map,
    )
    return GraphBuildResult(nodes=sorted_nodes, edges=sorted_edges, manifest=manifest)


@dataclass(frozen=True)
class _CliRecord:
    source_record_id: str
    row_index: int
    source_file: str | None
    source_row_hash: str


@dataclass(frozen=True)
class _CliOccurrence:
    occurrence_id: str
    entity_id: str | None
    entity_type: str
    source_record_id: str
    source_attribute: str
    mention_index: int
    link_status: str
    link_method: str
    link_confidence: float | None


@dataclass(frozen=True)
class _CliCanonicalEntity:
    entity_id: str
    entity_type: str
    link_status: str
    link_method: str
    link_confidence: float | None
    occurrence_count: int
    source_record_count: int


@dataclass(frozen=True)
class _CliEntityManifest:
    schema_version: str
    generated_at: str
    source_file: str | None
    dataset_version: str | None = None


@dataclass(frozen=True)
class _CliDocLink:
    source_record_id: str
    document_id: str
    source_attribute: str | None = None


@dataclass(frozen=True)
class _CliChunkLink:
    document_id: str
    chunk_id: str
    chunk_index: int
    source_record_id: str | None = None


class _CliJsonlEntityStore:
    """Pure-stdlib read-only adapter for CLI builds (no multirag.entities import)."""

    def __init__(self, entities_dir: Path) -> None:
        self._dir = entities_dir

    def _read_jsonl(self, filename: str) -> list[dict[str, Any]]:
        path = self._dir / filename
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                stripped = raw.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows

    def load_manifest(self) -> _CliEntityManifest:
        data = json.loads((self._dir / "manifest.json").read_text(encoding="utf-8"))
        return _CliEntityManifest(
            schema_version=data["schema_version"],
            generated_at=data["generated_at"],
            source_file=data.get("source_file"),
            dataset_version=data.get("dataset_version"),
        )

    def load_records(self) -> tuple[_CliRecord, ...]:
        return tuple(
            _CliRecord(
                source_record_id=row["source_record_id"],
                row_index=int(row["row_index"]),
                source_file=row.get("source_file"),
                source_row_hash=row["source_row_hash"],
            )
            for row in self._read_jsonl("source_records.jsonl")
        )

    def load_occurrences(self) -> tuple[_CliOccurrence, ...]:
        return tuple(
            _CliOccurrence(
                occurrence_id=row["occurrence_id"],
                entity_id=row.get("entity_id"),
                entity_type=row["entity_type"],
                source_record_id=row["source_record_id"],
                source_attribute=row["source_attribute"],
                mention_index=int(row["mention_index"]),
                link_status=row["link_status"],
                link_method=row["link_method"],
                link_confidence=row.get("link_confidence"),
            )
            for row in self._read_jsonl("entity_occurrences.jsonl")
        )

    def load_canonical_entities(self) -> tuple[_CliCanonicalEntity, ...]:
        return tuple(
            _CliCanonicalEntity(
                entity_id=row["entity_id"],
                entity_type=row["entity_type"],
                link_status=row["link_status"],
                link_method=row["link_method"],
                link_confidence=row.get("link_confidence"),
                occurrence_count=int(row["occurrence_count"]),
                source_record_count=int(row["source_record_count"]),
            )
            for row in self._read_jsonl("canonical_entities.jsonl")
        )


class _CliDocumentIndex:
    """Pure-stdlib read-only document/chunk/attribute index for CLI builds."""

    def __init__(
        self,
        document_manifest: Path,
        chunk_manifest: Path,
        chunk_attributes: Path,
    ) -> None:
        with document_manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            self.record_document_links = tuple(
                _CliDocLink(
                    source_record_id=row["source_record_id"].strip(),
                    document_id=row["document_id"].strip(),
                    source_attribute=row.get("source_attribute") or None,
                )
                for row in csv.DictReader(handle)
            )
        with chunk_manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            self.document_chunk_links = tuple(
                _CliChunkLink(
                    document_id=row["document_id"].strip(),
                    chunk_id=row["chunk_id"].strip(),
                    chunk_index=int(row["chunk_index"]),
                    source_record_id=row["source_record_id"].strip(),
                )
                for row in csv.DictReader(handle)
            )
        self.has_attribute_mapping = True
        self.source_record_ids = frozenset(
            link.source_record_id for link in self.record_document_links
        )
        self._chunk_attrs: dict[str, tuple[str, ...]] = {}
        self._rec_attr_chunks: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        self._doc_by_rec: dict[str, list[str]] = defaultdict(list)
        for link in self.record_document_links:
            self._doc_by_rec[link.source_record_id].append(link.document_id)
        with chunk_attributes.open("r", encoding="utf-8-sig") as handle:
            for raw in handle:
                stripped = raw.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                attrs = tuple(item["source_attributes"])
                cid = item["chunk_id"]
                did = item["document_id"]
                rid = item["source_record_id"]
                self._chunk_attrs[cid] = attrs
                for attr in attrs:
                    self._rec_attr_chunks[(did, rid, attr)].append(cid)

    def attributes_for_chunk(self, chunk_id: str) -> tuple[str, ...]:
        return self._chunk_attrs.get(chunk_id, ())

    def chunks_for_occurrence(
        self,
        occurrence: Any,
        *,
        require_attribute_match: bool = False,
    ) -> tuple[str, ...]:
        del require_attribute_match
        results: list[str] = []
        seen: set[str] = set()
        for doc_id in self._doc_by_rec.get(occurrence.source_record_id, ()):
            for cid in self._rec_attr_chunks.get(
                (doc_id, occurrence.source_record_id, occurrence.source_attribute), ()
            ):
                if cid not in seen:
                    seen.add(cid)
                    results.append(cid)
        return tuple(results)


def main() -> None:
    """Explicit CLI entry point to build or deliberately rebuild the Knowledge Graph."""
    from .graph_storage import JsonlGraphStore

    parser = argparse.ArgumentParser(
        description="Build and persist the Knowledge Graph from entity/document artifacts."
    )
    parser.add_argument("--entities-dir", type=Path, default=Path("data/artifacts/entities"))
    parser.add_argument(
        "--document-manifest",
        type=Path,
        default=Path("data/processed/document_manifest.csv"),
    )
    parser.add_argument(
        "--chunk-manifest",
        type=Path,
        default=Path("data/processed/chunk_manifest.csv"),
    )
    parser.add_argument(
        "--chunk-attributes",
        type=Path,
        default=Path("data/processed/chunk_attributes.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/artifacts/knowledge_graph"),
    )
    parser.add_argument("--dataset-version", default="2")
    args = parser.parse_args()

    entity_store = _CliJsonlEntityStore(args.entities_dir)
    doc_index = _CliDocumentIndex(
        args.document_manifest,
        args.chunk_manifest,
        args.chunk_attributes,
    )
    result = build_knowledge_graph(
        entity_store,
        doc_index,
        dataset_version=args.dataset_version,
        require_attribute_match=True,
    )
    graph_store = JsonlGraphStore(args.output_dir)
    graph_store.save(result)
    print(json.dumps(result.manifest.to_dict(), indent=2))


if __name__ == "__main__":
    main()
