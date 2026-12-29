"""Immutable schemas, enums, and invariant validation for the Knowledge Graph (Stage 6A).

Design boundaries:
- Python standard library only (zero NetworkX / Neo4j dependencies).
- Strictly separates 5 provenance-backed node types and 5 direct edge types.
- Never stores ``original_value``, ``canonical_value``, ``observed_values``,
  patient names, raw document text, chunk prose, protected values, screening
  findings, or exposure/epsilon counters.
- Enforces that ``PATIENT`` never has a ``CANONICAL_ENTITY`` node and
  ``AMBIGUOUS`` / ``UNLINKED`` occurrences never receive ``LINKED_TO`` edges.
- Keeps ``CONFIRMED`` and ``PROVISIONAL`` entities strictly distinguishable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Sequence

GRAPH_SCHEMA_VERSION = "1.0.0"

ENTITY_TYPES: frozenset[str] = frozenset(
    {
        "PATIENT",
        "DOCTOR",
        "HOSPITAL",
        "DIAGNOSIS",
        "MEDICATION",
        "INSURANCE_PROVIDER",
    }
)
CANONICAL_ENTITY_TYPES: frozenset[str] = ENTITY_TYPES - {"PATIENT"}
ALL_LINK_STATUSES: frozenset[str] = frozenset(
    {"CONFIRMED", "PROVISIONAL", "AMBIGUOUS", "UNLINKED"}
)
CANONICAL_LINK_STATUSES: frozenset[str] = frozenset({"CONFIRMED", "PROVISIONAL"})
OCCURRENCE_ONLY_LINK_STATUSES: frozenset[str] = frozenset({"AMBIGUOUS", "UNLINKED"})
LINK_METHODS: frozenset[str] = frozenset(
    {"EXACT_CONTROLLED_VOCAB", "EXACT_NORMALIZED", "NONE"}
)

FORBIDDEN_PROPERTY_KEYS: frozenset[str] = frozenset(
    {
        "original_value",
        "canonical_value",
        "observed_values",
        "normalized_value",
        "patient_name",
        "name",
        "text",
        "raw_text",
        "chunk_text",
        "original_text",
        "screened_text",
        "matched_text",
        "transformed_value",
        "protected_values",
        "findings",
        "exposure",
        "exposure_score",
        "cumulative_exposure",
        "document_exposure",
        "entity_exposure",
        "epsilon",
        "retrieval_epsilon_used",
        "transformation_epsilon_used",
        "generation_epsilon_used",
    }
)


class GraphError(ValueError):
    """Base error for Knowledge Graph schema, build, storage, or integrity failures."""


class NodeType(str, Enum):
    """Approved structural node types for the Knowledge Graph."""

    SOURCE_RECORD = "SOURCE_RECORD"
    DOCUMENT = "DOCUMENT"
    CHUNK = "CHUNK"
    ENTITY_OCCURRENCE = "ENTITY_OCCURRENCE"
    CANONICAL_ENTITY = "CANONICAL_ENTITY"


class EdgeType(str, Enum):
    """Approved direct provenance edge types for the Knowledge Graph.

    Unsupported factual/co-occurrence edges (e.g., ``HAS_DIAGNOSIS``, ``TAKES``,
    ``WORKS_AT``) are intentionally excluded.
    """

    GENERATES = "GENERATES"
    CONTAINS = "CONTAINS"
    HAS_OCCURRENCE = "HAS_OCCURRENCE"
    LINKED_TO = "LINKED_TO"
    MENTIONS_OCCURRENCE = "MENTIONS_OCCURRENCE"


# Exact allowed (source NodeType, target NodeType) pairs per EdgeType.
EDGE_ENDPOINT_RULES: Mapping[EdgeType, tuple[NodeType, NodeType]] = MappingProxyType(
    {
        EdgeType.GENERATES: (NodeType.SOURCE_RECORD, NodeType.DOCUMENT),
        EdgeType.CONTAINS: (NodeType.DOCUMENT, NodeType.CHUNK),
        EdgeType.HAS_OCCURRENCE: (NodeType.SOURCE_RECORD, NodeType.ENTITY_OCCURRENCE),
        EdgeType.LINKED_TO: (NodeType.ENTITY_OCCURRENCE, NodeType.CANONICAL_ENTITY),
        EdgeType.MENTIONS_OCCURRENCE: (NodeType.CHUNK, NodeType.ENTITY_OCCURRENCE),
    }
)


def require_non_empty_str(value: Any, field_name: str) -> str:
    """Validate that ``value`` is a non-empty, non-whitespace string."""
    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} must be a string, got {type(value).__name__}."
        )
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


def normalize_utc_timestamp(value: str | datetime, field_name: str) -> str:
    """Validate a timezone-aware timestamp and normalize to UTC ISO-8601 (``Z``)."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp.")
        parse_input = f"{stripped[:-1]}+00:00" if stripped.endswith("Z") else stripped
        try:
            dt = datetime.fromisoformat(parse_input)
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must be a valid ISO-8601 timestamp, got {value!r}."
            ) from exc
    else:
        raise TypeError(
            f"{field_name} must be a datetime or ISO-8601 string, "
            f"got {type(value).__name__}."
        )
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC).")
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def make_graph_node_id(node_type: NodeType, raw_id: str) -> str:
    """Return a globally unique deterministic node ID prefixed by ``node_type``."""
    if not isinstance(node_type, NodeType):
        raise TypeError(
            f"node_type must be a NodeType, got {type(node_type).__name__}."
        )
    clean_raw = require_non_empty_str(raw_id, "raw_id")
    return f"{node_type.value}:{clean_raw}"


def make_graph_edge_id(
    edge_type: EdgeType,
    source_node_id: str,
    target_node_id: str,
    qualifier: str = "",
) -> str:
    """Return a deterministic edge ID from edge type, endpoints, and qualifier."""
    if not isinstance(edge_type, EdgeType):
        raise TypeError(
            f"edge_type must be an EdgeType, got {type(edge_type).__name__}."
        )
    clean_src = require_non_empty_str(source_node_id, "source_node_id")
    clean_dst = require_non_empty_str(target_node_id, "target_node_id")
    payload = json.dumps(
        [edge_type.value, clean_src, clean_dst, qualifier],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()
    return f"EDGE_{digest[:20]}"


def _validate_properties(
    properties: Mapping[str, Any],
    context: str,
) -> Mapping[str, Any]:
    if isinstance(properties, (str, bytes)) or not isinstance(properties, Mapping):
        raise TypeError(f"{context} properties must be a Mapping.")
    copied: dict[str, Any] = {}
    for key, val in properties.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{context} property keys must be non-empty strings.")
        if key.casefold() in FORBIDDEN_PROPERTY_KEYS:
            raise GraphError(
                f"Forbidden sensitive or accounting property {key!r} in {context}."
            )
        if isinstance(val, list):
            copied[key] = tuple(val)
        else:
            copied[key] = val
    return MappingProxyType(copied)


def _freeze_for_json(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, Mapping):
        return {k: _freeze_for_json(v) for k, v in value.items()}
    return value


@dataclass(frozen=True, slots=True)
class GraphNode:
    """Immutable, privacy-minimized Knowledge Graph node."""

    node_id: str
    node_type: NodeType
    dataset_version: str
    properties: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.node_type, NodeType):
            raise TypeError(
                f"node_type must be a NodeType, got {type(self.node_type).__name__}."
            )
        node_id = require_non_empty_str(self.node_id, "node_id")
        expected_prefix = f"{self.node_type.value}:"
        if not node_id.startswith(expected_prefix):
            raise ValueError(
                f"node_id {node_id!r} must start with {expected_prefix!r}."
            )
        object.__setattr__(self, "node_id", node_id)
        object.__setattr__(
            self,
            "dataset_version",
            require_non_empty_str(self.dataset_version, "dataset_version"),
        )
        props = _validate_properties(self.properties, f"node {node_id!r}")
        self._validate_type_properties(props)
        object.__setattr__(self, "properties", props)

    def _validate_type_properties(self, props: Mapping[str, Any]) -> None:
        if self.node_type == NodeType.CANONICAL_ENTITY:
            entity_type = props.get("entity_type")
            if entity_type == "PATIENT":
                raise GraphError(
                    "CANONICAL_ENTITY node must never be created for PATIENT."
                )
            if entity_type not in CANONICAL_ENTITY_TYPES:
                raise GraphError(
                    f"Invalid CANONICAL_ENTITY entity_type: {entity_type!r}."
                )
            link_status = props.get("link_status")
            if link_status not in CANONICAL_LINK_STATUSES:
                raise GraphError(
                    "CANONICAL_ENTITY link_status must be CONFIRMED or PROVISIONAL, "
                    f"got {link_status!r}."
                )
            if props.get("link_method") not in LINK_METHODS or props.get("link_method") == "NONE":
                raise GraphError(
                    f"Invalid CANONICAL_ENTITY link_method: {props.get('link_method')!r}."
                )
            require_non_empty_str(props.get("entity_id"), "entity_id")
        elif self.node_type == NodeType.ENTITY_OCCURRENCE:
            entity_type = props.get("entity_type")
            if entity_type not in ENTITY_TYPES:
                raise GraphError(
                    f"Invalid ENTITY_OCCURRENCE entity_type: {entity_type!r}."
                )
            link_status = props.get("link_status")
            if link_status not in ALL_LINK_STATUSES:
                raise GraphError(
                    f"Invalid ENTITY_OCCURRENCE link_status: {link_status!r}."
                )
            if entity_type == "PATIENT" and link_status in CANONICAL_LINK_STATUSES:
                raise GraphError(
                    f"PATIENT occurrence cannot have link_status={link_status!r}."
                )
            if props.get("link_method") not in LINK_METHODS:
                raise GraphError(
                    f"Invalid ENTITY_OCCURRENCE link_method: {props.get('link_method')!r}."
                )
            require_non_empty_str(props.get("occurrence_id"), "occurrence_id")
            require_non_empty_str(props.get("source_record_id"), "source_record_id")
            require_non_empty_str(props.get("source_attribute"), "source_attribute")
        elif self.node_type == NodeType.SOURCE_RECORD:
            require_non_empty_str(props.get("source_record_id"), "source_record_id")
        elif self.node_type == NodeType.DOCUMENT:
            require_non_empty_str(props.get("document_id"), "document_id")
        elif self.node_type == NodeType.CHUNK:
            require_non_empty_str(props.get("chunk_id"), "chunk_id")
            require_non_empty_str(props.get("document_id"), "document_id")
            chunk_index = props.get("chunk_index")
            if isinstance(chunk_index, bool) or not isinstance(chunk_index, int) or chunk_index < 1:
                raise GraphError(
                    f"CHUNK chunk_index must be a positive int, got {chunk_index!r}."
                )

    @property
    def raw_id(self) -> str:
        """Return the underlying domain identifier without the node-type prefix."""
        return self.node_id.split(":", 1)[1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type.value,
            "dataset_version": self.dataset_version,
            "properties": {k: _freeze_for_json(v) for k, v in sorted(self.properties.items())},
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        context: str = "graph_nodes.jsonl",
    ) -> GraphNode:
        if not isinstance(data, Mapping):
            raise GraphError(f"Expected JSON object in {context}.")
        allowed = {"node_id", "node_type", "dataset_version", "properties"}
        extra = sorted(set(data.keys()) - allowed)
        if extra:
            raise GraphError(f"Unexpected field(s) {extra} in {context}.")
        missing = sorted(allowed - set(data.keys()))
        if missing:
            raise GraphError(f"Missing required field(s) {missing} in {context}.")
        try:
            node_type = NodeType(data["node_type"])
        except ValueError as exc:
            raise GraphError(
                f"Unsupported node_type {data['node_type']!r} in {context}."
            ) from exc
        return cls(
            node_id=data["node_id"],
            node_type=node_type,
            dataset_version=data["dataset_version"],
            properties=data["properties"],
        )


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """Immutable, provenance-preserving direct Knowledge Graph edge."""

    edge_id: str
    edge_type: EdgeType
    source_node_id: str
    target_node_id: str
    dataset_version: str
    properties: Mapping[str, Any] = ()  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self.edge_type, EdgeType):
            raise TypeError(
                f"edge_type must be an EdgeType, got {type(self.edge_type).__name__}."
            )
        edge_id = require_non_empty_str(self.edge_id, "edge_id")
        src = require_non_empty_str(self.source_node_id, "source_node_id")
        dst = require_non_empty_str(self.target_node_id, "target_node_id")
        expected_src_type, expected_dst_type = EDGE_ENDPOINT_RULES[self.edge_type]
        if not src.startswith(f"{expected_src_type.value}:"):
            raise GraphError(
                f"{self.edge_type.value} source must be a {expected_src_type.value} node, "
                f"got {src!r}."
            )
        if not dst.startswith(f"{expected_dst_type.value}:"):
            raise GraphError(
                f"{self.edge_type.value} target must be a {expected_dst_type.value} node, "
                f"got {dst!r}."
            )
        raw_props = {} if self.properties == () else self.properties
        props = _validate_properties(raw_props, f"edge {edge_id!r}")
        if self.edge_type == EdgeType.LINKED_TO:
            link_status = props.get("link_status")
            if link_status not in CANONICAL_LINK_STATUSES:
                raise GraphError(
                    "LINKED_TO edge link_status must be CONFIRMED or PROVISIONAL, "
                    f"got {link_status!r}."
                )
        object.__setattr__(self, "edge_id", edge_id)
        object.__setattr__(self, "source_node_id", src)
        object.__setattr__(self, "target_node_id", dst)
        object.__setattr__(
            self,
            "dataset_version",
            require_non_empty_str(self.dataset_version, "dataset_version"),
        )
        object.__setattr__(self, "properties", props)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "edge_type": self.edge_type.value,
            "source_node_id": self.source_node_id,
            "target_node_id": self.target_node_id,
            "dataset_version": self.dataset_version,
            "properties": {k: _freeze_for_json(v) for k, v in sorted(self.properties.items())},
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        context: str = "graph_edges.jsonl",
    ) -> GraphEdge:
        if not isinstance(data, Mapping):
            raise GraphError(f"Expected JSON object in {context}.")
        allowed = {
            "edge_id",
            "edge_type",
            "source_node_id",
            "target_node_id",
            "dataset_version",
            "properties",
        }
        extra = sorted(set(data.keys()) - allowed)
        if extra:
            raise GraphError(f"Unexpected field(s) {extra} in {context}.")
        missing = sorted(allowed - set(data.keys()))
        if missing:
            raise GraphError(f"Missing required field(s) {missing} in {context}.")
        try:
            edge_type = EdgeType(data["edge_type"])
        except ValueError as exc:
            raise GraphError(
                f"Unsupported edge_type {data['edge_type']!r} in {context}."
            ) from exc
        return cls(
            edge_id=data["edge_id"],
            edge_type=edge_type,
            source_node_id=data["source_node_id"],
            target_node_id=data["target_node_id"],
            dataset_version=data["dataset_version"],
            properties=data["properties"],
        )


def _require_int_counts(
    raw: Mapping[str, Any],
    allowed_keys: frozenset[str],
    field_name: str,
) -> Mapping[str, int]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Mapping):
        raise GraphError(f"{field_name} must be a JSON object.")
    result: dict[str, int] = {}
    for key, val in sorted(raw.items()):
        if key not in allowed_keys:
            raise GraphError(f"Unexpected key {key!r} in {field_name}.")
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise GraphError(
                f"Count for {key!r} in {field_name} must be a non-negative integer."
            )
        result[key] = val
    return MappingProxyType(result)


@dataclass(frozen=True)
class GraphManifest:
    """Integrity and source-snapshot metadata for a persisted Knowledge Graph."""

    schema_version: str
    dataset_version: str
    built_at: str
    node_count: int
    edge_count: int
    node_counts_by_type: Mapping[str, int]
    edge_counts_by_type: Mapping[str, int]
    source_entity_schema_version: str | None = None
    source_entity_generated_at: str | None = None
    source_entity_file: str | None = None
    require_attribute_match: bool = True
    has_attribute_mapping: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "schema_version",
            require_non_empty_str(self.schema_version, "schema_version"),
        )
        object.__setattr__(
            self,
            "dataset_version",
            require_non_empty_str(self.dataset_version, "dataset_version"),
        )
        object.__setattr__(
            self,
            "built_at",
            normalize_utc_timestamp(self.built_at, "built_at"),
        )
        for field_name in ("node_count", "edge_count"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise GraphError(f"{field_name} must be a non-negative integer.")
        node_counts = _require_int_counts(
            self.node_counts_by_type,
            frozenset(nt.value for nt in NodeType),
            "node_counts_by_type",
        )
        edge_counts = _require_int_counts(
            self.edge_counts_by_type,
            frozenset(et.value for et in EdgeType),
            "edge_counts_by_type",
        )
        if sum(node_counts.values()) != self.node_count:
            raise GraphError(
                "node_counts_by_type sum does not match node_count."
            )
        if sum(edge_counts.values()) != self.edge_count:
            raise GraphError(
                "edge_counts_by_type sum does not match edge_count."
            )
        object.__setattr__(self, "node_counts_by_type", node_counts)
        object.__setattr__(self, "edge_counts_by_type", edge_counts)
        if not isinstance(self.require_attribute_match, bool):
            raise TypeError("require_attribute_match must be a bool.")
        if not isinstance(self.has_attribute_mapping, bool):
            raise TypeError("has_attribute_mapping must be a bool.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset_version": self.dataset_version,
            "built_at": self.built_at,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "node_counts_by_type": dict(self.node_counts_by_type),
            "edge_counts_by_type": dict(self.edge_counts_by_type),
            "source_entity_schema_version": self.source_entity_schema_version,
            "source_entity_generated_at": self.source_entity_generated_at,
            "source_entity_file": self.source_entity_file,
            "require_attribute_match": self.require_attribute_match,
            "has_attribute_mapping": self.has_attribute_mapping,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        context: str = "manifest.json",
    ) -> GraphManifest:
        if not isinstance(data, Mapping):
            raise GraphError(f"Expected JSON object in {context}.")
        allowed = {
            "schema_version",
            "dataset_version",
            "built_at",
            "node_count",
            "edge_count",
            "node_counts_by_type",
            "edge_counts_by_type",
            "source_entity_schema_version",
            "source_entity_generated_at",
            "source_entity_file",
            "require_attribute_match",
            "has_attribute_mapping",
        }
        extra = sorted(set(data.keys()) - allowed)
        if extra:
            raise GraphError(f"Unexpected field(s) {extra} in {context}.")
        required = {
            "schema_version",
            "dataset_version",
            "built_at",
            "node_count",
            "edge_count",
            "node_counts_by_type",
            "edge_counts_by_type",
        }
        missing = sorted(required - set(data.keys()))
        if missing:
            raise GraphError(f"Missing required field(s) {missing} in {context}.")
        return cls(
            schema_version=data["schema_version"],
            dataset_version=data["dataset_version"],
            built_at=data["built_at"],
            node_count=data["node_count"],
            edge_count=data["edge_count"],
            node_counts_by_type=data["node_counts_by_type"],
            edge_counts_by_type=data["edge_counts_by_type"],
            source_entity_schema_version=data.get("source_entity_schema_version"),
            source_entity_generated_at=data.get("source_entity_generated_at"),
            source_entity_file=data.get("source_entity_file"),
            require_attribute_match=data.get("require_attribute_match", True),
            has_attribute_mapping=data.get("has_attribute_mapping", True),
        )


def validate_graph_invariants(
    nodes: Sequence[GraphNode],
    edges: Sequence[GraphEdge],
) -> None:
    """Validate global uniqueness, endpoint integrity, version & link invariants.

    Raises ``GraphError`` if any invariant is violated.
    """
    node_map: dict[str, GraphNode] = {}
    for node in nodes:
        if node.node_id in node_map:
            raise GraphError(f"Duplicate node_id detected: {node.node_id!r}.")
        node_map[node.node_id] = node

    seen_edges: set[str] = set()
    for edge in edges:
        if edge.edge_id in seen_edges:
            raise GraphError(f"Duplicate edge_id detected: {edge.edge_id!r}.")
        seen_edges.add(edge.edge_id)

        src_node = node_map.get(edge.source_node_id)
        dst_node = node_map.get(edge.target_node_id)
        if src_node is None:
            raise GraphError(
                f"Orphan edge {edge.edge_id!r}: missing source node "
                f"{edge.source_node_id!r}."
            )
        if dst_node is None:
            raise GraphError(
                f"Orphan edge {edge.edge_id!r}: missing target node "
                f"{edge.target_node_id!r}."
            )

        expected_src, expected_dst = EDGE_ENDPOINT_RULES[edge.edge_type]
        if src_node.node_type != expected_src or dst_node.node_type != expected_dst:
            raise GraphError(
                f"Invalid endpoint types for {edge.edge_type.value}: "
                f"{src_node.node_type.value} -> {dst_node.node_type.value}."
            )

        if (
            edge.dataset_version != src_node.dataset_version
            or edge.dataset_version != dst_node.dataset_version
        ):
            raise GraphError(
                f"Dataset version mismatch on edge {edge.edge_id!r}."
            )

        if edge.edge_type == EdgeType.LINKED_TO:
            occ_type = src_node.properties.get("entity_type")
            occ_status = src_node.properties.get("link_status")
            ent_type = dst_node.properties.get("entity_type")
            ent_status = dst_node.properties.get("link_status")
            if occ_type == "PATIENT" or ent_type == "PATIENT":
                raise GraphError(
                    f"Forbidden PATIENT canonical link on edge {edge.edge_id!r}."
                )
            if occ_status in OCCURRENCE_ONLY_LINK_STATUSES:
                raise GraphError(
                    f"Forbidden LINKED_TO edge from {occ_status} occurrence "
                    f"{src_node.node_id!r}."
                )
            if occ_status != ent_status or edge.properties.get("link_status") != ent_status:
                raise GraphError(
                    f"Link status mismatch on LINKED_TO edge {edge.edge_id!r}: "
                    "CONFIRMED and PROVISIONAL entities must remain isolated."
                )
            if occ_type != ent_type:
                raise GraphError(
                    f"Entity type mismatch on LINKED_TO edge {edge.edge_id!r}: "
                    f"{occ_type!r} != {ent_type!r}."
                )
