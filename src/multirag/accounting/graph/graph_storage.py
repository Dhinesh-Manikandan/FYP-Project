"""Storage protocol and atomic JSONL persistence for the Knowledge Graph (Stage 6C).

Storage layout under ``output_dir`` (default ``data/artifacts/knowledge_graph/``):
- ``graph_nodes.jsonl``
- ``graph_edges.jsonl``
- ``manifest.json``

Guarantees & boundaries:
- Individual files are staged to temporary files, flushed, ``fsync``ed, and
  atomically replaced via ``os.replace``.
- Existing files are backed up to ephemeral ``.bak`` temp files during save and
  restored on mid-replacement failure (best-effort rollback).
- **No multi-file transactional atomicity is claimed.**
- Never silently rebuilds on missing or corrupted files; raises ``GraphError``
  so callers trigger an explicit build/rebuild when needed.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .graph_builder import GraphBuildResult
from .graph_schema import (
    GraphEdge,
    GraphError,
    GraphManifest,
    GraphNode,
    validate_graph_invariants,
)

GRAPH_NODES_FILENAME = "graph_nodes.jsonl"
GRAPH_EDGES_FILENAME = "graph_edges.jsonl"
GRAPH_MANIFEST_FILENAME = "manifest.json"


class GraphStore(Protocol):
    """Storage-agnostic contract for persisting and loading a Knowledge Graph."""

    def exists(self) -> bool:
        """Return True if all required persisted graph artifacts are present."""

    def save(self, result: GraphBuildResult) -> GraphManifest:
        """Validate and persist ``result`` atomically per file."""

    def load_manifest(self) -> GraphManifest:
        """Load and validate the persisted graph manifest."""

    def load(
        self,
        *,
        expected_dataset_version: str | None = None,
        expected_source_entity_generated_at: str | None = None,
        expected_schema_version: str | None = None,
    ) -> GraphBuildResult:
        """Load, validate, and return the persisted graph snapshot."""


class JsonlGraphStore:
    """Atomic JSONL implementation of ``GraphStore``."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    @property
    def nodes_path(self) -> Path:
        return self.output_dir / GRAPH_NODES_FILENAME

    @property
    def edges_path(self) -> Path:
        return self.output_dir / GRAPH_EDGES_FILENAME

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / GRAPH_MANIFEST_FILENAME

    def exists(self) -> bool:
        return (
            self.nodes_path.exists()
            and self.edges_path.exists()
            and self.manifest_path.exists()
        )

    def _stage_jsonl(self, target_path: Path, items: Sequence[Any]) -> Path:
        fd, tmp_name = tempfile.mkstemp(
            dir=self.output_dir,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                for item in items:
                    line = json.dumps(
                        item.to_dict(),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    handle.write(f"{line}\n")
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return tmp_path

    def _stage_json(self, target_path: Path, payload: Mapping[str, Any]) -> Path:
        fd, tmp_name = tempfile.mkstemp(
            dir=self.output_dir,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return tmp_path

    def _backup_file(self, target_path: Path) -> Path:
        fd, bak_name = tempfile.mkstemp(
            dir=self.output_dir,
            prefix=f".{target_path.name}.",
            suffix=".bak",
        )
        os.close(fd)
        bak_path = Path(bak_name)
        try:
            shutil.copy2(target_path, bak_path)
        except Exception:
            bak_path.unlink(missing_ok=True)
            raise
        return bak_path

    def _replace_file(self, src_path: Path, dst_path: Path) -> None:
        os.replace(src_path, dst_path)

    def save(self, result: GraphBuildResult) -> GraphManifest:
        """Validate invariants, stage all 3 files, and replace with rollback safety."""
        validate_graph_invariants(result.nodes, result.edges)
        actual_node_counts = dict(sorted(Counter(n.node_type.value for n in result.nodes).items()))
        actual_edge_counts = dict(sorted(Counter(e.edge_type.value for e in result.edges).items()))
        if (
            len(result.nodes) != result.manifest.node_count
            or len(result.edges) != result.manifest.edge_count
            or dict(result.manifest.node_counts_by_type) != actual_node_counts
            or dict(result.manifest.edge_counts_by_type) != actual_edge_counts
        ):
            raise GraphError(
                "GraphBuildResult manifest counts do not match nodes/edges."
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        staged: list[tuple[Path, Path]] = []
        backups: dict[Path, Path] = {}
        replaced: list[Path] = []
        try:
            staged_nodes = self._stage_jsonl(self.nodes_path, result.nodes)
            staged.append((staged_nodes, self.nodes_path))
            staged_edges = self._stage_jsonl(self.edges_path, result.edges)
            staged.append((staged_edges, self.edges_path))
            staged_manifest = self._stage_json(
                self.manifest_path, result.manifest.to_dict()
            )
            staged.append((staged_manifest, self.manifest_path))

            for _, target_path in staged:
                if target_path.exists():
                    backups[target_path] = self._backup_file(target_path)

            for tmp_path, target_path in staged:
                self._replace_file(tmp_path, target_path)
                replaced.append(target_path)
        except Exception:
            for tmp_path, _ in staged:
                tmp_path.unlink(missing_ok=True)
            for target_path in reversed(replaced):
                bak_path = backups.get(target_path)
                if bak_path is not None and bak_path.exists():
                    os.replace(bak_path, target_path)
                else:
                    target_path.unlink(missing_ok=True)
            raise
        finally:
            for bak_path in backups.values():
                bak_path.unlink(missing_ok=True)

        return result.manifest

    def load_manifest(self) -> GraphManifest:
        if not self.manifest_path.exists():
            raise GraphError(
                f"Missing persisted graph manifest {self.manifest_path}. "
                "Run an explicit Knowledge Graph build."
            )
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise GraphError(
                f"Corrupted graph manifest {GRAPH_MANIFEST_FILENAME}: {exc.msg}."
            ) from exc
        return GraphManifest.from_dict(data, context=GRAPH_MANIFEST_FILENAME)

    def load(
        self,
        *,
        expected_dataset_version: str | None = None,
        expected_source_entity_generated_at: str | None = None,
        expected_schema_version: str | None = None,
    ) -> GraphBuildResult:
        for path in (self.nodes_path, self.edges_path, self.manifest_path):
            if not path.exists():
                raise GraphError(
                    f"Missing persisted graph artifact {path.name} in {self.output_dir}. "
                    "Run an explicit Knowledge Graph build."
                )

        manifest = self.load_manifest()
        if (
            expected_schema_version is not None
            and manifest.schema_version != expected_schema_version
        ):
            raise GraphError(
                f"Graph schema_version mismatch: expected {expected_schema_version!r}, "
                f"got {manifest.schema_version!r}."
            )
        if (
            expected_dataset_version is not None
            and manifest.dataset_version != expected_dataset_version
        ):
            raise GraphError(
                f"Graph dataset_version mismatch: expected {expected_dataset_version!r}, "
                f"got {manifest.dataset_version!r}."
            )
        if (
            expected_source_entity_generated_at is not None
            and manifest.source_entity_generated_at != expected_source_entity_generated_at
        ):
            raise GraphError(
                "Graph source entity generation mismatch: expected "
                f"{expected_source_entity_generated_at!r}, "
                f"got {manifest.source_entity_generated_at!r}."
            )

        nodes: list[GraphNode] = []
        with self.nodes_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                context = f"{GRAPH_NODES_FILENAME}:{line_num}"
                try:
                    data = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise GraphError(f"Corrupted JSON at {context}: {exc.msg}.") from exc
                nodes.append(GraphNode.from_dict(data, context=context))

        edges: list[GraphEdge] = []
        with self.edges_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                context = f"{GRAPH_EDGES_FILENAME}:{line_num}"
                try:
                    data = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise GraphError(f"Corrupted JSON at {context}: {exc.msg}.") from exc
                edges.append(GraphEdge.from_dict(data, context=context))

        validate_graph_invariants(nodes, edges)

        actual_node_counts = dict(sorted(Counter(n.node_type.value for n in nodes).items()))
        actual_edge_counts = dict(sorted(Counter(e.edge_type.value for e in edges).items()))
        if len(nodes) != manifest.node_count or actual_node_counts != dict(
            manifest.node_counts_by_type
        ):
            raise GraphError(
                "Graph node counts do not match manifest.json. Rebuild the graph."
            )
        if len(edges) != manifest.edge_count or actual_edge_counts != dict(
            manifest.edge_counts_by_type
        ):
            raise GraphError(
                "Graph edge counts do not match manifest.json. Rebuild the graph."
            )

        return GraphBuildResult(
            nodes=tuple(nodes),
            edges=tuple(edges),
            manifest=manifest,
        )
