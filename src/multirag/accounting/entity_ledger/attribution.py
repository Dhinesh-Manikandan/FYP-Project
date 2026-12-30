"""Read-only attribute-to-entity attribution resolver (Phase 5B).

Resolves ``(dataset_version, source_record_id, source_attribute)`` strictly
from persisted ``EntityOccurrence`` records without modifying entity outputs
or importing ``multirag.entities``.

Safety guarantees:
- Validates entity manifest integrity, counts, optional expected schema/generation
  timestamp, and dataset-version consistency before resolving.
- Fails closed (raises ``EntityGenerationError``) when dataset version or
  entity generation cannot be reliably verified or does not match.
- Uses exact column names and an explicit deterministic alias map only (no
  fuzzy matching).
- Never arbitrarily picks the first match on ``MULTI_MATCH_AMBIGUOUS``.
- Never infers ownership from evidence-level ``entity_ids`` and never invents
  canonical IDs for ``PATIENT``, ``AMBIGUOUS``, ``UNLINKED``, or
  ``UNATTRIBUTED`` entries.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .models import (
    AttributeEntityAttribution,
    DEFAULT_ATTRIBUTE_ALIASES,
)
from ..document_ledger.models import LedgerError, require_non_empty_str

_SNAPSHOT_PREFIX_RE = re.compile(r"^healthcare-v([^-\s]+)-row-\d+$")


class EntityGenerationError(LedgerError):
    """Raised when the entity store generation or dataset version fails verification."""


class EntityAttributionResolver(Protocol):
    """Read-only contract resolving attribute ownership from entity occurrences."""

    @property
    def attribution_version(self) -> str:
        """Stable version identifier for the backing entity generation."""

    def resolve(
        self,
        dataset_version: str,
        source_record_id: str | None,
        source_attribute: str,
    ) -> tuple[AttributeEntityAttribution, ...]:
        """Resolve one attribute occurrence without inferring ownership."""


def _canonicalize_column_name(
    source_attribute: str,
    aliases: Mapping[str, str],
) -> str:
    stripped = source_attribute.strip()
    if stripped in aliases:
        return aliases[stripped]
    lowered = stripped.casefold()
    return aliases.get(lowered, stripped)


def _record_matches_dataset_version(
    source_record_id: str,
    expected_prefix: str | None,
    dataset_version: str,
) -> bool:
    if expected_prefix is not None:
        return source_record_id.startswith(expected_prefix)
    match = _SNAPSHOT_PREFIX_RE.match(source_record_id)
    if match is None:
        return False
    return match.group(1) == dataset_version


def _build_attributions_from_matches(
    *,
    dataset_version: str,
    source_record_id: str | None,
    canonical_attribute: str,
    matches: Sequence[Mapping[str, Any]],
) -> tuple[AttributeEntityAttribution, ...]:
    if source_record_id is None:
        return (
            AttributeEntityAttribution(
                dataset_version=dataset_version,
                source_record_id=None,
                source_attribute=canonical_attribute,
                occurrence_id=None,
                entity_id=None,
                entity_type=None,
                link_status="UNATTRIBUTED",
                link_method=None,
                resolution_status="MISSING_SOURCE_RECORD_ID",
            ),
        )
    if not matches:
        return (
            AttributeEntityAttribution(
                dataset_version=dataset_version,
                source_record_id=source_record_id,
                source_attribute=canonical_attribute,
                occurrence_id=None,
                entity_id=None,
                entity_type=None,
                link_status="UNATTRIBUTED",
                link_method=None,
                resolution_status="NO_OCCURRENCE",
            ),
        )
    if len(matches) > 1:
        return (
            AttributeEntityAttribution(
                dataset_version=dataset_version,
                source_record_id=source_record_id,
                source_attribute=canonical_attribute,
                occurrence_id=None,
                entity_id=None,
                entity_type=None,
                link_status="UNATTRIBUTED",
                link_method=None,
                resolution_status="MULTI_MATCH_AMBIGUOUS",
            ),
        )
    occ = matches[0]
    return (
        AttributeEntityAttribution(
            dataset_version=dataset_version,
            source_record_id=source_record_id,
            source_attribute=canonical_attribute,
            occurrence_id=occ["occurrence_id"],
            entity_id=occ["entity_id"],
            entity_type=occ["entity_type"],
            link_status=occ["link_status"],
            link_method=occ["link_method"],
            resolution_status="RESOLVED",
        ),
    )


class JsonlEntityAttributionResolver:
    """Read-only resolver reading Member 3's persisted JSONL entity generation.

    Never writes to ``entities_dir`` and never modifies ``JsonlEntityStore``
    snapshots. Validates ``manifest.json`` integrity, record/occurrence counts,
    optional expected schema/generation timestamp, and ``dataset_version``.
    """

    def __init__(
        self,
        entities_dir: str | Path,
        *,
        dataset_version: str,
        expected_schema_version: str | None = None,
        expected_generated_at: str | None = None,
        record_id_prefix: str | None = None,
        attribute_aliases: Mapping[str, str] | None = None,
    ) -> None:
        self.entities_dir = Path(entities_dir)
        self.dataset_version = require_non_empty_str(
            dataset_version, "dataset_version"
        )
        self._aliases: dict[str, str] = {
            k: v
            for k, v in (
                DEFAULT_ATTRIBUTE_ALIASES
                if attribute_aliases is None
                else attribute_aliases
            ).items()
        }
        self._index: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self._attribution_version: str = self._load_and_verify(
            expected_schema_version=expected_schema_version,
            expected_generated_at=expected_generated_at,
            record_id_prefix=record_id_prefix,
        )

    @property
    def attribution_version(self) -> str:
        return self._attribution_version

    def _load_and_verify(
        self,
        *,
        expected_schema_version: str | None,
        expected_generated_at: str | None,
        record_id_prefix: str | None,
    ) -> str:
        manifest_path = self.entities_dir / "manifest.json"
        records_path = self.entities_dir / "source_records.jsonl"
        occurrences_path = self.entities_dir / "entity_occurrences.jsonl"

        for required_path in (manifest_path, records_path, occurrences_path):
            if not required_path.exists():
                raise EntityGenerationError(
                    f"Missing required entity generation file: {required_path.name}."
                )

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise EntityGenerationError(
                f"Corrupted entity manifest.json: {exc.msg}."
            ) from exc

        if not isinstance(manifest, Mapping):
            raise EntityGenerationError("Entity manifest.json must be a JSON object.")

        for key in (
            "schema_version",
            "generated_at",
            "total_source_records",
            "total_entity_occurrences",
        ):
            if key not in manifest:
                raise EntityGenerationError(
                    f"Entity manifest.json missing required field {key!r}."
                )

        schema_version = require_non_empty_str(
            manifest["schema_version"], "manifest.schema_version"
        )
        generated_at = require_non_empty_str(
            manifest["generated_at"], "manifest.generated_at"
        )
        if (
            expected_schema_version is not None
            and schema_version != expected_schema_version
        ):
            raise EntityGenerationError(
                f"Entity schema_version mismatch: expected "
                f"{expected_schema_version!r}, got {schema_version!r}."
            )
        if expected_generated_at is not None and generated_at != expected_generated_at:
            raise EntityGenerationError(
                f"Stale or unexpected entity generation: expected "
                f"{expected_generated_at!r}, got {generated_at!r}."
            )

        manifest_dataset_version = manifest.get("dataset_version")
        if manifest_dataset_version is not None:
            if str(manifest_dataset_version) != self.dataset_version:
                raise EntityGenerationError(
                    f"Entity manifest dataset_version mismatch: expected "
                    f"{self.dataset_version!r}, got {manifest_dataset_version!r}."
                )

        record_count = 0
        record_ids: set[str] = set()
        with records_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise EntityGenerationError(
                        f"Corrupted JSON at source_records.jsonl:{line_num}."
                    ) from exc
                rec_id = row.get("source_record_id")
                if not isinstance(rec_id, str) or not rec_id.strip():
                    raise EntityGenerationError(
                        f"Invalid source_record_id at source_records.jsonl:{line_num}."
                    )
                if manifest_dataset_version is None and not _record_matches_dataset_version(
                    rec_id, record_id_prefix, self.dataset_version
                ):
                    raise EntityGenerationError(
                        f"Cannot verify dataset_version={self.dataset_version!r} for "
                        f"source_record_id at source_records.jsonl:{line_num}."
                    )
                record_ids.add(rec_id)
                record_count += 1

        if record_count != manifest["total_source_records"]:
            raise EntityGenerationError(
                "Entity manifest total_source_records mismatch: "
                f"manifest={manifest['total_source_records']}, loaded={record_count}."
            )

        if manifest_dataset_version is None and record_count == 0:
            raise EntityGenerationError(
                "Cannot establish entity store dataset_version: manifest lacks "
                "dataset_version and source_records.jsonl is empty."
            )

        occurrence_count = 0
        with occurrences_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    occ = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise EntityGenerationError(
                        f"Corrupted JSON at entity_occurrences.jsonl:{line_num}."
                    ) from exc
                rec_id = occ.get("source_record_id")
                src_attr = occ.get("source_attribute")
                if (
                    not isinstance(rec_id, str)
                    or not rec_id.strip()
                    or not isinstance(src_attr, str)
                    or not src_attr.strip()
                ):
                    raise EntityGenerationError(
                        f"Invalid occurrence key at entity_occurrences.jsonl:{line_num}."
                    )
                if rec_id not in record_ids:
                    raise EntityGenerationError(
                        f"Orphan occurrence at entity_occurrences.jsonl:{line_num}: "
                        "source_record_id missing from source_records.jsonl."
                    )
                self._index[(rec_id, src_attr)].append(
                    {
                        "occurrence_id": occ.get("occurrence_id"),
                        "entity_id": occ.get("entity_id"),
                        "entity_type": occ.get("entity_type"),
                        "link_status": occ.get("link_status"),
                        "link_method": occ.get("link_method"),
                    }
                )
                occurrence_count += 1

        if occurrence_count != manifest["total_entity_occurrences"]:
            raise EntityGenerationError(
                "Entity manifest total_entity_occurrences mismatch: "
                f"manifest={manifest['total_entity_occurrences']}, loaded={occurrence_count}."
            )

        return f"v{self.dataset_version}:{schema_version}@{generated_at}"

    def resolve(
        self,
        dataset_version: str,
        source_record_id: str | None,
        source_attribute: str,
    ) -> tuple[AttributeEntityAttribution, ...]:
        clean_version = require_non_empty_str(dataset_version, "dataset_version")
        if clean_version != self.dataset_version:
            raise EntityGenerationError(
                f"Dataset version mismatch: resolver is pinned to "
                f"{self.dataset_version!r}, event requested {clean_version!r}."
            )
        clean_attr = require_non_empty_str(source_attribute, "source_attribute")
        canonical_attr = _canonicalize_column_name(clean_attr, self._aliases)
        if source_record_id is None or not source_record_id.strip():
            return _build_attributions_from_matches(
                dataset_version=clean_version,
                source_record_id=None,
                canonical_attribute=canonical_attr,
                matches=(),
            )
        matches = self._index.get((source_record_id, canonical_attr), ())
        return _build_attributions_from_matches(
            dataset_version=clean_version,
            source_record_id=source_record_id,
            canonical_attribute=canonical_attr,
            matches=matches,
        )


class InMemoryEntityAttributionResolver:
    """Read-only in-memory resolver for synthetic tests and controlled fixtures."""

    def __init__(
        self,
        *,
        dataset_version: str,
        occurrences: Sequence[Mapping[str, Any]],
        attribution_version: str = "in-memory-v1",
        attribute_aliases: Mapping[str, str] | None = None,
    ) -> None:
        self.dataset_version = require_non_empty_str(
            dataset_version, "dataset_version"
        )
        self._attribution_version = require_non_empty_str(
            attribution_version, "attribution_version"
        )
        self._aliases: dict[str, str] = {
            k: v
            for k, v in (
                DEFAULT_ATTRIBUTE_ALIASES
                if attribute_aliases is None
                else attribute_aliases
            ).items()
        }
        self._index: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for occ in occurrences:
            rec_id = require_non_empty_str(
                occ["source_record_id"], "source_record_id"
            )
            src_attr = require_non_empty_str(
                occ["source_attribute"], "source_attribute"
            )
            self._index[(rec_id, src_attr)].append(
                {
                    "occurrence_id": occ["occurrence_id"],
                    "entity_id": occ["entity_id"],
                    "entity_type": occ["entity_type"],
                    "link_status": occ["link_status"],
                    "link_method": occ["link_method"],
                }
            )

    @property
    def attribution_version(self) -> str:
        return self._attribution_version

    def resolve(
        self,
        dataset_version: str,
        source_record_id: str | None,
        source_attribute: str,
    ) -> tuple[AttributeEntityAttribution, ...]:
        clean_version = require_non_empty_str(dataset_version, "dataset_version")
        if clean_version != self.dataset_version:
            raise EntityGenerationError(
                f"Dataset version mismatch: resolver is pinned to "
                f"{self.dataset_version!r}, event requested {clean_version!r}."
            )
        clean_attr = require_non_empty_str(source_attribute, "source_attribute")
        canonical_attr = _canonicalize_column_name(clean_attr, self._aliases)
        if source_record_id is None or not source_record_id.strip():
            return _build_attributions_from_matches(
                dataset_version=clean_version,
                source_record_id=None,
                canonical_attribute=canonical_attr,
                matches=(),
            )
        matches = self._index.get((source_record_id, canonical_attr), ())
        return _build_attributions_from_matches(
            dataset_version=clean_version,
            source_record_id=source_record_id,
            canonical_attribute=canonical_attr,
            matches=matches,
        )
