"""Standalone, read-only duplicate and near-duplicate diagnostics (Phase 5).

This module is strictly decoupled from ``ConservativeEntityLinker``. It detects:

1. **Exact duplicate records:** rows sharing an identical ``source_row_hash``.
2. **Potential ``Age``-perturbed near-duplicate records:** rows with **different**
   ``source_row_hash`` values, identical non-``Age`` attributes (exact raw
   comparison, no fuzzy matching), and differing ``Age`` values.

Outputs are **advisory ambiguity signals only**. They never merge records,
deduplicate rows, assign canonical entity IDs, or confirm patient identity.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from .normalizer import NormalizedEntityMention
from .schema import RawEntityMention, SourceRecord

MentionLike = RawEntityMention | NormalizedEntityMention


@dataclass(frozen=True)
class DuplicateGroup:
    """Group of exact or potential near-duplicate source record IDs."""

    signature: str
    kind: str  # "exact_duplicate" or "near_duplicate_age_variant"
    source_record_ids: tuple[str, ...]
    age_spread: int | None = None
    non_numeric_age_difference: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize this group to a JSON-compatible dictionary."""
        return {
            "signature": self.signature,
            "kind": self.kind,
            "source_record_ids": list(self.source_record_ids),
            "age_spread": self.age_spread,
            "non_numeric_age_difference": self.non_numeric_age_difference,
        }


@dataclass(frozen=True)
class DuplicateDiagnostics:
    """Advisory duplicate and near-duplicate summary decoupled from linking."""

    exact_duplicate_groups: tuple[DuplicateGroup, ...]
    near_duplicate_groups: tuple[DuplicateGroup, ...]
    record_notes: Mapping[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, object]:
        """Serialize diagnostics to a JSON-compatible dictionary."""
        return {
            "exact_duplicate_groups": [
                group.to_dict() for group in self.exact_duplicate_groups
            ],
            "near_duplicate_groups": [
                group.to_dict() for group in self.near_duplicate_groups
            ],
            "record_notes": {
                record_id: list(notes)
                for record_id, notes in sorted(self.record_notes.items())
            },
        }


def _non_age_signature(
    record: SourceRecord,
    record_mentions: Sequence[MentionLike],
) -> str:
    metadata_items = sorted(
        (key, value) for key, value in record.metadata.items() if key != "Age"
    )
    mention_items = sorted(
        (mention.source_attribute, mention.original_value)
        for mention in record_mentions
    )
    payload = json.dumps(
        {"metadata": metadata_items, "mentions": mention_items},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_age(raw_age: str) -> int | None:
    stripped = raw_age.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return None


def find_duplicate_diagnostics(
    records: Sequence[SourceRecord],
    mentions: Sequence[MentionLike],
) -> DuplicateDiagnostics:
    """Identify exact duplicate rows and potential ``Age``-perturbed near-duplicates.

    This helper performs read-only analysis and never modifies records, mentions,
    or linking decisions.
    """
    notes_by_record: dict[str, list[str]] = defaultdict(list)

    # 1. Exact duplicates: identical full source_row_hash.
    by_row_hash: dict[str, list[SourceRecord]] = defaultdict(list)
    for record in records:
        by_row_hash[record.source_row_hash].append(record)

    exact_groups: list[DuplicateGroup] = []
    for row_hash, group in sorted(by_row_hash.items()):
        if len(group) < 2:
            continue
        record_ids = tuple(sorted(rec.source_record_id for rec in group))
        exact_groups.append(
            DuplicateGroup(
                signature=row_hash,
                kind="exact_duplicate",
                source_record_ids=record_ids,
            )
        )
        note = (
            "Advisory: exact duplicate row sharing identical source_row_hash "
            f"across {len(record_ids)} records; preserved separately and not merged."
        )
        for record_id in record_ids:
            notes_by_record[record_id].append(note)

    # 2. Potential Age-perturbed near-duplicates:
    #    identical exact non-Age attributes + different full source_row_hash + differing Age.
    mentions_by_record: dict[str, list[MentionLike]] = defaultdict(list)
    for mention in mentions:
        mentions_by_record[mention.source_record_id].append(mention)

    by_non_age_sig: dict[str, list[SourceRecord]] = defaultdict(list)
    for record in records:
        if "Age" not in record.metadata:
            continue
        sig = _non_age_signature(record, mentions_by_record.get(record.source_record_id, ()))
        by_non_age_sig[sig].append(record)

    near_groups: list[DuplicateGroup] = []
    for sig, group in sorted(by_non_age_sig.items()):
        distinct_hashes = {rec.source_row_hash for rec in group}
        distinct_ages = {rec.metadata["Age"] for rec in group}
        if len(distinct_hashes) < 2 or len(distinct_ages) < 2:
            continue

        record_ids = tuple(sorted(rec.source_record_id for rec in group))
        parsed_ages = [_parse_age(raw_age) for raw_age in distinct_ages]
        if all(age is not None for age in parsed_ages):
            numeric_ages = [age for age in parsed_ages if age is not None]
            age_spread: int | None = max(numeric_ages) - min(numeric_ages)
            non_numeric = False
            delta_text = f"Age spread: {age_spread}"
        else:
            age_spread = None
            non_numeric = True
            delta_text = "non-numeric Age difference"

        near_groups.append(
            DuplicateGroup(
                signature=sig,
                kind="near_duplicate_age_variant",
                source_record_ids=record_ids,
                age_spread=age_spread,
                non_numeric_age_difference=non_numeric,
            )
        )
        note = (
            "Advisory: potential near-duplicate record sharing all non-Age attributes "
            f"({delta_text}); not merged and patient identity is unconfirmed."
        )
        for record_id in record_ids:
            notes_by_record[record_id].append(note)

    frozen_notes = MappingProxyType(
        {record_id: tuple(notes) for record_id, notes in sorted(notes_by_record.items())}
    )
    return DuplicateDiagnostics(
        exact_duplicate_groups=tuple(exact_groups),
        near_duplicate_groups=tuple(near_groups),
        record_notes=frozen_notes,
    )
