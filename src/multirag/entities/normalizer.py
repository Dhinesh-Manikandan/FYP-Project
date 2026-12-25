"""Non-destructive, deterministic entity normalization (Phase 4).

Normalizes extracted ``RawEntityMention`` values into ``NormalizedEntityMention``
objects while preserving ``original_value`` and all source-record provenance
verbatim.

Scope boundary:
    Normalization does **not** perform entity linking, assign canonical
    ``entity_id`` values, create ``CanonicalEntity`` records, run fuzzy
    matching, strip titles/suffixes/punctuation, or resolve patient identity.

Determinism note:
    Normalization uses only Python standard library operations (``unicodedata``
    NFC normalization before and after ``str.casefold()``, plus Unicode
    whitespace collapsing/stripping). Outputs are guaranteed deterministic and
    idempotent across repeated runs using the same Python and Unicode database
    version (see ``unicodedata.unidata_version``).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, Sequence

from .schema import EntityType, RawEntityMention

_WHITESPACE_RE = re.compile(r"\s+")


def _base_normalize(value: str) -> str:
    """Apply conservative, non-destructive NFC + whitespace + casefold normalization.

    NFC is applied both **before and after** ``casefold()`` so canonically
    equivalent sequences match before folding and the final output remains in
    NFC form even for characters whose casefold expands combining marks.
    """
    nfc_pre = unicodedata.normalize("NFC", value)
    collapsed = _WHITESPACE_RE.sub(" ", nfc_pre).strip()
    if not collapsed:
        raise ValueError("Cannot normalize an empty or whitespace-only entity value.")
    folded = collapsed.casefold()
    nfc_post = unicodedata.normalize("NFC", folded)
    if not nfc_post:
        raise ValueError("Normalized entity value is unexpectedly empty.")
    return nfc_post


@dataclass(frozen=True)
class NormalizedEntityMention:
    """Extracted entity mention paired with its non-destructive normalized form.

    Contains no linking fields (``entity_id``, ``link_status``, ``link_method``),
    which are assigned strictly during Phase 5 entity linking.
    """

    occurrence_id: str
    entity_type: EntityType
    original_value: str
    normalized_value: str
    source_record_id: str
    source_attribute: str
    source_file: str | None = None
    extraction_method: str = "column_rule"
    mention_index: int = 0
    char_start: int | None = None
    char_end: int | None = None

    def __post_init__(self) -> None:
        if not self.occurrence_id:
            raise ValueError("occurrence_id must be non-empty.")
        if not self.original_value:
            raise ValueError("original_value must be non-empty.")
        if not self.normalized_value:
            raise ValueError("normalized_value must be non-empty.")
        if self.mention_index < 0:
            raise ValueError(f"mention_index must be >= 0, got {self.mention_index!r}.")
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must both be set or both be None.")
        if self.char_start is not None and self.char_end is not None:
            if self.char_start < 0 or self.char_end < self.char_start:
                raise ValueError(
                    f"Invalid character span ({self.char_start}, {self.char_end})."
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize this normalized mention to a JSON-compatible dictionary."""
        return {
            "occurrence_id": self.occurrence_id,
            "entity_type": self.entity_type.value,
            "original_value": self.original_value,
            "normalized_value": self.normalized_value,
            "source_record_id": self.source_record_id,
            "source_attribute": self.source_attribute,
            "source_file": self.source_file,
            "extraction_method": self.extraction_method,
            "mention_index": self.mention_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }


class EntityNormalizer(Protocol):
    """Protocol for pluggable, deterministic entity normalizers."""

    def normalize(self, value: str, entity_type: EntityType) -> str:
        """Return a normalized representation without mutating the source value."""
        ...


class StandardEntityNormalizer:
    """Default conservative normalizer for the six verified healthcare entity types.

    Dispatches per ``EntityType`` so future type-specific, non-destructive rules
    can be introduced cleanly without altering callers. All six types currently
    apply NFC → whitespace collapse/strip → casefold → NFC while preserving
    titles, generational/professional suffixes, legal designations, punctuation,
    and word boundaries verbatim.
    """

    def __init__(
        self,
        rules: Mapping[EntityType, Callable[[str], str]] | None = None,
    ) -> None:
        default_rules: dict[EntityType, Callable[[str], str]] = {
            EntityType.PATIENT: _base_normalize,
            EntityType.DOCTOR: _base_normalize,
            EntityType.HOSPITAL: _base_normalize,
            EntityType.DIAGNOSIS: _base_normalize,
            EntityType.MEDICATION: _base_normalize,
            EntityType.INSURANCE_PROVIDER: _base_normalize,
        }
        if rules is not None:
            default_rules.update(rules)
        self._rules: dict[EntityType, Callable[[str], str]] = default_rules

    def normalize(self, value: str, entity_type: EntityType) -> str:
        """Normalize ``value`` according to the rule registered for ``entity_type``."""
        if not isinstance(value, str):
            raise TypeError(f"Expected str value to normalize, got {type(value).__name__}.")
        rule = self._rules.get(entity_type)
        if rule is None:
            raise ValueError(f"No normalization rule registered for {entity_type!r}.")
        return rule(value)


def normalize_mention(
    mention: RawEntityMention,
    normalizer: EntityNormalizer | None = None,
) -> NormalizedEntityMention:
    """Normalize a single ``RawEntityMention`` while preserving all provenance."""
    active_normalizer = StandardEntityNormalizer() if normalizer is None else normalizer
    normalized = active_normalizer.normalize(mention.original_value, mention.entity_type)
    return NormalizedEntityMention(
        occurrence_id=mention.occurrence_id,
        entity_type=mention.entity_type,
        original_value=mention.original_value,
        normalized_value=normalized,
        source_record_id=mention.source_record_id,
        source_attribute=mention.source_attribute,
        source_file=mention.source_file,
        extraction_method=mention.extraction_method,
        mention_index=mention.mention_index,
        char_start=mention.char_start,
        char_end=mention.char_end,
    )


def normalize_mentions(
    mentions: Sequence[RawEntityMention],
    normalizer: EntityNormalizer | None = None,
) -> tuple[NormalizedEntityMention, ...]:
    """Normalize a sequence of ``RawEntityMention`` objects without linking."""
    active_normalizer = StandardEntityNormalizer() if normalizer is None else normalizer
    return tuple(normalize_mention(mention, active_normalizer) for mention in mentions)
