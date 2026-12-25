"""Conservative, provenance-preserving entity linking (Phase 5).

Implements the finalized linking policy documented in ``docs/entity-schema.md``:

- ``DIAGNOSIS``, ``MEDICATION``, ``INSURANCE_PROVIDER``:
  Exact match against configured normalized controlled vocabularies produces
  ``LinkStatus.CONFIRMED`` with ``LinkMethod.EXACT_CONTROLLED_VOCAB`` and
  ``link_confidence = 1.0``. Any value **not** in the configured controlled
  vocabulary falls back defensively to ``LinkStatus.PROVISIONAL``,
  ``LinkMethod.EXACT_NORMALIZED``, and ``link_confidence = None`` so unlisted
  values are never falsely marked ``CONFIRMED``.
- ``DOCTOR`` and ``HOSPITAL``:
  Exact normalized matching only, retaining ``LinkStatus.PROVISIONAL``,
  ``LinkMethod.EXACT_NORMALIZED``, and ``link_confidence = None``. Titles,
  suffixes, legal designations, and punctuation are never stripped. A
  normalized ``DOCTOR`` name co-occurring across multiple distinct normalized
  hospitals stays **one** ``PROVISIONAL`` canonical entity and records the
  hospital count in advisory notes without assuming verified identity or
  splitting/merging by hospital.
- ``PATIENT``:
  **Never** assigned a canonical ``entity_id``, **never** merged across
  records, and **never** added to ``canonical_entities``. Unique normalized
  names are marked ``UNLINKED``; names appearing in multiple distinct
  ``source_record_id`` rows are marked ``AMBIGUOUS`` with factual collision
  notes.

No fuzzy matching, privacy ledgers, knowledge graphs, or privacy policies are
implemented here.
"""

from __future__ import annotations

from collections import defaultdict
from types import MappingProxyType
from typing import Mapping, Protocol, Sequence

from .normalizer import NormalizedEntityMention
from .schema import (
    CanonicalEntity,
    EntityOccurrence,
    EntityType,
    IdCollisionGuard,
    LinkMethod,
    LinkStatus,
    SourceRecord,
    build_entity_id,
)

DEFAULT_CONTROLLED_VOCABULARIES: Mapping[EntityType, frozenset[str]] = MappingProxyType(
    {
        EntityType.DIAGNOSIS: frozenset(
            {"arthritis", "asthma", "cancer", "diabetes", "hypertension", "obesity"}
        ),
        EntityType.MEDICATION: frozenset(
            {"aspirin", "ibuprofen", "lipitor", "paracetamol", "penicillin"}
        ),
        EntityType.INSURANCE_PROVIDER: frozenset(
            {"aetna", "blue cross", "cigna", "medicare", "unitedhealthcare"}
        ),
    }
)

_CONTROLLED_VOCAB_TYPES: frozenset[EntityType] = frozenset(
    {
        EntityType.DIAGNOSIS,
        EntityType.MEDICATION,
        EntityType.INSURANCE_PROVIDER,
    }
)

_PROVISIONAL_NOTE = (
    "Provisional exact-normalized name match; not a verified real-world identity."
)
_OOV_NOTE = (
    "Value not in configured controlled vocabulary; provisional exact-normalized match."
)
_PATIENT_UNLINKED_NOTE = (
    "No reliable patient identifier present (dataset lacks Subject ID); "
    "single record not linked."
)
_PATIENT_CONFLICT_FIELDS: tuple[str, ...] = ("Gender", "Blood Type", "Age")


class EntityLinker(Protocol):
    """Protocol for conservative, pluggable entity linking."""

    def link(
        self,
        mentions: Sequence[NormalizedEntityMention],
        records: Sequence[SourceRecord] | None = None,
        advisory_notes: Mapping[str, tuple[str, ...]] | None = None,
    ) -> tuple[tuple[EntityOccurrence, ...], tuple[CanonicalEntity, ...]]:
        """Link normalized mentions into occurrences and canonical entities."""
        ...


class ConservativeEntityLinker:
    """Deterministic, conservative linker enforcing the Phase 2/5 schema policy."""

    def __init__(
        self,
        controlled_vocabularies: Mapping[EntityType, frozenset[str]] | None = None,
        id_guard: IdCollisionGuard | None = None,
    ) -> None:
        source_vocabs = (
            DEFAULT_CONTROLLED_VOCABULARIES
            if controlled_vocabularies is None
            else controlled_vocabularies
        )
        normalized_vocabs: dict[EntityType, frozenset[str]] = {}
        for entity_type in _CONTROLLED_VOCAB_TYPES:
            vocab = source_vocabs.get(entity_type, frozenset())
            normalized_vocabs[entity_type] = frozenset(vocab)
        self.controlled_vocabularies: Mapping[EntityType, frozenset[str]] = (
            MappingProxyType(normalized_vocabs)
        )
        self._id_guard = id_guard

    def _compute_doctor_hospital_counts(
        self,
        mentions: Sequence[NormalizedEntityMention],
    ) -> dict[str, int]:
        hospitals_by_record: dict[str, set[str]] = defaultdict(set)
        for mention in mentions:
            if mention.entity_type == EntityType.HOSPITAL:
                hospitals_by_record[mention.source_record_id].add(
                    mention.normalized_value
                )

        hospitals_by_doctor: dict[str, set[str]] = defaultdict(set)
        for mention in mentions:
            if mention.entity_type == EntityType.DOCTOR:
                hospitals_by_doctor[mention.normalized_value].update(
                    hospitals_by_record.get(mention.source_record_id, ())
                )

        return {
            doctor_norm: len(hospitals)
            for doctor_norm, hospitals in hospitals_by_doctor.items()
        }

    def _build_patient_link_note(
        self,
        record_ids: set[str],
        record_by_id: Mapping[str, SourceRecord],
        source_record_id: str,
        advisory_notes: Mapping[str, tuple[str, ...]] | None,
    ) -> tuple[LinkStatus, str]:
        record_count = len(record_ids)
        if record_count <= 1:
            status = LinkStatus.UNLINKED
            parts = [_PATIENT_UNLINKED_NOTE]
        else:
            status = LinkStatus.AMBIGUOUS
            parts = [
                f"Normalized Name appears in {record_count} distinct records "
                "without a reliable patient identifier (Subject ID absent); "
                "not linked or merged."
            ]
            conflicts: list[str] = []
            if record_by_id:
                for field_name in _PATIENT_CONFLICT_FIELDS:
                    observed = {
                        record_by_id[rid].metadata[field_name]
                        for rid in record_ids
                        if rid in record_by_id and field_name in record_by_id[rid].metadata
                    }
                    if len(observed) > 1:
                        conflicts.append(field_name)
            if conflicts:
                parts.append(f"Observed metadata conflicts: {', '.join(conflicts)}.")

        if advisory_notes is not None:
            for extra_note in advisory_notes.get(source_record_id, ()):
                parts.append(extra_note)

        return status, " ".join(parts)

    def _build_canonical_entities(
        self,
        occurrences: Sequence[EntityOccurrence],
    ) -> tuple[CanonicalEntity, ...]:
        grouped: dict[str, list[EntityOccurrence]] = defaultdict(list)
        for occ in occurrences:
            if occ.entity_id is not None:
                grouped[occ.entity_id].append(occ)

        entities: list[CanonicalEntity] = []
        for entity_id, group in grouped.items():
            first = group[0]
            for occ in group[1:]:
                if (
                    occ.entity_type != first.entity_type
                    or occ.normalized_value != first.normalized_value
                    or occ.link_status != first.link_status
                    or occ.link_method != first.link_method
                    or occ.link_confidence != first.link_confidence
                ):
                    raise ValueError(
                        f"Inconsistent linking metadata for canonical entity {entity_id!r}."
                    )

            observed_values = tuple(sorted({occ.original_value for occ in group}))
            source_record_count = len({occ.source_record_id for occ in group})

            entities.append(
                CanonicalEntity(
                    entity_id=entity_id,
                    entity_type=first.entity_type,
                    canonical_value=first.normalized_value,
                    observed_values=observed_values,
                    occurrence_count=len(group),
                    source_record_count=source_record_count,
                    link_status=first.link_status,
                    link_method=first.link_method,
                    link_confidence=first.link_confidence,
                    notes=first.link_notes,
                )
            )

        entities.sort(
            key=lambda ent: (ent.entity_type.value, ent.canonical_value, ent.entity_id)
        )
        return tuple(entities)

    def link(
        self,
        mentions: Sequence[NormalizedEntityMention],
        records: Sequence[SourceRecord] | None = None,
        advisory_notes: Mapping[str, tuple[str, ...]] | None = None,
    ) -> tuple[tuple[EntityOccurrence, ...], tuple[CanonicalEntity, ...]]:
        """Link normalized mentions strictly per Phase 2/5 rules.

        ``advisory_notes`` (e.g. from ``diagnostics.find_duplicate_diagnostics``)
        is purely informational and appended only to ``PATIENT`` ``link_notes``.
        It never changes ``entity_id``, ``link_status``, ``link_method``,
        ``link_confidence``, or ``canonical_entities``.
        """
        guard = IdCollisionGuard() if self._id_guard is None else self._id_guard
        record_by_id: dict[str, SourceRecord] = (
            {} if records is None else {rec.source_record_id: rec for rec in records}
        )

        patient_records_by_norm: dict[str, set[str]] = defaultdict(set)
        for mention in mentions:
            if mention.entity_type == EntityType.PATIENT:
                patient_records_by_norm[mention.normalized_value].add(
                    mention.source_record_id
                )

        doctor_hospital_counts = self._compute_doctor_hospital_counts(mentions)

        occurrences: list[EntityOccurrence] = []
        for mention in mentions:
            entity_type = mention.entity_type

            if entity_type == EntityType.PATIENT:
                record_ids = patient_records_by_norm[mention.normalized_value]
                status, note = self._build_patient_link_note(
                    record_ids=record_ids,
                    record_by_id=record_by_id,
                    source_record_id=mention.source_record_id,
                    advisory_notes=advisory_notes,
                )
                occurrences.append(
                    EntityOccurrence(
                        occurrence_id=mention.occurrence_id,
                        entity_id=None,
                        entity_type=entity_type,
                        original_value=mention.original_value,
                        normalized_value=mention.normalized_value,
                        source_record_id=mention.source_record_id,
                        source_attribute=mention.source_attribute,
                        source_file=mention.source_file,
                        extraction_method=mention.extraction_method,
                        mention_index=mention.mention_index,
                        char_start=mention.char_start,
                        char_end=mention.char_end,
                        link_status=status,
                        link_method=LinkMethod.NONE,
                        link_confidence=None,
                        link_notes=note,
                    )
                )
                continue

            entity_id = build_entity_id(
                entity_type=entity_type,
                normalized_value=mention.normalized_value,
                guard=guard,
            )

            if entity_type in _CONTROLLED_VOCAB_TYPES:
                vocab = self.controlled_vocabularies[entity_type]
                if mention.normalized_value in vocab:
                    status = LinkStatus.CONFIRMED
                    method = LinkMethod.EXACT_CONTROLLED_VOCAB
                    confidence: float | None = 1.0
                    note = None
                else:
                    status = LinkStatus.PROVISIONAL
                    method = LinkMethod.EXACT_NORMALIZED
                    confidence = None
                    note = _OOV_NOTE
            elif entity_type == EntityType.DOCTOR:
                status = LinkStatus.PROVISIONAL
                method = LinkMethod.EXACT_NORMALIZED
                confidence = None
                hospital_count = doctor_hospital_counts.get(mention.normalized_value, 0)
                if hospital_count > 1:
                    note = (
                        f"{_PROVISIONAL_NOTE} Observed across {hospital_count} "
                        "distinct hospitals (not split or merged)."
                    )
                else:
                    note = _PROVISIONAL_NOTE
            elif entity_type == EntityType.HOSPITAL:
                status = LinkStatus.PROVISIONAL
                method = LinkMethod.EXACT_NORMALIZED
                confidence = None
                note = _PROVISIONAL_NOTE
            else:  # pragma: no cover - defensive guard for future EntityType additions
                raise ValueError(f"Unsupported entity type for linking: {entity_type!r}.")

            occurrences.append(
                EntityOccurrence(
                    occurrence_id=mention.occurrence_id,
                    entity_id=entity_id,
                    entity_type=entity_type,
                    original_value=mention.original_value,
                    normalized_value=mention.normalized_value,
                    source_record_id=mention.source_record_id,
                    source_attribute=mention.source_attribute,
                    source_file=mention.source_file,
                    extraction_method=mention.extraction_method,
                    mention_index=mention.mention_index,
                    char_start=mention.char_start,
                    char_end=mention.char_end,
                    link_status=status,
                    link_method=method,
                    link_confidence=confidence,
                    link_notes=note,
                )
            )

        canonical_entities = self._build_canonical_entities(occurrences)
        return tuple(occurrences), canonical_entities
