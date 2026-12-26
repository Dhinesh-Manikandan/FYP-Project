"""End-to-end orchestrator for Member 3 entity extraction, normalization and linking.

Composes Phase 3 (``ColumnRuleEntityExtractor``), Phase 4 (``normalize_mentions``),
optional Phase 5 advisory duplicate diagnostics (``find_duplicate_diagnostics``),
and Phase 5 conservative linking (``ConservativeEntityLinker``).

Does not implement privacy ledgers, knowledge graphs, privacy policies, or
Member 1 document/RAG processing.
"""

from __future__ import annotations

from pathlib import Path

from .diagnostics import DuplicateDiagnostics, find_duplicate_diagnostics
from .extractor import ColumnRuleEntityExtractor
from .linker import ConservativeEntityLinker, EntityLinker
from .normalizer import EntityNormalizer, normalize_mentions
from .schema import DEFAULT_DATASET_VERSION, SCHEMA_VERSION, ExtractionResult


def run_entity_extraction_with_diagnostics(
    csv_path: str | Path,
    *,
    extractor: ColumnRuleEntityExtractor | None = None,
    normalizer: EntityNormalizer | None = None,
    linker: EntityLinker | None = None,
    include_diagnostics: bool = True,
    encoding: str = "utf-8-sig",
    dataset_version: str = DEFAULT_DATASET_VERSION,
) -> tuple[ExtractionResult, DuplicateDiagnostics | None]:
    """Run extraction → normalization → optional diagnostics → linking on a CSV file."""
    active_extractor = (
        ColumnRuleEntityExtractor(dataset_version=dataset_version)
        if extractor is None
        else extractor
    )
    active_linker = ConservativeEntityLinker() if linker is None else linker

    batch = active_extractor.extract_csv(csv_path, encoding=encoding)
    normalized_mentions = normalize_mentions(batch.mentions, normalizer=normalizer)

    diagnostics: DuplicateDiagnostics | None = None
    advisory_notes = None
    if include_diagnostics:
        diagnostics = find_duplicate_diagnostics(batch.records, normalized_mentions)
        advisory_notes = diagnostics.record_notes

    occurrences, canonical_entities = active_linker.link(
        normalized_mentions,
        records=batch.records,
        advisory_notes=advisory_notes,
    )
    result = ExtractionResult(
        records=batch.records,
        occurrences=occurrences,
        canonical_entities=canonical_entities,
        skipped_fields=batch.skipped_fields,
        schema_version=SCHEMA_VERSION,
    )
    return result, diagnostics


def run_entity_extraction_pipeline(
    csv_path: str | Path,
    *,
    extractor: ColumnRuleEntityExtractor | None = None,
    normalizer: EntityNormalizer | None = None,
    linker: EntityLinker | None = None,
    include_diagnostics: bool = True,
    encoding: str = "utf-8-sig",
    dataset_version: str = DEFAULT_DATASET_VERSION,
) -> ExtractionResult:
    """Run extraction → normalization → linking and return ``ExtractionResult``."""
    result, _ = run_entity_extraction_with_diagnostics(
        csv_path,
        extractor=extractor,
        normalizer=normalizer,
        linker=linker,
        include_diagnostics=include_diagnostics,
        encoding=encoding,
        dataset_version=dataset_version,
    )
    return result
