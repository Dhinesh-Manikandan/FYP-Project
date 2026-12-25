"""Unit tests for Phase 6A JSONL persistence and atomic writes."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from multirag.entities import (
    CANONICAL_ENTITIES_FILENAME,
    ENTITY_OCCURRENCES_FILENAME,
    MANIFEST_FILENAME,
    SCHEMA_VERSION,
    SKIPPED_FIELDS_FILENAME,
    SOURCE_RECORDS_FILENAME,
    CanonicalEntity,
    EntityOccurrence,
    EntityType,
    ExtractionResult,
    JsonlEntityStore,
    LinkMethod,
    LinkStatus,
    SkippedField,
    SourceRecord,
    build_entity_id,
    build_occurrence_id,
    compute_source_row_hash,
    run_entity_extraction_pipeline,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_healthcare.csv"


def _sample_unicode_result() -> ExtractionResult:
    doc_id = build_entity_id(EntityType.DOCTOR, "dr. élise alpha")
    diag_id = build_entity_id(EntityType.DIAGNOSIS, "arthritis")
    rec1 = SourceRecord(
        source_record_id="REC_000001",
        row_index=1,
        source_file="synthetic_unicode.csv",
        source_row_hash=compute_source_row_hash(["Élise", "Arthritis"]),
        metadata={"Age": "34", "Billing Amount": "-10.25"},
    )
    rec2 = SourceRecord(
        source_record_id="REC_000002",
        row_index=2,
        source_file="synthetic_unicode.csv",
        source_row_hash=compute_source_row_hash(["Élise Two", "Arthritis"]),
        metadata={"Age": "41", "Billing Amount": "250.00"},
    )
    occurrences = (
        EntityOccurrence(
            occurrence_id=build_occurrence_id("REC_000001", "Name", EntityType.PATIENT),
            entity_id=None,
            entity_type=EntityType.PATIENT,
            original_value="Élise Synthetic",
            normalized_value="élise synthetic",
            source_record_id="REC_000001",
            source_attribute="Name",
            source_file="synthetic_unicode.csv",
            link_status=LinkStatus.UNLINKED,
            link_method=LinkMethod.NONE,
            link_confidence=None,
            link_notes="Unlinked patient mention.",
        ),
        EntityOccurrence(
            occurrence_id=build_occurrence_id("REC_000001", "Doctor", EntityType.DOCTOR),
            entity_id=doc_id,
            entity_type=EntityType.DOCTOR,
            original_value="Dr. Élise Alpha",
            normalized_value="dr. élise alpha",
            source_record_id="REC_000001",
            source_attribute="Doctor",
            source_file="synthetic_unicode.csv",
            link_status=LinkStatus.PROVISIONAL,
            link_method=LinkMethod.EXACT_NORMALIZED,
            link_confidence=None,
            link_notes="Provisional match.",
        ),
        EntityOccurrence(
            occurrence_id=build_occurrence_id(
                "REC_000001", "Medical Condition", EntityType.DIAGNOSIS
            ),
            entity_id=diag_id,
            entity_type=EntityType.DIAGNOSIS,
            original_value="Arthritis",
            normalized_value="arthritis",
            source_record_id="REC_000001",
            source_attribute="Medical Condition",
            source_file="synthetic_unicode.csv",
            link_status=LinkStatus.CONFIRMED,
            link_method=LinkMethod.EXACT_CONTROLLED_VOCAB,
            link_confidence=1.0,
            link_notes=None,
        ),
        EntityOccurrence(
            occurrence_id=build_occurrence_id(
                "REC_000002", "Medical Condition", EntityType.DIAGNOSIS
            ),
            entity_id=diag_id,
            entity_type=EntityType.DIAGNOSIS,
            original_value="arthritis",
            normalized_value="arthritis",
            source_record_id="REC_000002",
            source_attribute="Medical Condition",
            source_file="synthetic_unicode.csv",
            link_status=LinkStatus.CONFIRMED,
            link_method=LinkMethod.EXACT_CONTROLLED_VOCAB,
            link_confidence=1.0,
            link_notes=None,
        ),
    )
    canonical = (
        CanonicalEntity(
            entity_id=diag_id,
            entity_type=EntityType.DIAGNOSIS,
            canonical_value="arthritis",
            observed_values=("Arthritis", "arthritis"),
            occurrence_count=2,
            source_record_count=2,
            link_status=LinkStatus.CONFIRMED,
            link_method=LinkMethod.EXACT_CONTROLLED_VOCAB,
            link_confidence=1.0,
            notes=None,
        ),
        CanonicalEntity(
            entity_id=doc_id,
            entity_type=EntityType.DOCTOR,
            canonical_value="dr. élise alpha",
            observed_values=("Dr. Élise Alpha",),
            occurrence_count=1,
            source_record_count=1,
            link_status=LinkStatus.PROVISIONAL,
            link_method=LinkMethod.EXACT_NORMALIZED,
            link_confidence=None,
            notes="Provisional match.",
        ),
    )
    skipped = (
        SkippedField(
            source_record_id="REC_000002",
            source_attribute="Medication",
            entity_type=EntityType.MEDICATION,
            raw_value=None,
            reason="missing_or_empty",
        ),
    )
    return ExtractionResult(
        records=(rec1, rec2),
        occurrences=occurrences,
        canonical_entities=canonical,
        skipped_fields=skipped,
    )


def test_save_and_load_round_trip_with_unicode_and_types(tmp_path: Path) -> None:
    target = tmp_path / "intermediate" / "entities"
    store = JsonlEntityStore(target)
    original = _sample_unicode_result()

    manifest = store.save(original, source_file="/some/local/path/synthetic_unicode.csv")

    assert (target / SOURCE_RECORDS_FILENAME).is_file()
    assert (target / ENTITY_OCCURRENCES_FILENAME).is_file()
    assert (target / CANONICAL_ENTITIES_FILENAME).is_file()
    assert (target / SKIPPED_FIELDS_FILENAME).is_file()
    assert (target / MANIFEST_FILENAME).is_file()
    # No leftover temp files.
    assert [p.name for p in target.iterdir() if p.suffix == ".tmp"] == []

    # Manifest stores basename only and valid ISO 8601 timestamp.
    assert manifest.source_file == "synthetic_unicode.csv"
    assert manifest.schema_version == SCHEMA_VERSION
    assert datetime.fromisoformat(manifest.generated_at).tzinfo is not None
    assert manifest.total_source_records == 2
    assert manifest.total_entity_occurrences == 4
    assert manifest.total_canonical_entities == 2
    assert manifest.total_skipped_fields == 1
    assert dict(manifest.occurrence_counts_by_type) == {
        "DIAGNOSIS": 2,
        "DOCTOR": 1,
        "PATIENT": 1,
    }
    assert dict(manifest.occurrence_counts_by_link_status) == {
        "CONFIRMED": 2,
        "PROVISIONAL": 1,
        "UNLINKED": 1,
    }
    assert dict(manifest.canonical_counts_by_type) == {"DIAGNOSIS": 1, "DOCTOR": 1}
    assert dict(manifest.canonical_counts_by_link_status) == {
        "CONFIRMED": 1,
        "PROVISIONAL": 1,
    }

    # Check raw UTF-8 JSONL serialization keeps tuples as arrays, enums as strings,
    # nulls as null, and omits document_id.
    raw_occ_lines = (
        (target / ENTITY_OCCURRENCES_FILENAME).read_text(encoding="utf-8").splitlines()
    )
    assert len(raw_occ_lines) == 4
    assert "Élise Synthetic" in raw_occ_lines[0]
    first_occ_json = json.loads(raw_occ_lines[0])
    assert first_occ_json["entity_id"] is None
    assert first_occ_json["entity_type"] == "PATIENT"
    assert first_occ_json["link_status"] == "UNLINKED"
    assert "document_id" not in first_occ_json

    raw_canon_lines = (
        (target / CANONICAL_ENTITIES_FILENAME).read_text(encoding="utf-8").splitlines()
    )
    first_canon_json = json.loads(raw_canon_lines[0])
    assert isinstance(first_canon_json["observed_values"], list)

    # Full round-trip equality with Python types preserved.
    loaded = store.load_result()
    assert loaded == original
    assert store.load_manifest() == manifest
    assert isinstance(loaded.occurrences[0].entity_type, EntityType)
    assert isinstance(loaded.occurrences[0].link_status, LinkStatus)
    assert isinstance(loaded.occurrences[0].link_method, LinkMethod)
    assert loaded.occurrences[0].entity_id is None
    assert isinstance(loaded.canonical_entities[0].observed_values, tuple)
    assert loaded.occurrences[2].entity_id == loaded.occurrences[3].entity_id


def test_empty_collections_and_repeated_saves(tmp_path: Path) -> None:
    store = JsonlEntityStore(tmp_path / "entities")
    empty = ExtractionResult(
        records=(),
        occurrences=(),
        canonical_entities=(),
        skipped_fields=(),
    )

    store.save(empty, source_file="empty.csv")
    loaded_empty = store.load_result()
    assert loaded_empty == empty
    assert store.load_manifest().total_source_records == 0

    # Repeated overwrite replaces cleanly without duplicating records.
    full = run_entity_extraction_pipeline(FIXTURE_PATH)
    store.save(full, source_file=FIXTURE_PATH.name)
    store.save(full, source_file=FIXTURE_PATH.name)

    reloaded = store.load_result()
    assert reloaded == full
    assert len(reloaded.records) == 4
    assert len(reloaded.occurrences) == 20
    assert len(reloaded.skipped_fields) == 4
    assert [p.name for p in store.output_dir.iterdir() if p.suffix == ".tmp"] == []


def test_staging_failure_preserves_previous_valid_export_and_cleans_temps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonlEntityStore(tmp_path / "entities")
    initial = _sample_unicode_result()
    initial_manifest = store.save(initial, source_file="initial.csv")

    original_stage_jsonl = JsonlEntityStore._stage_jsonl
    call_count = 0

    def failing_stage_jsonl(self: JsonlEntityStore, target_path: Path, items):  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        if call_count == 3:
            raise OSError("Simulated disk failure while staging JSONL.")
        return original_stage_jsonl(self, target_path, items)

    monkeypatch.setattr(JsonlEntityStore, "_stage_jsonl", failing_stage_jsonl)

    with pytest.raises(OSError, match="Simulated disk failure"):
        store.save(
            ExtractionResult((), (), (), ()),
            source_file="broken.csv",
        )

    assert [p.name for p in store.output_dir.iterdir() if p.suffix == ".tmp"] == []
    assert store.load_manifest() == initial_manifest
    assert store.load_result() == initial


def test_replace_failure_removes_stale_manifest_and_cleans_temps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonlEntityStore(tmp_path / "entities")
    store.save(_sample_unicode_result(), source_file="initial.csv")

    real_replace = os.replace
    calls = 0

    def failing_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("Simulated atomic replace failure.")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(OSError, match="Simulated atomic replace failure"):
        store.save(_sample_unicode_result(), source_file="second.csv")

    # Manifest must not falsely certify a partial replace.
    assert not store.manifest_path.exists()
    assert [p.name for p in store.output_dir.iterdir() if p.suffix == ".tmp"] == []


def test_load_rejects_malformed_jsonl_and_missing_files(tmp_path: Path) -> None:
    store = JsonlEntityStore(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        store.load_records()

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / SOURCE_RECORDS_FILENAME).write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        JsonlEntityStore(bad_dir).load_records()
