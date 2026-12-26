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
        source_record_id="healthcare-v2-row-000001",
        row_index=1,
        source_file="synthetic_unicode.csv",
        source_row_hash=compute_source_row_hash(["Élise", "Arthritis"]),
        metadata={"Age": "34", "Billing Amount": "-10.25"},
    )
    rec2 = SourceRecord(
        source_record_id="healthcare-v2-row-000002",
        row_index=2,
        source_file="synthetic_unicode.csv",
        source_row_hash=compute_source_row_hash(["Élise Two", "Arthritis"]),
        metadata={"Age": "41", "Billing Amount": "250.00"},
    )
    occurrences = (
        EntityOccurrence(
            occurrence_id=build_occurrence_id("healthcare-v2-row-000001", "Name", EntityType.PATIENT),
            entity_id=None,
            entity_type=EntityType.PATIENT,
            original_value="Élise Synthetic",
            normalized_value="élise synthetic",
            source_record_id="healthcare-v2-row-000001",
            source_attribute="Name",
            source_file="synthetic_unicode.csv",
            link_status=LinkStatus.UNLINKED,
            link_method=LinkMethod.NONE,
            link_confidence=None,
            link_notes="Unlinked patient mention.",
        ),
        EntityOccurrence(
            occurrence_id=build_occurrence_id("healthcare-v2-row-000001", "Doctor", EntityType.DOCTOR),
            entity_id=doc_id,
            entity_type=EntityType.DOCTOR,
            original_value="Dr. Élise Alpha",
            normalized_value="dr. élise alpha",
            source_record_id="healthcare-v2-row-000001",
            source_attribute="Doctor",
            source_file="synthetic_unicode.csv",
            link_status=LinkStatus.PROVISIONAL,
            link_method=LinkMethod.EXACT_NORMALIZED,
            link_confidence=None,
            link_notes="Provisional match.",
        ),
        EntityOccurrence(
            occurrence_id=build_occurrence_id(
                "healthcare-v2-row-000001", "Medical Condition", EntityType.DIAGNOSIS
            ),
            entity_id=diag_id,
            entity_type=EntityType.DIAGNOSIS,
            original_value="Arthritis",
            normalized_value="arthritis",
            source_record_id="healthcare-v2-row-000001",
            source_attribute="Medical Condition",
            source_file="synthetic_unicode.csv",
            link_status=LinkStatus.CONFIRMED,
            link_method=LinkMethod.EXACT_CONTROLLED_VOCAB,
            link_confidence=1.0,
            link_notes=None,
        ),
        EntityOccurrence(
            occurrence_id=build_occurrence_id(
                "healthcare-v2-row-000002", "Medical Condition", EntityType.DIAGNOSIS
            ),
            entity_id=diag_id,
            entity_type=EntityType.DIAGNOSIS,
            original_value="arthritis",
            normalized_value="arthritis",
            source_record_id="healthcare-v2-row-000002",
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
            source_record_id="healthcare-v2-row-000002",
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


def test_backup_failure_leaves_existing_generation_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonlEntityStore(tmp_path / "entities")
    initial = _sample_unicode_result()
    initial_manifest = store.save(initial, source_file="initial.csv")
    initial_bytes = {
        path.name: path.read_bytes()
        for path in (
            store.records_path,
            store.occurrences_path,
            store.canonical_entities_path,
            store.skipped_fields_path,
            store.manifest_path,
        )
    }

    real_create_backup = JsonlEntityStore._create_backup
    calls = 0

    def failing_backup(self: JsonlEntityStore, target_path: Path) -> Path:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("Simulated backup failure.")
        return real_create_backup(self, target_path)

    monkeypatch.setattr(JsonlEntityStore, "_create_backup", failing_backup)

    with pytest.raises(OSError, match="Simulated backup failure"):
        store.save(ExtractionResult((), (), (), ()), source_file="second.csv")

    assert [p.name for p in store.output_dir.iterdir() if p.suffix in {".tmp", ".bak"}] == []
    assert store.load_manifest() == initial_manifest
    for name, expected in initial_bytes.items():
        assert (store.output_dir / name).read_bytes() == expected


def test_mid_replacement_failure_rolls_back_complete_previous_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonlEntityStore(tmp_path / "entities")
    initial = _sample_unicode_result()
    initial_manifest = store.save(initial, source_file="initial.csv")
    initial_bytes = {
        path.name: path.read_bytes()
        for path in (
            store.records_path,
            store.occurrences_path,
            store.canonical_entities_path,
            store.skipped_fields_path,
            store.manifest_path,
        )
    }

    real_replace = os.replace
    calls = 0

    def failing_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        nonlocal calls
        calls += 1
        # Fail after records_path has already been replaced with the new generation.
        if calls == 2:
            raise OSError("Simulated mid-replacement failure.")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(OSError, match="Simulated mid-replacement failure"):
        store.save(ExtractionResult((), (), (), ()), source_file="second.csv")

    # All five files restored to exact prior generation, zero leftover temp/backup files.
    assert [p.name for p in store.output_dir.iterdir() if p.suffix in {".tmp", ".bak"}] == []
    assert store.manifest_path.is_file()
    assert store.load_manifest() == initial_manifest
    assert store.load_result() == initial
    for name, expected in initial_bytes.items():
        assert (store.output_dir / name).read_bytes() == expected


def test_first_time_save_failure_removes_partial_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonlEntityStore(tmp_path / "first_time")
    real_replace = os.replace
    calls = 0

    def failing_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("Simulated first-time replace failure.")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(OSError, match="Simulated first-time replace failure"):
        store.save(_sample_unicode_result(), source_file="first.csv")

    assert list(store.output_dir.iterdir()) == []


def test_rollback_failure_reports_both_errors_and_preserves_backups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonlEntityStore(tmp_path / "entities")
    store.save(_sample_unicode_result(), source_file="initial.csv")

    real_replace = os.replace
    forward_calls = 0

    def failing_replace_and_rollback(
        src: os.PathLike[str] | str,
        dst: os.PathLike[str] | str,
    ) -> None:
        nonlocal forward_calls
        src_path = Path(src)
        if src_path.suffix == ".bak":
            raise OSError("Simulated rollback failure.")
        forward_calls += 1
        if forward_calls == 2:
            raise OSError("Simulated mid-swap failure.")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace_and_rollback)

    with pytest.raises(RuntimeError) as exc_info:
        store.save(ExtractionResult((), (), (), ()), source_file="second.csv")

    message = str(exc_info.value)
    assert "Simulated mid-swap failure" in message
    assert "Simulated rollback failure" in message
    assert "preserved for manual recovery" in message
    # Manifest must not certify a mixed directory; backups preserved for recovery.
    assert not store.manifest_path.exists()
    remaining_backups = [p for p in store.output_dir.iterdir() if p.suffix == ".bak"]
    assert len(remaining_backups) >= 2
    assert [p for p in store.output_dir.iterdir() if p.suffix == ".tmp"] == []


@pytest.mark.parametrize(
    ("filename", "expected_label"),
    [
        (SOURCE_RECORDS_FILENAME, "source_records"),
        (ENTITY_OCCURRENCES_FILENAME, "entity_occurrences"),
        (CANONICAL_ENTITIES_FILENAME, "canonical_entities"),
        (SKIPPED_FIELDS_FILENAME, "skipped_fields"),
    ],
)
def test_load_result_rejects_manifest_count_mismatch(
    tmp_path: Path,
    filename: str,
    expected_label: str,
) -> None:
    store = JsonlEntityStore(tmp_path / "entities")
    original = _sample_unicode_result()
    store.save(original, source_file="initial.csv")

    # Truncate one JSONL file by removing its last line so count disagrees with manifest.
    target = store.output_dir / filename
    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 1
    target.write_text("\n".join(lines[:-1]) + ("\n" if len(lines) > 1 else ""), encoding="utf-8")

    with pytest.raises(ValueError, match="Manifest count mismatch") as exc_info:
        store.load_result()

    msg = str(exc_info.value)
    assert expected_label in msg
    assert f"expected {len(lines)}" in msg
    assert f"found {len(lines) - 1}" in msg


def _make_generation(label: str, *, include_second_record: bool = False) -> ExtractionResult:
    """Create a synthetic generation with distinct deterministic content."""
    diag_id = build_entity_id(EntityType.DIAGNOSIS, f"condition {label}")
    records = [
        SourceRecord(
            source_record_id=f"gen-{label}-row-000001",
            row_index=1,
            source_file=f"gen_{label}.csv",
            source_row_hash=compute_source_row_hash([label, "1"]),
            metadata={"Generation": label},
        )
    ]
    occurrences = [
        EntityOccurrence(
            occurrence_id=build_occurrence_id(
                f"gen-{label}-row-000001", "Medical Condition", EntityType.DIAGNOSIS
            ),
            entity_id=diag_id,
            entity_type=EntityType.DIAGNOSIS,
            original_value=f"Condition {label}",
            normalized_value=f"condition {label}",
            source_record_id=f"gen-{label}-row-000001",
            source_attribute="Medical Condition",
            source_file=f"gen_{label}.csv",
            link_status=LinkStatus.CONFIRMED,
            link_method=LinkMethod.EXACT_CONTROLLED_VOCAB,
            link_confidence=1.0,
            link_notes=None,
        )
    ]
    if include_second_record:
        records.append(
            SourceRecord(
                source_record_id=f"gen-{label}-row-000002",
                row_index=2,
                source_file=f"gen_{label}.csv",
                source_row_hash=compute_source_row_hash([label, "2"]),
                metadata={"Generation": label},
            )
        )
    canonical = (
        CanonicalEntity(
            entity_id=diag_id,
            entity_type=EntityType.DIAGNOSIS,
            canonical_value=f"condition {label}",
            observed_values=(f"Condition {label}",),
            occurrence_count=1,
            source_record_count=1,
            link_status=LinkStatus.CONFIRMED,
            link_method=LinkMethod.EXACT_CONTROLLED_VOCAB,
            link_confidence=1.0,
            notes=None,
        ),
    )
    return ExtractionResult(
        records=tuple(records),
        occurrences=tuple(occurrences),
        canonical_entities=canonical,
        skipped_fields=(),
    )


def _snapshot_dir(directory: Path) -> dict[str, bytes]:
    return {
        name: (directory / name).read_bytes()
        for name in (
            SOURCE_RECORDS_FILENAME,
            ENTITY_OCCURRENCES_FILENAME,
            CANONICAL_ENTITIES_FILENAME,
            SKIPPED_FIELDS_FILENAME,
            MANIFEST_FILENAME,
        )
    }


def _assert_no_temp_artifacts(parent_dir: Path, active_dir: Path, backup_dir: Path) -> None:
    for entry in parent_dir.iterdir():
        assert not entry.name.endswith(".tmp"), f"Leftover temp entry: {entry}"
        assert not entry.name.endswith(".old"), f"Leftover old backup entry: {entry}"
    for d in (active_dir, backup_dir):
        if d.is_dir():
            assert [p.name for p in d.iterdir() if p.suffix in {".tmp", ".bak"}] == []


def test_persistent_backup_lifecycle_retains_single_previous_generation(
    tmp_path: Path,
) -> None:
    intermediate = tmp_path / "data" / "intermediate"
    active_dir = intermediate / "entities"
    backup_dir = intermediate / "entities_backup"
    historical_dir = intermediate / "entities_backup_pre_phase5"
    historical_dir.mkdir(parents=True)
    historical_marker = historical_dir / MANIFEST_FILENAME
    historical_marker.write_text('{"historical": true}\n', encoding="utf-8")
    historical_bytes = historical_marker.read_bytes()

    store = JsonlEntityStore(active_dir)
    assert store.backup_dir == backup_dir

    gen1 = _make_generation("one")
    gen2 = _make_generation("two", include_second_record=True)
    gen3 = _make_generation("three")

    # 1. First generation creates no backup.
    store.save(gen1, source_file="gen_one.csv")
    gen1_bytes = _snapshot_dir(active_dir)
    assert not backup_dir.exists()
    assert store.load_result() == gen1
    _assert_no_temp_artifacts(intermediate, active_dir, backup_dir)

    # 2. Second generation backs up the first generation as a sibling directory.
    store.save(gen2, source_file="gen_two.csv")
    gen2_bytes = _snapshot_dir(active_dir)
    assert backup_dir.is_dir()
    assert sorted(p.name for p in backup_dir.iterdir()) == sorted(gen1_bytes)
    assert _snapshot_dir(backup_dir) == gen1_bytes
    assert JsonlEntityStore(backup_dir).load_result() == gen1
    assert store.load_result() == gen2
    _assert_no_temp_artifacts(intermediate, active_dir, backup_dir)

    # 3. Third generation replaces the backup with the second generation.
    store.save(gen3, source_file="gen_three.csv")
    assert _snapshot_dir(backup_dir) == gen2_bytes
    assert JsonlEntityStore(backup_dir).load_result() == gen2
    assert store.load_result() == gen3
    # 4. Only one previous generation is retained alongside active and historical.
    assert sorted(p.name for p in intermediate.iterdir()) == [
        "entities",
        "entities_backup",
        "entities_backup_pre_phase5",
    ]
    assert historical_marker.read_bytes() == historical_bytes
    _assert_no_temp_artifacts(intermediate, active_dir, backup_dir)


def test_persistent_backup_not_created_from_partial_or_corrupt_active(
    tmp_path: Path,
) -> None:
    intermediate = tmp_path / "intermediate"
    active_dir = intermediate / "entities"
    backup_dir = intermediate / "entities_backup"
    store = JsonlEntityStore(active_dir)

    # Partial active directory (missing manifest.json) must not become a backup.
    active_dir.mkdir(parents=True)
    (active_dir / SOURCE_RECORDS_FILENAME).write_text("{}\n", encoding="utf-8")
    store.save(_make_generation("valid1"), source_file="valid1.csv")
    assert not backup_dir.exists()

    # Valid backup created on next save.
    valid1_bytes = _snapshot_dir(active_dir)
    store.save(_make_generation("valid2"), source_file="valid2.csv")
    assert _snapshot_dir(backup_dir) == valid1_bytes

    # Corrupt active manifest must not overwrite existing valid backup.
    (active_dir / MANIFEST_FILENAME).write_text("{corrupt", encoding="utf-8")
    store.save(_make_generation("valid3"), source_file="valid3.csv")
    assert _snapshot_dir(backup_dir) == valid1_bytes
    assert store.load_result() == _make_generation("valid3")


def test_backup_dir_inside_output_dir_is_rejected(tmp_path: Path) -> None:
    active_dir = tmp_path / "entities"
    with pytest.raises(ValueError, match="outside output_dir"):
        JsonlEntityStore(active_dir, backup_dir=active_dir / "backup")
    with pytest.raises(ValueError, match="outside output_dir"):
        JsonlEntityStore(active_dir, backup_dir=active_dir)


def test_persistent_backup_staging_failure_aborts_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intermediate = tmp_path / "intermediate"
    active_dir = intermediate / "entities"
    backup_dir = intermediate / "entities_backup"
    store = JsonlEntityStore(active_dir)

    gen1 = _make_generation("one")
    gen2 = _make_generation("two")
    gen3 = _make_generation("three")
    store.save(gen1, source_file="gen_one.csv")
    gen1_bytes = _snapshot_dir(active_dir)
    store.save(gen2, source_file="gen_two.csv")
    gen2_bytes = _snapshot_dir(active_dir)

    real_copy2 = __import__("shutil").copy2
    calls = 0

    def failing_copy2(src, dst, *, follow_symlinks=True):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        # First 5 calls are ephemeral .bak copies inside output_dir; fail during
        # staging into the sibling persistent backup directory.
        if Path(dst).parent != active_dir:
            raise OSError("Simulated persistent backup staging failure.")
        return real_copy2(src, dst, follow_symlinks=follow_symlinks)

    monkeypatch.setattr("multirag.entities.storage.shutil.copy2", failing_copy2)

    with pytest.raises(OSError, match="Simulated persistent backup staging failure"):
        store.save(gen3, source_file="gen_three.csv")

    assert _snapshot_dir(active_dir) == gen2_bytes
    assert _snapshot_dir(backup_dir) == gen1_bytes
    _assert_no_temp_artifacts(intermediate, active_dir, backup_dir)


def test_promotion_failure_on_third_gen_rolls_back_and_preserves_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intermediate = tmp_path / "intermediate"
    active_dir = intermediate / "entities"
    backup_dir = intermediate / "entities_backup"
    store = JsonlEntityStore(active_dir)

    gen1 = _make_generation("one")
    gen2 = _make_generation("two")
    gen3 = _make_generation("three")
    store.save(gen1, source_file="gen_one.csv")
    gen1_bytes = _snapshot_dir(active_dir)
    store.save(gen2, source_file="gen_two.csv")
    gen2_bytes = _snapshot_dir(active_dir)

    real_replace = os.replace
    calls = 0

    def failing_promote(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("Simulated promotion failure.")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_promote)

    with pytest.raises(OSError, match="Simulated promotion failure"):
        store.save(gen3, source_file="gen_three.csv")

    assert _snapshot_dir(active_dir) == gen2_bytes
    assert _snapshot_dir(backup_dir) == gen1_bytes
    _assert_no_temp_artifacts(intermediate, active_dir, backup_dir)


def test_backup_rotation_failure_restores_previous_backup_and_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intermediate = tmp_path / "intermediate"
    active_dir = intermediate / "entities"
    backup_dir = intermediate / "entities_backup"
    store = JsonlEntityStore(active_dir)

    gen1 = _make_generation("one")
    gen2 = _make_generation("two")
    gen3 = _make_generation("three")
    store.save(gen1, source_file="gen_one.csv")
    gen1_bytes = _snapshot_dir(active_dir)
    store.save(gen2, source_file="gen_two.csv")
    gen2_bytes = _snapshot_dir(active_dir)

    real_replace = os.replace

    # Case A: Moving existing backup_dir aside fails.
    def fail_move_old_backup(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        if Path(src) == backup_dir:
            raise OSError("Simulated backup move-aside failure.")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_move_old_backup)

    with pytest.raises(OSError, match="Simulated backup move-aside failure"):
        store.save(gen3, source_file="gen_three.csv")

    assert _snapshot_dir(active_dir) == gen2_bytes
    assert _snapshot_dir(backup_dir) == gen1_bytes
    _assert_no_temp_artifacts(intermediate, active_dir, backup_dir)

    # Case B: Moving new staged backup into backup_dir fails after old backup moved aside.
    def fail_promote_new_backup(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        src_path = Path(src)
        if Path(dst) == backup_dir and src_path.name.endswith(".tmp"):
            raise OSError("Simulated backup promote failure.")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_promote_new_backup)

    with pytest.raises(OSError, match="Simulated backup promote failure"):
        store.save(gen3, source_file="gen_three.csv")

    assert _snapshot_dir(active_dir) == gen2_bytes
    assert _snapshot_dir(backup_dir) == gen1_bytes
    _assert_no_temp_artifacts(intermediate, active_dir, backup_dir)


def test_backup_rotation_double_failure_preserves_recovery_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intermediate = tmp_path / "intermediate"
    active_dir = intermediate / "entities"
    backup_dir = intermediate / "entities_backup"
    store = JsonlEntityStore(active_dir)

    gen1 = _make_generation("one")
    gen2 = _make_generation("two")
    gen3 = _make_generation("three")
    store.save(gen1, source_file="gen_one.csv")
    gen1_bytes = _snapshot_dir(active_dir)
    store.save(gen2, source_file="gen_two.csv")
    gen2_bytes = _snapshot_dir(active_dir)

    real_replace = os.replace

    def fail_promote_and_restore(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        src_path = Path(src)
        if Path(dst) == backup_dir and src_path.name.endswith(".tmp"):
            raise OSError("Simulated backup promote failure.")
        if Path(dst) == backup_dir and src_path.name.endswith(".old"):
            raise OSError("Simulated backup restore failure.")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_promote_and_restore)

    with pytest.raises(RuntimeError) as exc_info:
        store.save(gen3, source_file="gen_three.csv")

    msg = str(exc_info.value)
    assert "Simulated backup promote failure" in msg
    assert "Simulated backup restore failure" in msg
    assert "preserved for manual recovery" in msg

    # Active generation was restored cleanly to gen2.
    assert _snapshot_dir(active_dir) == gen2_bytes
    # Displaced previous backup (gen1) and staged replacement (gen2) preserved.
    old_dirs = [p for p in intermediate.iterdir() if p.name.endswith(".old")]
    tmp_dirs = [p for p in intermediate.iterdir() if p.name.endswith(".tmp")]
    assert len(old_dirs) == 1
    assert _snapshot_dir(old_dirs[0]) == gen1_bytes
    assert len(tmp_dirs) == 1
    assert _snapshot_dir(tmp_dirs[0]) == gen2_bytes


def test_load_rejects_malformed_jsonl_and_missing_files(tmp_path: Path) -> None:
    store = JsonlEntityStore(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        store.load_records()

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / SOURCE_RECORDS_FILENAME).write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        JsonlEntityStore(bad_dir).load_records()
