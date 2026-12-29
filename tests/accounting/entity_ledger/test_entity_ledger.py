"""Tests for Phase 5A-5D Entity-Level Privacy Ledger.

Uses synthetic test data exclusively; never reads or modifies project datasets
or entity exports.
"""

from __future__ import annotations

import ast
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from multirag.accounting import (
    AttributeEntityAttribution,
    DerivedStatePersistenceError,
    DocumentExposureEvent,
    DocumentPrivacyLedger,
    ENTITY_EVENTS_FILENAME,
    ENTITY_MANIFEST_FILENAME,
    ENTITY_STATES_FILENAME,
    EntityExposureEvent,
    EntityExposureState,
    EntityGenerationError,
    EntityPrivacyLedger,
    IdempotencyConflictError,
    InMemoryEntityAttributionResolver,
    JsonlDocumentLedgerStore,
    JsonlEntityAttributionResolver,
    JsonlEntityLedgerStore,
    LedgerError,
    UNATTRIBUTED_METADATA_COLUMNS,
    ZeroExposureCostModel,
    derive_entity_event_id,
)
from multirag.privacy import (
    EvidenceItem,
    PrivacyAction,
    ScreeningResult,
    load_policy,
    screen_response,
)

UTC_T0 = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
UTC_T1 = UTC_T0 + timedelta(minutes=5)


def _write_synthetic_entity_store(
    directory: Path,
    records: list[dict[str, Any]],
    occurrences: list[dict[str, Any]],
    *,
    schema_version: str = "1.0.0",
    generated_at: str = "2026-12-29T10:00:00+00:00",
    manifest_extra: dict[str, Any] | None = None,
    override_total_records: int | None = None,
    override_total_occurrences: int | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "source_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records),
        encoding="utf-8",
    )
    (directory / "entity_occurrences.jsonl").write_text(
        "".join(json.dumps(o) + "\n" for o in occurrences),
        encoding="utf-8",
    )
    manifest: dict[str, Any] = {
        "schema_version": schema_version,
        "source_file": "synthetic.csv",
        "generated_at": generated_at,
        "total_source_records": (
            len(records)
            if override_total_records is None
            else override_total_records
        ),
        "total_entity_occurrences": (
            len(occurrences)
            if override_total_occurrences is None
            else override_total_occurrences
        ),
        "total_canonical_entities": 0,
        "total_skipped_fields": 0,
        "occurrence_counts_by_type": {},
        "occurrence_counts_by_link_status": {},
        "canonical_counts_by_type": {},
        "canonical_counts_by_link_status": {},
    }
    if manifest_extra:
        manifest.update(manifest_extra)
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return directory


def _syn_record(rec_id: str, row_index: int) -> dict[str, Any]:
    return {
        "source_record_id": rec_id,
        "row_index": row_index,
        "source_file": "synthetic.csv",
        "source_row_hash": f"hash-{row_index}",
        "metadata": {},
    }


def _syn_occ(
    *,
    occ_id: str,
    rec_id: str,
    source_attribute: str,
    entity_type: str,
    entity_id: str | None,
    link_status: str,
    link_method: str,
) -> dict[str, Any]:
    return {
        "occurrence_id": occ_id,
        "entity_id": entity_id,
        "entity_type": entity_type,
        "original_value": "SYN_VAL",
        "normalized_value": "syn_val",
        "source_record_id": rec_id,
        "source_attribute": source_attribute,
        "source_file": "synthetic.csv",
        "extraction_method": "column_rule",
        "mention_index": 0,
        "char_start": None,
        "char_end": None,
        "link_status": link_status,
        "link_method": link_method,
        "link_confidence": 1.0 if link_status == "CONFIRMED" else None,
        "link_notes": None,
    }


def _doc_event(
    *,
    event_id: str,
    seq: int,
    dataset_version: str = "2",
    document_id: str = "doc-healthcare-v2-row-000001",
    source_record_id: str | None = "healthcare-v2-row-000001",
    chunk_id: str | None = "doc-healthcare-v2-row-000001-chunk-0001",
    attribute: str = "Medical Condition",
    applied_action: str = "ALLOW",
    released_in_response: bool = True,
    value_was_missing: bool = False,
    entity_ids: tuple[str, ...] = (),
) -> DocumentExposureEvent:
    return DocumentExposureEvent(
        event_id=event_id,
        sequence_number=seq,
        recorded_at=UTC_T0,
        dataset_version=dataset_version,
        document_id=document_id,
        source_record_id=source_record_id,
        chunk_id=chunk_id,
        attribute=attribute,
        applied_action=applied_action,
        released_in_response=released_in_response,
        value_was_missing=value_was_missing,
        entity_ids=entity_ids,
    )


def test_attribution_and_entity_model_validation() -> None:
    # Valid CONFIRMED attribution.
    confirmed = AttributeEntityAttribution(
        dataset_version="2",
        source_record_id="healthcare-v2-row-000001",
        source_attribute="Medical Condition",
        occurrence_id="OCC_1",
        entity_id="ENT_DIAG_1",
        entity_type="DIAGNOSIS",
        link_status="CONFIRMED",
        link_method="EXACT_CONTROLLED_VOCAB",
        resolution_status="RESOLVED",
    )
    assert confirmed.entity_id == "ENT_DIAG_1"

    # PATIENT can never have a canonical entity_id.
    with pytest.raises(ValueError, match="PATIENT"):
        AttributeEntityAttribution(
            dataset_version="2",
            source_record_id="healthcare-v2-row-000001",
            source_attribute="Name",
            occurrence_id="OCC_PAT",
            entity_id="ENT_PAT_FAKE",
            entity_type="PATIENT",
            link_status="UNLINKED",
            link_method="NONE",
            resolution_status="RESOLVED",
        )

    # AMBIGUOUS / UNLINKED cannot carry canonical entity_id.
    for status in ("AMBIGUOUS", "UNLINKED"):
        with pytest.raises(ValueError, match="canonical entity_id"):
            AttributeEntityAttribution(
                dataset_version="2",
                source_record_id="healthcare-v2-row-000001",
                source_attribute="Name",
                occurrence_id="OCC_PAT",
                entity_id="ENT_FAKE",
                entity_type="PATIENT",
                link_status=status,
                link_method="NONE",
                resolution_status="RESOLVED",
            )

    # UNATTRIBUTED cannot carry entity_id or occurrence_id or RESOLVED status.
    with pytest.raises(ValueError, match="UNATTRIBUTED"):
        AttributeEntityAttribution(
            dataset_version="2",
            source_record_id="healthcare-v2-row-000001",
            source_attribute="Age",
            occurrence_id="OCC_BAD",
            entity_id=None,
            entity_type=None,
            link_status="UNATTRIBUTED",
            link_method=None,
            resolution_status="NO_OCCURRENCE",
        )
    with pytest.raises(ValueError, match="UNATTRIBUTED"):
        AttributeEntityAttribution(
            dataset_version="2",
            source_record_id="healthcare-v2-row-000001",
            source_attribute="Age",
            occurrence_id=None,
            entity_id=None,
            entity_type=None,
            link_status="UNATTRIBUTED",
            link_method=None,
            resolution_status="RESOLVED",
        )

    # Event rejects released_in_response=True for blocked/missing and rejects extra keys.
    base_evt = dict(
        event_id="EEVT_1",
        source_document_event_id="EVT_1",
        sequence_number=1,
        recorded_at=UTC_T0,
        dataset_version="2",
        document_id="doc-1",
        source_record_id="healthcare-v2-row-000001",
        chunk_id="chunk-1",
        occurrence_id="OCC_1",
        entity_id="ENT_DIAG_1",
        entity_type="DIAGNOSIS",
        link_status="CONFIRMED",
        link_method="EXACT_CONTROLLED_VOCAB",
        resolution_status="RESOLVED",
        attribute="Medical Condition",
        applied_action="REDACT",
        released_in_response=True,
        value_was_missing=False,
    )
    with pytest.raises(ValueError, match="released_in_response"):
        EntityExposureEvent(**base_evt)

    valid_evt = EntityExposureEvent(**{**base_evt, "released_in_response": False})
    with pytest.raises(LedgerError, match="Unexpected field"):
        EntityExposureEvent.from_dict(
            {**valid_evt.to_dict(), "transformed_value": "40-49"}
        )

    # UNATTRIBUTED cannot enter EntityExposureState.
    with pytest.raises(ValueError, match="UNATTRIBUTED"):
        EntityExposureState(
            dataset_version="2",
            link_status="UNATTRIBUTED",
            entity_id=None,
            entity_type=None,
            state_key="k",
        )

    # Reserved reference-ledger fields remain inactive defaults.
    empty = EntityExposureState.empty(
        dataset_version="2",
        link_status="CONFIRMED",
        state_key="ENT_DIAG_1",
        entity_type="DIAGNOSIS",
    )
    assert empty.cumulative_exposure == 0.0
    assert empty.n_ret == 0
    assert empty.n_ctx == 0
    assert empty.n_align == 0
    assert empty.retrieval_epsilon_used == 0.0
    assert empty.transformation_epsilon_used == 0.0
    assert empty.generation_epsilon_used == 0.0
    assert empty.normalized_exposure is None
    assert empty.remaining_budget is None


def test_jsonl_resolver_statuses_aliases_and_generation_checks(tmp_path: Path) -> None:
    r1 = "healthcare-v2-row-000001"
    r2 = "healthcare-v2-row-000002"
    entities_dir = _write_synthetic_entity_store(
        tmp_path / "entities",
        records=[_syn_record(r1, 1), _syn_record(r2, 2)],
        occurrences=[
            _syn_occ(
                occ_id="OCC_DIAG_1",
                rec_id=r1,
                source_attribute="Medical Condition",
                entity_type="DIAGNOSIS",
                entity_id="ENT_DIAG_1",
                link_status="CONFIRMED",
                link_method="EXACT_CONTROLLED_VOCAB",
            ),
            _syn_occ(
                occ_id="OCC_DOC_1",
                rec_id=r1,
                source_attribute="Doctor",
                entity_type="DOCTOR",
                entity_id="ENT_DOC_1",
                link_status="PROVISIONAL",
                link_method="EXACT_NORMALIZED",
            ),
            _syn_occ(
                occ_id="OCC_PAT_1",
                rec_id=r1,
                source_attribute="Name",
                entity_type="PATIENT",
                entity_id=None,
                link_status="UNLINKED",
                link_method="NONE",
            ),
            _syn_occ(
                occ_id="OCC_PAT_2",
                rec_id=r2,
                source_attribute="Name",
                entity_type="PATIENT",
                entity_id=None,
                link_status="AMBIGUOUS",
                link_method="NONE",
            ),
            # Multi-match ambiguous case on same (source_record_id, source_attribute).
            _syn_occ(
                occ_id="OCC_MED_A",
                rec_id=r2,
                source_attribute="Medication",
                entity_type="MEDICATION",
                entity_id="ENT_MED_A",
                link_status="CONFIRMED",
                link_method="EXACT_CONTROLLED_VOCAB",
            ),
            _syn_occ(
                occ_id="OCC_MED_B",
                rec_id=r2,
                source_attribute="Medication",
                entity_type="MEDICATION",
                entity_id="ENT_MED_B",
                link_status="CONFIRMED",
                link_method="EXACT_CONTROLLED_VOCAB",
            ),
        ],
    )

    resolver = JsonlEntityAttributionResolver(
        entities_dir,
        dataset_version="2",
        expected_schema_version="1.0.0",
        expected_generated_at="2026-12-29T10:00:00+00:00",
    )

    # Exact alias resolution ("diagnosis" -> "Medical Condition").
    res_alias = resolver.resolve("2", r1, "diagnosis")[0]
    assert res_alias.link_status == "CONFIRMED"
    assert res_alias.entity_id == "ENT_DIAG_1"
    assert res_alias.source_attribute == "Medical Condition"
    assert res_alias.resolution_status == "RESOLVED"

    # Fuzzy spelling must NOT match.
    res_fuzzy = resolver.resolve("2", r1, "diagnosiss")[0]
    assert res_fuzzy.link_status == "UNATTRIBUTED"
    assert res_fuzzy.resolution_status == "NO_OCCURRENCE"

    # PROVISIONAL, UNLINKED, AMBIGUOUS.
    assert resolver.resolve("2", r1, "Doctor")[0].link_status == "PROVISIONAL"
    pat_unlinked = resolver.resolve("2", r1, "Name")[0]
    assert pat_unlinked.link_status == "UNLINKED"
    assert pat_unlinked.entity_id is None
    pat_amb = resolver.resolve("2", r2, "Name")[0]
    assert pat_amb.link_status == "AMBIGUOUS"
    assert pat_amb.entity_id is None

    # Missing source_record_id.
    res_missing = resolver.resolve("2", None, "Medical Condition")[0]
    assert res_missing.link_status == "UNATTRIBUTED"
    assert res_missing.resolution_status == "MISSING_SOURCE_RECORD_ID"

    # NO_OCCURRENCE for non-entity metadata column.
    res_meta = resolver.resolve("2", r1, "Age")[0]
    assert res_meta.link_status == "UNATTRIBUTED"
    assert res_meta.resolution_status == "NO_OCCURRENCE"

    # MULTI_MATCH_AMBIGUOUS never arbitrarily picks the first occurrence.
    res_multi = resolver.resolve("2", r2, "Medication")[0]
    assert res_multi.link_status == "UNATTRIBUTED"
    assert res_multi.resolution_status == "MULTI_MATCH_AMBIGUOUS"
    assert res_multi.entity_id is None
    assert res_multi.occurrence_id is None

    # Dataset version mismatch on resolve() fails closed.
    with pytest.raises(EntityGenerationError, match="Dataset version mismatch"):
        resolver.resolve("3", r1, "Medical Condition")

    # Dataset version mismatch at load time fails closed.
    with pytest.raises(EntityGenerationError, match="dataset_version"):
        JsonlEntityAttributionResolver(entities_dir, dataset_version="3")

    # Stale generation timestamp fails closed.
    with pytest.raises(EntityGenerationError, match="Stale"):
        JsonlEntityAttributionResolver(
            entities_dir,
            dataset_version="2",
            expected_generated_at="2026-12-01T00:00:00+00:00",
        )

    # Manifest count mismatch fails closed.
    bad_dir = _write_synthetic_entity_store(
        tmp_path / "entities_bad_count",
        records=[_syn_record(r1, 1)],
        occurrences=[],
        override_total_records=99,
    )
    with pytest.raises(EntityGenerationError, match="total_source_records"):
        JsonlEntityAttributionResolver(bad_dir, dataset_version="2")

    # Empty store without dataset_version in manifest fails closed.
    empty_dir = _write_synthetic_entity_store(
        tmp_path / "entities_empty",
        records=[],
        occurrences=[],
    )
    with pytest.raises(EntityGenerationError, match="Cannot establish"):
        JsonlEntityAttributionResolver(empty_dir, dataset_version="2")


def test_four_status_aggregation_isolation_and_unattributed_metadata(
    tmp_path: Path,
) -> None:
    r1 = "healthcare-v2-row-000001"
    r2 = "healthcare-v2-row-000002"
    resolver = InMemoryEntityAttributionResolver(
        dataset_version="2",
        occurrences=[
            _syn_occ(
                occ_id="OCC_DIAG_R1",
                rec_id=r1,
                source_attribute="Medical Condition",
                entity_type="DIAGNOSIS",
                entity_id="ENT_DIAG_SHARED",
                link_status="CONFIRMED",
                link_method="EXACT_CONTROLLED_VOCAB",
            ),
            _syn_occ(
                occ_id="OCC_DIAG_R2",
                rec_id=r2,
                source_attribute="Medical Condition",
                entity_type="DIAGNOSIS",
                entity_id="ENT_DIAG_SHARED",
                link_status="CONFIRMED",
                link_method="EXACT_CONTROLLED_VOCAB",
            ),
            _syn_occ(
                occ_id="OCC_DOC_R1",
                rec_id=r1,
                source_attribute="Doctor",
                entity_type="DOCTOR",
                entity_id="ENT_DOC_1",
                link_status="PROVISIONAL",
                link_method="EXACT_NORMALIZED",
            ),
            _syn_occ(
                occ_id="OCC_HOSP_R1",
                rec_id=r1,
                source_attribute="Hospital",
                entity_type="HOSPITAL",
                entity_id="ENT_HOSP_1",
                link_status="PROVISIONAL",
                link_method="EXACT_NORMALIZED",
            ),
            _syn_occ(
                occ_id="OCC_PAT_AMB",
                rec_id=r1,
                source_attribute="Name",
                entity_type="PATIENT",
                entity_id=None,
                link_status="AMBIGUOUS",
                link_method="NONE",
            ),
            _syn_occ(
                occ_id="OCC_PAT_UNL",
                rec_id=r2,
                source_attribute="Name",
                entity_type="PATIENT",
                entity_id=None,
                link_status="UNLINKED",
                link_method="NONE",
            ),
        ],
    )
    store = JsonlEntityLedgerStore(tmp_path / "entity_ledger")
    ledger = EntityPrivacyLedger(store, resolver, clock=lambda: UTC_T0)

    # Rejects ScreeningResult directly.
    bad_screening = ScreeningResult(
        approved=True,
        action=PrivacyAction.ALLOW,
        original_text="",
        screened_text="",
        reason="bad",
    )
    with pytest.raises(TypeError, match="DocumentExposureEvent"):
        ledger.record_document_events([bad_screening])  # type: ignore[list-item]

    doc_events = [
        # Two documents / source records sharing one CONFIRMED concept entity.
        _doc_event(
            event_id="EVT_1",
            seq=1,
            document_id="doc-1",
            source_record_id=r1,
            attribute="Medical Condition",
            applied_action="ALLOW",
            released_in_response=True,
            entity_ids=("ENT_FAKE_FROM_EVIDENCE",),
        ),
        _doc_event(
            event_id="EVT_2",
            seq=2,
            document_id="doc-2",
            source_record_id=r2,
            attribute="Medical Condition",
            applied_action="ALLOW",
            released_in_response=False,  # evaluated only!
            entity_ids=("ENT_FAKE_FROM_EVIDENCE",),
        ),
        # PROVISIONAL Doctor + Hospital (must NOT merge into CONFIRMED).
        _doc_event(
            event_id="EVT_3",
            seq=3,
            document_id="doc-1",
            source_record_id=r1,
            attribute="Doctor",
            applied_action="GENERALIZE",
            released_in_response=True,
        ),
        _doc_event(
            event_id="EVT_4",
            seq=4,
            document_id="doc-1",
            source_record_id=r1,
            attribute="Hospital",
            applied_action="REDACT",
            released_in_response=False,
        ),
        # AMBIGUOUS and UNLINKED PATIENT occurrences (occurrence-level only).
        _doc_event(
            event_id="EVT_5",
            seq=5,
            document_id="doc-1",
            source_record_id=r1,
            attribute="Name",
            applied_action="REDACT",
            released_in_response=False,
        ),
        _doc_event(
            event_id="EVT_6",
            seq=6,
            document_id="doc-2",
            source_record_id=r2,
            attribute="Name",
            applied_action="REDACT",
            released_in_response=False,
        ),
        # All 9 non-entity metadata columns must remain UNATTRIBUTED even when
        # evidence-level entity_ids contains ENT_DIAG_SHARED!
        *[
            _doc_event(
                event_id=f"EVT_META_{idx}",
                seq=7 + idx,
                document_id="doc-1",
                source_record_id=r1,
                attribute=col,
                applied_action="ALLOW",
                released_in_response=True,
                entity_ids=("ENT_DIAG_SHARED",),
            )
            for idx, col in enumerate(sorted(UNATTRIBUTED_METADATA_COLUMNS))
        ],
    ]

    ledger.record_document_events(doc_events)

    # CONFIRMED aggregated across doc-1 and doc-2, with zero pollution from
    # evidence-level entity_ids or UNATTRIBUTED metadata columns.
    diag_state = ledger.get_entity_state("ENT_DIAG_SHARED", dataset_version="2")
    assert diag_state.event_count == 2
    assert diag_state.released_event_count == 1
    assert diag_state.blocked_event_count == 0
    assert diag_state.document_ids == ("doc-1", "doc-2")
    assert diag_state.source_record_ids == (r1, r2)
    assert diag_state.evaluated_attributes == frozenset({"Medical Condition"})
    assert diag_state.released_attributes == frozenset({"Medical Condition"})
    assert diag_state.cumulative_exposure == 0.0

    # Evidence-level fake entity ID was never inferred.
    assert (
        ledger.get_entity_state("ENT_FAKE_FROM_EVIDENCE", dataset_version="2").event_count
        == 0
    )

    # Unknown entity returns empty CONFIRMED state.
    assert ledger.get_entity_state("ENT_UNKNOWN", dataset_version="2").event_count == 0

    # PROVISIONAL Doctor is invisible to get_entity_state() (CONFIRMED default).
    assert ledger.get_entity_state("ENT_DOC_1", dataset_version="2").event_count == 0
    doc_prov = ledger.get_provisional_state("ENT_DOC_1", dataset_version="2")
    assert doc_prov.event_count == 1
    assert doc_prov.released_event_count == 1
    assert doc_prov.link_status == "PROVISIONAL"

    hosp_prov = ledger.get_provisional_state("ENT_HOSP_1", dataset_version="2")
    assert hosp_prov.event_count == 1
    assert hosp_prov.blocked_event_count == 1
    assert hosp_prov.released_event_count == 0

    # AMBIGUOUS & UNLINKED kept at occurrence scope only.
    amb_state = ledger.get_occurrence_state(
        "OCC_PAT_AMB", dataset_version="2", link_status="AMBIGUOUS"
    )
    assert amb_state.entity_id is None
    assert amb_state.blocked_event_count == 1
    unl_state = ledger.get_occurrence_state(
        "OCC_PAT_UNL", dataset_version="2", link_status="UNLINKED"
    )
    assert unl_state.entity_id is None
    assert unl_state.blocked_event_count == 1

    # All 9 metadata columns exist in event history as UNATTRIBUTED only.
    unattr_events = ledger.get_history(link_status="UNATTRIBUTED")
    assert len(unattr_events) == 9
    assert {e.attribute for e in unattr_events} == UNATTRIBUTED_METADATA_COLUMNS
    assert all(e.entity_id is None and e.occurrence_id is None for e in unattr_events)
    assert ledger.load_manifest().state_count == 5  # 1 CONFIRMED + 2 PROVISIONAL + 2 PATIENT occ
    assert ledger.load_manifest().event_count == 15
    assert ledger.load_manifest().last_document_sequence_number == 15

    # Ensure ZeroExposureCostModel keeps cumulative_exposure = 0.0.
    assert ZeroExposureCostModel().compute_delta(
        attribute="Medical Condition",
        applied_action="ALLOW",
        released_in_response=True,
        value_was_missing=False,
    ) == 0.0


def test_end_to_end_no_sensitive_values_and_no_entity_module_import(
    tmp_path: Path,
) -> None:
    policy = load_policy()
    secret_name = "Zelda Testperson"
    secret_condition = "Diabetes"
    secret_age = "47"
    r1 = "healthcare-v2-row-000001"

    entities_dir = _write_synthetic_entity_store(
        tmp_path / "entities",
        records=[_syn_record(r1, 1)],
        occurrences=[
            _syn_occ(
                occ_id="OCC_DIAG_E2E",
                rec_id=r1,
                source_attribute="Medical Condition",
                entity_type="DIAGNOSIS",
                entity_id="ENT_DIAG_DIAB",
                link_status="CONFIRMED",
                link_method="EXACT_CONTROLLED_VOCAB",
            ),
            _syn_occ(
                occ_id="OCC_PAT_E2E",
                rec_id=r1,
                source_attribute="Name",
                entity_type="PATIENT",
                entity_id=None,
                link_status="UNLINKED",
                link_method="NONE",
            ),
        ],
    )
    doc_store = JsonlDocumentLedgerStore(tmp_path / "document_ledger")
    doc_ledger = DocumentPrivacyLedger(doc_store, clock=lambda: UTC_T0)
    ent_resolver = JsonlEntityAttributionResolver(entities_dir, dataset_version="2")
    ent_store = JsonlEntityLedgerStore(tmp_path / "entity_ledger")
    ent_ledger = EntityPrivacyLedger(ent_store, ent_resolver, clock=lambda: UTC_T0)

    evidence = EvidenceItem(
        document_id=f"doc-{r1}",
        chunk_id=f"doc-{r1}-chunk-0001",
        source_record_id=r1,
        entity_ids=("ENT_DIAG_DIAB",),
        text=f"Name: {secret_name}\nAge: {secret_age}\nMedical Condition: {secret_condition}",
        attributes={
            "Name": secret_name,
            "Age": secret_age,
            "Medical Condition": secret_condition,
        },
    )
    decision = policy.evaluate_evidence(evidence)
    draft = f"Patient {secret_name}, aged 40-49, diagnosed with {secret_condition}."
    screening = screen_response(draft, [decision], policy)
    doc_ledger.record_screening_result(
        screening, dataset_version="2", idempotency_key="req-e2e-ent-1"
    )
    ent_ledger.replay_from_document_store(doc_store)

    forbidden = [
        secret_name,
        secret_condition,
        secret_age,
        "40-49",
        "transformed_value",
        "original_text",
        "matched_text",
        "protected_values",
    ]
    for filename in (
        ENTITY_EVENTS_FILENAME,
        ENTITY_STATES_FILENAME,
        ENTITY_MANIFEST_FILENAME,
    ):
        raw = (ent_store.output_dir / filename).read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in raw, f"Found forbidden token {token!r} in {filename}"

    # Verify multirag.accounting never imports multirag.entities.
    accounting_mods = [
        name for name in sys.modules if name.startswith("multirag.accounting")
    ]
    assert accounting_mods
    for mod_name in accounting_mods:
        source_path = getattr(sys.modules[mod_name], "__file__", "") or ""
        if source_path.endswith(".py"):
            tree = ast.parse(Path(source_path).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(
                        not alias.name.startswith("multirag.entities")
                        for alias in node.names
                    )
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    assert not node.module.startswith("multirag.entities")


def test_idempotency_conflict_replay_and_snapshot_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r1 = "healthcare-v2-row-000001"
    r2 = "healthcare-v2-row-000002"
    doc_store = JsonlDocumentLedgerStore(tmp_path / "document_ledger")
    e1 = _doc_event(event_id="EVT_D1", seq=1, source_record_id=r1, document_id="doc-1")
    e2 = _doc_event(event_id="EVT_D2", seq=2, source_record_id=r2, document_id="doc-2")
    doc_store.append_events([e1])

    resolver = InMemoryEntityAttributionResolver(
        dataset_version="2",
        occurrences=[
            _syn_occ(
                occ_id="OCC_1",
                rec_id=r1,
                source_attribute="Medical Condition",
                entity_type="DIAGNOSIS",
                entity_id="ENT_DIAG_1",
                link_status="CONFIRMED",
                link_method="EXACT_CONTROLLED_VOCAB",
            ),
            _syn_occ(
                occ_id="OCC_2",
                rec_id=r2,
                source_attribute="Medical Condition",
                entity_type="DIAGNOSIS",
                entity_id="ENT_DIAG_1",
                link_status="CONFIRMED",
                link_method="EXACT_CONTROLLED_VOCAB",
            ),
        ],
    )
    ent_store = JsonlEntityLedgerStore(tmp_path / "entity_ledger")
    ent_ledger = EntityPrivacyLedger(ent_store, resolver, clock=lambda: UTC_T0)

    first = ent_ledger.replay_from_document_store(doc_store)
    assert len(first) == 1
    assert first[0].event_id == derive_entity_event_id("EVT_D1", 0)
    assert ent_ledger.load_manifest().last_document_sequence_number == 1

    # Add second document event; incremental replay picks up ONLY EVT_D2.
    doc_store.append_events([e2])
    second = ent_ledger.replay_from_document_store(doc_store)
    assert len(second) == 1
    assert second[0].source_document_event_id == "EVT_D2"
    assert ent_ledger.load_manifest().event_count == 2
    assert ent_ledger.load_manifest().last_document_sequence_number == 2

    # Full document-event-log replay produces ZERO duplicates.
    replayed = ent_ledger.replay_from_document_store(
        doc_store, full_replay=True, recorded_at=UTC_T1
    )
    assert len(replayed) == 2
    assert ent_ledger.load_manifest().event_count == 2

    # Conflicting attribution for same source_document_event_id raises conflict.
    conflicting_resolver = InMemoryEntityAttributionResolver(
        dataset_version="2",
        occurrences=[
            _syn_occ(
                occ_id="OCC_DIFFERENT",
                rec_id=r1,
                source_attribute="Medical Condition",
                entity_type="DIAGNOSIS",
                entity_id="ENT_DIAG_CHANGED",
                link_status="CONFIRMED",
                link_method="EXACT_CONTROLLED_VOCAB",
            ),
        ],
    )
    conflicting_ledger = EntityPrivacyLedger(ent_store, conflicting_resolver)
    with pytest.raises(IdempotencyConflictError):
        conflicting_ledger.record_document_events([e1])

    # Snapshot failure after event commit raises DerivedStatePersistenceError
    # without rolling back entity_exposure_events.jsonl; rebuild_states() recovers.
    e3 = _doc_event(event_id="EVT_D3", seq=3, source_record_id=r1, document_id="doc-3")

    def _boom_states(_states: object) -> None:
        raise OSError("simulated disk error writing entity states")

    monkeypatch.setattr(ent_store, "_write_states_file", _boom_states)
    with pytest.raises(DerivedStatePersistenceError) as exc_info:
        ent_ledger.record_document_events([e3])
    assert exc_info.value.committed_event_ids == (derive_entity_event_id("EVT_D3", 0),)
    assert len(ent_store.list_events()) == 3
    monkeypatch.undo()

    rebuilt = ent_ledger.rebuild_states()
    assert rebuilt[("2", "CONFIRMED", "ENT_DIAG_1")].event_count == 3
    assert ent_ledger.load_manifest().event_count == 3

    # Corrupt state file and recover via rebuild_states().
    ent_store.states_path.write_text("{corrupt", encoding="utf-8")
    ent_ledger.rebuild_states()
    assert ent_ledger.get_entity_state("ENT_DIAG_1", dataset_version="2").event_count == 3


def test_duplicate_event_in_log_and_dataset_version_isolation(tmp_path: Path) -> None:
    store = JsonlEntityLedgerStore(tmp_path / "dup_ledger")
    store.output_dir.mkdir(parents=True, exist_ok=True)
    event = EntityExposureEvent(
        event_id="EEVT_DUP",
        source_document_event_id="EVT_1",
        sequence_number=1,
        recorded_at=UTC_T0,
        dataset_version="2",
        document_id="doc-1",
        source_record_id="healthcare-v2-row-000001",
        chunk_id="chunk-1",
        occurrence_id="OCC_1",
        entity_id="ENT_DIAG_1",
        entity_type="DIAGNOSIS",
        link_status="CONFIRMED",
        link_method="EXACT_CONTROLLED_VOCAB",
        resolution_status="RESOLVED",
        attribute="Medical Condition",
        applied_action="ALLOW",
        released_in_response=True,
        value_was_missing=False,
    )
    line = json.dumps(event.to_dict())
    store.events_path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="Duplicate event_id"):
        store.list_events()

    # Dataset version isolation across v2 and v3.
    iso_store = JsonlEntityLedgerStore(tmp_path / "iso_ledger")
    v3_event = EntityExposureEvent(
        **{
            **event.to_dict(),
            "event_id": "EEVT_V3",
            "source_document_event_id": "EVT_V3",
            "sequence_number": 2,
            "dataset_version": "3",
            "source_record_id": "healthcare-v3-row-000001",
        }
    )
    v2_event = EntityExposureEvent(**{**event.to_dict(), "event_id": "EEVT_V2"})
    iso_store.append_events([v2_event, v3_event], attribution_version="iso-test")
    v2_state = iso_store.get_state(
        dataset_version="2", link_status="CONFIRMED", state_key="ENT_DIAG_1"
    )
    v3_state = iso_store.get_state(
        dataset_version="3", link_status="CONFIRMED", state_key="ENT_DIAG_1"
    )
    assert v2_state is not None and v2_state.event_count == 1
    assert v3_state is not None and v3_state.event_count == 1
