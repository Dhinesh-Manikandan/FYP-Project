"""Tests for Phase 4A-4C Document-Level Privacy Ledger.

Uses synthetic test data exclusively; never reads or modifies project datasets.
"""

from __future__ import annotations

import ast
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from multirag.accounting import (
    DEFAULT_SOURCE_ATTRIBUTION_MODE,
    DerivedStatePersistenceError,
    DocumentExposureEvent,
    DocumentExposureState,
    DocumentPrivacyLedger,
    EVENTS_FILENAME,
    IdempotencyConflictError,
    JsonlDocumentLedgerStore,
    LedgerError,
    MANIFEST_FILENAME,
    STATES_FILENAME,
    ZeroExposureCostModel,
    derive_event_id,
    normalize_utc_timestamp,
)
from multirag.privacy import (
    DisclosureRecord,
    EvidenceItem,
    PrivacyAction,
    ScreeningFinding,
    ScreeningResult,
    load_policy,
    screen_response,
)

UTC_T0 = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
UTC_T1 = UTC_T0 + timedelta(minutes=5)


def _make_ledger(
    tmp_path: Path,
    *,
    now: datetime = UTC_T0,
) -> tuple[DocumentPrivacyLedger, JsonlDocumentLedgerStore]:
    store = JsonlDocumentLedgerStore(tmp_path / "document_ledger")
    ledger = DocumentPrivacyLedger(store, clock=lambda: now)
    return ledger, store


def _make_record(
    *,
    attribute: str = "Medical Condition",
    source_record_id: str | None = "syn-v2-row-000001",
    document_id: str = "doc-syn-000001",
    chunk_id: str | None = "doc-syn-000001-chunk-0001",
    entity_ids: tuple[str, ...] = (),
    applied_action: PrivacyAction = PrivacyAction.ALLOW,
    transformed_value: str | None = None,
    released_in_response: bool = True,
    value_was_missing: bool = False,
) -> DisclosureRecord:
    return DisclosureRecord(
        attribute=attribute,
        source_record_id=source_record_id,
        document_id=document_id,
        chunk_id=chunk_id,
        entity_ids=entity_ids,
        applied_action=applied_action,
        transformed_value=transformed_value,
        released_in_response=released_in_response,
        value_was_missing=value_was_missing,
    )


def _make_screening_result(
    records: tuple[DisclosureRecord, ...],
    *,
    approved: bool = True,
    action: PrivacyAction = PrivacyAction.ALLOW,
    original_text: str = "synthetic original text",
    screened_text: str = "synthetic screened text",
    findings: tuple[ScreeningFinding, ...] = (),
    abstained: bool = False,
) -> ScreeningResult:
    return ScreeningResult(
        approved=approved,
        action=action,
        original_text=original_text,
        screened_text=screened_text,
        reason="synthetic test result",
        findings=findings,
        disclosed_attributes=(),
        abstained=abstained,
        disclosure_records=records,
    )


def test_event_validation_rules() -> None:
    base = dict(
        event_id="EVT_1",
        sequence_number=1,
        recorded_at="2026-12-29T12:00:00+00:00",
        dataset_version="2",
        document_id="doc-1",
        source_record_id="sr-1",
        chunk_id="chunk-1",
        attribute="Age",
        applied_action="GENERALIZE",
        released_in_response=False,
        value_was_missing=False,
        entity_ids=("ENT_1",),
    )
    event = DocumentExposureEvent(**base)
    assert event.recorded_at == "2026-12-29T12:00:00Z"
    assert event.exposure_delta == 0.0
    assert event.source_attribution_mode == DEFAULT_SOURCE_ATTRIBUTION_MODE
    assert event.is_policy_permitted is True
    assert event.is_blocked is False

    # Naive timestamp rejected.
    with pytest.raises(ValueError, match="timezone-aware"):
        normalize_utc_timestamp("2026-12-29T12:00:00")
    with pytest.raises(ValueError, match="timezone-aware"):
        DocumentExposureEvent(**{**base, "recorded_at": "2026-12-29T12:00:00"})

    # Non-UTC aware timestamp converted to UTC.
    assert (
        normalize_utc_timestamp("2026-12-29T17:30:00+05:30")
        == "2026-12-29T12:00:00Z"
    )

    # Empty / whitespace IDs rejected.
    for field_name in ("event_id", "dataset_version", "document_id", "attribute"):
        with pytest.raises(ValueError):
            DocumentExposureEvent(**{**base, field_name: "   "})

    # Invalid action rejected.
    with pytest.raises(ValueError, match="applied_action"):
        DocumentExposureEvent(**{**base, "applied_action": "DROP"})

    # Blocked or missing cannot be released.
    for action in ("REDACT", "ABSTAIN"):
        with pytest.raises(ValueError, match="released_in_response"):
            DocumentExposureEvent(
                **{**base, "applied_action": action, "released_in_response": True}
            )
    with pytest.raises(ValueError, match="value_was_missing"):
        DocumentExposureEvent(
            **{**base, "value_was_missing": True, "released_in_response": True}
        )

    # Bare str/bytes rejected for entity_ids.
    with pytest.raises(TypeError, match="entity_ids"):
        DocumentExposureEvent(**{**base, "entity_ids": "ENT_1"})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="entity_ids"):
        DocumentExposureEvent(**{**base, "entity_ids": b"ENT_1"})  # type: ignore[arg-type]

    # Bool rejected for sequence_number and negative/NaN exposure_delta rejected.
    with pytest.raises(TypeError, match="sequence_number"):
        DocumentExposureEvent(**{**base, "sequence_number": True})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exposure_delta"):
        DocumentExposureEvent(**{**base, "exposure_delta": -0.1})
    with pytest.raises(ValueError, match="finite"):
        DocumentExposureEvent(**{**base, "exposure_delta": float("nan")})

    # Extra/sensitive keys rejected on deserialization.
    bad_payload = {**event.to_dict(), "transformed_value": "40-49"}
    with pytest.raises(LedgerError, match="Unexpected field"):
        DocumentExposureEvent.from_dict(bad_payload)


def test_state_validation_and_reserved_future_fields() -> None:
    state = DocumentExposureState.empty("2", "doc-1")
    assert state.event_count == 0
    assert state.released_event_count == 0
    assert state.blocked_event_count == 0
    assert state.cumulative_exposure == 0.0
    # Reserved reference-ledger fields remain inactive defaults.
    assert state.n_ret == 0
    assert state.n_ctx == 0
    assert state.n_align == 0
    assert state.retrieval_epsilon_used == 0.0
    assert state.transformation_epsilon_used == 0.0
    assert state.generation_epsilon_used == 0.0
    assert state.normalized_exposure is None
    assert state.remaining_budget is None
    assert dict(state.action_counts) == {
        "ALLOW": 0,
        "GENERALIZE": 0,
        "REDACT": 0,
        "ABSTAIN": 0,
    }

    with pytest.raises(ValueError, match="released_event_count"):
        DocumentExposureState(
            dataset_version="2",
            document_id="doc-1",
            event_count=1,
            released_event_count=1,
            blocked_event_count=1,
        )

    with pytest.raises(ValueError, match="subset"):
        DocumentExposureState(
            dataset_version="2",
            document_id="doc-1",
            event_count=1,
            released_event_count=1,
            released_attributes=frozenset({"Age"}),
            evaluated_attributes=frozenset({"Gender"}),
        )

    # Unexpected field rejected in from_dict.
    with pytest.raises(LedgerError, match="Unexpected field"):
        DocumentExposureState.from_dict({**state.to_dict(), "raw_value": "secret"})


def test_zero_cost_model_and_no_sensitive_values_persisted(tmp_path: Path) -> None:
    policy = load_policy()
    secret_name = "Zelda Testperson"
    secret_condition = "Hypertension"
    secret_age = "42"
    secret_date = "2023-05-14"

    evidence = EvidenceItem(
        document_id="doc-syn-e2e-1",
        chunk_id="doc-syn-e2e-1-chunk-0001",
        source_record_id="syn-v2-row-000101",
        entity_ids=("ENT_DIAG_SYN1",),
        text=(
            f"Name: {secret_name}\n"
            f"Age: {secret_age}\n"
            f"Admission Type: Elective\n"
            f"Medical Condition: {secret_condition}\n"
            f"Date of Admission: {secret_date}"
        ),
        attributes={
            "Name": secret_name,
            "Age": secret_age,
            "Admission Type": "Elective",
            "Medical Condition": secret_condition,
            "Date of Admission": secret_date,
        },
    )
    decision = policy.evaluate_evidence(evidence)
    # Include an actual leak attempt of secret_name so ScreeningResult.findings contains it.
    draft = (
        f"Patient {secret_name}, aged 40-49, admitted in 2023-Q2 "
        f"with {secret_condition}."
    )
    screening = screen_response(draft, [decision], policy)
    assert screening.approved is True
    assert screening.findings

    ledger, store = _make_ledger(tmp_path)
    # Passing raw PolicyDecision must be rejected.
    with pytest.raises(TypeError, match="ScreeningResult"):
        ledger.record_screening_result(
            decision,  # type: ignore[arg-type]
            dataset_version="2",
            idempotency_key="req-bad",
        )

    events = ledger.record_screening_result(
        screening,
        dataset_version="2",
        idempotency_key="req-e2e-1",
        session_id="sess-1",
        turn_id="turn-1",
    )
    assert len(events) == len(screening.disclosure_records)
    assert all(e.exposure_delta == 0.0 for e in events)
    assert ZeroExposureCostModel().compute_delta(
        attribute="Medical Condition",
        applied_action="ALLOW",
        released_in_response=True,
        value_was_missing=False,
    ) == 0.0

    # Ensure zero raw values, transformed values, concrete GENERALIZE bands, or findings hit disk.
    forbidden_substrings = [
        secret_name,
        secret_condition,
        secret_age,
        secret_date,
        "40-49",
        "2023-Q2",
        "Elective",
        "transformed_value",
        "original_text",
        "matched_text",
        "protected_values",
    ]
    for filename in (EVENTS_FILENAME, STATES_FILENAME, MANIFEST_FILENAME):
        raw = (store.output_dir / filename).read_text(encoding="utf-8")
        for forbidden in forbidden_substrings:
            assert forbidden not in raw, f"Found {forbidden!r} in {filename}"

    state = ledger.get_document_state("doc-syn-e2e-1", dataset_version="2")
    assert state.cumulative_exposure == 0.0
    assert state.event_count == 5
    # Only Medical Condition (ALLOW), Age (GENERALIZE 40-49), Date of Admission (2023-Q2)
    # actually appeared in the screened response. Admission Type (ALLOW) was NOT in draft.
    assert state.released_attributes == frozenset(
        {"Medical Condition", "Age", "Date of Admission"}
    )
    assert "Admission Type" in state.evaluated_attributes
    assert "Admission Type" not in state.released_attributes
    assert state.blocked_event_count == 1  # Name REDACT
    assert state.released_event_count == 3
    assert state.n_ret == 0
    assert state.n_ctx == 0
    assert state.n_align == 0
    assert state.retrieval_epsilon_used == 0.0
    assert state.transformation_epsilon_used == 0.0
    assert state.generation_epsilon_used == 0.0
    assert state.normalized_exposure is None
    assert state.remaining_budget is None

    ctx = ledger.get_exposure_context(
        "doc-syn-e2e-1", dataset_version="2", turn_count=1
    )
    assert ctx.document_exposure == 0.0
    assert ctx.previously_disclosed_attributes == state.released_attributes


def test_allow_generalize_release_vs_blocked_and_early_abstain(tmp_path: Path) -> None:
    policy = load_policy()
    ledger, _ = _make_ledger(tmp_path)

    screening = _make_screening_result(
        (
            _make_record(
                attribute="Medical Condition",
                applied_action=PrivacyAction.ALLOW,
                released_in_response=False,
            ),
            _make_record(
                attribute="Age",
                applied_action=PrivacyAction.GENERALIZE,
                transformed_value="50-59",
                released_in_response=True,
            ),
            _make_record(
                attribute="Gender",
                applied_action=PrivacyAction.GENERALIZE,
                transformed_value="Adult",
                released_in_response=False,
            ),
            _make_record(
                attribute="Name",
                applied_action=PrivacyAction.REDACT,
                transformed_value="[REDACTED_NAME]",
                released_in_response=False,
            ),
            _make_record(
                attribute="Medication",
                applied_action=PrivacyAction.ABSTAIN,
                transformed_value=None,
                released_in_response=False,
            ),
        ),
        action=PrivacyAction.REDACT,
    )
    ledger.record_screening_result(
        screening, dataset_version="2", idempotency_key="req-semantics"
    )
    state = ledger.get_document_state("doc-syn-000001", dataset_version="2")
    assert state.event_count == 5
    assert state.released_event_count == 1
    assert state.blocked_event_count == 2
    assert state.released_attributes == frozenset({"Age"})
    assert state.evaluated_attributes == frozenset(
        {"Medical Condition", "Age", "Gender", "Name", "Medication"}
    )
    assert dict(state.action_counts) == {
        "ALLOW": 1,
        "GENERALIZE": 2,
        "REDACT": 1,
        "ABSTAIN": 1,
    }

    # Real early ABSTAIN from screen_response() on empty response.
    evidence = EvidenceItem(
        document_id="doc-syn-abstain",
        chunk_id="doc-syn-abstain-chunk-0001",
        source_record_id="syn-v2-row-000202",
        text="Medical Condition: Asthma",
        attributes={"Medical Condition": "Asthma"},
    )
    decision = policy.evaluate_evidence(evidence)
    early_abstain = screen_response("   ", [decision], policy)
    assert early_abstain.abstained is True

    ledger.record_screening_result(
        early_abstain, dataset_version="2", idempotency_key="req-early-abstain"
    )
    abstain_state = ledger.get_document_state("doc-syn-abstain", dataset_version="2")
    assert abstain_state.event_count == 1
    assert abstain_state.released_event_count == 0
    assert abstain_state.blocked_event_count == 0  # upstream action remained ALLOW
    assert abstain_state.released_attributes == frozenset()
    assert abstain_state.evaluated_attributes == frozenset({"Medical Condition"})


def test_multiple_documents_chunks_records_and_dataset_version_isolation(
    tmp_path: Path,
) -> None:
    ledger, _ = _make_ledger(tmp_path)

    # One ScreeningResult with overall action=REDACT containing records across
    # two documents, two source records (N:1 merged doc), and two chunks.
    screening = _make_screening_result(
        (
            _make_record(
                document_id="doc-A",
                source_record_id="syn-v2-row-000010",
                chunk_id="doc-A-chunk-0001",
                attribute="Medical Condition",
                applied_action=PrivacyAction.ALLOW,
                released_in_response=True,
            ),
            _make_record(
                document_id="doc-A",
                source_record_id="syn-v2-row-000011",
                chunk_id="doc-A-chunk-0002",
                attribute="Age",
                applied_action=PrivacyAction.GENERALIZE,
                transformed_value="30-39",
                released_in_response=False,
            ),
            _make_record(
                document_id="doc-B",
                source_record_id="syn-v2-row-000012",
                chunk_id="doc-B-chunk-0001",
                attribute="Name",
                applied_action=PrivacyAction.REDACT,
                transformed_value="[REDACTED_NAME]",
                released_in_response=False,
            ),
        ),
        action=PrivacyAction.REDACT,
    )
    ledger.record_screening_result(
        screening, dataset_version="2", idempotency_key="req-multi-v2"
    )
    # Same document_id under dataset_version="3" must stay isolated.
    ledger.record_screening_result(
        _make_screening_result(
            (
                _make_record(
                    document_id="doc-A",
                    source_record_id="syn-v3-row-000010",
                    chunk_id="doc-A-chunk-0001",
                    attribute="Gender",
                    applied_action=PrivacyAction.ALLOW,
                    released_in_response=True,
                ),
            )
        ),
        dataset_version="3",
        idempotency_key="req-multi-v3",
    )

    state_a_v2 = ledger.get_document_state("doc-A", dataset_version="2")
    assert state_a_v2.source_record_ids == (
        "syn-v2-row-000010",
        "syn-v2-row-000011",
    )
    assert state_a_v2.chunk_ids == ("doc-A-chunk-0001", "doc-A-chunk-0002")
    assert state_a_v2.event_count == 2
    assert state_a_v2.released_event_count == 1
    assert state_a_v2.blocked_event_count == 0
    assert state_a_v2.released_attributes == frozenset({"Medical Condition"})

    state_b_v2 = ledger.get_document_state("doc-B", dataset_version="2")
    assert state_b_v2.event_count == 1
    assert state_b_v2.blocked_event_count == 1
    assert state_b_v2.released_event_count == 0

    state_a_v3 = ledger.get_document_state("doc-A", dataset_version="3")
    assert state_a_v3.event_count == 1
    assert state_a_v3.released_attributes == frozenset({"Gender"})
    assert state_a_v3.source_record_ids == ("syn-v3-row-000010",)

    assert len(ledger.get_history(dataset_version="2")) == 3
    assert len(ledger.get_history(dataset_version="3")) == 1
    assert len(ledger.get_history("doc-A", dataset_version="2", released_only=True)) == 1
    assert len(ledger.list_states(dataset_version="2")) == 2
    assert len(ledger.list_states(dataset_version="3")) == 1


def test_idempotency_replay_and_conflicts(tmp_path: Path) -> None:
    ledger, store = _make_ledger(tmp_path, now=UTC_T0)
    records = (
        _make_record(attribute="Medical Condition", released_in_response=True),
        _make_record(
            attribute="Age",
            applied_action=PrivacyAction.GENERALIZE,
            transformed_value="40-49",
            released_in_response=True,
        ),
    )
    first = ledger.record_screening_result(
        _make_screening_result(records),
        dataset_version="2",
        idempotency_key="req-idem-1",
        recorded_at=UTC_T0,
    )
    # Deterministic IDs do not depend on transformed values.
    assert first[1].event_id == derive_event_id("req-idem-1", 1)

    # Exact replay at a later timestamp produces zero duplicates and returns original events.
    replayed = ledger.record_screening_result(
        _make_screening_result(records),
        dataset_version="2",
        idempotency_key="req-idem-1",
        recorded_at=UTC_T1,
    )
    assert replayed == first
    assert len(store.list_events()) == 2
    assert ledger.load_manifest().event_count == 2

    # Conflict: different dataset_version.
    with pytest.raises(IdempotencyConflictError):
        ledger.record_screening_result(
            _make_screening_result(records),
            dataset_version="3",
            idempotency_key="req-idem-1",
        )

    # Conflict: different document provenance.
    with pytest.raises(IdempotencyConflictError):
        ledger.record_screening_result(
            _make_screening_result(
                (
                    _make_record(document_id="doc-OTHER", attribute="Medical Condition"),
                    records[1],
                )
            ),
            dataset_version="2",
            idempotency_key="req-idem-1",
        )

    # Conflict: reordered records.
    with pytest.raises(IdempotencyConflictError):
        ledger.record_screening_result(
            _make_screening_result((records[1], records[0])),
            dataset_version="2",
            idempotency_key="req-idem-1",
        )

    # Conflict: shorter batch replay.
    with pytest.raises(IdempotencyConflictError):
        ledger.record_screening_result(
            _make_screening_result((records[0],)),
            dataset_version="2",
            idempotency_key="req-idem-1",
        )

    # Conflict: longer batch replay (partial overlap).
    with pytest.raises(IdempotencyConflictError):
        ledger.record_screening_result(
            _make_screening_result(
                (*records, _make_record(attribute="Gender", released_in_response=False))
            ),
            dataset_version="2",
            idempotency_key="req-idem-1",
        )

    # Nothing extra was written during any conflict.
    assert len(store.list_events()) == 2


def test_rebuild_states_and_snapshot_failure_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger, store = _make_ledger(tmp_path)
    first_result = _make_screening_result(
        (_make_record(document_id="doc-1", attribute="Medical Condition"),)
    )
    ledger.record_screening_result(
        first_result, dataset_version="2", idempotency_key="req-r1"
    )
    expected_state = ledger.get_document_state("doc-1", dataset_version="2")

    # Delete state and corrupt manifest, then rebuild from event log.
    store.states_path.unlink()
    store.manifest_path.write_text("{not-json", encoding="utf-8")
    rebuilt = ledger.rebuild_states()
    assert rebuilt[("2", "doc-1")] == expected_state
    assert ledger.load_manifest().event_count == 1
    assert ledger.load_manifest().state_count == 1

    # Simulate derived state snapshot failure AFTER event commit.
    def _boom_states(_states: object) -> None:
        raise OSError("simulated disk error writing states")

    monkeypatch.setattr(store, "_write_states_file", _boom_states)
    with pytest.raises(DerivedStatePersistenceError) as exc_info:
        ledger.record_screening_result(
            _make_screening_result(
                (_make_record(document_id="doc-2", attribute="Gender"),)
            ),
            dataset_version="2",
            idempotency_key="req-r2",
        )
    assert exc_info.value.committed_event_ids == (derive_event_id("req-r2", 0),)
    # Event log commit was NOT rolled back.
    assert len(store.list_events()) == 2
    assert store.get_event(derive_event_id("req-r2", 0)) is not None
    # State snapshot is still at 1 document until rebuild.
    assert len(ledger.list_states()) == 1

    # Recovery via rebuild_states() restores derived state and manifest.
    monkeypatch.undo()
    recovered = ledger.rebuild_states()
    assert set(recovered.keys()) == {("2", "doc-1"), ("2", "doc-2")}
    assert ledger.load_manifest().event_count == 2
    assert ledger.load_manifest().state_count == 2

    # Simulate manifest failure AFTER event commit + state update.
    def _boom_manifest(_manifest: object) -> None:
        raise OSError("simulated disk error writing manifest")

    monkeypatch.setattr(store, "_write_manifest_file", _boom_manifest)
    with pytest.raises(DerivedStatePersistenceError):
        ledger.record_screening_result(
            _make_screening_result(
                (_make_record(document_id="doc-3", attribute="Admission Type"),)
            ),
            dataset_version="2",
            idempotency_key="req-r3",
        )
    assert len(store.list_events()) == 3
    monkeypatch.undo()
    ledger.rebuild_states()
    assert ledger.load_manifest().event_count == 3
    assert ledger.load_manifest().state_count == 3


def test_empty_document_id_unknown_entities_and_empty_records(
    tmp_path: Path,
) -> None:
    ledger, store = _make_ledger(tmp_path)

    # Empty disclosure_records writes nothing.
    assert (
        ledger.record_screening_result(
            _make_screening_result(()),
            dataset_version="2",
            idempotency_key="req-empty",
        )
        == ()
    )
    assert not store.events_path.exists()
    assert ledger.load_manifest().event_count == 0

    # DisclosureRecord allows empty str document_id, but ledger MUST reject it.
    bad_doc_rec = _make_record(document_id="   ")
    with pytest.raises(ValueError, match="document_id"):
        ledger.record_screening_result(
            _make_screening_result((bad_doc_rec,)),
            dataset_version="2",
            idempotency_key="req-bad-doc",
        )
    assert not store.events_path.exists()

    # Empty / unknown entity_ids preserved verbatim without inferring ownership.
    mixed_entities = ("ENT_DOC_1", "ENT_DIAG_1")
    events = ledger.record_screening_result(
        _make_screening_result(
            (
                _make_record(
                    document_id="doc-patient-unlinked",
                    entity_ids=(),
                    attribute="Medical Condition",
                    released_in_response=True,
                ),
                _make_record(
                    document_id="doc-mixed-entities",
                    entity_ids=mixed_entities,
                    attribute="Medical Condition",
                    released_in_response=True,
                ),
            )
        ),
        dataset_version="2",
        idempotency_key="req-entities",
    )
    assert events[0].entity_ids == ()
    assert events[1].entity_ids == mixed_entities
    # Accounting must not import multirag.entities.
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


def test_corrupted_event_log_and_duplicate_event_id_rejected(tmp_path: Path) -> None:
    store = JsonlDocumentLedgerStore(tmp_path / "corrupt_ledger")
    store.output_dir.mkdir(parents=True, exist_ok=True)
    event = DocumentExposureEvent(
        event_id="EVT_DUP",
        sequence_number=1,
        recorded_at=UTC_T0,
        dataset_version="2",
        document_id="doc-1",
        source_record_id=None,
        chunk_id=None,
        attribute="Age",
        applied_action="GENERALIZE",
        released_in_response=False,
        value_was_missing=False,
    )
    line = json.dumps(event.to_dict())
    store.events_path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="Duplicate event_id"):
        store.list_events()
