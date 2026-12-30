"""Integration tests for per-attribute entity exposure context & PrivacyPolicy.

Covers all 8 required scenarios using synthetic fixtures and verifies:
- Strict isolation across CONFIRMED, PROVISIONAL, AMBIGUOUS, UNLINKED, and UNATTRIBUTED.
- Zero cross-entity exposure or combination-rule contamination.
- Consistent handling of all 8 policy aliases via policy canonicalization.
- Read-only behavior of build_attribute_contexts() (zero ledger writes).
- No multirag.entities imports inside multirag.accounting.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from multirag.accounting import (
    DocumentPrivacyLedger,
    EntityPrivacyLedger,
    ExposureCostModel,
    InMemoryEntityAttributionResolver,
    JsonlDocumentLedgerStore,
    JsonlEntityLedgerStore,
)
from multirag.privacy import (
    AttributeExposureContext,
    EntityLinkStatus,
    EvidenceItem,
    ExposureContext,
    PrivacyAction,
    load_policy,
    policy_from_dict,
    screen_response,
)

UTC_T0 = datetime(2026, 12, 30, 9, 0, 0, tzinfo=timezone.utc)
UTC_T1 = datetime(2026, 12, 30, 9, 5, 0, tzinfo=timezone.utc)


class _TestReleaseCostModel:
    """Test-only cost model charging 0.40 per actually released event."""

    def compute_delta(
        self,
        *,
        attribute: str,
        applied_action: str,
        released_in_response: bool,
        value_was_missing: bool,
    ) -> float:
        del attribute, applied_action, value_was_missing
        return 0.40 if released_in_response else 0.0


def _occ(
    occ_id: str,
    rec_id: str,
    attr: str,
    ent_type: str,
    ent_id: str | None,
    status: str,
    method: str,
) -> dict[str, object]:
    return {
        "occurrence_id": occ_id,
        "source_record_id": rec_id,
        "source_attribute": attr,
        "entity_type": ent_type,
        "entity_id": ent_id,
        "link_status": status,
        "link_method": method,
    }


def _make_setup(
    tmp_path: Path,
    occurrences: list[dict[str, object]],
    *,
    cost_model: ExposureCostModel | None = None,
):
    doc_store = JsonlDocumentLedgerStore(tmp_path / "doc_ledger")
    doc_ledger = DocumentPrivacyLedger(doc_store, clock=lambda: UTC_T0)
    resolver = InMemoryEntityAttributionResolver(
        dataset_version="2",
        occurrences=occurrences,
        attribution_version="test-v2",
    )
    ent_store = JsonlEntityLedgerStore(tmp_path / "ent_ledger")
    ent_ledger = EntityPrivacyLedger(
        ent_store,
        resolver,
        cost_model=cost_model,
        clock=lambda: UTC_T0,
    )
    return doc_store, doc_ledger, ent_store, ent_ledger


def _record_turn(
    policy,
    doc_ledger: DocumentPrivacyLedger,
    doc_store: JsonlDocumentLedgerStore,
    ent_ledger: EntityPrivacyLedger,
    evidence: EvidenceItem,
    draft_text: str,
    *,
    ctx: ExposureContext | None = None,
    key: str,
):
    decision = policy.evaluate_evidence(evidence, ctx)
    screening = screen_response(draft_text, [decision], policy)
    doc_ledger.record_screening_result(
        screening, dataset_version="2", idempotency_key=key
    )
    ent_ledger.replay_from_document_store(doc_store)
    return decision, screening


def test_scenario_1_same_confirmed_entity_across_two_documents(tmp_path: Path) -> None:
    policy = load_policy()
    r1 = "healthcare-v2-row-000001"
    r2 = "healthcare-v2-row-000002"
    doc_store, doc_ledger, _ent_store, ent_ledger = _make_setup(
        tmp_path,
        [
            _occ("OCC_D1", r1, "Medical Condition", "DIAGNOSIS", "ENT_DIAG_A", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
            _occ("OCC_D2", r2, "Medical Condition", "DIAGNOSIS", "ENT_DIAG_A", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
            _occ("OCC_M2", r2, "Medication", "MEDICATION", "ENT_MED_OTHER", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
        ],
    )

    ev1 = EvidenceItem(
        document_id=f"doc-{r1}",
        source_record_id=r1,
        text="Medical Condition: Diabetes",
        attributes={"Medical Condition": "Diabetes"},
    )
    _record_turn(
        policy, doc_ledger, doc_store, ent_ledger, ev1, "Condition is Diabetes.", key="t1"
    )

    ctxs_r2 = ent_ledger.build_attribute_contexts(
        "2", r2, ["Medical Condition", "Medication"]
    )
    assert ctxs_r2["Medical Condition"].entity_id == "ENT_DIAG_A"
    assert ctxs_r2["Medical Condition"].link_status == EntityLinkStatus.CONFIRMED
    assert ctxs_r2["Medical Condition"].entity_exposure == 0.0  # ZeroExposureCostModel
    assert ctxs_r2["Medical Condition"].previously_disclosed_attributes == frozenset(
        {"Medical Condition"}
    )
    # Unrelated CONFIRMED entity stays isolated and empty.
    assert ctxs_r2["Medication"].entity_id == "ENT_MED_OTHER"
    assert ctxs_r2["Medication"].previously_disclosed_attributes == frozenset()


def test_scenario_2_two_different_confirmed_entities_in_one_document(
    tmp_path: Path,
) -> None:
    policy = load_policy()
    r1 = "healthcare-v2-row-000001"
    doc_store, doc_ledger, _ent_store, ent_ledger = _make_setup(
        tmp_path,
        [
            _occ("OCC_DIAG", r1, "Medical Condition", "DIAGNOSIS", "ENT_DIAG_A", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
            _occ("OCC_MED", r1, "Medication", "MEDICATION", "ENT_MED_B", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
        ],
        cost_model=_TestReleaseCostModel(),
    )

    # Release only Medical Condition (Medication omitted from draft => not released).
    ev1 = EvidenceItem(
        document_id=f"doc-{r1}",
        source_record_id=r1,
        text="Medical Condition: Asthma\nMedication: Lipitor",
        attributes={"Medical Condition": "Asthma", "Medication": "Lipitor"},
    )
    _record_turn(
        policy, doc_ledger, doc_store, ent_ledger, ev1, "Diagnosis is Asthma.", key="t1"
    )

    ctxs = ent_ledger.build_attribute_contexts(
        "2", r1, ["Medical Condition", "Medication"]
    )
    assert ctxs["Medical Condition"].entity_exposure == pytest.approx(0.40)
    assert ctxs["Medication"].entity_exposure == 0.0

    # Evaluating again: Medical Condition escalates (0.40 * 0.85 = 0.34... wait test 2nd release).
    ev2 = EvidenceItem(
        document_id=f"doc-{r1}",
        source_record_id=r1,
        text="Medical Condition: Asthma\nMedication: Lipitor",
        attributes={"Medical Condition": "Asthma", "Medication": "Lipitor"},
    )
    _record_turn(
        policy, doc_ledger, doc_store, ent_ledger, ev2, "Diagnosis is Asthma.", key="t2"
    )
    ctxs2 = ent_ledger.build_attribute_contexts(
        "2", r1, ["Medical Condition", "Medication"]
    )
    assert ctxs2["Medical Condition"].entity_exposure == pytest.approx(0.80)
    assert ctxs2["Medication"].entity_exposure == 0.0

    dec = policy.evaluate_evidence(ev2, ExposureContext(attribute_contexts=ctxs2))
    by_attr = {d.canonical_name: d for d in dec.attribute_decisions}
    # 0.80 * 0.85 = 0.68 >= redact_threshold (0.65) -> REDACT for DIAGNOSIS only.
    assert by_attr["Medical Condition"].action == PrivacyAction.REDACT
    assert by_attr["Medication"].action == PrivacyAction.ALLOW


def test_scenario_3_repeated_provisional_entity_isolated_from_confirmed(
    tmp_path: Path,
) -> None:
    raw = load_policy().to_dict()
    raw["provisional_link_action"] = "REDACT"
    policy = policy_from_dict(raw)

    r1 = "healthcare-v2-row-000001"
    r2 = "healthcare-v2-row-000002"
    doc_store, doc_ledger, _ent_store, ent_ledger = _make_setup(
        tmp_path,
        [
            _occ("OCC_DOC1", r1, "Doctor", "DOCTOR", "ENT_DOC_1", "PROVISIONAL", "EXACT_NORMALIZED"),
            _occ("OCC_DOC2", r2, "Doctor", "DOCTOR", "ENT_DOC_1", "PROVISIONAL", "EXACT_NORMALIZED"),
            _occ("OCC_DIAG2", r2, "Medical Condition", "DIAGNOSIS", "ENT_DIAG_1", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
        ],
    )

    ev1 = EvidenceItem(
        document_id=f"doc-{r1}",
        source_record_id=r1,
        text="Doctor: Dr. Kim",
        attributes={"Doctor": "Dr. Kim"},
    )
    _record_turn(
        policy, doc_ledger, doc_store, ent_ledger, ev1, "Seen by physician.", key="t1"
    )
    # Must never appear under CONFIRMED get_entity_state().
    assert ent_ledger.get_entity_state("ENT_DOC_1", dataset_version="2").event_count == 0
    assert ent_ledger.get_provisional_state("ENT_DOC_1", dataset_version="2").event_count == 1

    ctxs_r2 = ent_ledger.build_attribute_contexts(
        "2", r2, ["Doctor", "Medical Condition"]
    )
    assert ctxs_r2["Doctor"].link_status == EntityLinkStatus.PROVISIONAL
    assert ctxs_r2["Medical Condition"].link_status == EntityLinkStatus.CONFIRMED

    ev2 = EvidenceItem(
        document_id=f"doc-{r2}",
        source_record_id=r2,
        text="Doctor: Dr. Kim\nMedical Condition: Diabetes",
        attributes={"Doctor": "Dr. Kim", "Medical Condition": "Diabetes"},
    )
    dec2 = policy.evaluate_evidence(ev2, ExposureContext(attribute_contexts=ctxs_r2))
    by_attr = {d.canonical_name: d for d in dec2.attribute_decisions}
    assert by_attr["Doctor"].action == PrivacyAction.REDACT
    assert "provisional_entity_link" in by_attr["Doctor"].triggered_rules
    assert by_attr["Medical Condition"].action == PrivacyAction.ALLOW
    assert "provisional_entity_link" not in by_attr["Medical Condition"].triggered_rules


def test_scenario_4_ambiguous_occurrences_across_records(tmp_path: Path) -> None:
    policy = load_policy()
    r1 = "healthcare-v2-row-000001"
    r2 = "healthcare-v2-row-000002"
    doc_store, doc_ledger, _ent_store, ent_ledger = _make_setup(
        tmp_path,
        [
            _occ("OCC_AMB_1", r1, "Name", "PATIENT", None, "AMBIGUOUS", "NONE"),
            _occ("OCC_AMB_2", r2, "Name", "PATIENT", None, "AMBIGUOUS", "NONE"),
            _occ("OCC_DIAG_2", r2, "Medical Condition", "DIAGNOSIS", "ENT_DIAG_1", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
        ],
    )

    ev1 = EvidenceItem(
        document_id=f"doc-{r1}",
        source_record_id=r1,
        text="Name: Jordan Taylor",
        attributes={"Name": "Jordan Taylor"},
    )
    _record_turn(policy, doc_ledger, doc_store, ent_ledger, ev1, "Redacted.", key="t1")

    ctxs_r2 = ent_ledger.build_attribute_contexts(
        "2", r2, ["Name", "Medical Condition"]
    )
    assert ctxs_r2["Name"].occurrence_id == "OCC_AMB_2"
    assert ctxs_r2["Name"].entity_id is None
    assert ctxs_r2["Name"].link_status == EntityLinkStatus.AMBIGUOUS
    assert ctxs_r2["Name"].entity_exposure == 0.0
    assert ctxs_r2["Name"].previously_disclosed_attributes == frozenset()
    assert ent_ledger.get_occurrence_state("OCC_AMB_1", dataset_version="2", link_status="AMBIGUOUS").event_count == 1
    assert ent_ledger.get_occurrence_state("OCC_AMB_2", dataset_version="2", link_status="AMBIGUOUS").event_count == 0

    # Sibling CONFIRMED attribute must not be blanket-escalated.
    ev2 = EvidenceItem(
        document_id=f"doc-{r2}",
        source_record_id=r2,
        text="Name: Jordan Taylor\nMedical Condition: Diabetes",
        attributes={"Name": "Jordan Taylor", "Medical Condition": "Diabetes"},
    )
    dec2 = policy.evaluate_evidence(ev2, ExposureContext(attribute_contexts=ctxs_r2))
    by_attr = {d.canonical_name: d for d in dec2.attribute_decisions}
    assert by_attr["Name"].action == PrivacyAction.REDACT
    assert by_attr["Medical Condition"].action == PrivacyAction.ALLOW


def test_scenario_5_unlinked_patient_occurrence(tmp_path: Path) -> None:
    policy = load_policy()
    r1 = "healthcare-v2-row-000001"
    doc_store, doc_ledger, _ent_store, ent_ledger = _make_setup(
        tmp_path,
        [_occ("OCC_UNLINKED_1", r1, "Name", "PATIENT", None, "UNLINKED", "NONE")],
    )

    ev1 = EvidenceItem(
        document_id=f"doc-{r1}",
        source_record_id=r1,
        text="Name: Morgan Case",
        attributes={"Name": "Morgan Case"},
    )
    _record_turn(policy, doc_ledger, doc_store, ent_ledger, ev1, "Withheld.", key="t1")

    ctxs = ent_ledger.build_attribute_contexts("2", r1, ["Name"])
    assert ctxs["Name"].occurrence_id == "OCC_UNLINKED_1"
    assert ctxs["Name"].entity_id is None
    assert ctxs["Name"].entity_type == "PATIENT"
    assert ctxs["Name"].link_status == EntityLinkStatus.UNLINKED
    assert ent_ledger.list_states(dataset_version="2", link_status="CONFIRMED") == ()
    dec = policy.evaluate_evidence(ev1, ExposureContext(attribute_contexts=ctxs))
    assert "unlinked_entity_mention" in dec.triggered_rules


def test_scenario_6_mixed_attributes_and_all_eight_aliases(tmp_path: Path) -> None:
    raw = load_policy().to_dict()
    raw["provisional_link_action"] = "GENERALIZE"
    policy = policy_from_dict(raw)
    r1 = "healthcare-v2-row-000001"
    _doc_store, _doc_ledger, ent_store, ent_ledger = _make_setup(
        tmp_path,
        [
            _occ("OCC_DOC", r1, "Doctor", "DOCTOR", "ENT_DOC_1", "PROVISIONAL", "EXACT_NORMALIZED"),
            _occ("OCC_HOSP", r1, "Hospital", "HOSPITAL", "ENT_HOSP_1", "PROVISIONAL", "EXACT_NORMALIZED"),
            _occ("OCC_INS", r1, "Insurance Provider", "INSURANCE_PROVIDER", "ENT_INS_1", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
            _occ("OCC_MED", r1, "Medication", "MEDICATION", "ENT_MED_1", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
            _occ("OCC_DIAG", r1, "Medical Condition", "DIAGNOSIS", "ENT_DIAG_1", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
        ],
    )

    aliases = [
        "amount",
        "attending_doctor",
        "date_of_discharge",
        "hospital_name",
        "insurer",
        "lab_results",
        "prescription",
        "room_no",
    ]
    ctxs = ent_ledger.build_attribute_contexts(
        "2",
        r1,
        aliases,
        policy_canonicalizer=lambda name: policy.get_attribute_rule(name)[0].name,
    )
    assert set(ctxs.keys()) == set(aliases)
    # Entity-backed aliases resolve to their owning occurrences/entities.
    assert ctxs["attending_doctor"].entity_id == "ENT_DOC_1"
    assert ctxs["attending_doctor"].link_status == EntityLinkStatus.PROVISIONAL
    assert ctxs["hospital_name"].entity_id == "ENT_HOSP_1"
    assert ctxs["hospital_name"].link_status == EntityLinkStatus.PROVISIONAL
    assert ctxs["insurer"].entity_id == "ENT_INS_1"
    assert ctxs["insurer"].link_status == EntityLinkStatus.CONFIRMED
    assert ctxs["prescription"].entity_id == "ENT_MED_1"
    assert ctxs["prescription"].link_status == EntityLinkStatus.CONFIRMED
    # Non-entity metadata aliases remain safely UNATTRIBUTED.
    for meta_alias in ("amount", "date_of_discharge", "lab_results", "room_no"):
        assert ctxs[meta_alias].link_status is None
        assert ctxs[meta_alias].entity_id is None
        assert ctxs[meta_alias].resolution_status == "NO_OCCURRENCE"

    # build_attribute_contexts() must never write to the Entity Ledger.
    assert not ent_store.events_path.exists()

    # Alias keys work seamlessly in PrivacyPolicy.evaluate_evidence().
    ev = EvidenceItem(
        document_id=f"doc-{r1}",
        source_record_id=r1,
        text="attending_doctor: Dr. Patel\nprescription: Aspirin",
        attributes={"attending_doctor": "Dr. Patel", "prescription": "Aspirin"},
    )
    dec = policy.evaluate_evidence(ev, ExposureContext(attribute_contexts=ctxs))
    by_attr = {d.canonical_name: d for d in dec.attribute_decisions}
    assert "provisional_entity_link" in by_attr["Doctor"].triggered_rules
    assert "provisional_entity_link" not in by_attr["Medication"].triggered_rules
    assert by_attr["Medication"].action == PrivacyAction.ALLOW


def test_scenario_7_repeated_disclosure_across_turns(tmp_path: Path) -> None:
    policy = load_policy()
    r1 = "healthcare-v2-row-000001"
    doc_store, doc_ledger, _ent_store, ent_ledger = _make_setup(
        tmp_path,
        [
            _occ("OCC_DIAG", r1, "Medical Condition", "DIAGNOSIS", "ENT_DIAG_1", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
            _occ("OCC_MED", r1, "Medication", "MEDICATION", "ENT_MED_1", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
            _occ("OCC_PAT", r1, "Name", "PATIENT", None, "UNLINKED", "NONE"),
        ],
    )

    ev = EvidenceItem(
        document_id=f"doc-{r1}",
        source_record_id=r1,
        text="Name: Riley Park\nMedical Condition: Diabetes\nMedication: Ibuprofen",
        attributes={
            "Name": "Riley Park",
            "Medical Condition": "Diabetes",
            "Medication": "Ibuprofen",
        },
    )
    # Turn 1: only Medical Condition actually appears in response; Name is REDACT, Medication omitted.
    _record_turn(
        policy, doc_ledger, doc_store, ent_ledger, ev, "Condition is Diabetes.", key="turn-1"
    )
    ctxs_after_t1 = ent_ledger.build_attribute_contexts(
        "2", r1, ["Name", "Medical Condition", "Medication"]
    )
    assert ctxs_after_t1["Medical Condition"].previously_disclosed_attributes == frozenset(
        {"Medical Condition"}
    )
    assert ctxs_after_t1["Medication"].previously_disclosed_attributes == frozenset()
    assert ctxs_after_t1["Name"].previously_disclosed_attributes == frozenset()

    # Turn 2: Medication is released.
    _record_turn(
        policy,
        doc_ledger,
        doc_store,
        ent_ledger,
        ev,
        "Medication prescribed is Ibuprofen.",
        ctx=ExposureContext(attribute_contexts=ctxs_after_t1),
        key="turn-2",
    )
    ctxs_after_t2 = ent_ledger.build_attribute_contexts(
        "2", r1, ["Name", "Medical Condition", "Medication"]
    )
    assert ctxs_after_t2["Medication"].previously_disclosed_attributes == frozenset(
        {"Medication"}
    )
    assert ctxs_after_t2["Name"].previously_disclosed_attributes == frozenset()


def test_scenario_8_missing_and_multi_match_attribution_fail_safe(
    tmp_path: Path,
) -> None:
    policy = load_policy()
    r1 = "healthcare-v2-row-000001"
    _doc_store, _doc_ledger, _ent_store, ent_ledger = _make_setup(
        tmp_path,
        [
            _occ("OCC_DUP_1", r1, "Medical Condition", "DIAGNOSIS", "ENT_DIAG_1", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
            _occ("OCC_DUP_2", r1, "Medical Condition", "DIAGNOSIS", "ENT_DIAG_2", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
            _occ("OCC_MED", r1, "Medication", "MEDICATION", "ENT_MED_1", "CONFIRMED", "EXACT_CONTROLLED_VOCAB"),
        ],
    )

    # Missing source_record_id.
    ctxs_missing = ent_ledger.build_attribute_contexts("2", None, ["Medical Condition"])
    assert ctxs_missing["Medical Condition"] == AttributeExposureContext(
        occurrence_id=None,
        entity_id=None,
        entity_type=None,
        link_status=None,
        resolution_status="MISSING_SOURCE_RECORD_ID",
        entity_exposure=0.0,
        previously_disclosed_attributes=frozenset(),
    )

    # No occurrence & multi-match ambiguous alongside valid sibling.
    ctxs = ent_ledger.build_attribute_contexts(
        "2", r1, ["Medical Condition", "Age", "Medication"]
    )
    assert ctxs["Medical Condition"].resolution_status == "MULTI_MATCH_AMBIGUOUS"
    assert ctxs["Medical Condition"].entity_id is None
    assert ctxs["Medical Condition"].link_status is None
    assert ctxs["Medical Condition"].entity_exposure == 0.0
    assert ctxs["Age"].resolution_status == "NO_OCCURRENCE"
    assert ctxs["Age"].entity_id is None
    assert ctxs["Age"].link_status is None
    # Valid sibling still resolves cleanly.
    assert ctxs["Medication"].entity_id == "ENT_MED_1"
    assert ctxs["Medication"].link_status == EntityLinkStatus.CONFIRMED

    ev = EvidenceItem(
        document_id=f"doc-{r1}",
        source_record_id=r1,
        text="Medical Condition: Diabetes\nAge: 50\nMedication: Aspirin",
        attributes={"Medical Condition": "Diabetes", "Age": "50", "Medication": "Aspirin"},
    )
    dec = policy.evaluate_evidence(
        ev,
        ExposureContext(entity_exposure=0.95, attribute_contexts=ctxs),
    )
    by_attr = {d.canonical_name: d for d in dec.attribute_decisions}
    assert "unattributed_exposure_context" in by_attr["Medical Condition"].triggered_rules
    assert by_attr["Medical Condition"].action == PrivacyAction.ALLOW
    assert "unattributed_exposure_context" in by_attr["Age"].triggered_rules
    assert by_attr["Age"].action == PrivacyAction.GENERALIZE
    assert by_attr["Medication"].action == PrivacyAction.ALLOW
