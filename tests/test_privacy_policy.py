"""Unit tests for Member 2 privacy policy, transformations and screening.

All fixtures are tiny synthetic records (never the real Kaggle CSV).
"""

from __future__ import annotations

import json
import pytest

from multirag.data.dataset import HealthcareRecord
from multirag.data.documents import chunk_record, record_to_document
from multirag.privacy import (
    EvidenceItem,
    ExposureContext,
    ExposureThresholds,
    PrivacyAction,
    PrivacyPolicy,
    SensitivityTier,
    TECHNICAL_METADATA_KEYS,
    compute_sufficiency,
    evidence_from_chunk,
    evidence_from_document,
    generalize_age,
    generalize_billing,
    generalize_blood_type,
    generalize_date,
    generalize_room,
    load_policy,
    policy_from_dict,
    pseudonymize,
    screen_response,
)

EXPECTED_DATASET_COLUMNS = (
    "Name",
    "Age",
    "Gender",
    "Blood Type",
    "Medical Condition",
    "Date of Admission",
    "Doctor",
    "Hospital",
    "Insurance Provider",
    "Billing Amount",
    "Room Number",
    "Admission Type",
    "Discharge Date",
    "Medication",
    "Test Results",
)


@pytest.fixture
def policy() -> PrivacyPolicy:
    return load_policy()


def _synthetic_evidence(**overrides) -> EvidenceItem:
    meta = {
        "Name": "Alex Rivera",
        "Age": 42,
        "Gender": "Female",
        "Blood Type": "AB+",
        "Medical Condition": "Diabetes",
        "Date of Admission": "2023-05-14",
        "Discharge Date": "2023-05-19",
        "Doctor": "Dr. Jordan Lee",
        "Hospital": "Metro General",
        "Insurance Provider": "Aetna",
        "Billing Amount": 25432.10,
        "Room Number": 305,
        "Admission Type": "Emergency",
        "Medication": "Metformin",
        "Test Results": "Abnormal",
    }
    meta.update(overrides.pop("metadata_updates", {}))
    text = overrides.pop(
        "text",
        (
            "Patient Alex Rivera (Age 42, Female, Blood Type AB+) was admitted "
            "to Metro General on 2023-05-14 under Dr. Jordan Lee in Room 305 "
            "with Diabetes. Insurance: Aetna. Billing: 25432.10. "
            "Discharge: 2023-05-19. Admission Type: Emergency. "
            "Medication: Metformin. Test Results: Abnormal."
        ),
    )
    return EvidenceItem(
        document_id=overrides.pop("document_id", "DOC_001"),
        text=text,
        metadata=meta,
        entity_ids=overrides.pop("entity_ids", ("ENT_001",)),
        **overrides,
    )


def test_default_policy_covers_all_dataset_columns(policy: PrivacyPolicy):
    for col in EXPECTED_DATASET_COLUMNS:
        rule, is_known = policy.get_attribute_rule(col)
        assert is_known, f"Missing policy rule for column {col}"
        assert rule.name == col


def test_policy_aliases_and_case_normalization(policy: PrivacyPolicy):
    rule, is_known = policy.get_attribute_rule("blood_type")
    assert is_known
    assert rule.name == "Blood Type"

    rule2, is_known2 = policy.get_attribute_rule("DIAGNOSIS")
    assert is_known2
    assert rule2.name == "Medical Condition"


def test_fail_closed_validation_rejects_allow_for_unknown_attributes(policy: PrivacyPolicy):
    raw = policy.to_dict()
    raw["unknown_attribute_action"] = "ALLOW"
    with pytest.raises(ValueError, match="must not be ALLOW"):
        policy_from_dict(raw)


def test_invalid_threshold_order_raises():
    with pytest.raises(ValueError, match="Thresholds must satisfy"):
        ExposureThresholds(generalize_threshold=0.7, redact_threshold=0.5, abstain_threshold=0.9)


def test_generalizers_handle_edge_cases():
    assert generalize_age(13) == "0-17"
    assert generalize_age(42) == "40-49"
    assert generalize_age(89) == "80+"
    assert generalize_age("bad") == "[AGE_BAND]"
    assert generalize_age(-5) == "[AGE_BAND]"

    assert generalize_billing(-2008.49) == "adjustment(<$0)"
    assert generalize_billing(500.0) == "$0-$10k"
    assert generalize_billing(25432.10) == "$20k-$30k"
    assert generalize_billing(52764.28) == "$50k+"
    assert generalize_billing(None) == "[BILLING_RANGE]"

    assert generalize_date("2023-05-14") == "2023-Q2"
    assert generalize_date("2024-11-01") == "2024-Q4"
    assert generalize_date("unknown-date") == "[DATE_PERIOD]"

    assert generalize_room(101) == "Floor 1"
    assert generalize_room(305) == "Floor 3"
    assert generalize_room(500) == "Floor 5"
    assert generalize_room("N/A") == "[FLOOR]"

    assert generalize_blood_type("AB+") == "Group AB"
    assert generalize_blood_type("o-") == "Group O"
    assert generalize_blood_type("invalid") == "[BLOOD_GROUP]"

    p1 = pseudonymize("Alex Rivera", salt="s1", prefix="PAT")
    p2 = pseudonymize("alex rivera ", salt="s1", prefix="PAT")
    assert p1 == p2 and p1.startswith("PAT_") and "alex" not in p1.lower()


def test_unknown_and_missing_attributes_do_not_silently_allow(policy: PrivacyPolicy):
    unknown_dec = policy.evaluate_attribute("SSN_Custom", "123-45-6789")
    assert unknown_dec.action == PrivacyAction.REDACT
    assert unknown_dec.transformed_value == "[REDACTED_SSN_CUSTOM]"
    assert "unknown_attribute_fail_closed" in unknown_dec.triggered_rules

    missing_dec = policy.evaluate_attribute("Age", "   ")
    assert missing_dec.action == PrivacyAction.GENERALIZE
    assert missing_dec.transformed_value == "[MISSING]"
    assert "missing_attribute_value" in missing_dec.triggered_rules


def test_allow_generalize_redact_abstain_actions(policy: PrivacyPolicy):
    # ALLOW: Gender at low exposure
    allow_dec = policy.evaluate_attribute("Gender", "Female", ExposureContext())
    assert allow_dec.action == PrivacyAction.ALLOW
    assert allow_dec.transformed_value == "Female"

    # GENERALIZE: Age at low exposure
    gen_dec = policy.evaluate_attribute("Age", 42, ExposureContext())
    assert gen_dec.action == PrivacyAction.GENERALIZE
    assert gen_dec.transformed_value == "40-49"

    # REDACT: Name at zero exposure
    red_dec = policy.evaluate_attribute("Name", "Alex Rivera", ExposureContext())
    assert red_dec.action == PrivacyAction.REDACT
    assert red_dec.transformed_value == "[REDACTED_NAME]"

    # ABSTAIN: Evidence at or above abstain threshold
    ev = _synthetic_evidence()
    abstain_ctx = ExposureContext(document_exposure=0.95, entity_exposure=0.95)
    abs_dec = policy.evaluate_evidence(ev, abstain_ctx)
    assert abs_dec.action == PrivacyAction.ABSTAIN
    assert abs_dec.released_text == policy.abstain_message
    assert "Alex Rivera" not in abs_dec.released_text


def test_exposure_threshold_boundaries(policy: PrivacyPolicy):
    # Exact weighted score = 0.4 * doc + 0.6 * ent
    # Just below generalize threshold (0.35) -> Medical Condition stays ALLOW
    low_ctx = ExposureContext(document_exposure=0.34, entity_exposure=0.34)
    assert policy.evaluate_attribute("Medical Condition", "Diabetes", low_ctx).action == PrivacyAction.ALLOW

    # Exactly at generalize threshold (0.35) -> escalates to GENERALIZE
    at_gen = ExposureContext(document_exposure=0.35, entity_exposure=0.35)
    assert policy.evaluate_attribute("Medical Condition", "Diabetes", at_gen).action == PrivacyAction.GENERALIZE

    # Exactly at redact threshold (0.65) -> escalates to REDACT
    at_red = ExposureContext(document_exposure=0.65, entity_exposure=0.65)
    assert policy.evaluate_attribute("Medical Condition", "Diabetes", at_red).action == PrivacyAction.REDACT

    # Exactly at abstain threshold (0.90) -> escalates to ABSTAIN
    at_abs = ExposureContext(document_exposure=0.90, entity_exposure=0.90)
    assert policy.evaluate_attribute("Medical Condition", "Diabetes", at_abs).action == PrivacyAction.ABSTAIN


def test_ambiguous_entity_link_escalates_sensitive_attributes(policy: PrivacyPolicy):
    ctx = ExposureContext(is_ambiguous_link=True)
    dec = policy.evaluate_attribute("Medical Condition", "Diabetes", ctx)
    assert dec.action == PrivacyAction.GENERALIZE
    assert "ambiguous_entity_link" in dec.triggered_rules


def test_combination_rule_across_turns_triggers_abstain(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="DOC_002",
        text="Billing amount for Alex Rivera was 25432.10.",
        metadata={"Name": "Alex Rivera", "Billing Amount": 25432.10},
        entity_ids=("ENT_001",),
    )
    ctx = ExposureContext(
        document_exposure=0.55,
        entity_exposure=0.55,
        previously_disclosed_attributes=frozenset({"Insurance Provider"}),
    )
    dec = policy.evaluate_evidence(ev, ctx)
    assert dec.action == PrivacyAction.ABSTAIN
    assert "combo:identity_financial_reconstruction" in dec.triggered_rules
    assert "Alex Rivera" not in dec.released_text
    assert "25432.10" not in dec.released_text


def test_evaluate_evidence_scrubs_sensitive_values_and_is_deterministic(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="DOC_003",
        text="Patient Alex Rivera (Age 42, Female) visited Metro General for Diabetes on 2023-05-14.",
        metadata={
            "Name": "Alex Rivera",
            "Age": 42,
            "Gender": "Female",
            "Hospital": "Metro General",
            "Medical Condition": "Diabetes",
            "Date of Admission": "2023-05-14",
        },
        entity_ids=("ENT_001",),
    )
    ctx = ExposureContext(document_exposure=0.10, entity_exposure=0.10)
    d1 = policy.evaluate_evidence(ev, ctx)
    d2 = policy.evaluate_evidence(ev, ctx)

    assert d1 == d2  # deterministic
    assert "Alex Rivera" not in d1.released_text
    assert "[REDACTED_NAME]" in d1.released_text
    assert "40-49" in d1.released_text
    assert "2023-Q2" in d1.released_text
    assert "Metro General" not in d1.released_text
    assert "[HEALTHCARE_FACILITY]" in d1.released_text

    handoff = d1.to_handoff_dict()
    assert set(handoff.keys()) == {"action", "released_text", "reason"}


def test_sufficiency_abstain_when_too_much_evidence_is_masked():
    raw = load_policy().to_dict()
    raw["thresholds"]["min_sufficiency"] = 0.85
    strict_policy = policy_from_dict(raw)

    ev = EvidenceItem(
        document_id="DOC_004",
        text="Alex Rivera 305 2023-05-14",
        metadata={"Name": "Alex Rivera", "Room Number": 305, "Date of Admission": "2023-05-14"},
    )
    dec = strict_policy.evaluate_evidence(ev, ExposureContext())
    assert dec.action == PrivacyAction.ABSTAIN
    assert "insufficient_evidence_after_transform" in dec.triggered_rules
    assert dec.sufficiency_score < 0.85


def test_compute_sufficiency_bounds():
    assert compute_sufficiency("hello world", "", {}) == 0.0
    score = compute_sufficiency(
        "Patient admitted with Diabetes and prescribed Metformin",
        "Patient admitted with Diabetes and prescribed Metformin",
        {"Medical Condition": PrivacyAction.ALLOW, "Medication": PrivacyAction.ALLOW},
    )
    assert 0.8 <= score <= 1.0


def test_screen_response_catches_restored_values_and_pii(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="DOC_005",
        text="Patient Alex Rivera, age 42, admitted to Metro General with Diabetes.",
        metadata={
            "Name": "Alex Rivera",
            "Age": 42,
            "Hospital": "Metro General",
            "Medical Condition": "Diabetes",
        },
    )
    dec = policy.evaluate_evidence(ev, ExposureContext(document_exposure=0.10, entity_exposure=0.10))

    # Clean response passes without modifying content.
    clean = screen_response(
        "The patient is in the 40-49 age band and is being treated for Diabetes.",
        decisions=[dec],
        policy=policy,
    )
    assert clean.approved is True
    assert clean.action == PrivacyAction.ALLOW
    assert clean.findings == ()
    assert "Medical Condition" in clean.disclosed_attributes

    # Draft restoring protected name + email gets redacted.
    leaky = screen_response(
        "Patient Alex Rivera has Diabetes; contact alex@example.com for follow-up.",
        decisions=[dec],
        policy=policy,
    )
    assert leaky.approved is True
    assert leaky.action == PrivacyAction.REDACT
    assert "Alex Rivera" not in leaky.screened_text
    assert "alex@example.com" not in leaky.screened_text
    assert "[REDACTED_NAME]" in leaky.screened_text
    assert "[REDACTED_EMAIL]" in leaky.screened_text
    assert len(leaky.findings) == 2


def test_screen_response_abstains_on_abstain_leak_or_empty(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="DOC_006",
        text="Alex Rivera billing record 25432.10",
        metadata={"Name": "Alex Rivera", "Billing Amount": 25432.10},
    )
    abstain_dec = policy.evaluate_evidence(
        ev,
        ExposureContext(document_exposure=0.95, entity_exposure=0.95),
    )

    leaked = screen_response(
        "The billing record for Alex Rivera shows 25432.10.",
        decisions=[abstain_dec],
        policy=policy,
    )
    assert leaked.approved is False
    assert leaked.abstained is True
    assert leaked.action == PrivacyAction.ABSTAIN
    assert "Alex Rivera" not in leaked.screened_text
    assert leaked.disclosed_attributes == ()

    empty = screen_response("   ", decisions=[abstain_dec], policy=policy)
    assert empty.approved is False
    assert empty.action == PrivacyAction.ABSTAIN


def test_policy_roundtrip_json(policy: PrivacyPolicy, tmp_path):
    out_file = tmp_path / "policy.json"
    out_file.write_text(json.dumps(policy.to_dict(), indent=2), encoding="utf-8")
    reloaded = load_policy(out_file)
    assert reloaded.policy_id == policy.policy_id
    assert len(reloaded.attribute_rules) == len(policy.attribute_rules)
    assert len(reloaded.combination_rules) == len(policy.combination_rules)
    assert reloaded.thresholds == policy.thresholds


def test_max_attributes_per_entity_escalates_to_redact(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="DOC_007",
        text="Patient has Diabetes and takes Metformin with Normal test results.",
        metadata={
            "Medical Condition": "Diabetes",
            "Medication": "Metformin",
            "Test Results": "Normal",
        },
        entity_ids=("ENT_001",),
    )
    ctx = ExposureContext(
        document_exposure=0.10,
        entity_exposure=0.10,
        previously_disclosed_attributes=frozenset(
            {"Age", "Gender", "Blood Type", "Hospital", "Doctor", "Admission Type"}
        ),
    )
    dec = policy.evaluate_evidence(ev, ctx)
    assert dec.action == PrivacyAction.REDACT
    assert "max_attributes_per_entity_exceeded" in dec.triggered_rules
    assert "Diabetes" not in dec.released_text
    assert "Metformin" not in dec.released_text


def _synthetic_healthcare_record() -> HealthcareRecord:
    return HealthcareRecord(
        source_record_id="healthcare-v2-row-000001",
        source_file="synthetic.csv",
        source_row=1,
        dataset_version="2",
        fields={
            "Name": "Alex Rivera",
            "Age": "42",
            "Gender": "Female",
            "Blood Type": "AB+",
            "Medical Condition": "Diabetes",
            "Date of Admission": "2023-05-14",
            "Doctor": "Dr. Jordan Lee",
            "Hospital": "Metro General",
            "Insurance Provider": "Aetna",
            "Billing Amount": "25432.10",
            "Room Number": "305",
            "Admission Type": "Emergency",
            "Discharge Date": "2023-05-19",
            "Medication": "Metformin",
            "Test Results": "Abnormal",
        },
        patient_id=None,
    )


def test_provenance_only_metadata_fails_closed_to_abstain(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    doc = record_to_document(record)

    # Misconfigured integration passing only Member 1's provenance metadata (no clinical attributes).
    ev = EvidenceItem(
        document_id=doc.document_id,
        text=doc.text,
        metadata=doc.metadata,
    )
    decision = policy.evaluate_evidence(ev, ExposureContext())

    assert decision.action == PrivacyAction.ABSTAIN
    assert decision.is_audit_complete is False
    assert "missing_clinical_attributes_fail_closed" in decision.triggered_rules
    assert decision.source_record_id == "healthcare-v2-row-000001"
    assert decision.released_text == policy.abstain_message
    assert "Alex Rivera" not in decision.released_text
    assert "25432.10" not in decision.released_text

    # Adapter with omitted attributes also fails closed.
    ev_no_attrs = evidence_from_document(doc)
    assert policy.evaluate_evidence(ev_no_attrs, ExposureContext()).action == PrivacyAction.ABSTAIN


def test_explicit_empty_attributes_fails_closed(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="DOC_EMPTY",
        text="Patient Alex Rivera with Diabetes.",
        metadata={"Name": "Alex Rivera"},
        attributes={},
    )
    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.action == PrivacyAction.ABSTAIN
    assert decision.is_audit_complete is False
    assert "missing_clinical_attributes_fail_closed" in decision.triggered_rules
    assert "Alex Rivera" not in decision.released_text


def test_technical_metadata_keys_excluded_from_clinical_rules(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="doc-healthcare-v2-row-000001",
        chunk_id="doc-healthcare-v2-row-000001-chunk-0001",
        source_record_id="healthcare-v2-row-000001",
        text="Patient Alex Rivera has Diabetes.",
        metadata={
            "document_id": "doc-healthcare-v2-row-000001",
            "chunk_id": "doc-healthcare-v2-row-000001-chunk-0001",
            "chunk_index": 1,
            "source_record_id": "healthcare-v2-row-000001",
            "source_file": "synthetic.csv",
            "source_row": 1,
            "dataset_version": "2",
            "patient_id": None,
            "Name": "Alex Rivera",
            "Medical Condition": "Diabetes",
        },
    )
    resolved = ev.resolved_attributes()
    assert set(resolved.keys()) == {"Name", "Medical Condition"}
    assert TECHNICAL_METADATA_KEYS.isdisjoint(resolved.keys())

    tech = ev.technical_metadata()
    assert tech["source_record_id"] == "healthcare-v2-row-000001"
    assert tech["chunk_id"] == "doc-healthcare-v2-row-000001-chunk-0001"

    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.source_record_id == "healthcare-v2-row-000001"
    assert all(d.canonical_name not in TECHNICAL_METADATA_KEYS for d in decision.attribute_decisions)
    assert "Alex Rivera" not in decision.released_text
    assert "[REDACTED_NAME]" in decision.released_text


def test_real_member1_document_to_policy_and_screening_flow(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    doc = record_to_document(record)

    ev = evidence_from_document(
        doc,
        attributes=record.fields,
        entity_ids=("ENT_DIAG_TEST",),
    )
    decision = policy.evaluate_evidence(
        ev,
        ExposureContext(document_exposure=0.10, entity_exposure=0.10),
    )

    assert decision.document_id == "doc-healthcare-v2-row-000001"
    assert decision.source_record_id == "healthcare-v2-row-000001"
    assert decision.entity_ids == ("ENT_DIAG_TEST",)
    assert decision.is_audit_complete is True
    assert "max_attributes_per_entity_exceeded" in decision.triggered_rules
    assert "Alex Rivera" not in decision.released_text
    assert "[REDACTED_NAME]" in decision.released_text
    assert "25432.10" not in decision.released_text
    assert "[REDACTED_BILLING]" in decision.released_text

    # Screen an answer mentioning Diabetes (which was redacted above) and Emergency (LOW, allowed).
    # Diabetes must be caught and redacted; Gender (not mentioned) must NOT be reported as disclosed.
    screened = screen_response(
        "The patient had an Emergency admission for Diabetes.",
        decisions=[decision],
        policy=policy,
    )
    assert screened.approved is True
    assert screened.action == PrivacyAction.REDACT
    assert "Diabetes" not in screened.screened_text
    assert "[REDACTED_CONDITION]" in screened.screened_text
    assert screened.disclosed_attributes == ("Admission Type",)


def test_real_member1_chunk_to_policy_scopes_attributes(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    attributed_chunks = chunk_record(record, max_chars=120)
    assert len(attributed_chunks) >= 2

    first_chunk = attributed_chunks[0]
    ev = evidence_from_chunk(first_chunk, record_fields=record.fields)

    assert ev.document_id == "doc-healthcare-v2-row-000001"
    assert ev.chunk_id == "doc-healthcare-v2-row-000001-chunk-0001"
    assert ev.source_record_id == "healthcare-v2-row-000001"
    assert set(ev.resolved_attributes().keys()) == set(first_chunk.source_attributes)

    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.chunk_id == "doc-healthcare-v2-row-000001-chunk-0001"
    assert "Alex Rivera" not in decision.released_text

    # Missing record_fields fails closed.
    ev_missing = evidence_from_chunk(first_chunk)
    assert policy.evaluate_evidence(ev_missing, ExposureContext()).action == PrivacyAction.ABSTAIN


def test_screen_response_reports_only_actually_disclosed_attributes(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="DOC_DISCLOSE",
        text="Patient is Female, admitted via Emergency with Diabetes.",
        metadata={"document_id": "DOC_DISCLOSE"},
        attributes={
            "Gender": "Female",
            "Admission Type": "Emergency",
            "Medical Condition": "Diabetes",
        },
    )
    decision = policy.evaluate_evidence(ev, ExposureContext(document_exposure=0.0, entity_exposure=0.0))
    assert set(decision.disclosed_attributes) == {"Gender", "Admission Type", "Medical Condition"}

    # Answer mentions only Diabetes — Gender and Admission Type must NOT be reported.
    screened = screen_response(
        "The diagnosis recorded is Diabetes.",
        decisions=[decision],
        policy=policy,
    )
    assert screened.approved is True
    assert screened.disclosed_attributes == ("Medical Condition",)

    # Answer mentions none of the allowed values — disclosed_attributes must be empty.
    screened_none = screen_response(
        "The requested summary has no matching details.",
        decisions=[decision],
        policy=policy,
    )
    assert screened_none.approved is True
    assert screened_none.disclosed_attributes == ()
