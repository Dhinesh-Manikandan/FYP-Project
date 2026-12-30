"""Unit tests for Member 2 privacy policy, transformations and screening.

All fixtures are tiny synthetic records (never the real Kaggle CSV).
"""

from __future__ import annotations

import json
import pytest

from multirag.data.dataset import HealthcareRecord
from multirag.data.documents import chunk_record, record_to_document
from multirag.privacy import (
    DisclosureRecord,
    EntityLinkStatus,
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


def test_evidence_from_chunk_all_expected_attributes_available(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    first_chunk = chunk_record(record, max_chars=120)[0]

    ev = evidence_from_chunk(first_chunk, record_fields=record.fields)
    assert ev.expected_attributes == first_chunk.source_attributes
    assert ev.missing_attributes == ()
    assert set(ev.resolved_attributes().keys()) == set(first_chunk.source_attributes)

    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.is_audit_complete is True
    assert "incomplete_clinical_attributes_fail_closed" not in decision.triggered_rules
    assert "missing_clinical_attributes_fail_closed" not in decision.triggered_rules


def test_evidence_from_chunk_single_missing_attribute_fails_closed(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    first_chunk = chunk_record(record, max_chars=120)[0]
    assert len(first_chunk.source_attributes) >= 2
    missing_name = first_chunk.source_attributes[-1]
    partial_fields = {k: v for k, v in record.fields.items() if k != missing_name}

    ev = evidence_from_chunk(first_chunk, record_fields=partial_fields)
    assert ev.expected_attributes == first_chunk.source_attributes
    assert ev.missing_attributes == (missing_name,)

    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.action == PrivacyAction.ABSTAIN
    assert decision.is_audit_complete is False
    assert "incomplete_clinical_attributes_fail_closed" in decision.triggered_rules
    assert missing_name in decision.reason
    assert decision.released_text == policy.abstain_message
    assert "Alex Rivera" not in decision.released_text


def test_evidence_from_chunk_multiple_missing_attributes_fails_closed(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    first_chunk = chunk_record(record, max_chars=120)[0]
    assert len(first_chunk.source_attributes) >= 3
    missing_names = first_chunk.source_attributes[-2:]
    partial_fields = {
        k: v for k, v in record.fields.items() if k not in missing_names
    }

    ev = evidence_from_chunk(first_chunk, record_fields=partial_fields)
    assert ev.missing_attributes == missing_names

    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.action == PrivacyAction.ABSTAIN
    assert decision.is_audit_complete is False
    assert "incomplete_clinical_attributes_fail_closed" in decision.triggered_rules
    for name in missing_names:
        assert name in decision.reason


def test_direct_evidence_item_missing_expected_attributes_fails_closed(policy: PrivacyPolicy):
    # Direct EvidenceItem caller supplies expected_attributes without missing_attributes.
    ev = EvidenceItem(
        document_id="DOC_INCOMPLETE",
        text="Patient is Female with Diabetes.",
        metadata={"document_id": "DOC_INCOMPLETE"},
        attributes={"Gender": "Female"},
        expected_attributes=("Gender", "Medical Condition"),
    )
    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.action == PrivacyAction.ABSTAIN
    assert decision.is_audit_complete is False
    assert "incomplete_clinical_attributes_fail_closed" in decision.triggered_rules
    assert "Medical Condition" in decision.reason
    assert "Diabetes" not in decision.released_text


def test_technical_metadata_not_treated_as_missing_clinical_evidence(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    chunk = chunk_record(record, max_chars=512)[0]
    # Simulate provenance list accidentally containing technical metadata keys.
    class _ChunkWithTechAttr:
        def __init__(self, inner):
            self.chunk = inner.chunk
            self.source_attributes = (*inner.source_attributes, "document_id", "source_record_id")

    ev = evidence_from_chunk(_ChunkWithTechAttr(chunk), record_fields=record.fields)
    assert "document_id" not in ev.expected_attributes
    assert "source_record_id" not in ev.expected_attributes
    assert ev.missing_attributes == ()

    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.is_audit_complete is True
    assert "incomplete_clinical_attributes_fail_closed" not in decision.triggered_rules


def test_empty_source_attributes_not_classified_as_incomplete(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    chunk = chunk_record(record, max_chars=512)[0]

    class _ChunkNoAttrs:
        def __init__(self, inner):
            self.chunk = inner.chunk
            self.source_attributes = ()

    ev = evidence_from_chunk(_ChunkNoAttrs(chunk), record_fields=record.fields)
    assert ev.expected_attributes == ()
    assert ev.missing_attributes == ()

    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.action == PrivacyAction.ABSTAIN
    assert decision.is_audit_complete is False
    assert "missing_clinical_attributes_fail_closed" in decision.triggered_rules
    assert "incomplete_clinical_attributes_fail_closed" not in decision.triggered_rules


def test_backward_compat_evidence_item_without_new_fields(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="DOC_LEGACY",
        text="Patient is Female.",
        metadata={"document_id": "DOC_LEGACY"},
        attributes={"Gender": "Female"},
    )
    assert ev.expected_attributes == ()
    assert ev.missing_attributes == ()

    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.action == PrivacyAction.ALLOW
    assert decision.is_audit_complete is True
    assert decision.disclosed_attributes == ("Gender",)


def test_max_attributes_per_entity_default_is_consistent():
    python_default = ExposureThresholds().max_attributes_per_entity
    dict_default = policy_from_dict({}).thresholds.max_attributes_per_entity
    json_default = load_policy().thresholds.max_attributes_per_entity
    assert python_default == 8
    assert dict_default == 8
    assert json_default == 8


def test_multidoc_screening_blocks_leak_from_incomplete_abstain_document(
    policy: PrivacyPolicy,
):
    record = _synthetic_healthcare_record()
    first_chunk = chunk_record(record, max_chars=120)[0]
    missing_name = first_chunk.source_attributes[-1]
    partial_fields = {k: v for k, v in record.fields.items() if k != missing_name}
    incomplete_ev = evidence_from_chunk(first_chunk, record_fields=partial_fields)
    incomplete_dec = policy.evaluate_evidence(incomplete_ev, ExposureContext())

    assert incomplete_dec.action == PrivacyAction.ABSTAIN
    assert "incomplete_clinical_attributes_fail_closed" in incomplete_dec.triggered_rules
    assert incomplete_dec.is_audit_complete is False
    assert any(attr == "Name" and val == "Alex Rivera" for attr, val, _ in incomplete_dec.protected_values)

    allow_ev = EvidenceItem(
        document_id="DOC_ALLOW",
        text="Admission type was Emergency.",
        metadata={"document_id": "DOC_ALLOW"},
        attributes={"Admission Type": "Emergency"},
    )
    allow_dec = policy.evaluate_evidence(allow_ev, ExposureContext())
    assert allow_dec.action == PrivacyAction.ALLOW

    # Draft mixes allowed info with a protected value from the incomplete ABSTAIN document.
    screened = screen_response(
        "Alex Rivera had an Emergency admission.",
        decisions=[incomplete_dec, allow_dec],
        policy=policy,
    )
    assert screened.approved is False
    assert screened.abstained is True
    assert screened.action == PrivacyAction.ABSTAIN
    assert "Alex Rivera" not in screened.screened_text
    assert screened.disclosed_attributes == ()


def test_evidence_from_chunk_record_fields_none_vs_empty_dict(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    first_chunk = chunk_record(record, max_chars=120)[0]

    ev_none = evidence_from_chunk(first_chunk, record_fields=None)
    ev_empty = evidence_from_chunk(first_chunk, record_fields={})

    for ev in (ev_none, ev_empty):
        assert ev.expected_attributes == first_chunk.source_attributes
        assert ev.missing_attributes == first_chunk.source_attributes
        assert ev.attributes == {}
        decision = policy.evaluate_evidence(ev, ExposureContext())
        assert decision.action == PrivacyAction.ABSTAIN
        assert decision.is_audit_complete is False
        assert "missing_clinical_attributes_fail_closed" in decision.triggered_rules
        assert "incomplete_clinical_attributes_fail_closed" in decision.triggered_rules


def test_evidence_from_chunk_source_attributes_none(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    chunk = chunk_record(record, max_chars=512)[0]

    class _ChunkWithNoneAttrs:
        def __init__(self, inner):
            self.chunk = inner.chunk
            self.source_attributes = None

    ev = evidence_from_chunk(_ChunkWithNoneAttrs(chunk), record_fields=record.fields)
    assert ev.expected_attributes == ()
    assert ev.missing_attributes == ()
    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert decision.action == PrivacyAction.ABSTAIN
    assert "missing_clinical_attributes_fail_closed" in decision.triggered_rules
    assert "incomplete_clinical_attributes_fail_closed" not in decision.triggered_rules


def test_evidence_from_chunk_deduplicates_source_attributes(policy: PrivacyPolicy):
    record = _synthetic_healthcare_record()
    chunk = chunk_record(record, max_chars=512)[0]

    class _ChunkWithDupAttrs:
        def __init__(self, inner):
            self.chunk = inner.chunk
            self.source_attributes = ("Gender", "Age", "Gender", "Admission Type", "Age")

    ev = evidence_from_chunk(_ChunkWithDupAttrs(chunk), record_fields=record.fields)
    assert ev.expected_attributes == ("Gender", "Age", "Admission Type")
    assert ev.missing_attributes == ()

    partial = {k: v for k, v in record.fields.items() if k != "Age"}
    ev_partial = evidence_from_chunk(_ChunkWithDupAttrs(chunk), record_fields=partial)
    assert ev_partial.expected_attributes == ("Gender", "Age", "Admission Type")
    assert ev_partial.missing_attributes == ("Age",)
    decision = policy.evaluate_evidence(ev_partial, ExposureContext())
    assert decision.action == PrivacyAction.ABSTAIN
    assert "incomplete_clinical_attributes_fail_closed" in decision.triggered_rules


def test_present_attributes_with_none_or_empty_values_not_incomplete(policy: PrivacyPolicy):
    class _ChunkObj:
        def __init__(self, doc_id: str, chunk_id: str):
            self.chunk = type(
                "_C",
                (),
                {
                    "document_id": doc_id,
                    "chunk_id": chunk_id,
                    "text": "Gender: Female",
                    "metadata": {"document_id": doc_id, "chunk_id": chunk_id},
                },
            )()
            self.source_attributes = ("Gender", "Age", "Admission Type")

    ev = evidence_from_chunk(
        _ChunkObj("DOC_VALS", "DOC_VALS-chunk-0001"),
        record_fields={"Gender": "Female", "Age": None, "Admission Type": "   "},
    )
    assert ev.missing_attributes == ()
    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert "incomplete_clinical_attributes_fail_closed" not in decision.triggered_rules
    assert decision.is_audit_complete is True
    age_dec = next(d for d in decision.attribute_decisions if d.canonical_name == "Age")
    assert "missing_attribute_value" in age_dec.triggered_rules


def test_evidence_item_positional_compat_and_attribute_validation(policy: PrivacyPolicy):
    ev_pos = EvidenceItem(
        "DOC_POS",
        "Patient is Female.",
        {"document_id": "DOC_POS"},
        "healthcare-v2-row-000001",
        None,
        ("ENT_1",),
        "DOC_POS-chunk-0001",
        {"Gender": "Female"},
    )
    assert ev_pos.expected_attributes == ()
    assert ev_pos.missing_attributes == ()
    assert policy.evaluate_evidence(ev_pos, ExposureContext()).action == PrivacyAction.ALLOW

    ev_list = EvidenceItem(
        document_id="DOC_LIST",
        text="Patient is Female.",
        attributes={"Gender": "Female"},
        expected_attributes=["Gender"],  # type: ignore[arg-type]
        missing_attributes=[],  # type: ignore[arg-type]
    )
    assert ev_list.expected_attributes == ("Gender",)
    assert ev_list.missing_attributes == ()

    with pytest.raises(TypeError, match="expected_attributes"):
        EvidenceItem(
            document_id="DOC_BAD",
            text="Text",
            expected_attributes="Gender",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="missing_attributes"):
        EvidenceItem(
            document_id="DOC_BAD",
            text="Text",
            missing_attributes=b"Gender",  # type: ignore[arg-type]
        )


def test_legacy_metadata_fallback_with_expected_attributes(policy: PrivacyPolicy):
    ev_complete = EvidenceItem(
        document_id="DOC_META",
        text="Gender: Female. Admission Type: Emergency.",
        metadata={
            "document_id": "DOC_META",
            "Gender": "Female",
            "Admission Type": "Emergency",
        },
        expected_attributes=("Gender", "Admission Type"),
    )
    dec_complete = policy.evaluate_evidence(ev_complete, ExposureContext())
    assert dec_complete.action == PrivacyAction.ALLOW
    assert dec_complete.is_audit_complete is True

    ev_incomplete = EvidenceItem(
        document_id="DOC_META_MISS",
        text="Gender: Female.",
        metadata={
            "document_id": "DOC_META_MISS",
            "Gender": "Female",
        },
        expected_attributes=("Gender", "Medical Condition"),
    )
    dec_incomplete = policy.evaluate_evidence(ev_incomplete, ExposureContext())
    assert dec_incomplete.action == PrivacyAction.ABSTAIN
    assert dec_incomplete.is_audit_complete is False
    assert "incomplete_clinical_attributes_fail_closed" in dec_incomplete.triggered_rules
    assert "Medical Condition" in dec_incomplete.reason


def test_entity_link_status_enum_matches_member3_values():
    from multirag.entities.schema import LinkStatus

    assert [s.value for s in EntityLinkStatus] == [s.value for s in LinkStatus]
    assert {s.value for s in EntityLinkStatus} == {
        "CONFIRMED",
        "PROVISIONAL",
        "AMBIGUOUS",
        "UNLINKED",
    }


def test_confirmed_link_status_produces_normal_behaviour(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="DOC_CONF",
        text="Patient has Diabetes.",
        metadata={"document_id": "DOC_CONF"},
        attributes={"Medical Condition": "Diabetes"},
        entity_ids=("ENT_DIAG_1",),
    )
    ctx = ExposureContext(
        link_status=EntityLinkStatus.CONFIRMED,
        entity_link_statuses={"ENT_DIAG_1": EntityLinkStatus.CONFIRMED},
    )
    attr_dec = policy.evaluate_attribute("Medical Condition", "Diabetes", ctx)
    ev_dec = policy.evaluate_evidence(ev, ctx)

    assert attr_dec.action == PrivacyAction.ALLOW
    assert ev_dec.action == PrivacyAction.ALLOW
    for forbidden in (
        "provisional_entity_link",
        "ambiguous_entity_link",
        "ambiguous_link_guard",
        "unlinked_entity_mention",
    ):
        assert forbidden not in attr_dec.triggered_rules
        assert forbidden not in ev_dec.triggered_rules


def test_provisional_link_status_audit_only_by_default_and_not_confirmed(
    policy: PrivacyPolicy,
):
    assert policy.provisional_link_action is None
    ev = EvidenceItem(
        document_id="DOC_PROV",
        text="Patient has Diabetes under Dr. Jordan Lee.",
        metadata={"document_id": "DOC_PROV"},
        attributes={"Medical Condition": "Diabetes", "Doctor": "Dr. Jordan Lee"},
        entity_ids=("ENT_DOC_1",),
    )
    ctx = ExposureContext(
        link_status=EntityLinkStatus.PROVISIONAL,
        entity_link_statuses={"ENT_DOC_1": EntityLinkStatus.PROVISIONAL},
    )
    attr_dec = policy.evaluate_attribute("Medical Condition", "Diabetes", ctx)
    ev_dec = policy.evaluate_evidence(ev, ctx)

    assert attr_dec.action == PrivacyAction.ALLOW
    assert "provisional_entity_link" in attr_dec.triggered_rules
    assert "provisional_entity_link" in ev_dec.triggered_rules
    assert "confirmed" not in attr_dec.reason.lower() or "not treated as confirmed" in attr_dec.reason.lower()
    # Doctor keeps its base default (GENERALIZE); Medical Condition stays ALLOW.
    med_dec = next(d for d in ev_dec.attribute_decisions if d.canonical_name == "Medical Condition")
    doc_dec = next(d for d in ev_dec.attribute_decisions if d.canonical_name == "Doctor")
    assert med_dec.action == PrivacyAction.ALLOW
    assert doc_dec.action == PrivacyAction.GENERALIZE


def test_provisional_link_status_configured_escalation(policy: PrivacyPolicy):
    raw = policy.to_dict()
    raw["provisional_link_action"] = "GENERALIZE"
    strict_policy = policy_from_dict(raw)

    ctx = ExposureContext(
        link_status=EntityLinkStatus.PROVISIONAL,
        entity_link_statuses={"ENT_DOC_1": EntityLinkStatus.PROVISIONAL},
    )
    attr_dec = strict_policy.evaluate_attribute("Medical Condition", "Diabetes", ctx)
    assert attr_dec.action == PrivacyAction.GENERALIZE
    assert "provisional_entity_link" in attr_dec.triggered_rules

    ev = EvidenceItem(
        document_id="DOC_PROV_ESC",
        text="Patient has Diabetes.",
        metadata={"document_id": "DOC_PROV_ESC"},
        attributes={"Medical Condition": "Diabetes"},
        entity_ids=("ENT_DOC_1",),
    )
    ev_dec = strict_policy.evaluate_evidence(ev, ctx)
    assert ev_dec.action == PrivacyAction.GENERALIZE
    assert "provisional_entity_link" in ev_dec.triggered_rules

    # Mixed CONFIRMED + PROVISIONAL must not blanket-escalate unrelated attributes.
    mixed_ctx = ExposureContext(
        entity_link_statuses={
            "ENT_DIAG_1": EntityLinkStatus.CONFIRMED,
            "ENT_DOC_1": EntityLinkStatus.PROVISIONAL,
        }
    )
    mixed_dec = strict_policy.evaluate_evidence(ev, mixed_ctx)
    assert mixed_dec.action == PrivacyAction.ALLOW
    assert "provisional_entity_link" in mixed_dec.triggered_rules


def test_ambiguous_link_status_and_no_blanket_escalation_on_mixed_evidence(
    policy: PrivacyPolicy,
):
    ctx = ExposureContext(link_status=EntityLinkStatus.AMBIGUOUS)
    assert ctx.has_ambiguous_link is True
    assert ctx.is_ambiguous_link is False

    # Single-attribute evaluation escalates conservatively.
    attr_dec = policy.evaluate_attribute("Medical Condition", "Diabetes", ctx)
    assert attr_dec.action == PrivacyAction.GENERALIZE
    assert "ambiguous_entity_link" in attr_dec.triggered_rules

    # Evidence evaluation records ambiguous_link_guard without blanket-escalating
    # unrelated clinical attributes when only link_status/entity_link_statuses is set.
    ev = EvidenceItem(
        document_id="DOC_AMB_MIX",
        text="Patient Alex Rivera has Diabetes and takes Metformin.",
        metadata={"document_id": "DOC_AMB_MIX"},
        attributes={
            "Name": "Alex Rivera",
            "Medical Condition": "Diabetes",
            "Medication": "Metformin",
        },
        entity_ids=("ENT_DIAG_1", "ENT_MED_1"),
    )
    mixed_ctx = ExposureContext(
        link_status=EntityLinkStatus.AMBIGUOUS,
        entity_link_statuses={
            "ENT_DIAG_1": EntityLinkStatus.CONFIRMED,
            "ENT_MED_1": EntityLinkStatus.CONFIRMED,
        },
    )
    ev_dec = policy.evaluate_evidence(ev, mixed_ctx)
    assert "ambiguous_link_guard" in ev_dec.triggered_rules
    name_dec = next(d for d in ev_dec.attribute_decisions if d.canonical_name == "Name")
    diag_dec = next(d for d in ev_dec.attribute_decisions if d.canonical_name == "Medical Condition")
    med_dec = next(d for d in ev_dec.attribute_decisions if d.canonical_name == "Medication")
    assert name_dec.action == PrivacyAction.REDACT
    assert diag_dec.action == PrivacyAction.ALLOW
    assert med_dec.action == PrivacyAction.ALLOW


def test_legacy_is_ambiguous_link_behaviour_preserved(policy: PrivacyPolicy):
    ctx = ExposureContext(is_ambiguous_link=True)
    assert ctx.has_ambiguous_link is True

    ev = EvidenceItem(
        document_id="DOC_LEGACY_AMB",
        text="Patient has Diabetes.",
        metadata={"document_id": "DOC_LEGACY_AMB"},
        attributes={"Medical Condition": "Diabetes"},
    )
    ev_dec = policy.evaluate_evidence(ev, ctx)
    assert ev_dec.action == PrivacyAction.GENERALIZE
    assert "ambiguous_link_guard" in ev_dec.triggered_rules
    med_dec = next(d for d in ev_dec.attribute_decisions if d.canonical_name == "Medical Condition")
    assert med_dec.action == PrivacyAction.GENERALIZE
    assert "ambiguous_entity_link" in med_dec.triggered_rules


def test_unlinked_entity_status_audit_only_and_no_escalation(policy: PrivacyPolicy):
    ctx = ExposureContext(link_status=EntityLinkStatus.UNLINKED)
    assert ctx.has_unlinked_entity is True
    assert ctx.has_ambiguous_link is False

    ev = EvidenceItem(
        document_id="DOC_UNLINKED",
        text="Patient Alex Rivera has Diabetes.",
        metadata={"document_id": "DOC_UNLINKED"},
        attributes={"Name": "Alex Rivera", "Medical Condition": "Diabetes"},
        entity_ids=(),
    )
    ev_dec = policy.evaluate_evidence(ev, ctx)
    assert "unlinked_entity_mention" in ev_dec.triggered_rules
    name_dec = next(d for d in ev_dec.attribute_decisions if d.canonical_name == "Name")
    diag_dec = next(d for d in ev_dec.attribute_decisions if d.canonical_name == "Medical Condition")
    assert name_dec.action == PrivacyAction.REDACT
    assert diag_dec.action == PrivacyAction.ALLOW


def test_exposure_context_multiple_statuses_validation_and_immutability():
    source_map = {
        "ENT_DIAG_1": EntityLinkStatus.CONFIRMED,
        "ENT_DOC_1": EntityLinkStatus.PROVISIONAL,
        "ENT_X": EntityLinkStatus.AMBIGUOUS,
    }
    ctx = ExposureContext(
        link_status=EntityLinkStatus.UNLINKED,
        entity_link_statuses=source_map,
    )
    source_map["ENT_NEW"] = EntityLinkStatus.CONFIRMED
    assert "ENT_NEW" not in ctx.entity_link_statuses
    assert ctx.has_provisional_link is True
    assert ctx.has_ambiguous_link is True
    assert ctx.has_unlinked_entity is True

    with pytest.raises(TypeError):
        ctx.entity_link_statuses["ENT_MUT"] = EntityLinkStatus.CONFIRMED  # type: ignore[index]

    with pytest.raises(TypeError, match="EntityLinkStatus"):
        ExposureContext(link_status="CONFIRMED")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Mapping"):
        ExposureContext(entity_link_statuses="ENT_1")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Mapping"):
        ExposureContext(entity_link_statuses=b"ENT_1")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-empty"):
        ExposureContext(entity_link_statuses={"  ": EntityLinkStatus.CONFIRMED})

    with pytest.raises(TypeError, match="EntityLinkStatus"):
        ExposureContext(entity_link_statuses={"ENT_1": "PROVISIONAL"})  # type: ignore[dict-item]


def test_exposure_context_positional_constructor_compat():
    ctx = ExposureContext(0.1, 0.2, 2, frozenset({"Age"}), True)
    assert ctx.document_exposure == 0.1
    assert ctx.entity_exposure == 0.2
    assert ctx.turn_count == 2
    assert ctx.previously_disclosed_attributes == frozenset({"Age"})
    assert ctx.is_ambiguous_link is True
    assert ctx.link_status is None
    assert dict(ctx.entity_link_statuses) == {}
    assert ctx.has_ambiguous_link is True


def test_policy_serialization_and_legacy_json_provisional_link_action(
    policy: PrivacyPolicy,
):
    # Default None round-trips cleanly.
    data_default = policy.to_dict()
    assert data_default["provisional_link_action"] is None
    assert policy_from_dict(data_default).provisional_link_action is None

    # Configured value round-trips cleanly.
    data_cfg = policy.to_dict()
    data_cfg["provisional_link_action"] = "GENERALIZE"
    reloaded = policy_from_dict(data_cfg)
    assert reloaded.provisional_link_action == PrivacyAction.GENERALIZE
    assert reloaded.to_dict()["provisional_link_action"] == "GENERALIZE"

    # Legacy JSON omitting provisional_link_action still loads with None.
    legacy_data = policy.to_dict()
    legacy_data.pop("provisional_link_action")
    assert policy_from_dict(legacy_data).provisional_link_action is None


def test_direct_evaluate_attribute_no_blanket_escalation_on_mixed_statuses(
    policy: PrivacyPolicy,
):
    # 1. CONFIRMED diagnosis + AMBIGUOUS patient status must not escalate diagnosis.
    amb_mixed = ExposureContext(
        link_status=EntityLinkStatus.AMBIGUOUS,
        entity_link_statuses={"ENT_DIAG_1": EntityLinkStatus.CONFIRMED},
    )
    diag_amb = policy.evaluate_attribute("Medical Condition", "Diabetes", amb_mixed)
    assert diag_amb.action == PrivacyAction.ALLOW
    assert "ambiguous_entity_link" not in diag_amb.triggered_rules
    assert "ambiguous_link_guard" in diag_amb.triggered_rules

    # 2. CONFIRMED diagnosis + PROVISIONAL doctor status must not escalate even
    # when provisional_link_action is configured.
    raw = policy.to_dict()
    raw["provisional_link_action"] = "GENERALIZE"
    strict_policy = policy_from_dict(raw)
    prov_mixed = ExposureContext(
        link_status=EntityLinkStatus.CONFIRMED,
        entity_link_statuses={
            "ENT_DIAG_1": EntityLinkStatus.CONFIRMED,
            "ENT_DOC_1": EntityLinkStatus.PROVISIONAL,
        },
    )
    diag_prov = strict_policy.evaluate_attribute("Medical Condition", "Diabetes", prov_mixed)
    assert diag_prov.action == PrivacyAction.ALLOW
    assert "provisional_entity_link" in diag_prov.triggered_rules


def test_unlinked_and_provisional_mixed_context_does_not_escalate(
    policy: PrivacyPolicy,
):
    raw = policy.to_dict()
    raw["provisional_link_action"] = "GENERALIZE"
    strict_policy = policy_from_dict(raw)

    ev = EvidenceItem(
        document_id="DOC_UNL_PROV",
        text="Alex Rivera has Diabetes, Dr. Lee at Metro General.",
        metadata={"document_id": "DOC_UNL_PROV"},
        attributes={
            "Name": "Alex Rivera",
            "Medical Condition": "Diabetes",
            "Doctor": "Dr. Lee",
            "Hospital": "Metro General",
        },
        entity_ids=("ENT_DOC_1",),
    )
    ctx = ExposureContext(
        link_status=EntityLinkStatus.UNLINKED,
        entity_link_statuses={"ENT_DOC_1": EntityLinkStatus.PROVISIONAL},
    )
    ev_dec = strict_policy.evaluate_evidence(ev, ctx)
    assert "unlinked_entity_mention" in ev_dec.triggered_rules
    assert "provisional_entity_link" in ev_dec.triggered_rules
    by_name = {d.canonical_name: d.action for d in ev_dec.attribute_decisions}
    assert by_name["Name"] == PrivacyAction.REDACT
    assert by_name["Medical Condition"] == PrivacyAction.ALLOW
    assert by_name["Doctor"] == PrivacyAction.GENERALIZE
    assert by_name["Hospital"] == PrivacyAction.GENERALIZE

    # Also verify with REDACT configured so Doctor/Hospital would change if escalated.
    raw_redact = policy.to_dict()
    raw_redact["provisional_link_action"] = "REDACT"
    redact_policy = policy_from_dict(raw_redact)
    ev_dec_redact = redact_policy.evaluate_evidence(ev, ctx)
    by_name_redact = {d.canonical_name: d.action for d in ev_dec_redact.attribute_decisions}
    assert by_name_redact["Medical Condition"] == PrivacyAction.ALLOW
    assert by_name_redact["Doctor"] == PrivacyAction.GENERALIZE
    assert by_name_redact["Hospital"] == PrivacyAction.GENERALIZE


def test_contradictory_and_entity_only_ambiguous_statuses(policy: PrivacyPolicy):
    ev = EvidenceItem(
        document_id="DOC_CONTRA",
        text="Alex Rivera has Diabetes, Dr. Lee at Metro General.",
        metadata={"document_id": "DOC_CONTRA"},
        attributes={
            "Name": "Alex Rivera",
            "Medical Condition": "Diabetes",
            "Doctor": "Dr. Lee",
            "Hospital": "Metro General",
        },
        entity_ids=("ENT_1",),
    )

    # Contradictory primary CONFIRMED vs per-entity AMBIGUOUS: preserve both, no escalation.
    contra_ctx = ExposureContext(
        link_status=EntityLinkStatus.CONFIRMED,
        entity_link_statuses={"ENT_1": EntityLinkStatus.AMBIGUOUS},
    )
    contra_attr = policy.evaluate_attribute("Medical Condition", "Diabetes", contra_ctx)
    assert contra_attr.action == PrivacyAction.ALLOW
    assert "ambiguous_link_guard" in contra_attr.triggered_rules
    contra_ev = policy.evaluate_evidence(ev, contra_ctx)
    assert "ambiguous_link_guard" in contra_ev.triggered_rules
    by_name = {d.canonical_name: d.action for d in contra_ev.attribute_decisions}
    assert by_name["Name"] == PrivacyAction.REDACT
    assert by_name["Medical Condition"] == PrivacyAction.ALLOW
    assert by_name["Doctor"] == PrivacyAction.GENERALIZE
    assert by_name["Hospital"] == PrivacyAction.GENERALIZE

    # entity_link_statuses containing AMBIGUOUS with link_status=None: audit-only.
    ent_only_ctx = ExposureContext(
        link_status=None,
        entity_link_statuses={"ENT_1": EntityLinkStatus.AMBIGUOUS},
    )
    ent_only_attr = policy.evaluate_attribute("Medical Condition", "Diabetes", ent_only_ctx)
    assert ent_only_attr.action == PrivacyAction.ALLOW
    assert "ambiguous_link_guard" in ent_only_attr.triggered_rules
    ent_only_ev = policy.evaluate_evidence(ev, ent_only_ctx)
    assert "ambiguous_link_guard" in ent_only_ev.triggered_rules
    by_name_ent = {d.canonical_name: d.action for d in ent_only_ev.attribute_decisions}
    assert by_name_ent["Medical Condition"] == PrivacyAction.ALLOW
    assert by_name_ent["Doctor"] == PrivacyAction.GENERALIZE
    assert by_name_ent["Hospital"] == PrivacyAction.GENERALIZE


def test_provisional_link_action_rejects_allow_and_default_json_is_none():
    default_policy = load_policy()
    assert default_policy.provisional_link_action is None

    raw = default_policy.to_dict()
    raw["provisional_link_action"] = "ALLOW"
    with pytest.raises(ValueError, match="ALLOW is not a valid escalation action"):
        policy_from_dict(raw)

    raw_invalid = default_policy.to_dict()
    raw_invalid["provisional_link_action"] = "INVALID_ACTION"
    with pytest.raises(ValueError):
        policy_from_dict(raw_invalid)


def test_disclosure_record_construction_and_validation():
    rec = DisclosureRecord(
        attribute="Medical Condition",
        source_record_id="healthcare-v2-row-000001",
        document_id="doc-healthcare-v2-row-000001",
        chunk_id="doc-healthcare-v2-row-000001-chunk-0001",
        entity_ids=["ENT_DIAG_1"],  # type: ignore[arg-type]
        applied_action=PrivacyAction.ALLOW,
        transformed_value="Diabetes",
        released_in_response=True,
        value_was_missing=False,
    )
    assert rec.entity_ids == ("ENT_DIAG_1",)
    assert rec.released_in_response is True

    with pytest.raises(ValueError, match="non-empty"):
        DisclosureRecord(
            attribute="  ",
            source_record_id=None,
            document_id="DOC_1",
            chunk_id=None,
            entity_ids=(),
            applied_action=PrivacyAction.ALLOW,
            transformed_value="x",
        )
    with pytest.raises(TypeError, match="entity_ids"):
        DisclosureRecord(
            attribute="Gender",
            source_record_id=None,
            document_id="DOC_1",
            chunk_id=None,
            entity_ids="ENT_1",  # type: ignore[arg-type]
            applied_action=PrivacyAction.ALLOW,
            transformed_value="Female",
        )
    with pytest.raises(TypeError, match="entity_ids"):
        DisclosureRecord(
            attribute="Gender",
            source_record_id=None,
            document_id="DOC_1",
            chunk_id=None,
            entity_ids=b"ENT_1",  # type: ignore[arg-type]
            applied_action=PrivacyAction.ALLOW,
            transformed_value="Female",
        )
    with pytest.raises(TypeError, match="applied_action"):
        DisclosureRecord(
            attribute="Gender",
            source_record_id=None,
            document_id="DOC_1",
            chunk_id=None,
            entity_ids=(),
            applied_action="ALLOW",  # type: ignore[arg-type]
            transformed_value="Female",
        )
    with pytest.raises(ValueError, match="REDACT"):
        DisclosureRecord(
            attribute="Name",
            source_record_id=None,
            document_id="DOC_1",
            chunk_id=None,
            entity_ids=(),
            applied_action=PrivacyAction.REDACT,
            transformed_value="[REDACTED_NAME]",
            released_in_response=True,
        )
    with pytest.raises(ValueError, match="ABSTAIN"):
        DisclosureRecord(
            attribute="Name",
            source_record_id=None,
            document_id="DOC_1",
            chunk_id=None,
            entity_ids=(),
            applied_action=PrivacyAction.ABSTAIN,
            transformed_value=None,
            released_in_response=True,
        )
    with pytest.raises(ValueError, match="transformed_value must be None"):
        DisclosureRecord(
            attribute="Name",
            source_record_id=None,
            document_id="DOC_1",
            chunk_id=None,
            entity_ids=(),
            applied_action=PrivacyAction.ABSTAIN,
            transformed_value="Alex Rivera",
        )
    with pytest.raises(ValueError, match="value_was_missing"):
        DisclosureRecord(
            attribute="Age",
            source_record_id=None,
            document_id="DOC_1",
            chunk_id=None,
            entity_ids=(),
            applied_action=PrivacyAction.ALLOW,
            transformed_value="[MISSING]",
            released_in_response=True,
            value_was_missing=True,
        )


def test_disclosure_provenance_allow_generalize_redact_missing_end_to_end(
    policy: PrivacyPolicy,
):
    ev = EvidenceItem(
        document_id="doc-healthcare-v2-row-000001",
        chunk_id="doc-healthcare-v2-row-000001-chunk-0001",
        source_record_id="healthcare-v2-row-000001",
        entity_ids=("ENT_DIAG_1",),
        text=(
            "Patient Alex Rivera, age 42, admitted to Metro General on "
            "2023-05-14 with Diabetes. Billing: 25432.10."
        ),
        metadata={"document_id": "doc-healthcare-v2-row-000001"},
        attributes={
            "Name": "Alex Rivera",
            "Medical Condition": "Diabetes",
            "Admission Type": "Emergency",
            "Age": "42",
            "Date of Admission": "2023-05-14",
            "Billing Amount": "25432.10",
            "Hospital": "Metro General",
            "Room Number": "",
        },
    )
    decision = policy.evaluate_evidence(ev, ExposureContext())
    assert all(r.released_in_response is False for r in decision.disclosure_records)
    # Pre-screening PolicyDecision retains ALLOW values for release detection.
    pre_by_attr = {r.attribute: r for r in decision.disclosure_records}
    assert pre_by_attr["Medical Condition"].transformed_value == "Diabetes"
    assert pre_by_attr["Admission Type"].transformed_value == "Emergency"

    # Response releases ALLOW (Diabetes), concrete GENERALIZE (40-49, 2023-Q2),
    # placeholder token ([HEALTHCARE_FACILITY]), and omits Admission Type and $20k-$30k.
    screened = screen_response(
        "A patient aged 40-49 visited [HEALTHCARE_FACILITY] in 2023-Q2 for Diabetes.",
        decisions=[decision],
        policy=policy,
    )
    assert screened.approved is True
    by_attr = {r.attribute: r for r in screened.disclosure_records}

    # ALLOW released vs not released: raw value cleared post-screening while
    # released_in_response preserves detection result.
    assert by_attr["Medical Condition"].applied_action == PrivacyAction.ALLOW
    assert by_attr["Medical Condition"].transformed_value is None
    assert by_attr["Medical Condition"].released_in_response is True
    assert by_attr["Admission Type"].applied_action == PrivacyAction.ALLOW
    assert by_attr["Admission Type"].transformed_value is None
    assert by_attr["Admission Type"].released_in_response is False

    # Pre-screening PolicyDecision remains unmutated.
    assert pre_by_attr["Medical Condition"].transformed_value == "Diabetes"

    # Concrete GENERALIZE released vs not released.
    assert by_attr["Age"].applied_action == PrivacyAction.GENERALIZE
    assert by_attr["Age"].transformed_value == "40-49"
    assert by_attr["Age"].released_in_response is True
    assert by_attr["Date of Admission"].applied_action == PrivacyAction.GENERALIZE
    assert by_attr["Date of Admission"].transformed_value == "2023-Q2"
    assert by_attr["Date of Admission"].released_in_response is True
    assert by_attr["Billing Amount"].applied_action == PrivacyAction.GENERALIZE
    assert by_attr["Billing Amount"].transformed_value == "$20k-$30k"
    assert by_attr["Billing Amount"].released_in_response is False

    # Placeholder GENERALIZE token must not count as released.
    assert by_attr["Hospital"].applied_action == PrivacyAction.GENERALIZE
    assert by_attr["Hospital"].transformed_value == "[HEALTHCARE_FACILITY]"
    assert by_attr["Hospital"].released_in_response is False

    # REDACT never released and never stores raw Name.
    assert by_attr["Name"].applied_action == PrivacyAction.REDACT
    assert by_attr["Name"].transformed_value == "[REDACTED_NAME]"
    assert by_attr["Name"].released_in_response is False

    # Missing cell value tracked accurately.
    assert by_attr["Room Number"].value_was_missing is True
    assert by_attr["Room Number"].released_in_response is False

    # Flat disclosed_attributes remains ALLOW-only for backward compatibility.
    assert screened.disclosed_attributes == ("Medical Condition",)

    # Source provenance and entity IDs preserved verbatim.
    for rec in screened.disclosure_records:
        assert rec.source_record_id == "healthcare-v2-row-000001"
        assert rec.document_id == "doc-healthcare-v2-row-000001"
        assert rec.chunk_id == "doc-healthcare-v2-row-000001-chunk-0001"
        assert rec.entity_ids == ("ENT_DIAG_1",)


def test_disclosure_provenance_multiple_documents_chunks_and_unknown_entities(
    policy: PrivacyPolicy,
):
    ev_doc1 = EvidenceItem(
        document_id="doc-healthcare-v2-row-000001",
        chunk_id="doc-healthcare-v2-row-000001-chunk-0001",
        source_record_id="healthcare-v2-row-000001",
        entity_ids=("ENT_DIAG_1",),
        text="Medical Condition: Diabetes",
        metadata={"document_id": "doc-healthcare-v2-row-000001"},
        attributes={"Medical Condition": "Diabetes"},
    )
    ev_doc2 = EvidenceItem(
        document_id="doc-healthcare-v2-row-000002",
        chunk_id="doc-healthcare-v2-row-000002-chunk-0002",
        source_record_id="healthcare-v2-row-000002",
        entity_ids=(),  # unknown entity ownership stays empty
        text="Medical Condition: Asthma",
        metadata={"document_id": "doc-healthcare-v2-row-000002"},
        attributes={"Medical Condition": "Asthma"},
    )
    ev_doc3 = EvidenceItem(
        document_id="doc-healthcare-v2-row-000003",
        chunk_id="doc-healthcare-v2-row-000003-chunk-0001",
        source_record_id="healthcare-v2-row-000003",
        entity_ids=(),
        text="Medical Condition: Diabetes",
        metadata={"document_id": "doc-healthcare-v2-row-000003"},
        attributes={"Medical Condition": "Diabetes"},
    )
    d1 = policy.evaluate_evidence(ev_doc1, ExposureContext())
    d2 = policy.evaluate_evidence(ev_doc2, ExposureContext())
    d3 = policy.evaluate_evidence(ev_doc3, ExposureContext())

    # Conservative text matching marks both Diabetes records released, Asthma False.
    screened = screen_response(
        "The condition reported is Diabetes.",
        decisions=[d1, d2, d3],
        policy=policy,
    )
    assert screened.approved is True
    by_doc = {r.document_id: r for r in screened.disclosure_records}
    assert by_doc["doc-healthcare-v2-row-000001"].released_in_response is True
    assert by_doc["doc-healthcare-v2-row-000001"].entity_ids == ("ENT_DIAG_1",)
    assert by_doc["doc-healthcare-v2-row-000002"].released_in_response is False
    assert by_doc["doc-healthcare-v2-row-000002"].chunk_id == "doc-healthcare-v2-row-000002-chunk-0002"
    assert by_doc["doc-healthcare-v2-row-000002"].entity_ids == ()
    assert by_doc["doc-healthcare-v2-row-000003"].released_in_response is True
    assert by_doc["doc-healthcare-v2-row-000003"].entity_ids == ()


def test_disclosure_provenance_all_abstain_paths_override_and_preserve_provenance(
    policy: PrivacyPolicy,
):
    record = _synthetic_healthcare_record()
    first_chunk = chunk_record(record, max_chars=120)[0]

    # 1. Incomplete attributes ABSTAIN preserves both available and missing attributes.
    missing_name = first_chunk.source_attributes[-1]
    partial_fields = {k: v for k, v in record.fields.items() if k != missing_name}
    ev_incomplete = evidence_from_chunk(first_chunk, record_fields=partial_fields)
    dec_incomplete = policy.evaluate_evidence(ev_incomplete, ExposureContext())
    assert dec_incomplete.action == PrivacyAction.ABSTAIN
    assert dec_incomplete.disclosure_records
    by_inc = {r.attribute: r for r in dec_incomplete.disclosure_records}
    assert missing_name in by_inc and by_inc[missing_name].value_was_missing is True
    assert all(
        r.applied_action == PrivacyAction.ABSTAIN
        and r.transformed_value is None
        and r.released_in_response is False
        for r in dec_incomplete.disclosure_records
    )

    # 2. Exposure threshold ABSTAIN preserves provenance for all raw attributes.
    ev_exp = EvidenceItem(
        document_id="DOC_EXP_ABS",
        chunk_id="DOC_EXP_ABS-chunk-0001",
        source_record_id="healthcare-v2-row-000009",
        entity_ids=("ENT_1",),
        text="Diabetes and Age 42",
        metadata={"document_id": "DOC_EXP_ABS"},
        attributes={"Medical Condition": "Diabetes", "Age": "42"},
    )
    dec_exp = policy.evaluate_evidence(
        ev_exp, ExposureContext(document_exposure=0.95, entity_exposure=0.95)
    )
    assert dec_exp.action == PrivacyAction.ABSTAIN
    assert len(dec_exp.disclosure_records) == 2
    assert all(
        r.applied_action == PrivacyAction.ABSTAIN
        and r.transformed_value is None
        and r.released_in_response is False
        and r.source_record_id == "healthcare-v2-row-000009"
        for r in dec_exp.disclosure_records
    )

    # 3. Combination-rule ABSTAIN overrides earlier ALLOW/GENERALIZE attribute actions.
    ev_combo = EvidenceItem(
        document_id="DOC_COMBO_ABS",
        source_record_id="healthcare-v2-row-000010",
        entity_ids=("ENT_1",),
        text="Alex Rivera billed 25432.10",
        metadata={"document_id": "DOC_COMBO_ABS"},
        attributes={
            "Name": "Alex Rivera",
            "Billing Amount": "25432.10",
            "Gender": "Female",
        },
    )
    dec_combo = policy.evaluate_evidence(
        ev_combo,
        ExposureContext(
            document_exposure=0.55,
            entity_exposure=0.55,
            previously_disclosed_attributes=frozenset({"Insurance Provider"}),
        ),
    )
    assert dec_combo.action == PrivacyAction.ABSTAIN
    assert "combo:identity_financial_reconstruction" in dec_combo.triggered_rules
    assert len(dec_combo.disclosure_records) == 3
    assert all(
        r.applied_action == PrivacyAction.ABSTAIN
        and r.transformed_value is None
        and r.released_in_response is False
        for r in dec_combo.disclosure_records
    )

    # 4. Insufficient-sufficiency ABSTAIN overrides earlier actions and preserves provenance.
    raw = policy.to_dict()
    raw["thresholds"]["min_sufficiency"] = 0.85
    suff_policy = policy_from_dict(raw)
    ev_suff = EvidenceItem(
        document_id="DOC_SUFF_ABS",
        source_record_id="healthcare-v2-row-000011",
        text="Alex Rivera 305 2023-05-14",
        metadata={"document_id": "DOC_SUFF_ABS"},
        attributes={"Name": "Alex Rivera", "Room Number": "305", "Date of Admission": "2023-05-14"},
    )
    dec_suff = suff_policy.evaluate_evidence(ev_suff, ExposureContext())
    assert dec_suff.action == PrivacyAction.ABSTAIN
    assert "insufficient_evidence_after_transform" in dec_suff.triggered_rules
    assert len(dec_suff.disclosure_records) == 3
    assert all(
        r.applied_action == PrivacyAction.ABSTAIN
        and r.transformed_value is None
        and r.released_in_response is False
        for r in dec_suff.disclosure_records
    )

    # 5. Early ABSTAIN inside screen_response preserves records with released_in_response=False.
    leaked = screen_response(
        "The record shows Alex Rivera billed 25432.10.",
        decisions=[dec_combo],
        policy=policy,
    )
    assert leaked.approved is False
    assert leaked.abstained is True
    assert len(leaked.disclosure_records) == 3
    assert all(r.released_in_response is False for r in leaked.disclosure_records)
    assert "Alex Rivera" not in leaked.screened_text

    # Empty response also preserves upstream records with released_in_response=False.
    empty = screen_response("   ", decisions=[dec_exp], policy=policy)
    assert empty.abstained is True
    assert len(empty.disclosure_records) == 2
    assert all(r.released_in_response is False for r in empty.disclosure_records)

    # Early ABSTAIN with an ALLOW upstream decision must clear raw ALLOW value
    # in ScreeningResult while preserving provenance and PolicyDecision.
    ev_allow = EvidenceItem(
        document_id="DOC_ALLOW_EARLY",
        chunk_id="DOC_ALLOW_EARLY-chunk-0001",
        source_record_id="healthcare-v2-row-000012",
        entity_ids=("ENT_DIAG_1",),
        text="Medical Condition: Diabetes",
        metadata={"document_id": "DOC_ALLOW_EARLY"},
        attributes={"Medical Condition": "Diabetes"},
    )
    dec_allow = policy.evaluate_evidence(ev_allow, ExposureContext())
    assert dec_allow.disclosure_records[0].transformed_value == "Diabetes"

    early_empty = screen_response("   ", decisions=[dec_allow], policy=policy)
    assert early_empty.abstained is True
    assert len(early_empty.disclosure_records) == 1
    early_rec = early_empty.disclosure_records[0]
    assert early_rec.applied_action == PrivacyAction.ALLOW
    assert early_rec.transformed_value is None
    assert early_rec.released_in_response is False
    assert early_rec.source_record_id == "healthcare-v2-row-000012"
    assert early_rec.document_id == "DOC_ALLOW_EARLY"
    assert early_rec.chunk_id == "DOC_ALLOW_EARLY-chunk-0001"
    assert early_rec.entity_ids == ("ENT_DIAG_1",)
    # Multi-doc early ABSTAIN triggered by another ABSTAIN record leak.
    early_leak = screen_response(
        "Alex Rivera had Diabetes.",
        decisions=[dec_combo, dec_allow],
        policy=policy,
    )
    assert early_leak.abstained is True
    allow_after = next(
        r for r in early_leak.disclosure_records if r.document_id == "DOC_ALLOW_EARLY"
    )
    assert allow_after.transformed_value is None
    assert allow_after.released_in_response is False
    assert dec_allow.disclosure_records[0].transformed_value == "Diabetes"


# ---------------------------------------------------------------------------
# Per-attribute entity exposure context tests
# ---------------------------------------------------------------------------


def test_attribute_exposure_context_validation_and_immutability():
    from multirag.privacy import AttributeExposureContext

    confirmed = AttributeExposureContext(
        occurrence_id="OCC_1",
        entity_id="ENT_DIAG_1",
        entity_type="DIAGNOSIS",
        link_status=EntityLinkStatus.CONFIRMED,
        resolution_status="RESOLVED",
        entity_exposure=0.2,
        previously_disclosed_attributes=["Medical Condition"],
    )
    assert isinstance(confirmed.previously_disclosed_attributes, frozenset)
    with pytest.raises(AttributeError):
        confirmed.entity_exposure = 0.9  # type: ignore[misc]

    # Exposure validation: reject bool, negative, NaN, inf.
    for bad_exp in (-0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            AttributeExposureContext(
                entity_id="ENT_DIAG_1",
                entity_type="DIAGNOSIS",
                link_status=EntityLinkStatus.CONFIRMED,
                entity_exposure=bad_exp,
            )
    with pytest.raises(TypeError):
        AttributeExposureContext(
            entity_id="ENT_DIAG_1",
            entity_type="DIAGNOSIS",
            link_status=EntityLinkStatus.CONFIRMED,
            entity_exposure=True,  # type: ignore[arg-type]
        )

    # PATIENT must never carry canonical entity_id or CONFIRMED/PROVISIONAL status.
    with pytest.raises(ValueError):
        AttributeExposureContext(
            occurrence_id="OCC_PAT",
            entity_id="ENT_PAT_1",
            entity_type="PATIENT",
            link_status=EntityLinkStatus.UNLINKED,
        )
    with pytest.raises(ValueError):
        AttributeExposureContext(
            occurrence_id="OCC_PAT",
            entity_id="ENT_PAT_1",
            entity_type="PATIENT",
            link_status=EntityLinkStatus.CONFIRMED,
        )

    # AMBIGUOUS / UNLINKED must never carry canonical entity_id.
    for occ_status in (EntityLinkStatus.AMBIGUOUS, EntityLinkStatus.UNLINKED):
        with pytest.raises(ValueError):
            AttributeExposureContext(
                occurrence_id="OCC_1",
                entity_id="ENT_1",
                entity_type="PATIENT",
                link_status=occ_status,
            )

    # CONFIRMED / PROVISIONAL must carry entity_id.
    for ent_status in (EntityLinkStatus.CONFIRMED, EntityLinkStatus.PROVISIONAL):
        with pytest.raises(ValueError):
            AttributeExposureContext(
                occurrence_id="OCC_1",
                entity_id=None,
                entity_type="DOCTOR",
                link_status=ent_status,
            )

    # Unresolved attribution must not fabricate identity or link status.
    with pytest.raises(ValueError):
        AttributeExposureContext(
            entity_id="ENT_DIAG_1",
            resolution_status="NO_OCCURRENCE",
        )
    with pytest.raises(ValueError):
        AttributeExposureContext(
            link_status=EntityLinkStatus.CONFIRMED,
            entity_id="ENT_DIAG_1",
            resolution_status="MULTI_MATCH_AMBIGUOUS",
        )

    # RESOLVED requires non-None link_status.
    with pytest.raises(ValueError):
        AttributeExposureContext(resolution_status="RESOLVED", link_status=None)

    # Strict enum validation & bare str/bytes rejection.
    with pytest.raises(TypeError):
        AttributeExposureContext(
            entity_id="ENT_DIAG_1",
            entity_type="DIAGNOSIS",
            link_status="CONFIRMED",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        AttributeExposureContext(
            entity_id="ENT_DIAG_1",
            entity_type="DIAGNOSIS",
            link_status=EntityLinkStatus.CONFIRMED,
            previously_disclosed_attributes="Medical Condition",  # type: ignore[arg-type]
        )


def test_exposure_context_attribute_contexts_immutability_and_positional_compat():
    from multirag.privacy import AttributeExposureContext

    # Existing positional constructor remains completely compatible.
    legacy = ExposureContext(
        0.1,
        0.2,
        1,
        frozenset({"Age"}),
        True,
        EntityLinkStatus.AMBIGUOUS,
        {"ENT_1": EntityLinkStatus.AMBIGUOUS},
    )
    assert legacy.attribute_contexts == {}

    attr_ctx = AttributeExposureContext(
        occurrence_id="OCC_1",
        entity_id="ENT_DIAG_1",
        entity_type="DIAGNOSIS",
        link_status=EntityLinkStatus.CONFIRMED,
    )
    ctx = ExposureContext(attribute_contexts={"Medical Condition": attr_ctx})
    with pytest.raises(TypeError):
        ctx.attribute_contexts["Age"] = attr_ctx  # type: ignore[index]

    with pytest.raises(TypeError):
        ExposureContext(attribute_contexts={"Medical Condition": "bad"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        ExposureContext(attribute_contexts={"   ": attr_ctx})


def test_per_attribute_context_isolates_statuses_and_preserves_legacy_mode(
    policy: PrivacyPolicy,
):
    from multirag.privacy import AttributeExposureContext

    raw = policy.to_dict()
    raw["provisional_link_action"] = "GENERALIZE"
    prov_policy = policy_from_dict(raw)

    # Mixed evidence: PROVISIONAL Doctor + CONFIRMED Diagnosis + UNLINKED Patient + unattributed Age.
    # Only Doctor gets PROVISIONAL escalation; Diagnosis stays ALLOW; high flat entity_exposure
    # scalar on ExposureContext must NOT bleed when attribute_contexts is populated.
    evidence = EvidenceItem(
        document_id="DOC_MIXED_ATTR",
        source_record_id="healthcare-v2-row-000001",
        text="Name: Alex Rivera\nDoctor: Dr. Lee\nMedical Condition: Diabetes\nAge: 42",
        attributes={
            "Name": "Alex Rivera",
            "Doctor": "Dr. Lee",
            "Medical Condition": "Diabetes",
            "Age": "42",
        },
    )
    # Give Doctor a high entity_exposure and Diagnosis zero.
    ctx = ExposureContext(
        document_exposure=0.0,
        entity_exposure=0.95,  # Must be ignored when attribute_contexts is populated
        is_ambiguous_link=True,  # Per-attribute link_status takes precedence when populated
        attribute_contexts={
            "Name": AttributeExposureContext(
                occurrence_id="OCC_PAT",
                entity_id=None,
                entity_type="PATIENT",
                link_status=EntityLinkStatus.UNLINKED,
                entity_exposure=0.0,
            ),
            "Doctor": AttributeExposureContext(
                occurrence_id="OCC_DOC",
                entity_id="ENT_DOC_1",
                entity_type="DOCTOR",
                link_status=EntityLinkStatus.PROVISIONAL,
                entity_exposure=0.80,
            ),
            "Medical Condition": AttributeExposureContext(
                occurrence_id="OCC_DIAG",
                entity_id="ENT_DIAG_1",
                entity_type="DIAGNOSIS",
                link_status=EntityLinkStatus.CONFIRMED,
                entity_exposure=0.0,
                # Concept-level prior attribute must NOT trigger patient combination rules.
                previously_disclosed_attributes=frozenset(
                    {"Billing Amount", "Insurance Provider", "Room Number"}
                ),
            ),
        },
    )
    decision = prov_policy.evaluate_evidence(evidence, ctx)
    by_attr = {d.canonical_name: d for d in decision.attribute_decisions}

    assert by_attr["Medical Condition"].action == PrivacyAction.ALLOW
    assert "provisional_entity_link" not in by_attr["Medical Condition"].triggered_rules
    assert "ambiguous_entity_link" not in by_attr["Medical Condition"].triggered_rules
    assert by_attr["Doctor"].action == PrivacyAction.REDACT  # 0.80 * 0.85 = 0.68 >= 0.65
    assert "provisional_entity_link" in by_attr["Doctor"].triggered_rules
    assert by_attr["Name"].action == PrivacyAction.REDACT
    assert "unlinked_entity_mention" in by_attr["Name"].triggered_rules
    # Age omitted from attribute_contexts => treated as unattributed (0.0 entity exposure, base GENERALIZE).
    assert by_attr["Age"].action == PrivacyAction.GENERALIZE
    assert "unattributed_exposure_context" in by_attr["Age"].triggered_rules
    assert "combo:identity_financial_reconstruction" not in decision.triggered_rules

    # Empty attribute_contexts preserves legacy blanket is_ambiguous_link=True escalation.
    legacy_dec = prov_policy.evaluate_evidence(
        evidence,
        ExposureContext(document_exposure=0.0, entity_exposure=0.0, is_ambiguous_link=True),
    )
    legacy_by_attr = {d.canonical_name: d for d in legacy_dec.attribute_decisions}
    assert legacy_by_attr["Medical Condition"].action == PrivacyAction.GENERALIZE
    assert "ambiguous_entity_link" in legacy_by_attr["Medical Condition"].triggered_rules
