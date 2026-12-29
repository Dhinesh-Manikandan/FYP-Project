# Privacy Policy, Evidence Controls & Response Screening (Member 2)

This package (`multirag.privacy`) implements **Stage 3 (Privacy Policy
Development)** along with reusable components for **Stage 8 (Evidence
Transformation)** and **Stage 10 (Final-Response Screening)**.

> **Important Privacy-Claim Boundary:**
> The cumulative exposure scores and thresholds in this module are
> **application-level heuristic controls** for policy gating and audit logging.
> They are **not** formal differential-privacy `(\u03b5, \u03b4)`-DP guarantees. Any
> formal DP claim would require a separately proved mechanism, sensitivity
> bound, and composition analysis.

## Verified Dataset Schema Summary

Checked locally against `data/raw/healthcare_dataset.csv`
([prasad22/healthcare-dataset](https://www.kaggle.com/datasets/prasad22/healthcare-dataset),
CC0, synthetic Faker data — **never committed to Git**):

- **Rows:** 55,500 (534 exact duplicate rows, 0 missing values)
- **Columns (15):** `Name`, `Age`, `Gender`, `Blood Type`,
  `Medical Condition`, `Date of Admission`, `Doctor`, `Hospital`,
  `Insurance Provider`, `Billing Amount`, `Room Number`, `Admission Type`,
  `Discharge Date`, `Medication`, `Test Results`
- **No persistent patient ID column.** `Name` has 49,992 case-sensitive unique
  strings and only 40,235 case-insensitive unique strings — confirming casing
  collisions and why `Name` must not be treated as a unique patient key.
- **High-uniqueness quasi-identifiers:** `Billing Amount` (50,000 unique
  floats, range `-2008.49` to `52764.28`, 108 negative adjustment entries),
  `Doctor` (40,341 unique), `Hospital` (39,876 unique).
- **Date format:** All 55,500 values in `Date of Admission` and
  `Discharge Date` use ISO `YYYY-MM-DD`.
- **Numeric ranges:** `Age` 13–89 (77 unique), `Room Number` 101–500 (400 unique).

## Sensitivity Tiers & Default Rules (`default_policy.json`)

| Attribute | Tier | Default Action | Generalization Strategy | Weight |
|---|---|---|---|---|
| `Name` | `CRITICAL` | `REDACT` | `pseudo_label` (`[PATIENT]` or salted hash) | 0.50 |
| `Medical Condition` | `HIGH` | `ALLOW`* | `label` | 0.30 |
| `Medication` | `HIGH` | `ALLOW`* | `label` | 0.28 |
| `Test Results` | `HIGH` | `ALLOW`* | `label` | 0.28 |
| `Room Number` | `HIGH` | `GENERALIZE` | `room_floor` (`Floor N`) | 0.28 |
| `Billing Amount` | `HIGH` | `GENERALIZE` | `billing_band` (`$20k-$30k`, `adjustment(<$0)`, ...) | 0.25 |
| `Blood Type` | `HIGH` | `GENERALIZE` | `blood_group` (`Group A/B/AB/O`) | 0.25 |
| `Date of Admission` | `HIGH` | `GENERALIZE` | `year_quarter` (`YYYY-Q#`) | 0.25 |
| `Discharge Date` | `HIGH` | `GENERALIZE` | `year_quarter` (`YYYY-Q#`) | 0.25 |
| `Hospital` | `MODERATE` | `GENERALIZE` | `hospital_label` (`[HEALTHCARE_FACILITY]`) | 0.20 |
| `Doctor` | `MODERATE` | `GENERALIZE` | `doctor_role` (`[ATTENDING_PHYSICIAN]`) | 0.18 |
| `Age` | `MODERATE` | `GENERALIZE` | `age_band` (`0-17`, `30-39`, `80+`) | 0.15 |
| `Insurance Provider` | `MODERATE` | `GENERALIZE` | `insurance_label` (`[INSURANCE_PROVIDER]`) | 0.15 |
| `Gender` | `LOW` | `ALLOW` | `label` | 0.08 |
| `Admission Type` | `LOW` | `ALLOW` | `label` | 0.08 |
| *(Unknown attribute)* | `HIGH` | `REDACT` | `label` (fail-closed) | 0.25 |

\*Clinical attributes are allowed at low exposure for healthcare QA utility,
and automatically escalate to `GENERALIZE` / `REDACT` / `ABSTAIN` under
elevated exposure, combination rules, or ambiguous entity linking.

## Cumulative Exposure Thresholds (Configurable)

| Parameter | Default | Meaning |
|---|---|---|
| `generalize_threshold` | `0.35` | Escalates non-`PUBLIC`/`LOW` attributes to at least `GENERALIZE`. |
| `redact_threshold` | `0.65` | Escalates non-`PUBLIC` attributes to at least `REDACT`. |
| `abstain_threshold` | `0.90` | Blocks the entire evidence item (`ABSTAIN`). |
| `min_sufficiency` | `0.30` | Abstains if post-transform evidence retains too little usable content. |
| `max_attributes_per_entity` | `8` | Escalates when cumulative attributes across turns/docs exceed limit. |
| `doc_exposure_weight` | `0.40` | Weight on document-level exposure score from Member 3. |
| `entity_exposure_weight` | `0.60` | Weight on entity-level exposure score from Member 3. |

## Fail-Closed Guarantees

1. `unknown_attribute_action` cannot be configured to `ALLOW` (`ValueError`).
2. Unknown/unmapped column names default to `REDACT` with explicit audit rule
   `unknown_attribute_fail_closed`.
3. Technical provenance keys (`TECHNICAL_METADATA_KEYS`: `document_id`,
   `chunk_id`, `chunk_index`, `source_record_id`, `source_file`, `source_row`,
   `dataset_version`, `patient_id`) are strictly separated from clinical
   attributes and never evaluated as clinical fields.
4. Missing/empty clinical `attributes` (including passing Member 1's
   provenance-only `HealthcareDocument.metadata` without `attributes`) fail
   closed to **`ABSTAIN`** with `is_audit_complete=False` and rule
   `missing_clinical_attributes_fail_closed`. Partially missing declared
   provenance attributes (`expected_attributes` / `missing_attributes` from
   `evidence_from_chunk()`) also fail closed to **`ABSTAIN`** with
   `is_audit_complete=False` and rule
   `incomplete_clinical_attributes_fail_closed`. *(This verifies declared
   provenance availability, not text-span extraction inside free text.)*
5. Entity link status handling (`EntityLinkStatus` mirror of
   `multirag.entities.schema.LinkStatus` — zero cross-package import).
   Precedence: `link_status` represents the primary/target entity status;
   `entity_link_statuses` represents individual entity IDs; neither field
   silently overrides the other. When multiple distinct or contradictory
   statuses coexist, both are preserved for audit and unsafe blanket
   escalation is avoided. Legacy `is_ambiguous_link=True` remains an
   independent compatibility mechanism:
   - `CONFIRMED`: normal evaluation with no link-status audit rule.
   - `PROVISIONAL`: emits `provisional_entity_link`; audit-only by default
     (`provisional_link_action=None`). Only `GENERALIZE`, `REDACT`, or
     `ABSTAIN` are valid escalation actions (`ALLOW` is rejected). Escalates
     `MODERATE`+ attributes only when `link_status=PROVISIONAL` and no
     conflicting/mixed statuses are present. Never treated as `CONFIRMED`.
   - `AMBIGUOUS`: emits `ambiguous_link_guard` (and `ambiguous_entity_link`
     with escalation only when evaluating a single attribute with
     non-mixed `link_status=AMBIGUOUS` or when legacy `is_ambiguous_link=True`
     is set). Because `EvidenceItem` does not map individual `entity_id`s to
     attribute names, mixed-status contexts and `evaluate_evidence()` without
     `is_ambiguous_link=True` do **not** blanket-escalate unrelated clinical
     attributes.
   - `UNLINKED`: emits `unlinked_entity_mention` (audit-only; no automatic
     escalation of unrelated attributes, no cross-record aggregation).
6. Post-transformation sufficiency below `min_sufficiency` triggers `ABSTAIN`.
7. `screen_response()` checks that no value protected by `REDACT`, `GENERALIZE`,
   or `ABSTAIN` is restored verbatim in draft LLM output, abstains on empty
   responses or leaked `ABSTAIN`-protected values, and reports only allowed
   attributes whose actual values appear in the final `screened_text`.

## Structured Disclosure Provenance (`DisclosureRecord`)

Every `PolicyDecision` and `ScreeningResult` carries an optional
`disclosure_records: Tuple[DisclosureRecord, ...]` tuple tracing each
evaluated attribute through `EvidenceItem → PolicyDecision → ScreeningResult`:

- Fields: `attribute` (canonical name), `source_record_id`, `document_id`,
  `chunk_id`, `entity_ids`, `applied_action`, `transformed_value`,
  `released_in_response`, and `value_was_missing`.
- **Policy approval vs. actual release & post-screening minimization:** On
  pre-screening `PolicyDecision.disclosure_records`, `released_in_response` is
  always `False` and `ALLOW` records temporarily retain their permitted value
  in `transformed_value` so `screen_response()` can detect actual disclosure.
  During `screen_response()`, `released_in_response` is computed first and
  becomes `True` **only** on approved responses when an `ALLOW` value or a
  concrete (non-placeholder) `GENERALIZE` value (such as `40-49`, `2023-Q2`,
  `$20k-$30k`) is detected in `screened_text`. In the returned
  `ScreeningResult.disclosure_records` (including early `ABSTAIN` paths),
  `transformed_value` is cleared to `None` for `ALLOW` records so raw clinical
  values do not survive post-screening, while concrete generalized values may
  remain because they are already coarsened. Bracketed placeholder tokens
  (e.g., `[HEALTHCARE_FACILITY]`, `[REDACTED_NAME]`), `REDACT`, `ABSTAIN`, and
  missing values always report `released_in_response=False`.
- **Overall `ABSTAIN` override:** On every `ABSTAIN` return path (missing or
  incomplete clinical attributes, exposure threshold, combination rule, or
  insufficient post-transform sufficiency), every `DisclosureRecord` uses
  `applied_action=PrivacyAction.ABSTAIN`, `transformed_value=None`, and
  `released_in_response=False`, even if an earlier per-attribute step selected
  `ALLOW` or `GENERALIZE`.
- **Conservative text-matching limitation:** Release detection uses literal
  case-insensitive matching against `screened_text`, not character-level
  citation spans. If two documents share the same transformed value and that
  value appears once in the response, both records may be marked
  `released_in_response=True`.
- **Entity ownership:** `entity_ids` reflects the originating evidence's
  `entity_ids` verbatim (`()` when unknown). Because `EvidenceItem` does not
  map individual `entity_id`s to attribute names, ownership is never guessed.
- **Backward compatibility & ledger guidance:** Flat `disclosed_attributes`
  remains `ALLOW`-only for existing callers. Future document and entity
  exposure ledgers should consume `ScreeningResult.disclosure_records`.

## Relationship to DP-MultiRAG Reference Repository

Reference: [Huangyaow/DP-MultiRAG](https://github.com/Huangyaow/DP-MultiRAG)
(MIT license). No code was copied verbatim.

| Concept | Source | Change in This Module |
|---|---|---|
| Risk-tiered evidence operators (identity / abstract / redact) | Adapted from `dp_multirag.evidence` | Mapped to explicit 4-way `PrivacyAction` (`ALLOW`, `GENERALIZE`, `REDACT`, `ABSTAIN`) and structured healthcare column rules. |
| Coarse type label tags (`[LABEL]`) | Adapted from `dp_multirag.evidence._abstract` | Added domain-specific generalizers (age band, billing bucket, year-quarter, floor, ABO blood group, optional pseudonym). |
| Post-transform sufficiency score (`[0, 1]`) | Adapted from `dp_multirag.evidence.sufficiency` | Simplified to token retention + mask penalty + exposure ratio without requiring DP budget ledger internals. |
| Gaussian noise on numeric tokens | *Not used as default* | Replaced by deterministic generalization buckets to avoid implying formal `(\u03b5, \u03b4)`-DP guarantees without proof. |
| Cross-entity combination rules, fail-closed unknown attributes, response screening | Newly developed | Added specifically for multi-turn cross-document entity privacy control. |

## Usage Example

```python
from multirag.privacy import (
    EvidenceItem,
    ExposureContext,
    load_policy,
    screen_response,
)

policy = load_policy()
evidence = EvidenceItem(
    document_id="DOC_001",
    text="Patient Example Person, age 42, admitted to Example Hospital with Diabetes.",
    metadata={
        "Name": "Example Person",
        "Age": 42,
        "Hospital": "Example Hospital",
        "Medical Condition": "Diabetes",
    },
    entity_ids=("ENT_001",),
)
context = ExposureContext(
    document_exposure=0.20,
    entity_exposure=0.25,
    previously_disclosed_attributes=frozenset({"Billing Amount"}),
)

decision = policy.evaluate_evidence(evidence, context)
print(decision.to_handoff_dict())

screened = screen_response(
    "The patient is Example Person and has Diabetes.",
    decisions=[decision],
    policy=policy,
)
print(screened.screened_text, screened.disclosed_attributes)
```

## Module Structure

- `models.py` — Enums, `TECHNICAL_METADATA_KEYS`, and dataclasses
  (`SensitivityTier`, `PrivacyAction`, `EntityLinkStatus`, `AttributeRule`,
  `CombinationRule`, `ExposureThresholds`, `ExposureContext`, `EvidenceItem`,
  `AttributeDecision`, `DisclosureRecord`, `PolicyDecision`,
  `ScreeningFinding`, `ScreeningResult`).
- `adapters.py` — Duck-typed helpers `evidence_from_document()` and
  `evidence_from_chunk()` mapping Member 1 documents/chunks into
  `EvidenceItem` while keeping clinical `attributes` separate from technical
  provenance `metadata`.
- `default_policy.json` — Configurable JSON policy covering all 15 dataset
  attributes, cumulative thresholds, and combination rules.
- `transformations.py` — Deterministic attribute generalizers, pseudonymizer,
  longest-first text scrubbing, and sufficiency scoring.
- `policy.py` — `PrivacyPolicy`, `load_policy()`, `policy_from_dict()`,
  attribute evaluation, and fail-closed evidence evaluation.
- `screening.py` — `screen_response()` for final pre-release verification,
  common PII regex checks, and text-verified `disclosed_attributes` reporting.
