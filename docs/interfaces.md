# Shared Interfaces

Update this file through a pull request whenever a module contract changes.
Keep shared types independent of any one embedding, LLM or graph provider.

## Member 1 data contract

The data/RAG branch implements `HealthcareRecord`, `HealthcareDocument` and
`DocumentChunk` in `src/multirag/data/`:
- `source_record_id`: snapshot-bound identifier for one source CSV data row.
- `document_id`: stable identifier for one document produced by Member 1's
  document-processing/RAG pipeline. **Separate from `source_record_id`** — do
  not treat these two identifiers as interchangeable.
- `chunk_id`: stable identifier for one chunk, unique within the project.
- `RecordDocumentLink`: mapping contract connecting `source_record_id` (and
  optionally `source_attribute`) to `document_id`. Supports one-to-one,
  one-to-many (e.g., a row split into multiple documents by attribute),
  many-to-one (multiple rows merged into one document), and many-to-many
  relationships without modifying extraction records.
- `patient_id`: **optional and currently unset (`None`)**. The inspected
  `prasad22/healthcare-dataset` v2 CSV contains 15 columns and **no `Subject ID`
  or reliable patient identifier**. Patient names must not be treated as unique
  patient IDs. Populate `patient_id` only if a reliable identifier becomes
  available.
- `entity_id`: deterministic canonical identifier (`ENT_<TYPE>_<HASH16>`) for
  `CONFIRMED` and `PROVISIONAL` entities only. Nullable (`None`) for `PATIENT`
  occurrences and unlinked/ambiguous mentions.
- Do not use a display name as a unique identifier by default.

## Initial handoff shapes

Conceptual contracts for cross-member integration:

```text
HealthcareRecord:
  source_record_id: str
  source_file: str
  source_row: int
  dataset_version: str
  fields: Mapping[str, str]
  patient_id: str | None

HealthcareDocument:
  document_id: str
  text: str
  metadata:
    source_record_id: str
    source_file: str
    source_row: int
    dataset_version: str
    patient_id: str | None

DocumentChunk:
  chunk_id: str
  document_id: str
  text: str
  metadata:
    source_record_id: str
    source_file: str
    source_row: int
    dataset_version: str
    patient_id: str | None
    document_id: str
    chunk_index: int
    chunk_id: str
```

### Identifier formats

Dataset version 2 uses the 1-based CSV data-row position:

```text
source_record_id = healthcare-v2-row-{row_number:06d}
document_id      = doc-{source_record_id}
chunk_id         = {document_id}-chunk-{chunk_index:04d}
```

Example:

```text
source_record_id = healthcare-v2-row-000001
document_id      = doc-healthcare-v2-row-000001
chunk_id         = doc-healthcare-v2-row-000001-chunk-0001
```

This is deterministic for a fixed source version and row order; it is not a
source-provided patient ID and changes if the source rows are reordered or
version changes. The Kaggle CSV has no patient-ID column, so `patient_id`
remains `None` (blank in CSV manifests). Do not infer it from `Name`.

`py -m multirag.data.build` writes local outputs under `data/processed/`:

- `document_manifest.csv`: `source_record_id` to `document_id` and source
  metadata. Columns: `source_record_id`, `document_id`, `dataset_version`,
  `source_file`, `source_row`, `patient_id`.
- `chunk_manifest.csv`: chunk/document/source ID mapping and chunk metadata.
  Columns: `chunk_id`, `document_id`, `source_record_id`, `dataset_version`,
  `source_file`, `source_row`, `patient_id`, `chunk_index`.
- `document_chunks.jsonl`: chunk text and the corresponding metadata, one
  chunk per line.
- `chunk_attributes.jsonl`: attribute-to-chunk provenance mapping (IDs and
  source column names only; no cell values or patient text), one chunk per
  line:
  ```json
  {
    "chunk_id": "doc-healthcare-v2-row-000001-chunk-0001",
    "document_id": "doc-healthcare-v2-row-000001",
    "source_record_id": "healthcare-v2-row-000001",
    "source_attributes": ["Name", "Medical Condition"]
  }
  ```
- With `--build-index`: `healthcare.faiss` and its matching JSON metadata.

#### Attribute-to-chunk resolution

- `chunk_attributes.jsonl` joins directly to `chunk_manifest.csv` on
  `chunk_id`, `document_id`, and `source_record_id`. It preserves the original
  CSV column order and deduplicates attribute names within each chunk.
- `EntityDocumentIndex` (`multirag.entities.document_links`) accepts optional
  `chunk_attribute_links` (or `chunk_attributes_path` in
  `build_entity_document_index()`). When loaded, `chunks_for_occurrence()`
  filters mapped document chunks to those tagged with the occurrence's
  `(source_record_id, source_attribute)`, ordered by `chunk_index`.
- **Backward compatibility:** When no attribute mapping is loaded,
  `chunks_for_occurrence()` preserves Phase 6.2 fallback behavior by returning
  all ordered chunks belonging to the occurrence's mapped document(s). Pass
  `require_attribute_match=True` to raise `ValueError` instead of falling back.
- **Provenance limitation:** `chunk_attributes.jsonl` records which source CSV
  column(s) contributed text to a chunk (including continuation chunks when a
  long attribute is split). It does **not** track character-level semantic
  entity spans within free text.

Generated data outputs remain Git-ignored. Do not commit or share the full
chunk text or raw manifest if it contains patient-like data; the ID format
and aggregate counts are safe to communicate for integration.

## Other module handoff shapes

`RecordDocumentLink`, `EntityOccurrence`, and `CanonicalEntity` (along with
`DocumentChunkLink`, `ChunkAttributeLink`, and `EntityDocumentIndex` below) are
implemented. `PolicyDecision`, `TurnRequest`, and `TurnResponse` remain
proposed contracts and must be aligned with the owning branches before
integration:

```text
RecordDocumentLink:
  source_record_id: str
  document_id: str
  source_attribute: str | None   # None = entire row; column name = attribute-scoped split

EntityOccurrence:
  occurrence_id: str
  entity_id: str | None          # None for PATIENT / UNLINKED / AMBIGUOUS
  entity_type: PATIENT | DOCTOR | HOSPITAL | DIAGNOSIS | MEDICATION | INSURANCE_PROVIDER
  original_value: str
  normalized_value: str
  source_record_id: str
  source_attribute: str
  link_status: CONFIRMED | PROVISIONAL | AMBIGUOUS | UNLINKED
  link_method: EXACT_CONTROLLED_VOCAB | EXACT_NORMALIZED | NONE
  link_confidence: float | None  # 1.0 for CONFIRMED; None otherwise

CanonicalEntity:
  entity_id: str
  entity_type: DOCTOR | HOSPITAL | DIAGNOSIS | MEDICATION | INSURANCE_PROVIDER
  canonical_value: str
  observed_values: tuple[str, ...]
  occurrence_count: int
  source_record_count: int
  link_status: CONFIRMED | PROVISIONAL
  link_method: EXACT_CONTROLLED_VOCAB | EXACT_NORMALIZED
  link_confidence: float | None  # 1.0 for CONFIRMED; None for PROVISIONAL

RecordDocumentLink:
  source_record_id: str
  document_id: str
  source_attribute: str | None   # None = entire row; column name = attribute-scoped split

EntityOccurrence:
  occurrence_id: str
  entity_id: str | None          # None for PATIENT / UNLINKED / AMBIGUOUS
  entity_type: PATIENT | DOCTOR | HOSPITAL | DIAGNOSIS | MEDICATION | INSURANCE_PROVIDER
  original_value: str
  normalized_value: str
  source_record_id: str
  source_attribute: str
  link_status: CONFIRMED | PROVISIONAL | AMBIGUOUS | UNLINKED
  link_method: EXACT_CONTROLLED_VOCAB | EXACT_NORMALIZED | NONE
  link_confidence: float | None  # 1.0 for CONFIRMED; None otherwise

CanonicalEntity:
  entity_id: str
  entity_type: DOCTOR | HOSPITAL | DIAGNOSIS | MEDICATION | INSURANCE_PROVIDER
  canonical_value: str
  observed_values: tuple[str, ...]
  occurrence_count: int
  source_record_count: int
  link_status: CONFIRMED | PROVISIONAL
  link_method: EXACT_CONTROLLED_VOCAB | EXACT_NORMALIZED
  link_confidence: float | None  # 1.0 for CONFIRMED; None for PROVISIONAL

EvidenceItem:
  document_id: str
  text: str
  metadata: Mapping[str, Any]            # Technical provenance only (TECHNICAL_METADATA_KEYS)
  source_record_id: str | None
  patient_id: str | None
  entity_ids: tuple[str, ...]
  chunk_id: str | None
  attributes: Mapping[str, Any] | None   # Clinical/source attributes (required for release)

PolicyDecision:
  action: ALLOW | GENERALIZE | REDACT | ABSTAIN
  released_text: str
  reason: str
  document_id: str
  chunk_id: str | None
  source_record_id: str | None
  entity_ids: tuple[str, ...]
  exposure_score: float
  sufficiency_score: float
  disclosed_attributes: tuple[str, ...]
  protected_values: tuple[tuple[str, str, str], ...]
  is_audit_complete: bool

ScreeningResult:
  approved: bool
  action: ALLOW | GENERALIZE | REDACT | ABSTAIN
  original_text: str
  screened_text: str
  reason: str
  findings: tuple[ScreeningFinding, ...]
  disclosed_attributes: tuple[str, ...]  # Only allowed attributes present in screened_text
  abstained: bool

TurnRequest:
  query: str
  conversation_id: str

TurnResponse:
  answer: str
  action: str
  document_ids: list[str]
  entity_ids: list[str]
```

### Privacy evidence & fail-closed constraints

- **Clinical attributes vs technical metadata:** `TECHNICAL_METADATA_KEYS`
  (`document_id`, `chunk_id`, `chunk_index`, `source_record_id`, `source_file`,
  `source_row`, `dataset_version`, `patient_id`) are strictly excluded from
  clinical policy evaluation.
- **Adapter helpers:** `multirag.privacy.evidence_from_document()` and
  `evidence_from_chunk()` map Member 1's `HealthcareDocument` /
  `AttributedDocumentChunk` objects without coupling `multirag.privacy` to
  `multirag.data`.
- **Fail-closed on missing attributes:** If `EvidenceItem.resolved_attributes()`
  is empty (e.g., provenance-only metadata was passed without clinical
  `attributes`), `PrivacyPolicy.evaluate_evidence()` returns `ABSTAIN` with
  `is_audit_complete=False` and rule
  `missing_clinical_attributes_fail_closed`.
- **Disclosed-attribute ledger accuracy:** `screen_response()` only includes
  an attribute in `ScreeningResult.disclosed_attributes` if its allowed value
  actually appears in the final `screened_text`.

### Integration constraints

- **Patient identity limitation:** `PATIENT` occurrences always have
  `entity_id = None`, `link_method = NONE`, and `link_confidence = None`
  (`UNLINKED` if the normalized name occurs in one record, `AMBIGUOUS` if it
  appears in multiple records). **No `PATIENT` canonical entities are
  generated.**
- **Provisional vs. confirmed links:** Downstream policy, ledger, and graph
  modules must inspect `link_status`. `CONFIRMED` applies only to exact matches
  in configured controlled vocabularies (`DIAGNOSIS`, `MEDICATION`,
  `INSURANCE_PROVIDER`). `DOCTOR`, `HOSPITAL`, and out-of-vocabulary values
  carry `PROVISIONAL` (exact normalized match only — not a verified real-world
  identity).
- **Source ID alignment:** Member 3 generates the exact same
  `source_record_id` format as Member 1
  (`healthcare-v{dataset_version}-row-{row_number:06d}`), while keeping
  `document_id` and `chunk_id` out of `SourceRecord` and `EntityOccurrence`.
- **Integration bridge (`multirag.entities.document_links`):**
  - `DocumentChunkLink`: `document_id`, `chunk_id`, `chunk_index` (1-based
    contiguous), optional `source_record_id` (required for N:1 multi-record
    documents).
  - `ChunkAttributeLink`: `chunk_id`, `document_id`, `source_record_id`,
    `source_attributes: tuple[str, ...]` (ordered, deduplicated column names).
  - `EntityDocumentIndex`: constructed directly or via
    `build_entity_document_index(document_manifest_path, chunk_manifest_path, *, chunk_attributes_path=None, attribute_aliases=None, expected_source_record_ids=None, strict=False, encoding="utf-8-sig")`.
    Exposes `has_attribute_mapping`, `documents_for_record()`,
    `documents_for_occurrence()`, `chunks_for_document()`,
    `chunks_for_attribute()`, `chunks_for_occurrence(*, require_attribute_match=False)`,
    `attributes_for_chunk()`, `source_records_for_document()`, and
    `source_record_for_chunk()`.
  - `strict=True` requires `expected_source_record_ids` (exact set match
    against manifests) and, when `chunk_attributes_path` is provided, complete
    `chunk_id` coverage in `chunk_attributes.jsonl`.
  - **`PATIENT` occurrences (`entity_id=None`):** Resolve via
    `(source_record_id, source_attribute)` just like linked occurrences:
    ```python
    from multirag.entities import JsonlEntityStore, build_entity_document_index

    store = JsonlEntityStore("data/intermediate/entities")
    index = build_entity_document_index(
        "data/processed/document_manifest.csv",
        "data/processed/chunk_manifest.csv",
        chunk_attributes_path="data/processed/chunk_attributes.jsonl",
        expected_source_record_ids=(r.source_record_id for r in store.load_records()),
        strict=True,
    )
    pat_occ = next(o for o in store.load_occurrences() if o.entity_type.value == "PATIENT")
    # pat_occ.entity_id is None; resolves via (source_record_id, source_attribute)
    doc_ids = index.documents_for_occurrence(pat_occ)
    chunk_ids = index.chunks_for_occurrence(pat_occ, require_attribute_match=True)
    ```
- **Persistent automatic backup:**
  ```text
  data/intermediate/
  ├── entities/                      # Current active generation (5 files)
  ├── entities_backup/               # Immediately previous valid generation (auto-managed)

  ```
  Running the existing export command automatically rotates `entities_backup/`
  as a sibling directory of `entities/` (default:
  `<output_dir.parent>/<output_dir.name>_backup`):
  ```powershell
  python -m multirag.entities.cli export `
    --input data/raw/healthcare_dataset.csv `
    --output data/intermediate/entities/
  ```
  The first valid generation creates no backup. Each subsequent successful
  export validates the existing 5-file active generation, stages a copy into a
  sibling temp directory, promotes the new active generation, and rotates
  `entities_backup/` so only one previous generation is retained. Staging,
  promotion, or rotation failures roll back/preserve both `entities/` and
  `entities_backup/` (preserving recovery artifacts if rollback itself fails).
  `entities_backup_pre_phase5/` is historical and is never modified by
  automatic backup.
- **Entity persistence consumption:** Current entity outputs are persisted
  locally as UTF-8 JSONL files under `data/intermediate/entities/`
  (`source_records.jsonl`, `entity_occurrences.jsonl`,
  `canonical_entities.jsonl`, `skipped_fields.jsonl`, `manifest.json`) and
  ignored by Git. Downstream modules can consume those files directly or via
  `multirag.entities.JsonlEntityStore` without depending on a specific database
  engine.

Detailed schema, normalization, linking, and storage documentation is
maintained in [entity-schema.md](entity-schema.md).

Members should add validated fields and Python types when implementing their
branch. Do not freeze field semantics until the dataset and downstream
requirements are checked.
