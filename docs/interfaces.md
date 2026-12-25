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
  metadata.
- `chunk_manifest.csv`: chunk/document/source ID mapping and chunk metadata.
- `document_chunks.jsonl`: chunk text and the corresponding metadata, one
  chunk per line.
- With `--build-index`: `healthcare.faiss` and its matching JSON metadata.

Generated data outputs remain Git-ignored. Do not commit or share the full
chunk text or raw manifest if it contains patient-like data; the ID format
and aggregate counts are safe to communicate for integration.

## Other module handoff shapes

These are proposed contracts and must be aligned with the owning branches
before integration:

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

PolicyDecision:
  action: ALLOW | GENERALIZE | REDACT | ABSTAIN
  released_text: str
  reason: str

TurnRequest:
  query: str
  conversation_id: str

TurnResponse:
  answer: str
  action: str
  document_ids: list[str]
  entity_ids: list[str]
```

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
