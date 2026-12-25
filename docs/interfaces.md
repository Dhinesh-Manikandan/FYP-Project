# Shared Interfaces

Update this file through a pull request whenever a module contract changes.
Keep shared types independent of any one embedding, LLM or graph provider.

## Member 1 data contract

The data/RAG branch implements `HealthcareRecord`, `HealthcareDocument` and
`DocumentChunk` in `src/multirag/data/`:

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
