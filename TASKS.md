# Team Task List and Integration Plan

Use the tasks below as branch-sized work packages. Start feature work only
after the scaffold is merged into `main`; create each feature branch from the
latest `main`. Update the README change log and the relevant task status in
each pull request.

## Shared working agreement

- Keep changes inside your assigned folders unless the team agrees otherwise.
- Agree on IDs and data contracts before implementing inter-module calls.
- Never commit the Kaggle CSV, processed patient-like rows, credentials,
  embeddings or vector-index artifacts.
- Tests must use small synthetic fixtures, not the whole dataset.
- A module is ready to merge when its documented interface, focused tests and
  setup/dependency changes are included and `py -m pytest` passes.
- Mark tasks `Todo`, `In progress` or `Done`; add a short note for blockers.

## Member 1 — Dataset preprocessing and RAG

**Branch:** `feature/member-1-data-rag`

1. [x] Download the Kaggle file locally and record the filename, exact header,
   dtypes, row count, missing-value summary and duplicate summary without
   including row samples in committed docs. **Done:** version 2 contains
   55,500 rows, 15 expected headers, no blank fields, 534 repeated full rows
   after trimming outer whitespace and no malformed-width rows.
2. [x] Determine whether there is a stable patient identifier. Do not assume
   `Name` uniquely identifies a patient; document collisions and limitations.
   **Done:** no patient-ID field exists; normalized names repeat. The loader
   leaves `patient_id` unset.
3. [x] Confirm shared `Document`/`Chunk` schemas with Member 3. Include
   `document_id`, `chunk_id`, source metadata and an optional `patient_id`
   only if source evidence supports it. **Done:** Member 1 and Member 3 now
   share `healthcare-v2-row-{row_number:06d}` and `patient_id=None`, verified
   via `build_entity_document_index(..., strict=True)`.
4. [x] Implement loading, validation, cleaning and record-to-document
   conversion; make schema expectations configurable rather than silently
   dropping unknown columns. **Done:** known required headers are validated,
   additional columns are preserved, and raw values are retained while
   document text trims surrounding whitespace.
5. [x] Finish verifying chunking, embeddings, FAISS indexing and baseline
   retrieval. **Done:** field-preserving chunks, attribute-to-chunk provenance
   (`chunk_record()` / `chunk_attributes.jsonl`), SentenceTransformer adapter,
   55,500-vector FAISS cosine index with persistence, BM25 and weighted
   reciprocal-rank hybrid baselines, and injected-generator RAG wrapper.
   Actual model encoding/indexing passed; a deterministic 25-row retrieval
   smoke evaluation is summarized in the README.
6. [x] Add tests for malformed headers, missing values, stable IDs, chunk
   metadata, attribute provenance and retrieval over a tiny synthetic fixture.
7. [x] Document local data placement, reproducible index creation and run
   commands in the README.

**Acceptance:** a new developer can load the locally supplied dataset after
checking its real schema, build an index and retrieve documents with stable
document/chunk IDs; no dataset or index files are tracked by Git.

## Member 2 — Privacy policy and evidence controls

**Branch:** `feature/sarveswar-member-2-evidence-contract` (follow-up to merged `feature/sarveswar-member-2-privacy-policy`)

1. [x] Agree on entity, attribute and evidence interfaces with Members 1 and 3. *(Finalized `EvidenceItem`, `TECHNICAL_METADATA_KEYS`, `evidence_from_document`/`evidence_from_chunk`, `PolicyDecision`, and `ScreeningResult` in `docs/interfaces.md` and `src/multirag/privacy/`.)*
2. [x] Define documented sensitivity categories and configurable thresholds. *(Done: `default_policy.json` verified against all 15 columns in local `healthcare_dataset.csv`.)*
3. [x] Implement policy decisions: `ALLOW`, `GENERALIZE`, `REDACT` and
   `ABSTAIN`, with explicit reasons suitable for audit logs. *(Done: deterministic, fail-closed engine in `policy.py`, including `missing_clinical_attributes_fail_closed`.)*
4. [x] Implement evidence transformation and final-response screening. *(Done: `transformations.py` and `screening.py`; `screen_response()` verifies disclosed attribute values appear in `screened_text`.)*
5. [x] Define where reference DP-MultiRAG transformation/accounting ideas
   are adapted and document assumptions; do not call a score “DP.” *(Done: documented in `src/multirag/privacy/README.md`.)*
6. [x] Add tests for each action, threshold boundaries, missing attributes and
   sensitive information not being restored after transformation. *(Done: `tests/test_privacy_policy.py` including real Member 1 document/chunk-to-policy integration tests.)*
7. [x] Document configuration and test/run commands in the README. *(Done: root `README.md` and `src/multirag/privacy/README.md`.)*

**Acceptance:** policy decisions are deterministic for a fixed policy/input,
configurable, auditable and covered by tests. A blocked or uncertain policy
decision must not silently become `ALLOW`.

## Member 3 — Entity extraction and privacy accounting

**Branch:** `feature/member-3-entity-accounting`

1. [x] Coordinate patient/document/entity ID contracts with Members 1 and 2.
2. [x] Assess whether the dataset supports record linkage; document that
   synthetic names are not automatically unique patient identifiers.
3. [x] Implement entity extraction and normalization behind a replaceable
   interface; record confidence and provenance for links.
4. [x] Implement document-level and entity-level ledgers with separate,
   inspectable accounting events.
5. [x] Track released attributes over turns and across documents for one
   linked entity; define configurable combination rules and thresholds.
6. [x] Build a knowledge graph only after entity and relation schemas are
   agreed; avoid inventing patient links.
7. [x] Add tests for duplicate/ambiguous names, unlinked entities, cumulative
   disclosure, ledger updates and reset/persistence behavior.
8. [x] Document accounting semantics and limitations in the README.
9. [x] Implement Member 1 ↔ Member 3 integration bridge (`RecordDocumentLink`,
   `DocumentChunkLink`, `ChunkAttributeLink`, `EntityDocumentIndex`,
   `build_entity_document_index()`, `require_attribute_match=True`).
10. [x] Implement persistent automatic backup
    (`data/artifacts/entities_backup/`) with rollback safety and synthetic
    tests.

**Acceptance:** the same confirmed entity referenced by multiple documents
shares entity exposure state; ambiguous/unlinked records are not silently
merged. Entity exposure is clearly described as an application-level score,
unless a separate formal privacy proof is supplied.

## Member 4 — Conversation history and integration

**Branch:** `feature/member-4-history-pipeline`

1. [ ] Agree on `ConversationTurn`, history and pipeline request/response
   contracts with all members.
2. [ ] Implement history storage and history-aware follow-up query rewriting,
   including pronoun resolution and bounded history handling.
3. [ ] Ensure only policy-approved releases enter the disclosed-answer
   history used for later turns.
4. [ ] Define the pipeline orchestration interface and connect the other
   modules only after their contracts are merged.
5. [ ] Add end-to-end tests for follow-up queries and cross-turn privacy
   decisions using deterministic fake module implementations.
6. [ ] Document pipeline run commands and required configuration in README.

**Acceptance:** a multi-turn test shows the rewritten query, retrieval input,
approved response and ledger update are connected in the documented order.

## Integration checklist (project coordinator)

- [x] Merge the scaffold to `main`.
- [x] Align and document Member 1 ↔ Member 3 IDs, `chunk_attributes.jsonl`,
      `EntityDocumentIndex`, and automatic backup contracts in `docs/`.
- [x] Agree and record Member 1–3 shared IDs/contracts in `docs/` (`TurnRequest`/`TurnResponse` remain proposed pending Member 4).
- [ ] Merge Member 1's schema and baseline retrieval.
- [ ] Merge Member 2's policy interface and Member 3's ledger interface;
      resolve their shared event/action types before integration.
- [ ] Merge Member 4's history and pipeline adapter.
- [ ] Run all unit and end-to-end tests from a clean environment.
- [ ] Verify raw data/indexes are absent from Git and README setup works.
- [ ] Record known limitations, attribution and privacy-claim boundaries.

## Suggested branch/PR cycle

```powershell
git switch main
git pull origin main
git switch -c feature/member-<number>-<short-scope>
# work only in the agreed module and its tests
py -m pip install -e ".[dev]"
py -m pytest
git add <your-files>
git commit -m "Add <module capability>"
git push -u origin feature/member-<number>-<short-scope>
```

Open a pull request to `main`, include what changed, test output and any
interface/dependency changes. After merge, update your local `main` before
starting the next task. Do not create a shared long-lived branch that combines
all four members' work.
