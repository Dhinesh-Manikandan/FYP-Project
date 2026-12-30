# Cross-Entity-Aware Multi-RAG

Final-year project exploring cumulative privacy protection in multi-turn
healthcare retrieval-augmented generation (RAG). This repository is our
independent implementation; DP-MultiRAG is a research reference, not a code
base to copy over.

## Project goals

Build a modular RAG system that tracks information disclosure across both
documents and linked entities (for example, multiple records associated with
the same patient). The system will combine:

1. Healthcare data preprocessing and baseline retrieval.
2. Configurable privacy policies and evidence transformations.
3. Entity extraction/linking, a document ledger and an entity ledger.
4. Conversation history and history-aware query processing.
5. A coordinated pipeline and evaluation tests.

The cross-entity exposure score is an application-level control. It is not, by
itself, a differential-privacy guarantee. Any formal privacy claim must be
supported by a verified mechanism, assumptions and composition analysis.

## Dataset

Dataset: [Healthcare Dataset on Kaggle](https://www.kaggle.com/datasets/prasad22/healthcare-dataset)

The Kaggle page describes the data as synthetic and generated using Faker.
We downloaded version 2 (`healthcare_dataset.csv`) and profiled the actual
file locally. It contains 55,500 rows and these 15 headers:

```text
Name, Age, Gender, Blood Type, Medical Condition, Date of Admission, Doctor,
Hospital, Insurance Provider, Billing Amount, Room Number, Admission Type,
Discharge Date, Medication, Test Results
```

The profile found no blank rows or missing cells, 534 repeated full rows
(after trimming outer whitespace), and no rows with a different number of
fields. `Age` and `Room Number` parse as integers, `Billing Amount` as a
decimal, both date fields parse as dates, and the remaining values are text.
Treat `Room Number` as a categorical identifier, not a numeric measurement.
The profile reports aggregate counts only; it does not print patient-like
values.
The team has inspected the downloaded Kaggle v2
file (`healthcare_dataset.csv`, 55,500 rows × 15 columns, 0 missing values,
534 exact duplicate pairs, and no `Subject ID` column). Note that the FYP
report (`Reports/FYP Report.pdf`, Table 5.3) describes 16 attributes including
`Subject ID`; the actual CSV contains 15 columns and no persistent patient key.
Do not fabricate a `Subject ID` or treat `Name` as a unique patient identifier.
Entity linking must account for the fact that the dataset does not provide a
reliable persistent patient key.

The file has no patient-ID column. `Name` has 40,235 distinct
case/whitespace-normalized values across 55,500 rows, so names repeat. This
does not prove that repeated names belong to the same person. The loader
therefore creates a deterministic source-record/document ID and leaves
`patient_id` unset; entity linking requires a separately documented method.
Repeated rows are preserved rather than silently removed.

Keep the downloaded archive and extracted CSV under `data/raw/`. Raw and
processed data are ignored by Git; do not commit them. Run the aggregate
profile without displaying row values:

```powershell
py -m multirag.data.profile data\raw\healthcare_dataset.csv
```

The Kaggle page identifies the dataset license as CC0, but preserve dataset
attribution in project documentation.

## Repository structure

```text
FYP-Project/
├── data/
│   ├── raw/                             # Local input data; ignored by Git
│   ├── processed/                       # Generated Member 1 outputs; ignored by Git
│   └── artifacts/                       # Generated Member 3 outputs; ignored by Git
│       ├── entities/                    # Current active generation (5 files)
│       ├── entities_backup/             # Immediately previous valid generation (auto-managed)
│       ├── knowledge_graph/             # Persisted Knowledge Graph (3 files)
│       ├── document_ledger/             # Runtime Document Privacy Ledger (created on write)
│       └── entity_ledger/               # Runtime Entity Privacy Ledger (created on write)
├── docs/                    # Shared contracts (interfaces.md, entity-schema.md, rag-integration-guide.md)
├── src/multirag/
│   ├── accounting/          # Member 3: modular ledgers & Knowledge Graph
│   │   ├── document_ledger/ # Document-Level Privacy Ledger
│   │   ├── entity_ledger/   # Entity-Level Privacy Ledger & attribution resolver
│   │   └── graph/           # Persisted provenance Knowledge Graph
│   ├── conversation/        # History and query rewriting (Member 4; stub)
│   ├── data/                # Dataset loading and document construction (Member 1)
│   ├── entities/            # Extraction, normalization, linking, JSONL store (Member 3)
│   ├── generation/          # LLM integration and generation controls (stub)
│   ├── pipeline/            # Shared end-to-end orchestration (Member 4/integration; stub)
│   ├── privacy/             # Policy, transformations and response screening (Member 2)
│   └── retrieval/           # Baseline and exposure-aware retrieval (Member 1)
├── tests/
├── TASKS.md
├── pyproject.toml
└── README.md
```

Subpackages establish ownership boundaries. Member 1's initial data/RAG layer
is implemented in `multirag.data` and `multirag.retrieval`: it validates the
observed headers, streams records, preserves extra columns, creates stable
record/document/chunk IDs, and provides BM25, FAISS cosine search and a
generator-injected baseline RAG wrapper.

## Data Preparation and Artifact Generation

All commands run from the repository root (`FYP-Project/`) using Python 3.10+
and the project virtual environment. No absolute developer-specific paths are
required.

### 1. Final data directory structure

```text
data/
├── raw/
│   └── healthcare_dataset.csv           # Local Kaggle v2 input (Git-ignored)
├── processed/
│   ├── document_manifest.csv            # source_record_id -> document_id mapping
│   ├── chunk_manifest.csv               # chunk/document/source IDs & chunk_index
│   ├── document_chunks.jsonl            # Chunk prose & metadata
│   └── chunk_attributes.jsonl           # Column-level attribute-to-chunk provenance
└── artifacts/
    ├── entities/                        # Active entity generation (5 files)
    │   ├── source_records.jsonl
    │   ├── entity_occurrences.jsonl
    │   ├── canonical_entities.jsonl
    │   ├── skipped_fields.jsonl
    │   └── manifest.json
    ├── entities_backup/                 # Previous valid entity generation (auto-rotated)
    ├── knowledge_graph/                 # Persisted Knowledge Graph (3 files)
    │   ├── graph_nodes.jsonl
    │   ├── graph_edges.jsonl
    │   └── manifest.json
    ├── document_ledger/                 # Runtime Document Privacy Ledger (future RAG)
    │   ├── document_exposure_events.jsonl
    │   ├── document_exposure_state.jsonl
    │   └── manifest.json
    └── entity_ledger/                   # Runtime Entity Privacy Ledger (future RAG)
        ├── entity_exposure_events.jsonl
        ├── entity_exposure_state.jsonl
        └── manifest.json
```

### 2. Output locations

| Component | Default Output Path | Creator / Trigger |
|---|---|---|
| Document & chunk outputs | `data/processed/` | `python -m multirag.data.build` |
| Entity extraction & linking | `data/artifacts/entities/` | `python -m multirag.entities.cli export` |
| Previous entity backup | `data/artifacts/entities_backup/` | Auto-rotated by `cli export` (2nd+ run) |
| Knowledge Graph | `data/artifacts/knowledge_graph/` | `python -m multirag.accounting.graph.graph_builder` |
| Document Privacy Ledger | `data/artifacts/document_ledger/` | `JsonlDocumentLedgerStore()` (runtime, on write) |
| Entity Privacy Ledger | `data/artifacts/entity_ledger/` | `JsonlEntityLedgerStore()` (runtime, on write) |

### 3. Environment setup and dataset acquisition

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

For dense FAISS/Sentence Transformers retrieval (optional during dataset
preparation), install `python -m pip install -e ".[dev,embeddings]"`.

**Dataset acquisition (`prasad22/healthcare-dataset`, version 2):**

- **Source:** [Healthcare Dataset on Kaggle](https://www.kaggle.com/datasets/prasad22/healthcare-dataset) (synthetic data generated using Faker).
- **Expected local file and path:** `data/raw/healthcare_dataset.csv` (Git-ignored; do not commit raw data).
- **How to obtain (automatic):** After installing project dependencies (`python -m pip install -e ".[dev]"`), run:
  ```powershell
  python -m multirag download-dataset
  ```
  This uses `kagglehub` to download the public dataset without configuring Kaggle API credentials (provided public access remains available) and copies `healthcare_dataset.csv` into `data/raw/healthcare_dataset.csv`. If a valid non-empty CSV already exists there, the command skips downloading without overwriting it. Continue with the generation commands in Step 4 below.
- **How to obtain (manual fallback):** Open the Kaggle dataset page, sign in with a Kaggle account, download the dataset archive (version 2), and extract `healthcare_dataset.csv` into `data/raw/`.
- **License and usage:** The Kaggle page lists the license as **CC0**. Retain dataset attribution in project documentation and reports, and do not treat `Name` as a unique patient identifier.

### 4. Exact generation commands (in execution order)

All output directories are created automatically by their commands/stores.

```powershell
# Step 1: Aggregate dataset profile (optional; prints counts only)
python -m multirag.data.profile data\raw\healthcare_dataset.csv

# Step 2: Generate processed documents, chunks, manifests, and attribute provenance
# (Inputs: --input data/raw/healthcare_dataset.csv; Outputs: data/processed/)
# Add --build-index only when sentence-transformers and numpy/faiss are installed.
python -m multirag.data.build

# Step 3: Extract, normalize, link, and persist entity artifacts
# (Inputs: --input data/raw/healthcare_dataset.csv; Outputs: data/artifacts/entities/)
# On 2nd+ runs, rotates previous valid generation to data/artifacts/entities_backup/.
python -m multirag.entities.cli export `
  --input data/raw/healthcare_dataset.csv `
  --output data/artifacts/entities/

# Step 4: Build and persist the Knowledge Graph explicitly (one-time build)
# (Inputs: data/artifacts/entities/ + data/processed/; Outputs: data/artifacts/knowledge_graph/)
python -m multirag.accounting.graph.graph_builder
```

Actual verified CLI flags:
- `multirag.data.build`: `--input`, `--output-dir`, `--chunk-size`, `--embedding-batch-size`, `--build-index`, `--model` (dataset version defaults to `"2"` internally).
- `multirag.entities.cli export`: `--input` (required), `--output`, `--encoding`, `--dataset-version`, `--no-diagnostics`.
- `multirag.accounting.graph.graph_builder`: `--entities-dir`, `--document-manifest`, `--chunk-manifest`, `--chunk-attributes`, `--output-dir`, `--dataset-version`.

### 5. Artifact validation

Verify snapshot parity across processed manifests and entity artifacts, then
confirm the persisted Knowledge Graph loads cleanly without rebuilding:

```powershell
python -c "
from multirag.entities import JsonlEntityStore, build_entity_document_index
from multirag.accounting.graph import load_knowledge_graph

ent = JsonlEntityStore('data/artifacts/entities')
idx = build_entity_document_index(
    'data/processed/document_manifest.csv',
    'data/processed/chunk_manifest.csv',
    chunk_attributes_path='data/processed/chunk_attributes.jsonl',
    expected_source_record_ids=(r.source_record_id for r in ent.load_records()),
    strict=True,
)
kg = load_knowledge_graph(
    'data/artifacts/knowledge_graph',
    expected_dataset_version='2',
    expected_source_entity_generated_at=ent.load_manifest().generated_at,
)
print('records:', len(idx.source_record_ids), 'nodes:', kg.node_count, 'edges:', kg.edge_count)
"
```

### 6. Dataset refresh and regeneration

When replacing `data/raw/healthcare_dataset.csv` with a new snapshot:
1. Re-run Steps 1–4 in order so processed manifests, entity outputs, and the Knowledge Graph stay aligned on the same `source_record_id` snapshot (use matching `--dataset-version` where applicable).
2. `multirag.data.build` overwrites the 4 files in `data/processed/`.
3. `multirag.entities.cli export` atomically promotes the new generation into `data/artifacts/entities/` and automatically rotates the previous valid generation into `data/artifacts/entities_backup/`.
4. `multirag.accounting.graph.graph_builder` atomically replaces `data/artifacts/knowledge_graph/` (and rolls back on mid-replacement failure).
5. **Do not** mix artifacts from different dataset versions or snapshots; the graph builder and `EntityDocumentIndex(strict=True)` reject mismatched record IDs.

### 7. Document and Entity Ledger runtime initialization

The ledgers are **not** populated during dataset preparation (no fake events
are generated). During future RAG execution, initialize them with their
defaults (`data/artifacts/document_ledger/` and `data/artifacts/entity_ledger/`):

```python
from multirag.accounting import (
    DocumentPrivacyLedger,
    EntityPrivacyLedger,
    JsonlDocumentLedgerStore,
    JsonlEntityAttributionResolver,
    JsonlEntityLedgerStore,
)

doc_store = JsonlDocumentLedgerStore()  # defaults to data/artifacts/document_ledger
doc_ledger = DocumentPrivacyLedger(doc_store)

ent_resolver = JsonlEntityAttributionResolver(
    "data/artifacts/entities",
    dataset_version="2",
)
ent_store = JsonlEntityLedgerStore()    # defaults to data/artifacts/entity_ledger
ent_ledger = EntityPrivacyLedger(ent_store, ent_resolver)
```

Directories and JSONL files are created automatically on the first event write;
`load_manifest()` returns an empty manifest before initialization.

### 8. Troubleshooting

- **`numpy` missing / `test_retrieval.py` or `test_package_structure.py` fails:** Run `python -m pip install -e ".[dev]"` in an environment with wheel/network access, or run non-NumPy tests with `python -m pytest tests --ignore=tests/test_retrieval.py --ignore=tests/test_package_structure.py`.
- **`Missing persisted graph artifact`:** Run Step 4 (`python -m multirag.accounting.graph.graph_builder`). `load_knowledge_graph()` intentionally never rebuilds silently.
- **`Incompatible source snapshots` / `dataset_version mismatch`:** Re-run Steps 2–4 together against the same CSV snapshot.
- **`RuntimeWarning` from `runpy` on `graph_builder`:** Harmless warning caused by `graph/__init__.py` importing `graph_builder` before `-m` execution.
- **Corrupted ledger state/manifest:** Call `rebuild_states()` to regenerate derived snapshots from `document_exposure_events.jsonl` or `entity_exposure_events.jsonl`.

## Setup, run and check

Python 3.10 or newer is required.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -e ".[dev]"
py -m pytest
```

If `py` is unavailable on Windows, substitute `python` (for example `python -m pytest`).

The privacy policy module (`src/multirag/privacy/`) uses only the Python standard library and ships with a default JSON configuration (`src/multirag/privacy/default_policy.json`). See [src/multirag/privacy/README.md](src/multirag/privacy/README.md) for sensitivity tiers, cumulative exposure thresholds, fail-closed guarantees, and DP-MultiRAG attribution.

To run only the privacy policy test suite:

```powershell
python -m pytest tests/test_privacy_policy.py
```

The scaffold test checks that the package boundaries import. Once feature
modules are added, each member must add focused tests and update this README
with changed commands or dependencies. No LLM credentials, external service,
or downloaded dataset is needed to run the scaffold or privacy policy tests.
The base install includes the FAISS CPU index. To use the default
Sentence Transformers encoder, install its optional dependency:

```powershell
py -m pip install -e ".[dev,embeddings]"
```

The first encoder construction downloads
`sentence-transformers/all-MiniLM-L6-v2` unless it is already cached. Tests
cover package imports, schema validation, aggregate profiling, document and
chunk IDs, BM25 ranking, FAISS search/persistence and baseline retrieval.
They use a deterministic fake encoder and require neither model downloads nor
LLM credentials. Update this README when commands, dependencies or interfaces
change.

To profile a local dataset and stream it into record documents:

```powershell
py -m multirag.data.profile data\raw\healthcare_dataset.csv
```

Build the document mapping, chunk metadata and local FAISS cosine index:

```powershell
py -m multirag.data.build --build-index
```

This writes `document_manifest.csv` (the complete
`source_record_id -> document_id` mapping), `chunk_manifest.csv`,
`document_chunks.jsonl`, `chunk_attributes.jsonl` (column-level
attribute-to-chunk provenance mapping; IDs and column names only, no cell
values), `healthcare.faiss` and `healthcare.faiss.json` under
`data/processed/`. All are Git-ignored. The JSONL and FAISS metadata include
the full synthetic record text; do not commit them. (When `--build-index` is
omitted, only the four manifest/JSONL files are written.)

```python
from multirag.data.dataset import iter_records
from multirag.data.documents import chunk_document, records_to_documents
from multirag.retrieval.embeddings import SentenceTransformerEmbedder
from multirag.retrieval.faiss_index import FaissVectorIndex

index = FaissVectorIndex.load(
    r"data\processed\healthcare.faiss",
    encoder=SentenceTransformerEmbedder(),
)
matches = index.search("What medication was prescribed?", top_k=5)
```

`BM25Retriever` is available as a dependency-light lexical baseline.
`HybridRetriever` combines lexical and FAISS rankings using reciprocal-rank
fusion. `BaselineRAG` accepts any retriever and an injected answer-generation
callback; privacy policy and response screening are not yet wired into this
baseline.

### Initial retrieval smoke evaluation

On 25 deterministic rows from the downloaded dataset, queries were generated
from each row's age, medical condition, medication, admission type and blood
type. The expected result was that exact source document. Recall was:

| Retriever | Recall@5 | Recall@20 |
|---|---:|---:|
| BM25 | 0.80 | 1.00 |
| FAISS cosine (`all-MiniLM-L6-v2`) | 0.00 | 0.04 |
| Weighted hybrid (BM25 weight 1.5, dense weight 1.0) | 0.80 | 1.00 |

This is a small same-dataset smoke check, not a general retrieval benchmark.
For this structured, field-labelled dataset, BM25/hybrid outperformed dense
search on exact-row queries; evaluate with representative user questions
before selecting production retrieval weights.

## Member 3 (Dhinesh)

## Entity Extraction Pipeline

Member 3 implements a standalone, rule-based entity pipeline under
`src/multirag/entities/` that operates directly on the original Kaggle CSV
(no dependency on Member 1's document conversion or RAG pipeline yet):

1. **Extraction (`extractor.py`):** Reads CSV rows directly, validates headers
   and row widths, keeps the 9 non-entity columns verbatim as record-level
   metadata, logs missing/empty/placeholder entity cells in `skipped_fields`,
   and preserves raw entity values verbatim.
2. **Normalization (`normalizer.py`):** Non-destructive Unicode NFC →
   whitespace collapse/strip → `casefold()` → Unicode NFC normalization.
   Titles, suffixes, legal designations, punctuation, and `original_value` are
   always preserved.
3. **Conservative linking (`linker.py`):**
   - `DIAGNOSIS`, `MEDICATION`, `INSURANCE_PROVIDER`: exact match against the
     configured controlled vocabularies → `CONFIRMED` (`link_confidence = 1.0`).
     Out-of-vocabulary values fall back to `PROVISIONAL`.
   - `DOCTOR`, `HOSPITAL`: exact normalized name matching only → `PROVISIONAL`
     (`link_confidence = None`). Provisional matches do **not** represent
     verified real-world identities.
   - `PATIENT`: **never** linked across records by `Name` alone and never
     assigned a canonical `entity_id` (`entity_id = None`). Single occurrences
     are `UNLINKED`; colliding names are `AMBIGUOUS`. Zero `PATIENT` canonical
     entities are generated.
4. **Duplicate diagnostics (`diagnostics.py`):** Standalone read-only helper
   detecting exact duplicate rows (`source_row_hash`) and potential
   `Age`-perturbed near-duplicates strictly as advisory notes without altering
   linking decisions.
5. **JSONL persistence & CLI (`storage.py`, `cli.py`):** Writes outputs
   atomically to local UTF-8 JSONL files plus an aggregate-only `manifest.json`
   behind the `EntityStore` protocol, with automatic single-generation
   persistent backup rotation into `data/artifacts/entities_backup/`.
6. **Member 1 integration bridge (`document_links.py`):** Validates and joins
   Member 1's `document_manifest.csv`, `chunk_manifest.csv`, and optional
   `chunk_attributes.jsonl` in memory via `EntityDocumentIndex` and
   `build_entity_document_index()` (including `chunks_for_occurrence()` with
   optional `require_attribute_match=True`). Resolves entity occurrences
   (including `PATIENT` occurrences with `entity_id=None`) to ordered
   `document_id` and `chunk_id` values without altering either pipeline's
   schemas. See [docs/interfaces.md](docs/interfaces.md).

Full schema, ID-generation, and normalization details are in
[docs/entity-schema.md](docs/entity-schema.md); cross-member handoff contracts
are in [docs/interfaces.md](docs/interfaces.md).

### Supported entity types

`PATIENT` (`Name`), `DOCTOR` (`Doctor`), `HOSPITAL` (`Hospital`), `DIAGNOSIS`
(`Medical Condition`), `MEDICATION` (`Medication`), and `INSURANCE_PROVIDER`
(`Insurance Provider`). The remaining 9 columns (`Age`, `Gender`, `Blood Type`,
`Date of Admission`, `Discharge Date`, `Room Number`, `Admission Type`,
`Billing Amount`, `Test Results`) are preserved as record-level metadata.

### Patient identity limitations

The actual `prasad22/healthcare-dataset` v2 CSV has **no `Subject ID`** or
persistent patient key. Repeated normalized names frequently conflict on
`Gender`, `Blood Type`, or `Age`, and the file contains 534 exact duplicate
pairs plus 4,966 `Age`-perturbed near-duplicate pairs. Accordingly, no patient
identity resolution or cross-record patient merging is performed.

### Setup and generate entity outputs locally

Requires Python 3.10 or newer. No console script entry point is registered in
`pyproject.toml`; invoke the CLI module with `python -m multirag.entities.cli`.

```powershell
# 1. Clone the repository and switch to the branch
git clone https://github.com/Dhinesh-Manikandan/FYP-Project.git
cd FYP-Project
git switch feature/dhinesh-entity-accounting

# 2. Create and activate a virtual environment (Python 3.10+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install the package and dev dependencies (pytest)
python -m pip install -e ".[dev]"

# 4. Run the test suite (uses synthetic fixtures only)
python -m pytest

# 5. Inspect CLI help and available options
python -m multirag.entities.cli --help
python -m multirag.entities.cli export --help

# 6. Place healthcare_dataset.csv under data/raw/ (ignored by Git) and export
python -m multirag.entities.cli export `
  --input data/raw/healthcare_dataset.csv `
  --output data/artifacts/entities/
```

If your CSV is stored elsewhere, replace `--input` with that file's local path
(for example, a path inside your `kagglehub` cache). Optional flags:

- `--output <dir>` — destination directory (default: `data/artifacts/entities`).
- `--encoding <name>` — CSV input encoding (default: `utf-8-sig`).
- `--dataset-version <ver>` — version embedded in `source_record_id` (default: `2`).
- `--no-diagnostics` — omit standalone duplicate/near-duplicate advisory notes.

The CLI prints aggregate statistics only (no individual healthcare records or
entity values) and returns a non-zero exit code on missing inputs, malformed
CSVs, or export errors.

### Output directory and files

```text
data/artifacts/
├── entities/                      # Current active generation
│   ├── source_records.jsonl       # One SourceRecord per CSV row (metadata + source_row_hash)
│   ├── entity_occurrences.jsonl   # One EntityOccurrence per extracted mention (with link metadata)
│   ├── canonical_entities.jsonl   # CONFIRMED and PROVISIONAL CanonicalEntity entries (no PATIENT)
│   ├── skipped_fields.jsonl       # Audit log of missing/empty/invalid entity cells
│   └── manifest.json              # Schema version, source filename, timestamp, and aggregate counts
├── entities_backup/               # Immediately previous valid generation (auto-managed)

```

Persistent automatic backup runs inside `export` (`JsonlEntityStore.save()`):
the first generation creates no backup, each subsequent successful export
rotates the immediately previous valid generation into `entities_backup/`
(retaining only one previous generation), and failures during staging,
promotion, or rotation roll back/preserve both `entities/` and
`entities_backup/`. `entities_backup_pre_phase5/` is historical and is never
modified by automatic backup. See
[docs/interfaces.md](docs/interfaces.md#integration-constraints) for full
details.

### Integration validation with Member 1 outputs

```powershell
python -c "
from multirag.entities import JsonlEntityStore, build_entity_document_index

store = JsonlEntityStore('data/artifacts/entities')
records = store.load_records()
occurrences = store.load_occurrences()
index = build_entity_document_index(
    'data/processed/document_manifest.csv',
    'data/processed/chunk_manifest.csv',
    chunk_attributes_path='data/processed/chunk_attributes.jsonl',
    expected_source_record_ids=(r.source_record_id for r in records),
    strict=True,
)
sample_pat = next(o for o in occurrences if o.entity_type.value == 'PATIENT')
print('records:', len(index.source_record_ids), 'documents:', len(index.document_ids), 'chunks:', len(index.chunk_ids))
print('sample_patient_chunks:', len(index.chunks_for_occurrence(sample_pat, require_attribute_match=True)))
"
```

JSONL is the current persistence format. Downstream modules and developers can
load the generated files directly without rerunning extraction, normalization,
or linking:

```python
from multirag.entities import JsonlEntityStore

store = JsonlEntityStore("data/artifacts/entities")
manifest = store.load_manifest()
result = store.load_result()  # records, occurrences, canonical_entities, skipped_fields
```

All files inside `data/artifacts/entities/` are **excluded from Git** by
`.gitignore` and must never be committed. Every team member should generate
them locally from their own copy of the CSV.

## Four-member branch workflow

First, integrate this scaffold into `main`. Every member then starts a
separate branch from the latest `main` (replace the example branch with the
one assigned in [TASKS.md](TASKS.md)):

```powershell
git switch main
git pull origin main
git switch -c feature/member-1-data-rag
```

Before opening a pull request:

```powershell
py -m pip install -e ".[dev]"
py -m pytest
git status --short
```

Push the feature branch and open a pull request targeting `main`. Keep each
pull request focused on the member's assigned folders. Agree on shared
document/entity interfaces in `docs/` before integrating cross-module calls.
Avoid simultaneous edits to this README; each PR should update the relevant
task status and the change log below.

Suggested merge order and responsibilities are in [TASKS.md](TASKS.md).
Merge via pull requests; do not develop directly on `main`.

## Research relationship and attribution

The project is inspired by the public
[DP-MultiRAG reference repository](https://github.com/Huangyaow/DP-MultiRAG),
which describes exposure-aware retrieval, evidence transformation,
privacy-aware generation and document-level privacy accounting. Those ideas
are reference concepts to evaluate and adapt, not a claim that this project
already implements the paper's mechanisms.

Our proposed extension is cross-document, patient/entity-level accounting,
entity linking and combination-aware release policies. Keep inherited,
adapted and newly developed functionality distinguishable in code and
reports. Review the reference repository's MIT license and retain appropriate
attribution and license notices if code is adapted.

## Change log

| Date | Change |
|---|---|
| 2026-12-24 | Added initial team scaffold, ownership boundaries, dataset notes, branch workflow and test setup. |   
| 2026-12-24 | Inspected Kaggle dataset v2; added schema-checked loading, record documents/chunks, aggregate profiling, BM25 and FAISS-backed baseline retrieval. |
| 2026-12-25 | Added full source-record/document and chunk manifests, built the 55,500-vector FAISS index, and measured BM25/dense/hybrid smoke retrieval. |
| 2026-12-25 | Implemented entity extraction, normalization, conservative linking, duplicate diagnostics, atomic JSONL storage, CLI export, and synthetic tests; updated README, interfaces, and entity schema docs. |
| 2026-12-26 | Added `chunk_attributes.jsonl` attribute-to-chunk provenance, `EntityDocumentIndex` integration bridge, and persistent automatic backup (`data/artifacts/entities_backup/`); incrementally synchronized. |      
| 2026-12-28 | Finalized Member 2 `EvidenceItem` contract on `feature/sarveswar-member-2-evidence-contract`: separated clinical `attributes` from `TECHNICAL_METADATA_KEYS`, added `evidence_from_document()` / `evidence_from_chunk()` adapters, added fail-closed `ABSTAIN` on missing clinical attributes, fixed `screen_response()` to report only actually released attributes, and added real Member 1 document/chunk-to-policy integration tests. |
| 2026-12-29 | Implemented Phase 4 Document-Level Privacy Ledger, Phase 5 Entity-Level Privacy Ledger, Phase 6 Knowledge Graph, modular `src/multirag/accounting/` subpackages, standardized `data/artifacts/` output layout and defaults, and added Data Preparation and Artifact Generation guide. |
| 2026-12-29 | Synchronized `docs/interfaces.md`, `docs/entity-schema.md`, `TASKS.md`, `src/multirag/privacy/README.md`, and `README.md` with verified source contracts (keeping `docs/rag-integration-guide.md` read-only). |

Update this log and the relevant sections whenever project structure,
dependencies, interfaces, setup commands or behavior change.
