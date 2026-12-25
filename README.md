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
Its description names these expected fields:

```text
Name, Age, Gender, Blood Type, Medical Condition, Date of Admission, Doctor,
Hospital, Insurance Provider, Billing Amount, Room Number, Admission Type,
Discharge Date, Medication, Test Results
```

These are the publisher's documented fields, **not a verified inspection of
the downloaded CSV**. One of the contributor has since inspected the downloaded Kaggle v2
file (`healthcare_dataset.csv`, 55,500 rows × 15 columns, 0 missing values,
534 exact duplicate pairs, and no `Subject ID` column). Note that the FYP
report (`Reports/FYP Report.pdf`, Table 5.3) describes 16 attributes including
`Subject ID`; the actual CSV contains 15 columns and no persistent patient key.
Do not fabricate a `Subject ID` or treat `Name` as a unique patient identifier.
Entity linking must account for the fact that the dataset does not provide a
reliable persistent patient key.

Place the downloaded CSV under `data/raw/` for local work. Raw and processed
data are ignored by Git; do not commit them. The Kaggle page identifies the
dataset license as CC0, but preserve dataset attribution in project
documentation.

## Repository structure

```text
FYP-Project/
├── data/
│   ├── raw/                 # Local input data; ignored by Git
│   └── processed/           # Generated outputs; ignored by Git
├── docs/                    # Shared interfaces and design decisions
├── src/multirag/
│   ├── accounting/          # Document and entity exposure ledgers (Member 3)
│   ├── conversation/        # History and query rewriting (Member 4)
│   ├── data/                # Dataset loading and document construction (Member 1)
│   ├── entities/            # Extraction, normalization, linking, graph (Member 3)
│   ├── generation/          # LLM integration and generation controls
│   ├── pipeline/            # Shared end-to-end orchestration (Member 4/integration)
│   ├── privacy/             # Policy, transformations and response screening (Member 2)
│   └── retrieval/            # Baseline and exposure-aware retrieval (Member 1)
├── tests/
├── TASKS.md
├── pyproject.toml
└── README.md
```

Subpackages establish ownership boundaries only; feature behavior will be
added incrementally on member branches.

## Setup, run and check

Python 3.10 or newer is required.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -e ".[dev]"
py -m pytest
```

The scaffold test checks that the package boundaries import. Once feature
modules are added, each member must add focused tests and update this README
with changed commands or dependencies. No LLM credentials, external service,
or downloaded dataset is needed to run the scaffold tests.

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
   behind the `EntityStore` protocol.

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
  --output data/intermediate/entities/
```

If your CSV is stored elsewhere, replace `--input` with that file's local path
(for example, a path inside your `kagglehub` cache). Optional flags:

- `--output <dir>` — destination directory (default: `data/intermediate/entities`).
- `--encoding <name>` — CSV input encoding (default: `utf-8-sig`).
- `--no-diagnostics` — omit standalone duplicate/near-duplicate advisory notes.

The CLI prints aggregate statistics only (no individual healthcare records or
entity values) and returns a non-zero exit code on missing inputs, malformed
CSVs, or export errors.

### Output directory and files

```text
data/intermediate/entities/
├── source_records.jsonl      # One SourceRecord per CSV row (metadata + source_row_hash)
├── entity_occurrences.jsonl  # One EntityOccurrence per extracted mention (with link metadata)
├── canonical_entities.jsonl  # CONFIRMED and PROVISIONAL CanonicalEntity entries (no PATIENT)
├── skipped_fields.jsonl      # Audit log of missing/empty/invalid entity cells
└── manifest.json             # Schema version, source filename, timestamp, and aggregate counts
```

JSONL is the current persistence format. Downstream modules and developers can
load the generated files directly without rerunning extraction, normalization,
or linking:

```python
from multirag.entities import JsonlEntityStore

store = JsonlEntityStore("data/intermediate/entities")
manifest = store.load_manifest()
result = store.load_result()  # records, occurrences, canonical_entities, skipped_fields
```

All files inside `data/intermediate/entities/` are **excluded from Git** by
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
| 2026-12-25 | Implemented entity extraction, normalization, conservative linking, duplicate diagnostics, atomic JSONL storage, CLI export, and synthetic tests; updated README, interfaces, and entity schema docs. |

Update this log and the relevant sections whenever project structure,
dependencies, interfaces, setup commands or behavior change.
