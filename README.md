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
the downloaded CSV**. Before implementing column-dependent logic, Member 1
must inspect the actual file's name, header, types, missing values and
duplicates and record the results without committing patient-like row data.
The published field list does not include a patient ID. Do not treat `Name`
or any other field as a unique patient identifier without testing and
documenting the limitations. Entity linking must account for the fact that
the dataset may not provide a reliable persistent patient key.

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
| 2026-12-25 | Implemented Member 2 privacy policy engine, `default_policy.json`, evidence transformations, response screener, attribution docs, and unit tests on `feature/member-2-privacy-policy`. Verified local Kaggle CSV header (15 columns, 55,500 rows, 534 exact duplicates, 0 missing values; `Name` has 49,992 case-sensitive / 40,235 case-insensitive unique strings). |

Update this log and the relevant sections whenever project structure,
dependencies, interfaces, setup commands or behavior change.
