# Entity Extraction, Linking & Storage Schema

> **Status:** Implemented (Phases 3, 4, 5, 6A, `document_links.py` integration bridge, and Phase 6.6 persistent automatic backup).  
> **Scope:** Structured tabular entity extraction, non-destructive normalization, conservative linking, standalone duplicate diagnostics, atomic local JSONL persistence with single-generation automatic backup, and validated Member 1 manifest/chunk-attribute integration over `prasad22/healthcare-dataset`.  
> **Companion contracts:** Document-level privacy ledger, entity-level privacy ledger, Knowledge Graph, and privacy policy are implemented under `src/multirag/accounting/` and `src/multirag/privacy/` — see [interfaces.md](interfaces.md).  
> **Not implemented yet:** PostgreSQL store backends, conversation history / query rewriting, LLM generation wrapper, and end-to-end RAG pipeline orchestration.  
> **Privacy note:** No patient-like rows or dataset entity names are included in this document.

---

## 1. Module Overview

| Module | Public API / Responsibility |
|---|---|
| `src/multirag/entities/schema.py` | `SCHEMA_VERSION` (`"1.0.0"`), enums (`EntityType`, `LinkStatus`, `LinkMethod`), dataclasses (`SourceRecord`, `RawEntityMention`, `EntityOccurrence`, `CanonicalEntity`, `SkippedField`, `RecordDocumentLink`, `ExtractionResult`), `IdCollisionGuard`, and SHA-256 ID helpers. |
| `src/multirag/entities/extractor.py` | `EntityExtractor` protocol, `RawExtractionBatch`, `ColumnRuleEntityExtractor`, default column/placeholder constants. |
| `src/multirag/entities/normalizer.py` | `EntityNormalizer` protocol, `NormalizedEntityMention`, `StandardEntityNormalizer`, `normalize_mention`, `normalize_mentions`. |
| `src/multirag/entities/linker.py` | `EntityLinker` protocol, `ConservativeEntityLinker`, `DEFAULT_CONTROLLED_VOCABULARIES`. |
| `src/multirag/entities/diagnostics.py` | Standalone read-only `DuplicateGroup`, `DuplicateDiagnostics`, `find_duplicate_diagnostics`. |
| `src/multirag/entities/pipeline.py` | `run_entity_extraction_pipeline`, `run_entity_extraction_with_diagnostics`. |
| `src/multirag/entities/storage.py` | `EntityStore` protocol, `StorageManifest`, `JsonlEntityStore` (atomic writes + persistent automatic backup), strict JSONL deserializers, and filename constants. |
| `src/multirag/entities/document_links.py` | `DocumentChunkLink`, `ChunkAttributeLink`, `EntityDocumentIndex`, manifest/attribute loaders, and `build_entity_document_index`. |
| `src/multirag/entities/cli.py` | CLI entry point: `python -m multirag.entities.cli export`. |

All `multirag.entities` modules use Python standard library only (root `pyproject.toml` declares `dependencies = ["faiss-cpu>=1.16.1"]` for Member 1's retrieval package).

---

## 2. Dataset Baseline & Known Limitations

- **Source:** Kaggle `prasad22/healthcare-dataset`, version **2**, `healthcare_dataset.csv` (`55,500` rows × `15` columns, `8,399,221` bytes, `0` missing/empty values).
- **Discrepancy with FYP Report:** `Reports/FYP Report.pdf` (Section 5.4, Table 5.3) describes **16 attributes** including **`Subject ID`**. The actual downloaded CSV contains **15 columns** and **no `Subject ID`** or other persistent patient identifier. No synthetic `Subject ID` or `patient_id` is fabricated.
- **No reliable patient key:** `Name` has `49,992` raw unique values (`55,384` mixed non-title-case rows) and `40,235` normalized unique values. After exact deduplication, `9,390` normalized names repeat (`3,471` with conflicting `Gender`, `5,442` with conflicting `Blood Type`, `5,339` with `Age` spread `> 5` years).
- **Exact & near-duplicates:** `50,000` unique `Billing Amount` values exist across `55,500` rows. `5,500` pairs share identical values across every column **except `Age`**: `534` exact duplicate pairs (`Age` diff `0`) and `4,966` `Age`-perturbed near-duplicate pairs (`Age` diff `1–5`).
- **`Doctor` & `Hospital` synthetic artifacts:** `Doctor` (`40,341` unique) includes `1,124` title prefixes and `1,387` suffixes; blind stripping causes `662` collisions. `5,951` normalized doctor names appear across `> 1` distinct normalized hospital. `Hospital` (`39,876` unique) contains Faker punctuation/legal-suffix artifacts that are preserved verbatim.
- **`Billing Amount` anomalies:** `108` negative values are preserved verbatim in `SourceRecord.metadata`.
- **Snapshot-bound row IDs:** Because the CSV has no primary key, `source_record_id` and `occurrence_id` are valid only for a fixed CSV version and row ordering.

### Column Partition

| Role | Exact CSV Columns |
|---|---|
| **Entity columns (6)** | `Name` → `PATIENT`, `Doctor` → `DOCTOR`, `Hospital` → `HOSPITAL`, `Medical Condition` → `DIAGNOSIS`, `Medication` → `MEDICATION`, `Insurance Provider` → `INSURANCE_PROVIDER` |
| **Record-level metadata columns (9)** | `Age`, `Gender`, `Blood Type`, `Date of Admission`, `Discharge Date`, `Room Number`, `Admission Type`, `Billing Amount`, `Test Results` |

Unknown extra columns in custom CSVs are preserved verbatim in `SourceRecord.metadata` by default (rejectable with `allow_extra_columns=False`).

---

## 3. Enums

```python
class EntityType(str, Enum):
    PATIENT = "PATIENT"
    DOCTOR = "DOCTOR"
    HOSPITAL = "HOSPITAL"
    DIAGNOSIS = "DIAGNOSIS"
    MEDICATION = "MEDICATION"
    INSURANCE_PROVIDER = "INSURANCE_PROVIDER"


class LinkStatus(str, Enum):
    CONFIRMED = "CONFIRMED"      # Exact match in a configured controlled vocabulary
    PROVISIONAL = "PROVISIONAL"  # Exact-normalized match; NOT a verified real-world identity
    AMBIGUOUS = "AMBIGUOUS"      # Repeated/colliding mention without reliable identifier
    UNLINKED = "UNLINKED"        # Single mention without reliable identifier


class LinkMethod(str, Enum):
    EXACT_CONTROLLED_VOCAB = "EXACT_CONTROLLED_VOCAB"  # In-vocab DIAGNOSIS, MEDICATION, INSURANCE_PROVIDER
    EXACT_NORMALIZED = "EXACT_NORMALIZED"              # Provisional DOCTOR, HOSPITAL, or OOV fallback
    NONE = "NONE"                                      # No canonical link assigned (PATIENT)
```

`EXTERNAL_ID` is intentionally absent because the dataset does not provide a reliable external patient identifier.

---

## 4. Implemented Data Schemas

All dataclasses are immutable (`frozen=True`) and expose `.to_dict()` for JSON-safe serialization (enum values as strings, tuples as JSON arrays, optional fields as `null`). **Neither `SourceRecord` nor `EntityOccurrence` stores `document_id`.**

### 4.1 `SourceRecord`

```python
@dataclass(frozen=True)
class SourceRecord:
    source_record_id: str          # Snapshot-bound row ID, e.g. "healthcare-v2-row-000001"
    row_index: int                 # 1-based CSV data row index (excluding header)
    source_file: str | None        # Basename only (never full local path)
    source_row_hash: str           # Full 64-char SHA-256 of canonical JSON row array
    metadata: Mapping[str, str]    # Immutable MappingProxyType of non-entity columns
```

### 4.2 `RawEntityMention` (Phase 3 output) & `NormalizedEntityMention` (Phase 4 output)

- `RawEntityMention`: `occurrence_id`, `entity_type`, `original_value`, `source_record_id`, `source_attribute`, `source_file`, `extraction_method` (`"column_rule"`), `mention_index` (`0`), `char_start`, `char_end`.
- `NormalizedEntityMention`: same provenance fields plus `normalized_value: str`; carries no `entity_id`, `link_status`, or `link_method`.
- Missing, `None`, whitespace-only, and invalid placeholder values (`{"n/a", "na", "none", "null", "nan", "unknown", "-", "--", "?"}`) are skipped and logged as `SkippedField` (`"missing_or_empty"` or `"invalid_placeholder"`).

### 4.3 `EntityOccurrence`

```python
@dataclass(frozen=True)
class EntityOccurrence:
    occurrence_id: str                      # OCC_<SHA256[:16]> (snapshot-bound)
    entity_id: str | None                   # Required for CONFIRMED/PROVISIONAL; None otherwise
    entity_type: EntityType
    original_value: str                     # Verbatim raw cell value
    normalized_value: str                   # Non-destructive normalized form
    source_record_id: str                   # Independent of future RAG document_id
    source_attribute: str                   # Exact CSV column header
    source_file: str | None = None          # Basename only
    extraction_method: str = "column_rule"
    mention_index: int = 0
    char_start: int | None = None
    char_end: int | None = None
    link_status: LinkStatus = LinkStatus.UNLINKED
    link_method: LinkMethod = LinkMethod.NONE
    link_confidence: float | None = None    # 1.0 for CONFIRMED; None otherwise
    link_notes: str | None = None
```

Invariants enforced in `__post_init__`: `PATIENT` occurrences never carry an `entity_id`; `UNLINKED`/`AMBIGUOUS` require `entity_id is None`; `CONFIRMED`/`PROVISIONAL` require non-empty `entity_id`; `link_confidence` (when set) must be in `[0.0, 1.0]`.

### 4.4 `CanonicalEntity`

Created **only** for `CONFIRMED` and `PROVISIONAL` entities. Never created for `PATIENT`.

```python
@dataclass(frozen=True)
class CanonicalEntity:
    entity_id: str                    # ENT_<TYPE_CODE>_<SHA256[:16]> (order-independent)
    entity_type: EntityType           # Never PATIENT
    canonical_value: str              # Normalized canonical label
    observed_values: tuple[str, ...]  # Sorted distinct raw surface forms
    occurrence_count: int             # Total linked EntityOccurrence count
    source_record_count: int          # Distinct source_record_id count (<= occurrence_count)
    link_status: LinkStatus           # CONFIRMED or PROVISIONAL only
    link_method: LinkMethod           # EXACT_CONTROLLED_VOCAB or EXACT_NORMALIZED
    link_confidence: float | None     # 1.0 for CONFIRMED; None for PROVISIONAL
    notes: str | None = None
```

### 4.5 `SkippedField`, `RecordDocumentLink`, `ExtractionResult`

```python
@dataclass(frozen=True)
class SkippedField:
    source_record_id: str
    source_attribute: str
    entity_type: EntityType
    raw_value: str | None
    reason: str


@dataclass(frozen=True)
class RecordDocumentLink:
    source_record_id: str
    document_id: str
    source_attribute: str | None = None  # None = whole row; column name = attribute split


@dataclass(frozen=True)
class ExtractionResult:
    records: tuple[SourceRecord, ...]
    occurrences: tuple[EntityOccurrence, ...]
    canonical_entities: tuple[CanonicalEntity, ...]
    skipped_fields: tuple[SkippedField, ...]
    schema_version: str = "1.0.0"
```

`RecordDocumentLink` supports 0, 1:1, 1:N, N:1, and M:N mappings between `source_record_id` and  future `document_id`.

### 4.6 Diagnostic & Storage Metadata Structures

- `DuplicateGroup` (`diagnostics.py`): `signature`, `kind` (`"exact_duplicate"` or `"near_duplicate_age_variant"`), `source_record_ids`, `age_spread`, `non_numeric_age_difference`.
- `DuplicateDiagnostics` (`diagnostics.py`): `exact_duplicate_groups`, `near_duplicate_groups`, `record_notes` (`Mapping[str, tuple[str, ...]]`).
- `StorageManifest` (`storage.py`): `schema_version`, `source_file` (basename only), `generated_at` (ISO 8601 UTC), `total_source_records`, `total_entity_occurrences`, `total_canonical_entities`, `total_skipped_fields`, `occurrence_counts_by_type`, `occurrence_counts_by_link_status`, `canonical_counts_by_type`, `canonical_counts_by_link_status`. *(Note: `dataset_version` is not stored on `StorageManifest`; downstream consumers verify version parity via `source_record_id` prefix checks.)*

---

## 5. Normalization Rules (`normalizer.py`)

Applied uniformly per `EntityType` via `StandardEntityNormalizer`:

1. `unicodedata.normalize("NFC", value)` (pre-casefold NFC; NFKC/NFKD intentionally avoided).
2. Collapse Unicode whitespace (`\s+`) to `" "` and strip leading/trailing whitespace.
3. `.casefold()` for case standardization.
4. `unicodedata.normalize("NFC", folded)` (post-casefold NFC so final output stays NFC even for characters whose casefold expands combining marks).

- **Preserved verbatim:** `original_value`, titles (`Dr.`, `Mr.`, etc.), generational/professional suffixes (`Jr.`, `III`, `MD`, `PhD`), legal designations (`LLC`, `Ltd`, `Inc`), commas, hyphens, apostrophes, and word boundaries.
- **Empty guard:** raises `ValueError` if a value normalizes to `""`; raises `TypeError` for non-`str` inputs.
- **Determinism:** guaranteed deterministic and idempotent for repeated runs using the same Python and Unicode database version (`unicodedata.unidata_version`, `14.0.0` in Python 3.11.4).

---

## 6. Linking Rules (`linker.py`)

Default controlled vocabularies (`DEFAULT_CONTROLLED_VOCABULARIES`):
- `DIAGNOSIS` (`6`): `arthritis`, `asthma`, `cancer`, `diabetes`, `hypertension`, `obesity`
- `MEDICATION` (`5`): `aspirin`, `ibuprofen`, `lipitor`, `paracetamol`, `penicillin`
- `INSURANCE_PROVIDER` (`5`): `aetna`, `blue cross`, `cigna`, `medicare`, `unitedhealthcare`

| `EntityType` | Condition | `link_status` | `link_method` | `link_confidence` | `entity_id` | Notes |
|---|---|---|---|---|---|---|
| `DIAGNOSIS`, `MEDICATION`, `INSURANCE_PROVIDER` | Normalized value in configured vocab | `CONFIRMED` | `EXACT_CONTROLLED_VOCAB` | `1.0` | `ENT_{TYPE}_<hash16>` | `None` |
| `DIAGNOSIS`, `MEDICATION`, `INSURANCE_PROVIDER` | Normalized value **not** in configured vocab (OOV fallback) | `PROVISIONAL` | `EXACT_NORMALIZED` | `None` | `ENT_{TYPE}_<hash16>` | Never falsely marked `CONFIRMED`; notes OOV fallback. |
| `DOCTOR` | Exact normalized name match | `PROVISIONAL` | `EXACT_NORMALIZED` | `None` | `ENT_DOC_<hash16>` | Not a verified real-world identity. If co-occurring across `> 1` distinct normalized hospital, stays **one** `PROVISIONAL` entity and records the distinct hospital count in `notes` / `link_notes` (not split or merged). |
| `HOSPITAL` | Exact normalized name match | `PROVISIONAL` | `EXACT_NORMALIZED` | `None` | `ENT_HOSP_<hash16>` | Not a verified real-world identity; Faker artifacts preserved verbatim. |
| `PATIENT` | Appears in `1` distinct `source_record_id` | `UNLINKED` | `NONE` | `None` | `None` | Dataset lacks `Subject ID`; not linked. |
| `PATIENT` | Appears in `>= 2` distinct `source_record_id` rows | `AMBIGUOUS` | `NONE` | `None` | `None` | Not linked or merged; notes record count and metadata conflicts (`Gender`, `Blood Type`, `Age`). |

**Key distinction:**
- `CONFIRMED` — exact match against a closed controlled vocabulary.
- `PROVISIONAL` — exact normalized string match only; **does not establish a verified real-world doctor, hospital, or unlisted concept identity**.
- `UNLINKED` / `AMBIGUOUS` — `PATIENT` occurrences only; never assigned a canonical ID and never merged.

---

## 7. ID-Generation Strategy

All hashed IDs use `hashlib.sha256` (UTF-8, uppercase hex) and embed no raw PII.

| Identifier | Format | Input Basis | Stability | Collision Guard |
|---|---|---|---|---|
| `source_record_id` | `healthcare-v{dataset_version}-row-{row_index:06d}` | 1-based CSV data row index (default `dataset_version="2"`) | Snapshot-bound | Unique per physical row |
| `source_row_hash` | 64-char SHA-256 hex | Canonical JSON array of ordered raw row values | Content-bound | Full SHA-256 |
| `occurrence_id` | `OCC_{SHA256[:16]}` | `f"{source_record_id}\|{source_attribute}\|{entity_type.value}\|{mention_index}"` | Snapshot-bound | `IdCollisionGuard` raises `ValueError` |
| `entity_id` | `ENT_{TYPE_CODE}_{SHA256[:16]}` | `f"{entity_type.value}:{normalized_value}"` (`DOC`, `HOSP`, `DIAG`, `MED`, `INS`; `PAT` blocked) | Order-independent (same Python/Unicode version) | `IdCollisionGuard` raises `ValueError` |

---

## 8. Duplicate & Near-Duplicate Diagnostics (`diagnostics.py`)

`find_duplicate_diagnostics(records, mentions)` runs as a standalone, read-only helper:
1. **Exact duplicates:** rows sharing identical `source_row_hash` (`len >= 2`). Preserved as distinct `source_record_id` rows.
2. **Potential `Age`-perturbed near-duplicates:** rows with identical SHA-256 over canonical JSON of sorted non-`Age` metadata + exact verbatim mentions, **different** `source_row_hash` values, and differing `Age` values (numeric spread or non-numeric flag).

Outputs are advisory signals only. Passing `diagnostics.record_notes` into `ConservativeEntityLinker.link(..., advisory_notes=...)` appends text solely to `PATIENT.link_notes` and never changes `entity_id`, `link_status`, `link_method`, `link_confidence`, or `canonical_entities`.

---

## 9. JSONL Persistence & CLI (`storage.py`, `cli.py`)

`JsonlEntityStore` implements the `EntityStore` protocol (suitable for a future `PostgresEntityStore` without changing the pipeline):

```text
data/artifacts/
├── entities/                      # Excluded from Git via .gitignore
│   ├── source_records.jsonl       # One SourceRecord JSON object per line
│   ├── entity_occurrences.jsonl   # One EntityOccurrence JSON object per line
│   ├── canonical_entities.jsonl   # One CanonicalEntity JSON object per line
│   ├── skipped_fields.jsonl       # One SkippedField JSON object per line
│   └── manifest.json              # Aggregate-only StorageManifest
├── entities_backup/               # Immediately previous valid generation (auto-managed)
└── entities_backup_pre_phase5/    # Historical backup (untouched by automatic rotation)
```

- **Persistent automatic backup:** `JsonlEntityStore.save()` automatically rotates the previous valid 5-file generation into the sibling `entities_backup/` directory (retaining only one previous generation; no backup created on first generation; rollback safety on staging, promotion, or rotation failure). See [interfaces.md](interfaces.md#integration-constraints).

- **Atomic writes:** All four JSONL files and `manifest.json` are staged to `.tmp` files (`flush()` + `os.fsync()`) before replacement. Any stale `manifest.json` is unlinked before swapping data files, and the new `manifest.json` is moved into place last so a manifest never certifies a partial export. Temporary files are cleaned up on both success and failure.
- **CLI command:**
  ```powershell
  python -m multirag.entities.cli export `
    --input data/raw/healthcare_dataset.csv `
    --output data/artifacts/entities/
  ```
  Optional flags: `--encoding` (default `utf-8-sig`), `--dataset-version` (default `2`), `--no-diagnostics`. Prints aggregate statistics only and exits non-zero on missing/malformed inputs or export failures.
- **Loading persisted outputs:**
  ```python
  from multirag.entities import JsonlEntityStore

  store = JsonlEntityStore("data/artifacts/entities")
  manifest = store.load_manifest()
  records = store.load_records()
  occurrences = store.load_occurrences()
  canonical_entities = store.load_canonical_entities()
  skipped_fields = store.load_skipped_fields()
  result = store.load_result()
  ```
  Strict deserializers restore `EntityType`, `LinkStatus`, `LinkMethod`, `tuple[str, ...]` (`observed_values`), and optional scalar types, raising `ValueError` with filename and line number on malformed input.

### Verified aggregate counts on `prasad22/healthcare-dataset` v2

- `source_records.jsonl`: `55,500`
- `entity_occurrences.jsonl`: `333,000` (`CONFIRMED`: `166,500`; `PROVISIONAL`: `111,000`; `UNLINKED`: `30,495`; `AMBIGUOUS`: `25,005`)
- `canonical_entities.jsonl`: `80,233` (`CONFIRMED`: `16` — `DIAGNOSIS`: `6`, `MEDICATION`: `5`, `INSURANCE_PROVIDER`: `5`; `PROVISIONAL`: `80,217` — `DOCTOR`: `40,341`, `HOSPITAL`: `39,876`; `PATIENT`: `0`)
- `skipped_fields.jsonl`: `0`
- Diagnostics: `534` exact duplicate groups, `4,966` `Age`-perturbed near-duplicate groups, `5,951` multi-hospital doctor entities noted.
