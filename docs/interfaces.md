# Shared Interfaces

Central shared technical contract for the Cross-Entity-Aware Multi-RAG project.
Update this file through a pull request whenever a module contract changes.
Keep shared types independent of any one embedding, LLM, or graph provider.

> **Companion documents:**
> - [entity-schema.md](entity-schema.md) — full entity schema rationale,
>   dataset profiling baseline, normalization/linking edge cases, and live
>   aggregate counts.
> - [rag-integration-guide.md](rag-integration-guide.md) — read-only
>   integration blueprint for the future end-to-end RAG pipeline.
> - [src/multirag/privacy/README.md](../src/multirag/privacy/README.md) —
>   sensitivity tiers, combination rules, fail-closed guarantees, and
>   DP-MultiRAG attribution.
>
> **Privacy-claim boundary:** All exposure scores, thresholds, and reserved
> epsilon/budget fields across this repository are **application-level heuristic
> controls and audit tracking**, **not** formal Differential Privacy
> (`(ε, δ)-DP`) guarantees. No patient-like rows or raw entity values are
> included in this document.

---

## 1. Implementation Status Summary

Status definitions:
- **IMPLEMENTED:** Exists in source code and is verified by tests/inspection.
- **PARTIALLY IMPLEMENTED:** Core functionality exists, but integration or
  specific helper/contract work remains incomplete.
- **PROPOSED:** Agreed architectural direction, not yet implemented.
- **PENDING:** Requires implementation or a decision from another team member.

### Member 1 — Data & RAG (`src/multirag/data/`, `src/multirag/retrieval/`)

| Contract / Component | Status | Notes / Dependencies |
|---|---|---|
| `HealthcareRecord`, `HealthcareDocument`, `DocumentChunk`, `AttributedDocumentChunk` | **IMPLEMENTED** | Snapshot-bound IDs; `patient_id` remains `None` (no `Subject ID` in Kaggle v2 CSV). |
| `document_manifest.csv`, `chunk_manifest.csv`, `document_chunks.jsonl`, `chunk_attributes.jsonl` | **IMPLEMENTED** | Written to `data/processed/` by `python -m multirag.data.build`. |
| Duplicate row handling (534 exact duplicate pairs) | **IMPLEMENTED** | Preserved as distinct `source_record_id` rows (never silently dropped). |
| `TECHNICAL_METADATA_KEYS` separation | **IMPLEMENTED** | Enforced in Member 2 adapters and policy; metadata excludes clinical fields. |
| Baseline retrieval (`BM25Retriever`, `FaissVectorIndex`, `HybridRetriever`, `BaselineRAG`) | **PARTIALLY IMPLEMENTED** | Implemented and smoke-tested; privacy policy, ledgers, and Knowledge Graph are not wired into `BaselineRAG` yet. `numpy` / `sentence-transformers` required for dense FAISS. |

### Member 2 — Privacy Policy (`src/multirag/privacy/`)

| Contract / Component | Status | Notes / Dependencies |
|---|---|---|
| Sensitivity taxonomy & `default_policy.json` (15 columns, `max_attributes_per_entity=8`) | **IMPLEMENTED** | Verified against Kaggle v2 headers; unknown attributes fail closed (`REDACT`). |
| `PrivacyAction` (`ALLOW`, `GENERALIZE`, `REDACT`, `ABSTAIN`) & `ExposureThresholds` | **IMPLEMENTED** | Deterministic, configurable, fail-closed engine in `policy.py`. |
| `EvidenceItem`, `evidence_from_document()`, `evidence_from_chunk()` | **IMPLEMENTED** | Includes `expected_attributes` / `missing_attributes` (Phase 1/1.1) and `TECHNICAL_METADATA_KEYS` exclusion. |
| `EntityLinkStatus` & `ExposureContext` (`link_status`, `entity_link_statuses`, `is_ambiguous_link`) | **IMPLEMENTED** | Privacy-side mirror of `LinkStatus` (zero import from `multirag.entities`); Phase 2/2.1 precedence avoids unsafe blanket escalation. |
| `PolicyDecision`, `ScreeningResult`, `DisclosureRecord`, `screen_response()` | **IMPLEMENTED** | Phase 3/3.1 structured provenance with post-screening `ALLOW` value minimization. |
| Per-attribute entity ownership on `EvidenceItem` / `ExposureContext` | **PENDING** | `entity_link_statuses` maps `entity_id -> status`, not `attribute -> entity_id`. Mixed-status chunks stay `link_status=None` (audit-only). |
| Final numeric exposure-cost rules | **PENDING** | Agree on per-action costs, repeat-disclosure rules, caps/decay, and thresholds before replacing `ZeroExposureCostModel`. |

### Member 3 — Entity Extraction & Privacy Knowledge Components (`src/multirag/entities/`, `src/multirag/accounting/`)

| Contract / Component | Status | Notes / Dependencies |
|---|---|---|
| Entity schema (`EntityType`, `LinkStatus`, `LinkMethod`, `SourceRecord`, `EntityOccurrence`, `CanonicalEntity`, `SkippedField`, `RecordDocumentLink`, `ExtractionResult`) | **IMPLEMENTED** | `src/multirag/entities/schema.py` (`SCHEMA_VERSION = "1.0.0"`). |
| Entity extraction (`ColumnRuleEntityExtractor`, `EntityExtractor`, `RawExtractionBatch`) | **IMPLEMENTED** | `src/multirag/entities/extractor.py`. |
| Entity normalization (`StandardEntityNormalizer`, `EntityNormalizer`, `NormalizedEntityMention`) | **IMPLEMENTED** | `src/multirag/entities/normalizer.py` (NFC → whitespace → `casefold()` → NFC). |
| Entity linking & diagnostics (`ConservativeEntityLinker`, `find_duplicate_diagnostics`, `pipeline.py`) | **IMPLEMENTED** | `src/multirag/entities/linker.py`, `diagnostics.py`, `pipeline.py`. |
| JSONL persistence, automatic backup & CLI (`EntityStore`, `JsonlEntityStore`, `cli.py`) | **IMPLEMENTED** | `data/artifacts/entities/` + auto-rotated sibling `data/artifacts/entities_backup/`. |
| Mapping bridge (`RecordDocumentLink`, `DocumentChunkLink`, `ChunkAttributeLink`, `EntityDocumentIndex`, `build_entity_document_index()`) | **IMPLEMENTED** | `src/multirag/entities/document_links.py`; verified with `strict=True`. |
| Document-Level Privacy Ledger (`DocumentPrivacyLedger`, `JsonlDocumentLedgerStore`) | **IMPLEMENTED** | `src/multirag/accounting/document_ledger/`; defaults to `data/artifacts/document_ledger/`. Runtime-empty until RAG writes events. |
| Entity-Level Privacy Ledger (`EntityPrivacyLedger`, `JsonlEntityLedgerStore`, `JsonlEntityAttributionResolver`) | **IMPLEMENTED** | `src/multirag/accounting/entity_ledger/`; defaults to `data/artifacts/entity_ledger/`. Runtime-empty until RAG projects events. |
| Knowledge Graph (`KnowledgeGraph`, `JsonlGraphStore`, `build_knowledge_graph()`, `load_knowledge_graph()`) | **IMPLEMENTED** | `src/multirag/accounting/graph/`; persisted at `data/artifacts/knowledge_graph/`. |
| `EntityPrivacyLedger.get_exposure_context()` helper | **PROPOSED** | Not implemented; callers currently read partitioned state directly (`get_entity_state`, `get_provisional_state`, `get_occurrence_state`). |
| `StorageManifest.dataset_version` field | **PROPOSED** | Currently omitted from entity `manifest.json`; mitigated via `source_record_id` prefix validation. |
| PostgreSQL backends (`PostgresEntityStore`, DB ledger stores) | **PROPOSED** | Current JSONL stores are single-writer backends behind storage protocols. |

### Member 4 — History & Pipeline (`src/multirag/conversation/`, `src/multirag/generation/`, `src/multirag/pipeline/`)

| Contract / Component | Status | Notes / Dependencies |
|---|---|---|
| `conversation_id`, `turn_id`, session-scoping contract | **PENDING** | `src/multirag/conversation/__init__.py` is a docstring stub only. |
| `TurnRequest`, `TurnResponse`, conversation history storage, query rewriting | **PROPOSED** | Shapes below are provisional; not yet implemented or frozen. |
| LLM generation wrapper (`src/multirag/generation/`) | **PENDING** | Docstring stub only; must consume scrubbed `PolicyDecision.released_text` only. |
| End-to-end pipeline orchestration (`src/multirag/pipeline/`) | **PENDING** | Docstring stub only; follow [rag-integration-guide.md](rag-integration-guide.md). |

---

## 2. Member 1 Data Contract & Identifier Formats

### Shared data shapes (`src/multirag/data/`)

```text
HealthcareRecord:
  source_record_id: str
  source_file: str
  source_row: int
  dataset_version: str
  fields: Mapping[str, str]
  patient_id: str | None          # Always None on Kaggle v2 (no Subject ID)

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
    chunk_index: int              # 1-based contiguous within document_id
    chunk_id: str

AttributedDocumentChunk:
  chunk: DocumentChunk
  source_attributes: tuple[str, ...]
```

### Established identifier formats

Verified against `src/multirag/entities/schema.py` (`format_source_record_id`)
and `src/multirag/data/documents.py` (`record_to_document`, `chunk_document`):

```text
source_record_id = healthcare-v{dataset_version}-row-{row_number:06d}  # 1-based; default dataset_version = "2"
document_id      = doc-{source_record_id}
chunk_id         = {document_id}-chunk-{chunk_index:04d}               # 1-based contiguous index
```

Example:

```text
source_record_id = healthcare-v2-row-000001
document_id      = doc-healthcare-v2-row-000001
chunk_id         = doc-healthcare-v2-row-000001-chunk-0001
```

Key constraints:
- `source_record_id` and `document_id` are **distinct identifiers** — never
  treat them as interchangeable.
- `source_record_id` is **snapshot-bound** to a fixed CSV version and row
  ordering; it is **not** a source-provided patient ID.
- `patient_id` is **optional and currently unset (`None`)** because the actual
  `prasad22/healthcare-dataset` v2 CSV contains 15 columns and **no `Subject ID`
  or persistent patient key** (contrary to `Reports/FYP Report.pdf` Table 5.3).
  Do not fabricate `Subject ID` or derive `patient_id` from `Name`.
- Repeated full rows (534 exact duplicate pairs) are preserved as distinct
  records rather than silently dropped.

### Processed outputs (`data/processed/`, Git-ignored)

Generated by `python -m multirag.data.build`:
- `document_manifest.csv` — columns: `source_record_id`, `document_id`,
  `dataset_version`, `source_file`, `source_row`, `patient_id`.
- `chunk_manifest.csv` — columns: `chunk_id`, `document_id`,
  `source_record_id`, `dataset_version`, `source_file`, `source_row`,
  `patient_id`, `chunk_index`.
- `document_chunks.jsonl` — chunk text and metadata, one chunk per line.
- `chunk_attributes.jsonl` — column-level attribute-to-chunk provenance (IDs
  and deduplicated column names in original CSV order; no cell values or
  patient text):
  ```json
  {
    "chunk_id": "doc-healthcare-v2-row-000001-chunk-0001",
    "document_id": "doc-healthcare-v2-row-000001",
    "source_record_id": "healthcare-v2-row-000001",
    "source_attributes": ["Name", "Medical Condition"]
  }
  ```
- With `--build-index` (optional; requires `sentence-transformers` and `numpy`/
  `faiss`): `healthcare.faiss` and `healthcare.faiss.json`.

**Provenance limitation:** `chunk_attributes.jsonl` tracks which source CSV
column(s) contributed text to a chunk (including continuation chunks for split
long fields), **not** character-level semantic entity spans inside free text.

---

## 3. Member 3 Entity Contracts (`src/multirag/entities/`)

### A. Entity schema (`schema.py`, `SCHEMA_VERSION = "1.0.0"`)

All schema dataclasses are immutable (`frozen=True`) with `.to_dict()` JSON
serialization. **Neither `SourceRecord` nor `EntityOccurrence` stores
`document_id` or `chunk_id`.**

```python
class EntityType(str, Enum):
    PATIENT = "PATIENT"
    DOCTOR = "DOCTOR"
    HOSPITAL = "HOSPITAL"
    DIAGNOSIS = "DIAGNOSIS"
    MEDICATION = "MEDICATION"
    INSURANCE_PROVIDER = "INSURANCE_PROVIDER"

class LinkStatus(str, Enum):
    CONFIRMED = "CONFIRMED"      # Exact match in configured controlled vocabulary
    PROVISIONAL = "PROVISIONAL"  # Exact normalized match; NOT verified identity
    AMBIGUOUS = "AMBIGUOUS"      # Repeated/colliding mention without reliable ID
    UNLINKED = "UNLINKED"        # Single mention without reliable ID

class LinkMethod(str, Enum):
    EXACT_CONTROLLED_VOCAB = "EXACT_CONTROLLED_VOCAB"
    EXACT_NORMALIZED = "EXACT_NORMALIZED"
    NONE = "NONE"
```

*(Note: `UNATTRIBUTED` exists only inside `multirag.accounting.entity_ledger`
for non-entity metadata columns and unresolved rows; it is **not** a member of
`LinkStatus`.)*

Entity ID prefixes (`ENTITY_TYPE_CODES`): `PAT` (blocked for canonical IDs),
`DOC`, `HOSP`, `DIAG`, `MED`, `INS`. Truncated SHA-256 length:
`HASH_PREFIX_LENGTH = 16`. `IdCollisionGuard` fails loudly on hash collisions.

| Dataclass | Verified Fields & Types |
|---|---|
| `SourceRecord` | `source_record_id: str`, `row_index: int` (1-based), `source_file: str \| None` (basename only), `source_row_hash: str` (64-char SHA-256 of canonical JSON row array), `metadata: Mapping[str, str]` (immutable `MappingProxyType`) |
| `RawEntityMention` | `occurrence_id: str`, `entity_type: EntityType`, `original_value: str`, `source_record_id: str`, `source_attribute: str`, `source_file: str \| None`, `extraction_method: str = "column_rule"`, `mention_index: int = 0`, `char_start: int \| None`, `char_end: int \| None` |
| `NormalizedEntityMention` | Same fields as `RawEntityMention` plus `normalized_value: str`; carries no linking fields (`entity_id`, `link_status`, `link_method`) |
| `EntityOccurrence` | `occurrence_id: str`, `entity_id: str \| None`, `entity_type: EntityType`, `original_value: str`, `normalized_value: str`, `source_record_id: str`, `source_attribute: str`, `source_file: str \| None = None`, `extraction_method: str = "column_rule"`, `mention_index: int = 0`, `char_start: int \| None = None`, `char_end: int \| None = None`, `link_status: LinkStatus = LinkStatus.UNLINKED`, `link_method: LinkMethod = LinkMethod.NONE`, `link_confidence: float \| None = None`, `link_notes: str \| None = None` |
| `CanonicalEntity` | `entity_id: str`, `entity_type: EntityType` (never `PATIENT`), `canonical_value: str`, `observed_values: tuple[str, ...]`, `occurrence_count: int`, `source_record_count: int`, `link_status: LinkStatus` (`CONFIRMED` or `PROVISIONAL` only), `link_method: LinkMethod` (`EXACT_CONTROLLED_VOCAB` or `EXACT_NORMALIZED`), `link_confidence: float \| None`, `notes: str \| None = None` |
| `SkippedField` | `source_record_id: str`, `source_attribute: str`, `entity_type: EntityType`, `raw_value: str \| None`, `reason: str` |
| `RecordDocumentLink` | `source_record_id: str`, `document_id: str`, `source_attribute: str \| None = None` |
| `ExtractionResult` | `records: tuple[SourceRecord, ...]`, `occurrences: tuple[EntityOccurrence, ...]`, `canonical_entities: tuple[CanonicalEntity, ...]`, `skipped_fields: tuple[SkippedField, ...]`, `schema_version: str = "1.0.0"` |

Validation invariants enforced in `__post_init__`:
- `PATIENT` occurrences never carry an `entity_id`.
- `UNLINKED` and `AMBIGUOUS` require `entity_id is None`.
- `CONFIRMED` and `PROVISIONAL` require a non-empty `entity_id`.
- `link_confidence`, when set, must lie in `[0.0, 1.0]` (`1.0` for `CONFIRMED`; `None` otherwise).
- `CanonicalEntity` forbids `entity_type == EntityType.PATIENT` and requires `link_status in {CONFIRMED, PROVISIONAL}`.

### B. Entity extraction (`extractor.py`)

- **Interfaces:** `EntityExtractor` protocol (`extract(items) -> (tuple[RawEntityMention, ...], tuple[SkippedField, ...])`), `RawExtractionBatch`, and `ColumnRuleEntityExtractor` (`extraction_method = "column_rule"`).
- **Constructor:** `ColumnRuleEntityExtractor(entity_columns=None, metadata_columns=None, invalid_placeholders=None, strict_metadata_columns=True, allow_extra_columns=True, dataset_version="2")`.
- **Column partition:**
  - `DEFAULT_ENTITY_COLUMNS` (6): `Name` → `PATIENT`, `Doctor` → `DOCTOR`, `Hospital` → `HOSPITAL`, `Medical Condition` → `DIAGNOSIS`, `Medication` → `MEDICATION`, `Insurance Provider` → `INSURANCE_PROVIDER`.
  - `DEFAULT_METADATA_COLUMNS` (9): `Age`, `Gender`, `Blood Type`, `Date of Admission`, `Discharge Date`, `Room Number`, `Admission Type`, `Billing Amount`, `Test Results` (preserved verbatim in `SourceRecord.metadata`).
- **Skipped-field handling:** Missing, `None`, whitespace-only, or placeholder values in `DEFAULT_INVALID_PLACEHOLDERS` (`{"n/a", "na", "none", "null", "nan", "unknown", "-", "--", "?"}`) are excluded from mentions and recorded in `skipped_fields`.
- **Identifier generation:**
  - `source_record_id = healthcare-v{dataset_version}-row-{row_index:06d}` (snapshot-bound).
  - `source_row_hash` = full 64-char SHA-256 hex over canonical JSON array of ordered raw CSV values.
  - `occurrence_id = OCC_{SHA256[:16]}` over `f"{source_record_id}|{source_attribute}|{entity_type.value}|{mention_index}"` (snapshot-bound, checked via `IdCollisionGuard`).
- **Limitations:** Column-rule extraction operates directly on the structured CSV (no free-text NER, no character offsets; `char_start`/`char_end` are `None` for tabular cells).

### C. Entity normalization (`normalizer.py`)

- **Interfaces:** `EntityNormalizer` protocol, `NormalizedEntityMention`, `StandardEntityNormalizer`, `normalize_mention()`, `normalize_mentions()`.
- **Implemented pipeline** (applied uniformly to all 6 `EntityType`s):
  1. `unicodedata.normalize("NFC", value)` (pre-casefold NFC).
  2. Collapse Unicode whitespace (`\s+`) to `" "` and `.strip()`.
  3. `.casefold()`.
  4. `unicodedata.normalize("NFC", folded)` (post-casefold NFC).
- **Preserved verbatim:** `original_value`, titles (`Dr.`, `Mr.`, etc.), suffixes (`Jr.`, `III`, `MD`, `PhD`), legal designations (`LLC`, `Ltd`, `Inc`), commas, hyphens, apostrophes, and word boundaries.
- **Validation & determinism:** Raises `TypeError` for non-`str` and `ValueError` if output normalizes to `""`. Deterministic/idempotent for a given Python & Unicode database version.
- **Limitations:** **No** semantic normalization, **no** fuzzy matching, **no** abbreviation expansion, and **no** title/suffix stripping are implemented.

### D. Entity linking, diagnostics & pipeline (`linker.py`, `diagnostics.py`, `pipeline.py`)

- **Interfaces:** `EntityLinker` protocol, `ConservativeEntityLinker(controlled_vocabularies=None, id_guard=None)`, `DEFAULT_CONTROLLED_VOCABULARIES`.
- **Linking rules:**
  - `DIAGNOSIS` (6 vocab entries), `MEDICATION` (5), `INSURANCE_PROVIDER` (5): exact match in configured controlled vocabulary → `CONFIRMED`, `EXACT_CONTROLLED_VOCAB`, `link_confidence=1.0`, `entity_id=ENT_{TYPE}_{SHA256[:16]}`. Out-of-vocabulary values fall back to `PROVISIONAL`, `EXACT_NORMALIZED`, `link_confidence=None`.
  - `DOCTOR`, `HOSPITAL`: exact normalized match only → `PROVISIONAL`, `EXACT_NORMALIZED`, `link_confidence=None`. **Does not represent verified real-world identities.** A normalized `DOCTOR` appearing across `> 1` distinct normalized hospital stays **one** `PROVISIONAL` entity with the hospital count noted in `notes` / `link_notes`.
  - `PATIENT`: **never linked by name alone**, **never assigned a canonical `entity_id`**, and **never added to `canonical_entities`**. Single occurrence → `UNLINKED` (`link_method=NONE`, `entity_id=None`). Repeated normalized name (`>= 2` distinct `source_record_id` rows) → `AMBIGUOUS` (`link_method=NONE`, `entity_id=None`) with collision notes.
- **Concept-level vs. patient-level identity:** The 16 `CONFIRMED` canonical entities (`DIAGNOSIS=6`, `MEDICATION=5`, `INSURANCE_PROVIDER=5`) represent **vocabulary-level concepts**, **not** individual patients. Never describe concept-level exposure as individual patient exposure.
- **Diagnostics (`diagnostics.py`):** Standalone read-only `find_duplicate_diagnostics(records, mentions) -> DuplicateDiagnostics` reporting `exact_duplicate_groups` (matching `source_row_hash`) and `near_duplicate_groups` (matching non-`Age` attributes with differing `Age`). Passing `diagnostics.record_notes` into `ConservativeEntityLinker.link(..., advisory_notes=...)` appends advisory text solely to `PATIENT.link_notes` and never alters IDs or link statuses.
- **Pipeline (`pipeline.py`):**
  - `run_entity_extraction_with_diagnostics(csv_path, *, extractor=None, normalizer=None, linker=None, include_diagnostics=True, encoding="utf-8-sig", dataset_version="2") -> tuple[ExtractionResult, DuplicateDiagnostics | None]`
  - `run_entity_extraction_pipeline(...) -> ExtractionResult`

### E. JSONL persistence & automatic backup (`storage.py`, `cli.py`)

Current paths (replacing deprecated `data/intermediate/` paths):

```text
data/artifacts/
├── entities/                      # Current active generation (5 files)
│   ├── source_records.jsonl
│   ├── entity_occurrences.jsonl
│   ├── canonical_entities.jsonl
│   ├── skipped_fields.jsonl
│   └── manifest.json
├── entities_backup/               # Immediately previous valid generation (auto-managed)
└── entities_backup_pre_phase5/    # Historical backup (untouched by automatic rotation)
```

`EntityStore` protocol (`src/multirag/entities/storage.py`):

```python
class EntityStore(Protocol):
    def save(self, result: ExtractionResult, *, source_file: str | None = None) -> StorageManifest: ...
    def load_records(self) -> tuple[SourceRecord, ...]: ...
    def load_occurrences(self) -> tuple[EntityOccurrence, ...]: ...
    def load_canonical_entities(self) -> tuple[CanonicalEntity, ...]: ...
    def load_skipped_fields(self) -> tuple[SkippedField, ...]: ...
    def load_manifest(self) -> StorageManifest: ...
    def load_result(self) -> ExtractionResult: ...
```

`JsonlEntityStore` implementation:
- Constructor: `JsonlEntityStore(output_dir: str | Path, *, backup_dir: str | Path | None = None)`. Defaults `backup_dir` to sibling `<output_dir.parent>/<output_dir.name>_backup` (e.g. `data/artifacts/entities_backup/`). Rejects `backup_dir` equal to or nested inside `output_dir` (`ValueError`).
- Path properties: `records_path`, `occurrences_path`, `canonical_entities_path`, `skipped_fields_path`, `manifest_path`.
- **File schemas:**
  - `source_records.jsonl`, `entity_occurrences.jsonl`, `canonical_entities.jsonl`, `skipped_fields.jsonl`: UTF-8 JSONL serialized directly from the corresponding schema `.to_dict()`.
  - `manifest.json` (`StorageManifest`): `schema_version`, `source_file` (basename only), `generated_at` (ISO-8601 UTC), `total_source_records`, `total_entity_occurrences`, `total_canonical_entities`, `total_skipped_fields`, `occurrence_counts_by_type`, `occurrence_counts_by_link_status`, `canonical_counts_by_type`, `canonical_counts_by_link_status`. *(Note: `dataset_version` is **not** currently stored on `StorageManifest`; downstream consumers verify version parity via `source_record_id` prefix checks.)*
- **Backup & rotation behavior:**
  - First valid generation: creates no backup.
  - Second and subsequent successful exports: validates the existing 5-file active generation, stages a copy into a sibling temp directory, promotes the new active generation, and rotates `entities_backup/` so **only the single immediately previous valid generation** is retained.
  - `entities_backup_pre_phase5/` is historical and is never modified by automatic backup.
- **Atomic staging, promotion & rollback:** All 5 files are staged to `.tmp` files (`flush()` + `os.fsync()`) inside `output_dir`. Existing files are copied to ephemeral backups before replacing. Stale `manifest.json` is unlinked before swapping data files so a mid-swap interruption never leaves a manifest certifying mixed files; new `manifest.json` moves into place last. If `os.replace()` fails, ephemeral backups restore the previous active generation (or remove newly created files) while leaving `entities_backup/` intact. If backup rotation fails after promotion, both the previous backup and previous active generation are restored; if rollback itself fails, `RuntimeError` is raised and remaining backup files/directories are preserved for manual recovery.
- **Deserialization & validation:** Strict JSONL loaders restore enums, tuples, and optional scalar types, raising `FileNotFoundError` for missing files and `ValueError` with `filename:line_number` context on malformed JSON or invalid records. `load_result()` verifies actual record counts against `manifest.json`.
- **CLI default:** `DEFAULT_OUTPUT_DIR = Path("data") / "artifacts" / "entities"` (`python -m multirag.entities.cli export --input <csv> [--output <dir>] [--encoding <enc>] [--dataset-version <ver>] [--no-diagnostics]`). Prints aggregate statistics only.

### F. `RecordDocumentLink` and data mapping (`document_links.py`)

Verified dataclasses & cardinalities:
- `RecordDocumentLink(source_record_id: str, document_id: str, source_attribute: str | None = None)` — supports 0, 1:1, 1:N (whole-row or attribute-scoped), N:1, and M:N mappings between `source_record_id` and `document_id`.
- `DocumentChunkLink(document_id: str, chunk_id: str, chunk_index: int, source_record_id: str | None = None)` — 1:N ordered chunks per document (`chunk_index >= 1`, contiguous; `source_record_id` supports N:1 multi-record documents).
- `ChunkAttributeLink(chunk_id: str, document_id: str, source_record_id: str, source_attributes: tuple[str, ...])` — deduplicated, non-empty column names per chunk (rejects bare strings/bytes and duplicate attributes).

`build_entity_document_index()` exact signature:

```python
build_entity_document_index(
    document_manifest_path: str | Path,
    chunk_manifest_path: str | Path,
    *,
    chunk_attributes_path: str | Path | None = None,
    attribute_aliases: Mapping[str, str] | None = None,
    expected_source_record_ids: Iterable[str] | None = None,
    strict: bool = False,
    encoding: str = "utf-8-sig",
) -> EntityDocumentIndex
```

`EntityDocumentIndex` public API:
- Properties: `has_attribute_mapping`, `source_record_ids`, `document_ids`, `chunk_ids`.
- Methods: `documents_for_record(source_record_id, source_attribute=None)`, `documents_for_occurrence(occurrence)`, `chunks_for_document(document_id)`, `chunks_for_attribute(document_id, source_attribute, source_record_id=None)`, `chunks_for_occurrence(occurrence, *, require_attribute_match=False)`, `attributes_for_chunk(chunk_id)`, `source_records_for_document(document_id)`, `source_record_for_chunk(chunk_id)`.
- **Validation & `strict=True`:** Rejects duplicate record-document links, duplicate `chunk_id`s, and orphan chunks referencing unknown `document_id`s. `strict=True` requires `expected_source_record_ids` (exact set equality against manifests) and, when `chunk_attributes_path` is provided, complete `chunk_id` coverage in `chunk_attributes.jsonl`.
- **Fallback behavior:** When no attribute mapping is loaded, `chunks_for_occurrence()` falls back to all ordered chunks of the occurrence's mapped document(s) unless `require_attribute_match=True` (raises `ValueError`).
- **`PATIENT` occurrences (`entity_id=None`):** Resolve via `(source_record_id, source_attribute)` identically to linked occurrences:
  ```python
  from multirag.entities import JsonlEntityStore, build_entity_document_index

  store = JsonlEntityStore("data/artifacts/entities")
  index = build_entity_document_index(
      "data/processed/document_manifest.csv",
      "data/processed/chunk_manifest.csv",
      chunk_attributes_path="data/processed/chunk_attributes.jsonl",
      expected_source_record_ids=(r.source_record_id for r in store.load_records()),
      strict=True,
  )
  pat_occ = next(o for o in store.load_occurrences() if o.entity_type.value == "PATIENT")
  doc_ids = index.documents_for_occurrence(pat_occ)
  chunk_ids = index.chunks_for_occurrence(pat_occ, require_attribute_match=True)
  ```

---

## 4. Member 2 Privacy Policy & Screening Contracts (`src/multirag/privacy/`)

All types below are **IMPLEMENTED** in `src/multirag/privacy/` (zero imports
from `multirag.data` or `multirag.entities`).

```text
EntityLinkStatus: CONFIRMED | PROVISIONAL | AMBIGUOUS | UNLINKED  # Mirror of LinkStatus

ExposureContext:
  document_exposure: float = 0.0
  entity_exposure: float = 0.0
  turn_count: int = 0
  previously_disclosed_attributes: frozenset[str] = frozenset()
  is_ambiguous_link: bool = False                  # Independent legacy compatibility flag
  link_status: EntityLinkStatus | None = None      # Primary/target entity status
  entity_link_statuses: Mapping[str, EntityLinkStatus] = {}  # Per-entity status map (immutable proxy)

EvidenceItem:
  document_id: str
  text: str
  metadata: Mapping[str, Any] = {}                 # Technical provenance only (TECHNICAL_METADATA_KEYS)
  source_record_id: str | None = None
  patient_id: str | None = None
  entity_ids: tuple[str, ...] = ()
  chunk_id: str | None = None
  attributes: Mapping[str, Any] | None = None      # Clinical/source attributes (required for release)
  expected_attributes: tuple[str, ...] = ()        # Declared provenance attributes (Phase 1)
  missing_attributes: tuple[str, ...] = ()         # Expected attributes absent from record_fields

DisclosureRecord:
  attribute: str
  source_record_id: str | None
  document_id: str
  chunk_id: str | None
  entity_ids: tuple[str, ...]                      # Evidence-level verbatim; never guessed ownership
  applied_action: PrivacyAction                    # ALLOW | GENERALIZE | REDACT | ABSTAIN
  transformed_value: str | None                    # Cleared to None for ALLOW post-screening (Phase 3.1)
  released_in_response: bool = False
  value_was_missing: bool = False

PolicyDecision:
  action: PrivacyAction                            # Strictest action across evaluated attributes
  released_text: str
  reason: str
  document_id: str = ""
  chunk_id: str | None = None
  source_record_id: str | None = None
  entity_ids: tuple[str, ...] = ()
  exposure_score: float = 0.0
  sufficiency_score: float = 1.0
  attribute_decisions: tuple[AttributeDecision, ...] = ()
  triggered_rules: tuple[str, ...] = ()
  sanitized_attributes: dict[str, str] = {}
  disclosed_attributes: tuple[str, ...] = ()
  protected_values: tuple[tuple[str, str, str], ...] = ()  # (canonical_name, original_val, action)
  is_audit_complete: bool = True
  disclosure_records: tuple[DisclosureRecord, ...] = ()

ScreeningResult:
  approved: bool
  action: PrivacyAction
  original_text: str
  screened_text: str
  reason: str
  findings: tuple[ScreeningFinding, ...] = ()
  disclosed_attributes: tuple[str, ...] = ()       # ALLOW attributes actually present in screened_text
  abstained: bool = False
  disclosure_records: tuple[DisclosureRecord, ...] = ()
```

Key constraints:
- **Technical metadata separation:** `TECHNICAL_METADATA_KEYS` (`document_id`,
  `chunk_id`, `chunk_index`, `source_record_id`, `source_file`, `source_row`,
  `dataset_version`, `patient_id`) are strictly excluded from clinical rules.
- **Adapters:** `evidence_from_document(document, *, attributes=None, ...)` and
  `evidence_from_chunk(attributed_chunk, *, record_fields=None, entity_ids=())`.
- **Fail-closed evaluation:** Missing/empty clinical attributes trigger
  `ABSTAIN` (`is_audit_complete=False`, `missing_clinical_attributes_fail_closed`).
  Partially missing declared attributes trigger `ABSTAIN`
  (`is_audit_complete=False`, `incomplete_clinical_attributes_fail_closed`).
  `unknown_attribute_action` cannot be `ALLOW`. `provisional_link_action`
  defaults to `None` (audit-only) and rejects `ALLOW`.
- **Status precedence:** `link_status` represents the primary/target entity;
  `entity_link_statuses` represents individual entity IDs; neither silently
  overrides the other. Mixed/contradictory statuses avoid unsafe blanket
  escalation.
- **Post-screening minimization (Phase 3.1):** `PolicyDecision.disclosure_records`
  temporarily retains permitted `ALLOW` values so `screen_response()` can
  detect actual release. Returned `ScreeningResult.disclosure_records` clears
  `transformed_value=None` on `ALLOW` records while preserving
  `released_in_response` and provenance IDs; concrete coarsened `GENERALIZE`
  values (e.g. `40-49`, `2023-Q2`) may remain. `REDACT`, `ABSTAIN`, and missing
  records never report `released_in_response=True`.
- **Screening signature:** `screen_response(response_text, decisions, policy, *, reject_on_abstain_leak=True, max_redaction_ratio=0.50, extra_blocked_values=None) -> ScreeningResult`.
- **Config consistency:** `max_attributes_per_entity = 8` across model defaults,
  `policy_from_dict()`, `default_policy.json`, and `src/multirag/privacy/README.md`.

---

## 5. Member 3 Accounting & Knowledge Graph Contracts (`src/multirag/accounting/`)

Three modular subpackages (re-exported via `multirag.accounting` for backward
compatibility). **Zero imports from `multirag.entities`.** Single-writer
JSONL stores; **no multi-file or cross-store transactional atomicity** is
claimed. **No formal `(ε, δ)-DP` guarantees.**

### Distinct responsibilities

| Component | Package & Default Path | Persisted Files | Authoritative Role |
|---|---|---|---|
| **Document-Level Privacy Ledger** | `src/multirag/accounting/document_ledger/` → `data/artifacts/document_ledger/` | `document_exposure_events.jsonl`, `document_exposure_state.jsonl`, `manifest.json` | Commit point for screened disclosure events (`ScreeningResult.disclosure_records` **only**; never raw `PolicyDecision`, transformed values, or text). Tracks per-`(dataset_version, document_id)` state. |
| **Entity-Level Privacy Ledger** | `src/multirag/accounting/entity_ledger/` → `data/artifacts/entity_ledger/` | `entity_exposure_events.jsonl`, `entity_exposure_state.jsonl`, `manifest.json` | Projects committed `DocumentExposureEvent`s via read-only `EntityAttributionResolver` (`(dataset_version, source_record_id, source_attribute) -> EntityOccurrence`). Strictly partitions `CONFIRMED` (`entity_id`), `PROVISIONAL` (`entity_id`), `AMBIGUOUS` (`occurrence_id`), `UNLINKED` (`occurrence_id`); excludes `UNATTRIBUTED` from state. |
| **Knowledge Graph** | `src/multirag/accounting/graph/` → `data/artifacts/knowledge_graph/` | `graph_nodes.jsonl`, `graph_edges.jsonl`, `manifest.json` | Read-only structural provenance graph built once and loaded into memory. Stores **no** raw clinical values, patient names, chunk text, or exposure counters. |

Key API contracts:
- **Document Ledger:** `DocumentPrivacyLedger(store, *, cost_model=None, clock=None, source_attribution_mode="conservative_literal_match")`; `record_screening_result(screening_result, *, dataset_version, idempotency_key, session_id=None, turn_id=None, recorded_at=None)`; `get_document_state(document_id, *, dataset_version)`; `get_exposure_context(document_id, *, dataset_version, entity_exposure=0.0, turn_count=0)`; `get_history(...)`; `list_states(...)`; `rebuild_states()`; `load_manifest()`. Default cost model: `ZeroExposureCostModel` (returns `0.0`).
- **Entity Ledger:** `EntityPrivacyLedger(store, resolver, *, cost_model=None, clock=None)`; `record_document_events(document_events, *, recorded_at=None)`; `replay_from_document_store(document_store, *, full_replay=False, recorded_at=None)`; `get_entity_state(entity_id, *, dataset_version)` (`CONFIRMED` only); `get_provisional_state(entity_id, *, dataset_version)` (`PROVISIONAL` only); `get_occurrence_state(occurrence_id, *, dataset_version, link_status)` (`AMBIGUOUS` or `UNLINKED` only); `get_history(...)`; `list_states(...)`; `rebuild_states(...)`; `load_manifest()`. *(Note: `get_exposure_context()` does **not** exist yet on `EntityPrivacyLedger`.)*
- **Entity Ledger attribution:** `JsonlEntityAttributionResolver` resolves exact occurrence ownership from persisted `entity_occurrences.jsonl` using `DEFAULT_ATTRIBUTE_ALIASES` (no fuzzy matching). Fails closed with `EntityGenerationError` on version/manifest mismatch. Never infers ownership from `DisclosureRecord.entity_ids` or `DocumentExposureEvent.entity_ids`.
- **Knowledge Graph:**
  - 5 `NodeType`s: `SOURCE_RECORD`, `DOCUMENT`, `CHUNK`, `ENTITY_OCCURRENCE`, `CANONICAL_ENTITY`.
  - 5 `EdgeType`s: `GENERATES`, `CONTAINS`, `HAS_OCCURRENCE`, `LINKED_TO`, `MENTIONS_OCCURRENCE`.
  - Node IDs: `{NodeType.value}:{raw_id}`. Edge IDs: `EDGE_{SHA256[:20]}`.
  - Enforces `FORBIDDEN_PROPERTY_KEYS`, zero `PATIENT` canonical nodes, zero `AMBIGUOUS`/`UNLINKED` `LINKED_TO` edges, and `CONFIRMED`/`PROVISIONAL` isolation (`validate_graph_invariants()`).
  - Read APIs (`KnowledgeGraph`): `get_node`, `neighbors`, `occurrences_for_entity`, `source_records_for_entity`, `documents_for_entity`, `chunks_for_entity`, `entities_for_document`, `entities_for_chunk`, `co_occurring_entities` (labeled `is_inferred=True`, `relationship_kind="co_occurs_in_source_record"`), `get_privacy_overlay`.
  - Lifecycle: build once explicitly via `python -m multirag.accounting.graph.graph_builder`; load at startup via `load_knowledge_graph(...)` (never silently rebuilds).

*(For end-to-end wiring patterns, cross-entity exposure mixing guards, and
recovery semantics, see [rag-integration-guide.md](rag-integration-guide.md).)*

---

## 6. Member 4 Proposed Contracts (NOT IMPLEMENTED)

`src/multirag/conversation/`, `src/multirag/generation/`, and
`src/multirag/pipeline/` are currently docstring stubs only. The shapes below
remain **proposed** until Member 4 aligns them with Members 1–3:

```text
TurnRequest (PROPOSED):
  query: str
  conversation_id: str

TurnResponse (PROPOSED):
  answer: str
  action: str
  document_ids: list[str]
  entity_ids: list[str]
```

*(Note: `DocumentExposureEvent` and `EntityExposureEvent` already reserve
optional `session_id: str | None` and `turn_id: str | None` fields ready to
accept Member 4's identifiers once frozen.)*

---

## 7. Data Handling & Versioning Notes

- All generated data and runtime directories (`data/raw/`, `data/processed/`,
  `data/artifacts/`) are Git-ignored and must remain local.
- Never commit raw CSV files, chunk text, manifests containing patient-like
  data, embeddings, or vector indexes. Aggregate counts and ID formats are safe
  to share in documentation.
- Do not mix artifacts from different dataset versions or CSV snapshots;
  `build_entity_document_index(..., strict=True)`, `JsonlEntityAttributionResolver`,
  and `build_knowledge_graph()` reject mismatched record IDs/versions.
- Members should update this contract and obtain team agreement before freezing
  proposed shapes or changing existing field semantics.


## Needs to be addressed: (important)
The next step is to settle the per-attribute ownership contract with Member 2 before or during RAG integration, rather than rebuilding the attribution system.
