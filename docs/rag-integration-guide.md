# RAG Integration Guide

This document is the integration blueprint for wiring the already-implemented
**Knowledge Graph**, **Document Privacy Ledger**, **Entity Privacy Ledger**,
and **Privacy Policy** into the future end-to-end Multi-RAG pipeline.

> **Status:** Blueprint only. The RAG orchestration pipeline, conversation
> manager, and LLM generation layer are **not implemented yet**. No existing
> module contracts are modified by this guide.
>
> **Differential Privacy clarification:** All exposure scores, thresholds, and
> reserved epsilon/budget fields described here are **application-level privacy
> controls and audit tracking**, NOT formal Differential Privacy (`(ε, δ)-DP`)
> mechanisms or mathematical privacy guarantees.

---

## 1. Current Implementation Status

| Package | Owner | Status | Key Available Interfaces |
|---|---|---|---|
| `src/multirag/data/` | Member 1 | **Implemented** | `iter_records()`, `record_to_document()`, `chunk_record()`, `build_dataset()` |
| `src/multirag/retrieval/` | Member 1 | **Implemented (baseline)** | `BM25Retriever`, `FaissVectorIndex`, `HybridRetriever`, `SentenceTransformerEmbedder`, `BaselineRAG` |
| `src/multirag/privacy/` | Member 2 | **Implemented** | `PrivacyPolicy`, `load_policy()`, `evidence_from_document()`, `evidence_from_chunk()`, `screen_response()`, `EntityLinkStatus`, `DisclosureRecord`, `PolicyDecision`, `ScreeningResult` |
| `src/multirag/entities/` | Member 3 | **Implemented** | `run_entity_extraction_pipeline()`, `JsonlEntityStore`, `EntityDocumentIndex`, `build_entity_document_index()`, `cli.py` |
| `src/multirag/accounting/document_ledger/` | Member 3 | **Implemented (Phase 4A–4C)** | `DocumentPrivacyLedger`, `JsonlDocumentLedgerStore`, `DocumentExposureEvent`, `DocumentExposureState`, `ExposureCostModel`, `ZeroExposureCostModel`, `DEFAULT_DOCUMENT_LEDGER_DIR` |
| `src/multirag/accounting/entity_ledger/` | Member 3 | **Implemented (Phase 5A–5D)** | `EntityPrivacyLedger`, `JsonlEntityLedgerStore`, `JsonlEntityAttributionResolver`, `AttributeEntityAttribution`, `EntityExposureEvent`, `EntityExposureState`, `DEFAULT_ENTITY_LEDGER_DIR` |
| `src/multirag/accounting/graph/` | Member 3 | **Implemented (Stages 6A–6D)** | `KnowledgeGraph`, `JsonlGraphStore`, `build_knowledge_graph()`, `build_and_save_knowledge_graph()`, `load_knowledge_graph()` |
| `src/multirag/conversation/` | Member 4 | **Stub only** | Docstring stub (`__init__.py`) — history & query rewriting pending |
| `src/multirag/generation/` | Shared | **Stub only** | Docstring stub (`__init__.py`) — LLM wrapper pending |
| `src/multirag/pipeline/` | Member 4 / Integration | **Stub only** | Docstring stub (`__init__.py`) — end-to-end orchestration pending |

> **Current baseline:** `185` passing tests across `accounting`, `entities`,
> `data`, and `privacy` (with `tests/test_retrieval.py` and
> `tests/test_package_structure.py` excluded when `numpy` is not installed).

---

## 2. Artifact and Runtime Paths

See root [README.md](../README.md#data-preparation-and-artifact-generation) for
the exact generation commands and execution order.

| Component | Path | Creation / Lifecycle |
|---|---|---|
| Raw CSV input | `data/raw/healthcare_dataset.csv` | Placed manually (Git-ignored) |
| Processed docs & chunks | `data/processed/` | Generated once via `python -m multirag.data.build` |
| Entity artifacts | `data/artifacts/entities/` | Generated once via `python -m multirag.entities.cli export` |
| Previous entity backup | `data/artifacts/entities_backup/` | Auto-rotated by `cli export` (2nd+ run) |
| Knowledge Graph | `data/artifacts/knowledge_graph/` | Built once via `python -m multirag.accounting.graph.graph_builder` |
| Document Privacy Ledger | `data/artifacts/document_ledger/` | Lazy — created on first committed event write |
| Entity Privacy Ledger | `data/artifacts/entity_ledger/` | Lazy — created on first projected event write |

All generated and runtime directories are Git-ignored and must stay local.

---

## 3. End-to-End Integration Architecture

### Startup lifecycle (once per application process)

1. Load `PrivacyPolicy` via `load_policy()`.
2. Load the persisted `KnowledgeGraph` via `load_knowledge_graph(...)` with
   `expected_dataset_version` and `expected_source_entity_generated_at`.
   **Never rebuild the Knowledge Graph per request.**
3. Initialize `JsonlDocumentLedgerStore()` and `DocumentPrivacyLedger`.
4. Initialize `JsonlEntityAttributionResolver("data/artifacts/entities", dataset_version=...)`
   (pinned to the matching entity generation), `JsonlEntityLedgerStore()`, and
   `EntityPrivacyLedger`.
5. Optionally run `ent_ledger.replay_from_document_store(doc_store)` on startup
   to catch up any unprojected events after a prior crash/interruption.

### Per-turn execution flow

```mermaid
flowchart TD
    Q["User Query (conversation_id, turn_id)"] --> RET["1. Initial Retrieval (BM25 / FAISS / Hybrid)"]
    RET --> KG["2. KnowledgeGraph Expansion (in-memory)"]
    KG --> DEDUP["3. Deduplicate Chunks by chunk_id"]
    DEDUP --> EV["4. Construct EvidenceItem for Every Chunk"]
    EV --> CTX["5. Enrich Context (Doc Ledger + Entity Ledger)"]
    CTX --> POL["6. PrivacyPolicy.evaluate_evidence()"]
    POL --> ASM["7. Assemble LLM Context (released_text only; drop ABSTAIN)"]
    ASM --> GEN["8. LLM Generation"]
    GEN --> SCR["9. screen_response() (ALL decisions)"]
    SCR --> DL["10. DocumentPrivacyLedger.record_screening_result()"]
    DL --> EL["11. EntityPrivacyLedger.replay_from_document_store()"]
    SCR --> OUT["User Response"]
```

---

## 4. Component Integration Contracts

### 4.1 Startup Initialization

```python
from multirag.accounting import (
    DocumentPrivacyLedger,
    EntityPrivacyLedger,
    JsonlDocumentLedgerStore,
    JsonlEntityAttributionResolver,
    JsonlEntityLedgerStore,
)
from multirag.accounting.graph import load_knowledge_graph
from multirag.entities import JsonlEntityStore
from multirag.privacy import load_policy

DATASET_VERSION = "2"

policy = load_policy()

entity_store = JsonlEntityStore("data/artifacts/entities")
entity_manifest = entity_store.load_manifest()

# Load persisted Knowledge Graph once and reuse in memory for all queries.
kg = load_knowledge_graph(
    "data/artifacts/knowledge_graph",
    expected_dataset_version=DATASET_VERSION,
    expected_source_entity_generated_at=entity_manifest.generated_at,
    expected_schema_version="1.0.0",
)

# Initialize ledgers (lazy directory creation on first write).
doc_store = JsonlDocumentLedgerStore()  # data/artifacts/document_ledger
doc_ledger = DocumentPrivacyLedger(doc_store)

ent_resolver = JsonlEntityAttributionResolver(
    "data/artifacts/entities",
    dataset_version=DATASET_VERSION,
    expected_schema_version=entity_manifest.schema_version,
    expected_generated_at=entity_manifest.generated_at,
)
ent_store = JsonlEntityLedgerStore()    # data/artifacts/entity_ledger
ent_ledger = EntityPrivacyLedger(ent_store, ent_resolver)

# Safe idempotent catch-up in case a previous process stopped mid-projection.
ent_ledger.replay_from_document_store(doc_store)
```

### 4.2 Knowledge Graph Queries and Read-Only Privacy Overlay

Use `KnowledgeGraph` purely from memory (`load_knowledge_graph()` guarantees no
disk reads during query calls):

- `kg.documents_for_entity(entity_id)` → `tuple[str, ...]`
- `kg.chunks_for_entity(entity_id)` → `tuple[str, ...]`
- `kg.occurrences_for_entity(entity_id)` → `tuple[GraphNode, ...]`
- `kg.source_records_for_entity(entity_id)` → `tuple[str, ...]`
- `kg.entities_for_document(document_id, link_status=...)` → `tuple[GraphNode, ...]`
- `kg.entities_for_chunk(chunk_id, link_status=...)` → `tuple[GraphNode, ...]`
- `kg.co_occurring_entities(entity_id, link_status=...)` → `tuple[CoOccurrenceRelation, ...]`
  (always marked `is_inferred=True`, `relationship_kind="co_occurs_in_source_record"`).
- `kg.get_privacy_overlay(node_id, document_ledger=doc_ledger, entity_ledger=ent_ledger)`:
  - `DOCUMENT` → `doc_ledger.get_document_state(document_id, dataset_version=...)`
  - `CANONICAL_ENTITY` (`CONFIRMED`) → `ent_ledger.get_entity_state(...)`
  - `CANONICAL_ENTITY` (`PROVISIONAL`) → `ent_ledger.get_provisional_state(...)`
  - `ENTITY_OCCURRENCE` (`AMBIGUOUS` / `UNLINKED`) → `ent_ledger.get_occurrence_state(...)`

**Verified `EntityPrivacyLedger` read APIs** (`src/multirag/accounting/entity_ledger/entity_ledger.py`):
- `get_entity_state(entity_id, *, dataset_version) -> EntityExposureState` — `CONFIRMED` canonical entities only; returns `EntityExposureState.empty(...)` if unseen.
- `get_provisional_state(entity_id, *, dataset_version) -> EntityExposureState` — `PROVISIONAL` entities only; returns empty state if unseen.
- `get_occurrence_state(occurrence_id, *, dataset_version, link_status) -> EntityExposureState` — **implemented** (lines 338–364). Accepts `link_status` of `"AMBIGUOUS"` or `"UNLINKED"` only (raises `ValueError` otherwise); returns `EntityExposureState.empty(..., entity_id=None)` if unseen, never `None`.
- `get_history(*, entity_id=None, dataset_version=None, link_status=None, occurrence_id=None, released_only=False) -> tuple[EntityExposureEvent, ...]` — audit history query.
- `list_states(*, dataset_version=None, link_status=None) -> tuple[EntityExposureState, ...]` — materialized states query.
- *(Not yet implemented:)* `EntityPrivacyLedger` has **no** `get_exposure_context()` convenience helper (only `DocumentPrivacyLedger.get_exposure_context()` exists).

The Knowledge Graph stores **no** exposure values, raw clinical values, patient
names, or chunk prose. Do not mutate graph nodes to attach exposure scores.

### 4.3 Graph Expansion and Mandatory Privacy Enforcement

The Knowledge Graph is strictly a **discovery and relationship-expansion
mechanism**, never a shortcut past privacy controls.

**Mandatory rule:** Every graph-derived chunk must undergo the exact same
evidence construction, Document/Entity Ledger exposure-context enrichment, and
`PrivacyPolicy.evaluate_evidence()` evaluation as an initially retrieved chunk.

Expected expansion flow in the future pipeline:
1. Run initial RAG retrieval (`BM25Retriever`, `FaissVectorIndex`, or `HybridRetriever`).
2. Expand related `DOCUMENT`, `CHUNK`, and entity nodes via `KnowledgeGraph`
   (e.g., `chunks_for_entity()`, `documents_for_entity()`, `co_occurring_entities()`).
3. Collect all candidate chunks — both initially retrieved and graph-derived.
4. **Deduplicate by `chunk_id`** before evidence construction and policy
   evaluation, preserving origin metadata (`"initial"`, `"graph_expanded"`, or
   `"both"`) and never losing the highest retrieval rank when chunks overlap.
5. Build an `EvidenceItem` for **every** unique chunk (using its owning
   `source_attributes` and `record_fields`; never skip graph-derived chunks).
6. Enrich **every** chunk with Document Ledger and Entity Ledger historical
   context (Section 4.4).
7. Evaluate **every** chunk through `PrivacyPolicy.evaluate_evidence()`. Only
   approved/appropriately transformed `PolicyDecision` outputs may proceed to
   LLM context assembly (Section 4.5).

### 4.4 Evidence Construction and Combined Exposure Context

> **Architectural decision:** Entity Ledger integration must **not** be deferred
> until numeric exposure-cost rules are finalized. Structural attribution,
> link-status context, and partitioned ledger state are usable today while
> numeric `document_exposure` / `entity_exposure` remain `0.0` under
> `ZeroExposureCostModel`.

Construct `EvidenceItem` via `evidence_from_chunk(attributed_chunk, record_fields=..., entity_ids=...)`
(or `evidence_from_document()` for full documents). Clinical values go in
`attributes`; technical IDs stay in `metadata` (`TECHNICAL_METADATA_KEYS`).
Missing declared attributes trigger fail-closed `ABSTAIN` with rule
`incomplete_clinical_attributes_fail_closed` and `is_audit_complete=False`.

**Preventing cross-entity exposure mixing:**
- Inside `EntityPrivacyLedger`, state is strictly partitioned by
  `(dataset_version, link_status, state_key)` — `CONFIRMED` (`entity_id`),
  `PROVISIONAL` (`entity_id`), `AMBIGUOUS` (`occurrence_id`), and `UNLINKED`
  (`occurrence_id`). `UNATTRIBUTED` events never enter state.
- At query time, **do NOT blindly union `released_attributes` across unrelated
  entity IDs or occurrences into one flat `ExposureContext.previously_disclosed_attributes`
  set**. Merging prior releases from a shared vocabulary concept (only 6
  `CONFIRMED` diagnoses exist across 55,500 rows) or from colliding patient
  occurrences would falsely trigger combination rules as if unrelated records
  belonged to the same patient.
- Seed `ExposureContext.previously_disclosed_attributes` from
  **`doc_state.released_attributes` only** (same document), and hold entity and
  occurrence states in separate per-ID dictionaries for audit/status checks:

```python
from multirag.accounting.graph import EdgeType
from multirag.privacy import EntityLinkStatus, ExposureContext

doc_state = doc_ledger.get_document_state(
    evidence.document_id,
    dataset_version=DATASET_VERSION,
)

# Keep Entity Ledger state strictly partitioned per ID and link status.
confirmed_states = {}
provisional_states = {}
occurrence_states = {}
entity_link_statuses: dict[str, EntityLinkStatus] = {}

if evidence.chunk_id is not None:
    for ent_node in kg.entities_for_chunk(evidence.chunk_id):
        eid = ent_node.raw_id
        status_str = ent_node.properties["link_status"]
        entity_link_statuses[eid] = EntityLinkStatus(status_str)
        if status_str == "CONFIRMED":
            confirmed_states[eid] = ent_ledger.get_entity_state(
                eid, dataset_version=DATASET_VERSION
            )
        elif status_str == "PROVISIONAL":
            provisional_states[eid] = ent_ledger.get_provisional_state(
                eid, dataset_version=DATASET_VERSION
            )

    # Occurrence-level history for AMBIGUOUS / UNLINKED mentions (e.g. PATIENT).
    for occ_node in kg.neighbors(
        f"CHUNK:{evidence.chunk_id}",
        edge_type=EdgeType.MENTIONS_OCCURRENCE,
        direction="out",
    ):
        occ_status = occ_node.properties["link_status"]
        if occ_status in ("AMBIGUOUS", "UNLINKED"):
            occurrence_states[occ_node.raw_id] = ent_ledger.get_occurrence_state(
                occ_node.raw_id,
                dataset_version=DATASET_VERSION,
                link_status=occ_status,
            )

# Build ExposureContext using existing fields only.
# - Seed previously_disclosed_attributes from doc_state ONLY (no cross-entity mixing).
# - Leave link_status=None for mixed-status chunks (avoids unsafe blanket escalation
#   per Phase 2.1).
# - Keep confirmed_states / provisional_states / occurrence_states available for
#   auditing and future per-attribute/per-entity scoring once contracts are approved.
ctx = ExposureContext(
    document_exposure=doc_state.cumulative_exposure,  # 0.0 under ZeroExposureCostModel
    entity_exposure=0.0,                              # 0.0 until numeric cost rules approved
    turn_count=turn_index,
    previously_disclosed_attributes=doc_state.released_attributes,
    link_status=None,
    entity_link_statuses=entity_link_statuses,
)
```

**Entity Ledger vs. Privacy Policy (responsibility boundary):**

| Concern | `EntityPrivacyLedger` (Member 3) | `PrivacyPolicy` (Member 2) |
|---|---|---|
| **Role** | Persistent historical exposure projection & audit store | Stateless, deterministic per-turn policy evaluator |
| **Inputs** | Committed `DocumentExposureEvent` records + read-only `EntityAttributionResolver` | One `EvidenceItem` + one `ExposureContext` |
| **State ownership** | Owns `entity_exposure_events.jsonl`, `entity_exposure_state.jsonl`, and `manifest.json` | Owns zero persistent state; reads `default_policy.json` rules |
| **Outputs** | Partitioned `EntityExposureState` (`CONFIRMED`, `PROVISIONAL`, `AMBIGUOUS`, `UNLINKED`) and audit events | `PolicyDecision` (`ALLOW`, `GENERALIZE`, `REDACT`, `ABSTAIN`, `released_text`, `protected_values`, `disclosure_records`) |
| **Must NOT do** | Evaluate sensitivity rules, transform text, screen responses, or invent patient identity | Persist disclosure history, calculate cumulative historical ledgers, or infer entity attribution |

*(Note: `DocumentPrivacyLedger.get_exposure_context()` remains available for
document-only callers, but the full pipeline should construct `ExposureContext`
as shown above so `entity_link_statuses` and partitioned entity states are
preserved.)*

### 4.5 Policy Evaluation, Multi-Evidence LLM Context, and Response Screening

Verified `REDACT` behavior (`src/multirag/privacy/policy.py`,
`src/multirag/privacy/transformations.py`):
- `PolicyDecision.action` is the **strictest** action across all attributes in
  the evidence item. When one attribute (e.g. `Name`) is redacted while other
  attributes remain `ALLOW` or `GENERALIZE`, `decision.action` is
  `PrivacyAction.REDACT`.
- `transform_attribute_value()` replaces redacted attributes with
  `rule.redaction_token` (e.g. `[REDACTED_NAME]`), and
  `scrub_text_with_replacements()` removes original `REDACT` and `GENERALIZE`
  values from `decision.released_text` longest-match-first.
- `decision.released_text` therefore remains safe to pass to the LLM unless
  post-transform `sufficiency < min_sufficiency`, in which case `policy.py`
  escalates the entire decision to `PrivacyAction.ABSTAIN`.
- `decision.protected_values` retains `(canonical_name, original_val, action)`
  for every `GENERALIZE`, `REDACT`, and `ABSTAIN` attribute so
  `screen_response()` blocks any leak restoration.

Multi-evidence LLM context assembly steps:
1. Evaluate every unique candidate chunk individually:
   `decision = policy.evaluate_evidence(evidence, ctx)`.
2. Filter to releasable decisions only:
   - **Exclude** every decision where `decision.action == PrivacyAction.ABSTAIN`
     (its `released_text` is `policy.abstain_message`, not evidence content).
   - **Retain** `ALLOW`, `GENERALIZE`, and `REDACT` decisions **strictly** via
     their scrubbed `decision.released_text`.
3. Assemble the final LLM context exclusively by combining each retained
   decision's `released_text` with minimal non-sensitive provenance tags
   (`document_id`, `chunk_id`).
4. Pass that approved context — and nothing else from retrieval — to the LLM.
5. Pass **all** evaluated `decisions` (including `ABSTAIN` decisions) into
   `screen_response(draft_text, decisions, policy)`.
   - Phase 3.1 clears `transformed_value=None` on `ALLOW` records inside
     `screening.disclosure_records` while preserving `released_in_response` and
     all provenance IDs.
   - Always pass `screening` (never raw `PolicyDecision`) to the Document Ledger.

**Explicitly prohibited during LLM context construction:**
- Passing original `DocumentChunk.text` or `EvidenceItem.text` to the LLM after policy evaluation.
- Reintroducing raw chunk text while merging, deduplicating, or summarizing multiple evidence items.
- Including attributes that were redacted, generalized to placeholders, or excluded by `ABSTAIN`.
- Bypassing `PolicyDecision` for graph-expanded chunks or fallback context formatting.

### 4.6 Recording Events in Both Ledgers

```python
# 1. Commit screened disclosure records to the authoritative Document Ledger.
#    idempotency_key must be stable across retries of the same turn/response.
doc_events = doc_ledger.record_screening_result(
    screening,
    dataset_version=DATASET_VERSION,
    idempotency_key=f"{conversation_id}:{turn_id}",
    session_id=conversation_id,
    turn_id=turn_id,
)

# 2. Project committed DocumentExposureEvents into the Entity Ledger.
#    Uses last_document_sequence_number watermark; safe to replay full log.
ent_events = ent_ledger.replay_from_document_store(doc_store)
```

> **Cross-ledger failure semantics:** The two JSONL stores do **not** provide
> multi-store transactional atomicity. `DocumentPrivacyLedger` is always the
> commit point. If step 2 fails after step 1 succeeds, do **not** re-commit
> step 1 with a new key; simply re-run `ent_ledger.replay_from_document_store(doc_store)`
> to catch up with zero duplicates.

---

## 5. Non-Negotiable Invariants

Future pipeline code **must** uphold all of the following:

1. **No canonical `PATIENT` identity:** `PATIENT` occurrences always have
   `entity_id=None` (`UNLINKED` or `AMBIGUOUS`). Never merge rows by `Name`.
2. **Concept vs. patient exposure:** The 16 `CONFIRMED` canonical entities
   (`DIAGNOSIS`, `MEDICATION`, `INSURANCE_PROVIDER`) represent vocabulary-level
   concepts, not individual patients. Never report them as patient exposure.
3. **Strict link-status isolation:**
   - `CONFIRMED` → `ent_ledger.get_entity_state()` only.
   - `PROVISIONAL` (`DOCTOR`, `HOSPITAL`, OOV) → `ent_ledger.get_provisional_state()` only.
   - `AMBIGUOUS` / `UNLINKED` → occurrence-level only (`get_occurrence_state()`).
   - `UNATTRIBUTED` (the 9 non-entity metadata columns: `Age`, `Gender`,
     `Blood Type`, `Date of Admission`, `Discharge Date`, `Room Number`,
     `Admission Type`, `Billing Amount`, `Test Results`, plus unresolved rows)
     → event log only; never enters entity state.
4. **No cross-entity exposure mixing:** Never flatten `released_attributes` from
   unrelated entities or occurrences into one shared `ExposureContext`.
5. **Never infer attribute ownership from `entity_ids`:** `DisclosureRecord.entity_ids`
   and `DocumentExposureEvent.entity_ids` are evidence-level associations. Only
   `JsonlEntityAttributionResolver` establishes attribute-to-entity ownership.
6. **Actual release vs. policy evaluation:** Unused `ALLOW` / `GENERALIZE`
   (`released_in_response=False`) and blocked `REDACT` / `ABSTAIN` events must
   never count as actual disclosures or enter `previously_disclosed_attributes`.
7. **Sensitive-value minimization:** Never persist raw values, patient names,
   `transformed_value`, concrete `GENERALIZE` bands, `original_text`, or
   `findings[*].matched_text` into either ledger or the Knowledge Graph.
8. **One source of truth per concern:**
   - Document disclosure events → `DocumentPrivacyLedger`.
   - Entity exposure projections → `EntityPrivacyLedger`.
   - Structural provenance relationships → `KnowledgeGraph`.
9. **Single-writer JSONL limitation:** Current JSONL stores are for
   single-writer local development and evaluation. Concurrent multi-user
   deployments require transactional database backends (e.g., PostgreSQL).

---

## 6. Known Limitations and Open Decisions Before Full RAG Rollout

| Item | Current State | Decision / Action Needed |
|---|---|---|
| **Entity Ledger `ExposureContext` helper** | No `EntityPrivacyLedger.get_exposure_context()` exists yet | Pipeline currently reads partitioned state directly (Section 4.4); optionally add a helper later. |
| **Per-attribute ownership on `ExposureContext`** | `entity_link_statuses` maps `entity_id -> status`, not `attribute -> entity_id` | Mixed-status chunks stay `link_status=None` (audit-only, no unsafe blanket escalation) until an attribute-to-entity contract exists on `EvidenceItem`. |
| **Numeric exposure cost model** | `ZeroExposureCostModel` returns `0.0` | Agree on per-action costs (`ALLOW`, `GENERALIZE`, `REDACT`, `ABSTAIN`), repeat-disclosure rule, score cap, decay, and budget enforcement before replacing `ZeroExposureCostModel`. |
| **Reserved DP/budget fields** | `n_ret`, `n_ctx`, `n_align`, `*_epsilon_used`, `normalized_exposure`, `remaining_budget` exist as inactive defaults | Keep inactive unless a mathematically specified DP mechanism and composition analysis are implemented. |
| **Release-detection accuracy** | Phase 3.1 uses conservative literal matching (`conservative_literal_match`) | Shared transformed values across docs can cause false positives; paraphrased leaks can cause false negatives. Evaluate before turning on numeric accumulation. |
| **Column-level chunk provenance** | `MENTIONS_OCCURRENCE` uses `chunk_attributes.jsonl` (`provenance_basis="chunk_attribute"`) | Not character-level spans; document clearly if fine-grained highlighting is needed later. |
| **`StorageManifest.dataset_version`** | Not stored in entity `manifest.json` | Mitigated via `healthcare-v{version}-row-\d+` prefix validation; optionally add `dataset_version: str | None = None` to `StorageManifest`. |
| **KG load time & RSS memory** | `~54.9s` load, `~1.75 GB` RSS on live `579,733`-node / `1,054,500`-edge graph | Acceptable for desktop/server dev; consider skipping duplicate invariant check on trusted loads and compacting adjacency if memory-constrained. |
| **Retriever/scaffold dependencies** | `numpy` / `sentence-transformers` needed for dense FAISS & `test_retrieval.py` | Install `pip install -e ".[dev,embeddings]"` in the runtime environment. |
| **Alias list alignment** | `DEFAULT_ATTRIBUTE_ALIASES` omits 8 aliases from `default_policy.json` (fails closed) | Optional sync if direct non-canonical alias callers are added to the Entity Ledger. |
| **Watermark refresh on 0-new-event full replay** | Skips manifest write when `to_append` is empty | Safe/idempotent today; optionally update watermark after `full_replay=True` if `manifest.json` was lost and rebuilt. |
| **`runpy` `RuntimeWarning` on KG CLI** | Harmless warning on `python -m multirag.accounting.graph.graph_builder` | Optional cleanup via `__main__.py` or dedicated CLI script. |

---

## 7. Integration Checklist for RAG Pipeline Developers
- [ ] Validate startup dependencies and artifact compatibility: ensure the dataset version is consistent across processed data, entity artifacts, knowledge graph, and ledgers; load required components once at startup and fail clearly when required artifacts are missing or incompatible.
- [ ] Implement `src/multirag/conversation/` (history store, turn IDs, query rewriting).
- [ ] Implement `src/multirag/generation/` (LLM adapter consuming approved `PolicyDecision.released_text` only).
- [ ] Implement `src/multirag/pipeline/` wiring startup loading (Section 4.1) and per-turn flow (Sections 4.2–4.6).
- [ ] Ensure every chunk retrieved from `multirag.retrieval` resolves its `source_attributes` and `record_fields` cleanly for `evidence_from_chunk()` (never pass provenance-only metadata).
- [ ] Deduplicate initial + graph-expanded chunks by `chunk_id` and evaluate **every** unique chunk through `PrivacyPolicy.evaluate_evidence()` (never bypass privacy for graph-expanded chunks).
- [ ] Enrich `ExposureContext` with Document Ledger state and `entity_link_statuses` while keeping Entity Ledger states partitioned per ID/status (zero cross-entity `released_attributes` mixing).
- [ ] Assemble final LLM context exclusively from scrubbed `PolicyDecision.released_text` entries (exclude `ABSTAIN`, never reintroduce raw chunk text), and pass **all** evaluated decisions into `screen_response()`.
- [ ] Pass deterministic `idempotency_key=f"{conversation_id}:{turn_id}"` on every `record_screening_result()` call (preserving `disclosure_records` ordering on retries).
- [ ] Add end-to-end multi-turn integration tests covering: `ALLOW`/`GENERALIZE`/`REDACT`/`ABSTAIN`, early `ABSTAIN`, `PATIENT` `entity_id=None`, `PROVISIONAL` vs `CONFIRMED` isolation, zero cross-entity exposure mixing, crash catch-up via `replay_from_document_store()`, and zero sensitive data in persisted ledgers/graph.
- [ ] Integrate the numeric exposure cost model: Replace ZeroExposureCostModel with an agreed exposure cost model, defining per-action exposure deltas (ALLOW, GENERALIZE, REDACT, ABSTAIN) and repeat-disclosure behavior. Keep the zero-cost implementation until the cost rules are finalized.
- [ ] Wire policy attribute canonicalization: When calling EntityPrivacyLedger.build_attribute_contexts(), pass the existing Privacy Policy canonicalizer (e.g., lambda name: policy.get_attribute_rule(name)[0].name) so raw policy aliases resolve to canonical dataset attribute names before entity attribution lookup.
- [ ] Keep all existing Phase 1–6 tests green alongside the new pipeline tests.

---



## 8. Related Documents

- [README.md](../README.md) — setup, dataset acquisition, exact artifact generation commands, and troubleshooting.
- [docs/interfaces.md](interfaces.md) — shared cross-member data and handoff contracts.
- [docs/entity-schema.md](entity-schema.md) — entity extraction, normalization, linking, and storage schema.
- [src/multirag/privacy/README.md](../src/multirag/privacy/README.md) — sensitivity tiers, combination rules, fail-closed guarantees, and DP-MultiRAG attribution.

