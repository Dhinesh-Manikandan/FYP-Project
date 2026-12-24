# Shared Interfaces (to agree before implementation)

This file is the team contract for module integration. Update it through a
pull request whenever an interface changes. Keep shared data types independent
of a particular embedding, LLM or graph provider.

## IDs and record relationships

- `document_id`: stable identifier for one source record/document.
- `chunk_id`: stable identifier for one chunk, unique within the project.
- `patient_id`: optional; only populate when a source-supported or explicitly
  documented entity-linking decision exists.
- `entity_id`: normalized internal identifier; retain source/provenance and
  linking confidence.
- Do not use a display name as a unique identifier by default.

## Initial handoff shapes

These are conceptual shapes, not implemented models:

```text
Document:
  document_id: str
  text: str
  metadata: dict[str, scalar]
  patient_id: str | None

Chunk:
  chunk_id: str
  document_id: str
  text: str
  metadata: dict[str, scalar]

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

Members should add validated fields and Python types when implementing their
branch. Do not freeze field semantics until the dataset and downstream
requirements are checked.
