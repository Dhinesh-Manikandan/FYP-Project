"""Document-Level Privacy Ledger subpackage (Phase 4A-4C).

Provides application-level exposure tracking and audit accounting.
NOT a formal Differential Privacy implementation; provides NO (epsilon, delta)-DP
guarantees.
"""

from .document_ledger import DocumentPrivacyLedger
from .models import (
    BLOCKED_ACTIONS,
    DEFAULT_SOURCE_ATTRIBUTION_MODE,
    PERMITTED_ACTIONS,
    SCHEMA_VERSION,
    VALID_APPLIED_ACTIONS,
    DerivedStatePersistenceError,
    DocumentExposureEvent,
    DocumentExposureState,
    DocumentLedgerManifest,
    ExposureCostModel,
    IdempotencyConflictError,
    LedgerError,
    ZeroExposureCostModel,
    derive_event_id,
    normalize_utc_timestamp,
)
from .storage import (
    DEFAULT_DOCUMENT_LEDGER_DIR,
    EVENTS_FILENAME,
    MANIFEST_FILENAME,
    STATES_FILENAME,
    DocumentLedgerStore,
    JsonlDocumentLedgerStore,
    fold_events_to_states,
)

__all__ = [
    "BLOCKED_ACTIONS",
    "DEFAULT_DOCUMENT_LEDGER_DIR",
    "DEFAULT_SOURCE_ATTRIBUTION_MODE",
    "DerivedStatePersistenceError",
    "DocumentExposureEvent",
    "DocumentExposureState",
    "DocumentLedgerManifest",
    "DocumentLedgerStore",
    "DocumentPrivacyLedger",
    "EVENTS_FILENAME",
    "ExposureCostModel",
    "IdempotencyConflictError",
    "JsonlDocumentLedgerStore",
    "LedgerError",
    "MANIFEST_FILENAME",
    "PERMITTED_ACTIONS",
    "SCHEMA_VERSION",
    "STATES_FILENAME",
    "VALID_APPLIED_ACTIONS",
    "ZeroExposureCostModel",
    "derive_event_id",
    "fold_events_to_states",
    "normalize_utc_timestamp",
]
