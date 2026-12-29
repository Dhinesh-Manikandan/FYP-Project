"""Entity-Level Privacy Ledger subpackage (Phase 5A-5D).

Provides application-level exposure tracking and audit accounting per
canonical/provisional/occurrence entity bucket.
NOT a formal Differential Privacy implementation; provides NO (epsilon, delta)-DP
guarantees.
"""

from .attribution import (
    EntityAttributionResolver,
    EntityGenerationError,
    InMemoryEntityAttributionResolver,
    JsonlEntityAttributionResolver,
)
from .entity_ledger import EntityPrivacyLedger
from .models import (
    AGGREGATED_ENTITY_STATUSES,
    DEFAULT_ATTRIBUTE_ALIASES,
    ENTITY_LINK_STATUSES,
    ENTITY_TYPES,
    LINK_METHODS,
    OCCURRENCE_ONLY_STATUSES,
    RESOLUTION_STATUSES,
    UNATTRIBUTED_METADATA_COLUMNS,
    AttributeEntityAttribution,
    EntityExposureEvent,
    EntityExposureState,
    EntityLedgerManifest,
    derive_entity_event_id,
)
from .storage import (
    DEFAULT_ENTITY_LEDGER_DIR,
    ENTITY_EVENTS_FILENAME,
    ENTITY_MANIFEST_FILENAME,
    ENTITY_STATES_FILENAME,
    EntityLedgerStore,
    JsonlEntityLedgerStore,
    fold_entity_events_to_states,
)

__all__ = [
    "AGGREGATED_ENTITY_STATUSES",
    "AttributeEntityAttribution",
    "DEFAULT_ATTRIBUTE_ALIASES",
    "DEFAULT_ENTITY_LEDGER_DIR",
    "ENTITY_EVENTS_FILENAME",
    "ENTITY_LINK_STATUSES",
    "ENTITY_MANIFEST_FILENAME",
    "ENTITY_STATES_FILENAME",
    "ENTITY_TYPES",
    "EntityAttributionResolver",
    "EntityExposureEvent",
    "EntityExposureState",
    "EntityGenerationError",
    "EntityLedgerManifest",
    "EntityLedgerStore",
    "EntityPrivacyLedger",
    "InMemoryEntityAttributionResolver",
    "JsonlEntityAttributionResolver",
    "JsonlEntityLedgerStore",
    "LINK_METHODS",
    "OCCURRENCE_ONLY_STATUSES",
    "RESOLUTION_STATUSES",
    "UNATTRIBUTED_METADATA_COLUMNS",
    "derive_entity_event_id",
    "fold_entity_events_to_states",
]
