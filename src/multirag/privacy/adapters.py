"""Adapters mapping Member 1 document/chunk objects into ``EvidenceItem``.

Uses structural duck-typing so ``multirag.privacy`` remains independent of
``multirag.data`` (no circular imports or hard coupling).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from .models import EvidenceItem, TECHNICAL_METADATA_KEYS


def _extract_provenance(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metadata.items()
        if key in TECHNICAL_METADATA_KEYS
    }


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def evidence_from_document(
    document: Any,
    *,
    attributes: Optional[Mapping[str, Any]] = None,
    entity_ids: Tuple[str, ...] = (),
    chunk_id: Optional[str] = None,
    expected_attributes: Tuple[str, ...] = (),
    missing_attributes: Tuple[str, ...] = (),
) -> EvidenceItem:
    """Build an ``EvidenceItem`` from a ``HealthcareDocument`` or ``DocumentChunk``.

    Clinical/source attributes must be passed explicitly via ``attributes``
    (for example ``record.fields``). Technical provenance metadata is preserved
    in ``EvidenceItem.metadata`` and never promoted to clinical attributes.
    If ``attributes`` is omitted, ``PolicyDecision`` will fail closed to
    ``ABSTAIN`` during evaluation.
    """
    raw_metadata = getattr(document, "metadata", {}) or {}
    tech_metadata = _extract_provenance(raw_metadata)
    doc_id = str(getattr(document, "document_id"))
    resolved_chunk_id = (
        chunk_id
        or _optional_str(getattr(document, "chunk_id", None))
        or _optional_str(tech_metadata.get("chunk_id"))
    )
    resolved_source_record_id = _optional_str(tech_metadata.get("source_record_id"))
    resolved_patient_id = _optional_str(tech_metadata.get("patient_id"))
    resolved_attrs: Mapping[str, Any] = {} if attributes is None else dict(attributes)
    clean_expected = tuple(
        dict.fromkeys(
            attr for attr in expected_attributes if attr not in TECHNICAL_METADATA_KEYS
        )
    )
    clean_missing = tuple(
        dict.fromkeys(
            attr for attr in missing_attributes if attr not in TECHNICAL_METADATA_KEYS
        )
    )

    return EvidenceItem(
        document_id=doc_id,
        chunk_id=resolved_chunk_id,
        source_record_id=resolved_source_record_id,
        patient_id=resolved_patient_id,
        entity_ids=tuple(entity_ids),
        text=str(getattr(document, "text", "")),
        metadata=tech_metadata,
        attributes=resolved_attrs,
        expected_attributes=clean_expected,
        missing_attributes=clean_missing,
    )


def evidence_from_chunk(
    attributed_chunk: Any,
    *,
    record_fields: Optional[Mapping[str, Any]] = None,
    entity_ids: Tuple[str, ...] = (),
) -> EvidenceItem:
    """Build an ``EvidenceItem`` from Member 1's ``AttributedDocumentChunk``.

    Maps only the chunk's owning ``source_attributes`` from ``record_fields``
    into ``EvidenceItem.attributes`` while preserving full technical provenance.
    Technical provenance keys (``TECHNICAL_METADATA_KEYS``) are excluded from
    ``expected_attributes`` and ``missing_attributes``. Any declared expected
    attribute absent from ``record_fields`` is recorded in
    ``missing_attributes`` so policy evaluation fails closed to ``ABSTAIN``.
    If ``record_fields`` is omitted (or none of the owning attributes exist),
    ``attributes`` is left empty so policy evaluation fails closed to ``ABSTAIN``.
    """
    chunk = getattr(attributed_chunk, "chunk", attributed_chunk)
    raw_source_attributes = tuple(getattr(attributed_chunk, "source_attributes", None) or ())
    expected_attrs = tuple(
        dict.fromkeys(
            attr for attr in raw_source_attributes if attr not in TECHNICAL_METADATA_KEYS
        )
    )

    chunk_attrs: dict[str, Any] = {}
    missing_attrs: list[str] = []
    if record_fields is not None:
        for attr_name in expected_attrs:
            if attr_name in record_fields:
                chunk_attrs[attr_name] = record_fields[attr_name]
            else:
                missing_attrs.append(attr_name)
    else:
        missing_attrs = list(expected_attrs)

    return evidence_from_document(
        chunk,
        attributes=chunk_attrs,
        entity_ids=entity_ids,
        chunk_id=_optional_str(getattr(chunk, "chunk_id", None)),
        expected_attributes=expected_attrs,
        missing_attributes=tuple(missing_attrs),
    )
