"""Stable evidence card and fact identifiers, shared by data types and their stores."""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from recall.types import AtomicFact


def _canonical_key(key: object) -> str:
    """The key as a string in NFC. A key JSON spells unlike `str` is refused, so a stored mapping
    hashes to the identity it was accepted under."""
    if not isinstance(key, str) and json.dumps({key: 0}) != json.dumps({str(key): 0}):
        raise ValueError(f"a {type(key).__name__} mapping key is not valid provenance data")
    return unicodedata.normalize("NFC", key if isinstance(key, str) else str(key))


def canonical_mapping(
    value: Mapping[Any, object], canonical: Callable[[object], object]
) -> dict[str, object]:
    """`value` with its keys as strings in NFC, sorted, and its items through `canonical`.

    Raises ``ValueError`` for a key JSON spells unlike `str` (a boolean, None, a non-finite number)
    and for two keys that become one string.
    """
    items = {_canonical_key(key): item for key, item in value.items()}
    if len(items) != len(value):
        raise ValueError("provenance mapping keys collide as NFC strings")
    return {key: canonical(items[key]) for key in sorted(items)}


def _canonical(value: object) -> object:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return canonical_mapping(value, _canonical)
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"unsupported value in evidence-card content: {type(value).__name__}")


def card_payload(card: Any) -> dict[str, object]:
    """Return every evidence-card field included in its immutable identity.

    The payload includes chunk and source identity, validity and indexing times, tenant and
    generation identity, pipeline and corpus fingerprints, calibration and trust state, verdict,
    confidence, rank, relationship links, support references, structured facts, and schema version.
    It omits ``card_id`` so callers can derive that identifier from the payload.
    """
    return {
        "chunk_id": card.chunk_id,
        "source": card.source,
        "source_digest": card.source_digest,
        "valid_from": card.valid_from,
        "valid_until": card.valid_until,
        "first_indexed_at": card.first_indexed_at,
        "indexed_at": card.indexed_at,
        "tenant_id": card.tenant_id,
        "generation_id": card.generation_id,
        "pipeline_fingerprint": card.pipeline_fingerprint,
        "corpus_fingerprint": card.corpus_fingerprint,
        "calibration_id": card.calibration_id,
        "calibration_status": card.calibration_status,
        "trust_state": card.trust_state,
        "verdict": card.verdict,
        "confidence": card.confidence,
        "rank": card.rank,
        "supersession_links": card.supersession_links,
        "contradiction_links": card.contradiction_links,
        "support_refs": card.support_refs,
        "structured_facts": [fact.to_payload() for fact in card.structured_facts],
        "schema_version": card.schema_version,
    }


def card_id_for_payload(payload: Mapping[str, object]) -> str:
    """Return the immutable identifier for a card payload.

    Values are canonicalized before JSON encoding: strings use NFC, datetimes use
    ``isoformat()``, mapping keys follow ``canonical_mapping``, and lists and
    tuples both encode as lists. Strings, numbers, booleans, and ``None`` retain their
    values. Unsupported values raise ``TypeError``. The compact, sorted JSON text is encoded as
    UTF-8 and hashed with SHA-256. The identifier is ``card_`` followed by the first 32 lowercase
    hexadecimal characters of that digest. Equivalent representations that serialize to the same
    canonical JSON produce the same identifier.
    """
    encoded = json.dumps(_canonical(payload), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return "card_" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:32]


def _canonical_fact(value: object) -> object:
    """Return JSON-compatible data with deterministic Unicode and mapping order."""
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, datetime):
        instant = _as_utc(value)
        return instant.isoformat().replace("+00:00", "Z")
    if isinstance(value, Mapping):
        return canonical_mapping(value, _canonical_fact)
    if isinstance(value, (list, tuple)):
        return [_canonical_fact(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite numbers are not valid provenance data")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise TypeError(f"unsupported value in canonical provenance data: {type(value).__name__}")


def canonical_json(value: object) -> str:
    return json.dumps(_canonical_fact(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def fact_identity(fact: AtomicFact) -> str:
    digest = hashlib.sha256(canonical_json(fact.to_payload()).encode("utf-8")).hexdigest()
    return f"fact_{digest[:32]}"


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
