"""One record per search response with the candidates observed and the items returned.

MCP search, MCP evidence and the CLI listing call the recorder at their exits. The record
describes the stages those surfaces observe. Candidate and drop listings are capped.
IDs are hashed before logging because custom IDs may contain private corpus data.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from recall.images import IMAGE_RECORD_TYPE
from recall.types import TrustedHit

_log = logging.getLogger(__name__)

#: At most this many candidate and dropped ids are recorded; `candidate_count` stays exact.
MAX_RECORDED_IDS = 200

DeliveryMode = Literal["image", "caption", "text"]
DeliveryKey = tuple[str | None, str]


@dataclass(frozen=True)
class Delivered:
    """One item a surface returned, in the order it returned them."""

    chunk_id: str
    mode: DeliveryMode
    media_ids: tuple[str, ...] = ()
    tenant: str | None = None
    score: float | None = None


@dataclass(frozen=True)
class DeliveryOmission:
    """A candidate omitted before the federated result reached the response builder."""

    tenant: str
    chunk_id: str
    reason: str
    score: float | None = None


@dataclass(frozen=True)
class FederatedDelivery:
    """The tenants of the ranked hits in order, and candidates removed before assembly."""

    hit_tenants: tuple[str, ...]
    omitted: tuple[DeliveryOmission, ...]


def delivered_hit(
    hit: TrustedHit, original_digest: str | None = None, *, tenant: str | None = None,
) -> Delivered:
    """An image memory with its original is `image`; without it, its `caption`; any other row, `text`."""
    if original_digest is not None:
        return Delivered(hit.chunk.id, "image", (original_digest,), tenant, hit.confidence)
    mode: DeliveryMode = "caption" if hit.chunk.metadata.get("record_type") == IMAGE_RECORD_TYPE else "text"
    return Delivered(hit.chunk.id, mode, tenant=tenant, score=hit.confidence)


def _log_identity(key: DeliveryKey) -> dict[str, str | None]:
    tenant, chunk_id = key
    return {"tenant": tenant, "id": hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()}


def delivery_logging_enabled() -> bool:
    """Whether a surface should build a delivery record for the INFO logger."""
    return _log.isEnabledFor(logging.INFO)


def record_delivery(
    *,
    surface: str,
    query: str,
    tenant: str | None,
    candidates: Sequence[TrustedHit],
    rank_cut: Sequence[str],
    delivered: Sequence[Delivered],
    reasons: Mapping[str, str],
    otherwise: str,
    abstained: bool,
    trust_state: str,
    omitted: Sequence[DeliveryOmission] = (),
    withheld_media: Mapping[DeliveryKey, str] | None = None,
) -> dict[str, object]:
    """Log the observed candidates and what the response returned.

    ``candidates`` and ``rank_cut`` belong to the response's primary tenant. Delivered items and
    upstream omissions can carry their own tenant. ``reasons`` describes whole items left out
    during response assembly. ``withheld_media`` describes originals for captions that went out.
    """
    scores: dict[DeliveryKey, float | None] = {
        (tenant, hit.chunk.id): hit.confidence for hit in candidates
    }
    sent = {(item.tenant or tenant, item.chunk_id) for item in delivered}
    for item in delivered:
        scores.setdefault((item.tenant or tenant, item.chunk_id), item.score)
    upstream_reasons: dict[DeliveryKey, str] = {(item.tenant, item.chunk_id): item.reason for item in omitted}
    for omission in omitted:
        scores.setdefault((omission.tenant, omission.chunk_id), omission.score)
    for chunk_id in rank_cut:
        key = (tenant, chunk_id)
        if key not in scores:
            scores[key] = None
            upstream_reasons[key] = "rank_cut"

    dropped = [
        (key, upstream_reasons.get(key) or reasons.get(key[1]) or otherwise)
        for key in scores
        if key not in sent
    ]
    media = withheld_media or {}
    dropped += [
        (key, media[key])
        for item in delivered
        if item.mode == "caption" and (key := (item.tenant or tenant, item.chunk_id)) in media
    ]
    record: dict[str, object] = {
        "surface": surface,
        "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "tenant": tenant,
        "candidate_count": len(scores),
        "candidate_ids": [
            {**_log_identity(key), "score": scores[key]} for key in list(scores)[:MAX_RECORDED_IDS]
        ],
        "delivered": [
            {
                **_log_identity((item.tenant or tenant, item.chunk_id)),
                "rank": rank,
                "score": item.score if item.score is not None else scores[(item.tenant or tenant, item.chunk_id)],
                "mode": item.mode,
                "media_ids": list(item.media_ids),
            }
            for rank, item in enumerate(delivered, start=1)
        ],
        "dropped": [
            {**_log_identity(key), "reason": reason} for key, reason in dropped[:MAX_RECORDED_IDS]
        ],
        "abstained": abstained,
        "trust_verdict": trust_state,
    }
    _log.info("Search delivery", extra={"delivery": record})
    return record
