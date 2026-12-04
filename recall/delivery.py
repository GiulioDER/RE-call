"""One record per search response: what retrieval found, what went out, and why the rest did not.

Each surface that answers a search calls `record_delivery` once, as it returns: MCP `recall_search`
and `recall_evidence`, and the CLI's `recall search`. The record tells three cases apart. An id
missing from `candidate_ids` was never retrieved; an id in `dropped` was retrieved and left out,
with the reason; an id in `delivered` went out, and its `mode` says whether the original image or
only text did. What a reader then did with it is outside RE-call's view.

The record holds ids, scores, reasons, content digests and a SHA256 of the query, never the
query, a passage, a caption, OCR text or image bytes, because all of those come from private
corpora. It is logged as one structured INFO record by this module's logger.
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


@dataclass(frozen=True)
class Delivered:
    """One item a surface returned, in the order it returned them."""

    chunk_id: str
    mode: DeliveryMode
    media_ids: tuple[str, ...] = ()


def delivered_hit(hit: TrustedHit, original_digest: str | None = None) -> Delivered:
    """An image memory with its original is `image`; without it, its `caption`; any other row, `text`."""
    if original_digest is not None:
        return Delivered(hit.chunk.id, "image", (original_digest,))
    if hit.chunk.metadata.get("record_type") == IMAGE_RECORD_TYPE:
        return Delivered(hit.chunk.id, "caption")
    return Delivered(hit.chunk.id, "text")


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
) -> dict[str, object]:
    """Log what this response delivered, and return the record.

    ``candidates`` are the verdicted hits the surface was given, and ``rank_cut`` the ids the
    retriever ranked below them. Every candidate that was not delivered is dropped with its
    ``reasons`` entry, a cut id with `rank_cut`, and any other with ``otherwise``. An image
    delivered as its caption is also listed in ``dropped``, with the reason in ``reasons`` its
    original was withheld (`media_budget`, `media_denied` or `media_invalid`).
    """
    scores = {hit.chunk.id: hit.confidence for hit in candidates}
    sent = {item.chunk_id for item in delivered}
    cut = [chunk_id for chunk_id in dict.fromkeys(rank_cut) if chunk_id not in scores and chunk_id not in sent]
    ranked = [*scores, *cut]
    dropped = [
        {"id": chunk_id, "reason": reasons.get(chunk_id) or ("rank_cut" if chunk_id in cut else otherwise)}
        for chunk_id in ranked
        if chunk_id not in sent
    ]
    dropped += [
        {"id": item.chunk_id, "reason": reasons[item.chunk_id]}
        for item in delivered
        if item.mode == "caption" and item.chunk_id in reasons
    ]
    record: dict[str, object] = {
        "surface": surface,
        "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "tenant": tenant,
        "candidate_count": len(ranked),
        "candidate_ids": [
            {"id": chunk_id, "score": scores.get(chunk_id)} for chunk_id in ranked[:MAX_RECORDED_IDS]
        ],
        "delivered": [
            {
                "id": item.chunk_id,
                "rank": rank,
                "score": scores.get(item.chunk_id),
                "mode": item.mode,
                "media_ids": list(item.media_ids),
            }
            for rank, item in enumerate(delivered, start=1)
        ],
        "dropped": dropped[:MAX_RECORDED_IDS],
        "abstained": abstained,
        "trust_verdict": trust_state,
    }
    _log.info("Search delivery", extra={"delivery": record})
    return record
