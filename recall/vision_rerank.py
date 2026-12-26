"""Opt-in listwise ordering of authorized image search results through OpenRouter.

The MCP search path runs this stage after trust and answerability decisions. It sends query text
and eligible candidate originals. Failed calls leave the incoming order intact.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import io
import json
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from typing import TypeVar
from urllib import request

from recall.model_http import NO_REDIRECT_OPENER, OPENROUTER_BASE_URL, CallRateGate, configure_call_rate
from recall.confinement import resolved_within
from recall.errors import RecallError
from recall.image_evidence import image_ref, read_verified_image_original
from recall.object_access import ObjectNotAllowed, local_path_for
from recall.multimodal import (
    MULTIMODAL_TENANT,
    OBJECT_ROOT_VARIABLE,
    MultimodalError,
    authorize_media_original,
)
from recall.observability import METRICS, get_logger
from recall.rerank import Reranker
from recall.security_policy import on_host_part
from recall.types import ScoredChunk, TrustedHit

_log = get_logger("vision_rerank")

__all__ = [
    "ENABLE_VARIABLE",
    "ORDERS_VARIABLE",
    "POOL",
    "RATE_VARIABLE",
    "SYSTEM",
    "VisionRerankRateLimited",
    "VisionReranker",
    "borda_merge",
    "candidate_orders",
    "openrouter_transport",
    "request_body",
    "validated_ranking",
    "vision_reranker_for",
]

#: The model to ask, an OpenRouter model id. Empty or unset turns the re-rank off.
ENABLE_VARIABLE = "RECALL_VISION_RERANK"
#: How many orders to ask in: 1 (the incoming order) or 3 (seeded shuffles, Borda merged).
ORDERS_VARIABLE = "RECALL_VISION_RERANK_ORDERS"
#: Per-minute ceiling on paid re-rank calls in this process; `off` removes it.
RATE_VARIABLE = "RECALL_VISION_RERANK_MAX_CALLS_PER_MIN"
DEFAULT_CALLS_PER_MIN = 60.0
ENDPOINT = f"{OPENROUTER_BASE_URL}/chat/completions"

#: The candidates shown to the model, and the ranked numbers it returns: the M5c request.
POOL = 20
#: The number of candidate orders a search may ask for: the incoming one, or three shuffles.
ALLOWED_ORDERS = (1, 3)
TOP = 10
SIDE = 768
JPEG_QUALITY = 85
MAX_TOKENS = 200
TIMEOUT_SECONDS = 30.0
MAX_DECODE_PIXELS = 16_000_000
MAX_RESPONSE_BYTES = 64 * 1024
SYSTEM = (
    "You rank a person's own photos by how well each answers their question about their life. "
    "Look at every image. Return only JSON."
)

#: One chat completion: the request body to the assistant's text.
Transport = Callable[[dict[str, object]], str]
_Hit = TypeVar("_Hit", ScoredChunk, TrustedHit)


class VisionRerankRateLimited(RuntimeError, RecallError):
    """The process-wide ceiling on paid vision re-rank calls was reached."""


_RATE_GATE = CallRateGate(RATE_VARIABLE, "vision re-rank", VisionRerankRateLimited)


def validated_ranking(raw: str, n: int) -> list[int] | None:
    """The 1-based candidate numbers of a `{"ranking": [...]}` reply, or None when it fails.

    A reply fails when it is not that JSON object (a code fence around it is accepted), or when
    its list is empty, repeats a number, or holds anything but integers from 1 to `n`.
    """
    body = raw.strip()
    if body.startswith("```"):
        opener, newline, content = body.partition("\n")
        body, closing_newline, closer = content.rpartition("\n")
        if not newline or not closing_newline or "`" in opener[3:] or closer.strip() != "```":
            return None
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        return None
    nums = value.get("ranking") if isinstance(value, dict) else None
    if not isinstance(nums, list) or not nums:
        return None
    if not all(type(x) is int and 1 <= x <= n for x in nums) or len(set(nums)) != len(nums):
        return None
    return list(nums)


def borda_merge(n: int, rankings: Sequence[Sequence[int]]) -> list[int]:
    """Candidate positions 0..n-1 in merged order.

    Each ranking gives its rank 1 `TOP` points down to 1 point at rank `TOP`, and nothing below;
    the positions with points come first, most points first, ties in incoming order, then the
    rest in incoming order. With one ranking this is its top `TOP` followed by the incoming order.
    """
    points = [0] * n
    for ranking in rankings:
        for rank, number in enumerate(ranking[:TOP]):
            points[number - 1] += TOP - rank
    scored = sorted((i for i in range(n) if points[i]), key=lambda i: (-points[i], i))
    return scored + [i for i in range(n) if not points[i]]


def candidate_orders(query: str, n: int, orders: int) -> list[list[int]]:
    """The orders the candidates are shown in: the incoming one, or `orders` seeded shuffles."""
    if orders == 1:
        return [list(range(n))]
    rng = random.Random(int.from_bytes(hashlib.sha256(query.encode("utf-8")).digest()[:8], "big"))
    shuffled = []
    for _ in range(orders):
        order = list(range(n))
        rng.shuffle(order)
        shuffled.append(order)
    return shuffled


def request_body(model: str, query: str, images: Sequence[str]) -> dict[str, object]:
    """The listwise request: the question, then `[n] photo` and the image for each candidate."""
    content: list[dict[str, object]] = [{"type": "text", "text": f"Question: {query}\n\nCandidates:"}]
    for number, url in enumerate(images, 1):
        content += [{"type": "text", "text": f"[{number}] photo"},
                    {"type": "image_url", "image_url": {"url": url}}]
    count = min(TOP, len(images))
    content.append({"type": "text", "text": (
        f'Return {{"ranking": [...]}}: the numbers of the {count} candidates that best answer the '
        f"question, most relevant first, each between 1 and {len(images)}, no repeats.")})
    return {"model": model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            "temperature": 0, "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"}, "reasoning": {"enabled": False},
            "usage": {"include": True}}


def openrouter_transport(api_key: str, timeout: float = TIMEOUT_SECONDS) -> Transport:
    """POST one body to OpenRouter; the key is never sent across a redirect."""

    def call(body: dict[str, object]) -> str:
        _RATE_GATE.take()
        req = request.Request(ENDPOINT, data=json.dumps(body).encode("utf-8"), method="POST",
                              headers={"Content-Type": "application/json"})
        req.add_unredirected_header("Authorization", f"Bearer {api_key}")
        with NO_REDIRECT_OPENER.open(req, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if getattr(response, "length", None):
                return ""
        if len(raw) > MAX_RESPONSE_BYTES:
            return ""
        data = json.loads(raw)
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return ""
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        return content if isinstance(content, str) else ""

    return call


def _jpeg_data_url(hit: ScoredChunk | TrustedHit, root: Path, principal: str) -> str | None:
    """The hit's authorized original, fitted to `SIDE` and re-encoded as a JPEG data URL, or None.

    None for a hit that is not an accessible image memory, whose original lies outside `root`, is missing,
    differs from the indexed bytes, exceeds the decode budget, or does not decode.
    """
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return None

    try:
        ref = image_ref(hit.chunk.metadata)
        if ref is None:
            return None
        authorize_media_original(ref, MULTIMODAL_TENANT, principal)
        path = resolved_within(root, local_path_for(ref.object_uri, resolve=False))
        if path is None:
            return None
        data = read_verified_image_original(path, ref)
        with Image.open(io.BytesIO(data), formats=[ref.media_type.removeprefix("image/").upper()]) as opened:
            if opened.format == "JPEG":
                opened.draft("RGB", (SIDE, SIDE))
            if opened.width * opened.height > MAX_DECODE_PIXELS:
                return None
            image = ImageOps.exif_transpose(opened)
        image.thumbnail((SIDE, SIDE))
        out = io.BytesIO()
        image.convert("RGB").save(out, format="JPEG", quality=JPEG_QUALITY)
    except (OSError, SyntaxError, ValueError, RuntimeError, MultimodalError, Image.DecompressionBombError):
        return None
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


@dataclass
class VisionReranker:
    """Reorders image hits by a hosted vision model's listwise answer; see the module docstring."""

    model: str
    transport: Transport
    object_root: str
    orders: int = 1
    inner: Reranker | None = None
    #: Counts kept for operators and measurement: calls, failures by kind, searches reordered.
    stats: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _root: Path = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.orders not in ALLOWED_ORDERS:
            raise ValueError(f"{ORDERS_VARIABLE} must be 1 or 3, got {self.orders}")
        try:
            self._root = local_path_for(self.object_root, resolve=False)
        except ObjectNotAllowed as exc:
            raise ValueError(f"{ENABLE_VARIABLE} requires {OBJECT_ROOT_VARIABLE} to be a file:// URI") from exc

    def _count(self, key: str) -> None:
        with self._lock:
            self.stats[key] = self.stats.get(key, 0) + 1
        METRICS.increment("recall_vision_rerank_events_total", event=key)

    def _ask(self, query: str, images: list[str], order: list[int]) -> list[int] | None:
        """One call on `order`; the answer mapped back to incoming positions, or None."""
        self._count("calls")
        try:
            raw = self.transport(request_body(self.model, query, [images[i] for i in order]))
        except VisionRerankRateLimited:
            self._count("failed_rate_limited")
            return None
        except (OSError, HTTPException, ValueError, RecursionError, KeyError, IndexError, TypeError) as exc:
            self._count("failed_transport")
            _log.warning("vision re-rank call failed (%s); keeping the incoming order", type(exc).__name__)
            return None
        ranking = validated_ranking(raw, len(order))
        if ranking is None:
            self._count("failed_validation")
            return None
        return [order[number - 1] + 1 for number in ranking]

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        if self.inner is not None:
            hits = self.inner.rerank(query, hits)
        return self.reorder(query, hits, principal="")

    def on_host(self) -> Reranker | None:
        """The on-host part of `inner`: the vision model itself is always hosted."""
        return on_host_part(self.inner)

    def reorder(self, query: str, hits: list[_Hit], *, principal: str) -> list[_Hit]:
        """Reorder eligible originals while preserving every hit and its data.

        A search the rate gate would refuse keeps its order before any original is read, so a
        refused search does not pay for decoding the pool.
        """
        if not _RATE_GATE.has_room(self.orders):
            self._count("failed_rate_limited")
            return hits
        window = hits[:POOL]
        prepared = [(i, _jpeg_data_url(hit, self._root, principal)) for i, hit in enumerate(window)]
        slots = [i for i, url in prepared if url is not None]
        if len(slots) < 2:
            return hits
        images = [url for _, url in prepared if url is not None]
        started = time.perf_counter()
        orders = candidate_orders(query, len(images), self.orders)
        with concurrent.futures.ThreadPoolExecutor(len(orders)) as pool:
            answers = list(pool.map(lambda order: self._ask(query, images, order), orders))
        rankings = [a for a in answers if a is not None]
        _log.debug("vision re-rank: %d of %d calls answered in %.0f ms", len(rankings), len(orders),
                   (time.perf_counter() - started) * 1000.0)
        if len(rankings) != len(orders):
            return hits
        self._count("reordered")
        merged = borda_merge(len(slots), rankings)
        reordered = list(window)
        for slot, position in zip(slots, merged, strict=True):
            reordered[slot] = window[slots[position]]
        return reordered + hits[POOL:]


def vision_reranker_for(
    tenant: str | None,
    env: Mapping[str, str],
    inner: Reranker | None,
    *,
    transport: Transport | None = None,
) -> Reranker | None:
    """The vision re-rank for a search on the image tenant when it is enabled; `inner` otherwise.

    Serving builds it with ``inner=None`` and calls `VisionReranker.reorder` after trust, with
    the caller's principal. Used as a search time `Reranker`, it reranks with `inner` first and
    then reorders with no principal, so a private original is skipped and keeps its place.
    Enabled without `OPENROUTER_API_KEY` or without `RECALL_MULTIMODAL_OBJECT_ROOT` is a
    configuration error."""
    model = env.get(ENABLE_VARIABLE, "").strip()
    if not model or tenant != MULTIMODAL_TENANT:
        return inner
    raw_orders = env.get(ORDERS_VARIABLE, "").strip() or "1"
    if raw_orders not in {str(orders) for orders in ALLOWED_ORDERS}:
        raise ValueError(f"{ORDERS_VARIABLE} must be 1 or 3, got {raw_orders!r}")
    root = env.get(OBJECT_ROOT_VARIABLE, "").strip()
    if not root:
        raise ValueError(f"{ENABLE_VARIABLE} is set but {OBJECT_ROOT_VARIABLE} is empty")
    live_transport = transport is None
    if transport is None:
        api_key = env.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError(f"{ENABLE_VARIABLE} is set but OPENROUTER_API_KEY is empty")
        transport = openrouter_transport(api_key)
    reranker = VisionReranker(model=model, transport=transport, object_root=root,
                              orders=int(raw_orders), inner=inner)
    if live_transport:
        configure_call_rate(_RATE_GATE, env.get(RATE_VARIABLE, ""), DEFAULT_CALLS_PER_MIN, fixed=True)
    return reranker
