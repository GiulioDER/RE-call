"""Hosted Add, Search, and deletion orchestration."""

from __future__ import annotations

import asyncio
from bisect import bisect_left, bisect_right
from collections.abc import AsyncIterator
import contextlib
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import functools
import logging
import threading
import time
from typing import Any

from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError

from recall.embeddings import retry_with_backoff
from recall.types import Chunk, ScoredChunk
from recall_aml.add_flight import add_fingerprint
from recall_aml.atomic_views import (
    ATOMIC_VIEW_PROFILE,
    BuildRefusal,
    build_view_chunks,
    view_query_width,
)
from recall_aml.code4 import BM25_PROFILE, word_windows
from recall_aml.compiler import (
    COMPILE_REQUEST_DIGEST,
    Compiler,
    QueryPlan,
    deterministic_extract,
)
from recall_aml.config import (
    EMBEDDING_PROFILE,
    RERANK_PRICE_USD_PER_MILLION_TOKENS,
    RETRIEVAL_PROFILE,
    VISUAL_QUERY_TIMEOUT_SECONDS,
)
from recall_aml.identity import (
    canonical_digest,
    graph_tenant,
    session_digest,
    specialist_tenant,
    tenant_for,
)
from recall_aml.graph import attach_grounded_relations
from recall_aml.models import (
    AddRequest,
    AddResponse,
    CodingMemoryRecord,
    ContentValue,
    Message,
    SearchRequest,
    SearchResponse,
    TaskType,
    TextContentPart,
)
from recall_aml.multimodal import (
    MULTIMODAL_EMBEDDING_MODEL,
    MULTIMODAL_EMBEDDING_PROFILE,
    LazyMedia,
    MultimodalEmbedder,
    content_text,
    manifest_media_ids,
    fuse_hits,
    is_multimodal,
    prepare_messages,
    render_preserved,
)
from recall_aml.retrieval import (
    CANDIDATE_WIDTH,
    AtomicRescueBinding,
    HostedRetriever,
    pack_evidence,
    render_full_evidence,
    render_multiview_evidence,
)
from recall_aml.textual_compact import TextualCompactor
from recall_aml.storage import Repository
from recall_aml.specialists import (
    SPECIALIST_FUSION_PROFILE,
    SPECIALIST_ROUTER_PROFILE,
    route_query,
)
from recall_aml.variants import (
    DEFAULT_VARIANT,
    FORGET_GATES,
    MULTIMODAL_SCOPES,
    ROUTE_GATES,
    HostedVariant,
    variant,
)
from recall_aml.window_format import (
    dated_items,
    dated_multimodal_items,
    looks_like_coding,
    message_looks_like_code,
)
from recall_aml.conflict_order import same_subject_adjacent
from recall_aml.temporal_render import RENDER_VERSIONS, resolve_relative_times
from recall_aml.window_compose import ADD_DIGEST_CHARS, compose_items
from recall_aml.image_text import ImageTextExtractor, shown_items, sidecar_chunks
from recall_aml.last_window import with_last_windows
from recall_aml.rerank_switch import DEFAULT_RERANK_MODEL, RERANKER_ENV
from recall_aml.search_deadline import backoff_before, search_budget, stage_budget
from recall_aml.feedback_guard import FEEDBACK_GUARD_ENV, AskedQuestions, filter_feedback
from recall_aml.forget import (
    FORGET_DETECTOR,
    FORGET_ENV,
    ForgetEntry,
    ForgetMode,
    ForgetOutcome,
    annotate_items,
    drop_hits,
    find_forget_requests,
    ledger_chunks,
    ledger_entries,
    parse_mode,
    stub_items,
)


log = logging.getLogger("recall_aml")


#: Where T-1 may apply (``HostedVariant.relative_times_gate``).
RELATIVE_TIMES_GATES = ("route", "content")


def _env_flag(name: str, default: bool) -> bool:
    """An experiment override: 1 or 0 when the variable is set, else ``default``."""
    configured = os.environ.get(name, "").strip().lower()
    if configured in {"1", "true"}:
        return True
    if configured in {"0", "false"}:
        return False
    if configured:
        raise ValueError(f"{name} must be 1 or 0, not {configured!r}")
    return default


def reranker_switch(behavior: HostedVariant) -> bool:
    """RK-1: ``RECALL_AML_RERANKER`` (1/0) when set, else the variant's ``reranker``.

    Always off for a ``textual_compact`` variant, whatever ``RECALL_AML_RERANKER`` says: that
    variant orders admission with ``RECALL_AML_TEXTUAL_VOYAGE_RERANKER`` instead.

    The one definition of the switch: startup readiness (``__main__.build_app``) and every Search
    (``HostedService.reranker_enabled``) both read it here.
    """
    return not behavior.textual_compact and _env_flag(RERANKER_ENV, behavior.reranker)


RAW_SEGMENT_CHARS = 4_500
POSTGRES_NUL_REPLACEMENT = "\u2400"
TENANT_MUTATION_LOCK_REQUEST_ID = "__hosted_tenant_mutation__"
MAX_CORPUS_STATUS_CACHE_ENTRIES = 1_024
#: The longest an image leg that runs off the visual route may hold a Search (under ``data``, every
#: Search of an image tenant; under the ``dual`` scope, every Search). MM-1 measured its cost at
#: +390 ms median and +2.7 s p90.
OFF_ROUTE_VISUAL_LEG_SECONDS = 15.0
#: The image leg's wait when the query itself carries an image: room for two tries of the query
#: client (`VISUAL_QUERY_TIMEOUT_SECONDS`, ``__main__``) and a backoff, so the worker thread ends
#: near the wait instead of holding an executor thread for the 180 s document timeout.
VISUAL_ROUTE_LEG_SECONDS = 25.0
#: Tries of the image-route query embedding: one retry of a transient provider answer.
VISUAL_ROUTE_ATTEMPTS = 2
#: Media rows an image Search reads per round trip, in ranked order. The response holds at most
#: 30 MiB of media, so a few rows usually finish it; each row can carry up to 13.98 MB of base64.
MEDIA_FETCH_BATCH = 8
#: How long a healthy ``/health`` answer is shared between callers.
HEALTH_CACHE_SECONDS = 5.0


FORGET_GATE_ENV = "RECALL_AML_FORGET_GATE"


class TenantLockBusy(RuntimeError):
    """A mutation of this user could not start within ``RECALL_AML_TENANT_LOCK_WAIT_SECONDS``.

    The user's queue stayed busy for the whole budget, was already full, or the service is
    shutting down. Raised before anything is read or stored, so AML's retry is processed afresh;
    the app answers it 503 ``tenant_busy`` with ``Retry-After``.
    """


#: The accepted range of ``RECALL_AML_TENANT_LOCK_WAIT_SECONDS`` when it is set. Below 25 s the
#: queue gives up sooner than the served 25 s blocking wait; above 1800 s it outlives AML's
#: per-request limit.
TENANT_LOCK_WAIT_RANGE = (25, 1800)
ENV_TENANT_LOCK_WAIT = "RECALL_AML_TENANT_LOCK_WAIT_SECONDS"


@dataclass
class _TenantGate:
    """One user's first-in-first-out queue for mutations (Add, delete, sparse backfill)."""

    lock: asyncio.Lock
    users: int = 0


class CompilerCreditExhausted(RuntimeError):
    """The compile provider is out of credit (HTTP 402) and the variant stops the Add.

    Raised before anything of the Add is stored, so AML's retry of the same request is
    processed afresh once the credit is back; the app answers it 503 with ``Retry-After``.
    """


@dataclass
class _RequestLock:
    lock: asyncio.Lock
    users: int = 0


@dataclass
class _EmbeddingPrefetch:
    """Vectors an Add computed beside its compile, for rows whose text the compile cannot change.

    ``raw_chunks`` are the request's raw windows exactly as ``build_chunks`` makes them without
    records, and each vector list is the answer to the very request the matching persist call
    would have sent later (same embedder, same texts, same order), so a row stores the same vector
    either way. A field left None was not computed or failed, and its persist call embeds inline
    as before, so a failed prefetch costs one wasted request and changes nothing else.
    """

    raw_chunks: list[Chunk]
    raw_vectors: list[list[float]] | None = None
    #: The views ``build_view_chunks`` made of ``raw_chunks``, or the refusal it raised; None when
    #: the variant builds no views or the builder failed some other way.
    views: list[Chunk] | BuildRefusal | None = None
    primary_view_vectors: list[list[float]] | None = None
    specialist_view_vectors: list[list[float]] | None = None


def _take_vectors(prefetch: _EmbeddingPrefetch | None, field: str) -> list[list[float]] | None:
    """Remove and return one prefetched vector set, so the prefetch stops holding it."""
    if prefetch is None:
        return None
    vectors: list[list[float]] | None = getattr(prefetch, field)
    setattr(prefetch, field, None)
    return vectors


def _source(session_id: str) -> str:
    return "aml://session/" + session_digest(session_id)


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat()


def _utc_datetime(value: datetime) -> datetime:
    """Normalize aware and naive in process timestamps to one comparison zone."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _status_int(status: dict[str, object], key: str) -> int:
    value = status.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"corpus status {key} is not an integer")
    return value


def _normalize_messages(messages: list[Message]) -> tuple[list[Message], int]:
    """Replace PostgreSQL's unrepresentable NUL while preserving character offsets.

    JSON strings may legally contain U+0000, but PostgreSQL text values may not.  U+2400 is a
    single, visible code point, so every later character keeps the same ordinal and compiler
    evidence spans remain mechanically checkable against the normalized message.  The original
    request still owns idempotency fingerprinting; normalization is only the persisted view.
    """
    normalized: list[Message] = []
    count = 0
    for message in messages:
        payload, message_count = _replace_postgres_nul(message.model_dump(mode="python"))
        normalized.append(Message.model_validate(payload))
        count += message_count
    return (normalized, count) if count else (messages, 0)


def _replace_postgres_nul(value: Any) -> tuple[Any, int]:
    """Replace NUL recursively in a model payload headed for PostgreSQL."""
    if isinstance(value, str):
        count = value.count("\x00")
        return value.replace("\x00", POSTGRES_NUL_REPLACEMENT), count
    if isinstance(value, list):
        normalized: list[Any] = []
        count = 0
        for item in value:
            normalized_item, item_count = _replace_postgres_nul(item)
            normalized.append(normalized_item)
            count += item_count
        return normalized, count
    if isinstance(value, dict):
        normalized_dict: dict[Any, Any] = {}
        count = 0
        for key, item in value.items():
            normalized_item, item_count = _replace_postgres_nul(item)
            normalized_dict[key] = normalized_item
            count += item_count
        return normalized_dict, count
    return value, 0


def _normalize_records(
    records: list[CodingMemoryRecord],
) -> tuple[list[CodingMemoryRecord], int]:
    """Make accepted provider output safe for both rendered text and JSONB metadata."""
    normalized: list[CodingMemoryRecord] = []
    count = 0
    for record in records:
        payload, record_count = _replace_postgres_nul(record.model_dump(mode="python"))
        normalized.append(CodingMemoryRecord.model_validate(payload))
        count += record_count
    return normalized, count


def build_chunks(
    request: AddRequest,
    records: list[CodingMemoryRecord],
    *,
    include_raw: bool = True,
    source_nul_replacements: int = 0,
    compiler_profile: str = "offset-v1",
    compiler_fallback: bool = False,
    embedding_profile: str = EMBEDDING_PROFILE,
    word_window_size: int | None = None,
    word_window_stride: int | None = None,
    content_only_windows: bool = False,
    stable_window_identity: bool = False,
    per_track_windows: bool = False,
) -> list[Chunk]:
    source = _source(request.session_id)
    chunks: list[Chunk] = []
    if per_track_windows:
        content_only_windows = looks_like_coding(request.messages)
    if word_window_size is not None:
        stride = word_window_stride or word_window_size
        rendered_messages = []
        message_word_ranges: list[tuple[int, int, int]] = []
        word_cursor = 0
        for ordinal, message in enumerate(request.messages):
            if not isinstance(message.content, str):
                raise TypeError("build_chunks requires text message content")
            if content_only_windows:
                rendered_messages.append(message.content)
            else:
                timestamp = _iso(message.timestamp)
                prefix = f"timestamp: {timestamp}\n" if timestamp else ""
                rendered_messages.append(
                    f"{prefix}role: {message.role}\ncontent: {message.content}"
                )
            word_count = len(rendered_messages[-1].split())
            message_word_ranges.append((ordinal, word_cursor, word_cursor + word_count))
            word_cursor += word_count
        session_text = (" " if content_only_windows else "\n").join(rendered_messages)
        windows = word_windows(session_text, size=word_window_size, stride=stride)
        event_times = [
            _utc_datetime(message.timestamp)
            for message in request.messages
            if message.timestamp is not None
        ]
        event_time = _iso(max(event_times)) if event_times else None
        # Message ranges are laid end to end, so their starts and ends are both nondecreasing.
        # Bisecting to the candidates keeps this linear in windows; scanning every message per
        # window was quadratic once an Add could carry thousands of messages.
        range_starts = [message_start for _, message_start, _ in message_word_ranges]
        range_ends = [message_end for _, _, message_end in message_word_ranges]
        add_digest = canonical_digest(request.request_id)[:ADD_DIGEST_CHARS]
        for segment_index, content in enumerate(windows):
            word_start = segment_index * stride
            word_end = word_start + len(content.split())
            first = bisect_right(range_ends, word_start)
            stop = bisect_left(range_starts, word_end)
            overlapping = [
                (ordinal, message_start, message_end)
                for ordinal, message_start, message_end in message_word_ranges[first:stop]
                if message_start < word_end and message_end > word_start
            ]
            message_ordinals = [ordinal for ordinal, _, _ in overlapping]
            # W2 render facts: who spoke each overlapping message, and where it sits.
            speaker_ranges = [
                [str(request.messages[ordinal].role), message_start, message_end]
                for ordinal, message_start, message_end in overlapping
            ]
            payload = (
                {
                    "source_session_id": request.session_id,
                    "segment": segment_index,
                    "content": content,
                }
                if stable_window_identity
                else {
                    "request_id": request.request_id,
                    "ordinal": 0,
                    "segment": segment_index,
                    "word_start": word_start,
                    "word_end": word_end,
                    "content": content,
                    "event_time": event_time,
                }
            )
            chunk_id = "raw_" + canonical_digest(payload)
            if include_raw:
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        source=source,
                        text=content,
                        metadata={
                            "record_type": "raw",
                            "kind": "raw",
                            "source_session_id": request.session_id,
                            "session_digest": session_digest(request.session_id),
                            "event_time": event_time,
                            "embedding_profile": embedding_profile,
                            "retrieval_profile": RETRIEVAL_PROFILE,
                            "ordinal": 0,
                            "segment": segment_index,
                            "segment_count": len(windows),
                            "word_start": word_start,
                            "word_end": word_end,
                            "message_ordinals": message_ordinals,
                            "speaker_ranges": speaker_ranges,
                            "add_digest": add_digest,
                            "word_window_size": word_window_size,
                            "word_window_stride": stride,
                            "lexical_profile": BM25_PROFILE,
                            "source_nul_replacements": source_nul_replacements,
                            "file": f"{chunk_id}.md",
                        },
                    )
                )
    else:
        for ordinal, message in enumerate(request.messages):
            if not isinstance(message.content, str):
                raise TypeError("build_chunks requires text message content")
            message_content = message.content
            starts = list(range(0, len(message_content), RAW_SEGMENT_CHARS))
            for segment_index, char_start in enumerate(starts):
                char_end = min(char_start + RAW_SEGMENT_CHARS, len(message_content))
                content = message_content[char_start:char_end]
                payload = {
                    "request_id": request.request_id,
                    "ordinal": ordinal,
                    "segment": segment_index,
                    "char_start": char_start,
                    "char_end": char_end,
                    "role": message.role,
                    "content": content,
                    "timestamp": _iso(message.timestamp),
                }
                chunk_id = "raw_" + canonical_digest(payload)
                timestamp = _iso(message.timestamp)
                prefix = f"timestamp: {timestamp}\n" if timestamp else ""
                if include_raw:
                    chunks.append(
                        Chunk(
                            id=chunk_id,
                            source=source,
                            text=f"{prefix}role: {message.role}\ncontent: {content}",
                            metadata={
                                "record_type": "raw",
                                "kind": "raw",
                                "source_session_id": request.session_id,
                                "session_digest": session_digest(request.session_id),
                                "event_time": timestamp,
                                "embedding_profile": embedding_profile,
                                "retrieval_profile": RETRIEVAL_PROFILE,
                                "ordinal": ordinal,
                                "segment": segment_index,
                                "segment_count": len(starts),
                                "char_start": char_start,
                                "char_end": char_end,
                                "source_nul_replacements": source_nul_replacements,
                                "file": f"{chunk_id}.md",
                            },
                        )
                    )
    compiled_ids: set[str] = set()
    for record in records[:8]:
        payload = record.model_dump(mode="json")
        chunk_id = "mem_" + canonical_digest(payload)
        if chunk_id in compiled_ids:
            continue
        compiled_ids.add(chunk_id)
        chunks.append(
            Chunk(
                id=chunk_id,
                source=source,
                text=record.rendered(),
                metadata={
                    "record_type": "compiled",
                    "compiler_profile": compiler_profile,
                    "compiler_fallback": compiler_fallback,
                    "kind": record.kind,
                    "source_session_id": request.session_id,
                    "session_digest": session_digest(request.session_id),
                    "event_time": _iso(record.event_time),
                    "embedding_profile": embedding_profile,
                    "retrieval_profile": RETRIEVAL_PROFILE,
                    "supersedes": list(record.supersedes),
                    "evidence_spans": [
                        span.model_dump(mode="json") for span in record.evidence_spans
                    ],
                    "source_nul_replacements": source_nul_replacements,
                    "file": f"{chunk_id}.md",
                    "coding_record": payload,
                    "entities": list(record.entities),
                },
            )
        )
    return chunks


class HostedService:
    def __init__(
        self,
        repository: Repository,
        compiler: Compiler | None,
        retriever: HostedRetriever,
        *,
        context_chars: int = 7_000,
        model_clients_ready: bool = True,
        behavior: HostedVariant | None = None,
        multimodal_embedder: MultimodalEmbedder | None = None,
        specialist_retrievers: dict[str, HostedRetriever] | None = None,
        image_text_extractor: ImageTextExtractor | None = None,
        rerank_model: str | None = None,
        textual_compactor: TextualCompactor | None = None,
    ) -> None:
        self._repository = repository
        self._image_text_extractor = image_text_extractor
        self.rerank_model = rerank_model
        self._compiler = compiler
        self._retriever = retriever
        self._context_chars = context_chars
        self._model_clients_ready = model_clients_ready
        self._behavior = behavior or variant(DEFAULT_VARIANT)
        self._textual_compactor = textual_compactor
        self._textual_rerank = self._behavior.textual_compact and _env_flag(
            "RECALL_AML_TEXTUAL_VOYAGE_RERANKER", True
        )
        if self._behavior.textual_compact and textual_compactor is None:
            raise ValueError("the Textual variant needs a Textual compactor")
        # ``RECALL_AML_COMPILER=0`` switches the Add-time compile off for an experiment (X-1,
        # 2026-09-26): Adds store raw windows only. It can only switch the compile off; unset,
        # the variant decides.
        if not _env_flag("RECALL_AML_COMPILER", self._behavior.compiler):
            self._behavior = replace(self._behavior, compiler=False)
        self._multimodal_embedder = multimodal_embedder
        self._specialist_retrievers = dict(specialist_retrievers or {})
        if (self._behavior.compiler or self._behavior.facets) and compiler is None:
            raise ValueError(f"{self._behavior.name} requires a compiler client")
        if self._behavior.multimodal_native and multimodal_embedder is None:
            raise ValueError(f"{self._behavior.name} requires a multimodal embedder")
        # Read every experiment override once here, so a bad value stops startup instead of
        # sending every Search to the fallback path.
        _ = (
            self.multimodal_scope,
            self.route_gates,
            self.dated_multimodal_content,
            self.resolved_relative_times,
            self.relative_times_gate,
            self.relative_times_render,
            self.speaker_marks,
            self.session_coalesce,
            self.reranker_enabled,
            self.same_subject_order,
            self.image_text_leg,
            self.image_text_shown,
            self.last_window_append,
            self.feedback_guard,
            self.stop_on_credit_exhausted,
            self.forget_mode,
            self.forget_gate,
            self.tenant_lock_wait_seconds,
        )
        if self.forget_mode != "off" and not all(
            callable(getattr(repository, name, None))
            for name in ("persist_forget_requests", "forget_requests")
        ):
            raise ValueError(f"{FORGET_ENV}={self.forget_mode} needs a repository with a forget ledger")
        # The W4 options only shape T-1: set while T-1 is off, they change nothing, silently.
        w4_set = [name for name in ("RECALL_AML_T1_GATE", "RECALL_AML_T1_RENDER") if os.environ.get(name, "").strip()]
        if w4_set and not self.resolved_relative_times:
            log.warning("%s set while T-1 is off (RECALL_AML_RESOLVE_RELATIVE_TIMES); it has no effect", ", ".join(w4_set))
        if self.forget_gate == "ledger" and self.forget_mode == "off":
            log.warning("%s=ledger set while %s is off; it has no effect", FORGET_GATE_ENV, FORGET_ENV)
        if self.route_gates == "data":
            self._check_data_gates(repository)
        if self.image_text_build and image_text_extractor is None:
            raise ValueError("image_text_build needs an image text extractor")
        if (
            self._behavior.context_specialist
            and self._behavior.context_embedding_profile not in self._specialist_retrievers
        ):
            raise ValueError(f"{self._behavior.name} requires a Context specialist retriever")
        self._lock_guard = asyncio.Lock()
        self._add_locks: dict[tuple[str, str], _RequestLock] = {}
        self._corpus_status_cache: dict[str, dict[str, object]] = {}
        #: One in-flight status computation per tenant, shared by every Search that misses the
        #: cache while it runs. Invalidation removes the entry, so a Search that starts after a
        #: write never joins a computation that may have read the rows before it.
        self._corpus_status_flights: dict[str, asyncio.Future[dict[str, object]]] = {}
        local_locks = getattr(repository, "_hosted_async_tenant_locks", None)
        if local_locks is None:
            local_locks = {}
            try:
                setattr(repository, "_hosted_async_tenant_locks", local_locks)
            except (AttributeError, TypeError):
                # Immutable test doubles still need to support constructor-only
                # and failure-path tests, even though they cannot share locks.
                pass
        self._local_tenant_locks: dict[str, asyncio.Lock] = local_locks
        #: Per-user mutation queues, used only when ``tenant_lock_wait_seconds`` is set.
        self._tenant_gates: dict[str, _TenantGate] = {}
        #: ST-1a: the questions each tenant was searched with, kept while the feedback guard is on.
        self._asked_questions = AskedQuestions()
        self._health_cache: tuple[float, dict[str, object]] | None = None
        self._health_lock = asyncio.Lock()
        self._stopping = False

    async def _request_lock(
        self, tenant: str, request_id: str
    ) -> tuple[tuple[str, str], _RequestLock]:
        key = (tenant, canonical_digest(request_id))
        async with self._lock_guard:
            entry = self._add_locks.setdefault(key, _RequestLock(asyncio.Lock()))
            entry.users += 1
            return key, entry

    def _invalidate_corpus_status(self, tenant: str, *, deleted: bool = False) -> None:
        """Invalidate raw and configured specialist status for one logical tenant.

        Also forgets any status computation still in flight for those tenants (so it cannot cache
        what it read before this write), and tells every retriever's Search caches which physical
        tenants were written (``deleted``: removed outright).
        """
        scopes = [tenant]
        if self._behavior.context_specialist:
            scopes.append(specialist_tenant(tenant, self._behavior.context_embedding_profile))
        for scope in scopes:
            self._corpus_status_cache.pop(scope, None)
            self._corpus_status_flights.pop(scope, None)
        physical = {
            tenant,
            graph_tenant(tenant),
            *(specialist_tenant(tenant, profile) for profile in self._specialist_retrievers),
            *scopes,
        }
        for retriever in (self._retriever, *self._specialist_retrievers.values()):
            invalidate = getattr(retriever, "invalidate_tenants", None)
            if callable(invalidate):
                invalidate(physical, drop=deleted)

    async def stored_add(self, request: AddRequest, fingerprint: str) -> AddResponse | None:
        """The receipt of this exact Add if it already finished, read without any lock.

        A receipt is recorded only after everything the Add stores, so one that is present is
        final; an absent one only means the caller must go through ``add``, which checks again
        under the tenant lock. The same request id with another payload raises
        ``IdempotencyConflict``, as it would inside ``add``.
        """
        receipt = await asyncio.to_thread(
            self._repository.get_receipt,
            tenant_for(request.user_id),
            request.request_id,
            fingerprint,
        )
        return None if receipt is None else AddResponse.model_validate_json(receipt)

    async def add(self, request: AddRequest, *, fingerprint: str | None = None) -> AddResponse:
        """Store one Add. ``fingerprint``, when given, is ``add_fingerprint(request)``, which the
        app computes once, off the event loop, to key the Add's flight."""
        tenant = tenant_for(request.user_id)
        if fingerprint is None:
            fingerprint = add_fingerprint(request)
        distributed = getattr(self._repository, "distributed_locks", False)
        tenant_handle = (
            await asyncio.to_thread(
                self._repository.acquire_request_lock, tenant, TENANT_MUTATION_LOCK_REQUEST_ID
            )
            if distributed
            else None
        )
        local_lock = None
        if not distributed:
            local_lock = self._local_tenant_locks.setdefault(tenant, asyncio.Lock())
            await local_lock.acquire()
        try:
            lock_key, entry = await self._request_lock(tenant, request.request_id)
            started = time.perf_counter()
            fallback = False
            try:
                async with entry.lock:
                    # The tenant-wide advisory lock is the cross-process mutation boundary.
                    # Acquiring a second blocking database lock here can exhaust the executor
                    # when many duplicate requests wait on the same tenant lock.
                    response = await self._add_once(request, tenant, fingerprint)
                    fallback = response.compiler_fallback
                    return response
            finally:
                elapsed = (time.perf_counter() - started) * 1_000
                log.info(
                    "hosted_add_complete",
                    extra={
                        "tenant_digest": tenant.removeprefix("aml_")[:16],
                        "request_digest": canonical_digest(request.request_id)[:16],
                        "message_count": len(request.messages),
                        "latency_ms": round(elapsed, 3),
                        "compiler_fallback": fallback,
                    },
                )
                async with self._lock_guard:
                    entry.users -= 1
                    if entry.users == 0 and self._add_locks.get(lock_key) is entry:
                        self._add_locks.pop(lock_key)
        finally:
            if local_lock is not None:
                local_lock.release()
            if tenant_handle is not None:
                await asyncio.to_thread(self._repository.release_request_lock, tenant_handle)

    async def _add_once(self, request: AddRequest, tenant: str, fingerprint: str) -> AddResponse:
        receipt = await asyncio.to_thread(
            self._repository.get_receipt,
            tenant,
            request.request_id,
            fingerprint,
        )
        if receipt is not None:
            return AddResponse.model_validate_json(receipt)
        if self.feedback_guard and request.messages:
            # ST-1a: a record of an earlier answer that reports a failure, about a question this
            # tenant was searched with, is not stored. Every other message, and the whole Add when
            # nothing is such a record, passes through unchanged.
            screened = filter_feedback(
                request.messages, asked=lambda question: self._asked_questions.asked(tenant, question)
            )
            if screened.dropped:
                log.info(
                    "hosted_add_feedback_dropped dropped=%d kept=%d session_digest=%s",
                    screened.dropped,
                    len(screened.kept),
                    session_digest(request.session_id)[:16],
                )
                request = request.model_copy(update={"messages": screened.kept})
        if not request.messages:
            # Every message was blank and was dropped at validation. There is nothing to store,
            # and refusing would fail the sample permanently, so the Add is durable and empty.
            response = AddResponse(
                request_id=request.request_id,
                user_id=request.user_id,
                session_id=request.session_id,
                raw_count=0,
                compiled_count=0,
                compiler_fallback=False,
            )
            await asyncio.to_thread(
                self._repository.record_receipt,
                tenant,
                request.request_id,
                fingerprint,
                response.model_dump_json(),
            )
            return response
        normalized_messages, nul_replacements = await asyncio.to_thread(
            _normalize_messages, request.messages
        )
        normalized_request = request.model_copy(update={"messages": normalized_messages})
        if nul_replacements:
            log.info(
                "hosted_add_normalized_nul count=%d session_digest=%s",
                nul_replacements,
                session_digest(request.session_id)[:16],
            )
        has_multimodal = any(is_multimodal(message.content) for message in normalized_messages)
        if has_multimodal or (
            self._behavior.multimodal_preserve
            and not self._behavior.context_specialist
        ):
            if self._behavior.multimodal_preserve:
                # Off the event loop: each image is decoded, hashed and opened with Pillow (and
                # resized past Voyage's pixel cap), which stalled every concurrent request.
                prepared = await asyncio.to_thread(
                    prepare_messages,
                    normalized_messages,
                    request_id=request.request_id,
                    session_id=request.session_id,
                    source=_source(request.session_id),
                    source_nul_replacements=nul_replacements,
                )
                vectors: list[list[float]] = []
                if self._behavior.multimodal_native:
                    assert self._multimodal_embedder is not None
                    vectors = await asyncio.to_thread(
                        self._multimodal_embedder.embed_documents,
                        prepared.voyage_inputs,
                    )
                bundle_writer = getattr(self._repository, "persist_multimodal_bundle", None)
                if bundle_writer is not None:
                    await asyncio.to_thread(
                        bundle_writer,
                        tenant,
                        prepared.primary_chunks,
                        self._behavior.context_embedding_profile
                        if self._behavior.context_specialist
                        else None,
                        prepared.media_chunks,
                        prepared.vector_chunks if self._behavior.multimodal_native else [],
                        vectors if self._behavior.multimodal_native else [],
                    )
                else:
                    await asyncio.to_thread(self._repository.persist, tenant, prepared.primary_chunks)
                    if self._behavior.context_specialist:
                        await asyncio.to_thread(
                            self._repository.persist_specialist,
                            tenant,
                            self._behavior.context_embedding_profile,
                            prepared.primary_chunks,
                        )
                    await asyncio.to_thread(self._repository.persist_media, tenant, prepared.media_chunks)
                    if self._behavior.multimodal_native:
                        await asyncio.to_thread(
                            self._repository.persist_multimodal,
                            tenant,
                            prepared.vector_chunks,
                            vectors,
                        )
                if self.image_text_build:
                    assert self._image_text_extractor is not None
                    sidecars = await asyncio.to_thread(
                        sidecar_chunks,
                        prepared.primary_chunks,
                        prepared.media_chunks,
                        self._image_text_extractor.extract,
                    )
                    persist_sidecars = getattr(self._repository, "persist_image_text", None)
                    if sidecars and persist_sidecars is not None:
                        await asyncio.to_thread(persist_sidecars, tenant, sidecars)
                chunks = prepared.primary_chunks
            else:
                text_messages = [
                    message.model_copy(update={"content": content_text(message.content)})
                    for message in normalized_messages
                ]
                text_request = normalized_request.model_copy(update={"messages": text_messages})
                chunks = await asyncio.to_thread(
                    self._build_chunks, text_request, [], nul_replacements
                )
                await asyncio.to_thread(self._repository.persist, tenant, chunks)
            self._invalidate_corpus_status(tenant)
            response = AddResponse(
                request_id=request.request_id,
                user_id=request.user_id,
                session_id=request.session_id,
                raw_count=sum(
                    chunk.metadata.get("record_type") == "raw" for chunk in chunks
                ),
                compiled_count=0,
                compiler_fallback=False,
            )
            await self._record_forget_requests(tenant, normalized_request)
            await asyncio.to_thread(
                self._repository.record_receipt,
                tenant,
                request.request_id,
                fingerprint,
                response.model_dump_json(),
            )
            return response
        prefetch_stop = threading.Event()
        prefetch_task = self._start_embedding_prefetch(
            normalized_request, nul_replacements, prefetch_stop
        )
        stored = False
        try:
            response = await self._compile_and_persist(
                request,
                tenant,
                fingerprint,
                normalized_request,
                normalized_messages,
                nul_replacements,
                prefetch_task,
            )
            stored = True
            return response
        finally:
            if prefetch_task is not None and stored:
                # It never raises; waiting keeps its thread's work inside this Add.
                await asyncio.wait({prefetch_task})
            elif prefetch_task is not None:
                # A failed or cancelled Add does not wait: the prefetch writes nothing, and waiting
                # would hold the tenant lock (and in SharedPool mode its connection) for
                # embeddings no row will ever use. It is told to stop instead, so after the call
                # in flight it makes no further provider call outside the Add's admission.
                prefetch_stop.set()

    async def _record_forget_requests(self, tenant: str, request: AddRequest) -> None:
        """R2-1: write this Add's forget requests to the tenant's ledger; nothing while off.

        Called after the Add's windows are stored and before its receipt, so the ledger is exactly
        as durable as the windows: an Add refused before storing anything (a compile that ran out
        of credit) writes no ledger row either, and a failed write fails the Add with no receipt,
        so the platform's retry rewrites the same rows by their deterministic ids.
        """
        if self.forget_mode == "off":
            return
        requests = await asyncio.to_thread(
            find_forget_requests, request.messages, request.session_id
        )
        if not requests:
            return
        rows = ledger_chunks(
            tenant, requests, created_at=datetime.now(timezone.utc).isoformat(),
            request_id=request.request_id,
        )
        await asyncio.to_thread(self._repository.persist_forget_requests, tenant, rows)  # type: ignore[attr-defined]
        log.info(
            "hosted_add_forget_requests",
            extra={
                "tenant_digest": tenant.removeprefix("aml_")[:16],
                "request_digest": canonical_digest(request.request_id)[:16],
                "forget_requests": len(rows),
            },
        )

    async def _forget_entries(self, tenant: str) -> list[ForgetEntry]:
        # Parsing shingles every row's texts, so it runs off the event loop with the read.
        def read() -> list[ForgetEntry]:
            return ledger_entries(self._repository.forget_requests(tenant))  # type: ignore[attr-defined]

        return await asyncio.to_thread(read)

    async def _compile_and_persist(
        self,
        request: AddRequest,
        tenant: str,
        fingerprint: str,
        normalized_request: AddRequest,
        normalized_messages: list[Message],
        nul_replacements: int,
        prefetch_task: asyncio.Task[_EmbeddingPrefetch | None] | None,
    ) -> AddResponse:
        fallback = False
        records: list[CodingMemoryRecord] = []
        if self._behavior.compiler:
            prior = await asyncio.to_thread(
                self._repository.prior_records,
                tenant,
                _source(request.session_id),
                graph_sidecar=self._behavior.graph_sidecar,
            )
            try:
                assert self._compiler is not None
                compile_method = (
                    self._compiler.compile_anchored_v3
                    if self._behavior.anchor_compiler_version == 3
                    else self._compiler.compile_anchored
                    if self._behavior.anchor_compiler
                    else self._compiler.compile
                )
                digest_token = COMPILE_REQUEST_DIGEST.set(
                    canonical_digest(request.request_id)[:16]
                )
                try:
                    records = await asyncio.to_thread(
                        compile_method, normalized_messages, request.session_id, prior
                    )
                finally:
                    COMPILE_REQUEST_DIGEST.reset(digest_token)
                if not records:
                    raise ValueError("compiler returned no supported records")
            except Exception as exc:  # BROAD-CATCH: mandatory searchable fallback
                fallback = True
                # Why this Add kept no compiled record, joined to it by request_digest. The class
                # only: a message can carry provider text, and the journal carries no content.
                fallback_fields: dict[str, object] = {
                    "request_digest": canonical_digest(request.request_id)[:16],
                    "error_class": type(exc).__name__,
                }
                # The SDK raises one class, APIStatusError, for a 402 and several other
                # statuses, so the class alone cannot say the credit ran out.
                http_status = getattr(exc, "status_code", None)
                if isinstance(http_status, int) and not isinstance(http_status, bool):
                    fallback_fields["http_status"] = http_status
                if http_status == 402 and self.stop_on_credit_exhausted:
                    # Nothing is stored yet: the compile runs before any chunk is built.
                    log.error(
                        "hosted_compiler_credit_exhausted",
                        extra={"request_digest": fallback_fields["request_digest"]},
                    )
                    raise CompilerCreditExhausted("compile provider is out of credit") from exc
                log.info("hosted_compiler_fallback", extra=fallback_fields)
                # A variant that drops fallback records must not build them: the extractor can
                # raise on valid input (a first message whose leading 300 characters are all
                # whitespace fails `require_substance`), and that raise was a permanent 422 for
                # records this variant throws away anyway.
                records = (
                    []
                    if self._behavior.drop_compiler_fallback
                    else deterministic_extract(normalized_messages, request.session_id)
                )
        if fallback and self._behavior.drop_compiler_fallback:
            records = []
        if self._behavior.compiled_kinds is not None:
            records = [
                record for record in records if record.kind in self._behavior.compiled_kinds
            ]
        records, compiler_nul_replacements = _normalize_records(records)
        if compiler_nul_replacements:
            log.info(
                "hosted_add_normalized_compiler_nul count=%d session_digest=%s",
                compiler_nul_replacements,
                session_digest(request.session_id)[:16],
            )
        chunks = await asyncio.to_thread(
            self._build_chunks,
            normalized_request,
            records,
            nul_replacements,
            compiler_profile=(
                "deterministic-fallback"
                if fallback
                else (
                    f"anchor-v{self._behavior.anchor_compiler_version}"
                    + (
                        ""
                        if self._behavior.anchor_compile_output == "full"
                        else f"-{self._behavior.anchor_compile_output}"
                    )
                )
                if self._behavior.anchor_compiler
                else "offset-v1"
            ),
            compiler_fallback=fallback,
        )
        prefetch = await self._prefetched(prefetch_task, chunks)
        if self._behavior.graph_sidecar:
            chunks = await asyncio.to_thread(attach_grounded_relations, normalized_request, chunks)
            raw_chunks = [
                chunk for chunk in chunks if chunk.metadata.get("record_type") == "raw"
            ]
            graph_chunks = [
                chunk for chunk in chunks if chunk.metadata.get("record_type") == "compiled"
            ]
            raw_vectors = _take_vectors(prefetch, "raw_vectors")
            if raw_vectors is not None:
                await asyncio.to_thread(self._repository.persist, tenant, raw_chunks, raw_vectors)
                del raw_vectors
            else:
                await asyncio.to_thread(self._repository.persist, tenant, raw_chunks)
            await asyncio.to_thread(self._repository.persist_graph, tenant, graph_chunks)
        else:
            await asyncio.to_thread(self._repository.persist, tenant, chunks)
        if self._behavior.context_specialist:
            await asyncio.to_thread(
                self._repository.persist_specialist,
                tenant,
                self._behavior.context_embedding_profile,
                chunks,
            )
        if self._behavior.atomic_views_at_add:
            await self._persist_atomic_views(tenant, chunks, prefetch)
        self._invalidate_corpus_status(tenant)
        response = AddResponse(
            request_id=request.request_id,
            user_id=request.user_id,
            session_id=request.session_id,
            raw_count=sum(chunk.metadata.get("record_type") == "raw" for chunk in chunks),
            compiled_count=sum(
                chunk.metadata.get("record_type") == "compiled" for chunk in chunks
            ),
            compiler_fallback=fallback,
        )
        await self._record_forget_requests(tenant, normalized_request)
        await asyncio.to_thread(
            self._repository.record_receipt,
            tenant,
            request.request_id,
            fingerprint,
            response.model_dump_json(),
        )
        return response

    def _build_chunks(
        self,
        request: AddRequest,
        records: list[CodingMemoryRecord],
        nul_replacements: int,
        *,
        compiler_profile: str = "offset-v1",
        compiler_fallback: bool = False,
    ) -> list[Chunk]:
        """``build_chunks`` with this variant's window settings; CPU work, run off the loop."""
        return build_chunks(
            request,
            records,
            include_raw=self._behavior.raw,
            source_nul_replacements=nul_replacements,
            compiler_profile=compiler_profile,
            compiler_fallback=compiler_fallback,
            embedding_profile=self._behavior.embedding_profile,
            word_window_size=self._behavior.word_window_size,
            word_window_stride=self._behavior.word_window_stride,
            content_only_windows=self._behavior.content_only_windows,
            stable_window_identity=self._behavior.stable_window_order,
            per_track_windows=self._behavior.per_track_windows,
        )

    def _start_embedding_prefetch(
        self,
        normalized_request: AddRequest,
        nul_replacements: int,
        stop: threading.Event | None = None,
    ) -> asyncio.Task[_EmbeddingPrefetch | None] | None:
        """Start embedding, beside the compile, the rows whose text the compile cannot change.

        After the compile an Add made five sequential embedding calls. Three of them depend on
        nothing the compile produces: the raw windows persisted alone next to the graph sidecar,
        and the atomic views in both scopes, which are built from the raw windows only. Their
        requests are sent while the compile runs instead of after it. The persist calls, their
        order and their rows are unchanged; only where the vectors come from moves. Once
        ``stop`` is set (the Add failed) no further embedding call is made.
        """
        embed_texts = getattr(self._repository, "embed_texts", None)
        wants_raw = self._behavior.graph_sidecar and self._behavior.raw
        wants_views = self._behavior.atomic_views_at_add
        if not callable(embed_texts) or not (wants_raw or wants_views):
            return None
        context_profile = (
            self._behavior.context_embedding_profile if self._behavior.context_specialist else None
        )

        def stopped() -> bool:
            return stop is not None and stop.is_set()

        def compute() -> _EmbeddingPrefetch | None:
            try:
                raw_chunks = [
                    chunk
                    for chunk in self._build_chunks(normalized_request, [], nul_replacements)
                    if chunk.metadata.get("record_type") == "raw"
                ]
            except Exception:  # BROAD-CATCH: the Add builds its own chunks and raises there
                return None
            prefetch = _EmbeddingPrefetch(raw_chunks=raw_chunks)
            try:
                if wants_raw and raw_chunks and not stopped():
                    prefetch.raw_vectors = embed_texts(None, [c.text for c in raw_chunks])
                if not wants_views:
                    return prefetch
                try:
                    views = build_view_chunks(raw_chunks)
                except BuildRefusal as refusal:
                    prefetch.views = refusal
                    return prefetch
                prefetch.views = views
                if not views or stopped():
                    return prefetch
                texts = [view.text for view in views]
                prefetch.primary_view_vectors = embed_texts(None, texts)
                if context_profile is not None and not stopped():
                    prefetch.specialist_view_vectors = embed_texts(context_profile, texts)
            except Exception as exc:  # BROAD-CATCH: the persist calls embed inline as before
                log.info(
                    "hosted_add_embedding_prefetch_failed",
                    extra={"error_class": type(exc).__name__},
                )
            return prefetch

        return asyncio.create_task(asyncio.to_thread(compute))

    @staticmethod
    async def _prefetched(
        task: asyncio.Task[_EmbeddingPrefetch | None] | None, chunks: list[Chunk]
    ) -> _EmbeddingPrefetch | None:
        """The prefetch, only when its raw windows are exactly the ones this Add stores."""
        if task is None:
            return None
        try:
            # Shielded, so cancelling this Add does not cancel the prefetch task out from under
            # its worker thread.
            prefetch = await asyncio.shield(task)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if task.cancelled() and (current is None or not current.cancelling()):
                # Only the prefetch was cancelled (loop shutdown): the Add embeds inline.
                return None
            raise
        if prefetch is None:
            return None
        raw_chunks = [chunk for chunk in chunks if chunk.metadata.get("record_type") == "raw"]
        if raw_chunks != prefetch.raw_chunks:
            log.warning("hosted_add_embedding_prefetch_mismatch")
            return None
        return prefetch

    async def _persist_atomic_views(
        self, tenant: str, chunks: list[Chunk], prefetch: _EmbeddingPrefetch | None = None
    ) -> None:
        """Persist this request's atomic views in every scope a Search can read, before 200.

        An embedding or database failure raises and fails the Add, exactly as a failed window or
        specialist write does: no receipt is recorded, so the platform's retry rebuilds the same
        rows by content. A ``BuildRefusal`` is different: it is deterministic, so every retry
        would fail identically and the request would sink the job. It is logged and the request
        is served without views, which only means the rescue cannot pick its windows.
        """
        built = prefetch.views if prefetch is not None else None
        try:
            if isinstance(built, BuildRefusal):
                raise built
            views = (
                built
                if built is not None
                else await asyncio.to_thread(
                    build_view_chunks,
                    [chunk for chunk in chunks if chunk.metadata.get("record_type") == "raw"],
                )
            )
        except BuildRefusal as refusal:
            log.warning(
                "hosted_add_atomic_views_refused reason=%s tenant_digest=%s",
                refusal,
                tenant.removeprefix("aml_")[:16],
            )
            return
        if not views:
            return
        primary = [
            replace(
                view,
                metadata={**view.metadata, "embedding_profile": self._behavior.embedding_profile},
            )
            for view in views
        ]
        # Taken off the prefetch, so each set is freed once its own persist has used it rather
        # than when the Add returns.
        primary_vectors = (
            _take_vectors(prefetch, "primary_view_vectors") if built is not None else None
        )
        specialist_vectors = (
            _take_vectors(prefetch, "specialist_view_vectors") if built is not None else None
        )
        if primary_vectors is not None:
            await asyncio.to_thread(
                self._repository.persist_atomic_views, tenant, None, primary, primary_vectors
            )
            del primary_vectors
        else:
            await asyncio.to_thread(self._repository.persist_atomic_views, tenant, None, primary)
        if self._behavior.context_specialist:
            if specialist_vectors is not None:
                await asyncio.to_thread(
                    self._repository.persist_atomic_views,
                    tenant,
                    self._behavior.context_embedding_profile,
                    views,
                    specialist_vectors,
                )
            else:
                await asyncio.to_thread(
                    self._repository.persist_atomic_views,
                    tenant,
                    self._behavior.context_embedding_profile,
                    views,
                )

    async def search(self, request: SearchRequest) -> SearchResponse:
        # Every provider stage of this Search draws on one time budget (search_deadline).
        with search_budget():
            return await self._search(request)

    async def _search(self, request: SearchRequest) -> SearchResponse:
        tenant = tenant_for(request.user_id)
        query_text = content_text(request.query)
        query_has_text = isinstance(request.query, str) or any(
            isinstance(part, TextContentPart) for part in request.query
        )
        if self.feedback_guard and query_has_text:
            # An image-only query has no question text: its placeholder is not a question.
            self._asked_questions.remember(tenant, query_text)
        started = time.perf_counter()
        facet_fallback = False
        last_windows_added = 0
        forget = ForgetOutcome()
        forget_entries: list[ForgetEntry] = []
        reranker_fallback = False
        compact = self._textual_compactor if self._behavior.textual_compact else None
        if not query_has_text or (not isinstance(request.query, str) and any(
            not isinstance(part, TextContentPart) for part in request.query
        )):
            compact = None
        run = None
        visual_leg = False
        image_text_leg = False
        data_gates = self.route_gates == "data"
        specialist_route = route_query(request.query, visual_words=not data_gates)
        specialist_profile = self._behavior.embedding_profile
        try:
            facets: list[str] = []
            task_type: TaskType = "unknown"
            if self._behavior.facets:
                try:
                    assert self._compiler is not None
                    options = {"choices": request.options or []}
                    if self._behavior.task_conditioned:
                        plan = await asyncio.to_thread(self._compiler.plan, query_text, options)
                        if not isinstance(plan, QueryPlan):
                            raise TypeError("query planner returned an invalid plan")
                        facets = plan.facets
                        task_type = plan.task_type
                    else:
                        facets = await asyncio.to_thread(
                            self._compiler.facets, query_text, options
                        )
                except Exception:  # BROAD-CATCH: original query remains a complete fallback
                    facet_fallback = True
            corpus = await self._corpus_status(tenant)
            corpus_scope = tenant
            store = self._repository.tenant_store(tenant)
            retriever = self._retriever
            if specialist_route == "context" and self._behavior.context_specialist:
                specialist_profile = self._behavior.context_embedding_profile
                store = self._repository.specialist_store(tenant, specialist_profile)
                retriever = self._specialist_retrievers[specialist_profile]
                corpus = await self._corpus_status(
                    specialist_tenant(tenant, specialist_profile)
                )
                corpus_scope = specialist_tenant(tenant, specialist_profile)
            if self._behavior.learned_sparse:
                await asyncio.to_thread(self._repository.verify_sparse_coverage, tenant)
            run = await asyncio.to_thread(
                retriever.search,
                store,
                query_text,
                facets,
                # An image-only query reaches the text leg as the "[image evidence]"
                # placeholder; reranking text against that string only adds noise and a
                # provider call, so such a Search keeps the fused order.
                rerank=self.reranker_enabled and query_has_text,
                learned_sparse=self._behavior.learned_sparse,
                code_aware=self._behavior.code_aware,
                canonical_bm25=self._behavior.canonical_bm25,
                exact_dense=self._behavior.exact_dense,
                # Code4's frozen tie-breaker is defined only for its raw, word-windowed
                # corpus. Context4 stores the same logical memories but also admits
                # compiler records, which deliberately have no Code4 window segment.
                # Applying the Code4 order there turns a valid conversational Search
                # into a public 422 instead of preserving the Context4 retrieval path.
                stable_window_order=(
                    self._behavior.stable_window_order
                    and (
                        self._searches_raw_windows(retriever)
                        if data_gates
                        else specialist_route == "code"
                    )
                ),
                atomic_rescue=self._atomic_rescue_binding(corpus, corpus_scope),
            )
            if self.graph_sidecar:
                try:
                    # The sidecar embeds with the primary retriever. When that is also the
                    # retriever this Search used (the Code route), its query vector is the one the
                    # sidecar would compute, so it is passed rather than embedded again; the
                    # Context route embedded with another model, and the sidecar embeds its own.
                    run = await asyncio.to_thread(
                        self._retriever.apply_graph_sidecar,
                        self._repository.graph_store(tenant),
                        query_text,
                        run,
                        query_vector=run.query_vector if retriever is self._retriever else None,
                    )
                except Exception:  # BROAD-CATCH: byte-identical raw ranking is mandatory fallback
                    run = self._retriever.graph_fallback(run)
            reranker_fallback = run.reranker_fallback
            visual_route = (
                not self._behavior.context_specialist or specialist_route == "multimodal"
            )
            # The data gates run the visual leg wherever ``dual`` would, gated on the tenant
            # (``multimodal_scope`` reports ``dual`` under them).
            scope = self.multimodal_scope
            if self._behavior.multimodal_native and (visual_route or scope == "dual"):
                visual_hits: list[ScoredChunk] | None
                if visual_route:
                    # The image leg leads on this route. A transient provider answer is retried
                    # inside the leg's share of the budget; past it, a query that has text is
                    # served the text ranking already computed (CCA U-48). A query with no text
                    # has no such ranking (its text leg searched the "[image evidence]"
                    # placeholder), so its failure still raises: a retryable 503 as before, or the
                    # permanent 422 for a query image Pillow cannot read (CCA V-02, V-03).
                    try:
                        visual_hits = await asyncio.wait_for(
                            self._visual_leg_hits(tenant, request.query, visual_route=True),
                            timeout=stage_budget(VISUAL_ROUTE_LEG_SECONDS),
                        )
                    except (UnidentifiedImageError, DecompressionBombError):
                        raise
                    except Exception as exc:  # BROAD-CATCH: fail-open only for a query with text
                        if not query_has_text:
                            raise
                        log.warning(
                            "visual_leg_failed",
                            extra={"error_class": type(exc).__name__, "visual_route": True},
                        )
                        visual_hits = None
                else:
                    # Off the visual route the leg adds images to a complete text ranking, so a
                    # slow or failing multimodal provider or store costs the images, never the
                    # Search. The query client gives up at VISUAL_QUERY_TIMEOUT_SECONDS (plus
                    # its connect retries), so the worker thread may outlive this wait by some
                    # seconds; the Search does not.
                    try:
                        visual_hits = await asyncio.wait_for(
                            self._visual_leg_hits(tenant, request.query, visual_route=False),
                            timeout=stage_budget(OFF_ROUTE_VISUAL_LEG_SECONDS),
                        )
                    except Exception as exc:  # BROAD-CATCH: fail-open, the text ranking is complete
                        log.warning("visual_leg_failed", extra={"error_class": type(exc).__name__})
                        visual_hits = None
                # Off the visual route, a tenant with no image memories must get exactly the
                # ranking it gets today (MM-1 pre-registration, apparatus check 1).
                if visual_hits is not None and (visual_route or visual_hits):
                    # A query with no text reached the text leg as the "[image evidence]"
                    # placeholder, which every image-only memory also stores, so that half of the
                    # fusion was an arbitrary order at equal weight. When the image leg found
                    # something, it alone ranks such a query (CCA U-17).
                    text_hits = run.hits if query_has_text or not visual_hits else []
                    run.hits[:] = fuse_hits(text_hits, visual_hits)
                    visual_leg = True
            if self.image_text_leg:
                query_sidecars = getattr(self._repository, "query_image_text", None)
                sidecar_hits = (
                    await asyncio.to_thread(query_sidecars, tenant, query_text, 20)
                    if query_sidecars is not None
                    else []
                )
                # A sidecar hit stands for its parent image message: the leg adds parents,
                # never the machine-read text itself, and a tenant with no sidecars gets
                # exactly today's ranking.
                if sidecar_hits:
                    parent_order = list(
                        dict.fromkeys(
                            str(hit.chunk.metadata.get("primary_id", "")) for hit in sidecar_hits
                        )
                    )
                    parents = await asyncio.to_thread(
                        self._repository.tenant_store(tenant).chunks_by_ids, parent_order
                    )
                    parent_hits = [
                        ScoredChunk(parents[parent_id], 1.0 / (rank + 1))
                        for rank, parent_id in enumerate(parent_order)
                        if parent_id in parents
                    ]
                    if parent_hits:
                        run.hits[:] = fuse_hits(run.hits, parent_hits)
                        image_text_leg = True
            if self.last_window_append:
                lookup = getattr(store, "chunks_for_source", None)
                if lookup is not None:
                    try:
                        extended, last_windows_added = await asyncio.to_thread(
                            with_last_windows, run.hits, lookup
                        )
                        run.hits[:] = extended
                    except Exception as exc:  # BROAD-CATCH: fail-open, the ranking without last windows is complete
                        log.warning("last_window_failed", extra={"error_class": type(exc).__name__})
                        last_windows_added = 0
            # R2-1, after every retrieval leg and before rendering truncates to top_k, so a dropped
            # item is replaced from lower ranks.
            forget.mode = self.forget_mode
            # The route gate exempts the code route (so the data route gates, which send
            # visual-word text there, require the ledger gate); the ledger gate lets the tenant's
            # own ledger decide, which is empty for a user who never asked to forget.
            if forget.mode != "off" and (
                self.forget_gate == "ledger" or specialist_route != "code"
            ):
                try:
                    forget_entries = await self._forget_entries(tenant)
                except Exception as exc:  # BROAD-CATCH: fail-open, served exactly as with the mode off
                    log.warning("forget_ledger_failed", extra={"error_class": type(exc).__name__})
                    forget.failed = True
                    forget_entries = []
                forget.requests_available = len(forget_entries)
            # Under the ledger gate stub and drop also reach code windows, where cutting a sentence
            # at every "." breaks the code and dropping it hides what a task needs: they leave a
            # code-shaped item as written, and it is annotated instead (audit of #812). Only on the
            # code route: the detector reads "D.C." or "journal.md" in prose as code, and off the
            # code route the route gate already acted, so every other route serves exactly that.
            protect_code = (
                forget.mode in {"drop", "stub"}
                and self.forget_gate == "ledger"
                and specialist_route == "code"
            )
            keep_code = message_looks_like_code if protect_code else None
            forget_applied: set[str] = set()
            if forget_entries and forget.mode == "drop":
                kept, _ = await asyncio.to_thread(
                    functools.partial(drop_hits, run.hits, forget_entries, keep=keep_code)
                )
                # What the response reports is what the drop changed among the candidates that
                # would have been served, not the pool: most pool drops were never going to be.
                _, served_applied = await asyncio.to_thread(
                    functools.partial(
                        drop_hits, run.hits[: request.top_k], forget_entries, keep=keep_code
                    )
                )
                forget_applied |= served_applied
                still_kept = {id(hit) for hit in kept}
                forget.items_dropped = sum(
                    id(hit) not in still_kept for hit in run.hits[: request.top_k]
                )
                forget.candidates_dropped = len(run.hits) - len(kept)
                forget.requests_applied = len(served_applied)
                run.hits[:] = kept
            if self._behavior.multimodal_preserve and (
                visual_route
                or (
                    scope != "route"
                    # A primary from the text leg carries ``multimodal_parent_id``; an image
                    # only the visual leg found arrives as its vector chunk, which does not. Both
                    # need the preserved renderer, or the image is served as its placeholder text.
                    and any(
                        "multimodal_parent_id" in hit.chunk.metadata
                        or hit.chunk.metadata.get("record_type") == "multimodal_vector"
                        for hit in run.hits
                    )
                )
            ):
                parent_ids = list(
                    dict.fromkeys(
                        str(hit.chunk.metadata.get("multimodal_parent_id", hit.chunk.id))
                        for hit in run.hits
                    )
                )
                primary_by_id = await asyncio.to_thread(store.chunks_by_ids, parent_ids)
                # Media rows in ranked order, read only as far as the renderer goes (top_k and
                # the response media budget), and rendered off the event loop: each image is
                # decoded there (CCA U-23).
                media_by_id = LazyMedia(
                    [
                        media_id
                        for parent_id in parent_ids
                        for media_id in manifest_media_ids(primary_by_id.get(parent_id))
                    ],
                    self._repository.media_store(tenant).chunks_by_ids,
                    batch=MEDIA_FETCH_BATCH,
                )
                items = await asyncio.to_thread(
                    functools.partial(
                        render_preserved,
                        run.hits,
                        primary_by_id=primary_by_id,
                        media_by_id=media_by_id,
                        top_k=request.top_k,
                    )
                )
            elif self._behavior.pack:
                items = pack_evidence(
                    run.hits,
                    query_text,
                    top_k=request.top_k,
                    char_budget=self._behavior.context_chars or self._context_chars,
                    superseded_ids=run.superseded_ids,
                    task_type=task_type,
                )
            elif self._behavior.raw_rescue_tail:
                items = render_multiview_evidence(
                    run.hits,
                    query_text,
                    top_k=request.top_k,
                    superseded_ids=run.superseded_ids,
                )
            else:
                items = render_full_evidence(
                    run.hits,
                    query_text,
                    top_k=CANDIDATE_WIDTH if compact is not None else request.top_k,
                    superseded_ids=run.superseded_ids,
                )
            if self.speaker_marks or self.session_coalesce:
                # Before forget's stub: composing reads the stored word positions, which a
                # rewritten window would no longer match.
                try:
                    items = await asyncio.to_thread(
                        functools.partial(
                            compose_items,
                            items,
                            speakers=self.speaker_marks,
                            coalesce=self.session_coalesce,
                        )
                    )
                except Exception as exc:  # BROAD-CATCH: fail-open, the windows are served as rendered
                    log.warning("window_compose_failed", extra={"error_class": type(exc).__name__})
            if forget_entries and forget.mode == "stub":
                items, stub_applied, forget.items_stubbed = await asyncio.to_thread(
                    functools.partial(stub_items, items, forget_entries, keep=keep_code)
                )
                forget.requests_applied = len(stub_applied)
                forget_applied |= stub_applied
            if self._behavior.dated_search_content:
                items = dated_items(items)
            if self.dated_multimodal_content:
                items = dated_multimodal_items(items)
            if self.same_subject_order:
                items = same_subject_adjacent(items)
            # The route gate never resolves on the code route: a code window's ``date.today()``
            # must reach the reader as written (K6, 2026-09-26; every AML Coding Search routes
            # to code). The content gate (W4) resolves on every route and skips code instead.
            # The data route gates send visual-word text to code too, so they require it.
            content_gate = self.relative_times_gate == "content"
            if self.resolved_relative_times and (content_gate or specialist_route != "code"):
                # Off the event loop: 25 to 50 ms per 100 items measured 2026-09-27 (cca789b).
                items = await asyncio.to_thread(
                    functools.partial(
                        resolve_relative_times,
                        items,
                        render=self.relative_times_render,
                        skip_code=content_gate,
                    )
                )
            if self.image_text_shown:
                by_parent = getattr(self._repository, "image_text_by_parent", None)
                if by_parent is not None:
                    sidecar_texts = await asyncio.to_thread(
                        by_parent, tenant, [item.id for item in items]
                    )
                    items = shown_items(items, sidecar_texts)
            if forget_entries and forget.mode == "annotate":
                items, noted, forget.items_annotated = await asyncio.to_thread(
                    annotate_items, items, forget_entries
                )
                forget.requests_applied = len(noted)
            elif forget_entries and protect_code:
                # A code item that stub or drop left as written still states its target: say so.
                # Only code counts: prose those modes chose to serve stays exactly as they serve it.
                items, noted, forget.items_annotated = await asyncio.to_thread(
                    functools.partial(annotate_items, items, forget_entries, only=keep_code)
                )
                if noted:
                    forget.requests_applied = len(forget_applied | noted)
            if compact is not None:
                items = await asyncio.to_thread(
                    compact.pack, query_text, items, top_k=request.top_k,
                    allow_rerank=self._textual_rerank and forget.mode == "off",
                )
            return SearchResponse(
                data=items,
                facet_fallback=facet_fallback,
                reranker_fallback=reranker_fallback,
                task_type=task_type,
                specialist_route=specialist_route,
                visual_leg=visual_leg,
                image_text_leg=image_text_leg,
                last_windows_added=last_windows_added,
                forget_mode=forget.mode,
                forget_requests_applied=forget.requests_applied,
                forget_items_dropped=forget.items_dropped,
                forget_items_stubbed=forget.items_stubbed,
                forget_items_annotated=forget.items_annotated,
                specialist_embedding_profile=(
                    MULTIMODAL_EMBEDDING_PROFILE
                    if specialist_route == "multimodal" and self._behavior.multimodal_native
                    else specialist_profile
                ),
                reranker_attempted=run.reranker_attempted,
                reranker_completed=run.reranker_completed,
                reranker_provider="voyage" if run.reranker_attempted else "none",
                # RK-1: the model the service loaded, not the config default (which named
                # rerank-2.5 on every header while rerank-3 served).
                reranker_model=(
                    (self.rerank_model or DEFAULT_RERANK_MODEL)
                    if run.reranker_attempted
                    else "none"
                ),
                candidate_input_count=run.candidate_input_count,
                candidate_output_count=run.candidate_output_count,
                candidate_permutation_valid=run.candidate_permutation_valid,
                top_10_order_changed=run.top_10_order_changed,
                top_10_membership_changed=run.top_10_membership_changed,
                top_100_order_changed=run.top_100_order_changed,
                top_100_membership_changed=run.top_100_membership_changed,
                candidate_character_count=run.candidate_character_count,
                rerank_ms=run.rerank_ms,
                estimated_reranker_cost_usd=(
                    (
                        run.candidate_character_count
                        + run.query_character_count * run.candidate_input_count
                    )
                    / 4
                    / 1_000_000
                    * RERANK_PRICE_USD_PER_MILLION_TOKENS
                    if run.reranker_attempted
                    else 0.0
                ),
                generation_id=str(corpus["generation_id"]),
                corpus_sha256=str(corpus["corpus_sha256"]),
                code_aware_attempted=run.code_aware_attempted,
                code_aware_fallback=run.code_aware_fallback,
                code_profile=run.code_profile,
                code_rrf_weight=run.code_rrf_weight,
                code_query_token_count=run.code_query_token_count,
                code_match_candidate_count=run.code_match_candidate_count,
                code_top_10_order_changed=run.code_top_10_order_changed,
                code_top_10_membership_changed=run.code_top_10_membership_changed,
                code_top_100_order_changed=run.code_top_100_order_changed,
                code_top_100_membership_changed=run.code_top_100_membership_changed,
                neighbour_seed_limit=run.neighbour_seed_limit,
                neighbour_seed_count=run.neighbour_seed_count,
                neighbour_activated_seed_count=run.neighbour_activated_seed_count,
                neighbour_ineligible_seed_count=run.neighbour_ineligible_seed_count,
                neighbour_restored_count=run.neighbour_restored_count,
                neighbour_invalid_count=run.neighbour_invalid_count,
                code_duplicate_output_count=run.code_duplicate_output_count,
                graph_attempted=run.graph_attempted,
                graph_fallback=run.graph_fallback,
                graph_profile=run.graph_profile,
                graph_relation_hits=run.graph_relation_hits,
                graph_candidate_count=run.graph_candidate_count,
                graph_promoted_count=run.graph_promoted_count,
                graph_invalid_relation_count=run.graph_invalid_relation_count,
                graph_top_10_order_changed=run.graph_top_10_order_changed,
                graph_top_100_membership_changed=run.graph_top_100_membership_changed,
                atomic_rescue_attempted=run.atomic_rescue_attempted,
                atomic_rescue_active=run.atomic_rescue_active,
                atomic_rescue_fallback=run.atomic_rescue_fallback,
                atomic_rescue_candidate_available=run.atomic_rescue_candidate_available,
            )

        finally:
            log.info(
                "hosted_search_complete",
                extra={
                    "tenant_digest": tenant.removeprefix("aml_")[:16],
                    "query_digest": canonical_digest(request.query)[:16],
                    "latency_ms": round((time.perf_counter() - started) * 1_000, 3),
                    "facet_fallback": facet_fallback,
                    "reranker_fallback": reranker_fallback,
                    "task_type": task_type,
                    "specialist_route": specialist_route,
                    "specialist_embedding_profile": specialist_profile,
                    "reranker_attempted": bool(run and run.reranker_attempted),
                    "reranker_completed": bool(run and run.reranker_completed),
                    "candidate_input_count": run.candidate_input_count if run else 0,
                    "candidate_output_count": run.candidate_output_count if run else 0,
                    "candidate_permutation_valid": (
                        run.candidate_permutation_valid if run else False
                    ),
                    "candidate_character_count": run.candidate_character_count if run else 0,
                    "rerank_ms": round(run.rerank_ms, 3) if run else 0.0,
                    "code_aware_attempted": bool(run and run.code_aware_attempted),
                    "code_profile": run.code_profile if run else "none",
                    "code_query_token_count": run.code_query_token_count if run else 0,
                    "code_match_candidate_count": run.code_match_candidate_count if run else 0,
                    "neighbour_seed_count": run.neighbour_seed_count if run else 0,
                    "neighbour_restored_count": run.neighbour_restored_count if run else 0,
                    "graph_attempted": bool(run and run.graph_attempted),
                    "graph_fallback": bool(run and run.graph_fallback),
                    "graph_relation_hits": run.graph_relation_hits if run else 0,
                    "graph_candidate_count": run.graph_candidate_count if run else 0,
                    "graph_promoted_count": run.graph_promoted_count if run else 0,
                    "graph_invalid_relation_count": (
                        run.graph_invalid_relation_count if run else 0
                    ),
                    "atomic_rescue_attempted": bool(run and run.atomic_rescue_attempted),
                    "atomic_rescue_active": bool(run and run.atomic_rescue_active),
                    "atomic_rescue_fallback": bool(run and run.atomic_rescue_fallback),
                    "atomic_rescue_fallback_reason": (
                        run.atomic_rescue_fallback_reason if run else ""
                    ),
                    "atomic_rescue_candidate_available": bool(
                        run and run.atomic_rescue_candidate_available
                    ),
                    "bm25_cache": run.bm25_cache if run else "none",
                    "bm25_ms": round(run.bm25_ms, 3) if run else 0.0,
                    # LW-1 windows appended before rendering; top_k and the renderer may drop some.
                    "last_windows_added": last_windows_added,
                    # R2-1 counts only, never text.
                    "forget_mode": forget.mode,
                    "forget_requests_available": forget.requests_available,
                    "forget_requests_applied": forget.requests_applied,
                    "forget_items_dropped": forget.items_dropped,
                    "forget_candidates_dropped": forget.candidates_dropped,
                    "forget_items_stubbed": forget.items_stubbed,
                    "forget_items_annotated": forget.items_annotated,
                    "forget_failed": forget.failed,
                },
            )

    @property
    def variant_name(self) -> str:
        return self._behavior.name

    @property
    def embedding_profile(self) -> str:
        return self._behavior.embedding_profile

    @property
    def lexical_profile(self) -> str:
        return BM25_PROFILE if self._behavior.canonical_bm25 else "postgres-english-tsvector"

    @property
    def word_window_size(self) -> int | None:
        return self._behavior.word_window_size

    @property
    def word_window_stride(self) -> int | None:
        return self._behavior.word_window_stride

    @property
    def exact_dense(self) -> bool:
        return self._behavior.exact_dense

    @property
    def ordering_profile(self) -> str:
        return (
            "source-session-c-collation-segment-v1"
            if self._behavior.stable_window_order
            else "chunk-id-v1"
        )

    @property
    def window_renderer_profile(self) -> str:
        if self._behavior.per_track_windows:
            return "per-track-coding-content-only-v1"
        return (
            "message-content-only-v1"
            if self._behavior.content_only_windows
            else "timestamp-role-content-v1"
        )

    @property
    def anchor_prior_records(self) -> str:
        return self._behavior.anchor_prior_records

    @property
    def anchor_compile_max_payload_chars(self) -> int | None:
        return self._behavior.anchor_compile_max_payload_chars

    @property
    def anchor_compile_output(self) -> str:
        return self._behavior.anchor_compile_output

    @property
    def anchor_prior_records_max_chars(self) -> int | None:
        return self._behavior.anchor_prior_records_max_chars

    @property
    def compile_resend_truncated(self) -> bool:
        return self._behavior.compile_resend_truncated

    @contextlib.asynccontextmanager
    async def tenant_gate(
        self, tenant: str, *, max_waiters: int | None = None, budget: float | None = None
    ) -> AsyncIterator[None]:
        """Queue one mutation of ``tenant`` behind the user's earlier ones, first in, first out.

        Off (``tenant_lock_wait_seconds`` 0, served): enters at once, and the mutation waits on
        the cross-process tenant lock as served, which the pool's 25 s statement timeout cancels.

        On: every Add, delete and sparse backfill of the user queues here, in arrival order and
        holding nothing (no Add slot, thread or connection), and only the head of the queue goes
        on to take the tenant lock, which is then free unless another process holds it. The app
        enters the gate before it takes an Add slot, so a queued Add never idles a slot another
        user could use. ``TenantLockBusy`` (nothing read or stored) when the queue already has
        ``max_waiters`` waiting, when the wait reaches the budget, or once shutdown has begun.
        """
        wait: float = self.tenant_lock_wait_seconds
        if wait <= 0:
            yield
            return
        if budget is not None:
            # A caller's bound applies only when the queue is on: it never switches it on.
            wait = budget
        digest = tenant.removeprefix("aml_")[:16]
        self.ensure_tenant_queue_running()
        gate = self._tenant_gates.get(tenant)
        if gate is None:
            gate = self._tenant_gates[tenant] = _TenantGate(asyncio.Lock())
        # ``users`` counts the holder and every waiter, including a waiter just woken whose turn
        # has not run yet (the lock reads free then), so it is the cap's count, not ``locked()``.
        waiting = gate.users - 1
        if max_waiters is not None and gate.users > 0 and waiting >= max_waiters:
            log.warning("hosted_tenant_queue_full", extra={"tenant_digest": digest, "waiting": waiting})
            raise TenantLockBusy(f"{waiting} mutations of this user are already queued")
        gate.users += 1
        started = time.monotonic()
        try:
            try:
                await asyncio.wait_for(gate.lock.acquire(), timeout=wait)
            except TimeoutError:
                log.warning(
                    "hosted_tenant_queue_busy",
                    extra={"tenant_digest": digest, "budget_seconds": wait},
                )
                raise TenantLockBusy(f"this user's queue stayed busy for {wait} s") from None
            try:
                self.ensure_tenant_queue_running()
                waited_ms = round((time.monotonic() - started) * 1_000, 3)
                if waited_ms >= 1.0:
                    log.info(
                        "hosted_tenant_queue_waited",
                        extra={"tenant_digest": digest, "waited_ms": waited_ms},
                    )
                yield
            finally:
                gate.lock.release()
        finally:
            gate.users -= 1
            if gate.users == 0 and self._tenant_gates.get(tenant) is gate:
                del self._tenant_gates[tenant]

    def ensure_tenant_queue_running(self) -> None:
        """Refuse a queued mutation after shutdown, including after a global Add slot wait.

        This check and the mutation's start must have no intervening await. An unset tenant
        queue retains its existing behavior.
        """
        if self._stopping and self.tenant_lock_wait_seconds > 0:
            raise TenantLockBusy("the service is shutting down")

    def begin_shutdown(self) -> None:
        """Stop starting queued mutations: each answers ``TenantLockBusy`` on reaching its turn."""
        self._stopping = True

    @property
    def tenant_lock_wait_seconds(self) -> int:
        """``RECALL_AML_TENANT_LOCK_WAIT_SECONDS``: how long a mutation may queue for its user.

        Unset or 0 keeps the served blocking wait. When set, whole seconds within
        ``TENANT_LOCK_WAIT_RANGE``; the app also refuses it without #806's response budget.
        Read at startup, so a bad value stops the service.
        """
        configured = os.environ.get(ENV_TENANT_LOCK_WAIT, "").strip()
        if not configured or (configured.isascii() and configured.isdigit() and int(configured) == 0):
            return 0
        low, high = TENANT_LOCK_WAIT_RANGE
        if not (configured.isascii() and configured.isdigit()) or not low <= int(configured) <= high:
            raise ValueError(
                f"{ENV_TENANT_LOCK_WAIT} must be 0 or whole seconds from {low} to {high}, "
                f"not {configured!r}"
            )
        return int(configured)

    @property
    def stop_on_credit_exhausted(self) -> bool:
        """``RECALL_AML_STOP_ON_CREDIT_EXHAUSTED`` (1/0) when set, else the variant's setting."""
        return _env_flag(
            "RECALL_AML_STOP_ON_CREDIT_EXHAUSTED", self._behavior.stop_on_credit_exhausted
        )

    @property
    def search_content_profile(self) -> str:
        profile = "created-at-header-v1" if self._behavior.dated_search_content else "content-v1"
        if self.dated_multimodal_content:
            profile += "+multimodal-created-at-v1"
        if self.same_subject_order:
            profile += "+same-subject-adjacent-v1"
        # W2 is requested here; it acts on windows that carry render facts (every text renderer
        # C9 uses, not `pack_evidence`, and not windows stored before W2).
        if self.speaker_marks:
            profile += "+speaker-marks-v1"
        if self.session_coalesce:
            profile += "+session-coalesce-v1"
        if self.resolved_relative_times:
            profile += "+relative-times-resolved-v1"
            if self.relative_times_gate == "content":
                profile += "+t1-content-gate-v1"
            if self.relative_times_render != "v1":
                profile += f"+t1-render-{self.relative_times_render}"
        if self.image_text_shown:
            profile += "+image-text-shown-v1"
        return profile

    @property
    def multimodal_scope(self) -> str:
        """The effective scope: ``RECALL_AML_MULTIMODAL_SCOPE`` when set, else the variant's.

        The ``data`` route gates run the visual leg as ``dual`` does, gated on the tenant, so the
        effective scope is then ``dual``, and ``/version`` reports that.
        """
        configured = os.environ.get("RECALL_AML_MULTIMODAL_SCOPE", "").strip().lower()
        scope = configured or self._behavior.multimodal_scope
        if scope not in MULTIMODAL_SCOPES:
            raise ValueError(f"unknown multimodal scope: {scope!r}")
        return "dual" if self.route_gates == "data" else scope

    @property
    def dated_multimodal_content(self) -> bool:
        """``RECALL_AML_DATED_MULTIMODAL`` (1/0) when set, else the variant's setting."""
        return _env_flag("RECALL_AML_DATED_MULTIMODAL", self._behavior.dated_multimodal_content)

    @property
    def last_window_append(self) -> bool:
        """``RECALL_AML_LAST_WINDOW`` (1/0) when set, else the variant's setting."""
        return _env_flag("RECALL_AML_LAST_WINDOW", self._behavior.last_window_append)

    @property
    def feedback_guard(self) -> bool:
        """``RECALL_AML_FEEDBACK_GUARD`` (1/0): drop failed answer-feedback records at Add.

        Off unless set (``recall_aml.feedback_guard``); no variant turns it on.
        """
        return _env_flag(FEEDBACK_GUARD_ENV, False)

    @property
    def forget_mode(self) -> ForgetMode:
        """``RECALL_AML_FORGET`` (off, drop, stub, annotate) when set, else the variant's.

        Add writes the ledger only while this is not ``off``; set it before the first Add.
        """
        configured = os.environ.get(FORGET_ENV, "")
        return parse_mode(configured if configured.strip() else self._behavior.forget_suppression)

    @property
    def forget_gate(self) -> str:
        """``RECALL_AML_FORGET_GATE`` when set, else the variant's (``HostedVariant.forget_gate``).

        ``ledger`` suppresses on every route, gated only by the tenant's forget ledger. The
        design's reason: 246 of 253 PersonaMem-v2 forget Searches route to code as sent, while the
        detector finds no request in any of 196 Coding sessions (recall-lab route architecture
        design, 2026-09-28). Unset is ``route``, as built.
        """
        configured = os.environ.get(FORGET_GATE_ENV, "").strip().lower()
        gate = configured or self._behavior.forget_gate
        if gate not in FORGET_GATES:
            raise ValueError(
                f"unknown forget gate: {FORGET_GATE_ENV} must be one of "
                f"{', '.join(FORGET_GATES)}, not {gate!r}"
            )
        return gate

    @property
    def forget_suppression_profile(self) -> dict[str, object]:
        """What R2-1 will do, as ``/version`` reports it."""
        return {
            "mode": self.forget_mode,
            "detector": FORGET_DETECTOR,
            "confirmation": "none",
            "code_route": (
                "exempt"
                if self.forget_gate == "route"
                else "ledger-gated" if self.forget_mode != "off" else "off"
            ),
        }

    @property
    def route_gates(self) -> str:
        """``RECALL_AML_ROUTE_GATES`` when set, else the variant's (``HostedVariant.route_gates``)."""
        configured = os.environ.get("RECALL_AML_ROUTE_GATES", "").strip().lower()
        gates = configured or self._behavior.route_gates
        if gates not in ROUTE_GATES:
            raise ValueError(
                f"unknown route gates: RECALL_AML_ROUTE_GATES must be one of "
                f"{', '.join(ROUTE_GATES)}, not {gates!r}"
            )
        return gates

    def _check_data_gates(self, repository: Repository) -> None:
        """Refuse a ``data`` configuration that would silently change another option's reach.

        Under ``data`` a visual word in plain text takes the code route. Two options key on that
        route to mean Coding traffic: T-1's route gate never resolves there, and R2-1 forget
        exempts it. So ``data`` with either would quietly stop resolving dates, or honouring forget
        requests, for Textual questions that mention a photo or a chart (audit of #810, reported
        by six auditors). T-1 must use its content gate, and forget its ledger gate (#812).
        """
        if self.resolved_relative_times and self.relative_times_gate != "content":
            raise ValueError(
                "RECALL_AML_ROUTE_GATES=data sends a visual word in plain text to the code route, "
                "where T-1's route gate never resolves: set RECALL_AML_T1_GATE=content with it"
            )
        if self.forget_mode != "off" and self.forget_gate != "ledger":
            raise ValueError(
                f"RECALL_AML_ROUTE_GATES=data sends a visual word in plain text to the code route, "
                f"which forget's route gate exempts: set {FORGET_GATE_ENV}=ledger with "
                f"{FORGET_ENV}={self.forget_mode}"
            )
        configured_scope = os.environ.get("RECALL_AML_MULTIMODAL_SCOPE", "").strip().lower()
        if configured_scope and configured_scope != "dual":
            raise ValueError(
                f"RECALL_AML_ROUTE_GATES=data runs the visual leg as dual does; "
                f"RECALL_AML_MULTIMODAL_SCOPE={configured_scope} would be ignored"
            )
        if not callable(getattr(repository, "has_multimodal_vectors", None)):
            raise ValueError(
                "RECALL_AML_ROUTE_GATES=data needs a repository that reports a tenant's image "
                "vectors (has_multimodal_vectors)"
            )

    @property
    def resolved_relative_times(self) -> bool:
        """``RECALL_AML_RESOLVE_RELATIVE_TIMES`` (1/0) when set, else the variant's setting."""
        return _env_flag(
            "RECALL_AML_RESOLVE_RELATIVE_TIMES", self._behavior.resolved_relative_times
        )

    @property
    def relative_times_gate(self) -> str:
        """``RECALL_AML_T1_GATE`` (route or content) when set, else the variant's setting."""
        configured = os.environ.get("RECALL_AML_T1_GATE", "").strip().lower()
        gate = configured or self._behavior.relative_times_gate
        if gate not in RELATIVE_TIMES_GATES:
            raise ValueError(
                f"RECALL_AML_T1_GATE must be one of {', '.join(RELATIVE_TIMES_GATES)}, not {gate!r}"
            )
        return gate

    @property
    def relative_times_render(self) -> str:
        """``RECALL_AML_T1_RENDER`` (v1 or v2) when set, else the variant's setting."""
        configured = os.environ.get("RECALL_AML_T1_RENDER", "").strip().lower()
        render = configured or self._behavior.relative_times_render
        if render not in RENDER_VERSIONS:
            raise ValueError(
                f"RECALL_AML_T1_RENDER must be one of {', '.join(RENDER_VERSIONS)}, not {render!r}"
            )
        return render

    @property
    def speaker_marks(self) -> bool:
        """``RECALL_AML_SPEAKER_MARKS`` (1/0) when set, else the variant's setting."""
        return _env_flag("RECALL_AML_SPEAKER_MARKS", self._behavior.speaker_marks)

    @property
    def session_coalesce(self) -> bool:
        """``RECALL_AML_SESSION_COALESCE`` (1/0) when set, else the variant's setting."""
        return _env_flag("RECALL_AML_SESSION_COALESCE", self._behavior.session_coalesce)

    @property
    def reranker_enabled(self) -> bool:
        """RK-1: whether a Search reranks, per ``reranker_switch``."""
        return reranker_switch(self._behavior)

    @property
    def image_text_build(self) -> bool:
        """``RECALL_AML_IMAGE_TEXT_BUILD`` (1/0) when set, else the variant's setting."""
        return _env_flag("RECALL_AML_IMAGE_TEXT_BUILD", self._behavior.image_text_build)

    @property
    def image_text_shown(self) -> bool:
        """``RECALL_AML_IMAGE_TEXT_SHOWN`` (1/0) when set, else the variant's setting."""
        return _env_flag("RECALL_AML_IMAGE_TEXT_SHOWN", self._behavior.image_text_shown)

    @property
    def image_text_leg(self) -> bool:
        """The MM-4 leg: on with ``RECALL_AML_IMAGE_TEXT_LEG``, and always when text is shown."""
        return self.image_text_shown or _env_flag(
            "RECALL_AML_IMAGE_TEXT_LEG", self._behavior.image_text_leg
        )

    @property
    def image_text_profile(self) -> dict[str, object]:
        """What MM-4 will do, as ``/version`` reports it."""
        extractor = self._image_text_extractor
        return {
            "build": self.image_text_build,
            "leg": self.image_text_leg,
            "shown": self.image_text_shown,
            "model": extractor.model if extractor is not None else "none",
        }

    @property
    def same_subject_order(self) -> bool:
        """``RECALL_AML_SAME_SUBJECT_ORDER`` (1/0) when set, else the variant's setting."""
        return _env_flag("RECALL_AML_SAME_SUBJECT_ORDER", self._behavior.same_subject_order)

    @property
    def active_components(self) -> dict[str, bool]:
        components = {
            "compiler": self._behavior.compiler,
            "facets": self._behavior.facets,
            "reranker": self.reranker_enabled,
            "learned_sparse": self._behavior.learned_sparse,
            "code_aware": self._behavior.code_aware,
            "graph_sidecar": self.graph_sidecar,
            "multimodal_native": self._behavior.multimodal_native,
            "canonical_bm25": self._behavior.canonical_bm25,
            "exact_dense": self._behavior.exact_dense,
        }
        if self._behavior.atomic_rescue:
            components["atomic_rescue"] = True
        if self._behavior.textual_compact:
            components["textual_compact"] = True
            components["textual_voyage_reranker"] = (
                self._textual_rerank and self.forget_mode == "off"
            )
        return components

    def _atomic_rescue_binding(
        self, corpus: dict[str, object], scope_id: str
    ) -> AtomicRescueBinding | None:
        if not self._behavior.atomic_rescue:
            return None
        mode, placement = self.atomic_rescue_mode, self.atomic_rescue_placement
        if self._behavior.atomic_views_at_add:
            assert self._behavior.word_window_size is not None
            return AtomicRescueBinding(
                mode=mode,
                artifact_root="",
                scope_id=scope_id,
                generation_id=str(corpus["generation_id"]),
                calibration_id="",
                pipeline_fingerprint=ATOMIC_VIEW_PROFILE,
                corpus_fingerprint=str(corpus["corpus_sha256"]),
                placement=placement,
                view_store=self._repository.atomic_view_store(scope_id),
                view_query_k=view_query_width(self._behavior.word_window_size),
            )
        return AtomicRescueBinding(
            mode=mode,
            artifact_root=os.environ.get("RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT", "").strip(),
            scope_id=scope_id,
            generation_id=str(corpus["generation_id"]),
            calibration_id=os.environ.get(
                "RECALL_AML_ATOMIC_RESCUE_CALIBRATION_ID", ""
            ).strip(),
            pipeline_fingerprint=os.environ.get(
                "RECALL_AML_ATOMIC_RESCUE_PIPELINE_FINGERPRINT", ""
            ).strip(),
            corpus_fingerprint=str(corpus["corpus_sha256"]),
            placement=placement,
        )

    @property
    def atomic_rescue_mode(self) -> str:
        """The effective mode: the environment when set, else the variant's default."""
        configured = os.environ.get("RECALL_ATOMIC_RESCUE_MODE", "").strip().lower()
        return configured or self._behavior.atomic_rescue_default_mode

    @property
    def atomic_rescue_placement(self) -> str:
        configured = os.environ.get("RECALL_ATOMIC_RESCUE_PLACEMENT", "").strip().lower()
        return configured or self._behavior.atomic_rescue_default_placement

    @property
    def atomic_rescue_profile(self) -> dict[str, object]:
        """What the atomic stage will do, as ``/version`` reports it."""
        if not self._behavior.atomic_rescue:
            return {"enabled": False}
        return {
            "enabled": True,
            "source": "add-time-views" if self._behavior.atomic_views_at_add else "file-artifact",
            "view_profile": ATOMIC_VIEW_PROFILE if self._behavior.atomic_views_at_add else "none",
            "mode": self.atomic_rescue_mode,
            "placement": self.atomic_rescue_placement,
            # The reranker reorders the list after the placement, so the fixed top five and the
            # rescue's rank six hold only when this is false (CCA U-03).
            "reranked_after_placement": self.reranker_enabled,
        }

    @property
    def compiled_kinds(self) -> list[str]:
        return sorted(self._behavior.compiled_kinds or ())

    @property
    def drops_compiler_fallback(self) -> bool:
        return self._behavior.drop_compiler_fallback

    @property
    def multimodal_preserve(self) -> bool:
        return self._behavior.multimodal_preserve

    @property
    def multimodal_native(self) -> bool:
        return self._behavior.multimodal_native

    @property
    def multimodal_embedding_profile(self) -> str:
        return MULTIMODAL_EMBEDDING_PROFILE if self._behavior.multimodal_native else "none"

    @property
    def multimodal_embedding_model(self) -> str:
        return MULTIMODAL_EMBEDDING_MODEL if self._behavior.multimodal_native else "none"

    @property
    def graph_sidecar(self) -> bool:
        """Whether a Search consults the grounded graph: the variant's sidecar AND the compile.

        The graph holds only compiled records, so with the compile off it stays empty and the
        sidecar can only pass the ranking through, at the cost of a fingerprint, a dense and a
        sparse query per Search, plus a second query embedding on the Context route (CCA U-07).
        """
        return self._behavior.graph_sidecar and self._behavior.compiler

    @property
    def context_specialist(self) -> bool:
        return self._behavior.context_specialist

    @property
    def context_embedding_profile(self) -> str:
        return (
            self._behavior.context_embedding_profile
            if self._behavior.context_specialist
            else "none"
        )

    def _searches_raw_windows(self, retriever: HostedRetriever) -> bool:
        """Whether a Search runs over the tenant's raw window store, where Code4's tie order holds.

        The primary retriever searches the tenant store, which holds raw windows only unless the
        variant compiles without the graph sidecar (then compiled records, which have no window
        segment, are stored there too). A specialist retriever searches a store with compiled
        records.
        """
        return retriever is self._retriever and (
            self._behavior.graph_sidecar or not self._behavior.compiler
        )

    async def _visual_leg_hits(
        self, tenant: str, query: ContentValue, *, visual_route: bool
    ) -> list[ScoredChunk] | None:
        """The tenant's image hits for ``query``; ``None`` when an off-route tenant has no images.

        Off the visual route the store is asked first, so a text-only tenant pays no multimodal
        embedding.
        """
        if not visual_route and not await self._tenant_has_image_vectors(tenant):
            return None
        assert self._multimodal_embedder is not None
        embedder = self._multimodal_embedder
        if visual_route:
            # The query client makes one attempt, so on the image route a transient 429 or 5xx is
            # retried here, and only when the backoff and the retry both fit in the leg's own wait
            # (CCA V-03): a long Retry-After ends the leg instead of outliving it.
            leg_wait = stage_budget(VISUAL_ROUTE_LEG_SECONDS)
            if leg_wait is None:  # outside a Search; 0.0 means no budget left, never a retry
                leg_wait = VISUAL_ROUTE_LEG_SECONDS
            visual_vector = await asyncio.to_thread(
                retry_with_backoff,
                lambda: embedder.embed_query(query),
                attempts=VISUAL_ROUTE_ATTEMPTS,
                sleep=backoff_before(time.monotonic() + leg_wait, VISUAL_QUERY_TIMEOUT_SECONDS),
            )
        else:
            visual_vector = await asyncio.to_thread(embedder.embed_query, query)
        return await asyncio.to_thread(
            self._repository.multimodal_store(tenant).query_dense, visual_vector, 100
        )

    async def _tenant_has_image_vectors(self, tenant: str) -> bool:
        """Whether the tenant holds native image vectors, asked of the store on every Search.

        Not cached: an image Add writes its vectors in the same transaction as its text rows and
        before its receipt, so a Search that follows a successful Add must see them. A repository
        that cannot answer is assumed to hold some, which keeps the pre-check's old behaviour for
        ``dual``; the ``data`` gates refuse such a repository at startup.
        """
        probe = getattr(self._repository, "has_multimodal_vectors", None)
        if probe is None:
            return True
        return bool(await asyncio.to_thread(probe, tenant))

    @property
    def specialist_router_profile(self) -> str:
        if not self._behavior.context_specialist:
            return "none"
        if self.route_gates == "data":
            return SPECIALIST_ROUTER_PROFILE + "+visual-words-to-code"
        return SPECIALIST_ROUTER_PROFILE

    @property
    def specialist_fusion_profile(self) -> str:
        return SPECIALIST_FUSION_PROFILE if self._behavior.context_specialist else "none"

    async def health(self) -> dict[str, object]:
        if not self._model_clients_ready:
            raise RuntimeError("mandatory model clients are not ready")
        # /health is public and each check re-reads and hashes every migration file and runs
        # the schema queries on a pooled connection, so a healthy answer is shared for a few
        # seconds and concurrent checks wait for one. A failure is never cached.
        cached = self._health_cache
        if cached is not None and time.monotonic() - cached[0] < HEALTH_CACHE_SECONDS:
            return dict(cached[1])
        async with self._health_lock:
            cached = self._health_cache
            if cached is not None and time.monotonic() - cached[0] < HEALTH_CACHE_SECONDS:
                return dict(cached[1])
            result = await asyncio.to_thread(self._repository.health)
            self._health_cache = (time.monotonic(), dict(result))
            return result

    async def delete_user(self, user_id: str, *, budget: float | None = None) -> int:
        """Delete the user. ``budget`` bounds its wait in the user's queue (the app passes the
        response budget: a delete is a plain request, not an Add flight)."""
        tenant = tenant_for(user_id)
        # In the user's queue when it is on, so a delete never overtakes an earlier Add.
        async with self.tenant_gate(tenant, budget=budget):
            tenant_handle = await asyncio.to_thread(
                self._repository.acquire_request_lock, tenant, TENANT_MUTATION_LOCK_REQUEST_ID
            )
            try:
                return await asyncio.to_thread(self._repository.delete_tenant, tenant)
            finally:
                self._invalidate_corpus_status(tenant, deleted=True)
                # ST-1a: a user created again under this id was never searched. Forgetting on a
                # failed delete too only switches the guard off for this tenant, never on.
                self._asked_questions.forget(tenant)
                await asyncio.to_thread(self._repository.release_request_lock, tenant_handle)

    async def _corpus_status(self, tenant: str) -> dict[str, object]:
        cached = self._corpus_status_cache.get(tenant)
        if cached is not None:
            return dict(cached)
        flight = self._corpus_status_flights.get(tenant)
        if flight is None:
            flight = asyncio.ensure_future(self._compute_corpus_status(tenant))
            self._corpus_status_flights[tenant] = flight
            flight.add_done_callback(functools.partial(self._settle_corpus_status, tenant))
        # Shielded: one waiter being cancelled must not cancel the computation the others share.
        return dict(await asyncio.shield(flight))

    def _settle_corpus_status(
        self, tenant: str, flight: asyncio.Future[dict[str, object]]
    ) -> None:
        """Cache a finished computation, unless a write invalidated it while it ran."""
        if self._corpus_status_flights.get(tenant) is not flight:
            if not flight.cancelled():
                flight.exception()  # retrieved, so an unawaited failure is not reported twice
            return
        del self._corpus_status_flights[tenant]
        if flight.cancelled() or flight.exception() is not None:
            return
        if len(self._corpus_status_cache) >= MAX_CORPUS_STATUS_CACHE_ENTRIES:
            self._corpus_status_cache.pop(next(iter(self._corpus_status_cache)))
        self._corpus_status_cache[tenant] = flight.result()

    async def _compute_corpus_status(self, tenant: str) -> dict[str, object]:
        cached = await asyncio.to_thread(self._repository.corpus_status, tenant)
        if self._behavior.graph_sidecar:
            try:
                graph = await asyncio.to_thread(
                    self._repository.graph_corpus_status, tenant
                )
                cached["chunk_count"] = _status_int(
                    cached, "chunk_count"
                ) + _status_int(graph, "chunk_count")
                cached["compiled_chunk_count"] = _status_int(
                    graph, "compiled_chunk_count"
                )
                cached["source_session_count"] = max(
                    _status_int(cached, "source_session_count"),
                    _status_int(graph, "source_session_count"),
                )
                cached["authored_relation_count"] = _status_int(
                    cached, "authored_relation_count"
                ) + _status_int(graph, "authored_relation_count")
                cached["eligible_relation_count"] = _status_int(
                    cached, "eligible_relation_count"
                ) + _status_int(graph, "eligible_relation_count")
                cached["store_relation_count"] = _status_int(
                    cached, "store_relation_count"
                ) + _status_int(graph, "store_relation_count")
                cached["compiled_corpus_sha256"] = graph[
                    "compiled_corpus_sha256"
                ]
                cached["compiled_kind_counts"] = graph["compiled_kind_counts"]
                cached["compiler_profile_counts"] = graph[
                    "compiler_profile_counts"
                ]
                cached["graph_sidecar_chunk_count"] = graph["chunk_count"]
                cached["graph_corpus_sha256"] = graph["corpus_sha256"]
                cached["corpus_sha256"] = canonical_digest(
                    [cached["raw_corpus_sha256"], graph["corpus_sha256"]]
                )
                cached["graph_status"] = "ready"
            except Exception:  # BROAD-CATCH: Search must retain the raw corpus identity
                cached["graph_status"] = "unavailable"
        return cached

    async def corpus_status(self, user_id: str) -> dict[str, object]:
        return await self._corpus_status(tenant_for(user_id))

    async def prepare_sparse_user(
        self, user_id: str, *, budget: float | None = None
    ) -> dict[str, object]:
        if not self._behavior.learned_sparse:
            raise ValueError(f"{self._behavior.name} has no learned sparse stage")
        tenant = tenant_for(user_id)
        async with self.tenant_gate(tenant, budget=budget):
            handle = await asyncio.to_thread(
                self._repository.acquire_request_lock, tenant, TENANT_MUTATION_LOCK_REQUEST_ID
            )
            try:
                return await asyncio.to_thread(self._repository.backfill_sparse, tenant)
            finally:
                await asyncio.to_thread(self._repository.release_request_lock, handle)
