"""Starlette application exposing the AML hosted memory contract."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import ContextVar
import hmac
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator
from typing import Any, Awaitable, Callable, ParamSpec, TypeVar

from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError
from pydantic import BaseModel, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from recall.errors import IdempotencyConflict
from recall_aml.add_flight import PENDING_RETRY_AFTER_SECONDS, AddFlights, add_identity, within
from recall_aml.compiler import anchor_prompt_digest, facet_prompt_digest, prompt_digest
from recall_aml.config import (
    PLATFORM_SCOPE,
    GENERATION_MODEL,
    GENERATION_PROVIDER,
    PRODUCT_NAME,
    PRODUCT_VERSION,
    RERANK_PRICE_SOURCE_DATE,
    RERANK_PRICE_SOURCE_URL,
    RERANK_PRICE_USD_PER_MILLION_TOKENS,
    RETRIEVAL_PROFILE,
    SCHEMA_VERSION,
    SPARSE_MODEL,
    SPARSE_REVISION,
    HostedSettings,
)
from recall_aml.models import AddRequest, AddResponse, DeleteRequest, SearchRequest
from recall_aml.graph import (
    GRAPH_MAX_PROMOTIONS,
    GRAPH_PROFILE,
    GRAPH_PROTECTED_PREFIX,
    GRAPH_SEED_K,
)
from recall_aml.rerank_switch import DEFAULT_RERANK_MODEL, RERANK_PROVIDER
from recall_aml.retrieval import (
    CANDIDATE_WIDTH,
    CODE_NEIGHBOUR_PREDECESSOR_RADIUS,
    CODE_NEIGHBOUR_SEED_LIMIT,
    CODE_NEIGHBOUR_SUCCESSOR_RADIUS,
    CODE_PROFILE,
    CODE_RRF_WEIGHT,
    RRF_CONSTANT,
)
from recall_aml.search_deadline import SearchDeadlineExceeded
from recall_aml.service import CompilerCreditExhausted, HostedService, TenantLockBusy


log = logging.getLogger("recall_aml")
# 30 MiB decoded media expands to about 40 MiB as Base64. Leave bounded room for JSON and text.
MAX_BODY_BYTES = 44 * 1024 * 1024
#: A body up to this size is decoded on the event loop; a larger one in a worker thread. Decoding
#: an Add of several MiB (JSON parse, surrogate scrub, re-encode, pydantic validation) takes long
#: enough to stall every other request on the loop, while a Search body is a few hundred bytes
#: and would only pay a thread hop.
INLINE_DECODE_MAX_BYTES = 64 * 1024
#: Threads beyond the configured concurrency, for work no semaphore bounds: Delete, corpus status,
#: health, and an Add waiting on another request's tenant lock. (With
#: ``RECALL_AML_TENANT_LOCK_WAIT_SECONDS`` set, a same-user Add waits in its user's queue, which
#: holds no thread, and only another process's lock is waited on.)
EXECUTOR_MARGIN_THREADS = 8
#: AML's attempts at one Add (``recall_aml.add_flight``; as #806 states it, not re-measured here).
AML_ADD_ATTEMPTS = 32
#: Attempts a queued Add may spend waiting for its turn; the rest stay for its own compile.
TENANT_QUEUE_ATTEMPTS = 24
#: How many Add flights may exist at once, per Add slot. Each holds its decoded request until
#: it runs. Past the cap a request waits with its body unread, as every queued Add did before
#: the response budget. ``recall_aml.add_flight``.
FLIGHTS_PER_ADD_SLOT = 2
#: How long shutdown waits for running Add flights before closing the pool: under the unit's
#: ``TimeoutStopSec=30`` (``infra/systemd/recall-aml.service``).
SHUTDOWN_DRAIN_SECONDS = 25.0
ModelT = TypeVar("ModelT", bound=BaseModel)
ResultT = TypeVar("ResultT")
WorkerArgs = ParamSpec("WorkerArgs")
#: The worker threads an Add's preflight started. One may outlive the preflight, holding the
#: decoded body, when the budget runs out first; unset outside a preflight.
_preflight_threads: ContextVar[list[asyncio.Future[Any]] | None] = ContextVar(
    "_preflight_threads", default=None
)


def _authenticated(request: Request, expected: str) -> bool:
    authorization = request.headers.get("authorization", "")
    bearer = authorization[7:] if authorization.lower().startswith("bearer ") else ""
    api_key = request.headers.get("x-api-key", "")
    return any(
        value and hmac.compare_digest(value.encode(), expected.encode())
        for value in (bearer, api_key)
    )


def _authorized_user(configured: str | None, requested: str) -> bool:
    """Bind the shared hosted credential to its configured principal.

    Directly constructed settings remain usable by unit tests, while production settings loaded
    from the environment fail closed in ``HostedSettings.from_env`` and always provide this
    binding.  No caller-controlled header is accepted as an identity substitute.

    ``PLATFORM_SCOPE`` is the one explicit exception: the key belongs to an evaluation platform
    that legitimately writes and searches under a different ``user_id`` per sample (the official
    AML run does), so it may act for any user. Isolation between those users is still enforced
    below this check, by the per-user tenant. It must be chosen on purpose; an unset binding
    still refuses to start.
    """
    if configured == PLATFORM_SCOPE:
        return True
    return configured is None or hmac.compare_digest(configured, requested)


def authorized_user_scope(configured: str | None) -> str:
    """How far the key reaches, for ``/version``; never the configured user id itself."""
    if configured is None:
        return "unbound"
    return "platform" if configured == PLATFORM_SCOPE else "single-user"


def _check_tenant_queue_budget(settings: HostedSettings, service: HostedService) -> None:
    """Refuse a tenant queue budget the response budget cannot carry (audit of #811).

    Without #806's response budget an Add is one HTTP request, which the tunnel cuts at about
    100 s, and AML's resend is not joined to the queued Add. With it, every pending answer spends
    one of AML's attempts, so a queue wait past ``TENANT_QUEUE_ATTEMPTS`` of them would leave too
    few for the Add's own compile.
    """
    wait = getattr(service, "tenant_lock_wait_seconds", 0)
    if wait <= 0:
        return
    budget = settings.add_response_budget_seconds
    if budget <= 0:
        raise ValueError(
            "RECALL_AML_TENANT_LOCK_WAIT_SECONDS needs RECALL_AML_ADD_RESPONSE_BUDGET_SECONDS: "
            "without it a queued Add outlives its request"
        )
    if settings.add_concurrency < 2:
        raise ValueError(
            "RECALL_AML_TENANT_LOCK_WAIT_SECONDS needs RECALL_AML_ADD_CONCURRENCY of at least 2: "
            "with one Add slot no same-user Add could queue"
        )
    ceiling = int(TENANT_QUEUE_ATTEMPTS * (budget + PENDING_RETRY_AFTER_SECONDS))
    if wait > ceiling:
        raise ValueError(
            f"RECALL_AML_TENANT_LOCK_WAIT_SECONDS={wait} would spend more than "
            f"{TENANT_QUEUE_ATTEMPTS} of AML's {AML_ADD_ATTEMPTS} attempts at a response budget "
            f"of {budget:g} s; at most {ceiling}"
        )


def executor_workers(settings: HostedSettings) -> int:
    """How many threads the default executor gets, never fewer than asyncio's own default.

    Every blocking step of a request (the tenant lock wait, the compile, each embedding call, each
    database call) runs through ``asyncio.to_thread`` on the default executor, which asyncio sizes
    ``min(32, cpu + 4)``: 16 threads on the 12-core production host and 8 on the 4-core testbench,
    below the 8 Adds and 3 Searches production admits. An Add can hold two threads at once (its
    compile and the embeddings computed beside it), and so can a Search (its retrieval and its
    query planner), hence two per admitted request plus a margin.
    """
    asyncio_default = min(32, (os.cpu_count() or 1) + 4)
    wanted = 2 * (settings.add_concurrency + settings.search_concurrency) + EXECUTOR_MARGIN_THREADS
    return max(asyncio_default, wanted)


def pool_max_size(settings: HostedSettings) -> int:
    """How many database connections the shared pool may open.

    Each admitted Add pins one connection for its whole life (its tenant advisory lock), and any
    executor thread may borrow another at the same moment, so a pool below both together queues in
    ``getconn`` and fails with ``PoolTimeout`` under full admission. Sized from
    :func:`executor_workers` so the two cannot drift apart; never below the 36 the service
    always had.
    """
    return max(36, executor_workers(settings) + settings.add_concurrency)


async def _body(request: Request) -> bytes:
    length = request.headers.get("content-length")
    if length is not None and int(length) > MAX_BODY_BYTES:
        raise ValueError("request body is too large")
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            raise ValueError("request body is too large")
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_json(body: bytes) -> Any:
    try:
        return _scrub_surrogates(json.loads(body))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("request body must be valid JSON") from exc


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _scrub_surrogates(value: Any) -> Any:
    """Replace every unpaired UTF-16 surrogate with U+FFFD.

    JSON may escape a lone surrogate (`"\\ud800"`) and `json.loads` keeps it, but pydantic's
    JSON parser refuses it and PostgreSQL cannot store it, so one stray code unit in a log line
    used to refuse the whole request. A string without one is returned as the same object.
    """
    if isinstance(value, str):
        if _LONE_SURROGATE.search(value) is None:
            return value
        return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    if isinstance(value, list):
        return [_scrub_surrogates(item) for item in value]
    if isinstance(value, dict):
        return {_scrub_surrogates(key): _scrub_surrogates(item) for key, item in value.items()}
    return value


class InvalidRequest(Exception):
    """The request itself cannot be read or validated: the only failure answered with 422.

    AML treats 422 as permanent, so it must mean "this payload will never be accepted". An
    exception raised later, inside the service, is a fault of ours or of a provider; it used to
    share the 422 branch whenever it happened to be a `ValueError`, which made it permanent and
    left no log line (the Code4 ordering error of C8 reached clients exactly that way).
    """


def _decode_model(body: bytes, model: type[ModelT]) -> ModelT:
    return model.model_validate_json(json.dumps(_decode_json(body)))


async def _off_loop(
    fn: Callable[WorkerArgs, ResultT], /, *args: WorkerArgs.args, **kwargs: WorkerArgs.kwargs
) -> ResultT:
    """Run a callable off-loop and track work that holds an Add flight slot."""
    threads = _preflight_threads.get()
    if threads is None:
        return await asyncio.to_thread(fn, *args, **kwargs)
    work = asyncio.ensure_future(asyncio.to_thread(fn, *args, **kwargs))
    threads.append(work)
    try:
        await asyncio.wait((work,))
    except asyncio.CancelledError:
        if work.done() and not work.cancelled():
            work.exception()
        raise
    return work.result()


async def _parse(request: Request, model: type[ModelT]) -> ModelT:
    try:
        body = await _body(request)
        if len(body) > INLINE_DECODE_MAX_BYTES:
            return await _off_loop(_decode_model, body, model)
        return _decode_model(body, model)
    except (ValidationError, ValueError) as exc:
        raise InvalidRequest(str(exc)) from exc


def _blank_query(query: object) -> bool:
    return not query.strip() if isinstance(query, str) else not query


def create_app(
    settings: HostedSettings,
    service: HostedService,
    *,
    shutdown: Callable[[], None] | None = None,
) -> Starlette:
    _check_tenant_queue_budget(settings, service)
    add_slots = asyncio.Semaphore(settings.add_concurrency)

    def plain_request_queue_budget() -> dict[str, float]:
        """A delete or sparse backfill is one plain request, not an Add flight, so its wait in
        the user's queue is bounded by the response budget, under the tunnel's cut and the
        shutdown timeout. Empty (the served call) when the queue is off."""
        wait = getattr(service, "tenant_lock_wait_seconds", 0)
        if wait <= 0:
            return {}
        return {"budget": min(wait, settings.add_response_budget_seconds)}
    parse_slots = asyncio.Semaphore(settings.add_concurrency)
    flight_slots = asyncio.Semaphore(FLIGHTS_PER_ADD_SLOT * settings.add_concurrency)
    search_slots = asyncio.Semaphore(settings.search_concurrency)
    flights: AddFlights[AddResponse] = AddFlights()

    async def protected(
        request: Request,
        operation: Callable[[], Awaitable[Response]],
    ) -> Response:
        if not _authenticated(request, settings.api_key):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        try:
            return await operation()
        except IdempotencyConflict:
            return JSONResponse({"error": "request_id conflict"}, status_code=409)
        except InvalidRequest as exc:
            return JSONResponse({"error": "invalid_request", "detail": str(exc)}, status_code=422)
        except CompilerCreditExhausted:
            # Retryable for AML (up to 32 attempts, honouring Retry-After up to 60 s), so a
            # top-up lets the run carry on; otherwise the run stops and is resumed.
            return JSONResponse(
                {"error": "compiler_credit_exhausted"},
                status_code=503,
                headers={"Retry-After": "60"},
            )
        except TenantLockBusy:
            # This user's queue stayed busy for the whole budget, was full, or shutdown began;
            # nothing was stored, and AML retries after Retry-After.
            return JSONResponse(
                {"error": "tenant_busy"},
                status_code=503,
                headers={"Retry-After": "60"},
            )
        except SearchDeadlineExceeded:
            # The query embedding did not answer within the Search budget: answer before the
            # ~100 s cut in front of the service, so AML resends instead of losing the request.
            log.warning("hosted_search_deadline")
            return JSONResponse(
                {"error": "search_deadline"},
                status_code=503,
                headers={"Retry-After": "5"},
            )
        except (UnidentifiedImageError, DecompressionBombError) as exc:
            # Admission checks only an image's type, size and magic bytes, so Pillow refusing an
            # admitted image is a fact about the payload: every resend fails the same way. The
            # generic 503 told AML to retry it up to 32 times; 422 is the permanent answer.
            log.warning("hosted_request_unreadable_image", extra={"error_class": type(exc).__name__})
            return JSONResponse(
                {"error": "invalid_request", "detail": "an image could not be read"},
                status_code=422,
            )
        except Exception as exc:  # BROAD-CATCH: public error translation without content leakage
            log.error("hosted_request_failed", extra={"error_class": type(exc).__name__})
            return JSONResponse({"error": "service_unavailable"}, status_code=503)

    async def add(request: Request) -> Response:
        async def run() -> Response:
            async with add_slots:
                model = await _parse(request, AddRequest)
                if not _authorized_user(settings.authorized_user_id, model.user_id):
                    return JSONResponse({"error": "forbidden"}, status_code=403)
                result = await service.add(model)
            return JSONResponse(result.model_dump(mode="json"), status_code=200)

        async def run_within_budget() -> Response:
            started = time.monotonic()

            def remaining() -> float:
                return settings.add_response_budget_seconds - (time.monotonic() - started)

            def pending(extra: dict[str, object]) -> Response:
                log.info(
                    "hosted_add_pending",
                    extra={**extra, "waited_ms": round((time.monotonic() - started) * 1_000, 3)},
                )
                return JSONResponse(
                    {"error": "add_in_progress"},
                    status_code=503,
                    headers={
                        "Retry-After": str(PENDING_RETRY_AFTER_SECONDS),
                        "X-Recall-Add-Pending": "1",
                    },
                )

            # A flight slot is taken BEFORE the body is read: a flight holds its decoded request
            # until it runs, so at capacity a request waits unread, as every queued Add did before,
            # and is answered pending when its budget runs out.
            try:
                await asyncio.wait_for(flight_slots.acquire(), timeout=max(remaining(), 0.0))
            except TimeoutError:
                return pending({"queued": True})
            owned = True
            threads: list[asyncio.Future[Any]] = []
            try:
                preflight = asyncio.timeout(max(remaining(), 0.0))
                scope = _preflight_threads.set(threads)
                try:
                    async with preflight:
                        async with parse_slots:
                            model = await _parse(request, AddRequest)
                            if not _authorized_user(settings.authorized_user_id, model.user_id):
                                return JSONResponse({"error": "forbidden"}, status_code=403)
                            identity = await _off_loop(add_identity, model)
                            flight = flights.running(identity)
                            if flight is None:
                                stored = await service.stored_add(model, identity.fingerprint)
                                if stored is not None:
                                    log.info(
                                        "hosted_add_answered_from_receipt",
                                        extra={
                                            "tenant_digest": identity.tenant.removeprefix("aml_")[:16],
                                            "request_digest": identity.request_digest[:16],
                                        },
                                    )
                                    return JSONResponse(stored.model_dump(mode="json"), status_code=200)
                except TimeoutError:
                    if not preflight.expired():
                        raise
                    return pending({"queued": True})
                finally:
                    _preflight_threads.reset(scope)
                if flight is None:

                    async def admitted() -> AddResponse:
                        try:
                            # The user's queue before the Add slot: a queued Add holds no slot
                            # another user could use. It does keep its flight slot, so one user
                            # may hold at most add_concurrency of them (half): the running Add
                            # and add_concurrency - 1 queued. Past that, tenant_busy at once.
                            async with service.tenant_gate(
                                identity.tenant, max_waiters=settings.add_concurrency - 1
                            ):
                                async with add_slots:
                                    # Shutdown may have begun while this queue head waited
                                    # for another user's global Add slot.
                                    service.ensure_tenant_queue_running()
                                    return await service.add(model, fingerprint=identity.fingerprint)
                        finally:
                            flight_slots.release()

                    flight, joined = flights.join_or_start(identity, admitted)
                    owned = joined  # a started flight now holds the slot until it finishes
                else:
                    joined = True
                if joined:
                    del model  # only the flight's copy is ever used
            finally:
                # The slot bounds decoded bodies, and a thread the expired preflight stopped
                # waiting for may still hold one: the slot is given back when that thread ends.
                unfinished = [work for work in threads if not work.done()]
                threads.clear()  # a finished one keeps its result, the decoded body
                if owned and unfinished:
                    asyncio.gather(*unfinished, return_exceptions=True).add_done_callback(
                        lambda _: flight_slots.release()
                    )
                elif owned:
                    flight_slots.release()
            result = await within(flight, remaining())
            if result is None:
                return pending(
                    {
                        "tenant_digest": identity.tenant.removeprefix("aml_")[:16],
                        "request_digest": identity.request_digest[:16],
                        "joined": joined,
                    }
                )
            return JSONResponse(result.model_dump(mode="json"), status_code=200)

        if settings.add_response_budget_seconds > 0:
            return await protected(request, run_within_budget)
        return await protected(request, run)

    async def search(request: Request) -> Response:
        async def run() -> Response:
            started = time.perf_counter()
            async with search_slots:
                model = await _parse(request, SearchRequest)
                if not _authorized_user(settings.authorized_user_id, model.user_id):
                    return JSONResponse({"error": "forbidden"}, status_code=403)
                if model.top_k == 0 or _blank_query(model.query):
                    # Nothing can be asked of retrieval, and an empty list is inside the
                    # contract; refusing it would fail the sample permanently instead.
                    return JSONResponse({"data": []}, status_code=200)
                result = await service.search(model)
            search_ms = (time.perf_counter() - started) * 1_000
            return JSONResponse(
                result.model_dump(mode="json"),
                status_code=200,
                headers={
                    "X-Recall-Facet-Fallback": str(int(result.facet_fallback)),
                    "X-Recall-Reranker-Fallback": str(int(result.reranker_fallback)),
                    "X-Recall-Task-Type": result.task_type,
                    "X-Recall-Reranker-Attempted": str(int(result.reranker_attempted)),
                    "X-Recall-Reranker-Completed": str(int(result.reranker_completed)),
                    "X-Recall-Reranker-Provider": result.reranker_provider,
                    "X-Recall-Reranker-Model": result.reranker_model,
                    "X-Recall-Reranker-Input-Count": str(result.candidate_input_count),
                    "X-Recall-Reranker-Output-Count": str(result.candidate_output_count),
                    "X-Recall-Reranker-Permutation-Valid": str(
                        int(result.candidate_permutation_valid)
                    ),
                    "X-Recall-Reranker-Top10-Order-Changed": str(int(result.top_10_order_changed)),
                    "X-Recall-Reranker-Top10-Membership-Changed": str(
                        int(result.top_10_membership_changed)
                    ),
                    "X-Recall-Reranker-Top100-Order-Changed": str(
                        int(result.top_100_order_changed)
                    ),
                    "X-Recall-Reranker-Top100-Membership-Changed": str(
                        int(result.top_100_membership_changed)
                    ),
                    "X-Recall-Reranker-Ms": f"{result.rerank_ms:.3f}",
                    "X-Recall-Search-Ms": f"{search_ms:.3f}",
                    "X-Recall-Reranker-Candidate-Chars": str(result.candidate_character_count),
                    "X-Recall-Reranker-Estimated-Cost-USD": (
                        f"{result.estimated_reranker_cost_usd:.12f}"
                    ),
                    "X-Recall-Served-Commit": settings.git_commit,
                    "X-Recall-Generation": result.generation_id,
                    "X-Recall-Corpus-SHA256": result.corpus_sha256,
                    "X-Recall-Variant": service.variant_name,
                    "X-Recall-Specialist-Route": result.specialist_route,
                    "X-Recall-Visual-Leg": str(int(result.visual_leg)),
                    "X-Recall-Image-Text-Leg": str(int(result.image_text_leg)),
                    # LW-1 windows appended before rendering, so an upper bound on those served.
                    "X-Recall-Last-Windows-Added": str(result.last_windows_added),
                    # R2-1: the forget mode, the ledger requests that acted within top_k, and the
                    # items changed: candidates dropped from among the first top_k, served items
                    # stubbed, or served items the annotation names (``ForgetOutcome``).
                    "X-Recall-Forget-Mode": result.forget_mode,
                    "X-Recall-Forget-Requests-Applied": str(result.forget_requests_applied),
                    "X-Recall-Forget-Items-Changed": str(
                        result.forget_items_dropped
                        + result.forget_items_stubbed
                        + result.forget_items_annotated
                    ),
                    "X-Recall-Specialist-Embedding-Profile": (
                        result.specialist_embedding_profile
                    ),
                    "X-Recall-Code-Aware-Attempted": str(int(result.code_aware_attempted)),
                    "X-Recall-Code-Aware-Fallback": str(int(result.code_aware_fallback)),
                    "X-Recall-Code-Profile": result.code_profile,
                    "X-Recall-Code-RRF-Weight": f"{result.code_rrf_weight:.6f}",
                    "X-Recall-Code-Query-Tokens": str(result.code_query_token_count),
                    "X-Recall-Code-Match-Candidates": str(result.code_match_candidate_count),
                    "X-Recall-Code-Top10-Order-Changed": str(int(result.code_top_10_order_changed)),
                    "X-Recall-Code-Top10-Membership-Changed": str(
                        int(result.code_top_10_membership_changed)
                    ),
                    "X-Recall-Code-Top100-Order-Changed": str(
                        int(result.code_top_100_order_changed)
                    ),
                    "X-Recall-Code-Top100-Membership-Changed": str(
                        int(result.code_top_100_membership_changed)
                    ),
                    "X-Recall-Neighbour-Seed-Limit": str(result.neighbour_seed_limit),
                    "X-Recall-Neighbour-Seeds": str(result.neighbour_seed_count),
                    "X-Recall-Neighbour-Activated-Seeds": str(
                        result.neighbour_activated_seed_count
                    ),
                    "X-Recall-Neighbour-Ineligible-Seeds": str(
                        result.neighbour_ineligible_seed_count
                    ),
                    "X-Recall-Neighbour-Restored": str(result.neighbour_restored_count),
                    "X-Recall-Neighbour-Invalid": str(result.neighbour_invalid_count),
                    "X-Recall-Code-Duplicate-Outputs": str(result.code_duplicate_output_count),
                    "X-Recall-Graph-Attempted": str(int(result.graph_attempted)),
                    "X-Recall-Graph-Fallback": str(int(result.graph_fallback)),
                    "X-Recall-Graph-Profile": result.graph_profile,
                    "X-Recall-Graph-Relation-Hits": str(result.graph_relation_hits),
                    "X-Recall-Graph-Candidates": str(result.graph_candidate_count),
                    "X-Recall-Graph-Promoted": str(result.graph_promoted_count),
                    "X-Recall-Graph-Invalid-Relations": str(
                        result.graph_invalid_relation_count
                    ),
                    "X-Recall-Graph-Top10-Order-Changed": str(
                        int(result.graph_top_10_order_changed)
                    ),
                    "X-Recall-Graph-Top100-Membership-Changed": str(
                        int(result.graph_top_100_membership_changed)
                    ),
                    "X-Recall-Atomic-Rescue-Attempted": str(
                        int(result.atomic_rescue_attempted)
                    ),
                    "X-Recall-Atomic-Rescue-Active": str(
                        int(result.atomic_rescue_active)
                    ),
                    "X-Recall-Atomic-Rescue-Fallback": str(
                        int(result.atomic_rescue_fallback)
                    ),
                    "X-Recall-Atomic-Rescue-Candidate-Available": str(
                        int(result.atomic_rescue_candidate_available)
                    ),
                },
            )

        return await protected(request, run)

    async def delete(request: Request) -> Response:
        async def run() -> Response:
            model = await _parse(request, DeleteRequest)
            if not _authorized_user(settings.authorized_user_id, model.user_id):
                return JSONResponse({"error": "forbidden"}, status_code=403)
            deleted = await service.delete_user(model.user_id, **plain_request_queue_budget())
            return JSONResponse({"status": "deleted", "deleted_count": deleted})

        return await protected(request, run)

    async def sparse_backfill(request: Request) -> Response:
        async def run() -> Response:
            model = await _parse(request, DeleteRequest)
            if not _authorized_user(settings.authorized_user_id, model.user_id):
                return JSONResponse({"error": "forbidden"}, status_code=403)
            detail = await service.prepare_sparse_user(model.user_id, **plain_request_queue_budget())
            return JSONResponse({"status": "ready", **detail})

        return await protected(request, run)

    async def corpus_status(request: Request) -> Response:
        async def run() -> Response:
            model = await _parse(request, DeleteRequest)
            if not _authorized_user(settings.authorized_user_id, model.user_id):
                return JSONResponse({"error": "forbidden"}, status_code=403)
            detail = await service.corpus_status(model.user_id)
            return JSONResponse(
                {
                    "status": "ready",
                    "variant": service.variant_name,
                    "served_commit": settings.git_commit,
                    **detail,
                }
            )

        return await protected(request, run)

    async def health(_: Request) -> Response:
        try:
            detail = await service.health()
        except Exception as exc:  # BROAD-CATCH: dependency readiness is the health contract
            return JSONResponse(
                {"status": "unready", "error_class": type(exc).__name__}, status_code=503
            )
        return JSONResponse({"status": "ready", **detail})

    async def version(_: Request) -> Response:
        return JSONResponse(
            {
                "product": PRODUCT_NAME,
                "version": PRODUCT_VERSION,
                "git_commit": settings.git_commit,
                "schema_version": SCHEMA_VERSION,
                "generation_id": settings.generation_id,
                "embedding_profile": service.embedding_profile,
                "retrieval_profile": RETRIEVAL_PROFILE,
                "lexical_profile": service.lexical_profile,
                "word_window_size": service.word_window_size,
                "word_window_stride": service.word_window_stride,
                "exact_dense": service.exact_dense,
                "ordering_profile": service.ordering_profile,
                "window_renderer_profile": service.window_renderer_profile,
                "search_content_profile": service.search_content_profile,
                "multimodal_scope": service.multimodal_scope,
                "route_gates": service.route_gates,
                "last_window_append": service.last_window_append,
                "feedback_guard": service.feedback_guard,
                "forget_suppression": service.forget_suppression_profile,
                "image_text": service.image_text_profile,
                "anchor_prior_records": service.anchor_prior_records,
                "anchor_compile_max_payload_chars": service.anchor_compile_max_payload_chars,
                "anchor_compile_output": service.anchor_compile_output,
                "anchor_prior_records_max_chars": service.anchor_prior_records_max_chars,
                "compile_resend_truncated": service.compile_resend_truncated,
                "stop_on_credit_exhausted": service.stop_on_credit_exhausted,
                "add_response_budget_seconds": settings.add_response_budget_seconds,
                "tenant_lock_wait_seconds": service.tenant_lock_wait_seconds,
                "active_components": service.active_components,
                "generation_provider": GENERATION_PROVIDER,
                "generation_model": GENERATION_MODEL,
                # RK-1: the model the service actually loaded, and whether Searches rerank.
                "reranker": f"{RERANK_PROVIDER}:{service.rerank_model or DEFAULT_RERANK_MODEL}",
                "reranker_provider": RERANK_PROVIDER,
                "reranker_model": service.rerank_model or DEFAULT_RERANK_MODEL,
                "reranker_enabled": service.reranker_enabled,
                "reranker_price_usd_per_million_tokens": (RERANK_PRICE_USD_PER_MILLION_TOKENS),
                "reranker_price_source_date": RERANK_PRICE_SOURCE_DATE,
                "reranker_price_source_url": RERANK_PRICE_SOURCE_URL,
                "candidate_width": CANDIDATE_WIDTH,
                "rrf_constant": RRF_CONSTANT,
                "code_profile": CODE_PROFILE,
                "code_rrf_weight": CODE_RRF_WEIGHT,
                "code_neighbour_seed_limit": CODE_NEIGHBOUR_SEED_LIMIT,
                "code_neighbour_predecessor_radius": CODE_NEIGHBOUR_PREDECESSOR_RADIUS,
                "code_neighbour_successor_radius": CODE_NEIGHBOUR_SUCCESSOR_RADIUS,
                "graph_profile": GRAPH_PROFILE,
                "graph_seed_k": GRAPH_SEED_K,
                "graph_protected_prefix": GRAPH_PROTECTED_PREFIX,
                "graph_max_promotions": GRAPH_MAX_PROMOTIONS,
                "sparse_model": SPARSE_MODEL,
                "sparse_revision": SPARSE_REVISION,
                "compiler_prompt_digest": prompt_digest(),
                "anchor_compiler_prompt_digest": anchor_prompt_digest(
                    service.anchor_compile_output
                ),
                "facet_prompt_digest": facet_prompt_digest(),
                "variant": service.variant_name,
                "compiled_kinds": service.compiled_kinds,
                "drop_compiler_fallback": service.drops_compiler_fallback,
                "multimodal_preserve": service.multimodal_preserve,
                "multimodal_native": service.multimodal_native,
                "multimodal_embedding_profile": service.multimodal_embedding_profile,
                "multimodal_embedding_model": service.multimodal_embedding_model,
                "context_specialist": service.context_specialist,
                "context_embedding_profile": service.context_embedding_profile,
                "specialist_router_profile": service.specialist_router_profile,
                "specialist_fusion_profile": service.specialist_fusion_profile,
                "embedding_call_lock": settings.embedding_lock_path is not None,
                "embedding_cache": settings.embedding_cache_path is not None,
                "graph_sidecar": service.graph_sidecar,
                "authorized_user_scope": authorized_user_scope(settings.authorized_user_id),
                "atomic_rescue": service.atomic_rescue_profile,
            }
        )

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        # The loop owns the executor from here: ``asyncio.run`` shuts it down with the loop.
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(
                max_workers=executor_workers(settings), thread_name_prefix="recall-aml"
            )
        )
        try:
            yield
        finally:
            # A flight answered pending is no request task, so the server's graceful shutdown
            # has not waited for it; closing the pool under it would abandon the Add mid-write.
            # A mutation still queued for its user must not start a compile the drain then cuts.
            begin_shutdown = getattr(service, "begin_shutdown", None)
            if begin_shutdown is not None:
                begin_shutdown()
            try:
                abandoned = await flights.drain(SHUTDOWN_DRAIN_SECONDS)
                if abandoned:
                    log.warning("hosted_add_flights_abandoned", extra={"flights": abandoned})
            finally:
                if shutdown is not None:
                    shutdown()

    return Starlette(
        routes=[
            Route("/v1/add", add, methods=["POST"]),
            Route("/v1/search", search, methods=["POST"]),
            Route("/v1/delete", delete, methods=["POST"]),
            Route("/v1/sparse/backfill", sparse_backfill, methods=["POST"]),
            Route("/v1/corpus/status", corpus_status, methods=["POST"]),
            Route("/health", health, methods=["GET"]),
            Route("/version", version, methods=["GET"]),
        ],
        lifespan=lifespan,
    )
