"""Retrieval application boundary for MCP and in process clients.

This module owns profile startup and the shared search and evidence pipeline.
Trusted request execution is implemented in recall_mcp.trusted_retrieval.
"""

from __future__ import annotations

import time
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import cache, partial
from threading import BoundedSemaphore, Lock, Thread
from urllib.parse import urlsplit
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from recall.calibration import Calibration
from recall.confinement import resolved_within
from recall.embeddings import Embedder
from recall.profiles import FAST_PROFILE, RetrievalProfile, resolve_retrieval_profile
from recall.query_class import RoutingDecision, configured_routing_mode, route_query
from recall.explanations import RetrievalExplanation, memory_audit
from recall.delivery import (
    DeliveryKey,
    Delivered,
    delivered_hit,
    delivery_logging_enabled,
    record_delivery,
)
from recall.images import image_ref
from recall.manifest import local_path_for
from recall.multimodal import (
    MULTIMODAL_TENANT,
    OBJECT_ROOT_VARIABLE,
    MediaAccessDenied,
    MediaBudgetExceeded,
    MultimodalError,
    project_media_evidence,
)
from recall.related import RelatedEvidenceResult, trusted_related
from recall.rerank import COREB_CODE_RERANKER_MODEL
from recall.vision_rerank import POOL, VisionReranker, vision_reranker_for
from recall.store import PgVectorStore
from recall.answerability import (
    Transport,
    judged,
    judged_bundle,
    resolve_answerability_judge,
)
from recall.support import ELIGIBILITY_NOTE, UNCONFIRMED_ADVICE, AnswerCheck, answer_check
from recall.trust import decision_state_for, trusted_search as trusted_search
from recall.trust_policy import TrustPolicy
from recall.types import TrustedHit, TrustedResult
from recall.evidence import (
    EvidenceBundle,
    EvidencePolicy,
    Tokenizer,
    build_evidence_bundle,
    build_query_aware_evidence_bundle,
    render_evidence_prompt,
)
from recall_mcp.models import (
    EvidenceItemModel,
    EvidenceResult,
    HistoricalSearchEvidence,
    ImageReference,
    SearchEvidence,
    SearchHit,
    SearchResult,
)
from recall_mcp.response_shaping import (  # re-exported: moved verbatim, same objects
    HISTORICAL_RECORD_NOTE as HISTORICAL_RECORD_NOTE,
    OUT_OF_SCOPE_ADVICE as OUT_OF_SCOPE_ADVICE,
    REASONING_BLOCKED_NOTE as REASONING_BLOCKED_NOTE,
    REASONING_SUPERSEDED_NOTE as REASONING_SUPERSEDED_NOTE,
    SEARCH_EVIDENCE_NOTE as SEARCH_EVIDENCE_NOTE,
    STALE_INDEX_NOTE as STALE_INDEX_NOTE,
    UNCALIBRATED_NOTE as UNCALIBRATED_NOTE,
    _advice_suffixes as _advice_suffixes,
    _degraded_note as _degraded_note,
    _evidence_advice as _evidence_advice,
    _evidence_card_model as _evidence_card_model,
    _evidence_item_model as _evidence_item_model,
    _search_advice as _search_advice,
    _search_evidence as _search_evidence,
    _search_hit_model as _search_hit_model,
    _trusted_evidence_item_model as _trusted_evidence_item_model,
    search_evidence_enabled as search_evidence_enabled,
)
from recall_mcp.evidence_cards import register_evidence_cards
from recall_mcp.reasoning_common import _one_snapshot
from recall_mcp.textual_evidence import compact_textual_evidence
from recall_mcp.trusted_retrieval import (
    MAX_QUERY_CHARS as MAX_QUERY_CHARS,
    MAX_SEARCH_K as MAX_SEARCH_K,
    _Retrieval as _Retrieval,
    _ServedDepthLedger as _ServedDepthLedger,
    _cost_surface as _cost_surface,
    _native_jira_request,
    _retrieve_trusted as _retrieve_trusted,
    _searched_generation as _searched_generation,
)
from recall.paged_evidence import DEFAULT_EVIDENCE_K, paged_evidence_enabled
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall_mcp.factories import (
    _positive_env,
    _require_remote_model_code_enabled,
    _validate_quality_reranker_config,
    resolve_reranker,
)
from recall_mcp.settings import (
    query_aware_evidence_enabled,
    runtime_environment,
)

_QUERY_AWARE_ENCODING = "o200k_base"
_TIKTOKEN_LOAD_LOCK = Lock()
# Each of the 12 JSON keys contributes a letter token and a separate punctuation token
# under o200k_base's pretokenization. Appending can replace at most the three final `"}]` bytes.
_O200K_MIN_EVIDENCE_ITEM_TOKENS = 2 * 12 - 3
# The chunks at ordinal plus and minus one: migration 0036 holds one chunk per (source, ordinal),
# and `trusted_related` returns nearest first, so those two come before any chunk two away.
_ORDINAL_NEIGHBOUR_FETCH = 2


@dataclass(frozen=True)
class _TokenCounter:
    encode: Callable[[str], list[int]]

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


@contextmanager
def _tiktoken_cache_only(load: Any) -> Iterator[None]:
    """Refuse tiktoken's download path while an encoding loads, leaving its cache reads intact.

    tiktoken 0.14 offers no offline switch, and on a cache miss `tiktoken.load.read_file_cached`
    fetches through `read_file`, which calls `requests.get` with no timeout: a stalled proxy then
    blocks startup without bound (measured 2026-12-01).
    """
    with _TIKTOKEN_LOAD_LOCK:
        read_file: Callable[[str], bytes] = load.read_file

        def local_only(blobpath: str) -> bytes:
            if "://" in blobpath:
                raise FileNotFoundError(f"{blobpath} is not in the tiktoken cache")
            return read_file(blobpath)

        load.read_file = local_only
        try:
            yield
        finally:
            load.read_file = read_file


@cache
def _query_aware_tokenizer() -> Tokenizer:
    try:
        import tiktoken
        from tiktoken import load
    except ImportError as exc:
        raise ValueError(
            "RECALL_QUERY_AWARE_EVIDENCE requires recall-rag[evidence-packing]"
        ) from exc
    try:
        with _tiktoken_cache_only(load):
            encoding = tiktoken.get_encoding(_QUERY_AWARE_ENCODING)
    except OSError as exc:
        raise ValueError(
            f"RECALL_QUERY_AWARE_EVIDENCE could not load the {_QUERY_AWARE_ENCODING} tokenizer "
            f"from the service's TIKTOKEN_CACHE_DIR, and the server never downloads it; prewarm "
            f"it there ({exc})"
        ) from exc
    return _TokenCounter(encoding.encode_ordinary)


#: How long one search response waits, in all, for its originals' existence probes.
MEDIA_PROBE_SECONDS = 1.0
_PROBE_SLOTS = BoundedSemaphore(4)
_VISION_RANK_SLOTS = BoundedSemaphore(4)


def _probe_original(root_uri: str, object_uri: str) -> str:
    """`present`, `media_denied` or `media_missing` for a `file://` original, never reading it."""
    try:
        candidate = local_path_for(object_uri, resolve=False)
        root = local_path_for(root_uri, resolve=False)
        path = resolved_within(root, candidate)
        if path is None:
            return "media_denied"
        present = path.is_file()
    except (OSError, RuntimeError, ValueError):
        present = False
    return "present" if present else "media_missing"


class _ImageDelivery:
    """Projects image memories' originals into one response, within its media byte budget.

    An image memory goes out as the reference to its original plus its text when its row names a
    tenant this search was authorised to read, `project_media_evidence` admits it and a file://
    original is still on disk; otherwise it goes out as its text alone, and `withheld` names why
    its original did not go out. The existence probes of one response share one deadline
    (`MEDIA_PROBE_SECONDS`) and a bounded number of workers, so a stalled filesystem under the object root
    withholds originals as `media_unchecked` instead of holding the response or piling up threads.
    """

    def __init__(self, tenants: frozenset[str], principal: str, object_root: str | None) -> None:
        self._tenants = tenants
        self._principal = principal
        self._object_root = object_root
        self._used_bytes = 0
        self._probe_deadline: float | None = None
        self.withheld: dict[DeliveryKey, str] = {}

    def reference(self, hit: TrustedHit, tenant: str | None) -> ImageReference | None:
        if self._object_root is None:
            return None
        key = (tenant, hit.chunk.id)
        try:
            media = image_ref(hit.chunk.metadata)
            if media is None:
                return None
            if media.tenant_id not in self._tenants:
                self.withheld[key] = "media_denied"
                return None
            project_media_evidence(
                media,
                requester_tenant=media.tenant_id,
                principal=self._principal,
                used_bytes=self._used_bytes,
                object_root=self._object_root,
            )
        except MultimodalError as exc:
            if isinstance(exc, MediaAccessDenied):
                reason = "media_denied"
            elif isinstance(exc, MediaBudgetExceeded):
                reason = "media_budget"
            else:
                reason = "media_invalid"
            self.withheld[key] = reason
            return None
        if urlsplit(media.object_uri).scheme == "file":
            outcome = self._probe(self._object_root, media.object_uri)
            if outcome != "present":
                self.withheld[key] = outcome
                return None
        self._used_bytes += media.byte_size
        return ImageReference(
            object_uri=media.object_uri,
            content_digest=media.content_digest,
            media_type=media.media_type,
            byte_size=media.byte_size,
        )

    def _probe(self, root_uri: str, object_uri: str) -> str:
        if self._probe_deadline is None:
            self._probe_deadline = time.monotonic() + MEDIA_PROBE_SECONDS
        remaining = self._probe_deadline - time.monotonic()
        slots = _PROBE_SLOTS
        if remaining <= 0 or not slots.acquire(timeout=remaining):
            return "media_unchecked"
        if time.monotonic() >= self._probe_deadline:
            slots.release()
            return "media_unchecked"

        future: Future[str] = Future()

        def run() -> None:
            try:
                future.set_result(_probe_original(root_uri, object_uri))
            except BaseException as exc:
                future.set_exception(exc)
            finally:
                slots.release()

        try:
            Thread(target=run, name="recall-media-probe", daemon=True).start()
        except RuntimeError:
            slots.release()
            raise
        remaining = self._probe_deadline - time.monotonic()
        if remaining <= 0:
            return "media_unchecked"
        try:
            outcome = future.result(timeout=remaining)
        except TimeoutError:
            return "media_unchecked"
        return outcome if time.monotonic() < self._probe_deadline else "media_unchecked"


_HISTORICAL_VERDICTS = frozenset({"superseded", "expired"})


def _historical_evidence(
    result: TrustedResult, effective_k: int,
) -> HistoricalSearchEvidence | None:
    """Project individually relevant archived assertions for a conditional historical answer.

    Temporal verdicts precede relevance in the gate, so each candidate needs its own confidence
    check. The 0.5 boundary is usable only with certified trust. No requested historical instant
    is supplied to this API: candidates therefore require a validity check, not a blanket claim
    that the record held throughout the past.
    """
    if not result.calibrated:
        return None
    candidates = [
        hit.chunk.id for hit in result.hits
        if hit.verdict in _HISTORICAL_VERDICTS and hit.confidence >= 0.5
    ][:max(1, min(effective_k, MAX_SEARCH_K))]
    return HistoricalSearchEvidence(candidates=candidates) if candidates else None


def _packed_evidence(
    retrieval: _Retrieval,
    limit: int,
    env: Mapping[str, str],
    store: PgVectorStore,
    security: SourceSecurityPolicy | None,
    access: AccessContext | None,
) -> tuple[EvidenceBundle | None, dict[str, object]]:
    budget = retrieval.profile.enforced_budget_ms
    remaining = float("inf") if budget is None else (
        (budget + retrieval.admission_wait_ms) / 1000
        - (time.perf_counter() - retrieval.request_started)
    )
    return compact_textual_evidence(
        retrieval.result, limit, env=env, store_tenant=getattr(store, "tenant", None),
        security=security, access=access, remaining_seconds=remaining,
    )


@dataclass(frozen=True)
class _Pipeline:
    """One request's run of the steps `recall_search` and `recall_evidence` share.

    Retrieval, routing, the related expansion, compact packing and the judge are decided here,
    once; each tool then builds only its own response from this record.
    """

    retrieval: _Retrieval
    evidence_enabled: bool
    query_aware: bool
    route: RoutingDecision
    active_routing: bool
    #: The one related expansion decision: the client asked for it, or active routing chose it.
    expand_related: bool
    assembly_started: float
    #: How many items the response may cite: `max_items` when given, never past the effective `k`.
    limit: int
    judge: Transport | None
    read_related: Callable[..., RelatedEvidenceResult]
    related: RelatedEvidenceResult | None
    related_diagnostics: list[str]
    compact: EvidenceBundle | None
    packing: dict[str, object]

    @property
    def related_hits(self) -> list[TrustedHit]:
        """The expansion's items, then the native Jira items it does not already hold."""
        items = list(self.related.items) if self.related is not None else []
        if not self.retrieval.related_seed_in_store:
            return items
        held = {hit.chunk.id for hit in items}
        return items + [hit for hit in self.retrieval.native_jira_items if hit.chunk.id not in held]

    def cost(self, judge_ms: float | None) -> tuple[dict[str, float], float, bool]:
        return _cost_surface(self.retrieval, self.assembly_started, judge_ms)

    def explanation(self, result: TrustedResult, **fields: Any) -> dict[str, Any]:
        route = self.route
        return RetrievalExplanation(
            query_class=route.query_class,
            routing_profile=route.profile,
            routing_policy_version=route.policy_version,
            routing_mode="active" if self.active_routing else "shadow",
            matched_rules=route.matched_rules,
            expansion_mode=route.expansion_mode,
            candidate_pool_size=result.diagnostics.candidate_pool_size,
            stage_names=tuple(sorted(result.diagnostics.stage_ms)),
            **fields,
        ).as_dict()


def _ranked_generation(result: TrustedResult) -> str:
    """The generation the ranked hits were read in, as a related read reports its own."""
    return result.generation_id or result.diagnostics.index_generation or "legacy"


def _expanded_related(
    retrieval: _Retrieval,
    read_related: Callable[..., RelatedEvidenceResult],
    *,
    relation: str,
    max_items: int,
) -> tuple[RelatedEvidenceResult | None, list[str]]:
    """The top hit's related expansion, or None, with the diagnostics that say why."""
    hits = retrieval.result.hits
    if not hits or not retrieval.related_seed_in_store:
        return None, []
    try:
        related = read_related(hits[0].chunk.id, relation=relation, max_items=max_items)
    except ValueError as exc:
        return None, [f"related_refused:{type(exc).__name__}"]
    diagnostics = [f"rejected_related:{related.rejected_count}"]
    if related.generation_id != _ranked_generation(retrieval.result):
        return None, [*diagnostics, "related_generation_mismatch"]
    return related, diagnostics


def _run_pipeline(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    *,
    source: str | None,
    k: int | None,
    calibration: Calibration | None,
    policy: TrustPolicy | None,
    include_related: bool,
    related_relation: str,
    related_max_items: int,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
    env: Mapping[str, str] | None,
    retrieve: Callable[..., _Retrieval] | None,
    max_items: int | None,
    evidence_tool: bool,
) -> _Pipeline:
    """Run the steps both tools share, so neither can skip one or decide it differently.

    Retrieval goes through `_retrieve_trusted` (or `retrieve`, the federation adapter's), so no
    tool can skip the query length refusal, the `k` clamp, the admission block, the shed versus
    failure accounting or the budget verdict. `k=None` means the client chose no depth: it
    retrieves `DEFAULT_EVIDENCE_K`, and under `RECALL_PAGED_EVIDENCE=on` the profile's paged depth
    when the results come from paged documents (`recall.paged_evidence`).

    Search evidence settings control compact packing and response-time judging for search.
    Base retrieval can consult the judge independently according to the answerability judge mode.
    """
    values = dict(runtime_environment() if env is None else env)
    paged = k is None and paged_evidence_enabled(values)
    query_aware = evidence_tool and query_aware_evidence_enabled(values)
    evidence = evidence_tool or search_evidence_enabled(values)
    # The keyword is passed only when it is on, so a supplied `retrieve` sees exactly the call it
    # saw before this switch existed. Paged depth is single tenant: `recall_evidence` turns
    # federation off, and the federation adapter would drop it.
    run_retrieval: Callable[..., _Retrieval] = _retrieve_trusted if retrieve is None else retrieve
    retrieval = run_retrieval(
        store,
        embedder,
        query,
        source,
        DEFAULT_EVIDENCE_K if k is None else k,
        calibration,
        policy,
        security_policy,
        access_context,
        env,
        **({"paged_depth": True} if paged else {}),
        **_native_jira_request(env),
    )
    route = route_query(query)
    active_routing = configured_routing_mode(values) == "active"
    expand_related = include_related or (active_routing and route.related_expansion)
    # `evidence_assembly` is the last stage. It brackets turning trusted hits into the client
    # facing evidence: provenance, validity, verdicts and the library authored advice. It is
    # small, and that is the point: a stage nobody measures is a stage nobody can rule out when a
    # p95 moves.
    assembly_started = time.perf_counter()
    # Clamped against the EFFECTIVE `k` as well as `MAX_SEARCH_K`, because the evidence tool
    # documents `max_items` as never exceeding `k` and this is the line that has to make that
    # true. `effective_k` is the profile clamped value, not the client's argument, so a
    # fast/quality deployment bounds this at `returned_k`, or at the paged depth when the paged
    # decision widened the request.
    requested = max_items if max_items is not None else retrieval.effective_k
    limit = max(1, min(requested, retrieval.effective_k, MAX_SEARCH_K))
    read_related: Callable[..., RelatedEvidenceResult] = partial(
        trusted_related,
        store,
        calibration=calibration,
        policy=policy,
        security_policy=security_policy,
        access_context=access_context,
    )
    related, related_diagnostics = (
        _expanded_related(retrieval, read_related, relation=related_relation, max_items=related_max_items)
        if expand_related
        else (None, [])
    )
    compact: EvidenceBundle | None = None
    packing: dict[str, object] = {}
    if evidence and not expand_related:
        compact, packing = _packed_evidence(
            retrieval, limit, values, store, security_policy, access_context
        )
    return _Pipeline(
        retrieval=retrieval,
        evidence_enabled=evidence,
        query_aware=query_aware,
        route=route,
        active_routing=active_routing,
        expand_related=expand_related,
        assembly_started=assembly_started,
        limit=limit,
        judge=resolve_answerability_judge(values) if evidence else None,
        read_related=read_related,
        related=related,
        related_diagnostics=related_diagnostics,
        compact=compact,
        packing=packing,
    )


def _rank_delivered_images(
    query: str,
    ranked_hits: list[tuple[TrustedHit, str | None]],
    env: Mapping[str, str],
    principal: str,
) -> None:
    slots = [
        i for i, (hit, tenant) in enumerate(ranked_hits[:POOL])
        if tenant == MULTIMODAL_TENANT and hit.verdict == "ok"
    ]
    if len(slots) < 2:
        return
    reranker = vision_reranker_for(MULTIMODAL_TENANT, env, None)
    if not isinstance(reranker, VisionReranker) or not _VISION_RANK_SLOTS.acquire(blocking=False):
        return
    try:
        reordered = reranker.reorder(query, [ranked_hits[i][0] for i in slots], principal=principal)
    finally:
        _VISION_RANK_SLOTS.release()
    for i, hit in zip(slots, reordered, strict=True):
        ranked_hits[i] = (hit, MULTIMODAL_TENANT)


def _judged_search(
    run: _Pipeline, query: str
) -> tuple[TrustedResult, EvidenceBundle | None, float | None]:
    """Judge the result, or the compact bundle when packing ran, and time the judge."""
    retrieval, compact, judge = run.retrieval, run.compact, run.judge
    result = retrieval.result
    judge_started = time.perf_counter()
    if compact is None:
        result = judged(result, run.limit, judge)
    else:
        compact = judged_bundle(compact, query, judge)
        result = replace(
            result, query_support=compact.query_support,
            query_support_chunk_ids=tuple(item.chunk_id for item in compact.items),
        )
    judge_ms = None if judge is None else (time.perf_counter() - judge_started) * 1000.0
    return result, compact, judge_ms


def _delivered_search_hits(
    run: _Pipeline,
    result: TrustedResult,
    query: str,
    env: Mapping[str, str] | None,
    access_context: AccessContext | None,
    media_tenants: frozenset[str],
    media_principal: str | None,
) -> tuple[list[SearchHit], list[SearchHit]]:
    """The ranked and related hit models, with image originals, and their delivery record."""
    retrieval = run.retrieval
    media_env = runtime_environment() if env is None else env
    principal = media_principal if media_principal is not None else (
        access_context.principal if access_context is not None else ""
    )
    images = _ImageDelivery(
        media_tenants | ({result.tenant_id} if result.tenant_id else frozenset()),
        principal,
        media_env.get(OBJECT_ROOT_VARIABLE, "").strip() or None,
    )
    federation = retrieval.federation_delivery
    hit_tenants = federation.hit_tenants if federation else (result.tenant_id,) * len(result.hits)
    ranked_hits = list(zip(result.hits, hit_tenants, strict=True))
    if result.trust_state == "trusted" and not result.abstained and (
        access_context is None or access_context.egress_allowed
    ):
        _rank_delivered_images(query, ranked_hits, media_env, principal)
    related_hits = [(hit, result.tenant_id) for hit in run.related_hits]
    hits = [
        _search_hit_model(hit, include_scores=True, image=images.reference(hit, tenant))
        for hit, tenant in ranked_hits
    ]
    related_items = [
        _search_hit_model(hit, include_scores=False, image=images.reference(hit, tenant))
        for hit, tenant in related_hits
    ]
    if delivery_logging_enabled():
        record_delivery(
            surface="mcp_search", query=query, tenant=result.tenant_id,
            candidates=(), rank_cut=() if federation else result.diagnostics.rank_cut_ids,
            omitted=federation.omitted if federation else (),
            delivered=[
                delivered_hit(hit, model.image.content_digest if model.image is not None else None, tenant=tenant)
                for (hit, tenant), model in zip([*ranked_hits, *related_hits], [*hits, *related_items], strict=True)
            ],
            reasons={}, withheld_media=images.withheld, otherwise="not_delivered",
            abstained=result.abstained, trust_state=result.trust_state,
        )
    return hits, related_items


def _search_advice_and_evidence(
    run: _Pipeline,
    result: TrustedResult,
    hits: list[SearchHit],
    compact: EvidenceBundle | None,
    reasoning_available: bool,
) -> tuple[str, SearchEvidence | None, AnswerCheck, HistoricalSearchEvidence | None]:
    """The advice, the citable evidence, the answer check and the historical candidates."""
    evidence_enabled = run.evidence_enabled
    advice = _search_advice(result, hits, reasoning_available) + ELIGIBILITY_NOTE
    evidence = (
        _search_evidence(result, run.limit)
        if evidence_enabled and compact is None else None
    )
    if compact is not None:
        evidence = SearchEvidence(
            decision=compact.decision, reason_code=compact.reason_code,
            citable=[item.chunk_id for item in compact.items],
        )
    check = answer_check(
        evidence is not None and bool(evidence.citable),
        result.query_support, result.calibration_coverage,
    )
    if check == "unconfirmed":
        advice += UNCONFIRMED_ADVICE
    historical = _historical_evidence(result, run.retrieval.effective_k) if evidence_enabled else None
    if evidence is not None and evidence.decision == "answer":
        advice += SEARCH_EVIDENCE_NOTE
    if evidence is not None and result.trust_state != "trusted":
        # A development-mode degraded result can keep its `ok` verdicts, so `citable` is not
        # empty; `recall_evidence` qualifies the same items, and search must not read cleaner.
        advice += _degraded_note(result.failure_code)
    if historical is not None:
        advice += HISTORICAL_RECORD_NOTE
    return advice, evidence, check, historical


def _search_explanation(run: _Pipeline, result: TrustedResult) -> dict[str, Any]:
    return run.explanation(
        result,
        selection_reason="compact_evidence" if run.packing else "retrieval_order_preserved",
        trust_reason=None if not result.abstained else result.reason,
        abstention_reason=result.reason if result.abstained else None,
        generation_id=result.generation_id or "legacy",
        # Counts only, never corpus text or identifiers; see `memory_audit`.
        details={"memory_audit": memory_audit(result.hits),
                 **({"textual_packing": run.packing} if run.packing else {})},
    )


def _search_result(
    query: str,
    *,
    run: _Pipeline,
    result: TrustedResult,
    check: AnswerCheck,
    advice: str,
    cost: tuple[dict[str, float], float, bool],
    hits: list[SearchHit],
    evidence: SearchEvidence | None,
    historical: HistoricalSearchEvidence | None,
    explanation: dict[str, Any] | None,
    related_items: list[SearchHit],
) -> SearchResult:
    retrieval = run.retrieval
    stage_ms, total_ms, budget_exceeded = cost
    return SearchResult(
        query=query,
        decision_state=result.decision_state
        or decision_state_for(result.hits, gap_warning=result.gap_warning),
        abstained=result.abstained,
        reason=result.reason,
        calibrated=result.calibrated,
        query_support=result.query_support,
        calibration_coverage=result.calibration_coverage,
        answer_check=check,
        calibration_id=result.calibration_id,
        calibration_status=result.calibration_status,
        trust_state=result.trust_state,
        failure_code=result.failure_code,
        tenant_id=result.tenant_id,
        generation_id=result.generation_id,
        pipeline_fingerprint=result.pipeline_fingerprint,
        corpus_fingerprint=result.corpus_fingerprint,
        query_set_digest=result.query_set_digest,
        unknown_term_check=result.diagnostics.unknown_term_check,
        atomic_rescue_skipped=result.diagnostics.atomic_rescue_skipped,
        compiled_graph=result.diagnostics.compiled_graph,
        unknown_terms=list(result.diagnostics.unknown_terms),
        gap_warning=result.gap_warning,
        stale=result.staleness.stale,
        advice=advice,
        embed_ms=round(retrieval.timed.stats.total_ms, 2),
        rerank_ms=result.diagnostics.stage_ms.get("reranking"),
        embedding_profile=result.diagnostics.embedding_profile,
        retrieval_profile=result.diagnostics.retrieval_profile,
        index_generation=result.diagnostics.index_generation,
        candidate_pool_size=result.diagnostics.candidate_pool_size,
        reranking_ran=result.diagnostics.reranking_ran,
        stage_ms=stage_ms,
        total_ms=total_ms,
        latency_budget_ms=retrieval.profile.enforced_budget_ms,
        budget_exceeded=budget_exceeded,
        hits=hits,
        evidence=evidence,
        historical=historical,
        explanation=explanation,
        related_items=related_items,
        related_diagnostics=run.related_diagnostics,
    )


def search_memory(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    source: str | None = None,
    k: int = 5,
    calibration: Calibration | None = None,
    policy: TrustPolicy | None = None,
    explain: bool = False,
    include_related: bool = False,
    related_relation: str = "source",
    related_max_items: int = 3,
    reasoning_available: bool = False,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    env: Mapping[str, str] | None = None,
    *,
    retrieve: Callable[..., _Retrieval] | None = None,
    media_tenants: frozenset[str] = frozenset(),
    media_principal: str | None = None,
) -> SearchResult:
    """Run a trust-evaluated hybrid search and format it into actionable self-recall guidance.

    `policy` defaults to strict, which is the production default for the network service as well
    as the library: a server that degrades by omission would be a server that degrades in
    production. A strict refusal propagates as `TrustRefusal` rather than an empty `SearchResult`,
    because a result object with no hits is indistinguishable from "the gate ran and found
    nothing", and those are the two states this whole layer exists to keep apart.

    Every hit carries confidence + provenance + validity; superseded or out-of-window memories
    are demoted below valid ones, and when no valid hit remains the result abstains.
    `k` is clamped to [1, MAX_SEARCH_K] so an untrusted client cannot request an unbounded result set.

    `security_policy` applies source authorization and `access_context` supplies the principal,
    tenant, purpose, clearance, and egress attributes. The context is required whenever a policy
    is supplied. Related expansion receives the same policy and context.

    `retrieve` runs the retrieval in place of `_retrieve_trusted`, with its arguments; the server
    passes the federation adapter's. `media_tenants` names the tenants besides the result's own that this
    search was authorised to read; an image memory from one of them is delivered with the
    reference to its original.
    """
    run = _run_pipeline(
        store, embedder, query, source=source, k=k, calibration=calibration, policy=policy,
        include_related=include_related, related_relation=related_relation,
        related_max_items=related_max_items, security_policy=security_policy,
        access_context=access_context, env=env, retrieve=retrieve,
        max_items=None, evidence_tool=False,
    )
    result, compact, judge_ms = _judged_search(run, query)
    hits, related_items = _delivered_search_hits(
        run, result, query, env, access_context, media_tenants, media_principal
    )
    advice, evidence, check, historical = _search_advice_and_evidence(
        run, result, hits, compact, reasoning_available
    )
    cost = run.cost(judge_ms)
    explanation = _search_explanation(run, result) if explain else None
    return _search_result(
        query, run=run, result=result, check=check, advice=advice, cost=cost, hits=hits,
        evidence=evidence, historical=historical, explanation=explanation,
        related_items=related_items,
    )




def _merged_related(
    result: TrustedResult, related_result: RelatedEvidenceResult | None
) -> tuple[TrustedResult, set[str]]:
    """The ranked result with the related expansion's new items appended, and their ids."""
    related_ids: set[str] = set()
    if related_result is not None:
        existing = {hit.chunk.id for hit in result.hits}
        added = [hit for hit in related_result.items if hit.chunk.id not in existing]
        related_ids = {hit.chunk.id for hit in added}
        result = replace(result, hits=result.hits + added)
    return result, related_ids


def _evidence_bundle(
    store: PgVectorStore,
    run: _Pipeline,
    ranked_result: TrustedResult,
    result: TrustedResult,
) -> tuple[EvidenceBundle, TrustedResult, frozenset[str]]:
    """The bundle to answer from (compact, query aware or the plain prefix), its pool, and the ids
    of the neighbours it packed that the response reports as related.

    The query aware build opens one `_one_snapshot` of `store` at its first neighbour read and
    holds it until the build returns, so every later read re-enters that pin. A build that reads
    no neighbour opens none.
    """
    retrieval, limit, read_related = run.retrieval, run.limit, run.read_related
    query_aware = run.query_aware
    related_diagnostics = run.related_diagnostics
    compact = run.compact
    if compact is not None:
        return compact, result, frozenset()
    if query_aware:
        generation = _ranked_generation(ranked_result)
        ranked_ids = {hit.chunk.id for hit in ranked_result.hits}
        ranked_ok = {
            hit.chunk.id: hit for hit in reversed(ranked_result.hits) if hit.verdict == "ok"
        }
        pin = ExitStack()
        pinned = False

        def neighbours(anchor: TrustedHit) -> Sequence[TrustedHit]:
            nonlocal pinned
            if not retrieval.related_seed_in_store:
                return ()
            if not pinned:
                pin.enter_context(_one_snapshot(store))
                pinned = True
            try:
                related = read_related(
                    anchor.chunk.id, relation="ordinal", max_items=_ORDINAL_NEIGHBOUR_FETCH
                )
            except (ValueError, PermissionError) as exc:
                related_diagnostics.append(f"related_refused:{type(exc).__name__}")
                return ()
            if related.generation_id != generation:
                related_diagnostics.append("related_generation_mismatch")
                return ()
            return [ranked_ok.get(hit.chunk.id, hit) for hit in related.items]

        tokenizer = _query_aware_tokenizer()
        with pin:
            bundle, neighbours_added = build_query_aware_evidence_bundle(
                ranked_result,
                max_items=limit,
                tokenizer=tokenizer,
                neighbours=neighbours,
                minimum_neighbour_tokens=_O200K_MIN_EVIDENCE_ITEM_TOKENS,
            )
        new_hits = [hit for hit in neighbours_added if hit.chunk.id not in ranked_ids]
        related = frozenset(h.chunk.id for h in neighbours_added if h.chunk.id not in ranked_ok)
        result = replace(ranked_result, hits=ranked_result.hits + new_hits)
        return bundle, result, related
    bundle = build_evidence_bundle(result, EvidencePolicy(max_items=limit))
    return bundle, result, frozenset()


def _record_evidence_delivery(
    query: str,
    run: _Pipeline,
    ranked_result: TrustedResult,
    result: TrustedResult,
    bundle: EvidenceBundle,
    related_hits: list[TrustedHit],
) -> None:
    compact, query_aware = run.compact, run.query_aware
    if delivery_logging_enabled():
        by_id = {hit.chunk.id: hit for hit in result.hits}
        record_delivery(
            surface="mcp_evidence", query=query, tenant=ranked_result.tenant_id,
            candidates=result.hits, rank_cut=ranked_result.diagnostics.rank_cut_ids,
            delivered=[
                *(
                    delivered_hit(by_id[item.chunk_id])
                    if item.chunk_id in by_id else Delivered(item.chunk_id, "text", score=item.confidence)
                    for item in bundle.items
                ),
                *(delivered_hit(hit) for hit in related_hits),
            ],
            reasons={exclusion.chunk_id: exclusion.reason for exclusion in bundle.excluded},
            otherwise=(
                "packing" if compact is not None
                else "query_aware_selection" if query_aware
                else "not_selected"
            ),
            abstained=bundle.decision == "abstain", trust_state=bundle.trust_state,
        )


def _evidence_explanation(
    run: _Pipeline,
    result: TrustedResult,
    bundle: EvidenceBundle,
    related_result: RelatedEvidenceResult | None,
) -> dict[str, Any]:
    retrieval, compact, query_aware = run.retrieval, run.compact, run.query_aware
    return run.explanation(
        result,
        selection_reason=(
            "compact_evidence" if compact is not None
            else "query_aware_evidence" if query_aware
            else "evidence_bundle_prefix"
        ),
        trust_reason=None if not bundle.trust_state else bundle.trust_state,
        abstention_reason=bundle.reason_code,
        related_seed_chunk_id=(related_result.seed_chunk_id if related_result else None),
        related_relation=(related_result.relation if related_result else None),
        generation_id=bundle.index_generation,
        # Audited over the pool the bundle was selected from, which includes the related
        # candidates when expansion ran (query-aware packing selects from the ranked hits and
        # their ordinal neighbours only), so `context.selection_ratio` is the share of that
        # pool the evidence boundary admitted.
        details={
            **({"textual_packing": run.packing} if run.packing else {}),
            "memory_audit": memory_audit(
                result.hits, context_chunk_ids=[item.chunk_id for item in bundle.items]
            ),
            **(
                {"evidence_depth": retrieval.paged_depth.as_dict()}
                if retrieval.paged_depth is not None
                else {}
            ),
        },
    )


def _evidence_result(
    query: str,
    *,
    run: _Pipeline,
    result: TrustedResult,
    bundle: EvidenceBundle,
    prompt: tuple[str, str],
    items: list[EvidenceItemModel],
    check: AnswerCheck,
    advice: str,
    cost: tuple[dict[str, float], float, bool],
    explanation: dict[str, Any] | None,
    related_hits: list[TrustedHit],
) -> EvidenceResult:
    system, user = prompt
    stage_ms, total_ms, budget_exceeded = cost
    return EvidenceResult(
        query=query,
        decision_state=bundle.decision_state,
        decision=bundle.decision,
        reason_code=bundle.reason_code,
        calibrated=bundle.calibrated,
        query_support=bundle.query_support,
        calibration_coverage=bundle.calibration_coverage,
        answer_check=check,
        stale=bundle.stale,
        # From the BUNDLE, not from `result`: one object is the answer to "what may be cited and
        # under what warrant", and reading half of it from a second object is how the two come to
        # disagree. `build_evidence_bundle` copies both fields on every return path.
        trust_state=bundle.trust_state,
        failure_code=bundle.failure_code,
        embedding_profile=bundle.embedding_profile,
        retrieval_profile=bundle.retrieval_profile,
        index_generation=bundle.index_generation,
        unknown_term_check=result.diagnostics.unknown_term_check,
        atomic_rescue_skipped=result.diagnostics.atomic_rescue_skipped,
        compiled_graph=result.diagnostics.compiled_graph,
        unknown_terms=list(result.diagnostics.unknown_terms),
        system_prompt=system,
        user_message=user,
        items=items,
        cards=[_evidence_card_model(card) for card in bundle.cards],
        advice=advice,
        stage_ms=stage_ms,
        total_ms=total_ms,
        latency_budget_ms=run.retrieval.profile.enforced_budget_ms,
        budget_exceeded=budget_exceeded,
        explanation=explanation,
        related_items=[_trusted_evidence_item_model(hit) for hit in related_hits],
        related_diagnostics=run.related_diagnostics,
    )


def evidence_memory(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    source: str | None = None,
    k: int | None = None,
    max_items: int | None = None,
    calibration: Calibration | None = None,
    policy: TrustPolicy | None = None,
    explain: bool = False,
    include_related: bool = False,
    related_relation: str = "source",
    related_max_items: int = 3,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    env: Mapping[str, str] | None = None,
    *,
    retrieve: Callable[..., _Retrieval] | None = None,
) -> EvidenceResult:
    """Retrieve, evaluate trust, and return the evidence boundary — WITHOUT calling a generator.

    This server chooses no generator and ships none; the client is the generator, which is what
    "generator neutral" means here. So the tool stops one step short: it returns the bundle and
    the two rendered messages, and the client runs its own model against them.

    Additive to `search_memory`, and run through the same `_run_pipeline`. Explanation and related
    fields remain opt in and are additive to the existing response shape.

    `security_policy` and `access_context` are forwarded to base retrieval and related evidence
    expansion, so related items receive the same source authorization boundary.

    `k=None` (the tool's default) means the client chose no depth: it retrieves
    `DEFAULT_EVIDENCE_K`, and under `RECALL_PAGED_EVIDENCE=on` the profile's paged depth when the
    results come from paged documents (`recall.paged_evidence`). An explicit `k` is never widened.

    `retrieve` runs the retrieval in place of `_retrieve_trusted`, with its arguments; the server
    passes the federation adapter's.
    """
    run = _run_pipeline(
        store, embedder, query, source=source, k=k, calibration=calibration, policy=policy,
        include_related=include_related, related_relation=related_relation,
        related_max_items=related_max_items, security_policy=security_policy,
        access_context=access_context, env=env, retrieve=retrieve,
        max_items=max_items, evidence_tool=True,
    )
    ranked_result = run.retrieval.result
    related_result = run.related
    result, related_ids = _merged_related(ranked_result, related_result)
    bundle, result, neighbour_ids = _evidence_bundle(store, run, ranked_result, result)
    related_ids |= neighbour_ids
    judge = run.judge
    judge_started = time.perf_counter()
    bundle = judged_bundle(bundle, query, judge)
    judge_ms = None if judge is None else (time.perf_counter() - judge_started) * 1000.0
    register_evidence_cards(bundle.cards, store=store)
    related_hits = run.related_hits
    _record_evidence_delivery(query, run, ranked_result, result, bundle, related_hits)
    prompt = render_evidence_prompt(bundle)
    items = [_evidence_item_model(item, related_ids) for item in bundle.items]
    advice = _evidence_advice(bundle) + ELIGIBILITY_NOTE
    check = answer_check(bundle.decision == "answer", bundle.query_support, bundle.calibration_coverage)
    if check == "unconfirmed":
        advice += UNCONFIRMED_ADVICE
    cost = run.cost(judge_ms)
    explanation = _evidence_explanation(run, result, bundle, related_result) if explain else None
    return _evidence_result(
        query, run=run, result=result, bundle=bundle, prompt=prompt, items=items, check=check,
        advice=advice, cost=cost, explanation=explanation, related_hits=related_hits,
    )




def startup_retrieval_profile(env: dict[str, str] | None = None) -> RetrievalProfile:
    """Resolve and fully validate the process profile. Called once, at server startup.

    Resolution alone used to happen on the first search, which meant a contradictory
    ``RECALL_RETRIEVAL_PROFILE`` / ``RECALL_RERANK`` pair, or a quality profile with no pinned
    reranker artifact, produced a server that started clean and failed on its first client
    request. Startup validation keeps that failure at startup.

    This deliberately does not import torch or load the model. It runs before the store is opened,
    and a configuration error should be reported in milliseconds. The artifact itself is verified
    when the reranker is built.
    """
    values = dict(runtime_environment()) if env is None else env
    if query_aware_evidence_enabled(values):
        _query_aware_tokenizer()
    selected_routing_mode = configured_routing_mode(values)
    profile = resolve_retrieval_profile(values)
    if selected_routing_mode == "active" and profile.name == "legacy":
        # Active routing may select QUALITY_PROFILE on temporal and status queries even when no
        # process profile was configured. Validate that artifact at startup and size the worker
        # pool for FAST_PROFILE, the larger of the two active admission pools.
        _validate_quality_reranker_config(values)
        return FAST_PROFILE
    if profile.name == "quality":
        _validate_quality_reranker_config(values)
    elif profile.name == "code":
        rerank_values = dict(values)
        rerank_values["RECALL_RERANK"] = rerank_values.get("RECALL_RERANK", "").strip() or "1"
        rerank_values["RECALL_RERANK_MODEL"] = rerank_values.get("RECALL_RERANK_MODEL") or "coreb-code"
        spec = resolve_reranker(rerank_values)
        assert spec is not None
        if spec[0] != COREB_CODE_RERANKER_MODEL:
            raise ValueError("the code retrieval profile requires RECALL_RERANK_MODEL=coreb-code")
        _require_remote_model_code_enabled(values, "coreb-code")
        _positive_env(values, "RECALL_RERANK_BATCH_SIZE", 4)
    return profile


__all__ = ["evidence_memory", "search_memory", "startup_retrieval_profile"]
