"""Execute trusted retrieval requests and account for their cost and admission."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from recall._env import runtime_environment, tenant_retrieval_environment
from recall.answerability import admitted, answerability_mode, caller_judge
from recall.calibration import Calibration
from recall.decision_ledger import DecisionLedger
from recall.delivery import FederatedDelivery
from recall.embeddings import Embedder
from recall.observability import METRICS, get_logger
from recall.paged_evidence import PagedDepthDecision, decide_depth
from recall.profiles import (
    FAST_PROFILE,
    QUALITY_PROFILE,
    RetrievalAdmission,
    RetrievalOverloaded,
    RetrievalProfile,
    resolve_retrieval_profile,
)
from recall.query_class import configured_routing_mode, route_query
from recall.rerank import Reranker
from recall.retriever import RetrievalCandidateTrace
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.store import PgVectorStore
from recall.timing import TimedEmbedder
from recall.trust import check_upcoming_prerequisites, trusted_search
from recall.trust_policy import TrustPolicy, TrustRefusal
from recall.types import RetrievalResult, TrustedHit, TrustedResult
from recall import model_factories as _factories
from recall.application.jira_native import ISSUE_REFERENCE, native_jira_related
from recall.application.repair_rules import is_repair_query, observe_repair_rule, repair_rule_shadow_tenant
from recall.application.jira_config import (
    jira_exact_id_base,
    jira_exact_id_source_prefix,
    jira_issue_source,
    jira_link_follow_enabled,
)

_log = get_logger("mcp.service")
MAX_SEARCH_K = 50
MAX_QUERY_CHARS = 4096
_JIRA_ISSUE_KEY = re.compile(r"(?<![\w/-])[A-Za-z][A-Za-z0-9]+-[0-9]+(?![\w/-])")


@dataclass(frozen=True)
class _Retrieval:
    """One executed retrieval, with everything the two cost surfaces are computed from."""

    result: TrustedResult
    timed: TimedEmbedder
    profile: RetrievalProfile
    request_started: float
    admission_wait_ms: float
    #: `k` AFTER both clamps (MAX_SEARCH_K, then the profile's `returned_k`), or the depth the
    #: paged decision chose (up to the profile's paged depth) when one was made. Returned because
    #: a caller that needs to bound anything by `k` must bound it by the effective one: the raw
    #: argument is what the client asked for, not what the process allowed.
    effective_k: int
    #: The baseline query vector, retained only for providers inside this request.
    query_vector: list[float] | None = None
    #: Private full candidate trace, present only for a sampled source conditioning shadow.
    candidate_trace: tuple[RetrievalCandidateTrace, TrustedResult, Calibration] | None = None
    #: The paged evidence depth decision, present only when the caller asked for one.
    paged_depth: PagedDepthDecision | None = None
    #: False when the first served hit came from another federation leg: related expansion looks
    #: the seed up in the serving store, which does not hold that leg's chunks.
    related_seed_in_store: bool = True
    native_jira_items: tuple[TrustedHit, ...] = ()
    #: Milliseconds the answerability judge took in `gate` mode, None when it did not run.
    admit_judge_ms: float | None = None
    federation_delivery: FederatedDelivery | None = None


class _ServedDepthLedger(DecisionLedger):
    """A decision ledger that records the depth chosen (a bound) rather than the depth retrieved.

    A paged depth decision retrieves at the paged depth and cuts before the trust gate, so the
    `k` `trusted_search` hands the ledger is the retrieval depth, not what the request returned.
    """

    def __init__(
        self, store: Any, *, actor: str, served_k: Callable[[], int], query_review: bool = False,
    ) -> None:
        super().__init__(store, actor=actor, query_review=query_review)
        self._served_k = served_k

    def _k(self, retrieved: int | None) -> int | None:
        # A witness never raises: should the served depth be unreadable, record what was retrieved.
        try:
            return self._served_k()
        except Exception:  # BROAD-CATCH: fail-open, the ledger must not out-enforce the search
            return retrieved

    def record_decision(
        self,
        result: TrustedResult,
        *,
        k: int | None = None,
        valid_time: datetime | None = None,
        known_as_of: datetime | None = None,
    ) -> str | None:
        return super().record_decision(
            result, k=self._k(k), valid_time=valid_time, known_as_of=known_as_of
        )

    def record_refusal(
        self,
        refusal: TrustRefusal,
        *,
        query: str,
        k: int | None = None,
        valid_time: datetime | None = None,
        known_as_of: datetime | None = None,
    ) -> str | None:
        return super().record_refusal(
            refusal, query=query, k=self._k(k), valid_time=valid_time, known_as_of=known_as_of
        )


@contextmanager
def _searched_generation(store: object) -> Iterator[str]:
    """Pin the generation one search reads, and name it.

    `GenerationStore.generation_id` asks the database for the active pointer unless a snapshot pins
    it. Read before the snapshot `trusted_search` takes, it cost one extra query per search, and a
    promotion landing in between made a response name one generation as `index_generation` while
    its hits came from another. Entering the store's own snapshot first makes the one inside
    `trusted_search` reuse this pin. A store without snapshots answers its constant identity.
    `LiteStore.snapshot` pins a SQLite read view and yields None, so its identity is read inside
    that view; `str(None)` would name the generation "None".
    """
    snapshot = getattr(store, "snapshot", None)
    if callable(snapshot):
        with snapshot() as generation_id:
            if generation_id is None:
                generation_id = getattr(store, "generation_id", "legacy")
            yield str(generation_id)
        return
    yield str(getattr(store, "generation_id", "legacy"))


def _native_jira_request(env: Mapping[str, str] | None) -> dict[str, bool]:
    """The keyword that asks `_retrieve_trusted` for native Jira items, passed only when it is on.

    Passing it only then keeps a supplied `retrieve` (the federation adapter, test doubles) on
    exactly the call it saw before the switch existed, as the paged depth keyword does.
    """
    values = runtime_environment() if env is None else env
    return {"native_jira": True} if jira_link_follow_enabled(values.get("RECALL_JIRA_LINK_FOLLOW")) else {}


@dataclass
class _PagedDepth:
    """Choose and track the served depth before the trust gate sees any candidates."""

    standard_k: int
    wide_k: int
    profile_name: str
    decision: PagedDepthDecision | None = None

    def select(self, value: RetrievalResult) -> RetrievalResult:
        chosen = decide_depth(value.hits, standard_k=self.standard_k, paged_k=self.wide_k)
        self.decision = chosen
        METRICS.increment(
            "recall_evidence_depth_total",
            profile=self.profile_name,
            paged=str(chosen.paged).lower(),
            signal=chosen.signal,
        )
        return replace(value, hits=value.hits[: chosen.depth])

    def served_k(self) -> int:
        return self.decision.depth if self.decision is not None else self.standard_k


@dataclass(frozen=True)
class _RetrievalPlan:
    values: dict[str, str]
    profile: RetrievalProfile
    repair_rule_shadow: bool
    fetch_k: int
    pre_trust_transform: Callable[[RetrievalResult], RetrievalResult] | None
    paged: _PagedDepth | None


def _plan_retrieval_depth(
    profile: RetrievalProfile,
    k: int,
    *,
    pool_k: int | None,
    pre_trust_transform: Callable[[RetrievalResult], RetrievalResult] | None,
    paged_depth: bool,
) -> tuple[int, _PagedDepth | None]:
    """Clamp the requested depth and create a selector only for eligible requests."""
    requested_k = k if pool_k is None else pool_k
    k = max(1, min(requested_k, MAX_SEARCH_K))
    if profile.name != "legacy" and pool_k is None:
        k = min(k, profile.returned_k)
    # Paged evidence depth (`recall.paged_evidence`): retrieve at the profile's paged depth and cut
    # the ranked pool back to the standard depth BEFORE the trust gate unless the pool is paged.
    # The retriever's order does not depend on `k` (every leg fetches `candidate_k` and the list is
    # cut at the end), so a standard pool cut here is exactly what a plain `k` search returns.
    # Only for a caller that set no other pool or transform: those own their own depth. A profile
    # that does not opt in (`paged_returned_k` None, hosted-quality) keeps its depth unchanged.
    if (
        paged_depth
        and pool_k is None
        and pre_trust_transform is None
        and profile.paged_returned_k is not None
    ):
        wide_k = max(k, min(profile.paged_k, MAX_SEARCH_K))
        return wide_k, _PagedDepth(k, wide_k, profile.name)
    return k, None


def _plan_retrieval_request(
    store: PgVectorStore,
    query: str,
    k: int,
    *,
    env: Mapping[str, str] | None,
    pool_k: int | None,
    pre_trust_transform: Callable[[RetrievalResult], RetrievalResult] | None,
    paged_depth: bool,
) -> _RetrievalPlan:
    """Resolve request limits, tenant settings, routing, and the pre-trust hook."""
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(
            f"query is {len(query)} characters, over the {MAX_QUERY_CHARS}-character limit. "
            "Search cost scales with query length while the rate budget does not, so an "
            "unbounded query is a shared-database denial of service. Ask a shorter question."
        )
    values = tenant_retrieval_environment(
        runtime_environment() if env is None else env, getattr(store, "tenant", None)
    )
    rule_tenant = repair_rule_shadow_tenant(values)
    repair_rule_shadow = (
        rule_tenant is not None and rule_tenant == getattr(store, "tenant", None)
        and values.get("RECALL_FEDERATION_MODE", "off").strip().casefold() in {"", "off"}
        and pool_k is None and pre_trust_transform is None and is_repair_query(query)
    )
    profile = resolve_retrieval_profile(values)
    selected_mode = configured_routing_mode(values)
    if selected_mode == "active" and profile.name == "legacy":
        decision = route_query(query)
        profile = FAST_PROFILE if decision.profile == "fast" else QUALITY_PROFILE
    fetch_k, paged = _plan_retrieval_depth(
        profile, k, pool_k=pool_k, pre_trust_transform=pre_trust_transform, paged_depth=paged_depth,
    )
    transform = paged.select if paged is not None else pre_trust_transform
    return _RetrievalPlan(values, profile, repair_rule_shadow, fetch_k, transform, paged)


def _request_ledger(
    store: PgVectorStore, values: dict[str, str], paged: _PagedDepth | None
) -> DecisionLedger | None:
    ledger = DecisionLedger.from_env(store, env=values, actor="mcp-service")
    if ledger is not None and paged is not None:
        # Retrieved wide for a depth decision: the ledger records the depth chosen
        # (or the standard depth, for a refusal before any decision), not the depth retrieved.
        ledger = _ServedDepthLedger(
            store,
            actor="mcp-service",
            query_review=ledger.query_review,
            served_k=paged.served_k,
        )
    return ledger


def _vector_capturing_transform(
    pre_trust_transform: Callable[[RetrievalResult], RetrievalResult] | None,
    query_vector_callback: Callable[[list[float]], None] | None,
    timed: TimedEmbedder,
) -> Callable[[RetrievalResult], RetrievalResult] | None:
    """The pre-trust hook, handing the query vector to the callback first when both are given."""
    if pre_trust_transform is None or query_vector_callback is None:
        return pre_trust_transform

    def capture_query_vector(value: RetrievalResult) -> RetrievalResult:
        query_vector = timed.last_query_vector
        if query_vector is not None:
            query_vector_callback(query_vector)
        return pre_trust_transform(value)

    return capture_query_vector


@contextmanager
def _accounted_failures(profile: RetrievalProfile, request_started: float) -> Iterator[None]:
    """Count a shed request as a rejection and any other exit by exception as a failure."""
    try:
        yield
    except RetrievalOverloaded as exc:
        METRICS.increment(
            "recall_retrieval_rejected_total", profile=profile.name, reason=exc.reason
        )
        raise
    except BaseException:
        METRICS.observe(
            "recall_retrieval_total_ms",
            round((time.perf_counter() - request_started) * 1000.0, 3),
            profile=profile.name,
        )
        METRICS.increment("recall_retrieval_failed_total", profile=profile.name)
        raise


def _jira_exact_source(
    store: PgVectorStore,
    query: str,
    values: Mapping[str, str],
    jira_access: tuple[SourceSecurityPolicy, AccessContext] | None,
) -> str | None:
    """The one Jira issue source a query names by key, when the exact id route applies."""
    jira_source = None
    if jira_access is not None and getattr(store, "tenant", None) == jira_access[1].tenant:
        base = jira_exact_id_base(values.get("RECALL_JIRA_EXACT_ID_BASE_URL", ""))
        if base:
            keys = {key.upper() for key in _JIRA_ISSUE_KEY.findall(query)}
            if len(keys) == 1:
                key = next(iter(keys))
                prefix = jira_exact_id_source_prefix(values.get("RECALL_JIRA_EXACT_ID_SOURCE_PREFIX", ""))
                jira_source = jira_issue_source(base, prefix, key)
    return jira_source


def _jira_routed_result(
    retrieve: Callable[[str | None], TrustedResult],
    store: PgVectorStore,
    query: str,
    source: str | None,
    values: Mapping[str, str],
    jira_access: tuple[SourceSecurityPolicy, AccessContext] | None,
    *,
    native_jira: bool,
    repair_rule_shadow: bool,
    candidate_traces: list[tuple[RetrievalCandidateTrace, TrustedResult, Calibration]],
) -> tuple[TrustedResult, tuple[TrustedHit, ...]]:
    """Serve the exact Jira issue when it is trusted, else the plain search, then linked issues."""
    native_jira_items: tuple[TrustedHit, ...] = ()
    jira_source = _jira_exact_source(store, query, values, jira_access)
    result = retrieve(jira_source if jira_source is not None else source)
    exact_id_served = jira_source is not None
    if jira_source is not None and (
        result.abstained or not result.calibrated or result.staleness.stale
        or not any(hit.verdict == "ok" for hit in result.hits)
        or any(hit.chunk.source != jira_source for hit in result.hits)
    ):
        if repair_rule_shadow:
            candidate_traces.clear()
        result = retrieve(source)
        exact_id_served = False
    if (
        native_jira and jira_access is not None and not exact_id_served
        and jira_link_follow_enabled(values.get("RECALL_JIRA_LINK_FOLLOW"))
        and not ISSUE_REFERENCE.search(query)
    ):
        linked, tokens = native_jira_related(store, result, *jira_access, values)
        native_jira_items = tuple(linked)
        if tokens:
            _log.info("native Jira Voyage usage tokens=%d", tokens)
    return result, native_jira_items


def _served_retrieval(
    result: TrustedResult,
    timed: TimedEmbedder,
    plan: _RetrievalPlan,
    request_started: float,
    admission_wait_ms: float,
    *,
    capture_candidate_trace: bool,
    candidate_traces: list[tuple[RetrievalCandidateTrace, TrustedResult, Calibration]],
    native_jira_items: tuple[TrustedHit, ...],
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> _Retrieval:
    """Apply the answerability admission and the repair rule shadow, and record the retrieval."""
    values, profile, paged = plan.values, plan.profile, plan.paged
    if capture_candidate_trace and len(candidate_traces) != 1:
        raise RuntimeError("sampled shadow did not retain exactly one candidate trace")
    depth_decision = paged.decision if paged is not None else None
    effective_k = depth_decision.depth if depth_decision is not None else plan.fetch_k
    admit_judge_ms = None
    mode = answerability_mode(values)
    judge = caller_judge(values, security_policy, access_context) if mode != "annotate" else None
    if judge is not None:
        admit_started = time.perf_counter()
        result = admitted(result, effective_k, judge, veto=mode == "gate")
        admit_judge_ms = (time.perf_counter() - admit_started) * 1000.0
    if plan.repair_rule_shadow:
        # A scoped lookup can fall back to the original source. Only its final pool belongs
        # to the served result. Keep the shadow trace out of the retrieval response.
        observe_repair_rule(result, candidate_traces[-1][1] if candidate_traces else None)
    return _Retrieval(
        result,
        timed,
        profile,
        request_started,
        admission_wait_ms,
        effective_k,
        query_vector=timed.last_query_vector,
        candidate_trace=candidate_traces[0] if capture_candidate_trace else None,
        paged_depth=depth_decision,
        native_jira_items=native_jira_items,
        admit_judge_ms=admit_judge_ms,
    )


def _retrieve_trusted(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    source: str | None,
    k: int,
    calibration: Calibration | None,
    policy: TrustPolicy | None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    env: Mapping[str, str] | None = None,
    pool_k: int | None = None,
    pre_trust_transform: Callable[[RetrievalResult], RetrievalResult] | None = None,
    query_vector_callback: Callable[[list[float]], None] | None = None,
    capture_candidate_trace: bool = False,
    *,
    reranker_builder: Callable[..., Reranker | None] | None = None,
    admission_factory: Callable[[RetrievalProfile], RetrievalAdmission] | None = None,
    trusted_search_fn: Callable[..., TrustedResult] | None = None,
    paged_depth: bool = False,
    native_jira: bool = False,
    upcoming: bool = False,
) -> _Retrieval:
    """The guarded, instrumented retrieval shared by search and evidence assembly.

    The optional factories preserve the legacy service test seams while this module owns the
    retrieval execution boundary. The guards and observations stay in one implementation so
    search, evidence, graph-first, and reasoning paths cannot silently diverge.

    `native_jira` asks for native Jira link expansion. Only `search_memory` and `evidence_memory`
    pass it, because they are the callers that serve `native_jira_items`; for any other caller the
    Voyage call would send text out and its answer would be discarded.

    `upcoming` says the caller lists upcoming memories, so each one that declares prerequisites is
    checked with them at its start (`recall.trust.check_upcoming_prerequisites`).
    """
    # Resolved here, not as parameter defaults: a default is bound when the function is defined,
    # so patching reached nothing. The reranker builder and the admission are read from the module
    # that owns them, `factories`, their one patch point; `trusted_search` (from `recall.trust`) is
    # patched on this module.
    if reranker_builder is None:
        reranker_builder = _factories._build_reranker
    if admission_factory is None:
        admission_factory = _factories._admission
    search_fn: Callable[..., TrustedResult] = trusted_search if trusted_search_fn is None else trusted_search_fn
    plan = _plan_retrieval_request(
        store, query, k, env=env, pool_k=pool_k,
        pre_trust_transform=pre_trust_transform, paged_depth=paged_depth,
    )
    values, profile = plan.values, plan.profile
    repair_rule_shadow = plan.repair_rule_shadow
    timed = TimedEmbedder(embedder)
    request_started = time.perf_counter()
    admission_wait_ms = 0.0
    candidate_traces: list[tuple[RetrievalCandidateTrace, TrustedResult, Calibration]] = []

    def capture_trace(
        raw: RetrievalCandidateTrace,
        trusted: TrustedResult,
        active_calibration: Calibration,
    ) -> None:
        candidate_traces.append((raw, trusted, active_calibration))

    with _accounted_failures(profile, request_started):
        ledger = _request_ledger(store, values, plan.paged)
        with admission_factory(profile):
            admission_wait_ms = (time.perf_counter() - request_started) * 1000.0
            effective_pre_trust_transform = _vector_capturing_transform(
                plan.pre_trust_transform, query_vector_callback, timed
            )
            with _searched_generation(store) as generation:
                reranker = reranker_builder(profile, env=values)

                def retrieve(scoped_source: str | None) -> TrustedResult:
                    return search_fn(
                        store,
                        timed,
                        query,
                        k=plan.fetch_k,
                        source=scoped_source,
                        calibration=calibration,
                        reranker=reranker,
                        candidate_k=profile.candidate_k,
                        retrieval_profile=profile.name,
                        index_generation=generation,
                        policy=policy,
                        security_policy=security_policy,
                        access_context=access_context,
                        ledger=ledger,
                        env=values,
                        pre_trust_transform=effective_pre_trust_transform,
                        candidate_trace_callback=(
                            capture_trace if capture_candidate_trace or repair_rule_shadow else None
                        ),
                    )

                # Both Jira routes apply only to a plain, unscoped, authorized retrieval. Holding the
                # policy and context themselves, not a bool, keeps them typed as present below.
                jira_access = (
                    (security_policy, access_context)
                    if source is None and security_policy is not None and access_context is not None
                    and pool_k is None and effective_pre_trust_transform is None
                    and query_vector_callback is None and not capture_candidate_trace
                    and "://" not in query
                    else None
                )
                result, native_jira_items = _jira_routed_result(
                    retrieve, store, query, source, values, jira_access,
                    native_jira=native_jira, repair_rule_shadow=repair_rule_shadow,
                    candidate_traces=candidate_traces,
                )
                if upcoming:
                    result = check_upcoming_prerequisites(store, result)
    return _served_retrieval(
        result, timed, plan, request_started, admission_wait_ms,
        capture_candidate_trace=capture_candidate_trace, candidate_traces=candidate_traces,
        native_jira_items=native_jira_items, security_policy=security_policy, access_context=access_context,
    )


def _cost_surface(
    retrieval: _Retrieval, assembly_started: float, judge_ms: float | None = None
) -> tuple[dict[str, float], float, bool]:
    """Return retrieval stage timings, total latency, and the budget verdict.

    `judge_ms` is the opt-in answerability judge's time inside evidence assembly, and
    `retrieval.admit_judge_ms` its time in `gate` mode inside the retrieval. Both are hosted
    calls, not retrieval work: they share one stage and are left out of the retrieval budget.
    """
    profile = retrieval.profile
    now = time.perf_counter()
    stage_ms = dict(retrieval.result.diagnostics.stage_ms)
    stage_ms["admission_wait"] = round(retrieval.admission_wait_ms, 3)
    assembly_ms = (now - assembly_started) * 1000.0
    admit_ms = retrieval.admit_judge_ms
    if judge_ms is not None or admit_ms is not None:
        stage_ms["answerability_judge"] = round((judge_ms or 0.0) + (admit_ms or 0.0), 3)
    if judge_ms is not None:
        assembly_ms -= judge_ms
    stage_ms["evidence_assembly"] = round(assembly_ms, 3)
    elapsed_ms = (now - retrieval.request_started) * 1000.0
    total_ms = round(elapsed_ms, 3)
    served_ms = elapsed_ms - retrieval.admission_wait_ms - (judge_ms or 0.0) - (admit_ms or 0.0)
    budget = profile.enforced_budget_ms
    budget_exceeded = budget is not None and served_ms > budget
    for stage, value in stage_ms.items():
        METRICS.observe("recall_retrieval_stage_ms", value, profile=profile.name, stage=stage)
    METRICS.observe("recall_retrieval_total_ms", total_ms, profile=profile.name)
    if budget_exceeded:
        METRICS.increment("recall_retrieval_budget_exceeded_total", profile=profile.name)
        _log.warning(
            "retrieval served in %.1f ms against the %d ms budget of profile %r "
            "(%.1f ms queued, %.1f ms total)",
            served_ms,
            budget,
            profile.name,
            retrieval.admission_wait_ms,
            total_ms,
        )
    return stage_ms, total_ms, budget_exceeded
