"""Execution of one `recall_reasoning_query`: generation binding, trusted retrieval, graph
expansion, proposals and the strict refusal.

Moved out of `recall_mcp.service`, which re-exports every name defined here. A name imported
here by name is patched on THIS module; a collaborator called as an attribute of the module
that owns it (`_retrieval._retrieve_trusted`) is patched on that module, its one patch point.
"""

from __future__ import annotations

import copy
import time
from collections.abc import (
    Mapping,
    Sequence,
)
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from datetime import datetime
from typing import (
    Any,
    cast,
)

from recall._env import truthy
from recall.answer_provider import OllamaAnswerProvider
from recall.atomic_rescue import (
    AtomicRescueArtifactError,
    AtomicRescueLineageError,
    AtomicRescueSelectionError,
)
from recall.calibration import Calibration
from recall.embeddings import Embedder
from recall.evidence import (
    AnswerProfile,
    EvidenceBundle,
    EvidencePolicy,
)
from recall.observability import (
    METRICS,
    PerformanceTrace,
    performance_trace_scope,
)
from recall.observability import (
    get_logger as _get_logger,
)
from recall.reasoning import (
    REASONING_API_VERSION,
    GenerationSelection,
    ReasoningDiagnostics,
    ReasoningPolicy,
    ReasoningProviderPorts,
    ReasoningRequest,
    ReasoningResponse,
    SemanticGraphExpansionResult,
    _record_reasoning_metrics,
    reason,
)
from recall.reasoning_expansion import (
    ExpansionProposal,
    ReasoningExpansionRetriever,
    resolve_expansion_provider,
)
from recall.reasoning_graph import ReasoningGraphProjection
from recall.reasoning_planner import ReasoningBudget
from recall.reasoning_proposals import (
    InferenceProposal,
    ProposalProtocolReport,
)
from recall.security_policy import (
    AccessContext,
    SourceSecurityPolicy,
)
from recall.source_conditioning import SourceConditioningArtifactError, source_conditioning_mode
from recall.store import PgVectorStore
from recall.trust_policy import (
    TrustPolicy,
    TrustRefusal,
)
from recall.types import (
    RetrievalResult,
    TrustedResult,
)
from recall_mcp import graph_projection as _graph_projection
from recall_mcp import reasoning_diagnostics as _reasoning_diagnostics
from recall_mcp import retrieval as _retrieval
from recall_mcp import semantic_graph_cache as _semantic_graph_cache
from recall_mcp.graph_projection import (
    _authorized_graph,
    _combined_graph_policy_fingerprint,
)
from recall_mcp.reasoning_common import _reasoning_generation
from recall_mcp.reasoning_diagnostics import (
    _atomic_rescue_shadow_payload,
    _atomic_rescue_shadow_sampled,
    _document_expansion_benchmark_audit_enabled,
    _retrieval_leg_benchmark_audit_enabled,
    _source_admission_benchmark_audit_enabled,
    _source_conditioning_reuse_benchmark_audit_enabled,
    _source_conditioning_reused_audits,
    _source_conditioning_shadow_payload,
    _source_conditioning_shadow_sampled,
)
from recall_mcp.semantic_graph_cache import (
    GRAPH_FIRST_CONTEXT_K,
    GRAPH_FIRST_RETRIEVAL_K,
    _assemble_graph_first_context,
    _cached_deterministic_proposals,
    _expand_semantic_graph,
    _graph_precision_policy_fingerprint,
    _graph_tail_replacement_margin,
    _proposal_policy_scope,
    _provisional_graph_seed_result,
    _resolve_graph_calibration,
    _retrieval_graph,
)
from recall_mcp.settings import runtime_environment, tenant_retrieval_environment

_log = _get_logger("mcp.service")



def _strict_reasoning_refusal(
    refusal: TrustRefusal,
    *,
    tenant_id: str,
    generation: GenerationSelection,
    budget: ReasoningBudget,
    answer_profile: AnswerProfile,
    started: float,
) -> ReasoningResponse:
    bundle = EvidenceBundle(
        query="",
        decision="abstain",
        reason_code=refusal.code.value,
        decision_state="no_supporting_evidence",
        calibrated=False,
        stale=False,
        embedding_profile="legacy",
        retrieval_profile="legacy",
        index_generation=refusal.generation_id or generation.generation_id or "legacy",
        items=(),
        trust_state="refused",
        failure_code=refusal.code.value,
    )
    response = ReasoningResponse(
        schema_version=REASONING_API_VERSION,
        outcome="abstained",
        answer=None,
        clarification_request=None,
        trusted_evidence=bundle,
        inference_proposals=(),
        provider_failures=(),
        reasoning_trace=None,
        contradictions=(),
        unsupported_gaps=(),
        citations=(),
        calibration_id=refusal.calibration_id,
        calibration_status=refusal.calibration_status,
        tenant_id=refusal.tenant_id or tenant_id,
        generation_id=refusal.generation_id or generation.generation_id,
        pipeline_fingerprint=refusal.pipeline_fingerprint or generation.pipeline_fingerprint,
        corpus_fingerprint=refusal.corpus_fingerprint or generation.corpus_fingerprint,
        query_set_digest=refusal.query_set_digest,
        trust_state="refused",
        refusal_reason=refusal.code.value,
        diagnostics=ReasoningDiagnostics(
            latency_ms=int((time.perf_counter() - started) * 1000),
            budget=budget,
            budget_used=None,
            retrieval_stage_ms={},
            generator_invoked=False,
            citations_normalized=False,
            answer_profile=answer_profile,
        ),
    )
    # The same recorder every `reason()` exit uses, so a refusal reaches the latency histogram.
    _record_reasoning_metrics(response)
    return response


def _execute_reasoning_query(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    source: str | None,
    k: int,
    calibration: Calibration | None,
    policy: TrustPolicy | None,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
    graph_expansion: str,
    expand_retrieval: bool,
    answer_provider: OllamaAnswerProvider | None,
    reasoning_policy: ReasoningPolicy,
    budget: ReasoningBudget,
    as_of: datetime | None,
    *,
    answer_profile: AnswerProfile = "dated",
) -> ReasoningResponse:
    """Execute one generation bound reasoning request inside the store snapshot."""
    generation = _reasoning_generation(store)
    retrieval_cache: dict[str, TrustedResult] = {}
    retrieval_context: dict[str, list[float] | None] = {}
    graph_first_expansion: dict[str, SemanticGraphExpansionResult] = {}
    graph_first_error: dict[str, Exception] = {}

    def capture_retrieval_query_vector(vector: list[float]) -> None:
        retrieval_context["query_vector"] = vector
        request._context.query_vector = vector

    def graph_first_transform(raw: RetrievalResult) -> RetrievalResult:
        provisional = _provisional_graph_seed_result(raw, store, request)
        try:
            expansion = _expand_semantic_graph(
                store,
                request,
                provisional,
                calibration,
                embedder,
                security_policy=security_policy,
                access_context=access_context,
                defer_trust_evaluation=True,
                excluded_chunk_ids=frozenset(hit.chunk.id for hit in raw.hits),
                source=source,
            )
            candidates = expansion.scored_candidates
            if source is not None:
                # The semantic graph spans the whole store, so a source scoped request keeps
                # only neighbours inside that source, matched the way the search scope matches.
                candidates = tuple(
                    candidate
                    for candidate in candidates
                    if candidate.chunk.metadata.get("file") == source
                    or candidate.chunk.source == source
                )
                expansion = replace(expansion, scored_candidates=candidates)
            # The calibration read and the margin read are graph steps too: a failure in either
            # must reach the provider boundary like a failed expansion, not end the query.
            active_calibration = _resolve_graph_calibration(store, request, calibration)
            context = _assemble_graph_first_context(
                raw,
                candidates,
                calibration=active_calibration,
                tail_replacement_margin=_graph_tail_replacement_margin(),
            )
        except TrustRefusal:
            raise
        except Exception as exc:  # BROAD-CATCH: error-translation
            # This runs inside retrieval, outside the provider boundary that turns a graph
            # failure into GRAPH_PROVIDER_ERROR with the seed kept. Retrieval continues on the
            # seeds alone and the provider re-raises, so the failure reaches that boundary.
            graph_first_error["error"] = exc
            # The same context cut every success path applies, without the graph's tail margin,
            # whose own read may be what raised.
            return replace(raw, hits=raw.hits[:GRAPH_FIRST_CONTEXT_K])
        # Published only once every graph step succeeded, so the provider never serves an
        # expansion whose context was never assembled.
        graph_first_expansion["result"] = expansion
        return context

    def retrieve(request: ReasoningRequest) -> TrustedResult:
        if "result" not in retrieval_cache:
            performance = request._context.performance
            shadow_values = (
                tenant_retrieval_environment(runtime_environment(), getattr(store, "tenant", None))
                if performance is not None
                else {}
            )
            # One policy for the reused payload and its duplicate, or the reuse audit compares
            # two policies and reports a false mismatch.
            shadow_policy = (
                shadow_values.get("RECALL_SOURCE_CONDITIONING_SHADOW_POLICY", "alpha008")
                .strip()
                .lower()
            )
            benchmark_pin = truthy(shadow_values.get("RECALL_BENCHMARK_PIN"))
            shadow_sampled = False
            shadow_configuration_error = False
            try:
                shadow_requested = source_conditioning_mode(shadow_values) == "shadow"
            except SourceConditioningArtifactError:
                # Any value but off asks for the shadow, so a refused one is reported as its
                # configuration error rather than read as off.
                shadow_requested = shadow_configuration_error = True
            if performance is not None and shadow_requested and not shadow_configuration_error:
                try:
                    shadow_sampled = _source_conditioning_shadow_sampled(query, shadow_values)
                except SourceConditioningArtifactError:
                    shadow_configuration_error = True
            atomic_mode = shadow_values.get("RECALL_ATOMIC_RESCUE_MODE", "off").strip().lower()
            atomic_sampled = False
            atomic_configuration_error = False
            if performance is not None and atomic_mode == "shadow":
                try:
                    atomic_sampled = _atomic_rescue_shadow_sampled(query, shadow_values)
                except AtomicRescueArtifactError:
                    atomic_configuration_error = True
            capture_source_trace = (
                performance is not None
                and shadow_requested
                and not shadow_configuration_error
                and shadow_sampled
                and security_policy is None
                and access_context is None
            )
            capture_atomic_trace = (
                performance is not None
                and atomic_mode == "shadow"
                and not atomic_configuration_error
                and atomic_sampled
                and source is None
                and security_policy is None
                and access_context is None
            )
            capture_shadow_trace = capture_source_trace or capture_atomic_trace
            leg_audit: dict[str, object] | None = None
            source_admission_audit: dict[str, object] | None = None
            baseline_span: AbstractContextManager[Any] = (
                performance.span("baseline_retrieval_ms")
                if performance is not None
                else nullcontext()
            )
            with baseline_span:
                executed = _retrieval._retrieve_trusted(
                    store,
                    embedder,
                    query,
                    source,
                    k,
                    calibration,
                    policy,
                    security_policy=security_policy,
                    access_context=access_context,
                    pool_k=GRAPH_FIRST_RETRIEVAL_K if graph_expansion == "one_hop" else None,
                    pre_trust_transform=(
                        graph_first_transform if graph_expansion == "one_hop" else None
                    ),
                    query_vector_callback=(
                        capture_retrieval_query_vector if graph_expansion == "one_hop" else None
                    ),
                    capture_candidate_trace=capture_shadow_trace,
                )
            if performance is not None and _retrieval_leg_benchmark_audit_enabled():
                if security_policy is not None or access_context is not None:
                    raise ValueError(
                        "retrieval leg benchmark audit is unavailable with source security policy"
                    )
                query_vector = executed.query_vector
                if query_vector is None:
                    raise RuntimeError(
                        "retrieval leg benchmark audit did not capture a query vector"
                    )
                with performance.span("retrieval_leg_benchmark_audit_ms"):
                    leg_audit = _reasoning_diagnostics._retrieval_leg_benchmark_audit_payload(
                        store,
                        query,
                        query_vector,
                        source,
                    )
                performance.set("retrieval_leg_benchmark_audit", leg_audit)
            if performance is not None and _document_expansion_benchmark_audit_enabled():
                if security_policy is not None or access_context is not None:
                    raise ValueError(
                        "document expansion benchmark audit is unavailable with source security "
                        "policy"
                    )
                query_vector = executed.query_vector
                if query_vector is None:
                    raise RuntimeError(
                        "document expansion benchmark audit did not capture a query vector"
                    )
                with performance.span("document_expansion_benchmark_audit_ms"):
                    document_audit = (
                        _reasoning_diagnostics._document_expansion_benchmark_audit_payload(
                            store,
                            embedder,
                            query,
                            query_vector,
                            source,
                            k,
                            calibration,
                            policy,
                            executed.profile,
                        )
                    )
                performance.set("document_expansion_benchmark_audit", document_audit)
            if performance is not None and _source_admission_benchmark_audit_enabled():
                if security_policy is not None or access_context is not None:
                    raise ValueError(
                        "source admission benchmark audit is unavailable with source security "
                        "policy"
                    )
                query_vector = executed.query_vector
                if query_vector is None:
                    raise RuntimeError(
                        "source admission benchmark audit did not capture a query vector"
                    )
                with performance.span("source_admission_benchmark_audit_ms"):
                    source_admission_audit = (
                        _reasoning_diagnostics._source_admission_benchmark_audit_payload(
                            store,
                            embedder,
                            query,
                            query_vector,
                            source,
                            calibration,
                            policy,
                            executed.profile,
                        )
                    )
                performance.set("source_admission_benchmark_audit", source_admission_audit)
            if performance is not None and shadow_requested:
                if shadow_configuration_error:
                    performance.set(
                        "source_conditioning_shadow",
                        {"status": "error", "error_code": "configuration_error"},
                    )
                    METRICS.increment(
                        "recall_source_conditioning_shadow_total",
                        status="configuration_error",
                    )
                elif not shadow_sampled:
                    performance.set("source_conditioning_shadow", {"status": "not_sampled"})
                    METRICS.increment(
                        "recall_source_conditioning_shadow_total", status="not_sampled"
                    )
                elif security_policy is not None or access_context is not None:
                    performance.set(
                        "source_conditioning_shadow",
                        {"status": "skipped", "reason_code": "source_security"},
                    )
                    METRICS.increment(
                        "recall_source_conditioning_shadow_total",
                        status="security_skipped",
                    )
                else:
                    shadow_started = time.perf_counter()
                    trace_trust_ms = 0.0
                    shadow_payload: dict[str, object] | None = None
                    artifact_path = shadow_values.get(
                        "RECALL_SOURCE_CONDITIONING_ARTIFACT", ""
                    ).strip()
                    try:
                        if executed.candidate_trace is None:
                            raise RuntimeError("sampled shadow has no candidate trace")
                        trace_trusted = executed.candidate_trace[1]
                        trace_trust_ms = float(
                            trace_trusted.diagnostics.stage_ms.get(
                                "source_conditioning_trace_trust", 0.0
                            )
                        )
                        reused_legs, reused_pool = _source_conditioning_reused_audits(
                            executed.candidate_trace, executed.profile
                        )
                        if not artifact_path:
                            raise SourceConditioningArtifactError(
                                "source conditioning shadow artifact path is required"
                            )
                        shadow_payload = _source_conditioning_shadow_payload(
                            artifact_path=artifact_path,
                            leg_audit=reused_legs,
                            pool_audit=reused_pool,
                            baseline=executed.result,
                            embedder=embedder,
                            profile=executed.profile,
                            policy=shadow_policy,
                        )
                    except (OSError, SourceConditioningArtifactError):
                        performance.set(
                            "source_conditioning_shadow",
                            {"status": "error", "error_code": "artifact_error"},
                        )
                        METRICS.increment(
                            "recall_source_conditioning_shadow_total",
                            status="artifact_error",
                        )
                    except Exception:  # BROAD-CATCH: fail-open
                        _log.exception("source conditioning shadow computation failed")
                        performance.set(
                            "source_conditioning_shadow",
                            {"status": "error", "error_code": "computation_error"},
                        )
                        METRICS.increment(
                            "recall_source_conditioning_shadow_total",
                            status="computation_error",
                        )
                    reuse_ms = trace_trust_ms + (time.perf_counter() - shadow_started) * 1000.0
                    performance.set_span("source_conditioning_shadow_ms", reuse_ms)
                    if shadow_payload is not None:
                        performance.set("source_conditioning_shadow", shadow_payload)
                        METRICS.increment("recall_source_conditioning_shadow_total", status="ok")
                        added_count = shadow_payload.get("added_count")
                        if isinstance(added_count, int) and not isinstance(added_count, bool):
                            METRICS.increment(
                                "recall_source_conditioning_shadow_added_items_total",
                                value=added_count,
                            )
                        lane_counts_payload = shadow_payload.get("lane_counts")
                        if isinstance(lane_counts_payload, Mapping):
                            for lane, count in lane_counts_payload.items():
                                if isinstance(count, int) and not isinstance(count, bool):
                                    METRICS.increment(
                                        "recall_source_conditioning_shadow_lane_total",
                                        value=count,
                                        lane=str(lane),
                                    )
                        if _source_conditioning_reuse_benchmark_audit_enabled():
                            duplicate_started = time.perf_counter()
                            try:
                                query_vector = executed.query_vector
                                if query_vector is None:
                                    raise RuntimeError(
                                        "reuse benchmark did not capture a query vector"
                                    )
                                duplicate_legs = (
                                    _reasoning_diagnostics._retrieval_leg_benchmark_audit_payload(
                                        store, query, query_vector, source
                                    )
                                )
                                duplicate_pool = (
                                    _reasoning_diagnostics._source_admission_benchmark_audit_payload(
                                        store,
                                        embedder,
                                        query,
                                        query_vector,
                                        source,
                                        calibration,
                                        policy,
                                        executed.profile,
                                    )
                                )
                                duplicate_payload = _source_conditioning_shadow_payload(
                                    artifact_path=artifact_path,
                                    leg_audit=duplicate_legs,
                                    pool_audit=duplicate_pool,
                                    baseline=executed.result,
                                    embedder=embedder,
                                    profile=executed.profile,
                                    policy=shadow_policy,
                                )
                            except Exception:  # BROAD-CATCH: fail-open
                                _log.exception("source conditioning reuse benchmark audit failed")
                                performance.set(
                                    "source_conditioning_trace_reuse_audit",
                                    {"status": "error"},
                                )
                            else:
                                duplicate_ms = (time.perf_counter() - duplicate_started) * 1000.0
                                performance.set_span(
                                    "source_conditioning_duplicate_audit_ms", duplicate_ms
                                )
                                performance.set(
                                    "source_conditioning_trace_reuse_audit",
                                    {
                                        "status": "ok",
                                        "selected_hash_parity": (
                                            shadow_payload["selected_chunk_hashes"]
                                            == duplicate_payload["selected_chunk_hashes"]
                                        ),
                                        "reused_selected_chunk_hashes": shadow_payload[
                                            "selected_chunk_hashes"
                                        ],
                                        "duplicate_selected_chunk_hashes": duplicate_payload[
                                            "selected_chunk_hashes"
                                        ],
                                        "reuse_ms": round(reuse_ms, 3),
                                        "duplicate_ms": round(duplicate_ms, 3),
                                    },
                                )
            if performance is not None and atomic_mode == "shadow":
                atomic_payload: dict[str, object] | None = None
                atomic_started = time.perf_counter()
                benchmark_result: TrustedResult | None = None
                if atomic_configuration_error:
                    atomic_payload = {"status": "error", "error_code": "configuration_error"}
                elif not atomic_sampled:
                    atomic_payload = {"status": "not_sampled"}
                elif source is not None:
                    atomic_payload = {"status": "skipped", "reason_code": "source_scope"}
                elif security_policy is not None or access_context is not None:
                    atomic_payload = {"status": "skipped", "reason_code": "security_scope"}
                else:
                    benchmark_result = copy.deepcopy(executed.result) if benchmark_pin else None
                    artifact_path = shadow_values.get("RECALL_ATOMIC_RESCUE_ARTIFACT", "").strip()
                    try:
                        if not artifact_path:
                            raise AtomicRescueArtifactError(
                                "atomic rescue shadow artifact path is required"
                            )
                        if executed.query_vector is None:
                            raise AtomicRescueSelectionError(
                                "atomic rescue shadow has no query vector"
                            )
                        if executed.candidate_trace is None:
                            raise AtomicRescueSelectionError(
                                "atomic rescue shadow has no candidate trace"
                            )
                        atomic_payload = _atomic_rescue_shadow_payload(
                            artifact_path=artifact_path,
                            query=query,
                            query_vector=executed.query_vector,
                            candidate_trace=executed.candidate_trace,
                            baseline=executed.result,
                            embedder=embedder,
                            expected_path=(
                                shadow_values.get(
                                    "RECALL_BENCHMARK_ATOMIC_RESCUE_EXPECTED", ""
                                ).strip()
                                or None
                                if benchmark_pin
                                else None
                            ),
                        )
                    except AtomicRescueLineageError:
                        atomic_payload = {"status": "error", "error_code": "lineage_error"}
                    except (OSError, AtomicRescueArtifactError):
                        atomic_payload = {"status": "error", "error_code": "artifact_error"}
                    except AtomicRescueSelectionError:
                        atomic_payload = {"status": "error", "error_code": "computation_error"}
                    except Exception:  # BROAD-CATCH: fail-open
                        _log.exception("atomic rescue shadow computation failed")
                        atomic_payload = {"status": "error", "error_code": "computation_error"}
                if benchmark_result is not None:
                    atomic_payload["benchmark_public_result_unchanged"] = (
                        executed.result == benchmark_result
                    )
                atomic_ms = (time.perf_counter() - atomic_started) * 1000.0
                performance.set_span("atomic_rescue_shadow_ms", atomic_ms)
                performance.set("atomic_rescue_shadow", atomic_payload)
                status = str(atomic_payload.get("status", "error"))
                outcome_code = atomic_payload.get("reason_code") or atomic_payload.get("error_code")
                METRICS.increment(
                    "recall_atomic_rescue_shadow_total",
                    status=str(outcome_code) if outcome_code is not None else status,
                )
                selector_ms = atomic_payload.get("selector_ms")
                if isinstance(selector_ms, (int, float)) and not isinstance(selector_ms, bool):
                    METRICS.observe("recall_atomic_rescue_selector_ms", float(selector_ms))
            result = executed.result
            retrieval_cache["result"] = replace(
                result,
                tenant_id=result.tenant_id or store.tenant,
                generation_id=result.generation_id or generation.generation_id,
            )
            retrieval_context["query_vector"] = getattr(executed, "query_vector", None)
        request._context.query_vector = retrieval_context.get("query_vector")
        return retrieval_cache["result"]

    def graph_provider(
        request: ReasoningRequest, retrieval: TrustedResult
    ) -> ReasoningGraphProjection:
        if source is not None:
            graph = _retrieval_graph(retrieval, include_text=True)
        else:
            graph = _graph_projection._store_graph(
                store,
                include_text=True,
                policy_fingerprint=_combined_graph_policy_fingerprint(
                    security_policy=security_policy,
                    graph_policy_fingerprint=(
                        _graph_precision_policy_fingerprint()
                        if graph_expansion == "one_hop"
                        else None
                    ),
                ),
            )
        return _authorized_graph(store, graph, security_policy, access_context)

    def proposal_provider(
        request: ReasoningRequest,
        graph: ReasoningGraphProjection,
        retrieval: TrustedResult,
    ) -> Sequence[InferenceProposal] | ProposalProtocolReport:
        del retrieval
        if source is not None:
            # A source scoped graph is built for this request alone (`graph_provider`), so
            # caching its proposals would only evict the store graph's entry.
            return tuple(
                _semantic_graph_cache.deterministic_inference_proposals(
                    graph, pipeline_id=graph.pipeline_fingerprint or "legacy"
                )
            )
        return _cached_deterministic_proposals(
            graph,
            pipeline_id=graph.pipeline_fingerprint or "legacy",
            policy_scope=request.policy_scope
            or _proposal_policy_scope(security_policy, access_context),
        )

    def graph_expansion_provider(
        request: ReasoningRequest, retrieval: TrustedResult
    ) -> SemanticGraphExpansionResult:
        error = graph_first_error.get("error")
        if error is not None:
            raise error
        prepared = graph_first_expansion.get("result")
        if prepared is not None:
            return replace(prepared, retrieval=retrieval)
        return _expand_semantic_graph(
            store,
            request,
            retrieval,
            calibration,
            embedder,
            security_policy=security_policy,
            access_context=access_context,
        )

    expansion_provider = resolve_expansion_provider() if expand_retrieval else None

    def expansion_retriever(
        request: ReasoningRequest,
        proposal: ExpansionProposal,
        initial: TrustedResult,
    ) -> TrustedResult:
        del request, initial
        expanded: TrustedResult = _retrieval._retrieve_trusted(
            store,
            embedder,
            proposal.query,
            source,
            k,
            calibration,
            policy,
            security_policy=security_policy,
            access_context=access_context,
        ).result
        return replace(
            expanded,
            tenant_id=expanded.tenant_id or store.tenant,
            generation_id=expanded.generation_id or generation.generation_id,
        )

    request = ReasoningRequest(
        query=query,
        tenant_id=store.tenant,
        generation=generation,
        providers=ReasoningProviderPorts(
            retriever=retrieve,
            graph_provider=graph_provider,
            proposal_provider=proposal_provider,
            expansion_provider=expansion_provider,
            expansion_retriever=cast(ReasoningExpansionRetriever, expansion_retriever),
            graph_expansion_provider=graph_expansion_provider,
            answer_provider=answer_provider,
        ),
        policy=reasoning_policy,
        budget=budget,
        evidence_policy=EvidencePolicy(
            max_items=GRAPH_FIRST_CONTEXT_K if graph_expansion == "one_hop" else max(1, k)
        ),
        as_of=as_of,
        policy_scope=_proposal_policy_scope(security_policy, access_context),
        answer_profile=answer_profile,
    )
    request._context.performance = PerformanceTrace()
    started = time.perf_counter()
    try:
        with performance_trace_scope(request._context.performance):
            return reason(request)
    except TrustRefusal as exc:
        return _strict_reasoning_refusal(
            exc,
            tenant_id=store.tenant,
            generation=generation,
            budget=budget,
            answer_profile=answer_profile,
            started=started,
        )
