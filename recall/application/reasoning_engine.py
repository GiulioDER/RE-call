"""Execution of one `recall_reasoning_query`: generation binding, trusted retrieval, graph
expansion, proposals and the strict refusal.

Moved out of `recall_mcp.service`, which re-exports only `_execute_reasoning_query` and
`_strict_reasoning_refusal` from here, not the other names defined here. A name imported
here by name is patched on THIS module; a collaborator called as an attribute of the module
that owns it (`_retrieval._retrieve_trusted`) is patched on that module, its one patch point.
"""

from __future__ import annotations

import copy
import os
import time
from collections.abc import (
    Mapping,
    Sequence,
)
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import (
    Any,
)

from recall._env import atomic_rescue_mode, truthy
from recall.answer_provider import OllamaAnswerProvider
from recall.atomic_artifact import AtomicRescueArtifactError, AtomicRescueLineageError
from recall.atomic_rescue_ranking import AtomicRescueSelectionError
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
    ReasoningRequestLike,
    select_expansion_provider,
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
    caller_may_egress,
    caller_provider,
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
from recall.application import graph_projection as _graph_projection
from recall.application import reasoning_diagnostics as _reasoning_diagnostics
from recall.application import retrieval as _retrieval
from recall.application import semantic_graph_cache as _semantic_graph_cache
from recall.application.graph_projection import (
    _authorized_graph,
    _combined_graph_policy_fingerprint,
)
from recall.application.reasoning_common import _reasoning_generation
from recall.application.reasoning_diagnostics import (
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
from recall.application.semantic_graph_cache import (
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
from recall._env import runtime_environment, tenant_retrieval_environment
from recall.source_conditioning import source_conditioning_shadow_policy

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


@dataclass(frozen=True)
class _ShadowSettings:
    """What one primary retrieval read from its tenant's environment for the two shadows."""

    values: Mapping[str, str]
    #: One policy for the reused payload and its duplicate, or the reuse audit compares two
    #: policies and reports a false mismatch.
    source_policy: str
    benchmark_pin: bool
    source_requested: bool
    source_sampled: bool
    source_configuration_error: bool
    atomic_mode: str
    atomic_sampled: bool
    atomic_configuration_error: bool


def _captured_query_vector(executed: _retrieval._Retrieval, subject: str) -> list[float]:
    query_vector = executed.query_vector
    if query_vector is None:
        raise RuntimeError(f"{subject} did not capture a query vector")
    return query_vector


@dataclass(frozen=True, eq=False)
class _ReasoningQueryProviders:
    """The provider ports of one reasoning query, bound to its store, scope and generation.

    `bound` holds the request these ports serve, set once `_execute_reasoning_query` has built
    it: the graph first transform and the query vector capture write to that request, while the
    retriever writes to the request it is called with.
    """

    store: PgVectorStore
    embedder: Embedder
    query: str
    source: str | None
    k: int
    calibration: Calibration | None
    policy: TrustPolicy | None
    security_policy: SourceSecurityPolicy | None
    access_context: AccessContext | None
    graph_expansion: str
    generation: GenerationSelection
    retrieval_cache: dict[str, TrustedResult] = field(default_factory=dict)
    retrieval_context: dict[str, list[float] | None] = field(default_factory=dict)
    graph_first_expansion: dict[str, SemanticGraphExpansionResult] = field(default_factory=dict)
    graph_first_error: dict[str, Exception] = field(default_factory=dict)
    bound: dict[str, ReasoningRequest] = field(default_factory=dict)

    @property
    def request(self) -> ReasoningRequest:
        return self.bound["request"]

    def capture_retrieval_query_vector(self, vector: list[float]) -> None:
        self.retrieval_context["query_vector"] = vector
        self.request._context.query_vector = vector

    def graph_first_transform(self, raw: RetrievalResult) -> RetrievalResult:
        request = self.request
        provisional = _provisional_graph_seed_result(raw, self.store, request)
        try:
            expansion = _expand_semantic_graph(
                self.store,
                request,
                provisional,
                self.calibration,
                self.embedder,
                security_policy=self.security_policy,
                access_context=self.access_context,
                defer_trust_evaluation=True,
                excluded_chunk_ids=frozenset(hit.chunk.id for hit in raw.hits),
                source=self.source,
            )
            candidates = expansion.scored_candidates
            if self.source is not None:
                # The semantic graph spans the whole store, so a source scoped request keeps
                # only neighbours inside that source, matched the way the search scope matches.
                candidates = tuple(
                    candidate
                    for candidate in candidates
                    if candidate.chunk.metadata.get("file") == self.source
                    or candidate.chunk.source == self.source
                )
                expansion = replace(expansion, scored_candidates=candidates)
            # The calibration read and the margin read are graph steps too: a failure in either
            # must reach the provider boundary like a failed expansion, not end the query.
            active_calibration = _resolve_graph_calibration(self.store, request, self.calibration)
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
            self.graph_first_error["error"] = exc
            # The same context cut every success path applies, without the graph's tail margin,
            # whose own read may be what raised.
            return replace(raw, hits=raw.hits[:GRAPH_FIRST_CONTEXT_K])
        # Published only once every graph step succeeded, so the provider never serves an
        # expansion whose context was never assembled.
        self.graph_first_expansion["result"] = expansion
        return context

    def retrieve(self, request: ReasoningRequest) -> TrustedResult:
        if "result" not in self.retrieval_cache:
            performance = request._context.performance
            settings = self._shadow_settings(performance)
            capture_source_trace = (
                performance is not None
                and settings.source_requested
                and not settings.source_configuration_error
                and settings.source_sampled
                and self.security_policy is None
                and self.access_context is None
            )
            capture_atomic_trace = (
                performance is not None
                and settings.atomic_mode == "shadow"
                and not settings.atomic_configuration_error
                and settings.atomic_sampled
                and self.source is None
                and self.security_policy is None
                and self.access_context is None
            )
            executed = self._baseline_retrieval(
                performance, capture_source_trace or capture_atomic_trace
            )
            if performance is not None and _retrieval_leg_benchmark_audit_enabled():
                self._retrieval_leg_benchmark_audit(performance, executed)
            if performance is not None and _document_expansion_benchmark_audit_enabled():
                self._document_expansion_benchmark_audit(performance, executed)
            if performance is not None and _source_admission_benchmark_audit_enabled():
                self._source_admission_benchmark_audit(performance, executed)
            if performance is not None and settings.source_requested:
                self._source_conditioning_shadow(performance, executed, settings)
            if performance is not None and settings.atomic_mode == "shadow":
                self._atomic_rescue_shadow(performance, executed, settings)
            result = executed.result
            self.retrieval_cache["result"] = replace(
                result,
                tenant_id=result.tenant_id or self.store.tenant,
                generation_id=result.generation_id or self.generation.generation_id,
            )
            self.retrieval_context["query_vector"] = getattr(executed, "query_vector", None)
        request._context.query_vector = self.retrieval_context.get("query_vector")
        return self.retrieval_cache["result"]

    def _shadow_settings(self, performance: PerformanceTrace | None) -> _ShadowSettings:
        shadow_values: Mapping[str, str] = (
            tenant_retrieval_environment(runtime_environment(), getattr(self.store, "tenant", None))
            if performance is not None
            else {}
        )
        shadow_policy = source_conditioning_shadow_policy(shadow_values)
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
                shadow_sampled = _source_conditioning_shadow_sampled(self.query, shadow_values)
            except SourceConditioningArtifactError:
                shadow_configuration_error = True
        atomic_mode = atomic_rescue_mode(shadow_values)
        atomic_sampled = False
        atomic_configuration_error = False
        if performance is not None and atomic_mode == "shadow":
            try:
                atomic_sampled = _atomic_rescue_shadow_sampled(self.query, shadow_values)
            except AtomicRescueArtifactError:
                atomic_configuration_error = True
        return _ShadowSettings(
            values=shadow_values,
            source_policy=shadow_policy,
            benchmark_pin=benchmark_pin,
            source_requested=shadow_requested,
            source_sampled=shadow_sampled,
            source_configuration_error=shadow_configuration_error,
            atomic_mode=atomic_mode,
            atomic_sampled=atomic_sampled,
            atomic_configuration_error=atomic_configuration_error,
        )

    def _baseline_retrieval(
        self, performance: PerformanceTrace | None, capture_shadow_trace: bool
    ) -> _retrieval._Retrieval:
        graph_first = self.graph_expansion == "one_hop"
        baseline_span: AbstractContextManager[Any] = (
            performance.span("baseline_retrieval_ms") if performance is not None else nullcontext()
        )
        with baseline_span:
            return _retrieval._retrieve_trusted(
                self.store,
                self.embedder,
                self.query,
                self.source,
                self.k,
                self.calibration,
                self.policy,
                security_policy=self.security_policy,
                access_context=self.access_context,
                pool_k=GRAPH_FIRST_RETRIEVAL_K if graph_first else None,
                pre_trust_transform=self.graph_first_transform if graph_first else None,
                query_vector_callback=(
                    self.capture_retrieval_query_vector if graph_first else None
                ),
                capture_candidate_trace=capture_shadow_trace,
            )

    def _refuse_benchmark_audit_under_security(self, audit: str) -> None:
        if self.security_policy is not None or self.access_context is not None:
            raise ValueError(f"{audit} is unavailable with source security policy")

    def _retrieval_leg_benchmark_audit(
        self, performance: PerformanceTrace, executed: _retrieval._Retrieval
    ) -> None:
        self._refuse_benchmark_audit_under_security("retrieval leg benchmark audit")
        query_vector = _captured_query_vector(executed, "retrieval leg benchmark audit")
        with performance.span("retrieval_leg_benchmark_audit_ms"):
            leg_audit = _reasoning_diagnostics._retrieval_leg_benchmark_audit_payload(
                self.store,
                self.query,
                query_vector,
                self.source,
            )
        performance.set("retrieval_leg_benchmark_audit", leg_audit)

    def _document_expansion_benchmark_audit(
        self, performance: PerformanceTrace, executed: _retrieval._Retrieval
    ) -> None:
        self._refuse_benchmark_audit_under_security("document expansion benchmark audit")
        query_vector = _captured_query_vector(executed, "document expansion benchmark audit")
        with performance.span("document_expansion_benchmark_audit_ms"):
            document_audit = _reasoning_diagnostics._document_expansion_benchmark_audit_payload(
                self.store,
                self.embedder,
                self.query,
                query_vector,
                self.source,
                self.k,
                self.calibration,
                self.policy,
                executed.profile,
            )
        performance.set("document_expansion_benchmark_audit", document_audit)

    def _source_admission_benchmark_audit(
        self, performance: PerformanceTrace, executed: _retrieval._Retrieval
    ) -> None:
        self._refuse_benchmark_audit_under_security("source admission benchmark audit")
        query_vector = _captured_query_vector(executed, "source admission benchmark audit")
        with performance.span("source_admission_benchmark_audit_ms"):
            source_admission_audit = (
                _reasoning_diagnostics._source_admission_benchmark_audit_payload(
                    self.store,
                    self.embedder,
                    self.query,
                    query_vector,
                    self.source,
                    self.calibration,
                    self.policy,
                    executed.profile,
                )
            )
        performance.set("source_admission_benchmark_audit", source_admission_audit)

    def _source_conditioning_shadow(
        self,
        performance: PerformanceTrace,
        executed: _retrieval._Retrieval,
        settings: _ShadowSettings,
    ) -> None:
        if settings.source_configuration_error:
            performance.set(
                "source_conditioning_shadow",
                {"status": "error", "error_code": "configuration_error"},
            )
            METRICS.increment(
                "recall_source_conditioning_shadow_total",
                status="configuration_error",
            )
        elif not settings.source_sampled:
            performance.set("source_conditioning_shadow", {"status": "not_sampled"})
            METRICS.increment("recall_source_conditioning_shadow_total", status="not_sampled")
        elif self.security_policy is not None or self.access_context is not None:
            performance.set(
                "source_conditioning_shadow",
                {"status": "skipped", "reason_code": "source_security"},
            )
            METRICS.increment(
                "recall_source_conditioning_shadow_total",
                status="security_skipped",
            )
        else:
            self._sampled_source_conditioning_shadow(performance, executed, settings)

    def _sampled_source_conditioning_shadow(
        self,
        performance: PerformanceTrace,
        executed: _retrieval._Retrieval,
        settings: _ShadowSettings,
    ) -> None:
        shadow_started = time.perf_counter()
        trace_trust_ms = 0.0
        shadow_payload: dict[str, object] | None = None
        artifact_path = settings.values.get("RECALL_SOURCE_CONDITIONING_ARTIFACT", "").strip()
        try:
            if executed.candidate_trace is None:
                raise RuntimeError("sampled shadow has no candidate trace")
            trace_trusted = executed.candidate_trace[1]
            trace_trust_ms = float(
                trace_trusted.diagnostics.stage_ms.get("source_conditioning_trace_trust", 0.0)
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
                embedder=self.embedder,
                profile=executed.profile,
                policy=settings.source_policy,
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
            self._record_source_conditioning_shadow(
                performance, executed, settings, artifact_path, shadow_payload, reuse_ms
            )

    def _record_source_conditioning_shadow(
        self,
        performance: PerformanceTrace,
        executed: _retrieval._Retrieval,
        settings: _ShadowSettings,
        artifact_path: str,
        shadow_payload: dict[str, object],
        reuse_ms: float,
    ) -> None:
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
            self._source_conditioning_trace_reuse_audit(
                performance, executed, settings, artifact_path, shadow_payload, reuse_ms
            )

    def _source_conditioning_trace_reuse_audit(
        self,
        performance: PerformanceTrace,
        executed: _retrieval._Retrieval,
        settings: _ShadowSettings,
        artifact_path: str,
        shadow_payload: dict[str, object],
        reuse_ms: float,
    ) -> None:
        duplicate_started = time.perf_counter()
        try:
            query_vector = _captured_query_vector(executed, "reuse benchmark")
            duplicate_legs = _reasoning_diagnostics._retrieval_leg_benchmark_audit_payload(
                self.store, self.query, query_vector, self.source
            )
            duplicate_pool = _reasoning_diagnostics._source_admission_benchmark_audit_payload(
                self.store,
                self.embedder,
                self.query,
                query_vector,
                self.source,
                self.calibration,
                self.policy,
                executed.profile,
            )
            duplicate_payload = _source_conditioning_shadow_payload(
                artifact_path=artifact_path,
                leg_audit=duplicate_legs,
                pool_audit=duplicate_pool,
                baseline=executed.result,
                embedder=self.embedder,
                profile=executed.profile,
                policy=settings.source_policy,
            )
        except Exception:  # BROAD-CATCH: fail-open
            _log.exception("source conditioning reuse benchmark audit failed")
            performance.set(
                "source_conditioning_trace_reuse_audit",
                {"status": "error"},
            )
        else:
            duplicate_ms = (time.perf_counter() - duplicate_started) * 1000.0
            performance.set_span("source_conditioning_duplicate_audit_ms", duplicate_ms)
            performance.set(
                "source_conditioning_trace_reuse_audit",
                {
                    "status": "ok",
                    "selected_hash_parity": (
                        shadow_payload["selected_chunk_hashes"]
                        == duplicate_payload["selected_chunk_hashes"]
                    ),
                    "reused_selected_chunk_hashes": shadow_payload["selected_chunk_hashes"],
                    "duplicate_selected_chunk_hashes": duplicate_payload[
                        "selected_chunk_hashes"
                    ],
                    "reuse_ms": round(reuse_ms, 3),
                    "duplicate_ms": round(duplicate_ms, 3),
                },
            )

    def _atomic_rescue_shadow(
        self,
        performance: PerformanceTrace,
        executed: _retrieval._Retrieval,
        settings: _ShadowSettings,
    ) -> None:
        atomic_started = time.perf_counter()
        atomic_payload, benchmark_result = self._atomic_rescue_shadow_outcome(executed, settings)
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

    def _atomic_rescue_shadow_outcome(
        self, executed: _retrieval._Retrieval, settings: _ShadowSettings
    ) -> tuple[dict[str, object], TrustedResult | None]:
        """The shadow's payload, and the result copied before it ran when the benchmark pins."""
        if settings.atomic_configuration_error:
            return {"status": "error", "error_code": "configuration_error"}, None
        if not settings.atomic_sampled:
            return {"status": "not_sampled"}, None
        if self.source is not None:
            return {"status": "skipped", "reason_code": "source_scope"}, None
        if self.security_policy is not None or self.access_context is not None:
            return {"status": "skipped", "reason_code": "security_scope"}, None
        benchmark_pin = settings.benchmark_pin
        benchmark_result = copy.deepcopy(executed.result) if benchmark_pin else None
        artifact_path = settings.values.get("RECALL_ATOMIC_RESCUE_ARTIFACT", "").strip()
        atomic_payload: dict[str, object]
        try:
            if not artifact_path:
                raise AtomicRescueArtifactError("atomic rescue shadow artifact path is required")
            if executed.query_vector is None:
                raise AtomicRescueSelectionError("atomic rescue shadow has no query vector")
            if executed.candidate_trace is None:
                raise AtomicRescueSelectionError("atomic rescue shadow has no candidate trace")
            atomic_payload = _atomic_rescue_shadow_payload(
                artifact_path=artifact_path,
                query=self.query,
                query_vector=executed.query_vector,
                candidate_trace=executed.candidate_trace,
                baseline=executed.result,
                embedder=self.embedder,
                expected_path=(
                    settings.values.get("RECALL_BENCHMARK_ATOMIC_RESCUE_EXPECTED", "").strip()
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
        return atomic_payload, benchmark_result

    def graph_provider(
        self, request: ReasoningRequest, retrieval: TrustedResult
    ) -> ReasoningGraphProjection:
        if self.source is not None:
            graph = _retrieval_graph(retrieval, include_text=True)
        else:
            graph = _graph_projection._store_graph(
                self.store,
                include_text=True,
                policy_fingerprint=_combined_graph_policy_fingerprint(
                    security_policy=self.security_policy,
                    graph_policy_fingerprint=(
                        _graph_precision_policy_fingerprint()
                        if self.graph_expansion == "one_hop"
                        else None
                    ),
                ),
                security_policy=self.security_policy,
                access_context=self.access_context,
            )
        return _authorized_graph(self.store, graph, self.security_policy, self.access_context)

    def proposal_provider(
        self,
        request: ReasoningRequest,
        graph: ReasoningGraphProjection,
        retrieval: TrustedResult,
    ) -> Sequence[InferenceProposal] | ProposalProtocolReport:
        del retrieval
        if self.source is not None:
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
            or _proposal_policy_scope(self.security_policy, self.access_context),
        )

    def graph_expansion_provider(
        self, request: ReasoningRequest, retrieval: TrustedResult
    ) -> SemanticGraphExpansionResult:
        error = self.graph_first_error.get("error")
        if error is not None:
            raise error
        prepared = self.graph_first_expansion.get("result")
        if prepared is not None:
            return replace(prepared, retrieval=retrieval)
        return _expand_semantic_graph(
            self.store,
            request,
            retrieval,
            self.calibration,
            self.embedder,
            security_policy=self.security_policy,
            access_context=self.access_context,
        )

    def expansion_retriever(
        self,
        request: ReasoningRequestLike,
        proposal: ExpansionProposal,
        initial: TrustedResult,
    ) -> TrustedResult:
        del request, initial
        expanded: TrustedResult = _retrieval._retrieve_trusted(
            self.store,
            self.embedder,
            proposal.query,
            self.source,
            self.k,
            self.calibration,
            self.policy,
            security_policy=self.security_policy,
            access_context=self.access_context,
        ).result
        return replace(
            expanded,
            tenant_id=expanded.tenant_id or self.store.tenant,
            generation_id=expanded.generation_id or self.generation.generation_id,
        )


def _execute_reasoning_query(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    *,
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
    answer_profile: AnswerProfile = "dated",
) -> ReasoningResponse:
    """Execute one generation bound reasoning request inside the store snapshot."""
    generation = _reasoning_generation(store)
    providers = _ReasoningQueryProviders(
        store=store,
        embedder=embedder,
        query=query,
        source=source,
        k=k,
        calibration=calibration,
        policy=policy,
        security_policy=security_policy,
        access_context=access_context,
        graph_expansion=graph_expansion,
        generation=generation,
    )
    resolved_expansion, expansion_withheld = (
        select_expansion_provider(
            may_egress=caller_may_egress(os.environ, security_policy, access_context)
        )
        if expand_retrieval
        else (None, False)
    )
    expansion_provider = caller_provider(resolved_expansion, security_policy, access_context)
    allowed_answer = caller_provider(answer_provider, security_policy, access_context)
    request = ReasoningRequest(
        query=query,
        tenant_id=store.tenant,
        generation=generation,
        providers=ReasoningProviderPorts(
            retriever=providers.retrieve,
            graph_provider=providers.graph_provider,
            proposal_provider=providers.proposal_provider,
            expansion_provider=expansion_provider,
            expansion_retriever=providers.expansion_retriever,
            graph_expansion_provider=providers.graph_expansion_provider,
            answer_provider=allowed_answer,
            answer_withheld=answer_provider is not None and allowed_answer is None,
            expansion_withheld=expansion_withheld
            or (resolved_expansion is not None and expansion_provider is None),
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
    providers.bound["request"] = request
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
