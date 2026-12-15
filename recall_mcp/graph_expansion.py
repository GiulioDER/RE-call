"""Orchestrate graph admission, candidate loading, authorization, and trust evaluation.

Candidate scoring and evidence allocation are implemented in ``recall_mcp.graph_ranking``.
"""

from __future__ import annotations

import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import chain
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from recall.compiled_graph.mentions import admit_llm_mentions, label_hits
from recall.calibration import Calibration
from recall.reasoning import ReasoningRequest, SemanticGraphExpansionResult
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.embeddings import Embedder
from recall.store import PgVectorStore
from recall.store import EdgeCandidates
from recall.frontmatter import validity_bounds
from recall.observability import PerformanceTrace, performance_trace_scope
from recall.supersession import SupersessionGraph, store_supersession_graph
from recall.trust import is_trusted
from recall.types import Chunk, RetrievalResult, ScoredChunk, TrustedHit, TrustedResult

from recall_mcp.graph_ranking import (
    GRAPH_RERANK_WEIGHTS as GRAPH_RERANK_WEIGHTS,
    GRAPH_RERANK_CORROBORATION_CAP as GRAPH_RERANK_CORROBORATION_CAP,
    GRAPH_FILL_SLOT_COUNT as GRAPH_FILL_SLOT_COUNT,
    GRAPH_FIRST_SEED_K as GRAPH_FIRST_SEED_K,
    GRAPH_FIRST_CONTEXT_K as GRAPH_FIRST_CONTEXT_K,
    GraphCandidate as GraphCandidate,
    ScoredGraphCandidates as ScoredGraphCandidates,
    calibrated_graph_relevance as calibrated_graph_relevance,
    relation_claim as relation_claim,
    graph_corroboration as graph_corroboration,
    graph_candidate_rerank_score as graph_candidate_rerank_score,
    merge_graph_hits as merge_graph_hits,
    assemble_graph_first_context as assemble_graph_first_context,
    _score_candidates as _score_candidates,
)


@dataclass(frozen=True)
class GraphExpansionDependencies:
    """Service-owned operations required by the graph expansion orchestration.

    The orchestration is deliberately kept independent from ``recall_mcp.service``. The service
    builds this object at call time, which preserves monkeypatchable compatibility seams and keeps
    database, cache, policy, and observability ownership in the service layer.
    """

    cached_semantic_graph: Callable[..., Any]
    scoped_semantic_graph: Callable[..., Any]
    combined_graph_policy_fingerprint: Callable[..., Any]
    generation_scope: Callable[..., Any]
    graph_precision_feature_flags: Callable[..., Any]
    graph_precision_policy_fingerprint: Callable[..., Any]
    graph_precision_settings: Callable[..., Any]
    graph_tail_replacement_margin: Callable[..., Any]
    resolve_graph_calibration: Callable[
        [PgVectorStore, ReasoningRequest, Calibration | None],
        tuple[Calibration | None, tuple[str | None, str | None]],
    ]
    semantic_graph_indexes: Callable[..., Any]
    controlled_semantic_graph: Callable[..., Any]
    store_graph: Callable[..., Any]
    validate_security_context: Callable[..., Any]
    embed_query: Callable[..., Any]
    evaluate: Callable[..., Any]
    resolve_query_entities: Callable[..., Any]
    metrics: Any
    graph_directional_relations: frozenset[str]
    graph_diagnostic_only_relations: frozenset[str]
    max_graph_rescoring_candidates: int
    relation_kinds: frozenset[str]


def temporal_bounds(
    valid_from: object, valid_until: object
) -> tuple[datetime | None, datetime | None]:
    """A chunk's validity bounds, read by the trust gate's own reader (`validity_bounds`), so a
    neighbour is kept or rejected on exactly the window the trust pass would verdict. Raises
    ValueError on a value it refuses, including an empty window.
    """
    return validity_bounds({"valid_from": valid_from, "valid_until": valid_until})


def _chunk_is_superseded(
    chunk: Chunk, graph: SupersessionGraph, as_of: datetime, known_as_of: datetime | None
) -> bool:
    """Whether the trust pass will verdict this chunk `superseded`: keyed by its file (by its
    source where two roots hold that file) and under the window rule, exactly as `evaluate`."""
    file_value = chunk.metadata.get("file") or chunk.source
    if not isinstance(file_value, str) or not file_value:
        return False
    key = graph.key(file_value, chunk.source)
    if key in graph.unresolved:
        return False
    return graph.successor(key, now=as_of, known_as_of=known_as_of) is not None


@dataclass
class ExpansionStats:
    """Mutable counters shared by graph admission phases and final result emission."""

    rejections: dict[str, int] = field(default_factory=dict)
    refusals: dict[str, int] = field(default_factory=dict)
    relation_seed_activations: dict[str, int] = field(default_factory=dict)
    relation_candidates_accepted: dict[str, int] = field(default_factory=dict)
    relation_new_trusted_evidence: dict[str, int] = field(default_factory=dict)
    semantic_diagnostic_count: int = 0

    def reject(self, reason: str, count: int = 1) -> None:
        if count > 0:
            self.rejections[reason] = self.rejections.get(reason, 0) + count

    def refuse(self, reason: str) -> None:
        self.refusals[reason] = self.refusals.get(reason, 0) + 1


def _finish_expansion(
    *,
    started: float,
    stats: ExpansionStats,
    performance: Any,
    metrics: Any,
    policy_fingerprint: str,
    result: TrustedResult,
    readiness: str,
    entities: int = 0,
    relations: int = 0,
    candidates: int = 0,
    gate_reason: str | None = None,
    scored_candidates: Sequence[ScoredChunk] = (),
) -> SemanticGraphExpansionResult:
    """Record expansion telemetry and construct the stable expansion result."""
    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    if performance is not None:
        performance.set("graph_readiness", readiness)
        performance.add("candidate_count", candidates)
    rejection_items = tuple(sorted(stats.rejections.items()))
    relation_rejections = {
        reason
        for reason, _count in rejection_items
        if reason.startswith("relation_") or reason in {"ambiguous_entity", "entity_budget", "hub_entity"}
    }
    candidate_rejections = sum(
        count for reason, count in rejection_items
        if reason not in relation_rejections and reason != "no_eligible_relation"
    )
    refusal_items = tuple(sorted(stats.refusals.items()))
    metrics.increment("recall_graph_query_total")
    metrics.increment("recall_graph_expansion_total")
    metrics.increment("recall_graph_candidates_total", value=candidates)
    metrics.increment(
        "recall_graph_rejected_candidates_total",
        value=candidate_rejections,
    )
    metrics.increment(
        "recall_graph_diagnostics_total", value=stats.semantic_diagnostic_count
    )
    metrics.increment("recall_graph_policy_total", policy=policy_fingerprint[:16])
    if gate_reason is not None:
        metrics.increment("recall_graph_gate_refused_total", reason=gate_reason)
    for refusal_reason, count in refusal_items:
        metrics.increment(
            "recall_graph_expansion_refused_total", value=count, reason=refusal_reason
        )
    for rejection_reason, count in rejection_items:
        if rejection_reason == "no_eligible_relation":
            continue
        metric = (
            "recall_graph_relations_rejected_total"
            if rejection_reason in relation_rejections
            else "recall_graph_candidates_rejected_total"
        )
        metrics.increment(metric, value=count, reason=rejection_reason)
    metrics.observe("recall_graph_latency_ms", latency_ms)
    return SemanticGraphExpansionResult(
        retrieval=result,
        readiness=readiness,
        entities_inspected=entities,
        relations_inspected=relations,
        candidates_discovered=candidates,
        candidates_rejected=candidate_rejections,
        relation_seed_activations=dict(stats.relation_seed_activations),
        relation_candidates_accepted=dict(stats.relation_candidates_accepted),
        relation_new_trusted_evidence=dict(stats.relation_new_trusted_evidence),
        diagnostics_encountered=stats.semantic_diagnostic_count,
        latency_ms=latency_ms,
        admission_rejections=rejection_items,
        expansion_refusals=refusal_items,
        gate_reason=gate_reason,
        policy_fingerprint=policy_fingerprint,
        scored_candidates=tuple(scored_candidates),
    )


@dataclass(frozen=True, slots=True)
class _RelationGroups:
    """Traverse shared relation groups afresh without copying their contents."""

    groups: Sequence[Sequence[Any]]

    def __iter__(self) -> Iterator[Any]:
        return chain.from_iterable(self.groups)


@dataclass(frozen=True)
class RelationAdmission:
    """Relation-derived candidate state before text is fetched."""

    candidate_relations_by_chunk: Mapping[str, Iterable[Any]]
    supersession: Mapping[str, str]
    unresolved: frozenset[str]
    edge_candidates: EdgeCandidates
    relation_count: int
    graph: SupersessionGraph = field(default_factory=SupersessionGraph)
    #: Candidates that no relation reaches through an authored mention, only through an LLM one.
    llm_only_chunk_ids: frozenset[str] = frozenset()


def _relation_rejection(
    relation: Any,
    *,
    as_of: datetime,
    ambiguous_entities: Any,
    seed_entities: set[str],
    trusted_seed_ids: set[str],
    use_directional: bool,
    graph_directional_relations: frozenset[str],
    graph_diagnostic_only_relations: frozenset[str],
) -> str | None:
    """The first rule that refuses `relation` as a graph edge, or None when every rule admits it."""
    if relation.status != "authored":
        return "relation_non_authored"
    if relation.effective_at is not None and relation.effective_at > as_of:
        return "relation_not_yet_effective"
    if relation.valid_from is not None and as_of < relation.valid_from:
        return "relation_not_yet_valid"
    if relation.valid_until is not None and as_of > relation.valid_until:
        return "relation_expired"
    if relation.subject_id in ambiguous_entities or relation.object_id in ambiguous_entities:
        return "ambiguous_entity"
    if use_directional and relation.relation in graph_diagnostic_only_relations:
        return "relation_type"
    if use_directional and relation.relation not in graph_directional_relations:
        return "relation_type"
    if relation.relation == "supersedes" and relation.subject_id not in seed_entities:
        return "relation_direction"
    if not set(relation.evidence_chunk_ids).intersection(trusted_seed_ids):
        return "relation_evidence_not_trusted"
    return None


def _relation_seed_entity(
    relation: Any, seed_entities: set[str], use_directional: bool
) -> tuple[str | None, str | None]:
    """The seed entity a relation activates from, or the reason it is not seeded."""
    if use_directional:
        if relation.subject_id not in seed_entities:
            if relation.object_id in seed_entities:
                return None, "relation_direction"
            return None, "relation_not_seeded"
        return relation.subject_id, None
    if relation.subject_id not in seed_entities and relation.object_id not in seed_entities:
        return None, "relation_not_seeded"
    return (
        relation.subject_id if relation.subject_id in seed_entities else relation.object_id
    ), None


def _admit_relations(
    *,
    store: PgVectorStore,
    semantic: Any,
    indexes: Any,
    authored_indexes: Any,
    seed_entities: set[str],
    resolved_query_entities: set[str],
    trusted_seed_ids: set[str],
    as_of: datetime,
    entity_budget: int,
    use_directional: bool,
    graph_directional_relations: frozenset[str],
    graph_diagnostic_only_relations: frozenset[str],
    use_hub_suppression: bool,
    hub_threshold: int,
    stats: ExpansionStats,
) -> RelationAdmission:
    """Admit authored relation neighbors while applying graph safety and budget rules.

    ``indexes`` may hold LLM-compiled mentions (``recall.compiled_graph.mentions``) on top of the
    authored ones in ``authored_indexes``. They only add the chunks a neighbor reaches: hub counts
    are authored, and a chunk an authored mention reaches keeps only its authored relations, so an
    authored candidate looks exactly as it does without them.
    """
    relations_by_neighbor: dict[str, list[Any]] = {}
    relation_count = 0
    graph = store_supersession_graph(store)

    ambiguous_entities = indexes.ambiguous_entities
    chunks_by_entity = indexes.chunks_by_entity
    authored_chunks_by_entity = authored_indexes.chunks_by_entity
    relation_indexes = sorted(
        {
            relation_index
            for entity_id in seed_entities
            for relation_index in indexes.relation_indexes_by_entity.get(entity_id, ())
        }
    )
    for relation_index in relation_indexes:
        relation = semantic.relations[relation_index]
        rejection = _relation_rejection(
            relation,
            as_of=as_of,
            ambiguous_entities=ambiguous_entities,
            seed_entities=seed_entities,
            trusted_seed_ids=trusted_seed_ids,
            use_directional=use_directional,
            graph_directional_relations=graph_directional_relations,
            graph_diagnostic_only_relations=graph_diagnostic_only_relations,
        )
        if rejection is not None:
            stats.reject(rejection)
            continue
        seed_entity_for_relation, rejection = _relation_seed_entity(
            relation, seed_entities, use_directional
        )
        if rejection is not None:
            stats.reject(rejection)
            continue
        if (
            use_hub_suppression
            and seed_entity_for_relation is not None
            and len(authored_chunks_by_entity.get(seed_entity_for_relation, set())) > hub_threshold
            and seed_entity_for_relation not in resolved_query_entities
        ):
            stats.reject("hub_entity")
            continue
        relation_count += 1
        stats.relation_seed_activations[relation.relation] += 1
        neighbor = (
            relation.object_id if relation.subject_id in seed_entities else relation.subject_id
        )
        if neighbor not in relations_by_neighbor and len(relations_by_neighbor) >= entity_budget:
            stats.reject("entity_budget")
            continue
        relations_by_neighbor.setdefault(neighbor, []).append(relation)

    candidate_relations_by_chunk: dict[str, list[list[Any]]] = {}
    llm_relations_by_chunk: dict[str, list[list[Any]]] = {}
    for neighbor, relations in relations_by_neighbor.items():
        authored_chunks = authored_chunks_by_entity.get(neighbor, frozenset())
        for chunk_id in chunks_by_entity.get(neighbor, frozenset()):
            if chunk_id not in trusted_seed_ids:
                reached = candidate_relations_by_chunk if chunk_id in authored_chunks else llm_relations_by_chunk
                reached.setdefault(chunk_id, []).append(relations)

    llm_only = frozenset(llm_relations_by_chunk) - frozenset(candidate_relations_by_chunk)
    for chunk_id in llm_only:
        candidate_relations_by_chunk[chunk_id] = llm_relations_by_chunk[chunk_id]
    return RelationAdmission(
        candidate_relations_by_chunk={
            chunk_id: _RelationGroups(groups)
            for chunk_id, groups in candidate_relations_by_chunk.items()
        },
        supersession=dict(graph.edges),
        unresolved=graph.unresolved,
        edge_candidates=graph.candidates,
        relation_count=relation_count,
        graph=graph,
        llm_only_chunk_ids=llm_only,
    )


@dataclass(frozen=True)
class CandidateMaterialization:
    """Bounded graph candidates and their authorized text payload."""

    candidates_by_chunk: Mapping[str, GraphCandidate]
    chunks_by_id: Mapping[str, Chunk]
    candidate_count: int
    metadata_only: bool = False


def _assemble_trusted_expansion(
    *,
    retrieval: TrustedResult,
    request: ReasoningRequest,
    scored_candidates: ScoredGraphCandidates,
    candidates_by_chunk: Mapping[str, GraphCandidate],
    supersession: Mapping[str, str] | SupersessionGraph,
    active_calibration: Calibration | None,
    as_of: datetime,
    unresolved: frozenset[str],
    generation_binding: Mapping[str, str],
    performance: Any,
    evaluate: Callable[..., TrustedResult],
    merge_graph_hits: Callable[..., list[TrustedHit]],
    tail_replacement_margin: float | None,
    stats: ExpansionStats,
) -> TrustedResult:
    """Run the one trust pass and merge accepted graph evidence into the retrieval result."""
    scored = list(scored_candidates.scored)
    candidate_result = RetrievalResult(
        query=retrieval.query,
        hits=scored,
        gap_warning=False,
        staleness=retrieval.staleness,
        diagnostics=retrieval.diagnostics,
    )
    if performance is None:
        evaluated = evaluate(
            candidate_result,
            supersession,
            active_calibration,
            as_of,
            unresolved,
            known_as_of=request.known_as_of,
            calibration_id=retrieval.calibration_id,
            calibration_status=retrieval.calibration_status,
            generation_binding=generation_binding,
            query_set_digest=retrieval.query_set_digest,
        )
    else:
        with performance.span("trust_reevaluation_ms"):
            evaluated = evaluate(
                candidate_result,
                supersession,
                active_calibration,
                as_of,
                unresolved,
                known_as_of=request.known_as_of,
                calibration_id=retrieval.calibration_id,
                calibration_status=retrieval.calibration_status,
                generation_binding=generation_binding,
                query_set_digest=retrieval.query_set_digest,
            )
        performance.add("trust_reevaluated_count", len(scored))
    accepted = [hit for hit in evaluated.hits if is_trusted(hit)]
    accepted_ids = {hit.chunk.id for hit in accepted}
    for chunk_id in accepted_ids:
        accepted_candidate = candidates_by_chunk.get(chunk_id)
        if accepted_candidate is None:
            continue
        for relation_type in accepted_candidate.relation_types:
            stats.relation_new_trusted_evidence[relation_type] += 1
    merged = merge_graph_hits(
        retrieval,
        accepted,
        scored_candidates.candidate_scores,
        active_calibration,
        max_items=request.evidence_policy.max_items,
        tail_replacement_margin=tail_replacement_margin,
    )
    has_trusted_hit = any(is_trusted(hit) for hit in merged)
    expanded = replace(
        retrieval,
        hits=merged,
        abstained=not has_trusted_hit,
        reason="" if has_trusted_hit else evaluated.reason,
    )
    stats.reject("trust", len(scored) - len(accepted_ids))
    return expanded


def _fetch_candidate_chunks(
    *,
    store: PgVectorStore,
    request: ReasoningRequest,
    candidate_ids: Sequence[str],
    performance: Any,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
    stats: ExpansionStats,
    generation_scope: Callable[..., Any],
) -> dict[str, Chunk]:
    """Fetch a bounded batch and authorize its stored chunks against the source policy."""
    batch_loader = getattr(store, "chunks_by_ids", None)
    fetch_scope: AbstractContextManager[Any] = (
        performance.span("candidate_fetch_ms") if performance is not None else nullcontext()
    )
    # Under a source policy the batch holds chunks the caller may not see, and the response
    # carries this request's trace. The store counts result bytes into the active trace, so
    # the fetch runs under a throwaway one: the client must not learn the size of what it
    # was denied.
    db_trace_scope: AbstractContextManager[Any] = (
        performance_trace_scope(PerformanceTrace())
        if security_policy is not None
        else nullcontext()
    )
    with fetch_scope, db_trace_scope:
        if callable(batch_loader):
            with generation_scope(store, request.generation.generation_id):
                fetched = batch_loader(tuple(candidate_ids))
            if isinstance(fetched, Mapping):
                chunks_by_id = {
                    str(chunk_id): chunk
                    for chunk_id, chunk in fetched.items()
                    if isinstance(chunk, Chunk)
                }
            else:
                chunks_by_id = {
                    chunk.id: chunk for chunk in fetched if isinstance(chunk, Chunk)
                }
        else:
            iterator = getattr(store, "iter_chunks", None)
            candidate_id_set = set(candidate_ids)
            chunks_by_id = (
                {
                    chunk.id: chunk
                    for chunk in iterator()
                    if isinstance(chunk, Chunk) and chunk.id in candidate_id_set
                }
                if callable(iterator)
                else {}
            )
    if security_policy is not None:
        assert access_context is not None
        authorized_chunks: dict[str, Chunk] = {}
        for chunk_id in candidate_ids:
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                stats.reject("missing_chunk")
                continue
            if not security_policy.allows_stored_chunk(chunk, access_context):
                # Counted as missing, so neither the reason label nor the byte counters say
                # that the policy refused it. That a neighbour went missing is still visible.
                stats.reject("missing_chunk")
                continue
            authorized_chunks[chunk_id] = chunk
        chunks_by_id = authorized_chunks
    else:
        for chunk_id in candidate_ids:
            if chunk_id not in chunks_by_id:
                stats.reject("missing_chunk")
    if performance is not None:
        performance.add("candidate_fetched_count", len(chunks_by_id))
        performance.add(
            "candidate_payload_bytes",
            sum(
                len(chunk.text.encode("utf-8")) + len(chunk.source.encode("utf-8"))
                for chunk in chunks_by_id.values()
            ),
        )
    return chunks_by_id


def _retain_loaded_candidates(
    *,
    request: ReasoningRequest,
    candidates_by_chunk: dict[str, GraphCandidate],
    chunks_by_id: Mapping[str, Chunk],
    candidate_relations_by_chunk: Mapping[str, Iterable[Any]],
    indexes: Any,
    seed_entities: set[str],
    trusted_seed_ids: set[str],
    as_of: datetime,
    supersession: Mapping[str, str],
    edge_candidates: EdgeCandidates,
    candidate_budget: int,
    stats: ExpansionStats,
    graph: SupersessionGraph | None = None,
) -> CandidateMaterialization:
    """Recheck loaded metadata, then build structural state for admitted chunks."""
    if graph is None:
        graph = SupersessionGraph.from_parts(supersession, candidates=edge_candidates)
    retained_chunks = dict(chunks_by_id)
    for chunk_id in tuple(candidates_by_chunk):
        chunk = retained_chunks.get(chunk_id)
        if chunk is None:
            del candidates_by_chunk[chunk_id]
            continue
        window = indexes.validity_by_chunk.get(chunk_id)
        if window is None or window == (None, None):
            try:
                window = temporal_bounds(
                    chunk.metadata.get("valid_from"), chunk.metadata.get("valid_until")
                )
            except (TypeError, ValueError):
                stats.reject("invalid_temporal_metadata")
                del candidates_by_chunk[chunk_id]
                continue
        valid_from, valid_until = window
        if valid_from is not None and as_of < valid_from:
            stats.reject("temporal_not_yet_valid")
            del candidates_by_chunk[chunk_id]
            continue
        if valid_until is not None and as_of > valid_until:
            stats.reject("temporal_expired")
            del candidates_by_chunk[chunk_id]
            continue
        # By the chunk's FILE, as the trust pass keys it. This looked up `supersedes_key(file)`,
        # a stem, in a map keyed on root-relative paths, so it never fired.
        if _chunk_is_superseded(chunk, graph, as_of, request.known_as_of):
            stats.reject("superseded")
            del candidates_by_chunk[chunk_id]

    admitted_candidates: dict[str, GraphCandidate] = {}
    for chunk_id in sorted(candidates_by_chunk):
        if len(admitted_candidates) >= candidate_budget:
            stats.reject("budget")
            continue
        candidate = GraphCandidate()
        for relation in candidate_relations_by_chunk[chunk_id]:
            neighbor = (
                relation.object_id
                if relation.subject_id in seed_entities
                else relation.subject_id
            )
            candidate.neighbor_ids.add(neighbor)
            candidate.claim_keys.add(relation_claim(relation))
            candidate.trusted_seed_chunk_ids.update(
                set(relation.evidence_chunk_ids).intersection(trusted_seed_ids)
            )
            candidate.relation_evidence_chunk_ids.update(relation.evidence_chunk_ids)
            candidate.relation_types.add(relation.relation)
            candidate.best_confidence = max(candidate.best_confidence, relation.confidence)
            candidate.neighbor_chunk_count = max(
                candidate.neighbor_chunk_count,
                len(indexes.chunks_by_entity.get(neighbor, ())),
            )
        admitted_candidates[chunk_id] = candidate
    return CandidateMaterialization(
        admitted_candidates,
        retained_chunks,
        len(admitted_candidates),
    )


def _load_candidate_metadata(
    store: PgVectorStore,
    request: ReasoningRequest,
    reader: Callable[..., Any],
    candidate_ids: Sequence[str],
    generation_scope: Callable[..., Any],
) -> Mapping[str, Chunk]:
    with generation_scope(store, request.generation.generation_id):
        fetched = reader(tuple(candidate_ids))
    if isinstance(fetched, Mapping):
        if all(isinstance(chunk_id, str) and isinstance(chunk, Chunk) for chunk_id, chunk in fetched.items()):
            return fetched
        return {str(chunk_id): chunk for chunk_id, chunk in fetched.items() if isinstance(chunk, Chunk)}
    return {chunk.id: chunk for chunk in fetched if isinstance(chunk, Chunk)}


def _materialize_candidates(
    *,
    store: PgVectorStore,
    request: ReasoningRequest,
    candidate_relations_by_chunk: Mapping[str, Iterable[Any]],
    indexes: Any,
    seed_entities: set[str],
    trusted_seed_ids: set[str],
    as_of: datetime,
    supersession: Mapping[str, str],
    edge_candidates: EdgeCandidates,
    candidate_budget: int,
    defer_trust_evaluation: bool,
    max_graph_rescoring_candidates: int,
    performance: Any,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
    stats: ExpansionStats,
    generation_scope: Callable[..., Any],
    excluded_chunk_ids: frozenset[str],
    graph: SupersessionGraph | None = None,
    source: str | None = None,
    llm_only_chunk_ids: frozenset[str] = frozenset(),
    tail_replacement_margin: float | None = None,
) -> CandidateMaterialization:
    """Filter graph metadata, fetch only bounded text, authorize it, and build candidate state."""
    if defer_trust_evaluation:
        fetch_budget = min(candidate_budget, max_graph_rescoring_candidates)
    else:
        fill_slots = request.evidence_policy.max_items - len(trusted_seed_ids)
        if fill_slots == 0 and tail_replacement_margin is not None:
            fill_slots = max_graph_rescoring_candidates
        fetch_budget = min(candidate_budget, max(0, fill_slots))
    if fetch_budget == 0:
        return CandidateMaterialization({}, {}, 0)

    if graph is None:
        graph = SupersessionGraph.from_parts(supersession, candidates=edge_candidates)
    available_ids = set(candidate_relations_by_chunk) - excluded_chunk_ids
    superseded_ids, in_scope_ids, prefetched_metadata = _prefilter_candidate_metadata(
        store=store,
        request=request,
        available_ids=available_ids,
        as_of=as_of,
        security_policy=security_policy,
        generation_scope=generation_scope,
        graph=graph,
        source=source,
    )
    candidate_ids = _eligible_candidate_ids(
        available_ids=available_ids,
        indexes=indexes,
        as_of=as_of,
        stats=stats,
        superseded_ids=superseded_ids,
        in_scope_ids=in_scope_ids,
        llm_only_chunk_ids=llm_only_chunk_ids,
    )

    if len(candidate_ids) > fetch_budget:
        stats.reject("budget", len(candidate_ids) - fetch_budget)
        candidate_ids = candidate_ids[:fetch_budget]
    if not candidate_ids:
        return CandidateMaterialization({}, {}, 0)

    candidates_by_chunk: dict[str, GraphCandidate] = {
        chunk_id: GraphCandidate() for chunk_id in candidate_ids
    }
    chunks_by_id, metadata_only = _load_candidates(
        store=store,
        request=request,
        candidate_ids=candidate_ids,
        defer_trust_evaluation=defer_trust_evaluation,
        performance=performance,
        security_policy=security_policy,
        access_context=access_context,
        stats=stats,
        generation_scope=generation_scope,
        prefetched_metadata=prefetched_metadata,
    )

    retained = _retain_loaded_candidates(
        request=request,
        candidates_by_chunk=candidates_by_chunk,
        chunks_by_id=chunks_by_id,
        candidate_relations_by_chunk=candidate_relations_by_chunk,
        indexes=indexes,
        seed_entities=seed_entities,
        trusted_seed_ids=trusted_seed_ids,
        as_of=as_of,
        supersession=supersession,
        edge_candidates=edge_candidates,
        candidate_budget=candidate_budget,
        stats=stats,
        graph=graph,
    )
    if not metadata_only:
        return retained
    return replace(retained, metadata_only=True)


def _prefilter_candidate_metadata(
    *,
    store: PgVectorStore,
    request: ReasoningRequest,
    available_ids: set[str],
    as_of: datetime,
    security_policy: SourceSecurityPolicy | None,
    generation_scope: Callable[..., Any],
    graph: SupersessionGraph,
    source: str | None,
) -> tuple[set[str], set[str] | None, Mapping[str, Chunk] | None]:
    """Return superseded and in-scope candidate IDs and any metadata already read.

    The second value is None when no source scopes the request, so every neighbour is in scope.
    """
    # Superseded neighbours are dropped BEFORE the budget, so they cannot take candidate, fetch
    # and context slots. The persisted graph names a chunk by id only, so its file comes from one
    # text-free metadata read, and only when the corpus has an edge at all.
    superseded_ids: set[str] = set()
    # A source scoped request keeps only neighbours inside that source, matched the way the
    # search scope matches it. The graph spans the whole store, so the filter runs here, before
    # the budget, or neighbours from other files could take every slot.
    in_scope_ids: set[str] | None = None
    metadata_reader = getattr(store, "chunk_metadata_by_ids", None)
    prefetched_metadata: Mapping[str, Chunk] | None = None
    if (
        (graph.edges or source is not None)
        and callable(metadata_reader)
        and available_ids
    ):
        # Under a source policy this read covers neighbours the caller may be denied, so the
        # store's byte counting goes to a throwaway trace, as in `_fetch_candidate_chunks`.
        db_trace_scope: AbstractContextManager[Any] = (
            performance_trace_scope(PerformanceTrace())
            if security_policy is not None
            else nullcontext()
        )
        with db_trace_scope:
            prefetched_metadata = _load_candidate_metadata(
                store, request, metadata_reader, sorted(available_ids), generation_scope,
            )
        if source is not None:
            in_scope_ids = set()
        for chunk in prefetched_metadata.values():
            if in_scope_ids is not None and (
                chunk.metadata.get("file") == source or chunk.source == source
            ):
                in_scope_ids.add(chunk.id)
            if graph.edges and _chunk_is_superseded(chunk, graph, as_of, request.known_as_of):
                superseded_ids.add(chunk.id)
    return superseded_ids, in_scope_ids, prefetched_metadata


def _eligible_candidate_ids(
    *,
    available_ids: set[str],
    indexes: Any,
    as_of: datetime,
    stats: ExpansionStats,
    superseded_ids: set[str],
    in_scope_ids: set[str] | None,
    llm_only_chunk_ids: frozenset[str],
) -> list[str]:
    """The in scope candidates valid at `as_of` and not superseded, authored ones first."""
    candidate_ids: list[str] = []
    # Authored candidates first, so the budget below cuts LLM-only ones before any authored one.
    for chunk_id in sorted(available_ids, key=lambda c: (c in llm_only_chunk_ids, c)):
        if in_scope_ids is not None and chunk_id not in in_scope_ids:
            continue
        window = indexes.validity_by_chunk.get(chunk_id)
        if window is not None and window != (None, None):
            valid_from, valid_until = window
            if valid_from is not None and as_of < valid_from:
                stats.reject("temporal_not_yet_valid")
                continue
            if valid_until is not None and as_of > valid_until:
                stats.reject("temporal_expired")
                continue
        if chunk_id in superseded_ids:
            stats.reject("superseded")
            continue
        candidate_ids.append(chunk_id)
    return candidate_ids


def _load_candidates(
    *,
    store: PgVectorStore,
    request: ReasoningRequest,
    candidate_ids: list[str],
    defer_trust_evaluation: bool,
    performance: Any,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
    stats: ExpansionStats,
    generation_scope: Callable[..., Any],
    prefetched_metadata: Mapping[str, Chunk] | None,
) -> tuple[Mapping[str, Chunk], bool]:
    """The candidates' chunks, and whether they are metadata only (text deferred to scoring)."""
    metadata_loader = getattr(store, "chunk_metadata_by_ids", None)
    batch_loader = getattr(store, "chunks_by_ids", None)
    metadata_only = (
        defer_trust_evaluation
        and security_policy is None
        and callable(metadata_loader)
        and callable(batch_loader)
    )
    if metadata_only:
        assert callable(metadata_loader)
        if prefetched_metadata is None:
            chunks_by_id = _load_candidate_metadata(
                store, request, metadata_loader, candidate_ids, generation_scope,
            )
        else:
            chunks_by_id = {
                cid: prefetched_metadata[cid] for cid in candidate_ids if cid in prefetched_metadata
            }
        for chunk_id in candidate_ids:
            if chunk_id not in chunks_by_id:
                stats.reject("missing_chunk")
    else:
        chunks_by_id = _fetch_candidate_chunks(
            store=store,
            request=request,
            candidate_ids=candidate_ids,
            performance=performance,
            security_policy=security_policy,
            access_context=access_context,
            stats=stats,
            generation_scope=generation_scope,
        )
    return chunks_by_id, bool(metadata_only)


@dataclass
class _ExpansionRun:
    """One expansion's precision policy, counters and telemetry, shared by its steps."""

    started: float
    stats: ExpansionStats
    performance: Any
    metrics: Any
    policy_fingerprint: str
    relation_control: str
    relation_control_seed: int
    hub_threshold: int
    use_directional: bool
    use_corroboration: bool
    use_hub_suppression: bool
    use_calibrated_rerank: bool
    use_selective_gate: bool
    tail_replacement_margin: float | None
    #: Chunks reached only through an LLM-compiled mention (`recall.compiled_graph.mentions`);
    #: set once admission has run, and labelled on every hit `finish` returns.
    llm_labels: frozenset[str] = frozenset()

    def finish(
        self,
        *,
        result: TrustedResult,
        readiness: str,
        entities: int = 0,
        relations: int = 0,
        candidates: int = 0,
        gate_reason: str | None = None,
        scored_candidates: Sequence[ScoredChunk] = (),
    ) -> SemanticGraphExpansionResult:
        if self.llm_labels:
            result = replace(result, hits=label_hits(result.hits, self.llm_labels))
            scored_candidates = label_hits(scored_candidates, self.llm_labels)
        return _finish_expansion(
            started=self.started,
            stats=self.stats,
            performance=self.performance,
            metrics=self.metrics,
            policy_fingerprint=self.policy_fingerprint,
            result=result,
            readiness=readiness,
            entities=entities,
            relations=relations,
            candidates=candidates,
            gate_reason=gate_reason,
            scored_candidates=scored_candidates,
        )

    def refuse(
        self,
        result: TrustedResult,
        reason: str,
        *,
        readiness: str = "GRAPH_NOT_READY",
        gate_reason: str | None = None,
    ) -> SemanticGraphExpansionResult:
        """Refuse the whole expansion, returning the retrieval it was given unchanged."""
        self.stats.refuse(reason)
        return self.finish(result=result, readiness=readiness, gate_reason=gate_reason or reason)


@dataclass(frozen=True)
class _SeededGraph:
    """The graph a query expands over, and the entities its trusted seeds and query activate."""

    semantic: Any
    indexes: Any
    authored_indexes: Any
    as_of: datetime
    seed_entities: set[str]
    resolved_query_entities: set[str]


def _span(performance: Any, name: str) -> AbstractContextManager[Any]:
    return performance.span(name) if performance is not None else nullcontext()


def _start_expansion(
    store: PgVectorStore,
    request: ReasoningRequest,
    dependencies: GraphExpansionDependencies,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> _ExpansionRun:
    """Read the precision policy, fingerprint it with the security policy, and validate access."""
    started = time.perf_counter()
    variant, relation_control, relation_control_seed, hub_threshold, cosine_margin = (
        dependencies.graph_precision_settings()
    )
    (
        use_directional,
        use_corroboration,
        use_hub_suppression,
        use_calibrated_rerank,
        use_selective_gate,
    ) = dependencies.graph_precision_feature_flags(variant)
    policy_fingerprint = dependencies.combined_graph_policy_fingerprint(
        security_policy=security_policy,
        graph_policy_fingerprint=dependencies.graph_precision_policy_fingerprint(
            (variant, relation_control, relation_control_seed, hub_threshold, cosine_margin)
        ),
    )
    assert policy_fingerprint is not None
    dependencies.validate_security_context(store, security_policy, access_context)
    relation_kinds = dependencies.relation_kinds
    return _ExpansionRun(
        started=started,
        stats=ExpansionStats(
            relation_seed_activations={relation: 0 for relation in relation_kinds},
            relation_candidates_accepted={relation: 0 for relation in relation_kinds},
            relation_new_trusted_evidence={relation: 0 for relation in relation_kinds},
        ),
        performance=request._context.performance,
        metrics=dependencies.metrics,
        policy_fingerprint=policy_fingerprint,
        relation_control=relation_control,
        relation_control_seed=relation_control_seed,
        hub_threshold=hub_threshold,
        use_directional=use_directional,
        use_corroboration=use_corroboration,
        use_hub_suppression=use_hub_suppression,
        use_calibrated_rerank=use_calibrated_rerank,
        use_selective_gate=use_selective_gate,
        tail_replacement_margin=dependencies.graph_tail_replacement_margin(),
    )


def _read_graph_readiness(store: PgVectorStore, performance: Any) -> Any:
    readiness_reader = getattr(store, "graph_readiness", None)
    with _span(performance, "graph_readiness_check_ms"):
        return readiness_reader() if callable(readiness_reader) else None


def _selective_gate_holds(
    run: _ExpansionRun,
    retrieval: TrustedResult,
    trusted_seed_ids: set[str],
    defer_trust_evaluation: bool,
) -> bool:
    """Whether direct retrieval is confident enough that the graph adds nothing worth its cost."""
    return (
        not defer_trust_evaluation
        and run.use_selective_gate
        and len(trusted_seed_ids) >= 2
        and not retrieval.gap_warning
    )


def _load_semantic_graph(
    store: PgVectorStore,
    request: ReasoningRequest,
    readiness: Any,
    run: _ExpansionRun,
    dependencies: GraphExpansionDependencies,
) -> Any:
    # The persisted semantic graph is already the query side's graph metadata. Projecting the
    # store here would stream every chunk, including its text, before this path knows which
    # bounded candidates it needs.
    with _span(run.performance, "projection_load_ms"):
        if request.generation.generation_id:
            return dependencies.cached_semantic_graph(
                store,
                request.generation.generation_id,
                readiness,
                run.policy_fingerprint,
            )
        return dependencies.store_graph(
            store,
            include_text=False,
            policy_fingerprint=run.policy_fingerprint,
        ).semantic_graph


def _lineage_refusal(
    semantic: Any, request: ReasoningRequest, retrieval: TrustedResult
) -> str | None:
    """The reason a loaded graph may not serve this request, or None when it may."""
    if semantic is None:
        return "graph_not_ready"
    if semantic.tenant_id != request.tenant_id:
        return "tenant_mismatch"
    if (
        retrieval.generation_id
        and semantic.generation_id
        and retrieval.generation_id != semantic.generation_id
    ):
        return "generation_mismatch"
    if (
        request.generation.pipeline_fingerprint
        and semantic.pipeline_fingerprint != request.generation.pipeline_fingerprint
    ):
        return "pipeline_mismatch"
    if (
        request.generation.corpus_fingerprint
        and semantic.corpus_fingerprint != request.generation.corpus_fingerprint
    ):
        return "corpus_mismatch"
    return None


def _seed_graph(
    store: PgVectorStore,
    semantic: Any,
    request: ReasoningRequest,
    embedder: Embedder,
    trusted_seed_ids: set[str],
    scoped: bool,
    run: _ExpansionRun,
    dependencies: GraphExpansionDependencies,
) -> _SeededGraph:
    """Apply the relation control and LLM mentions, then resolve the seed entities."""
    run.stats.semantic_diagnostic_count = len(semantic.diagnostics)
    semantic = dependencies.controlled_semantic_graph(
        semantic, run.relation_control, run.relation_control_seed
    )
    from recall_mcp.settings import runtime_environment

    authored = semantic
    authored_indexes = dependencies.semantic_graph_indexes(authored)
    # Seeds, hub counts and the candidate budget's order come from the authored graph alone; the
    # LLM-compiled mentions only add the chunks a neighbor reaches (see `_admit_relations`).
    semantic, _ = admit_llm_mentions(store, semantic, embedder, runtime_environment(), scoped=scoped)
    indexes = dependencies.semantic_graph_indexes(semantic)
    as_of = request.as_of or datetime.now(UTC)
    query_resolution = dependencies.resolve_query_entities(
        authored,
        request.query,
        reference_time=as_of,
    )
    resolved_query_entities = set(query_resolution.entity_ids)
    performance = run.performance
    if performance is not None:
        performance.add("query_entities_resolved", len(resolved_query_entities))
        performance.add("query_dates_resolved", len(query_resolution.dates))
        performance.add("query_clauses", len(query_resolution.clauses))
    seed_entities = {
        entity_id
        for chunk_id in trusted_seed_ids
        for entity_id in authored_indexes.mentions_by_chunk.get(chunk_id, ())
        if entity_id not in indexes.ambiguous_entities
    }
    # Query resolution can activate a graph endpoint that is represented by a unique file or an
    # alias on another chunk. It does not create evidence: relation evidence must still intersect
    # a trusted seed below, and every admitted neighbor still passes ordinary trust evaluation.
    seed_entities.update(resolved_query_entities)
    return _SeededGraph(
        semantic=semantic,
        indexes=indexes,
        authored_indexes=authored_indexes,
        as_of=as_of,
        seed_entities=seed_entities,
        resolved_query_entities=resolved_query_entities,
    )


def _admit_seeded_relations(
    store: PgVectorStore,
    request: ReasoningRequest,
    seeded: _SeededGraph,
    trusted_seed_ids: set[str],
    run: _ExpansionRun,
    dependencies: GraphExpansionDependencies,
) -> RelationAdmission:
    return _admit_relations(
        store=store,
        semantic=seeded.semantic,
        indexes=seeded.indexes,
        authored_indexes=seeded.authored_indexes,
        seed_entities=seeded.seed_entities,
        resolved_query_entities=seeded.resolved_query_entities,
        trusted_seed_ids=trusted_seed_ids,
        as_of=seeded.as_of,
        entity_budget=request.budget.max_graph_entities,
        use_directional=run.use_directional,
        graph_directional_relations=dependencies.graph_directional_relations,
        graph_diagnostic_only_relations=dependencies.graph_diagnostic_only_relations,
        use_hub_suppression=run.use_hub_suppression,
        hub_threshold=run.hub_threshold,
        stats=run.stats,
    )


def _materialize_admitted(
    store: PgVectorStore,
    request: ReasoningRequest,
    seeded: _SeededGraph,
    admission: RelationAdmission,
    trusted_seed_ids: set[str],
    defer_trust_evaluation: bool,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
    excluded_chunk_ids: frozenset[str],
    source: str | None,
    run: _ExpansionRun,
    dependencies: GraphExpansionDependencies,
) -> CandidateMaterialization:
    """Load the admitted candidates within the node budget the trusted seeds leave."""
    return _materialize_candidates(
        store=store,
        request=request,
        candidate_relations_by_chunk=admission.candidate_relations_by_chunk,
        indexes=seeded.authored_indexes,
        seed_entities=seeded.seed_entities,
        trusted_seed_ids=trusted_seed_ids,
        as_of=seeded.as_of,
        supersession=dict(admission.supersession),
        edge_candidates=admission.edge_candidates,
        candidate_budget=max(0, request.budget.max_graph_nodes - len(trusted_seed_ids)),
        defer_trust_evaluation=defer_trust_evaluation,
        max_graph_rescoring_candidates=dependencies.max_graph_rescoring_candidates,
        performance=run.performance,
        security_policy=security_policy,
        access_context=access_context,
        stats=run.stats,
        generation_scope=dependencies.generation_scope,
        excluded_chunk_ids=excluded_chunk_ids,
        graph=admission.graph,
        source=source,
        llm_only_chunk_ids=admission.llm_only_chunk_ids,
        tail_replacement_margin=run.tail_replacement_margin,
    )


def _score_materialized(
    store: PgVectorStore,
    request: ReasoningRequest,
    embedder: Embedder,
    active_calibration: Calibration | None,
    materialized: CandidateMaterialization,
    excluded_chunk_ids: frozenset[str],
    run: _ExpansionRun,
    dependencies: GraphExpansionDependencies,
) -> ScoredGraphCandidates:
    """Score the loaded candidates; a metadata only load then fetches text for the ranked few."""
    scored_candidates = _score_candidates(
        store=store,
        request=request,
        embedder=embedder,
        scorable_ids=tuple(materialized.candidates_by_chunk),
        candidates_by_chunk=dict(materialized.candidates_by_chunk),
        chunks_by_id=dict(materialized.chunks_by_id),
        active_calibration=active_calibration,
        use_calibrated_rerank=run.use_calibrated_rerank,
        use_corroboration=run.use_corroboration,
        performance=run.performance,
        generation_scope=dependencies.generation_scope,
        embed_query=dependencies.embed_query,
        graph_candidate_rerank_score=graph_candidate_rerank_score,
        stats=run.stats,
    )
    if not materialized.metadata_only:
        return scored_candidates
    scored_ids = tuple(
        hit.chunk.id
        for hit in scored_candidates.scored
        if hit.chunk.id not in excluded_chunk_ids
    )[:GRAPH_FIRST_CONTEXT_K]
    text_chunks = _fetch_candidate_chunks(
        store=store,
        request=request,
        candidate_ids=scored_ids,
        performance=run.performance,
        security_policy=None,
        access_context=None,
        stats=run.stats,
        generation_scope=dependencies.generation_scope,
    )
    return ScoredGraphCandidates(
        candidate_scores=scored_candidates.candidate_scores,
        scored=tuple(
            replace(hit, chunk=text_chunks[hit.chunk.id])
            for hit in scored_candidates.scored
            if hit.chunk.id in text_chunks
            and hit.chunk.id not in excluded_chunk_ids
        ),
    )


def _trust_expansion(
    store: PgVectorStore,
    request: ReasoningRequest,
    retrieval: TrustedResult,
    seeded: _SeededGraph,
    admission: RelationAdmission,
    materialized: CandidateMaterialization,
    scored_candidates: ScoredGraphCandidates,
    active_calibration: Calibration | None,
    run: _ExpansionRun,
    dependencies: GraphExpansionDependencies,
) -> TrustedResult:
    """Evaluate the scored neighbours under the retrieval's generation and merge them in."""
    semantic = seeded.semantic
    generation_binding: dict[str, str] = {
        "tenant_id": retrieval.tenant_id or store.tenant,
        "generation_id": retrieval.generation_id or semantic.generation_id or "",
        "pipeline_fingerprint": retrieval.pipeline_fingerprint or semantic.pipeline_fingerprint or "",
        "corpus_fingerprint": retrieval.corpus_fingerprint or semantic.corpus_fingerprint or "",
    }
    return _assemble_trusted_expansion(
        retrieval=retrieval,
        request=request,
        scored_candidates=scored_candidates,
        candidates_by_chunk=dict(materialized.candidates_by_chunk),
        supersession=admission.graph,
        active_calibration=active_calibration,
        as_of=seeded.as_of,
        unresolved=admission.unresolved,
        generation_binding=generation_binding,
        performance=run.performance,
        evaluate=dependencies.evaluate,
        merge_graph_hits=merge_graph_hits,
        tail_replacement_margin=run.tail_replacement_margin,
        stats=run.stats,
    )


def expand_semantic_graph(
    store: PgVectorStore,
    request: ReasoningRequest,
    retrieval: TrustedResult,
    calibration: Calibration | None,
    embedder: Embedder,
    dependencies: GraphExpansionDependencies,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    defer_trust_evaluation: bool = False,
    excluded_chunk_ids: frozenset[str] = frozenset(),
    source: str | None = None,
) -> SemanticGraphExpansionResult:
    """Expand seeds through one precise persisted semantic hop.

    The normal path keeps its historical trusted seed and direct first fill behavior. The graph
    first path uses ``defer_trust_evaluation`` to return scored graph candidates to the retrieval
    boundary, where the direct prefix and final context are assembled before one trust pass.
    """
    run = _start_expansion(store, request, dependencies, security_policy, access_context)
    readiness = _read_graph_readiness(store, run.performance)
    if readiness is not None and not readiness.ready:
        return run.refuse(retrieval, "graph_not_ready")
    trusted_seed_ids = {hit.chunk.id for hit in retrieval.hits if is_trusted(hit)}
    if not trusted_seed_ids:
        return run.refuse(retrieval, "no_trusted_seed", readiness="ready")
    if _selective_gate_holds(run, retrieval, trusted_seed_ids, defer_trust_evaluation):
        return run.refuse(
            retrieval, "selective_gate", readiness="ready", gate_reason="graph_gate_not_met"
        )

    semantic = _load_semantic_graph(store, request, readiness, run, dependencies)
    lineage_refusal = _lineage_refusal(semantic, request, retrieval)
    if lineage_refusal is not None:
        return run.refuse(retrieval, lineage_refusal)
    if security_policy is not None:
        assert access_context is not None
        semantic = dependencies.scoped_semantic_graph(store, semantic, security_policy, access_context)
        if semantic is None:
            return run.refuse(retrieval, "scoped_graph_unavailable")

    seeded = _seed_graph(
        store, semantic, request, embedder, trusted_seed_ids, security_policy is not None, run,
        dependencies,
    )
    admission = _admit_seeded_relations(store, request, seeded, trusted_seed_ids, run, dependencies)
    # A chunk retrieval already returned was not reached through the graph, whatever its relations.
    run.llm_labels = admission.llm_only_chunk_ids - {hit.chunk.id for hit in retrieval.hits}
    materialized = _materialize_admitted(
        store, request, seeded, admission, trusted_seed_ids, defer_trust_evaluation,
        security_policy, access_context, excluded_chunk_ids, source, run, dependencies,
    )
    entities = len(seeded.seed_entities)
    relations = admission.relation_count
    if not materialized.candidates_by_chunk:
        run.stats.reject("no_eligible_relation")
        return run.finish(
            result=retrieval, readiness="ready", entities=entities, relations=relations,
            candidates=0, gate_reason="graph_gate_not_met",
        )
    candidates = materialized.candidate_count

    active_calibration, calibration_binding = dependencies.resolve_graph_calibration(
        store, request, calibration,
    )
    if not defer_trust_evaluation and calibration_binding != (
        retrieval.calibration_id, retrieval.query_set_digest,
    ):
        return run.refuse(retrieval, "calibration_binding_mismatch", readiness="ready")
    scored_candidates = _score_materialized(
        store, request, embedder, active_calibration, materialized, excluded_chunk_ids, run,
        dependencies,
    )
    if defer_trust_evaluation:
        return run.finish(
            result=retrieval, readiness="ready", entities=entities, relations=relations,
            candidates=candidates, scored_candidates=scored_candidates.scored,
        )
    expanded = _trust_expansion(
        store, request, retrieval, seeded, admission, materialized, scored_candidates,
        active_calibration, run, dependencies,
    )
    return run.finish(
        result=expanded, readiness="ready", entities=entities, relations=relations,
        candidates=candidates,
    )
