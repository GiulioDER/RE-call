"""Score graph candidates and allocate evidence within the retrieval budget."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isfinite
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from recall.calibration import Calibration
from recall.embeddings import Embedder
from recall.reasoning import ReasoningRequest
from recall.store import PgVectorStore
from recall.trust import is_trusted
from recall.types import Chunk, RetrievalResult, ScoredChunk, TrustedHit, TrustedResult

if TYPE_CHECKING:
    from recall_mcp.graph_expansion import ExpansionStats


GRAPH_RERANK_WEIGHTS = (0.60, 0.20, 0.10, 0.10)
GRAPH_RERANK_CORROBORATION_CAP = 2
GRAPH_FILL_SLOT_COUNT = 5
GRAPH_FIRST_SEED_K = 8
GRAPH_FIRST_CONTEXT_K = 10


@dataclass
class GraphCandidate:
    """Mutable admission state for one graph neighbor chunk."""

    neighbor_ids: set[str] = field(default_factory=set)
    #: One entry per distinct claim (`relation_claim`), which corroboration counts.
    claim_keys: set[str] = field(default_factory=set)
    trusted_seed_chunk_ids: set[str] = field(default_factory=set)
    relation_evidence_chunk_ids: set[str] = field(default_factory=set)
    best_confidence: float = 0.0
    neighbor_chunk_count: int = 0
    relation_types: set[str] = field(default_factory=set)
    path_length: int = 1


def calibrated_graph_relevance(cosine: float, calibration: Calibration | None) -> float:
    """Map a query cosine into the bounded relevance feature used by graph reranking."""
    cosine = float(cosine)
    if calibration is not None:
        return calibration.confidence(cosine)
    if not isfinite(cosine):
        return 0.0
    return max(0.0, min(1.0, (cosine + 1.0) / 2.0))


def relation_claim(relation: Any) -> str:
    """What one relation asserts, independent of which chunk of its document carried it.

    Frontmatter is copied to every chunk of a file, so one authored claim is one relation per
    chunk. Corroboration counts claims, so a long memo cannot support a neighbour by repeating
    itself; the same claim made by two documents still counts twice.
    """
    source = relation.metadata.get("source") if relation.metadata else None
    if not isinstance(source, str):
        return f"id:{relation.id}"
    return "|".join((relation.relation, relation.subject_id, relation.object_id, source))


def graph_corroboration(candidate: GraphCandidate) -> float:
    """Return a bounded signal for distinct seed and relation support."""
    seed_support = min(
        len(candidate.trusted_seed_chunk_ids) / GRAPH_RERANK_CORROBORATION_CAP, 1.0
    )
    relation_support = min(len(candidate.claim_keys) / GRAPH_RERANK_CORROBORATION_CAP, 1.0)
    return (seed_support + relation_support) / 2.0


def graph_candidate_rerank_score(
    candidate: GraphCandidate,
    cosine: float,
    calibration: Calibration | None,
) -> float:
    """Combine calibrated relevance with structural evidence without changing trust inputs."""
    cosine_signal = calibrated_graph_relevance(cosine, calibration)
    relation_signal = max(0.0, min(1.0, float(candidate.best_confidence)))
    path_signal = 1.0 / max(1, int(candidate.path_length))
    corroboration_signal = graph_corroboration(candidate)
    cosine_weight, relation_weight, path_weight, corroboration_weight = GRAPH_RERANK_WEIGHTS
    return (
        cosine_weight * cosine_signal
        + relation_weight * relation_signal
        + path_weight * path_signal
        + corroboration_weight * corroboration_signal
    )


def merge_graph_hits(
    retrieval: TrustedResult,
    accepted: Sequence[TrustedHit],
    candidate_scores: Mapping[str, float],
    calibration: Calibration | None,
    max_items: int = GRAPH_FILL_SLOT_COUNT,
    tail_replacement_margin: float | None = None,
) -> list[TrustedHit]:
    """Keep direct evidence first, with an opt-in calibrated one-item tail replacement."""
    if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
        raise ValueError("max_items must be a positive int")
    if tail_replacement_margin is not None and (
        isinstance(tail_replacement_margin, bool)
        or not isinstance(tail_replacement_margin, (int, float))
        or tail_replacement_margin < 0
        or tail_replacement_margin > 1
    ):
        raise ValueError("tail_replacement_margin must be between 0 and 1")
    if not accepted:
        return list(retrieval.hits)
    existing_ids = {hit.chunk.id for hit in retrieval.hits}
    graph_hits = [hit for hit in accepted if hit.chunk.id not in existing_ids]
    if not graph_hits:
        return list(retrieval.hits)

    direct = [hit for hit in retrieval.hits if is_trusted(hit)]
    fill_slots = max_items - len(direct)
    ranked_graph = sorted(
        enumerate(graph_hits),
        key=lambda item: (-float(candidate_scores[item[1].chunk.id]), item[0], item[1].chunk.id),
    )
    if fill_slots <= 0:
        if tail_replacement_margin is not None and direct:
            direct_tail = direct[max_items - 1] if len(direct) >= max_items else direct[-1]
            tail_signal = calibrated_graph_relevance(direct_tail.cosine, calibration)
            for _order, candidate in ranked_graph:
                candidate_signal = calibrated_graph_relevance(candidate.cosine, calibration)
                if candidate_signal > tail_signal + float(tail_replacement_margin):
                    demoted = [hit for hit in retrieval.hits if not is_trusted(hit)]
                    return direct[: max_items - 1] + [candidate] + demoted
        return list(retrieval.hits)
    graph_fill = [hit for _order, hit in ranked_graph[:fill_slots]]
    demoted = [hit for hit in retrieval.hits if not is_trusted(hit)]
    return direct + graph_fill + demoted


def assemble_graph_first_context(
    retrieval: RetrievalResult,
    graph_candidates: Sequence[ScoredChunk],
    *,
    seed_k: int = GRAPH_FIRST_SEED_K,
    context_k: int = GRAPH_FIRST_CONTEXT_K,
    calibration: Calibration | None = None,
    tail_replacement_margin: float | None = None,
) -> RetrievalResult:
    """Protect the direct prefix, then optionally replace one weak direct tail item."""
    if tail_replacement_margin is not None and (
        isinstance(tail_replacement_margin, bool)
        or not isinstance(tail_replacement_margin, (int, float))
        or tail_replacement_margin < 0
        or tail_replacement_margin > 1
    ):
        raise ValueError("tail_replacement_margin must be between 0 and 1")
    direct_prefix = list(retrieval.hits[:seed_k])
    remaining = max(0, context_k - len(direct_prefix))
    selected_ids = {hit.chunk.id for hit in direct_prefix}
    retrieval_ids = {hit.chunk.id for hit in retrieval.hits}
    graph_fill: list[ScoredChunk] = []
    tail = retrieval.hits[seed_k] if tail_replacement_margin is not None and len(retrieval.hits) > seed_k else None
    if remaining:
        for candidate in graph_candidates:
            if candidate.chunk.id in retrieval_ids or candidate.chunk.id in selected_ids:
                continue
            if tail is not None:
                assert tail_replacement_margin is not None
                candidate_signal = calibrated_graph_relevance(candidate.score, calibration)
                tail_signal = calibrated_graph_relevance(tail.score, calibration)
                if candidate_signal <= tail_signal + float(tail_replacement_margin):
                    continue
                graph_fill.append(candidate)
                selected_ids.add(candidate.chunk.id)
                break
            graph_fill.append(candidate)
            selected_ids.add(candidate.chunk.id)
            if len(graph_fill) >= remaining:
                break
    fallback = [
        hit
        for hit in retrieval.hits[seed_k:]
        if hit.chunk.id not in selected_ids
    ]
    if tail is not None and graph_fill:
        fallback = fallback[1:]
    return replace(
        retrieval,
        hits=(direct_prefix + graph_fill + fallback)[:context_k],
    )


@dataclass(frozen=True)
class ScoredGraphCandidates:
    """Query-scored graph candidates ready for trust evaluation or context assembly."""

    candidate_scores: Mapping[str, float]
    scored: tuple[ScoredChunk, ...]


def _scored_chunks(
    admitted_ids: Sequence[str],
    chunks_by_id: Mapping[str, Chunk],
    query_scores: Mapping[str, float],
    stats: ExpansionStats,
) -> tuple[ScoredChunk, ...]:
    scored: list[ScoredChunk] = []
    for chunk_id in admitted_ids:
        chunk = chunks_by_id.get(chunk_id)
        if chunk is None:
            stats.reject("missing_chunk")
            continue
        scored.append(
            ScoredChunk(
                chunk=chunk,
                # Trust calibration is fitted on query dense cosine. Relation confidence is
                # structural metadata and must never stand in for query relevance here.
                score=query_scores[chunk_id],
            )
        )
    return tuple(scored)


def _score_candidates(
    *,
    store: PgVectorStore,
    request: ReasoningRequest,
    embedder: Embedder,
    scorable_ids: Sequence[str],
    candidates_by_chunk: Mapping[str, GraphCandidate],
    chunks_by_id: Mapping[str, Chunk],
    active_calibration: Calibration | None,
    use_calibrated_rerank: bool,
    use_corroboration: bool,
    performance: Any,
    generation_scope: Callable[..., Any],
    embed_query: Callable[..., list[float]],
    graph_candidate_rerank_score: Callable[..., float],
    stats: ExpansionStats,
) -> ScoredGraphCandidates:
    """Embed and rank the bounded graph candidate set without changing admission semantics."""
    query_vector = request._context.query_vector
    if query_vector is None:
        if performance is None:
            query_vector = embed_query(embedder, request.query)
        else:
            with performance.span("query_embedding_ms"):
                query_vector = embed_query(embedder, request.query)
    elif performance is not None:
        performance.set("query_embedding_reused", True)
    if performance is None:
        with generation_scope(store, request.generation.generation_id):
            query_scores = store.cosines_for(scorable_ids, query_vector)
    else:
        with performance.span("cosine_rescoring_ms"):
            with generation_scope(store, request.generation.generation_id):
                query_scores = store.cosines_for(scorable_ids, query_vector)
        performance.add("candidate_scored_count", len(query_scores))

    candidate_scores: dict[str, float] = {}
    admitted_ids: list[str] = []
    for chunk_id, candidate in candidates_by_chunk.items():
        if chunk_id not in query_scores:
            stats.reject("missing_query_score")
            continue
        cosine = float(query_scores[chunk_id])
        if not isfinite(cosine):
            stats.reject("nonfinite_query_score")
            continue
        candidate_scores[chunk_id] = (
            graph_candidate_rerank_score(
                candidate,
                cosine,
                active_calibration,
            )
            if use_calibrated_rerank
            else cosine
        )
        admitted_ids.append(chunk_id)

    if use_calibrated_rerank:
        admitted_ids.sort(key=lambda chunk_id: (-candidate_scores[chunk_id], chunk_id))
    else:
        admitted_ids.sort(
            key=lambda chunk_id: (
                -float(query_scores[chunk_id]),
                -(
                    len(candidates_by_chunk[chunk_id].trusted_seed_chunk_ids)
                    if use_corroboration
                    else 0
                ),
                -(
                    len(candidates_by_chunk[chunk_id].claim_keys)
                    if use_corroboration
                    else 0
                ),
                -candidates_by_chunk[chunk_id].best_confidence,
                -(
                    candidates_by_chunk[chunk_id].neighbor_chunk_count
                    if not use_corroboration
                    else 0
                ),
                chunk_id,
            )
        )
    for chunk_id in admitted_ids:
        for relation_type in candidates_by_chunk[chunk_id].relation_types:
            stats.relation_candidates_accepted[relation_type] += 1

    return ScoredGraphCandidates(
        candidate_scores=candidate_scores,
        scored=_scored_chunks(admitted_ids, chunks_by_id, query_scores, stats),
    )
