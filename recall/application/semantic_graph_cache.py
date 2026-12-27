"""Semantic graph serving for MCP: graph-first candidates, precision policy, the bounded
semantic graph and proposal caches, and graph expansion.

`recall_mcp.service` re-exports selected names for compatibility. Patch direct imports on this
module. Patch calls through a collaborator module, such as `_graph_projection._store_graph`,
on the module that defines them.
"""

from __future__ import annotations

import hashlib
import random
import threading
import weakref
from collections import OrderedDict
from collections.abc import (
    Mapping,
    Sequence,
)
from contextlib import (
    AbstractContextManager,
    ExitStack,
    nullcontext,
)
from dataclasses import (
    dataclass,
    replace,
)
from datetime import (
    datetime,
)
from typing import (
    Any,
    cast,
)

from recall._env import truthy
from recall.calibration import Calibration
from recall.embeddings import (
    Embedder,
    embed_query,
)
from recall.observability import (
    METRICS,
    PerformanceTrace,
    current_performance_trace,
    performance_trace_scope,
)
from recall.observability import (
    get_logger as _get_logger,
)
from recall.hidden_sources import hidden_from_reader
from recall.query_entity_resolution import resolve_query_entities
from recall.reasoning import (
    ReasoningRequest,
    SemanticGraphExpansionResult,
)
from recall.reasoning_graph import (
    ReasoningGraphProjection,
    build_reasoning_graph,
)
from recall.reasoning_planner import _reset_planner_index_cache
from recall.reasoning_proposals import InferenceProposal, deterministic_inference_proposals
from recall.security_policy import (
    AccessContext,
    SourceSecurityPolicy,
    refuse_foreign_context as _validate_security_context,
)
from recall.index_graph import (
    RELATION_KINDS,
    SemanticGraphProjection,
    build_semantic_graph,
    without_hidden_sources,
)
from recall.store import PgVectorStore
from recall.trust import evaluate
from recall.types import (
    Chunk,
    Provenance,
    RetrievalResult,
    ScoredChunk,
    TrustedHit,
    TrustedResult,
    Validity,
)
from recall.application import (
    graph_expansion as _graph_expansion,
)
from recall.application import (
    graph_projection as _graph_projection,
)
from recall._env import runtime_environment
from recall.application.graph_projection import (
    _authorization_scope,
    _combined_graph_policy_fingerprint,
)

_log = _get_logger("mcp.service")



# Cosine reranking may inspect a bounded oversample of structural candidates so a lower-confidence
# relation can still win on query relevance without turning graph expansion into an unbounded query.
MAX_GRAPH_RESCORING_CANDIDATES = 512

# Graph first intentionally follows the successful LoCoMo context shape. The retrieval pool is
# wider than the final context, eight direct items are protected, and graph candidates can fill
# the remaining two slots after all bounded candidates have been rescored.
GRAPH_FIRST_RETRIEVAL_K = 20
# Defined once, in graph_expansion, which ranks and cuts with them; this module hashes them into
# the policy fingerprint and re-exports them for the engine.
GRAPH_FIRST_SEED_K = _graph_expansion.GRAPH_FIRST_SEED_K
GRAPH_FIRST_CONTEXT_K = _graph_expansion.GRAPH_FIRST_CONTEXT_K

# v3 (2026-11-06, BUG-006): corroboration counts distinct claims, not one relation per chunk.
GRAPH_PRECISION_POLICY_VERSION = "semantic_graph_precision_v3"
GRAPH_DIRECTIONAL_RELATIONS = frozenset(
    {"supports", "references", "depends_on", "caused", "supersedes"}
)
GRAPH_DIAGNOSTIC_ONLY_RELATIONS = frozenset({"contradicts", "same_entity"})
GRAPH_HUB_DEGREE_THRESHOLD = 32
GRAPH_HUB_DEGREE_THRESHOLDS = frozenset({16, 32, 64})
GRAPH_RELATION_CONTROL_SEED = 20260825
# Kept as a compatibility setting for old diagnostic runners. It no longer rejects candidates.
GRAPH_COSINE_MARGIN = 0.10
GRAPH_COSINE_MARGINS = frozenset({0.05, 0.10, 0.15, 0.20})
GRAPH_RERANK_WEIGHTS = _graph_expansion.GRAPH_RERANK_WEIGHTS
GRAPH_RERANK_CORROBORATION_CAP = _graph_expansion.GRAPH_RERANK_CORROBORATION_CAP
GRAPH_FILL_POLICY = "direct_first_fill_missing"
GRAPH_FILL_SLOT_COUNT = _graph_expansion.GRAPH_FILL_SLOT_COUNT
GRAPH_TAIL_REPLACEMENT_MARGIN = 0.05
GRAPH_TAIL_REPLACEMENT_MARGINS = frozenset({0.05, 0.10, 0.15, 0.20})
GRAPH_PRECISION_VARIANTS = frozenset(
    {
        "baseline",
        "directional",
        "corroboration",
        "hub",
        "cosine",
        "selective",
        "combined",
        "combined_no_selective",
    }
)
GRAPH_RELATION_CONTROLS = frozenset({"none", "shuffled", "removed"})


class _SemanticGraphFlight:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: SemanticGraphProjection | None = None
        self.error: BaseException | None = None


_GRAPH_PROJECTION_LOCK = threading.Lock()


@dataclass(frozen=True)
class _SemanticGraphIndexes:
    """Immutable adjacency indexes derived from one persisted graph generation."""

    mentions_by_chunk: Mapping[str, frozenset[str]]
    chunks_by_entity: Mapping[str, frozenset[str]]
    relation_indexes_by_entity: Mapping[str, frozenset[int]]
    ambiguous_entities: frozenset[str]
    validity_by_chunk: Mapping[str, tuple[datetime | None, datetime | None]]


_GraphCandidate = _graph_expansion.GraphCandidate


def _resolve_graph_calibration(
    store: PgVectorStore,
    request: ReasoningRequest,
    calibration: Calibration | None,
) -> Calibration | None:
    """Resolve the generation calibration used by graph selection when none was supplied."""
    runtime, _ = _resolve_graph_calibration_binding(store, request, calibration)
    return runtime


def _resolve_graph_calibration_binding(
    store: PgVectorStore,
    request: ReasoningRequest,
    calibration: Calibration | None,
) -> tuple[Calibration | None, tuple[str | None, str | None]]:
    """Read the runtime calibration together with the identity of the artifact that supplied it."""
    if calibration is not None:
        return calibration, (None, None)
    resolver = getattr(store, "resolve_calibration", None)
    if not callable(resolver):
        return None, (None, None)
    with _generation_scope(store, request.generation.generation_id):
        resolution = resolver()
    artifact = getattr(resolution, "artifact", None)
    if artifact is None:
        return None, (None, None)
    return artifact.runtime, (artifact.calibration_id, artifact.query_set_digest)


def _graph_candidate_rerank_score(
    candidate: _GraphCandidate,
    cosine: float,
    calibration: Calibration | None,
) -> float:
    return _graph_expansion.graph_candidate_rerank_score(candidate, cosine, calibration)


def _merge_graph_hits(
    retrieval: TrustedResult,
    accepted: Sequence[TrustedHit],
    candidate_scores: Mapping[str, float],
    calibration: Calibration | None,
    max_items: int = GRAPH_FILL_SLOT_COUNT,
    tail_replacement_margin: float | None = None,
) -> list[TrustedHit]:
    return _graph_expansion.merge_graph_hits(
        retrieval,
        accepted,
        candidate_scores,
        calibration,
        max_items=max_items,
        tail_replacement_margin=tail_replacement_margin,
    )


def _assemble_graph_first_context(
    retrieval: RetrievalResult,
    graph_candidates: Sequence[ScoredChunk],
    *,
    seed_k: int = GRAPH_FIRST_SEED_K,
    context_k: int = GRAPH_FIRST_CONTEXT_K,
    calibration: Calibration | None = None,
    tail_replacement_margin: float | None = None,
) -> RetrievalResult:
    return _graph_expansion.assemble_graph_first_context(
        retrieval,
        graph_candidates,
        seed_k=seed_k,
        context_k=context_k,
        calibration=calibration,
        tail_replacement_margin=tail_replacement_margin,
    )


def _provisional_graph_seed_result(
    retrieval: RetrievalResult,
    store: PgVectorStore,
    request: ReasoningRequest,
) -> TrustedResult:
    """Adapt raw top seeds to the graph provider's seed interface without claiming trust."""
    seeds: list[TrustedHit] = []
    for scored in retrieval.hits[:GRAPH_FIRST_SEED_K]:
        metadata = scored.chunk.metadata
        ord_value = metadata.get("ord")
        seeds.append(
            TrustedHit(
                chunk=scored.chunk,
                cosine=float(scored.score),
                confidence=0.0,
                verdict="ok",
                provenance=Provenance(
                    source=scored.chunk.source,
                    file=(
                        str(metadata["file"])
                        if metadata.get("file") is not None
                        else scored.chunk.source
                    ),
                    ord=ord_value if isinstance(ord_value, int) else None,
                    indexed_at=scored.indexed_at,
                    first_indexed_at=scored.first_indexed_at,
                ),
                validity=Validity(None, None, None),
            )
        )
    return TrustedResult(
        query=retrieval.query,
        hits=seeds,
        abstained=not seeds,
        reason="" if seeds else "no supporting retrieval",
        gap_warning=retrieval.gap_warning,
        staleness=retrieval.staleness,
        diagnostics=retrieval.diagnostics,
        tenant_id=getattr(store, "tenant", None),
        generation_id=request.generation.generation_id or getattr(store, "generation_id", None),
        pipeline_fingerprint=request.generation.pipeline_fingerprint,
        corpus_fingerprint=request.generation.corpus_fingerprint,
    )


#: Keyed on the projection's identity, not its relations: hashing a tuple of every relation cost
#: O(R) per request. The weak reference confirms the identity, because an id is only unique while
#: its object lives. The relation controls replace relations under the same graph_id, and each
#: replaced projection is a new object, so it never reads another projection's indexes.
_SEMANTIC_GRAPH_INDEXES: OrderedDict[
    tuple[str, str, str, int],
    tuple[weakref.ref[SemanticGraphProjection], _SemanticGraphIndexes],
] = OrderedDict()
_SEMANTIC_GRAPH_INDEX_CACHE_MAX = 4
_SEMANTIC_GRAPH_CACHE: OrderedDict[
    tuple[str, str, str | None, str | None, str | None, frozenset[str]], SemanticGraphProjection | None
] = OrderedDict()
_SEMANTIC_GRAPH_INFLIGHT: dict[
    tuple[str, str, str | None, str | None, str | None, frozenset[str]], _SemanticGraphFlight
] = {}
_SEMANTIC_GRAPH_CACHE_MAX = 4


class _ProposalFlight:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: tuple[InferenceProposal, ...] | None = None
        self.error: BaseException | None = None


_DETERMINISTIC_PROPOSAL_CACHE: OrderedDict[
    tuple[str, str, str, str, str], tuple[InferenceProposal, ...]
] = OrderedDict()
_DETERMINISTIC_PROPOSAL_INFLIGHT: dict[tuple[str, str, str, str, str], _ProposalFlight] = {}
_DETERMINISTIC_PROPOSAL_CACHE_LOCK = threading.Lock()
_DETERMINISTIC_PROPOSAL_CACHE_MAX = 16


def _reset_graph_projection_cache() -> None:
    _graph_projection._reset_graph_projection_cache()
    with _GRAPH_PROJECTION_LOCK:
        _SEMANTIC_GRAPH_INDEXES.clear()
        _CONTROLLED_GRAPHS.clear()
        _SEMANTIC_GRAPH_CACHE.clear()
        _SEMANTIC_GRAPH_INFLIGHT.clear()
        _SCOPED_SEMANTIC_GRAPHS.clear()
        _SCOPED_SEMANTIC_FLIGHTS.clear()
    with _DETERMINISTIC_PROPOSAL_CACHE_LOCK:
        _DETERMINISTIC_PROPOSAL_CACHE.clear()
        _DETERMINISTIC_PROPOSAL_INFLIGHT.clear()
    _reset_planner_index_cache()


#: The partition for the authorization view used to make proposals: the same scope the
#: filtered graph cache keys on, so a proposal is never reused across views.
_proposal_policy_scope = _authorization_scope


def _cached_deterministic_proposals(
    graph: ReasoningGraphProjection,
    *,
    pipeline_id: str,
    policy_scope: str,
) -> tuple[InferenceProposal, ...]:
    """Cache deterministic proposal output for one immutable graph serving identity."""
    key = (
        graph.tenant_id,
        graph.generation_id,
        graph.fingerprint,
        pipeline_id,
        policy_scope,
    )
    with _DETERMINISTIC_PROPOSAL_CACHE_LOCK:
        cached = _DETERMINISTIC_PROPOSAL_CACHE.get(key)
        if cached is not None:
            _DETERMINISTIC_PROPOSAL_CACHE.move_to_end(key)
            return cached
        flight = _DETERMINISTIC_PROPOSAL_INFLIGHT.get(key)
        owner = flight is None
        if owner:
            flight = _ProposalFlight()
            _DETERMINISTIC_PROPOSAL_INFLIGHT[key] = flight
    assert flight is not None
    if not owner:
        flight.done.wait()
        if flight.error is not None:
            raise flight.error
        assert flight.result is not None
        return flight.result
    try:
        proposals = tuple(deterministic_inference_proposals(graph, pipeline_id=pipeline_id))
    except BaseException as exc:
        with _DETERMINISTIC_PROPOSAL_CACHE_LOCK:
            flight.error = exc
            _DETERMINISTIC_PROPOSAL_INFLIGHT.pop(key, None)
            flight.done.set()
        raise
    with _DETERMINISTIC_PROPOSAL_CACHE_LOCK:
        while len(_DETERMINISTIC_PROPOSAL_CACHE) >= _DETERMINISTIC_PROPOSAL_CACHE_MAX:
            _DETERMINISTIC_PROPOSAL_CACHE.popitem(last=False)
        _DETERMINISTIC_PROPOSAL_CACHE[key] = proposals
        flight.result = proposals
        _DETERMINISTIC_PROPOSAL_INFLIGHT.pop(key, None)
        flight.done.set()
    return proposals


def _semantic_graph_indexes(semantic: SemanticGraphProjection) -> _SemanticGraphIndexes:
    """Build graph adjacency once per immutable tenant, generation, and graph identity."""
    performance = current_performance_trace()
    key = (semantic.tenant_id, semantic.generation_id, semantic.graph_id, id(semantic))
    with _GRAPH_PROJECTION_LOCK:
        entry = _SEMANTIC_GRAPH_INDEXES.get(key)
        if entry is not None and entry[0]() is semantic:
            _SEMANTIC_GRAPH_INDEXES.move_to_end(key)
            if performance is not None:
                performance.add("adjacency_cache_hits")
            return entry[1]

    span: AbstractContextManager[Any]
    if performance is not None:
        performance.add("adjacency_cache_misses")
        span = performance.span("adjacency_construction_ms")
    else:
        span = nullcontext()
    with span:
        mentions_by_chunk: dict[str, set[str]] = {}
        chunks_by_entity: dict[str, set[str]] = {}
        relation_indexes_by_entity: dict[str, set[int]] = {}
        validity_by_chunk: dict[str, tuple[datetime | None, datetime | None]] = {}
        for mention in semantic.mentions:
            mentions_by_chunk.setdefault(mention.chunk_id, set()).add(mention.entity_id)
            chunks_by_entity.setdefault(mention.entity_id, set()).add(mention.chunk_id)
            if mention.chunk_id not in validity_by_chunk:
                try:
                    # The trust gate's reading: a bare `valid_until` date runs to the end of its
                    # day, so a neighbour is not rejected as expired on its last valid day.
                    validity_by_chunk[mention.chunk_id] = _graph_expansion.temporal_bounds(
                        mention.metadata.get("valid_from"), mention.metadata.get("valid_until")
                    )
                except (TypeError, ValueError):
                    validity_by_chunk[mention.chunk_id] = (None, None)
        for relation_index, relation in enumerate(semantic.relations):
            relation_indexes_by_entity.setdefault(relation.subject_id, set()).add(relation_index)
            relation_indexes_by_entity.setdefault(relation.object_id, set()).add(relation_index)
        indexes = _SemanticGraphIndexes(
            mentions_by_chunk={key: frozenset(value) for key, value in mentions_by_chunk.items()},
            chunks_by_entity={key: frozenset(value) for key, value in chunks_by_entity.items()},
            relation_indexes_by_entity={
                key: frozenset(value) for key, value in relation_indexes_by_entity.items()
            },
            ambiguous_entities=frozenset(
                entity_id
                for diagnostic in semantic.diagnostics
                if diagnostic.kind == "ambiguous_entity"
                for entity_id in diagnostic.entity_ids
            ),
            validity_by_chunk=validity_by_chunk,
        )
    with _GRAPH_PROJECTION_LOCK:
        existing = _SEMANTIC_GRAPH_INDEXES.get(key)
        if existing is not None and existing[0]() is semantic:
            _SEMANTIC_GRAPH_INDEXES.move_to_end(key)
            return existing[1]
        _SEMANTIC_GRAPH_INDEXES.pop(key, None)
        while len(_SEMANTIC_GRAPH_INDEXES) >= _SEMANTIC_GRAPH_INDEX_CACHE_MAX:
            _SEMANTIC_GRAPH_INDEXES.popitem(last=False)
        _SEMANTIC_GRAPH_INDEXES[key] = (weakref.ref(semantic), indexes)
    return indexes


def _generation_scope(
    store: PgVectorStore, generation_id: str | None
) -> AbstractContextManager[Any]:
    """Pin generation-scoped store calls when a request names an immutable generation."""
    pin_generation = getattr(store, "pin_generation", None)
    if generation_id and callable(pin_generation):
        return cast(AbstractContextManager[Any], pin_generation(generation_id))
    return nullcontext()


def _invalidate_graph_readiness(store: PgVectorStore) -> None:
    """Re-read the marker next time: a graph rebuild may replace it under an unchanged key.

    A cached refusal costs one marker read per request until the graph is rebuilt; the
    alternative was refusing graph expansion until the process restarted.
    """
    invalidate = getattr(store, "invalidate_graph_readiness", None)
    if callable(invalidate):
        invalidate()


def _shown_graph(
    store: PgVectorStore, generation_id: str, semantic: SemanticGraphProjection | None, hidden: frozenset[str]
) -> SemanticGraphProjection | None:
    """`semantic` without hidden memories. Only after the readiness check, which compares the whole
    kept graph with its marker."""
    if semantic is None or not hidden:
        return semantic
    with _generation_scope(store, generation_id):
        return without_hidden_sources(semantic, store)


def _cached_semantic_graph(
    store: PgVectorStore,
    generation_id: str,
    readiness: Any,
    policy_fingerprint: str | None,
) -> SemanticGraphProjection | None:
    """Load the lazy semantic graph through a bounded generation and rebuild cache."""
    graph_fingerprint = getattr(readiness, "graph_fingerprint", None) if readiness else None
    hidden = hidden_from_reader(store)
    key = (
        store.tenant,
        generation_id,
        _graph_projection._corpus_fingerprint(store, generation_id),
        graph_fingerprint,
        policy_fingerprint,
        hidden,
    )
    with _GRAPH_PROJECTION_LOCK:
        if key in _SEMANTIC_GRAPH_CACHE:
            cached = _SEMANTIC_GRAPH_CACHE[key]
            _SEMANTIC_GRAPH_CACHE.move_to_end(key)
            performance = current_performance_trace()
            if performance is not None:
                performance.add("projection_cache_hits")
            if cached is None:
                _invalidate_graph_readiness(store)
            return cached

        flight = _SEMANTIC_GRAPH_INFLIGHT.get(key)
        owner = flight is None
        if owner:
            flight = _SemanticGraphFlight()
            _SEMANTIC_GRAPH_INFLIGHT[key] = flight
    assert flight is not None
    performance = current_performance_trace()
    if performance is not None:
        performance.add("projection_cache_misses")
        performance.add(
            "projection_single_flight_owners" if owner else "projection_single_flight_waiters"
        )
    if not owner:
        flight.done.wait()
        if flight.error is not None:
            raise flight.error
        return flight.result

    try:
        loader = getattr(store, "load_semantic_graph", None)
        if callable(loader):
            with _generation_scope(store, generation_id):
                semantic = cast(SemanticGraphProjection | None, loader(generation_id))
        else:
            with _generation_scope(store, generation_id):
                semantic = _graph_projection._store_graph(
                    store,
                    include_text=False,
                    policy_fingerprint=policy_fingerprint,
                ).semantic_graph
        if semantic is not None and readiness is not None and getattr(readiness, "ready", True):
            actual = semantic.readiness()
            if (
                actual.graph_fingerprint != getattr(readiness, "graph_fingerprint", None)
                or (getattr(readiness, "tenant_id", actual.tenant_id) != actual.tenant_id)
                or (
                    getattr(readiness, "generation_id", actual.generation_id)
                    != actual.generation_id
                )
                or getattr(readiness, "graph_id", actual.graph_id) != actual.graph_id
            ):
                _log.warning(
                    "semantic graph does not match its generation readiness marker for %s",
                    generation_id,
                )
                semantic = None
                _invalidate_graph_readiness(store)
            elif getattr(readiness, "stale_schema", False):
                # It still serves, under the version it was built with, but without the
                # builder fixes since; logged once per cache fill, not per request.
                _log.warning(
                    "semantic graph for %s was built by graph schema %s; run "
                    "`recall graph rebuild --generation %s`",
                    generation_id,
                    getattr(readiness, "schema_version", None),
                    generation_id,
                )
        semantic = _shown_graph(store, generation_id, semantic, hidden)
    except BaseException as exc:
        with _GRAPH_PROJECTION_LOCK:
            flight.error = exc
            _SEMANTIC_GRAPH_INFLIGHT.pop(key, None)
            flight.done.set()
        raise
    with _GRAPH_PROJECTION_LOCK:
        while len(_SEMANTIC_GRAPH_CACHE) >= _SEMANTIC_GRAPH_CACHE_MAX:
            _SEMANTIC_GRAPH_CACHE.popitem(last=False)
        _SEMANTIC_GRAPH_CACHE[key] = semantic
        flight.result = semantic
        _SEMANTIC_GRAPH_INFLIGHT.pop(key, None)
        flight.done.set()
    return semantic


_ScopedKey = tuple[str, str, str, str, str, tuple[str, ...], frozenset[str]]
_SCOPED_SEMANTIC_GRAPHS: OrderedDict[_ScopedKey, SemanticGraphProjection | None] = OrderedDict()
_SCOPED_SEMANTIC_FLIGHTS: dict[_ScopedKey, _SemanticGraphFlight] = {}
_MAX_SCOPED_GRAPH_ROWS = 100_000
_MAX_SCOPED_GRAPH_TEXT_BYTES = 64 * 1024 * 1024


def _scoped_semantic_graph(
    store: PgVectorStore,
    semantic: SemanticGraphProjection,
    policy: SourceSecurityPolicy,
    access: AccessContext,
) -> SemanticGraphProjection | None:
    # A denied chunk can contribute an alias to a visible entity.
    generation = semantic.generation_id
    corpus = _graph_projection._corpus_fingerprint(store, generation)
    live_fingerprint = getattr(store, "_read_corpus_fingerprint", None)

    def still_current() -> bool:
        # A request pin deliberately hides a later fingerprint. The chunk cursor uses a
        # separate transaction and must not bless rows changed by an intervening erasure.
        current = live_fingerprint(generation) if callable(live_fingerprint) else _graph_projection._corpus_fingerprint(store, generation)
        return current == corpus

    if corpus is not None and (corpus != semantic.corpus_fingerprint or not still_current()):
        return None
    scope = policy.scope_for(access)
    prefixes = scope.source_prefixes or ()

    def project() -> tuple[SemanticGraphProjection | None, bool]:
        rows: list[Chunk] = []
        text_bytes = 0
        limit_exceeded = False
        with (
            performance_trace_scope(PerformanceTrace()),
            _generation_scope(store, generation),
            ExitStack() as cleanup,
        ):
            if prefixes:
                scoped_reader = getattr(store, "iter_scoped_chunks", None)
                chunks = scoped_reader(scope) if callable(scoped_reader) else store.iter_chunks()
                close = getattr(chunks, "close", None)
                if callable(close):
                    cleanup.callback(close)
                for chunk in chunks:
                    file = chunk.metadata.get("file")
                    if not scope.matches_source_policy(
                        file if isinstance(file, str) and file else chunk.source,
                        chunk.metadata.get("security_policy_digest"),
                    ):
                        continue
                    rows.append(chunk)
                    text_bytes += len(chunk.text.encode("utf-8"))
                    if len(rows) > _MAX_SCOPED_GRAPH_ROWS or text_bytes > _MAX_SCOPED_GRAPH_TEXT_BYTES:
                        limit_exceeded = True
                        break
        if not still_current():
            return None, False
        if limit_exceeded:
            return None, True
        projection = build_semantic_graph(
            rows, tenant_id=semantic.tenant_id, generation_id=generation,
            pipeline_fingerprint=semantic.pipeline_fingerprint,
            corpus_fingerprint=semantic.corpus_fingerprint,
        )
        return projection, True

    if corpus is None:
        projection, _ = project()
        return projection
    key = (store.tenant, generation, corpus, semantic.graph_id, policy.digest, prefixes, hidden_from_reader(store))
    with _GRAPH_PROJECTION_LOCK:
        if key in _SCOPED_SEMANTIC_GRAPHS:
            _SCOPED_SEMANTIC_GRAPHS.move_to_end(key)
            return _SCOPED_SEMANTIC_GRAPHS[key]
        flight = _SCOPED_SEMANTIC_FLIGHTS.get(key)
        owner = flight is None
        if flight is None:
            flight = _SemanticGraphFlight()
            _SCOPED_SEMANTIC_FLIGHTS[key] = flight
    if not owner:
        flight.done.wait()
        if flight.error is not None:
            raise flight.error
        return flight.result
    cacheable = False
    try:
        flight.result, cacheable = project()
    except BaseException as exc:
        flight.error = exc
        raise
    finally:
        with _GRAPH_PROJECTION_LOCK:
            if _SCOPED_SEMANTIC_FLIGHTS.get(key) is flight:
                _SCOPED_SEMANTIC_FLIGHTS.pop(key)
                if cacheable:
                    _SCOPED_SEMANTIC_GRAPHS[key] = flight.result
                    if len(_SCOPED_SEMANTIC_GRAPHS) > _SEMANTIC_GRAPH_CACHE_MAX:
                        _SCOPED_SEMANTIC_GRAPHS.popitem(last=False)
            flight.done.set()
    return flight.result


def _retrieval_graph(
    retrieval: TrustedResult, *, include_text: bool = True
) -> ReasoningGraphProjection:
    chunks = [hit.chunk for hit in retrieval.hits if hit.verdict == "ok"]
    return build_reasoning_graph(
        chunks,
        tenant_id=retrieval.tenant_id or "default",
        generation_id=retrieval.generation_id or "legacy",
        pipeline_fingerprint=retrieval.pipeline_fingerprint,
        corpus_fingerprint=retrieval.corpus_fingerprint,
        include_text=include_text,
    )


def _graph_precision_settings(
    env: Mapping[str, str] | None = None,
) -> tuple[str, str, int, int, float]:
    """The evaluation controls, refusing a value outside their vocabulary.

    These used to fall back to the default silently, so a typo in `RECALL_GRAPH_RELATION_CONTROL`
    ran the real graph as the control arm. Startup validates them through
    `validate_graph_precision_environment`, so a request only refuses when the server was never
    validated.
    """
    values = runtime_environment() if env is None else env

    def setting(name: str, default: str) -> str:
        # A blank value means the default, as it did before these were validated.
        return (values.get(name) or "").strip() or default

    variant = setting("RECALL_GRAPH_PRECISION_VARIANT", "combined").lower()
    if variant not in GRAPH_PRECISION_VARIANTS:
        raise ValueError(
            "RECALL_GRAPH_PRECISION_VARIANT must be one of "
            + ", ".join(sorted(GRAPH_PRECISION_VARIANTS))
        )
    relation_control = setting("RECALL_GRAPH_RELATION_CONTROL", "none").lower()
    if relation_control not in GRAPH_RELATION_CONTROLS:
        raise ValueError(
            "RECALL_GRAPH_RELATION_CONTROL must be one of "
            + ", ".join(sorted(GRAPH_RELATION_CONTROLS))
        )
    try:
        relation_control_seed = int(
            setting("RECALL_GRAPH_RELATION_CONTROL_SEED", str(GRAPH_RELATION_CONTROL_SEED))
        )
    except ValueError as exc:
        raise ValueError("RECALL_GRAPH_RELATION_CONTROL_SEED must be an integer") from exc
    try:
        hub_threshold = int(
            setting("RECALL_GRAPH_HUB_DEGREE_THRESHOLD", str(GRAPH_HUB_DEGREE_THRESHOLD))
        )
    except ValueError:
        hub_threshold = -1
    if hub_threshold not in GRAPH_HUB_DEGREE_THRESHOLDS:
        raise ValueError(
            "RECALL_GRAPH_HUB_DEGREE_THRESHOLD must be one of "
            + ", ".join(str(value) for value in sorted(GRAPH_HUB_DEGREE_THRESHOLDS))
        )
    try:
        cosine_margin = float(setting("RECALL_GRAPH_COSINE_MARGIN", str(GRAPH_COSINE_MARGIN)))
    except ValueError:
        cosine_margin = -1.0
    if cosine_margin not in GRAPH_COSINE_MARGINS:
        raise ValueError(
            "RECALL_GRAPH_COSINE_MARGIN must be one of "
            + ", ".join(f"{value:.2f}" for value in sorted(GRAPH_COSINE_MARGINS))
        )
    return variant, relation_control, relation_control_seed, hub_threshold, cosine_margin


def _graph_tail_replacement_margin(env: Mapping[str, str] | None = None) -> float | None:
    """Read the opt-in calibrated margin for replacing one direct tail item."""
    source = runtime_environment() if env is None else env
    raw = source.get("RECALL_GRAPH_TAIL_REPLACEMENT_MARGIN", "off").strip().lower()
    if raw in {"", "off", "none", "0", "false", "no"}:
        return None
    if truthy(raw):
        return GRAPH_TAIL_REPLACEMENT_MARGIN
    try:
        margin = float(raw)
    except ValueError:
        margin = -1.0
    if margin not in GRAPH_TAIL_REPLACEMENT_MARGINS:
        raise ValueError(
            "RECALL_GRAPH_TAIL_REPLACEMENT_MARGIN must be off, on, or one of "
            + ", ".join(f"{value:.2f}" for value in sorted(GRAPH_TAIL_REPLACEMENT_MARGINS))
        )
    return margin


def validate_graph_precision_environment(env: Mapping[str, str]) -> None:
    """Refuse at startup any graph evaluation control the request path would refuse."""
    _graph_precision_settings(env)
    _graph_tail_replacement_margin(env)


def _graph_precision_policy_fingerprint(
    settings: tuple[str, str, int, int, float] | None = None,
) -> str:
    variant, relation_control, relation_control_seed, hub_threshold, _legacy_cosine_margin = (
        settings if settings is not None else _graph_precision_settings()
    )
    tail_margin = _graph_tail_replacement_margin()
    return hashlib.sha256(
        "|".join(
            (
                GRAPH_PRECISION_POLICY_VERSION,
                variant,
                relation_control,
                str(relation_control_seed),
                str(hub_threshold),
                ",".join(sorted(GRAPH_DIRECTIONAL_RELATIONS)),
                ",".join(sorted(GRAPH_DIAGNOSTIC_ONLY_RELATIONS)),
                "rerank=" + ",".join(f"{weight:.2f}" for weight in GRAPH_RERANK_WEIGHTS),
                f"corroboration_cap={GRAPH_RERANK_CORROBORATION_CAP}",
                f"fill_policy={GRAPH_FILL_POLICY}",
                f"fill_slots={GRAPH_FILL_SLOT_COUNT}",
                "tail_replacement_margin="
                + ("off" if tail_margin is None else f"{tail_margin:.2f}"),
            )
        ).encode("utf-8")
    ).hexdigest()


def _graph_precision_feature_flags(variant: str) -> tuple[bool, bool, bool, bool, bool]:
    """Return the graph precision features enabled by a diagnostic variant.

    The fourth flag is now calibrated reranking. The former cosine admission flag is retained in
    this tuple for diagnostic compatibility, but no variant performs hard cosine rejection.
    """
    return (
        variant in {"directional", "combined", "combined_no_selective"},
        variant in {"corroboration", "combined", "combined_no_selective"},
        variant in {"hub", "combined", "combined_no_selective"},
        variant in {"cosine", "combined", "combined_no_selective"},
        variant in {"selective", "combined"},
    )


def _shuffle_graph_relation_endpoints(
    relations: Sequence[Any],
    seed: int,
) -> tuple[Any, ...]:
    """Rewire object endpoints while preserving the directed degree sequences."""
    if len(relations) < 2:
        return tuple(relations)
    subjects = [relation.subject_id for relation in relations]
    objects = [relation.object_id for relation in relations]
    original_objects = tuple(objects)
    random.Random(seed).shuffle(objects)
    if tuple(objects) == original_objects and len(set(objects)) > 1:
        objects = objects[1:] + objects[:1]
    return tuple(
        replace(relation, subject_id=subject_id, object_id=object_id)
        for relation, subject_id, object_id in zip(relations, subjects, objects)
    )


#: One controlled projection per (base graph object, control, seed), confirmed through a weak
#: reference like `_SEMANTIC_GRAPH_INDEXES`. Without it an evaluation arm rebuilt the projection,
#: and so every adjacency index, on each request, which skewed its latency against `none`.
_CONTROLLED_GRAPHS: OrderedDict[
    tuple[int, str, int],
    tuple[weakref.ref[SemanticGraphProjection], SemanticGraphProjection],
] = OrderedDict()
_CONTROLLED_GRAPHS_MAX = 4


def _controlled_semantic_graph(
    semantic: SemanticGraphProjection, relation_control: str, seed: int
) -> SemanticGraphProjection:
    """The projection a relation control evaluates: the graph itself, or one reused copy."""
    if relation_control == "none" or (relation_control == "shuffled" and not semantic.relations):
        return semantic
    key = (id(semantic), relation_control, seed)
    with _GRAPH_PROJECTION_LOCK:
        entry = _CONTROLLED_GRAPHS.get(key)
        if entry is not None and entry[0]() is semantic:
            _CONTROLLED_GRAPHS.move_to_end(key)
            return entry[1]
    if relation_control == "removed":
        controlled = replace(semantic, relations=())
    else:
        controlled = replace(
            semantic, relations=_shuffle_graph_relation_endpoints(semantic.relations, seed)
        )
    with _GRAPH_PROJECTION_LOCK:
        while len(_CONTROLLED_GRAPHS) >= _CONTROLLED_GRAPHS_MAX:
            _CONTROLLED_GRAPHS.popitem(last=False)
        _CONTROLLED_GRAPHS[key] = (weakref.ref(semantic), controlled)
    return controlled


def _graph_expansion_dependencies() -> _graph_expansion.GraphExpansionDependencies:
    """Bind graph orchestration to current service seams at call time."""
    return _graph_expansion.GraphExpansionDependencies(
        cached_semantic_graph=_cached_semantic_graph,
        scoped_semantic_graph=_scoped_semantic_graph,
        combined_graph_policy_fingerprint=_combined_graph_policy_fingerprint,
        generation_scope=_generation_scope,
        graph_precision_feature_flags=_graph_precision_feature_flags,
        graph_precision_policy_fingerprint=_graph_precision_policy_fingerprint,
        graph_precision_settings=_graph_precision_settings,
        graph_tail_replacement_margin=_graph_tail_replacement_margin,
        resolve_graph_calibration=_resolve_graph_calibration_binding,
        semantic_graph_indexes=_semantic_graph_indexes,
        controlled_semantic_graph=_controlled_semantic_graph,
        store_graph=_graph_projection._store_graph,
        validate_security_context=_validate_security_context,
        embed_query=embed_query,
        evaluate=evaluate,
        resolve_query_entities=resolve_query_entities,
        metrics=METRICS,
        graph_directional_relations=GRAPH_DIRECTIONAL_RELATIONS,
        graph_diagnostic_only_relations=GRAPH_DIAGNOSTIC_ONLY_RELATIONS,
        max_graph_rescoring_candidates=MAX_GRAPH_RESCORING_CANDIDATES,
        relation_kinds=frozenset(RELATION_KINDS),
    )


def _expand_semantic_graph(
    store: PgVectorStore,
    request: ReasoningRequest,
    retrieval: TrustedResult,
    calibration: Calibration | None,
    embedder: Embedder,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    defer_trust_evaluation: bool = False,
    excluded_chunk_ids: frozenset[str] = frozenset(),
    source: str | None = None,
) -> SemanticGraphExpansionResult:
    return _graph_expansion.expand_semantic_graph(
        store,
        request,
        retrieval,
        calibration,
        embedder,
        dependencies=_graph_expansion_dependencies(),
        security_policy=security_policy,
        access_context=access_context,
        defer_trust_evaluation=defer_trust_evaluation,
        excluded_chunk_ids=excluded_chunk_ids,
        source=source,
    )
