from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, is_dataclass, replace
from datetime import datetime, timedelta, timezone
import os
import re
import time
from typing import Any, Literal, Protocol

from recall.embeddings import Embedder, embed_query, embedding_profile_id
from recall.guards import DEFAULT_GAP_THRESHOLD, gap_warning, staleness
from recall.observability import get_logger
from recall.rerank import Reranker
from recall.scope import Scope, coerce_scope
from recall.scope_prior import ScopePrior, affinities, apply_scope_prior
from recall.sparse import SparseEncoderProtocol
from recall.types import GraphTransform, RetrievalDiagnostics, RetrievalResult, ScoredChunk

log = get_logger("retriever")


def _rescored(hit: ScoredChunk, score: float) -> ScoredChunk:
    """The hit with a new score, keeping every other field.

    `replace` for the real dataclass, so a field added to `ScoredChunk` later cannot be dropped
    the way `first_indexed_at` silently was. The fallback is not decoration: stores and their
    hits are duck-typed by tests and downstream adapters, and `replace` raises TypeError on a
    non-dataclass, so without it this would turn a working search into a crash — the exact
    hazard `recall.trust` goes out of its way to avoid one layer up.
    """
    if is_dataclass(hit) and not isinstance(hit, type):
        return replace(hit, score=score)
    return ScoredChunk(
        chunk=hit.chunk,
        score=score,
        indexed_at=getattr(hit, "indexed_at", None),
        first_indexed_at=getattr(hit, "first_indexed_at", None),
    )


#: Default candidate pool per retrieval leg before fusion. Exposed as a module constant (not only a
#: signature default) so the eval harness references the SAME number instead of a hardcoded copy:
#: this value BINDS the depth curve — the fused pool holds at most ``legs * candidate_k`` distinct
#: chunks before truncation to k (two legs, or three with ``sparse_backend="both"``), so hit@k
#: stops rising once k reaches the pool. A curve run past it
#: measures the pool, not the depth, so the eval must use exactly this default.
DEFAULT_CANDIDATE_K = 20


def _check_expansion_bounds(max_sources: int, chunks_per_source: int) -> None:
    if max_sources < 1:
        raise ValueError("max_sources must be positive")
    if chunks_per_source < 1:
        raise ValueError("chunks_per_source must be positive")


@dataclass(frozen=True)
class DocumentExpansionPolicy:
    """Bounded, opt in retrieval inside documents already found by the query."""

    enabled: bool = False
    max_sources: int = 2
    chunks_per_source: int = 3
    relational_query_only: bool = True

    def __post_init__(self) -> None:
        _check_expansion_bounds(self.max_sources, self.chunks_per_source)


@dataclass(frozen=True)
class StructuralExpansionPolicy:
    """Filter source-scoped candidates by seed neighbors and greatest retrieved ordinal.

    A source whose seed hits carry no integer ``ord`` is not filtered: its whole pool is added.
    """

    enabled: bool = False
    max_sources: int = 2
    chunks_per_source: int = 8
    radius: int = 2
    relational_query_only: bool = True

    def __post_init__(self) -> None:
        _check_expansion_bounds(self.max_sources, self.chunks_per_source)
        if self.radius < 0:
            raise ValueError("radius must not be negative")


@dataclass(frozen=True)
class SuccessorExpansionPolicy:
    """Bounded, opt in retrieval of declared successors outside the initial candidate pool."""

    enabled: bool = False
    max_sources: int = 2
    chunks_per_source: int = 3
    ordering: Literal["pool", "promoted_first", "inherit"] = "pool"

    def __post_init__(self) -> None:
        _check_expansion_bounds(self.max_sources, self.chunks_per_source)
        if self.ordering not in {"pool", "promoted_first", "inherit"}:
            raise ValueError("ordering must be one of ['inherit', 'pool', 'promoted_first']")


_RELATIONAL_QUERY = re.compile(
    r"\b(?:why|how|when|before|after|compare|comparison|difference|changed|change|"
    r"decision|decided|status|result|outcome|outcomes|happened|led|caused|consequence|following|"
    r"subsequent|entity|entities|each|per)\b"
    r"|\b(?:this|that|it|they|them)\b",
    re.IGNORECASE,
)


def _document_key(hit: ScoredChunk) -> str:
    value = hit.chunk.metadata.get("file")
    return value if isinstance(value, str) and value else hit.chunk.source


def _needs_document_expansion(query: str) -> bool:
    return _RELATIONAL_QUERY.search(query) is not None


def expand_retrieval_by_source(
    result: RetrievalResult,
    search: Callable[[str, int, str | None], RetrievalResult],
    policy: DocumentExpansionPolicy,
) -> RetrievalResult:
    """Add same document candidates before the normal trust evaluation."""
    if not policy.enabled or not result.hits:
        return result
    if policy.relational_query_only and not _needs_document_expansion(result.query):
        return result

    sources: list[str] = []
    seen_sources: set[str] = set()
    for hit in result.hits:
        source = _document_key(hit)
        if source not in seen_sources:
            seen_sources.add(source)
            sources.append(source)
        if len(sources) >= policy.max_sources:
            break

    started = time.perf_counter()
    expanded: list[ScoredChunk] = []
    reranking_ran = result.diagnostics.reranking_ran
    for source in sources:
        scoped = search(result.query, policy.chunks_per_source, source)
        expanded.extend(scoped.hits)
        reranking_ran = reranking_ran or scoped.diagnostics.reranking_ran

    return _merge_expanded(result, expanded, reranking_ran, "document_expansion", len(sources), started)


def _merge_expanded(
    result: RetrievalResult,
    expanded: list[ScoredChunk],
    reranking_ran: bool,
    stage: str,
    sources: int,
    started: float,
) -> RetrievalResult:
    """Append the expanded hits not already in `result`, timing the stage under `stage`."""
    by_id = {hit.chunk.id: hit for hit in result.hits}
    merged = list(result.hits)
    for hit in expanded:
        if hit.chunk.id not in by_id:
            by_id[hit.chunk.id] = hit
            merged.append(hit)

    timings = dict(result.diagnostics.stage_ms)
    timings[stage] = round((time.perf_counter() - started) * 1000.0, 3)
    timings[f"{stage}_sources"] = float(sources)
    diagnostics = replace(
        result.diagnostics,
        reranking_ran=reranking_ran,
        stage_ms=timings,
    )
    return replace(result, hits=merged, diagnostics=diagnostics)


def expand_retrieval_by_structure(
    result: RetrievalResult,
    search: Callable[[str, int, str | None], RetrievalResult],
    policy: StructuralExpansionPolicy,
) -> RetrievalResult:
    """Add seed neighbors and the greatest ordinal in each bounded source-scoped pool.

    Candidates come from relevance-ranked retrieval; the document's actual final
    section and every ordinal neighbor are not guaranteed to be in that pool.
    When no seed hit of a source carries an integer ``ord``, there is nothing to measure
    distance from, and every candidate of that source's pool is added.
    """
    if not policy.enabled or not result.hits:
        return result
    if policy.relational_query_only and not _needs_document_expansion(result.query):
        return result

    sources: list[str] = []
    seen_sources: set[str] = set()
    seed_ordinals: dict[str, list[int]] = {}
    for hit in result.hits:
        source = _document_key(hit)
        if source not in seen_sources:
            if len(sources) >= policy.max_sources:
                continue
            seen_sources.add(source)
            sources.append(source)
        ordinal = hit.chunk.metadata.get("ord")
        if isinstance(ordinal, int):
            seed_ordinals.setdefault(source, []).append(ordinal)
    started = time.perf_counter()
    expanded: list[ScoredChunk] = []
    reranking_ran = result.diagnostics.reranking_ran
    for source in sources:
        scoped = search(result.query, policy.chunks_per_source, source)
        reranking_ran = reranking_ran or scoped.diagnostics.reranking_ran
        candidates = list(scoped.hits)
        ordinals: list[int] = []
        for hit in candidates:
            ordinal = hit.chunk.metadata.get("ord")
            if isinstance(ordinal, int):
                ordinals.append(ordinal)
        terminal = max(ordinals) if ordinals else None
        seeds = seed_ordinals.get(source, [])
        for hit in candidates:
            ordinal = hit.chunk.metadata.get("ord")
            near_seed = isinstance(ordinal, int) and any(
                abs(ordinal - seed) <= policy.radius for seed in seeds
            )
            is_terminal = terminal is not None and ordinal == terminal
            if near_seed or is_terminal or not seeds:
                expanded.append(hit)

    return _merge_expanded(result, expanded, reranking_ran, "structural_expansion", len(sources), started)


def expand_retrieval_by_successor(
    result: RetrievalResult,
    search: Callable[[str, int, str | None], RetrievalResult],
    resolve: Callable[[str], str | None],
    policy: SuccessorExpansionPolicy,
) -> RetrievalResult:
    """Fetch declared successors, leaving ordinary retrieval unchanged when disabled."""
    if not policy.enabled or not result.hits:
        return result

    present: set[str] = set()
    for hit in result.hits:
        file = hit.chunk.metadata.get("file")
        if isinstance(file, str) and file:
            present.add(file)

    targets: list[str] = []
    for hit in result.hits:
        file = hit.chunk.metadata.get("file")
        if not isinstance(file, str) or not file:
            continue
        successor = resolve(file)
        if successor is None or successor in present:
            continue
        present.add(successor)
        targets.append(successor)
        if len(targets) >= policy.max_sources:
            break
    if not targets:
        return result

    started = time.perf_counter()
    expanded: list[ScoredChunk] = []
    reranking_ran = result.diagnostics.reranking_ran
    for successor in targets:
        scoped = search(result.query, policy.chunks_per_source, successor)
        expanded.extend(scoped.hits)
        reranking_ran = reranking_ran or scoped.diagnostics.reranking_ran

    return _merge_expanded(result, expanded, reranking_ran, "successor_expansion", len(targets), started)


#: Which retriever fills the sparse leg.
#:
#: `lexical` is Postgres full-text (`ts_rank`) and remains the DEFAULT, so nothing about existing
#: behaviour changes by adding this. `splade` REPLACES it with learned sparse — the clean A/B, and
#: the shape MTRAGEval's rank-2 system used (one learned sparse retriever, not an ensemble).
#: `both` fuses three legs; it is declared here rather than discovered later so that running it is
#: a pre-registered arm and not a post-hoc rescue after seeing the scores.
SPARSE_BACKENDS = frozenset({"lexical", "splade", "both"})
_LEXICAL_BACKENDS = frozenset({"lexical", "both"})
_LEARNED_BACKENDS = frozenset({"splade", "both"})

#: The most distinct chunks a fused search hands the cross-encoder.
#:
#: 🔑 MEASURED, not chosen for tidiness. Reranking a 547-candidate pool LOST 0.0513 R@100 where
#: reranking 200 GAINED 0.0226: the cross-encoder degrades as the pool widens, which
#: `closed-hypothesis-recall-rerank-pool-interaction-2026-08-05` recorded as "not more to select
#: from, more rope". Fusing two queries roughly doubles the pool, so without this cap the measured
#: gain reverses.
FUSED_RERANK_POOL_CAP = 100

#: Longest history CONCATENATION a fused search accepts, in characters.
#:
#: Matches `recall_mcp.service.MAX_QUERY_CHARS` so the library and the server agree on what an
#: over-long query is. Measured against the concatenation, which is built here and therefore never
#: passes the server's own check on the incoming query.
#:
#: ⚠️ The encoder truncates at 512 tokens regardless, so a history past roughly 2,000 characters
#: is already being clipped by the tokenizer. That clipping was PRESENT IN THE MEASUREMENT, so it
#: is part of the measured system rather than something introduced here. This budget bounds the
#: REQUEST, not the encoded query, and the two are different limits.
FUSED_HISTORY_MAX_CHARS = 4096


#: A leading MTRAG speaker tag: a pipe, the speaker name (no pipes inside it), a closing pipe, a
#: colon, then optional whitespace. Anchored to the start of the line so a line that merely begins
#: with a pipe and contains some later colon (a pasted markdown table row, a literal pipe in the
#: text) is not mistaken for a tag.
_SPEAKER_TAG = re.compile(r"^\|[^|]*\|:\s*")


def build_history_query(history: "Sequence[str]") -> str:
    """The benchmark's `full` variant: prior turns, newline joined, speaker tags removed.

    Owned here rather than left to callers so that two installations cannot send different
    concatenations and both call it the measured configuration.

    The tag match is anchored (`^\\|[^|]*\\|:\\s*`) rather than the looser "starts with a pipe and
    contains a colon somewhere" check the benchmark's `strip_speaker` used: that looser rule strips
    everything up to the FIRST colon on any line beginning with a pipe, which also eats real content
    on lines that merely start with a pipe (a pasted table row, a literal pipe). The two rules were
    compared against all 5,016 lines of the real MTRAG data, across all three query files and all
    four domains, and they disagree on zero of them: the tightened rule is bit-identical to the
    measured one on that corpus and only diverges on inputs the benchmark never contained.
    """
    lines = []
    for turn in history:
        for line in str(turn).splitlines():
            stripped = _SPEAKER_TAG.sub("", line, count=1).strip()
            if stripped:
                lines.append(stripped)
    return "\n".join(lines)


def _rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Fuse several best-first ID rankings into one score map (Reciprocal Rank Fusion).

    Cormack, Clarke and Büttcher, SIGIR 2009. Each input list is a ranking, best first; an id
    accrues ``1 / (k + rank)`` from each list it appears in; `k` (default 60, the standard RRF
    damping constant — unrelated to the caller's result-count `k`) softens the weight of
    top ranks so no single ranking dominates. The returned dict is UNSORTED; callers sort
    by value descending.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return scores


@dataclass(frozen=True)
class _Legs:
    """One query's retrieval legs, before any fusion.

    The seam `search` and `search_fused` share. Extracted rather than duplicated because two
    copies of this pipeline would drift, and the drift would be invisible: both would still
    return plausible hits.
    """

    qvec: list[float]
    dense: list[ScoredChunk]
    sparse: list[ScoredChunk]
    learned: list[ScoredChunk]
    timings: dict[str, float]

    def fused(self) -> dict[str, float]:
        """The legs' RRF scores, unsorted, as `_rrf` returns them."""
        return _rrf([[h.chunk.id for h in leg] for leg in (self.dense, self.sparse, self.learned)])


@dataclass(frozen=True)
class RetrievalCandidateTrace:
    """The already fetched candidate legs and full ranked pool before result truncation."""

    result: RetrievalResult
    dense: tuple[ScoredChunk, ...]
    sparse: tuple[ScoredChunk, ...]
    learned: tuple[ScoredChunk, ...]


class _RetrievalStore(Protocol):
    """The store operations used by hybrid retrieval across backends."""

    def query_dense(
        self, vector: list[float], k: int, source: str | None = None, scope: Scope | None = None,
    ) -> list[ScoredChunk]: ...

    def query_sparse(
        self, text: str, k: int, source: str | None = None, vec: list[float] | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]: ...

    def query_learned_sparse(
        self, weights: dict[int, float], k: int, profile_id: str, source: str | None = None,
        vec: list[float] | None = None, scope: Scope | None = None,
    ) -> list[ScoredChunk]: ...

    def newest_indexed_at(self) -> datetime | None: ...

    def cosines_for(self, ids: Sequence[str], vec: list[float]) -> dict[str, float]: ...


class HybridRetriever:
    """Hybrid dense + sparse retrieval with the self-recall honesty guards.

    Fuses pgvector cosine search (dense) and a sparse leg (Postgres full-text search by
    default, learned sparse with ``sparse_backend="splade"``, or both as a third leg) via
    Reciprocal Rank Fusion, then annotates the result with a corpus-gap warning and a
    staleness report.

    Tunables:
      gap_threshold: dense cosine below which the corpus is treated as lacking an answer.
      max_age:       index age beyond which results are flagged stale.
      candidate_k:   how many candidates each leg contributes before fusion.
      use_sparse:    include the sparse full-text leg in fusion; False = dense-only (ablations).
      use_dense:     include the dense vector leg in fusion; False = sparse-only (ablations).

    ``use_dense=False`` is an ABLATION SWITCH, not a serving mode. The query is still embedded
    (the sparse leg reports each hit's true cosine), but `gap_warning` is computed from the
    DENSE candidate scores, and with no dense leg there are none — so it fires on every query,
    because `gap_warning` treats an empty candidate set as a gap. That is the fail-closed
    direction and it is deliberate, but it makes the flag uninformative on this arm: it means
    "no dense evidence was gathered", not "the corpus lacks an answer". Ablation results should
    read the hits, not the warning.
    """

    def __init__(
        self,
        store: _RetrievalStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        *,
        gap_threshold: float = DEFAULT_GAP_THRESHOLD,
        max_age: timedelta = timedelta(days=2),
        candidate_k: int = DEFAULT_CANDIDATE_K,
        use_sparse: bool = True,
        use_dense: bool = True,
        sparse_backend: str = "lexical",
        sparse_encoder: SparseEncoderProtocol | None = None,
        retrieval_profile: str = "legacy",
        index_generation: str = "legacy",
        scope_prior: ScopePrior | None = None,
        dense_transform: Callable[[list[float], list[ScoredChunk]], list[ScoredChunk]] | None = None,
        env: Mapping[str, str] | None = None,
        post_fusion_transform: (
            Callable[[list[float], list[ScoredChunk], list[ScoredChunk]], list[ScoredChunk]] | None
        ) = None,
        graph_transform: GraphTransform | None = None,
    ) -> None:
        if dense_transform is not None and post_fusion_transform is not None:
            # Both would place a rescue: once inside the dense leg and again after fusion. A caller
            # asking for both has a configuration bug, and a silent double insertion would hide it.
            raise ValueError("dense_transform and post_fusion_transform are mutually exclusive")
        if not (use_dense or use_sparse):
            raise ValueError("at least one of use_dense / use_sparse must be True")
        if sparse_backend not in SPARSE_BACKENDS:
            raise ValueError(
                f"sparse_backend must be one of {sorted(SPARSE_BACKENDS)}, got {sparse_backend!r}"
            )
        wants_learned = sparse_backend in _LEARNED_BACKENDS
        if wants_learned and sparse_encoder is None:
            raise ValueError(
                f"sparse_backend={sparse_backend!r} needs a sparse_encoder to encode queries. "
                f"Falling back to lexical would hand an operator who asked for learned sparse a "
                f"keyword search, and a set of numbers that look like a SPLADE result."
            )
        # `.strip().lower()`, the house pattern for RECALL_ENV everywhere else: the bare
        # compare this used to be meant `RECALL_ENV=Production` silently DISABLED a security
        # gate through a capital letter.
        source = os.environ if env is None else env
        if wants_learned and source.get("RECALL_ENV", "").strip().lower() == "production":
            raise RuntimeError(
                "the learned sparse leg is not available under RECALL_ENV=production. Erasure "
                "is now wired — delete_sources, delete_sources_across, replace_sources and "
                "generations.forget all scrub recall_sparse_v1 in the same transaction — but a "
                "corpus encoded BEFORE that fix may still carry orphaned rows for chunks that "
                "were erased earlier, and those weights are term weights over the vocabulary, "
                "i.e. partially reconstructable content. The remaining precondition for lifting "
                "this refusal is an orphan sweep for pre-existing deployments."
            )
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._gap_threshold = gap_threshold
        self._max_age = max_age
        self._candidate_k = candidate_k
        self._use_sparse = use_sparse
        self._use_dense = use_dense
        self._sparse_backend = sparse_backend
        self._sparse_encoder = sparse_encoder
        self._retrieval_profile = retrieval_profile
        self._index_generation = index_generation
        self._scope_prior = scope_prior or ScopePrior()
        self._dense_transform = dense_transform
        self._post_fusion_transform = post_fusion_transform
        self._graph_transform = graph_transform
        self._centroids: dict[Scope, list[tuple[str, int, list[float]]]] = {}

    def _scope_centroids(self, scope: Scope) -> list[tuple[str, int, list[float]]]:
        """Centroids for this request scope and configured dimension, fetched at most once.

        A failure to build them is NOT fatal and NOT silent: the prior is an optional reordering,
        so a store that cannot answer (an older schema, a permission, a corpus mid-build) leaves
        retrieval exactly as it would have been without the prior, and says so in the log. Failing
        the query instead would make an optional tilt into a new way for search to break.
        """
        if scope not in self._centroids:
            try:
                kwargs: dict[str, Any] = {
                    "dimension": self._scope_prior.dimension,
                    "min_chunks": self._scope_prior.min_chunks,
                }
                if not scope.is_empty:
                    kwargs["scope"] = scope
                read_centroids: Callable[..., list[tuple[str, int, list[float]]]] = getattr(self._store, "scope_centroids")
                self._centroids[scope] = read_centroids(**kwargs)
            except Exception as exc:  # noqa: BLE001 - reported, then degraded to no prior  # BROAD-CATCH: error-translation
                log.warning(
                    "scope prior disabled for this retriever: centroids unavailable (%s: %s)",
                    type(exc).__name__,
                    exc,
                )
                self._centroids[scope] = []
        return self._centroids[scope]

    def _retrieve_legs(
        self,
        query: str,
        source: str | None,
        report_vec: list[float] | None = None,
        scope: Scope | None = None,
    ) -> _Legs:
        """Run every enabled leg for one query.

        `report_vec` overrides which vector the SPARSE legs report their cosine against, without
        changing what they rank by. `search` leaves it None and gets the pre-existing behaviour.
        `search_fused` passes the QUERY's vector when retrieving for the HISTORY variant, so that
        every returned hit's score is on one basis: `trust.py` feeds `hit.score` to a calibrated
        confidence, and a cosine against a different string would silently mean something else.
        """
        effective = coerce_scope(scope, source)
        # Legacy call shape when the scope says nothing a `source=` could not, `scope=` only when
        # it does. `PgVectorStore` accepts both and resolves them to the same `Scope`, so this is
        # not two behaviours; it is one behaviour reached by the older keyword wherever the older
        # keyword suffices. The reason is that a store here is DUCK-TYPED — this package is on
        # PyPI, and the test suite alone carries eleven stand-ins with a `query_dense(vector, k,
        # source=None)` signature. Sending `scope=` unconditionally would break every one of them
        # on queries that do not use scoping at all, which is a cost paid by callers who asked for
        # nothing. A store that has not been taught the new keyword now fails only when a folder
        # or facet or an authorization constraint is requested, which is exactly
        # where a failure is informative.
        # `Any`, not `object`: this dict holds ONE of two differently-typed arguments chosen by
        # key, which is precisely what a splat cannot express to a type checker. With `object`,
        # mypy rejects the call against both `source: str | None` and `scope: Scope | None`, and
        # the honest alternative — writing each of the three legs twice under an if/else — trades
        # a real readability cost for a guarantee the branch above already provides.
        legs_scope: dict[str, Any] = (
            {"source": effective.source} if effective.is_source_only else {"scope": effective}
        )
        timings: dict[str, float] = {}
        started = time.perf_counter()
        qvec = embed_query(self._embedder, query)
        timings["query_embedding"] = (time.perf_counter() - started) * 1000.0
        reporting = qvec if report_vec is None else report_vec

        started = time.perf_counter()
        dense = (
            self._store.query_dense(qvec, k=self._candidate_k, **legs_scope)
            if self._use_dense
            else []
        )
        timings["dense_retrieval"] = (time.perf_counter() - started) * 1000.0
        # Both transforms are atomic rescue, which selects from the WHOLE tenant. A scoped search
        # (a caller's scope, or an expansion re-searching one source) must not run it: it would
        # pay the selection again per expanded source, could place a parent from another source
        # into a list meant to hold one, and refuses outright below five dense hits.
        if self._dense_transform is not None and effective.is_empty:
            started = time.perf_counter()
            dense = self._dense_transform(qvec, dense)
            timings["atomic_rescue"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        # `lexical` and `both` include the ts_rank leg; `splade` REPLACES it. That replacement is
        # the point of the arm — MTRAGEval's rank 1 reports that adding retrievers HURT once the
        # strong one worked, because unique documents from the weak leg land at ranks 37-54 and
        # inject fusion noise. So this is a swap by default, not an addition.
        wants_lexical = self._use_sparse and self._sparse_backend in _LEXICAL_BACKENDS
        sparse = (
            self._store.query_sparse(query, k=self._candidate_k, vec=reporting, **legs_scope)
            if wants_lexical
            else []
        )
        timings["sparse_retrieval"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        learned: list[ScoredChunk] = []
        if self._use_sparse and self._sparse_backend in _LEARNED_BACKENDS:
            encoder = self._sparse_encoder
            assert encoder is not None  # guaranteed by __init__; re-stated for the type checker
            weights = encoder.encode([query])[0]
            if weights:
                learned = self._store.query_learned_sparse(
                    weights,
                    k=self._candidate_k,
                    profile_id=encoder.profile.profile_id,
                    vec=reporting,
                    **legs_scope,
                )
            # An empty query encoding is NOT an error here, unlike in the store: a query of pure
            # stopwords legitimately produces no terms. The leg contributes nothing and says so
            # by way of `learned_sparse_terms` below, rather than by raising on a valid question.
        timings["learned_sparse_retrieval"] = (time.perf_counter() - started) * 1000.0
        return _Legs(qvec=qvec, dense=dense, sparse=sparse, learned=learned, timings=timings)

    def search(
        self,
        query: str,
        k: int = 5,
        source: str | None = None,
        scope: Scope | None = None,
        candidate_trace_callback: Callable[[RetrievalCandidateTrace], None] | None = None,
    ) -> RetrievalResult:
        """Retrieve the top-`k` chunks for `query`, optionally scoped to part of the corpus.

        `scope` is the general form: a folder, an authored facet, or one source. `source=` is the
        older way to say `Scope(source=...)` and still works; passing both is refused rather than
        merged, because a caller who sets two different filters has a bug that a merge would hide.

        A scope is a HARD filter and it is worth being clear-eyed about the direction of its
        failure: a chunk outside the scope is not ranked low, it is absent, and the result is
        indistinguishable from a corpus that has no answer. That is the caller's decision to make
        here, where the caller named the scope explicitly. It is not a decision retrieval makes on
        anybody's behalf, which is why the folder PRIOR reorders instead of filtering.

        `k` must be >= 1 (a negative k would silently slice from the wrong end).

        `gap_warning` is computed from the DENSE cosine scores only (not the fused ranks),
        so a purely lexical / sparse-only match still reports a gap — the intended "honest
        about what it doesn't know" behavior. Each hit's `score` is its true dense cosine
        similarity, including hits that arrived via the sparse leg.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        effective = coerce_scope(scope, source)
        legs = self._retrieve_legs(query, None, scope=effective)
        timings = dict(legs.timings)
        dense, sparse, learned = legs.dense, legs.sparse, legs.learned

        started = time.perf_counter()
        fused = legs.fused()
        by_id = {h.chunk.id: h for h in dense}
        for h in sparse:
            by_id.setdefault(h.chunk.id, h)  # sparse hits carry their true cosine (vec=qvec)
        for h in learned:
            by_id.setdefault(h.chunk.id, h)
        dense_score = {h.chunk.id: h.score for h in dense}

        # Rerank the WHOLE fused candidate pool, then truncate to k — slicing to k first would
        # hide a relevant doc sitting just below the fused cutoff from the cross-encoder, which
        # is exactly the doc reranking exists to rescue.
        ranked_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)
        # `replace`, not a freshly-listed ScoredChunk. Enumerating the carried fields by hand
        # silently DROPPED `first_indexed_at` the day it was added: every production hit reached
        # the trust layer with it None, fell back to `indexed_at`, and the entire point-in-time
        # fix was inert on the only read path that matters — with the suite still green, because
        # no test built a hit through a retriever. Copying the hit and overriding the one field
        # that actually changes cannot lose a field added later.
        hits = [_rescored(by_id[cid], dense_score.get(cid, by_id[cid].score)) for cid in ranked_ids]
        timings["fusion"] = (time.perf_counter() - started) * 1000.0
        reranking_ran = self._reranker is not None
        started = time.perf_counter()
        if self._reranker is not None:
            hits = self._reranker.rerank(query, hits)
        timings["reranking"] = (time.perf_counter() - started) * 1000.0
        hits = self._final_order(legs, hits, effective, timings)
        gap = gap_warning(list(dense_score.values()), self._gap_threshold)
        stale = staleness(
            self._store.newest_indexed_at(), datetime.now(timezone.utc), self._max_age
        )
        full_result = RetrievalResult(
            query=query,
            hits=hits,
            gap_warning=gap,
            staleness=stale,
            diagnostics=RetrievalDiagnostics(
                embedding_profile=embedding_profile_id(self._embedder),
                retrieval_profile=self._retrieval_profile,
                index_generation=self._index_generation,
                candidate_pool_size=self._candidate_k,
                reranking_ran=reranking_ran,
                max_dense_score=max(dense_score.values(), default=None),
                stage_ms={key: round(value, 3) for key, value in timings.items()},
                rank_cut_ids=tuple(hit.chunk.id for hit in hits[k:]),
            ),
        )
        if candidate_trace_callback is not None:
            candidate_trace_callback(
                RetrievalCandidateTrace(
                    result=full_result,
                    dense=tuple(dense),
                    sparse=tuple(sparse),
                    learned=tuple(learned),
                )
            )
        return replace(full_result, hits=hits[:k])

    def _final_order(
        self,
        legs: _Legs,
        hits: list[ScoredChunk],
        effective: Scope,
        timings: dict[str, float],
    ) -> list[ScoredChunk]:
        """Apply the stages that reorder the reranked pool before the cut to k, timing each."""

        # The prior runs AFTER reranking and BEFORE the cut to k, which is the only position where
        # it can do the one thing it is for: promote a candidate the pool ranked just below the
        # line. Ahead of the reranker it would be overruled; after the cut it would only shuffle
        # results the caller already has. It never touches `ScoredChunk.score`, so the number the
        # trust layer reads downstream is still the dense cosine it was calibrated against.
        # The stage is recorded only when it RAN. An always-present `scope_prior: 0.0` would put a
        # disabled feature into every retrieval's cost surface, where `test_retrieval_cost_surface`
        # asserts the exact set of stages precisely so that the surface describes work that
        # happened. A zero-cost stage is not information; its absence is.
        if self._scope_prior.enabled:
            started = time.perf_counter()
            hits = apply_scope_prior(
                hits, affinities(legs.qvec, self._scope_centroids(effective)), self._scope_prior
            )
            timings["scope_prior"] = (time.perf_counter() - started) * 1000.0
        # A post-fusion transform runs on the FINAL order, after reranking and the prior, and
        # before the cut to k. It is how atomic rescue places its winner at final rank six while
        # the final top five stay exactly what fusion produced (RECALL_ATOMIC_RESCUE_PLACEMENT=
        # fused). It sees the dense leg as retrieved, never a transformed one.
        if self._post_fusion_transform is not None and effective.is_empty:
            started = time.perf_counter()
            hits = self._post_fusion_transform(legs.qvec, list(legs.dense), hits)
            timings["atomic_rescue"] = (time.perf_counter() - started) * 1000.0
        # The compiled graph runs on the final order, after any rescue placement, so its protected
        # ranks 1 to 8 are the ranks the caller receives (`recall.compiled_graph.search`).
        if self._graph_transform is not None and effective.is_empty:
            started = time.perf_counter()
            hits = self._graph_transform(legs.qvec, hits)
            timings["compiled_graph"] = (time.perf_counter() - started) * 1000.0
        return hits

    def search_fused(
        self,
        query: str,
        history: "Sequence[str]",
        k: int = 5,
        source: str | None = None,
        scope: Scope | None = None,
    ) -> RetrievalResult:
        """Retrieve for `query` fused with a concatenation of `history`, then rerank once.

        Reproduces the `mq_nested2_nogold` arm measured on 2026-08-06/07: +0.0084 nDCG@5
        (MiniLM, Holm-significant) and +0.0842 R@100 over single-query search, measured at
        `candidate_k=100` with a reranker on MTRAG-human dev. Other settings are untested rather
        than merely different.

        ⚠️ The gain is CONDITIONAL on reranking. Raw, this arm scores 0.0447 nDCG@5 BELOW
        `search()`. That is why a missing reranker is refused instead of warned about.

        The returned result can carry FEWER than `k` hits. A chunk deleted between retrieval and
        the final rescore is omitted by `cosines_for`, and that hit is dropped rather than served
        a stale score that could still be on the history's basis rather than the query's.
        """
        history_query = self._fused_history_query(k, history)
        effective = coerce_scope(scope, source)
        primary = self._retrieve_legs(query, None, scope=effective)
        started = time.perf_counter()
        secondary = self._retrieve_legs(
            history_query, None, report_vec=primary.qvec, scope=effective
        )
        history_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        hits, realised_pool, dense_score = _fused_rerank_pool(primary, secondary)
        outer_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        # Bound locally so mypy narrows it here, since the refusal in `_fused_history_query` does
        # not narrow it for this method. Deliberately NOT an `assert`: asserts are stripped under
        # `python -O`, which would turn the guaranteed ValueError into an AttributeError exactly
        # when optimisation is on.
        reranker = self._reranker
        if reranker is None:  # pragma: no cover: `_fused_history_query` already refused it
            raise ValueError("search_fused requires a reranker")
        hits = reranker.rerank(query, hits)
        rerank_ms = (time.perf_counter() - started) * 1000.0
        rank_cut_ids = tuple(hit.chunk.id for hit in hits[k:])
        hits = hits[:k]

        # Put every RETURNED hit on one basis. Only the returned ones: <= k rows on a primary key
        # lookup, so the extra round trip is small, and hits below the cut are never reported.
        started = time.perf_counter()
        fresh = self._store.cosines_for([h.chunk.id for h in hits], primary.qvec)
        # `cosines_for` OMITS an id rather than reporting 0.0 when the chunk no longer exists, so
        # that the caller can tell the difference from a genuinely poor match. A hit missing here
        # is dropped, not kept at its pre-rescore score: that pre-rescore score can still be a
        # cosine against the HISTORY (the dense leg has no `report_vec` override, unlike the
        # sparse legs), so silently keeping it would reopen the exact mixed-basis hazard this
        # rescore step exists to close, for the one hit that most needs it: a chunk that vanished
        # between retrieval and rescore.
        hits = [_rescored(h, fresh[h.chunk.id]) for h in hits if h.chunk.id in fresh]
        rescore_ms = (time.perf_counter() - started) * 1000.0

        timings = dict(primary.timings)
        timings["history_retrieval"] = history_ms
        timings["outer_fusion"] = outer_ms
        timings["reranking"] = rerank_ms
        timings["rescore"] = rescore_ms

        gap = gap_warning(list(dense_score.values()), self._gap_threshold)
        stale = staleness(
            self._store.newest_indexed_at(), datetime.now(timezone.utc), self._max_age
        )
        return RetrievalResult(
            query=query,
            hits=hits,
            gap_warning=gap,
            staleness=stale,
            diagnostics=RetrievalDiagnostics(
                embedding_profile=embedding_profile_id(self._embedder),
                retrieval_profile=self._retrieval_profile,
                index_generation=self._index_generation,
                candidate_pool_size=realised_pool,
                reranking_ran=True,
                max_dense_score=max(dense_score.values(), default=None),
                stage_ms={key: round(value, 3) for key, value in timings.items()},
                rank_cut_ids=rank_cut_ids,
            ),
        )

    def _fused_history_query(self, k: int, history: "Sequence[str]") -> str:
        """Refuse what `search_fused` refuses, in its order; return the history concatenation."""
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if self._reranker is None:
            raise ValueError(
                "search_fused requires a reranker: the fused arm was measured at +0.0084 nDCG@5 "
                "WITH one and at -0.0447 WITHOUT one, so serving it unreranked would be a "
                "measurably worse system than search(). Pass a reranker, or call search()."
            )
        # A bare `str` satisfies `Sequence[str]` at runtime, so the type annotation alone does
        # not stop a caller from passing one turn as a string instead of a one-element list.
        # Without this guard, `build_history_query` would iterate the string character by
        # character and join each character with a newline, and mypy would not catch it at a
        # call site that types the argument loosely: the failure is silent, not loud, so it is
        # refused here instead. `bytes` is refused alongside it for the same reason a caller
        # could pass one by mistake, even though its elements are `int`, not `str`, so it does
        # not itself satisfy `Sequence[str]`.
        if isinstance(history, (str, bytes)):
            raise ValueError(
                f"history must be a list or other sequence of turns, not a bare {type(history).__name__}; "
                f"wrap a single turn as [history] to pass it"
            )
        if not history:
            raise ValueError(
                "search_fused requires a non-empty history; call search() for single-query "
                "retrieval rather than passing an empty history and getting it implicitly"
            )
        history_query = build_history_query(history)
        if len(history_query) > FUSED_HISTORY_MAX_CHARS:
            raise ValueError(
                f"history concatenation is {len(history_query)} characters, over the "
                f"{FUSED_HISTORY_MAX_CHARS} budget. It is refused rather than truncated: a "
                f"truncated history is a configuration that was never measured. Send fewer turns."
            )
        if not history_query:
            raise ValueError(
                "history contained no usable text after stripping speaker tags and blank turns"
            )
        return history_query


def _fused_rerank_pool(
    primary: _Legs, secondary: _Legs
) -> tuple[list[ScoredChunk], int, dict[str, float]]:
    """Nest the two variants' fusions, cap the pool and put each hit on the query's dense score.

    Returns the hits to rerank, the realised pool size before the cap, and the query's dense
    scores by chunk id.
    """

    def _inner(legs: _Legs) -> list[str]:
        scores = legs.fused()
        return sorted(scores, key=lambda cid: scores[cid], reverse=True)

    # Nested, not flat: contrast T1 found the two topologies indistinguishable on R@100 with
    # flat nominally ahead, but the arm that was MEASURED and won is the nested one. Shipping
    # the nominally better arm from a non-significant contrast is reading noise.
    outer = _rrf([_inner(primary), _inner(secondary)])
    ranked_ids = sorted(outer, key=lambda cid: outer[cid], reverse=True)
    realised_pool = len(ranked_ids)
    ranked_ids = ranked_ids[:FUSED_RERANK_POOL_CAP]

    # `primary` first so that where both variants surfaced a chunk, the hit carrying the
    # QUERY's cosine wins.
    by_id: dict[str, ScoredChunk] = {}
    for legs in (primary, secondary):
        for group in (legs.dense, legs.sparse, legs.learned):
            for hit in group:
                by_id.setdefault(hit.chunk.id, hit)
    dense_score = {h.chunk.id: h.score for h in primary.dense}
    hits = [_rescored(by_id[cid], dense_score.get(cid, by_id[cid].score)) for cid in ranked_ids]
    return hits, realised_pool, dense_score
