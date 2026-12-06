"""The trust layer: confidence + provenance + validity over retrieval, with calibrated abstention.

Semantic similarity answers "which memory looks most like the query"; it cannot answer "should
this memory still be believed". This module adds that second judgment as a pure post-processing
step over `HybridRetriever.search()`:

- every hit gets a verdict (one of `recall.types.Verdict`, for example ``ok``, ``superseded``,
  ``expired`` or ``low_confidence``) plus a calibrated confidence, provenance, and its validity
  window;
- a memory that is superseded or outside its validity window loses even with a top cosine:
  valid hits are ordered first (so a retrieved successor outranks the stale memory it replaced),
  and when NO valid hit remains the result is an explicit abstention with a reason;
- the abstention threshold comes from an exact, certified v2 generation binding. Without one,
  the default strict policy raises `TrustRefusal` before retrieval; only
  ``TrustPolicy.development()`` answers instead, marked ``degraded`` and ``calibrated=False``.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall import eval_clock
from recall.observability import METRICS
from recall.trust_verdicts import (  # noqa: F401  # re-exported: public names of this module
    _ANSI_SEQUENCE,
    MAX_REF_CHARS,
    abstain_reason,
    decision_state_for,
    is_trusted,
    marked_text,
    metadata_is_trusted,
    safe_ref,
    servable_hits,
    terminal_safe,
)

if TYPE_CHECKING:
    from recall.decision_ledger import DecisionLedger

from recall.calibration import Calibration
from recall.atomic_rescue import (
    ATOMIC_RESCUE_PLACEMENTS,
    RESCUE_PROTECTED_TOP,
    AtomicRescueArtifactError,
    AtomicRescueLineageError,
    atomic_rescue_when_missing,
    insert_atomic_rescue_dense,
    insert_atomic_rescue_fused,
    load_atomic_rescue_artifact,
    require_atomic_dependency,
    resolve_atomic_rescue_manifest,
)
from recall.dependency_invalidation import (
    DependencyProjection,
)
from recall.embedding_core import profile_lineage_mismatch
from recall.embeddings import Embedder, embed_query, embedding_profile_id
from recall.guards import DEFAULT_GAP_THRESHOLD
from recall.observability import get_logger
from recall.rerank import Reranker
from recall.retriever import (
    DEFAULT_CANDIDATE_K,
    DocumentExpansionPolicy,
    HybridRetriever,
    RetrievalCandidateTrace,
    StructuralExpansionPolicy,
    SuccessorExpansionPolicy,
    expand_retrieval_by_source,
    expand_retrieval_by_structure,
    expand_retrieval_by_successor,
)
from recall.scope import Scope, coerce_scope
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.store import EdgeCandidates, PgVectorStore
from recall.supersession import SupersessionGraph, place_graph_key, stored_supersession_graph
from recall.temporal_scope import is_out_of_scope, out_of_scope_result
from recall.support import calibration_coverage
from recall.unknown_terms import apply_unknown_term_gate, check_unknown_terms
from recall.trust_policy import (
    DEPENDENCY_MODES,
    CalibrationStatus,
    TrustFailureCode,
    TrustPolicy,
    TrustRefusal,
    TrustState,
    code_for_status,
    dependency_mode_from_env,
)
from recall.trust_gate import (  # noqa: F401  # re-exported: tests and benchmarks import _verdict here
    _UNCALIBRATED,
    _record_metrics,
    _verdict,
    evaluate,
    order_promoted,
    resolve_successor,
)
from recall.types import (
    RetrievalResult,
    ScoredChunk,
    TrustedResult,
)

_log = get_logger("trust")


#: Embedder names already warned about, so a long-running process says this once per model rather
#: than once per query. Not thread-guarded: a duplicate warning under a race is harmless, a lock in
#: the retrieval hot path is not.
_WARNED_UNCALIBRATED: set[str] = set()

#: Store types already warned about for a point-in-time query they can only half-answer. Same
#: once-per-process, unguarded rationale as `_WARNED_UNCALIBRATED`.
_WARNED_NO_EDGE_DATES: set[str] = set()

#: What a successor the caller's source policy may not read is replaced with. The same spelling
#: as `recall.records.WITHHELD`, which withholds the same name in the records API; a test pins
#: the two together rather than importing across the layers.
_WITHHELD = "<withheld>"



def _without_non_finite_dense(result: RetrievalResult) -> RetrievalResult:
    """``result`` minus any dense hit whose cosine is not a finite number.

    pgvector returns a NaN distance for a zero-norm vector, and NaN compares False with every
    threshold, so the gate would read such a hit as having CLEARED it and serve it as ``ok``. A
    hit with no defined similarity is not a retrieval, so it leaves the pool before any verdict.
    Only ``dense_cosine`` scores are compared against the threshold, so only they are checked.
    """
    kept = [
        hit
        for hit in result.hits
        if getattr(hit, "score_kind", "dense_cosine") != "dense_cosine"
        or math.isfinite(hit.score)
    ]
    if len(kept) == len(result.hits):
        return result
    METRICS.increment("recall_non_finite_dense_scores_total", value=len(result.hits) - len(kept))
    return replace(result, hits=kept)


def _withhold_unauthorized_names(
    trusted: TrustedResult,
    security_policy: SourceSecurityPolicy,
    access_context: AccessContext,
    collided: frozenset[str] = frozenset(),
) -> TrustedResult:
    """Replace each successor or dependency the caller may not read with `_WITHHELD`.

    The supersession graph and the dependency projection are the whole tenant's, so a successor
    or a (possibly transitive) dependency can live under a prefix the caller's policy excludes,
    and its name would reach the caller in ``superseded_by``, in ``invalidation`` and in the
    abstention reason. The verdicts stay as they are: the memory is still not current, and saying
    so does not need the other document's name.

    The policy decides on the root-relative file, as `recall.records` does. A path two roots hold
    is keyed in the supersession graph by its absolute source, which no rule is written against;
    such a key is mapped back through the hits' own sources, and withheld when it cannot be.
    """
    file_of_source = {
        hit.chunk.source: str(hit.chunk.metadata.get("file") or hit.chunk.source)
        for hit in trusted.hits
    }

    def denied(key: str) -> bool:
        file = place_graph_key(key, file_of_source, collided)
        return file is None or not security_policy.decide(file, access_context).allowed

    changed = False
    hits = []
    for hit in trusted.hits:
        successor = hit.validity.superseded_by
        if successor and denied(successor):
            hit = replace(hit, validity=replace(hit.validity, superseded_by=_WITHHELD))
            changed = True
        invalidation = hit.invalidation
        if invalidation is not None:
            dependency = _WITHHELD if denied(invalidation.dependency) else invalidation.dependency
            path = tuple(_WITHHELD if denied(node) else node for node in invalidation.path)
            if dependency != invalidation.dependency or path != invalidation.path:
                hit = replace(hit, invalidation=replace(invalidation, dependency=dependency, path=path))
                changed = True
        hits.append(hit)
    if not changed:
        return trusted
    # Abstained means no hit is `ok`, so the reason `evaluate` built from the non-ok hits is
    # rebuilt from all of them, now carrying the withheld name.
    reason = abstain_reason(hits) if trusted.abstained else trusted.reason
    return replace(trusted, hits=hits, reason=reason)


class _RequestQueryMemo:
    """One trusted search's view of the embedder: each distinct query text is embedded once.

    Document, structural and successor expansion each call `search` again with the SAME query
    text, and every call embedded it again: up to five provider round trips for one hosted
    search, and a fresh (not always identical, for a provider that is not deterministic) vector
    each time. The memo lives for one `_trusted_search` call and is handed only to the retriever
    it builds, whose expansions reuse it; everything else is delegated to the wrapped embedder.
    """

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self._vectors: dict[str, list[float]] = {}

    def embed_query(self, text: str) -> list[float]:
        vector = self._vectors.get(text)
        if vector is None:
            vector = self._vectors[text] = embed_query(self._inner, text)
        return list(vector)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _warn_no_edge_dates(store_type: str) -> None:
    """A `known_as_of` query on a store that cannot date its supersession edges.

    The caller asked what was true at a past instant and gets a HALF answer: hits are rewound by
    write time, but supersession is not, so a memory can read as `superseded` by a document that
    did not exist at that instant. Degrading silently would be worse than the AttributeError it
    replaced, because a wrong answer arrives looking like a right one.
    """
    if store_type in _WARNED_NO_EDGE_DATES:
        return
    _WARNED_NO_EDGE_DATES.add(store_type)
    _log.warning(
        "%s exposes no supersession_all(), so known_as_of rewinds hits but NOT supersession "
        "edges: a hit may read as superseded by a document that did not exist at that instant.",
        store_type,
    )


def _warn_uncalibrated(embedder_name: str) -> None:
    """Say plainly that this model has no calibration, and that strict mode will refuse it.

    The measurement below dates from when the untuned floor gated abstention. It no longer does:
    strict mode refuses a missing calibration and development mode voids every verdict, so the
    floor only reaches the retriever's gap warning. The measurement still explains why no
    constant can stand in for a calibration.

    `DEFAULT_GAP_THRESHOLD` is an ABSOLUTE cosine, and cosine levels are a property of how a model
    was trained, not a comparable quantity across models. Measured over two corpora and three
    embedders (2 x 3 conditions, n=100 and n=775): the default sits at the **0th percentile** of
    five of those six top-1 distributions and at the **16th** of the sixth. It is therefore inert
    for most models and, for one, discards roughly a sixth of all queries into empty retrieval —
    which the answerer turns into a refusal and the caller reads as a wrong answer, with nothing
    anywhere reporting a misconfiguration.

    Worse, the failure is invisible on the DEFAULT embedder: bge-small's observed minimum is 0.63,
    well above the 0.50 floor, so the shipped combination never trips it. Only a user who changes
    embedder is exposed, and they get no signal at all.

    Four replacements were measured and none survived (per-query percentile, score gap, corpus
    quantile on real queries, corpus quantile derived from self-queries at index time). Every one
    is a monotone function of the same score, and the score does not always order the classes
    correctly. So this does not silently pick a different constant — it says which model is
    unmeasured and points at generation-bound calibration, and lets the caller decide.
    """
    if embedder_name in _WARNED_UNCALIBRATED:
        return
    _WARNED_UNCALIBRATED.add(embedder_name)
    _log.warning(
        "no calibration found for embedder %r: the strict policy refuses with "
        "CALIBRATION_MISSING, and development mode returns every hit unverified with no "
        "abstention. The UNTUNED default cosine floor %.2f only sets the gap warning, and it is "
        "not comparable across embedders (measured: 0th percentile of five top-1 distributions, "
        "16th of a sixth). Run `recall calibration calibrate --generation G --queries FILE "
        "--publish` for the active tenant generation to bind a certified threshold.",
        embedder_name,
        DEFAULT_GAP_THRESHOLD,
    )


def _with_stage_ms(trusted: TrustedResult, stage: str, started: float) -> TrustedResult:
    """``trusted`` with ``stage`` timed from ``started`` to now, in milliseconds (3 decimals)."""
    stage_ms = dict(trusted.diagnostics.stage_ms)
    stage_ms[stage] = round((time.perf_counter() - started) * 1000.0, 3)
    return replace(trusted, diagnostics=replace(trusted.diagnostics, stage_ms=stage_ms))


def _degraded(
    trusted: TrustedResult, failure_code: TrustFailureCode, *, calibration_missing: bool
) -> TrustedResult:
    """Mark a development-mode result degraded; with no calibration, void every verdict too.

    The reasons are stated where `_trusted_search` calls this for the served result. The
    candidate trace is degraded the same way, so both go through here.
    """
    trusted = replace(
        trusted,
        trust_state=TrustState.DEGRADED.value,
        failure_code=failure_code.value,
    )
    if not calibration_missing:
        return trusted
    unverified = [replace(hit, verdict="unverified") for hit in trusted.hits]
    return replace(
        trusted,
        hits=unverified,
        abstained=False,
        reason="",
        decision_state=decision_state_for(unverified, gap_warning=trusted.gap_warning),
    )


def _trusted_search(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    k: int = 5,
    source: str | None = None,
    scope: Scope | None = None,
    calibration: Calibration | None = None,
    reranker: Reranker | None = None,
    now: datetime | None = None,
    known_as_of: datetime | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    retrieval_profile: str = "legacy",
    index_generation: str = "legacy",
    policy: TrustPolicy | None = None,
    document_expansion: DocumentExpansionPolicy | None = None,
    structural_expansion: StructuralExpansionPolicy | None = None,
    successor_expansion: SuccessorExpansionPolicy | None = None,
    dependency_mode: str | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    env: Mapping[str, str] | None = None,
    pre_trust_transform: Callable[[RetrievalResult], RetrievalResult] | None = None,
    candidate_trace_callback: (
        Callable[[RetrievalCandidateTrace, TrustedResult, Calibration], None] | None
    ) = None,
    _generation_snapshot: bool = True,
) -> TrustedResult:
    """The implementation of `trusted_search`, minus the decision-ledger wrapper.

    The generation-snapshot recursion below re-enters HERE, not the public function, so one call
    is witnessed once: the wrapper records the final outcome, and an inner retry or snapshot
    re-entry never writes a record of its own.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if security_policy is not None:
        if access_context is None:
            raise ValueError("access_context is required when security_policy is configured")
        store_tenant = getattr(store, "tenant", None)
        if isinstance(store_tenant, str) and store_tenant != access_context.tenant:
            raise PermissionError("access context tenant does not match the serving store")
        requested_scope = coerce_scope(scope, source)
        scope = security_policy.constrain_scope(requested_scope, access_context)
        source = None
        # The expansion helpers issue narrower source queries by themselves. A successor edge can
        # name a source outside the caller's authorized prefixes, so policy constrained searches
        # disable those optional expansions until they can carry the same hard scope explicitly.
        document_expansion = None
        structural_expansion = None
        successor_expansion = None
    snapshot = getattr(store, "snapshot", None)
    if _generation_snapshot and callable(snapshot):
        with snapshot():
            return _trusted_search(
                store,
                embedder,
                query,
                k=k,
                source=source,
                scope=scope,
                calibration=calibration,
                now=now,
                known_as_of=known_as_of,
                reranker=reranker,
                candidate_k=candidate_k,
                retrieval_profile=retrieval_profile,
                index_generation=index_generation,
                policy=policy,
                document_expansion=document_expansion,
                structural_expansion=structural_expansion,
                successor_expansion=successor_expansion,
                dependency_mode=dependency_mode,
                security_policy=security_policy,
                access_context=access_context,
                env=env,
                pre_trust_transform=pre_trust_transform,
                candidate_trace_callback=candidate_trace_callback,
                _generation_snapshot=False,
            )
    # single fallback resolution: the retriever's gap threshold and the verdict threshold must
    # always come from the same calibration (or the same uncalibrated default)
    #
    # Generation stores resolve through the tenant-scoped database repository. Legacy JSON is
    # deliberately never auto-loaded: it has no tenant, generation, pipeline, corpus, or labelled
    # query-set binding and therefore cannot establish that its threshold applies here.
    active_policy = policy or TrustPolicy()
    environment_source = os.environ if env is None else env
    calibration_id: str | None = None
    calibration_status = (
        CalibrationStatus.LEGACY_UNBOUND if calibration is not None else CalibrationStatus.MISSING
    ).value
    query_set_digest: str | None = None
    generation_binding: dict[str, str] | None = None
    configured_dependency_mode = dependency_mode
    if configured_dependency_mode is None:
        mode_reader = getattr(store, "dependency_invalidation_mode", None)
        configured_dependency_mode = mode_reader() if callable(mode_reader) else None
    if configured_dependency_mode is None:
        configured_dependency_mode = dependency_mode_from_env(environment_source)
    elif configured_dependency_mode not in DEPENDENCY_MODES:
        raise ValueError("dependency_mode must be 'off' or 'enforce'")
    dependency_projection: DependencyProjection | None = None
    dependency_failure: TrustFailureCode | None = None
    # A dependency fault must be distinguishable from a calibration verdict. Reading the binding
    # and resolving the artifact both touch the database, so a failure in either is
    # DEPENDENCY_UNAVAILABLE ("the gate could not run") and never CALIBRATION_MISSING ("the gate
    # ran and found nothing"). Collapsing the two would tell an operator to go and calibrate
    # while the real fault was an unreachable control plane.
    try:
        binding_reader = getattr(store, "generation_binding", None)
        if callable(binding_reader):
            generation_binding = binding_reader()
        else:
            # Legacy stores predate the generation_binding hook but still expose the tenant and
            # active generation directly. Preserve those identities on TrustedResult so
            # downstream projections, especially durable evidence cards, remain tenant-bound
            # instead of falling back to the synthetic "legacy" tenant.
            generation_binding = {
                key: value
                for key, value in (
                    ("tenant_id", getattr(store, "tenant", None)),
                    ("generation_id", getattr(store, "generation_id", None)),
                )
                if isinstance(value, str) and value
            }
        resolver = getattr(store, "resolve_calibration", None)
        if calibration is None and callable(resolver):
            resolution = resolver()
            calibration_status = resolution.status.value
            artifact = resolution.artifact
            if artifact is not None:
                calibration = artifact.runtime
                calibration_id = artifact.calibration_id
                query_set_digest = artifact.query_set_digest
        elif calibration is None:
            _warn_uncalibrated(embedding_profile_id(embedder))
    except TrustRefusal:
        raise
    except Exception as exc:  # BROAD-CATCH: fail-closed
        binding = generation_binding or {}
        raise TrustRefusal(
            code=TrustFailureCode.DEPENDENCY_UNAVAILABLE,
            calibration_status=calibration_status,
            tenant_id=binding.get("tenant_id") or getattr(store, "tenant", None),
            generation_id=binding.get("generation_id"),
        ) from exc

    if configured_dependency_mode == "enforce":
        try:
            projection_reader = getattr(store, "dependency_projection", None)
            if callable(projection_reader):
                dependency_projection = projection_reader(as_of=now, known_as_of=known_as_of)
            else:
                from recall.current_state import project_current_state

                state_projection = project_current_state(store, as_of=now, known_as_of=known_as_of)
                dependency_projection = state_projection.dependency_projection
        except Exception as exc:  # BROAD-CATCH: fail-closed
            # A read that raised is an outage, like the binding read above, and refuses under
            # every policy; only a projection that is absent means the graph is not built yet.
            _log.warning("dependency invalidation projection unavailable: %s", type(exc).__name__)
            binding = generation_binding or {}
            raise TrustRefusal(
                code=TrustFailureCode.DEPENDENCY_UNAVAILABLE,
                calibration_status=calibration_status,
                tenant_id=binding.get("tenant_id") or getattr(store, "tenant", None),
                generation_id=binding.get("generation_id"),
                calibration_id=calibration_id,
                pipeline_fingerprint=binding.get("pipeline_fingerprint"),
                corpus_fingerprint=binding.get("corpus_fingerprint"),
                query_set_digest=query_set_digest,
            ) from exc
        if dependency_projection is None:
            dependency_failure = TrustFailureCode.DEPENDENCY_GRAPH_NOT_READY
            if active_policy.strict:
                METRICS.increment("recall_dependency_strict_refusals_total")
        else:
            METRICS.increment(
                "recall_dependency_projection_edges_total", value=len(dependency_projection.edges)
            )
            METRICS.increment(
                "recall_dependency_projection_diagnostics_total",
                value=len(dependency_projection.diagnostics),
            )
            for diagnostic in dependency_projection.diagnostics:
                if diagnostic.kind == "unresolved_dependency":
                    METRICS.increment("recall_dependency_unresolved_total")
                elif diagnostic.kind == "dependency_cycle":
                    METRICS.increment("recall_dependency_cycles_total")

    # THE GATE. It sits here, above `retriever.search(...)`, and that position is the whole
    # guarantee: a refusal raised before any `query_dense` call cannot leak corpus bytes, because
    # none were ever fetched. Placing it after retrieval and filtering the payload would have
    # left a sanitiser that someone eventually forgets to call.
    #
    # THE MODEL CHECK COMES FIRST, and outranks every calibration verdict, because a cosine
    # between vectors from two different models is not a small error to be flagged: it is not a
    # similarity at all. A threshold certified for one model says nothing about the other's
    # numbers, so reporting `certified` beside them would be the gate asserting precisely what it
    # cannot know.
    #
    # ⛔ Measured 2026-08-20 on the serving host before this existed: a server running `voyage:voyage-4`
    # against a `bge-large` generation returned `trust_state: trusted`, `failure_code: null`, and
    # bound a certified calibration — because both models emit 1024 dimensions, so the only check
    # that ran was the dimension one. `check_enterprise_readiness` compares these two, but only
    # `if control_plane is not None`, and a stdio server has none; its sibling check on the
    # calibration's identity is documented in `recall_mcp/server_lifespan.py` as unreachable from startup.
    # Nothing on that path compared the model at all.
    #
    # The PROFILE is compared too, because name and dimension cannot separate two profiles of one
    # model: `voyage-4-v1` and `voyage-4-retrieval-v1` are both `voyage:voyage-4` at 1024, one
    # sending Voyage an `input_type` and one not. A generation that recorded no profile (every
    # legacy build) is compared on name and dimension only, as before.
    binding = generation_binding or {}
    expected_model = binding.get("embedder_model")
    expected_dim = binding.get("embedder_dimension")
    profile_mismatch = profile_lineage_mismatch(
        embedder,
        binding.get("embedder_profile_id"),
        binding.get("embedder_profile_fingerprint"),
    )
    model_mismatch = (
        (expected_model is not None and str(getattr(embedder, "name", "")) != expected_model)
        or (expected_dim is not None and str(getattr(embedder, "dim", "")) != expected_dim)
        or profile_mismatch is not None
    )
    if model_mismatch:
        # `embedder.name` against the manifest's `model`, which is the SAME comparison
        # `CalibrationRepository.calibrate` makes before it will fit a threshold at all. Using
        # `embedding_profile_id` against `model` would be wrong: it returns a registered profile
        # id when one exists and the bare name otherwise, so it does not spell what the manifest
        # stores there. Against the recorded PROFILE it is right, and `profile_lineage_mismatch`
        # uses it, because that is the value the build records as `profile_id`.
        #
        # Deliberately NOT raising or counting here: the existing block below already does both,
        # and doing it twice would double-count `recall_degraded_searches_total` and give the
        # refusal two exit points to keep in step.
        _log.warning(
            "runtime embedder %r does not match generation %r, which was built with %r at "
            "dimension %s (%s); cosines from two encoders are not comparable and no threshold "
            "applies",
            getattr(embedder, "name", "?"),
            binding.get("generation_id"),
            expected_model,
            expected_dim,
            profile_mismatch or "model or dimension differs",
        )
        # Degraded mode still answers, but it must not APPLY a threshold fitted for another
        # model, nor name the artifact as if it had. `calibration_status` is deliberately left as
        # the repository reported it: "certified" beside `LINEAGE_MISMATCH` is the honest pair of
        # facts, i.e. a certified artifact does exist for this generation and the runtime embedder
        # is not the one it was fitted for. `TrustedResult.calibrated` stays False regardless,
        # because it requires a non-null `calibration_id` AND `trust_state == "trusted"`, and this
        # path clears the first and degrades the second.
        calibration = None
        calibration_id = None
    # The sparse leg's counterpart: the generation's `tsv` was stemmed by a server whose stemmer
    # this one does not share (PostgreSQL 19 changed eight), so a query's lexemes can miss chunks
    # the build indexed, and the calibrated threshold was fitted on the other stemmer's ranking.
    # Both keys or neither: a generation built before the probe carries neither and compares equal.
    stemmer_drift = binding.get("fts_stemmer_probe") != binding.get("fts_server_stemmer_probe")
    if stemmer_drift:
        _log.warning(
            "generation %r stored its full-text lexemes under a different stemmer than this "
            "PostgreSQL server uses; rebuild the generation on this server",
            binding.get("generation_id"),
        )
        calibration = None
        calibration_id = None

    failure_code = dependency_failure or code_for_status(calibration_status)
    if model_mismatch or stemmer_drift:
        failure_code = TrustFailureCode.LINEAGE_MISMATCH
    if failure_code is not None:
        # `binding` is the one hoisted above for the model check; it is the same expression this
        # line used to recompute.
        # No active generation outranks any calibration verdict, and for the same reason
        # `tenant_readiness` checks it first: telling an operator to recalibrate against a
        # generation that does not exist is useless advice. The two call sites must agree, or the
        # readiness endpoint and the search path would name different faults for one cause.
        if not binding.get("generation_id"):
            failure_code = TrustFailureCode.INDEX_NOT_READY
        if active_policy.strict:
            raise TrustRefusal(
                code=failure_code,
                calibration_status=calibration_status,
                tenant_id=binding.get("tenant_id") or getattr(store, "tenant", None),
                generation_id=binding.get("generation_id"),
                calibration_id=calibration_id,
                pipeline_fingerprint=binding.get("pipeline_fingerprint"),
                corpus_fingerprint=binding.get("corpus_fingerprint"),
                query_set_digest=query_set_digest,
            )
        METRICS.increment("recall_degraded_searches_total", code=failure_code.value)
    cal = calibration or _UNCALIBRATED
    effective = coerce_scope(scope, source)
    dense_transform: Callable[[list[float], list[ScoredChunk]], list[ScoredChunk]] | None = None
    post_fusion_transform: (
        Callable[[list[float], list[ScoredChunk], list[ScoredChunk]], list[ScoredChunk]] | None
    ) = None
    atomic_mode = environment_source.get("RECALL_ATOMIC_RESCUE_MODE", "off").strip().lower()
    if atomic_mode not in {"off", "shadow", "active"}:
        raise AtomicRescueArtifactError("RECALL_ATOMIC_RESCUE_MODE is invalid")
    atomic_placement = (
        environment_source.get("RECALL_ATOMIC_RESCUE_PLACEMENT", "dense").strip().lower()
    )
    if atomic_placement not in ATOMIC_RESCUE_PLACEMENTS:
        raise AtomicRescueArtifactError("RECALL_ATOMIC_RESCUE_PLACEMENT is invalid")
    when_missing = atomic_rescue_when_missing(environment_source)
    # Why the rescue was not applied under `skip`; empty when it was, or when it was not asked for.
    atomic_skipped = ""
    # A scope a bare `source=` can express: the retrieval dispatch below and the atomic rescue
    # gate must agree on this, so it is written once.
    source_only_scope = (
        effective.folder is None
        and effective.facet is None
        and effective.source_prefixes is None
        and effective.security_policy_digest is None
    )
    atomic_scope_is_empty = (
        source_only_scope
        and effective.source is None
        and security_policy is None
        and access_context is None
    )
    atomic_applies = atomic_mode == "active" and atomic_scope_is_empty
    if atomic_applies and failure_code is None and calibration_id is not None:
        # A certified inventory of at most five chunks has no sixth parent to rescue. Count the
        # actual bound corpus inside its snapshot, since a dense shortlist can omit stored rows.
        counter = getattr(store, "count", None)
        bounded = getattr(store, "count_up_to", None)
        corpus_size = None
        if callable(counter):
            corpus_size = bounded(RESCUE_PROTECTED_TOP + 1) if callable(bounded) else counter()
        atomic_applies = not (
            isinstance(corpus_size, int)
            and not isinstance(corpus_size, bool)
            and 0 <= corpus_size <= RESCUE_PROTECTED_TOP
        )
    if atomic_applies:
        artifact_root = environment_source.get(
            "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT", ""
        ).strip()
        generation_id = binding.get("generation_id")
        if not artifact_root or not generation_id:
            raise AtomicRescueArtifactError(
                "active atomic rescue requires an artifact root and generation identity"
            )
        if when_missing == "skip":
            # Configuration errors a build cannot fix, so `skip` must not hide them: the root must be
            # absolute, and without the `atomic` packages no artifact can ever be built or loaded.
            if not Path(artifact_root).expanduser().is_absolute():
                raise AtomicRescueArtifactError("RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT must be an absolute path")
            require_atomic_dependency()
        if when_missing == "skip" and calibration_id is None:
            # No calibration resolved (development trust over a STALE or missing one): an artifact
            # is keyed by one, so there is nothing to load, and the search answers as with the rescue
            # off, as it would without this setting's rescue.
            atomic_skipped = "uncalibrated"
        else:
            # A store keys its artifacts by generation and calibration and names the path itself (a
            # lite store's calibration can change while its corpus does not, and so can a PostgreSQL
            # one's); a store without the method uses the generation alone.
            store_manifest = getattr(store, "atomic_rescue_manifest", None)
            manifest = (
                store_manifest(artifact_root, generation_id, calibration_id)
                if callable(store_manifest)
                else resolve_atomic_rescue_manifest(artifact_root, generation_id)
            )
            try:
                artifact = load_atomic_rescue_artifact(manifest)
                artifact.assert_lineage(
                    generation_id=generation_id,
                    calibration_id=calibration_id,
                    pipeline_fingerprint=binding.get("pipeline_fingerprint"),
                    corpus_fingerprint=binding.get("corpus_fingerprint"),
                    embedder=embedder,
                )
            except AtomicRescueArtifactError as exc:
                if when_missing != "skip":
                    raise
                # The artifact for this generation and calibration is not usable yet (a promotion or
                # recalibration the builder has not caught up with): answer as with the rescue off.
                if isinstance(exc, AtomicRescueLineageError):
                    atomic_skipped = "lineage"
                elif not manifest.is_file() and not manifest.parent.exists():
                    atomic_skipped = "missing"
                else:
                    atomic_skipped = "damaged"
        scored_loader = getattr(store, "scored_chunk_by_id", None)
        parent_cosines = getattr(store, "cosines_for", None)
        if not callable(scored_loader) or not callable(parent_cosines):
            raise AtomicRescueArtifactError(
                "active atomic rescue store lacks generation-bound parent loading"
            )

        one_query = getattr(store, "scored_chunk_for_query", None)

        def parent_loader(
            query_vector: list[float], dense: list[ScoredChunk]
        ) -> Callable[[str, float], ScoredChunk | None]:
            """Load the rescued parent scored by ITS OWN chunk cosine, never the view's.

            The selection score is the cosine of a short view, and a view that matches the query
            scores above its whole chunk. `evaluate` puts every hit clearing the certified
            threshold ahead of the rest, and that threshold was fitted on chunk cosines, so a view
            score let the rescue jump the top five and turned abstentions into answers: measured
            2026-09-23 on the memory tenant, 8 of 103 dev queries per placement
            (`docs/preregistrations/2026-09-23-atomizer-production-rollout.md`).

            A parent already in the dense candidates is returned from there: dense search scored it
            against this same query vector with the same formula, so a database round trip would
            return the same hit. Otherwise one query fetches the parent and its cosine together.
            Both only save time; neither changes a rank or a score.
            """

            known = {hit.chunk.id: hit for hit in dense}

            def load(chunk_id: str, view_score: float) -> ScoredChunk | None:
                del view_score
                if chunk_id in known:
                    return known[chunk_id]
                if callable(one_query):
                    fetched: ScoredChunk | None = one_query(chunk_id, list(query_vector))
                    return fetched
                cosine = parent_cosines([chunk_id], list(query_vector)).get(chunk_id)
                if cosine is None:
                    return None
                loaded: ScoredChunk | None = scored_loader(chunk_id, cosine)
                return loaded

            return load

        if atomic_placement == "fused":

            def post_fusion_transform(
                query_vector: list[float], dense: list[ScoredChunk], ranked: list[ScoredChunk]
            ) -> list[ScoredChunk]:
                return insert_atomic_rescue_fused(
                    artifact, query_vector, dense, ranked, parent_loader(query_vector, dense)
                )

        else:

            def dense_transform(
                query_vector: list[float], dense: list[ScoredChunk]
            ) -> list[ScoredChunk]:
                return insert_atomic_rescue_dense(
                    artifact,
                    query_vector,
                    dense,
                    parent_loader(query_vector, dense),
                )

    if atomic_skipped:
        dense_transform = post_fusion_transform = None
    from recall.compiled_graph.search import compiled_graph_step

    graph_transform, graph_outcome = compiled_graph_step(
        store, embedder, environment_source, scope_is_empty=atomic_scope_is_empty
    )
    query_embedder = _RequestQueryMemo(embedder)
    retriever = HybridRetriever(
        store,
        query_embedder,  # delegates the whole Embedder surface
        reranker=reranker,
        gap_threshold=cal.threshold,
        candidate_k=candidate_k,
        retrieval_profile=retrieval_profile,
        index_generation=index_generation,
        dense_transform=dense_transform,
        post_fusion_transform=post_fusion_transform,
        graph_transform=graph_transform,
        env=env,
    )
    # Legacy call shape unless the scope says something a `source=` could not, for the reason
    # `HybridRetriever._retrieve_legs` gives about stores: a retriever here is DUCK-TYPED, several
    # test doubles and downstream adapters implement `search(query, k, source)`, and sending a new
    # keyword on every unscoped query would break them all for callers who asked for nothing.
    # Keys are added only when they carry something, for the same reason.
    captured_candidate_traces: list[RetrievalCandidateTrace] = []
    search_kwargs: dict[str, Any] = (
        {"source": effective.source} if source_only_scope else {"scope": effective}
    )
    if candidate_trace_callback is not None:
        search_kwargs["candidate_trace_callback"] = captured_candidate_traces.append
    result = retriever.search(query, k=k, **search_kwargs)
    # The expansions below hand `retriever.search` a SOURCE and no scope, which looks like a leak
    # and is not: each one re-queries inside a document the scoped search already returned, so it
    # is strictly narrower than the scope rather than outside it. Re-applying the folder there
    # would be redundant, and passing both would hit the deliberate "not both" refusal.
    if document_expansion is not None:
        result = expand_retrieval_by_source(result, retriever.search, document_expansion)
    if structural_expansion is not None:
        result = expand_retrieval_by_structure(result, retriever.search, structural_expansion)
    # ONE call when the candidates are needed: `supersession_all()` returns edges and their
    # dates from a single validated scan, so they cannot describe different scans. Read
    # defensively: `store` is duck-typed in
    # several places (tests and downstream adapters implement only the read surface they need),
    # and a store without the method degrades to exactly the pre-change behaviour.
    #
    # The GRAPH where the store has one (every shipped store does): the same scan with each
    # claimant's validity window, so a successor hides its predecessor only while it is itself
    # valid at the evaluation instant, and with each file keyed by its root as well as its path.
    supersession: dict[str, str] | SupersessionGraph = {}
    unresolved: frozenset[str] = frozenset()
    edge_candidates: EdgeCandidates | None = None
    evaluation_now = now or datetime.now(UTC)

    def _read_edges() -> tuple[dict[str, str] | SupersessionGraph, frozenset[str], EdgeCandidates | None]:
        graph = stored_supersession_graph(store)
        fetch_all = getattr(store, "supersession_all", None) if known_as_of is not None else None
        if graph is not None:
            return graph, frozenset(), None
        if fetch_all is not None:
            return fetch_all()  # type: ignore[no-any-return]
        if known_as_of is not None:
            _warn_no_edge_dates(type(store).__name__)
        edges, unresolved_files = store.supersession()
        return edges, unresolved_files, None

    edges_read = False
    if result.hits:
        supersession, unresolved, edge_candidates = _read_edges()
        edges_read = True
    if successor_expansion is not None:
        # AFTER the edges are read and BEFORE `evaluate`, which is the only window where both
        # facts are in hand: the supersession map already says which hits are about to be demoted,
        # and nothing has been verdicted yet, so a single `evaluate` still sees the whole pool.
        # Expanding after `evaluate` would mean verdicting twice and reconciling two results.
        def _resolve(file: str) -> str | None:
            """The successor `_verdict` is about to find, or None where it will find none."""
            # An ambiguous edge resolves to `ambiguous_supersession` there rather than to a
            # successor, so fetching for it here would pull in a document the trust layer is
            # about to refuse to use. `not_yet_known` is deliberately NOT mirrored: it wins over
            # `superseded` per-hit, so this may fetch for a hit replayed before its own write.
            # That costs one scoped search and cannot change a verdict, which is the right side
            # to err on while the cheaper check is the one that would need the hit dates.
            if isinstance(supersession, SupersessionGraph):
                # A file two roots hold names no one document, so there is nothing to fetch.
                if file in supersession.unresolved or file in supersession.collided:
                    return None
                return supersession.successor(file, now=evaluation_now, known_as_of=known_as_of)
            if file in unresolved:
                return None
            return resolve_successor(file, supersession, edge_candidates, known_as_of)

        result = expand_retrieval_by_successor(
            result, retriever.search, _resolve, successor_expansion
        )
    if pre_trust_transform is not None:
        # This is the bounded orchestration seam for callers that must assemble a final candidate
        # context before trust evaluation. The transform sees RetrievalResult, never TrustedResult,
        # so graph expansion cannot accidentally treat untrusted evidence as already cleared.
        result = pre_trust_transform(result)
    # Last, so a transform cannot add back what this removes.
    result = _without_non_finite_dense(result)
    if result.hits and not edges_read:
        # Retrieval found nothing, so no edges were read, and the transform supplied the pool:
        # without them every hit it added would be judged as never superseded.
        supersession, unresolved, edge_candidates = _read_edges()
    # One set of verdict inputs for the served pool and the candidate trace below, so the two
    # can never be judged under different rules.
    verdict_inputs: dict[str, Any] = dict(
        supersession=supersession,
        calibration=calibration,
        now=evaluation_now,
        unresolved=unresolved,
        known_as_of=known_as_of,
        edge_candidates=edge_candidates,
        calibration_id=calibration_id,
        calibration_status=calibration_status,
        generation_binding=generation_binding,
        query_set_digest=query_set_digest,
        dependency_projection=dependency_projection,
        dependency_mode=configured_dependency_mode,
        record_metrics=False,
    )
    collided = frozenset(getattr(supersession, "collided", ())) | frozenset(
        getattr(dependency_projection, "collided", ())
    )
    trust_started = time.perf_counter()
    trusted = evaluate(result, **verdict_inputs)
    trusted = replace(trusted, calibration_coverage=calibration_coverage(store, calibration_id))
    trusted = _with_stage_ms(trusted, "trust_evaluation", trust_started)
    if atomic_skipped:
        trusted = replace(trusted, diagnostics=replace(trusted.diagnostics, atomic_rescue_skipped=atomic_skipped))
    if graph_outcome.note:
        trusted = replace(trusted, diagnostics=replace(trusted.diagnostics, compiled_graph=graph_outcome.note))
    if successor_expansion is not None and successor_expansion.ordering != "pool":
        # `result` is the POST-expansion pool and is still in pool order here, which is exactly
        # what `order_promoted` needs and what `trusted.hits` no longer carries.
        trusted = order_promoted(
            trusted,
            {hit.chunk.id: index for index, hit in enumerate(result.hits)},
            successor_expansion.ordering,
        )
    if security_policy is not None and access_context is not None:
        trusted = _withhold_unauthorized_names(trusted, security_policy, access_context, collided)
    # After every verdict `evaluate` can give and before degradation, which overwrites verdicts:
    # a question naming a term the memory never contained cannot be answered by any hit, whatever
    # its score. A store that cannot answer the vocabulary question is reported, not changed.
    unknown_term_check = check_unknown_terms(store, query, environment_source, scope=effective)
    trusted = apply_unknown_term_gate(trusted, unknown_term_check)
    # Preserve evaluate's counting semantics, but count the vocabulary-adjusted decision
    # once. The existing development degradation below remains outside those counters.
    _record_metrics(trusted)
    if failure_code is not None:
        # Development degradation. Reached only when the policy explicitly allows it, since
        # strict already raised above. The result is ALWAYS marked degraded and is never
        # `calibrated`, whichever branch `_degraded` takes.
        #
        # With no calibration at all, no threshold exists: the trust system is genuinely
        # unavailable. Every verdict is overwritten rather than adjusted, because the ones
        # `evaluate` just computed came from `_UNCALIBRATED`'s 0.50 floor, so `ok` would mean
        # "cleared a threshold nobody chose". `abstained` is forced False for the mirror reason:
        # abstaining is itself a trustworthy decision, and no gate licensed it.
        trusted = _degraded(trusted, failure_code, calibration_missing=calibration is None)
        # The other branch: the CALLER passed an explicit `Calibration`. A threshold exists and
        # the caller chose it deliberately, so the verdicts `evaluate` produced are meaningful
        # and are left alone — this is the path every abstention benchmark measures, and blanking
        # it would make "does RE-call abstain correctly" unmeasurable. What the caller does NOT
        # get is a trust claim: the artifact is not certified-bound to this tenant and
        # generation, so `trust_state` stays `degraded` and `calibrated` stays False. Strict mode
        # refuses this case outright, so it can never reach a production serving path.
    if candidate_trace_callback is not None:
        if len(captured_candidate_traces) != 1:
            raise RuntimeError("candidate trace capture did not produce exactly one trace")
        candidate_trace = captured_candidate_traces[0]
        # The callback gets the filtered trace too, so its candidate ids match the trust result.
        candidate_trace = replace(
            candidate_trace, result=_without_non_finite_dense(candidate_trace.result)
        )
        candidate_trace_started = time.perf_counter()
        candidate_trusted = evaluate(candidate_trace.result, **verdict_inputs)
        if security_policy is not None and access_context is not None:
            candidate_trusted = _withhold_unauthorized_names(
                candidate_trusted, security_policy, access_context, collided
            )
        candidate_trusted = apply_unknown_term_gate(candidate_trusted, unknown_term_check)
        if failure_code is not None:
            candidate_trusted = _degraded(
                candidate_trusted, failure_code, calibration_missing=calibration is None
            )
        candidate_trusted = _with_stage_ms(
            candidate_trusted, "source_conditioning_trace_trust", candidate_trace_started
        )
        candidate_trace_callback(candidate_trace, candidate_trusted, cal)
    return trusted


def trusted_search(
    store: PgVectorStore,
    embedder: Embedder,
    query: str,
    k: int = 5,
    source: str | None = None,
    scope: Scope | None = None,
    calibration: Calibration | None = None,
    reranker: Reranker | None = None,
    now: datetime | None = None,
    known_as_of: datetime | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    retrieval_profile: str = "legacy",
    index_generation: str = "legacy",
    policy: TrustPolicy | None = None,
    document_expansion: DocumentExpansionPolicy | None = None,
    structural_expansion: StructuralExpansionPolicy | None = None,
    successor_expansion: SuccessorExpansionPolicy | None = None,
    dependency_mode: str | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    env: Mapping[str, str] | None = None,
    pre_trust_transform: Callable[[RetrievalResult], RetrievalResult] | None = None,
    candidate_trace_callback: (
        Callable[[RetrievalCandidateTrace, TrustedResult, Calibration], None] | None
    ) = None,
    ledger: "DecisionLedger | None" = None,
    _generation_snapshot: bool = True,
) -> TrustedResult:
    """Hybrid search + trust evaluation in one call — the recommended agent-facing entry point.

    `candidate_k` is the per-leg pool size handed to the retriever (default the library's own
    ``DEFAULT_CANDIDATE_K``). It is exposed so a caller that widened the pool for its other
    retrievals — e.g. an eval sweep — can hold this call to the SAME pool, rather than silently
    reverting to the default here.

    `policy` defaults to strict: any failure code (missing, stale or uncertified calibration, a
    lineage mismatch, no active generation) raises `TrustRefusal` before retrieval runs.
    ``TrustPolicy.development()`` answers instead, marked ``degraded``. A dependency the gate
    needs being unreachable raises ``DEPENDENCY_UNAVAILABLE`` under every policy, development
    included.

    `calibration` is an explicit threshold that bypasses the generation's resolver. It is bound
    to no tenant or generation, so its status is ``legacy_unbound`` and the strict default
    refuses it with ``CALIBRATION_UNCERTIFIED``. Pass it with ``TrustPolicy.development()``, as
    benchmarks do, to measure abstention under a chosen threshold.

    `security_policy` constrains every retrieval leg to sources authorized for the caller. When
    it is set, `access_context` is required and its tenant must match the serving store. The
    context purpose is normally `retrieval`; indexing and erasure callers use their own purpose
    when constructing the context. A successor the policy does not let the caller read is
    reported as ``<withheld>`` rather than by name, and so is a dependency it may not read.

    `ledger` is OFF by default: when a `recall.decision_ledger.DecisionLedger` is passed, the
    call's final outcome — the answered or abstained result, or the strict `TrustRefusal` — is
    appended to the tenant's audit table as one decision record, best-effort, AFTER the decision
    is complete. The ledger is a witness at this boundary, never part of it: it cannot change a
    verdict, a refusal, or an ordering, and a failed write costs a counter and a log line, not
    the search. Everything it records is what this function was about to return anyway; the only
    thing enabling it changes is that the record now outlives the stack frame.
    """
    tenant = getattr(store, "tenant", None)
    if is_out_of_scope(tenant, query, asks_with_image=getattr(embedder, "asks_with_image", False) is True):
        scoped = out_of_scope_result(query, tenant)
        if ledger is not None:
            ledger.record_decision(scoped, k=k, valid_time=now, known_as_of=known_as_of)
        return scoped
    # Under an evaluation clock (`recall.eval_clock`) the search runs at the evaluation time, as
    # valid time and as known-as-of time both; a caller that passes either keeps its own.
    if (clock := eval_clock.now() if now is None or known_as_of is None else None) is not None:
        now = now or clock
        known_as_of = known_as_of or clock
    # One argument list for both branches below. Two verbatim copies of a long keyword
    # pass-through meant a parameter silently dropped from one would surface only as the ledger
    # branch behaving differently from the plain one. The two signatures, this dict and the
    # snapshot re-entry in `_trusted_search` still all name every parameter, and mypy cannot
    # check a `dict[str, object]` spread, so `tests/test_trust_hunt_fixes.py` asserts they agree.
    forwarded: dict[str, object] = dict(
        k=k,
        source=source,
        scope=scope,
        calibration=calibration,
        reranker=reranker,
        now=now,
        known_as_of=known_as_of,
        candidate_k=candidate_k,
        retrieval_profile=retrieval_profile,
        index_generation=index_generation,
        policy=policy,
        document_expansion=document_expansion,
        structural_expansion=structural_expansion,
        successor_expansion=successor_expansion,
        dependency_mode=dependency_mode,
        security_policy=security_policy,
        access_context=access_context,
        env=env,
        pre_trust_transform=pre_trust_transform,
        candidate_trace_callback=candidate_trace_callback,
        _generation_snapshot=_generation_snapshot,
    )
    if ledger is None:
        return _trusted_search(store, embedder, query, **forwarded)  # type: ignore[arg-type]
    try:
        result = _trusted_search(store, embedder, query, **forwarded)  # type: ignore[arg-type]
    except TrustRefusal as refusal:
        # The refusal is recorded and then propagates UNCHANGED. The ledger runs only after the
        # gate has already raised, so it cannot sit in the enforcement path; re-raising rather
        # than returning keeps the witness from overruling it.
        ledger.record_refusal(refusal, query=query, k=k, known_as_of=known_as_of)
        raise
    ledger.record_decision(result, k=k, valid_time=now, known_as_of=known_as_of)
    return result
