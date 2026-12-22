"""Trusted, generation scoped evidence related to an existing chunk."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from heapq import nsmallest
from typing import Literal, Protocol, TypeGuard, get_args

from recall.calibration import Calibration
from recall.frontmatter import RECORD_KEY
from recall.lineage import canonical_sha256
from recall.records import RecordsQueryError, _file_of, _record_chunks, record_causes
from recall.source_scope import Scope
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.supersession import EdgeCandidates, SupersessionGraph, store_supersession_graph
from recall.trust_gate import evaluate
from recall.trust_policy import TrustFailureCode, TrustPolicy, TrustRefusal, TrustState, code_for_status
from recall.types import (  # ORDINAL_WINDOW, metadata_ordinal: re-exported, defined in recall.types
    ORDINAL_WINDOW,
    Chunk,
    RetrievalDiagnostics,
    RetrievalResult,
    ScoredChunk,
    StalenessReport,
    TrustedHit,
    TrustedResult,
    metadata_ordinal,
)

RelatedRelation = Literal["source", "ordinal", "supersession", "caused_by"]
RELATED_RELATIONS: frozenset[str] = frozenset(get_args(RelatedRelation))
MAX_RELATED_ITEMS = 50


class RelatedStore(Protocol):
    @property
    def tenant(self) -> str: ...

    def iter_chunks(self, batch_size: int = 1000) -> Iterable[Chunk]: ...

    def related_chunks(
        self, seed_chunk_id: str, relation: RelatedRelation, max_items: int
    ) -> tuple[Chunk, list[Chunk]] | None: ...

    def supersession_all(self) -> tuple[dict[str, str], frozenset[str], EdgeCandidates]: ...


@dataclass(frozen=True)
class RelatedEvidenceResult:
    seed_chunk_id: str
    relation: RelatedRelation
    items: tuple[TrustedHit, ...]
    rejected_count: int
    generation_id: str
    explanation: dict[str, object] | None = None
    trust_state: str = TrustState.TRUSTED.value
    failure_code: str | None = None


def _ordinal(chunk: Chunk) -> int | None:
    return metadata_ordinal(chunk.metadata)


def _record_edges(chunk: Chunk) -> tuple[str | None, frozenset[str]]:
    """The chunk's audit record id and the ids its `caused_by` names (`recall.records`)."""
    record = chunk.metadata.get(RECORD_KEY)
    if not isinstance(record, dict) or not isinstance(record.get("id"), str):
        return None, frozenset()
    return record["id"], frozenset(record_causes(record))


def _caused_by_candidates(
    store: RelatedStore, seed_record: str, seed_causes: frozenset[str]
) -> list[Chunk] | None:
    """The chunks a `caused_by` match can accept, text included, or None to scan the corpus.

    Found among the record chunks, read without text (`recall.records`), and only those fetched
    by id: the full scan read every chunk's text to keep a handful. None when the store can list
    its record chunks or fetch by id in neither way, so the caller falls back to the scan.
    """
    try:
        # Memo records only: a code anchor carries no `caused_by` and is never named by one.
        light = _record_chunks(store, code_files=())
    except RecordsQueryError:
        return None
    ids: list[str] = []
    for chunk in light:
        record_id, causes = _record_edges(chunk)
        if record_id is not None and (record_id in seed_causes or seed_record in causes):
            ids.append(chunk.id)
    return _hydrate(store, ids)


def _can_hydrate(store: RelatedStore) -> bool:
    return callable(getattr(store, "chunks_by_ids", None)) or callable(
        getattr(store, "chunk_by_id", None)
    )


def _hydrate(store: RelatedStore, ids: list[str]) -> list[Chunk] | None:
    """The chunks with these ids, text included, in this order, skipping an id no row has.

    None when the store fetches by id in neither way.
    """
    by_ids = getattr(store, "chunks_by_ids", None)
    if callable(by_ids):
        found = by_ids(ids) if ids else {}
        return [found[chunk_id] for chunk_id in ids if chunk_id in found]
    by_id = getattr(store, "chunk_by_id", None)
    if callable(by_id):
        return [chunk for chunk_id in ids if (chunk := by_id(chunk_id)) is not None]
    return None


def _seed_by_id(store: RelatedStore, seed_chunk_id: str) -> Chunk:
    """The seed, fetched by id where the store can rather than by scanning the corpus for it."""
    hydrated = _hydrate(store, [seed_chunk_id])
    if hydrated is None:
        seed = next((c for c in store.iter_chunks() if c.id == seed_chunk_id), None)
    else:
        seed = hydrated[0] if hydrated else None
    if seed is None:
        raise ValueError(f"seed chunk not found: {seed_chunk_id!r}")
    return seed


def _ordinal_distance(chunk: Chunk, seed_ordinal: int | None) -> tuple[int, str]:
    """Nearest to the seed first, by chunk id among equals; a missing ordinal reads as 0."""
    return (abs((_ordinal(chunk) or 0) - (seed_ordinal or 0)), chunk.id)


def _supersession_candidates(
    store: RelatedStore, graph: SupersessionGraph, linked: frozenset[str]
) -> list[Chunk] | None:
    """The chunks on the seed's supersession lineage, text included, or None to scan the corpus.

    Matched on rows read without text, and only those fetched by id: the full scan read every
    chunk's text to keep a lineage's few. None when the store can stream rows without text or
    fetch by id in neither way, so the caller falls back to the scan.
    """
    reader = getattr(store, "iter_scoped_chunks", None)
    if not callable(reader) or not _can_hydrate(store):
        return None
    ids = [
        chunk.id for chunk in reader(Scope(), include_text=False)
        if graph.key(_file_of(chunk), chunk.source) in linked
    ]
    return _hydrate(store, ids)


def _lineage(graph: SupersessionGraph, seed: str) -> frozenset[str]:
    """Every document on `seed`'s supersession lineage, both ways, the whole chain.

    One hop answered "what replaced this" with the direct successor even when that had itself
    been replaced, so the document actually current was never among the related items.
    """
    claimants: dict[str, set[str]] = {}
    for target, claims in graph.candidates.items():
        claimants.setdefault(target, set()).update(f for f, _when in claims)
    for target, claimant in graph.edges.items():
        claimants.setdefault(target, set()).add(claimant)
    predecessors: dict[str, set[str]] = {}
    for target, group in claimants.items():
        for claimant in group:
            predecessors.setdefault(claimant, set()).add(target)
    seen = {seed}
    frontier = [seed]
    while frontier:
        following: list[str] = []
        for node in frontier:
            for neighbour in claimants.get(node, set()) | predecessors.get(node, set()):
                if neighbour not in seen:
                    seen.add(neighbour)
                    following.append(neighbour)
        frontier = following
    return frozenset(seen - {seed})


def _widen_past_denied(
    store: RelatedStore,
    seed: Chunk,
    relation: RelatedRelation,
    max_items: int,
    candidates: list[Chunk],
    allowed: Callable[[Chunk], bool],
) -> list[Chunk]:
    """The store's bounded window, widened until it holds `max_items` chunks the policy allows.

    The store's LIMIT counts rows before the policy sees them, so denied rows next to the seed (a
    stale digest, a narrower rule) filled it and the allowed chunks one step further out were
    never read. Native stores stream that source's metadata once and hydrate the nearest allowed
    rows. Other stores retain the bounded-window fallback until the relation is exhausted.
    """
    window = max_items
    if len(candidates) < window or sum(1 for c in candidates if allowed(c)) >= max_items:
        return candidates
    reader = getattr(store, "iter_scoped_chunks", None)
    if relation in {"source", "ordinal"} and callable(reader) and _can_hydrate(store):
        seed_ordinal = _ordinal(seed)
        rows = (
            chunk for chunk in reader(Scope(), sources=[seed.source], include_text=False)
            if chunk.source == seed.source and chunk.id != seed.id and allowed(chunk)
        )
        if relation == "ordinal":
            rows = (
                chunk for chunk in rows
                if seed_ordinal is not None and (ordinal := _ordinal(chunk)) is not None
                and abs(ordinal - seed_ordinal) <= ORDINAL_WINDOW
            )
        nearest = nsmallest(
            max_items, rows, key=lambda chunk: _ordinal_distance(chunk, seed_ordinal)
        )
        hydrated = _hydrate(store, [chunk.id for chunk in nearest])
        assert hydrated is not None, "a metadata stream needs a supported chunk reader"
        return hydrated
    while len(candidates) >= window and sum(1 for c in candidates if allowed(c)) < max_items:
        window *= 2
        bounded = store.related_chunks(seed.id, relation, window)
        assert bounded is not None, "the store answered this relation for the first window"
        candidates = bounded[1]
    return candidates


def _generation_binding(store: RelatedStore) -> dict[str, str]:
    reader = getattr(store, "generation_binding", None)
    if callable(reader):
        return {str(key): str(value) for key, value in reader().items() if value is not None}
    return {
        "tenant_id": str(store.tenant),
        "generation_id": str(getattr(store, "generation_id", "legacy")),
    }


def _explanation(
    seed_chunk_id: str,
    relation: str,
    candidate_count: int,
    trusted_count: int,
    rejected: int,
    binding: dict[str, str],
) -> dict[str, object]:
    return {
        "reason_code": "structural_relatedness",
        "seed_chunk_id": seed_chunk_id,
        "relation": relation,
        "candidate_count": candidate_count,
        "trusted_count": trusted_count,
        "rejected_count": rejected,
        "generation_id": binding.get("generation_id", "legacy"),
        "explanation_id": "rx_" + canonical_sha256(
            {"seed": seed_chunk_id, "relation": relation, "generation": binding}
        )[:24],
    }


def _check_request(max_items: int, relation: str) -> None:
    """Refuse a limit or a relation the operation does not serve."""
    if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
        raise ValueError("max_items must be a positive int")
    if max_items > MAX_RELATED_ITEMS:
        raise ValueError(f"max_items must be <= {MAX_RELATED_ITEMS}")
    related_relation(relation)


def _is_related_relation(relation: str) -> TypeGuard[RelatedRelation]:
    return relation in RELATED_RELATIONS


def related_relation(relation: str) -> RelatedRelation:
    """Return `relation` as a `RelatedRelation`.

    Raises ValueError for a relation this module does not serve.
    """
    if _is_related_relation(relation):
        return relation
    raise ValueError("relation must be source, ordinal, supersession, or caused_by")


def _resolve_calibration(
    store: RelatedStore,
    binding: dict[str, str],
    calibration: Calibration | None,
    policy: TrustPolicy | None,
) -> tuple[Calibration | None, TrustFailureCode | None]:
    """The calibration the gate runs with and why it is not trusted, or a strict refusal."""
    # A direct library caller that supplies an explicit calibration retains the legacy offline
    # behavior when no policy was supplied. Serving adapters always pass their resolved policy,
    # so a production request cannot bypass the strict gate by taking this lower level path.
    active_policy = policy or (
        TrustPolicy.development() if calibration is not None else TrustPolicy.from_env()
    )
    calibration_status = "legacy_unbound" if calibration is not None else "missing"
    if calibration is None:
        resolver = getattr(store, "resolve_calibration", None)
        if callable(resolver):
            resolution = resolver()
            calibration_status = str(resolution.status.value)
            artifact = getattr(resolution, "artifact", None)
            if artifact is not None:
                calibration = artifact.runtime
    failure_code = code_for_status(calibration_status)
    if failure_code is not None and not binding.get("generation_id"):
        failure_code = TrustFailureCode.INDEX_NOT_READY
    if failure_code is not None and active_policy.strict:
        raise TrustRefusal(
            code=failure_code,
            calibration_status=calibration_status,
            tenant_id=binding.get("tenant_id") or getattr(store, "tenant", None),
            generation_id=binding.get("generation_id"),
            pipeline_fingerprint=binding.get("pipeline_fingerprint"),
            corpus_fingerprint=binding.get("corpus_fingerprint"),
        )
    return calibration, failure_code


def _seed_and_window(
    store: RelatedStore, seed_chunk_id: str, relation: RelatedRelation, max_items: int
) -> tuple[Chunk, Iterable[Chunk] | None, bool]:
    """The seed, the store's bounded window (None for the full scan) and whether it was bounded."""
    store_query = getattr(store, "related_chunks", None)
    if callable(store_query):
        bounded = store_query(seed_chunk_id, relation, max_items)
    else:
        bounded = None
    if bounded is None:
        # the full scan, opened later only if it can match anything
        return _seed_by_id(store, seed_chunk_id), None, False
    seed, candidates_iter = bounded
    return seed, candidates_iter, True


def _refuse_foreign_context(
    store: RelatedStore,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> None:
    """Refuse a missing or foreign access context before the seed is looked up."""
    if security_policy is None:
        return
    if access_context is None:
        raise ValueError("access_context is required when security_policy is configured")
    store_tenant = getattr(store, "tenant", None)
    if isinstance(store_tenant, str) and store_tenant != access_context.tenant:
        raise PermissionError("access context tenant does not match the serving store")


def _authorized_window(
    store: RelatedStore,
    seed: Chunk,
    relation: RelatedRelation,
    max_items: int,
    candidates_iter: Iterable[Chunk] | None,
    bounded: bool,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> Iterable[Chunk] | None:
    """Refuse a seed outside the caller's scope, and widen a bounded window past denied rows."""
    if security_policy is None:
        return candidates_iter
    assert access_context is not None
    if not security_policy.allows_stored_chunk(seed, access_context):
        # The refusal a missing seed gets: chunk ids are digests of a path and an index, so a
        # distinct one would tell a caller outside the scope that a guessed source exists.
        raise ValueError(f"seed chunk not found: {seed.id!r}")
    if not bounded:
        return candidates_iter
    # Bound here: a closure does not keep the narrowing from None.
    source_policy, context = security_policy, access_context
    return _widen_past_denied(
        store,
        seed,
        relation,
        max_items,
        list(candidates_iter or ()),
        lambda chunk: source_policy.allows_stored_chunk(chunk, context),
    )


def _relation_candidates(
    store: RelatedStore,
    seed: Chunk,
    relation: RelatedRelation,
    graph: SupersessionGraph,
    candidates_iter: Iterable[Chunk] | None,
) -> tuple[Iterable[Chunk], frozenset[str], str | None, frozenset[str]]:
    """The chunks to match, the seed's lineage, and the seed's record id and causes."""
    linked: frozenset[str] = frozenset()
    if relation == "supersession":
        # The only files the supersession match below can accept. When there are none, no chunk
        # can match, so the full-corpus scan the store falls back to is skipped: the common case,
        # since most documents are neither superseded nor superseding.
        linked = _lineage(graph, graph.key(_file_of(seed), seed.source))
        if not linked:
            candidates_iter = ()
        elif candidates_iter is None:
            candidates_iter = _supersession_candidates(store, graph, linked)
    # `caused_by` is a regression edge between audit records, read both ways: the records the seed
    # was caused by, and the records the seed's fix caused. A seed with no record has neither.
    seed_record, seed_causes = _record_edges(seed)
    if relation == "caused_by":
        if seed_record is None:
            candidates_iter = ()
        elif candidates_iter is None:
            candidates_iter = _caused_by_candidates(store, seed_record, seed_causes)
    if candidates_iter is None:
        candidates_iter = store.iter_chunks()
    return candidates_iter, linked, seed_record, seed_causes


def _matching(
    candidates: Iterable[Chunk],
    seed: Chunk,
    seed_chunk_id: str,
    relation: RelatedRelation,
    graph: SupersessionGraph,
    linked: frozenset[str],
    seed_record: str | None,
    seed_causes: frozenset[str],
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> list[ScoredChunk]:
    """Every candidate the relation accepts and the source policy allows, scored structurally."""
    seed_ord = _ordinal(seed)
    related: list[ScoredChunk] = []
    for chunk in candidates:
        if chunk.id == seed_chunk_id:
            continue
        file = _file_of(chunk)
        ordinal = _ordinal(chunk)
        same_source = chunk.source == seed.source
        adjacent = (
            seed_ord is not None and ordinal is not None and abs(ordinal - seed_ord) <= ORDINAL_WINDOW
        )
        supersession = relation == "supersession" and graph.key(file, chunk.source) in linked
        record_id, causes = _record_edges(chunk) if relation == "caused_by" else (None, frozenset())
        matches = {
            "source": same_source,
            "ordinal": same_source and adjacent,
            "supersession": supersession,
            "caused_by": record_id is not None
            and (record_id in seed_causes or (seed_record is not None and seed_record in causes)),
        }
        if matches[relation]:
            if security_policy is not None:
                assert access_context is not None
                if not security_policy.allows_stored_chunk(chunk, access_context):
                    continue
            related.append(
                ScoredChunk(
                    chunk=chunk,
                    score=0.0,
                    score_kind="structural",
                    indexed_at=chunk.metadata.get("indexed_at"),
                )
            )
    return related


def _first_chunk_per_memo(related: list[ScoredChunk]) -> list[ScoredChunk]:
    """One chunk per related memo, its first: every chunk of a memo carries the memo's record.

    One long memo otherwise filled every slot and another linked record never came back. Grouped
    by source, as `lookup_records` groups memos, so two memos that share a record id (an authoring
    error) do not let a superseded twin stand in for the current one.
    """
    first: dict[str, ScoredChunk] = {}
    for item in related:
        group = item.chunk.source
        kept = first.get(group)
        if kept is None or (_ordinal(item.chunk) or 0, item.chunk.id) < (_ordinal(kept.chunk) or 0, kept.chunk.id):
            first[group] = item
    return list(first.values())


def _judge(
    store: RelatedStore,
    seed_chunk_id: str,
    related: list[ScoredChunk],
    graph: SupersessionGraph,
    calibration: Calibration | None,
    now: datetime | None,
    failure_code: TrustFailureCode | None,
    binding: dict[str, str],
) -> TrustedResult:
    """The trust gate's verdict on every related chunk, degraded when calibration is not trusted."""
    instant = now or datetime.now(UTC)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=UTC)
    trusted = evaluate(
        RetrievalResult(
            query=f"related:{seed_chunk_id}",
            hits=related,
            gap_warning=False,
            staleness=StalenessReport(False, instant, timedelta(0), timedelta(days=2)),
            diagnostics=RetrievalDiagnostics(
                retrieval_profile="related-v1",
                index_generation=binding.get("generation_id", "legacy"),
                candidate_pool_size=len(related),
            ),
        ),
        graph,
        calibration,
        instant,
        generation_binding=binding,
    )
    if failure_code is not None:
        trusted = replace(
            trusted,
            trust_state=TrustState.DEGRADED.value,
            failure_code=failure_code.value,
        )
        if calibration is None:
            trusted = replace(
                trusted,
                hits=[replace(hit, verdict="unverified") for hit in trusted.hits],
                abstained=False,
                reason="",
            )
    return trusted


def trusted_related(
    store: RelatedStore,
    seed_chunk_id: str,
    *,
    relation: RelatedRelation = "source",
    max_items: int = 5,
    calibration: Calibration | None = None,
    policy: TrustPolicy | None = None,
    now: datetime | None = None,
    explain: bool = False,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
    _generation_snapshot: bool = True,
) -> RelatedEvidenceResult:
    """Find related chunks and independently evaluate every candidate for trust.

    The operation is read only.  Relatedness is structural, not semantic, and a seed verdict is
    never copied to a related chunk.
    """
    _check_request(max_items, relation)
    snapshot = getattr(store, "snapshot", None)
    if _generation_snapshot and callable(snapshot):
        with snapshot():
            return trusted_related(
                store,
                seed_chunk_id,
                relation=relation,
                max_items=max_items,
                calibration=calibration,
                policy=policy,
                now=now,
                explain=explain,
                security_policy=security_policy,
                access_context=access_context,
                _generation_snapshot=False,
            )
    binding = _generation_binding(store)
    calibration, failure_code = _resolve_calibration(store, binding, calibration, policy)
    _refuse_foreign_context(store, security_policy, access_context)
    seed, candidates_iter, bounded = _seed_and_window(store, seed_chunk_id, relation, max_items)
    candidates_iter = _authorized_window(
        store, seed, relation, max_items, candidates_iter, bounded, security_policy, access_context
    )
    seed_ord = _ordinal(seed)
    graph = store_supersession_graph(store)
    candidates, linked, seed_record, seed_causes = _relation_candidates(
        store, seed, relation, graph, candidates_iter
    )
    related = _matching(
        candidates, seed, seed_chunk_id, relation, graph, linked, seed_record, seed_causes,
        security_policy, access_context,
    )
    if relation == "caused_by":
        related = _first_chunk_per_memo(related)
    related.sort(key=lambda item: _ordinal_distance(item.chunk, seed_ord))
    if relation != "supersession":
        related = related[:max_items]
    # A supersession lineage is trusted WHOLE and truncated after: cut first, a long predecessor
    # filled every slot and the successor the trust gate would serve was never evaluated.
    trusted = _judge(
        store, seed_chunk_id, related, graph, calibration, now, failure_code, binding
    )
    ok = tuple(hit for hit in trusted.hits if hit.verdict == "ok")[:max_items]
    # An `unverified` hit was never judged (the gate could not run), so it is not a rejection.
    rejected = sum(1 for hit in trusted.hits if hit.verdict not in ("ok", "unverified"))
    explanation = (
        _explanation(seed_chunk_id, relation, len(related), len(ok), rejected, binding)
        if explain else None
    )
    return RelatedEvidenceResult(
        seed_chunk_id=seed_chunk_id,
        relation=relation,
        items=ok,
        rejected_count=rejected,
        generation_id=binding.get("generation_id", "legacy"),
        explanation=explanation,
        trust_state=trusted.trust_state,
        failure_code=trusted.failure_code,
    )


__all__ = [
    "MAX_RELATED_ITEMS",
    "ORDINAL_WINDOW",
    "RELATED_RELATIONS",
    "RelatedEvidenceResult",
    "RelatedRelation",
    "metadata_ordinal",
    "related_relation",
    "trusted_related",
]
