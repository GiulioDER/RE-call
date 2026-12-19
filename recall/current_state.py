"""Deterministic current state projection for authored mutable memory.

This projection is intentionally separate from retrieval.  It turns authored validity windows and
supersession edges into an immutable, generation bound view without making inferred claims or
changing trust decisions.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from typing import Literal, NamedTuple, Protocol, TypeVar

from recall.dependency_invalidation import (
    MAX_INVALIDATION_CHAIN,
    DependencyProjection,
    build_dependency_projection,
    source_file,
)
from recall.frontmatter import supersedes_key, validity_bounds
from recall.lineage import canonical_sha256, store_generation_id
from recall.store_chunks import textless_chunk_rows
from recall.supersession import (
    EdgeCandidates,
    SupersessionGraph,
    chunk_supersedes_targets,
    store_supersession_graph,
)
from recall.types import Chunk

CurrentState = Literal[
    "current",
    "superseded",
    "expired",
    "not_yet_valid",
    "not_yet_known",
    "ambiguous",
    "invalid",
    "dependency_invalidated",
]

CURRENT_STATE_SCHEMA_VERSION = 2
MAX_CURRENT_STATE_RECORDS = 1000

_T = TypeVar("_T")


class StateStore(Protocol):
    """The store a current state projection reads.

    Three members are required: ``tenant`` names the tenant in every id, ``iter_chunks`` is the
    row reader of last resort, and ``supersession_all`` is the edge reader
    ``recall.supersession.store_supersession_graph`` falls back to when the store keeps no
    resolved graph of its own.

    The projection also reads these optional capabilities with ``getattr``, and each one changes
    its output:

    - ``snapshot()``: when present, the whole projection is built inside it, with the generation
      id it yields; a yielded None is replaced by the generation id read inside the snapshot.
      When absent, the generation id is read once and nothing pins the rows to one read view.
    - ``generation_binding()`` and the ``generation_id`` attribute: when the store has no
      ``snapshot()``, or its snapshot yields None, ``recall.lineage.store_generation_id`` reads
      the generation id from them. An id a snapshot yields is used as it is (see
      ``_in_snapshot``). The generation id enters ``projection_id`` and every ``state_id``. The
      binding also supplies ``pipeline_fingerprint`` and ``corpus_fingerprint``, the latter
      passed to the dependency projection too; without a binding both are None.
    - ``_iter_chunks_with_times``: when present, the rows are read through
      ``recall.store_chunks.textless_chunk_rows``, without their text, each beside the instant
      it was first indexed. It takes precedence over every other row reader.
    - ``iter_chunks_with_times()``: otherwise the dated rows are read from it.
    - With neither, rows come from ``iter_chunks`` undated, so no source is ever
      ``not_yet_known``, and a ``known_as_of`` replay raises ``ValueError`` instead.
    """

    @property
    def tenant(self) -> str: ...

    def iter_chunks(self, batch_size: int = 1000) -> Iterable[Chunk]: ...

    def supersession_all(self) -> tuple[dict[str, str], frozenset[str], EdgeCandidates]: ...


@dataclass(frozen=True)
class CurrentStateRecord:
    """One canonical authored source and its fail closed point in time state.

    ``state_id`` is a digest of every other field and of the tenant, the generation, ``as_of`` and
    ``known_as_of`` the record was read at, so records with different content have different ids.
    ``valid_from`` and ``valid_until`` span the windows of the source's chunks whose dates can be
    read: a side that any of those leaves open is open, None.
    """

    state_id: str
    source: str
    state: CurrentState
    chunk_ids: tuple[str, ...]
    successor_chain: tuple[str, ...] = ()
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    diagnostics: tuple[str, ...] = ()
    base_state: str | None = None
    authority: str = "unknown"
    dependencies: tuple[str, ...] = ()
    invalidation_chain: tuple[str, ...] = ()


@dataclass(frozen=True)
class CurrentStateProjection:
    """Immutable projection identity and records for one tenant generation and as_of instant."""

    schema_version: int
    projection_id: str
    tenant_id: str
    generation_id: str
    pipeline_fingerprint: str | None
    corpus_fingerprint: str | None
    as_of: datetime
    records: tuple[CurrentStateRecord, ...]
    dependency_projection: DependencyProjection | None = None
    known_as_of: datetime | None = None


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _chain(
    source: str, graph: SupersessionGraph, as_of: datetime, known_as_of: datetime | None
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The successors that hide `source` at `as_of`, by the resolver every reader shares.

    Valid time `as_of` is checked against each successor's own window (the window rule) and
    transaction time `known_as_of` dates the edges, exactly as the trust gate reads them. This
    projection adds two fail-closed diagnostics of its own: two claimants valid at once at any
    step (fan-in the trust gate settles by scan order) and a claim cycle.
    """
    chain = graph.successor_path(source, now=as_of, known_as_of=known_as_of)
    for node in (source, *chain[:-1]):
        if len(graph.live_claimants(node, now=as_of, known_as_of=known_as_of)) > 1:
            return (), ("multiple_live_successors",)
    if chain and graph.on_cycle(source, known_as_of):
        return chain, ("supersession_cycle",)
    return chain, ()


class _AuthoredState(NamedTuple):
    """What a source's own chunks and edges say of it, before its dependencies are read."""

    source: str
    state: CurrentState
    chunk_ids: tuple[str, ...]
    successor_chain: tuple[str, ...]
    valid_from: datetime | None
    valid_until: datetime | None
    diagnostics: tuple[str, ...]


def _record(
    source: str,
    chunks: list[Chunk],
    graph: SupersessionGraph,
    as_of: datetime,
    known_as_of: datetime | None = None,
    asserted_at: datetime | None = None,
) -> _AuthoredState:
    chunk_ids = tuple(sorted(chunk.id for chunk in chunks))
    diagnostics: list[str] = []
    starts: list[datetime | None] = []
    ends: list[datetime | None] = []
    chain: tuple[str, ...] = ()
    for chunk in chunks:
        supersedes = chunk.metadata.get("supersedes")
        # A str, or a list of str (a memo declaring several references), is well formed.
        if supersedes is not None and not (
            isinstance(supersedes, str)
            or (isinstance(supersedes, list) and all(isinstance(item, str) for item in supersedes))
        ):
            diagnostics.append("malformed_supersession_metadata")
        try:
            start, end = validity_bounds(chunk.metadata)
        except ValueError:
            diagnostics.append("malformed_validity_metadata")
            continue
        starts.append(start)
        ends.append(end)
    valid_from = None if None in starts else min(filter(None, starts), default=None)
    valid_until = None if None in ends else max(filter(None, ends), default=None)

    if diagnostics:
        state: CurrentState = "invalid"
    else:
        chain, chain_diagnostics = _chain(source, graph, as_of, known_as_of)
        diagnostics.extend(chain_diagnostics)
        unresolved = graph.unresolved
        if source in unresolved or any(
            supersedes_key(target) in unresolved
            for chunk in chunks
            for target in chunk_supersedes_targets(chunk.metadata)
        ):
            diagnostics.append("unresolved_supersession_reference")
        if diagnostics:
            state = "ambiguous"
        elif (
            known_as_of is not None
            and asserted_at is not None
            and _utc(asserted_at) > known_as_of
        ):
            state = "not_yet_known"
        elif chain:
            state = "superseded"
        elif valid_from is not None and as_of < _utc(valid_from):
            state = "not_yet_valid"
        elif valid_until is not None and as_of > _utc(valid_until):
            state = "expired"
        else:
            state = "current"

    return _AuthoredState(
        source=source,
        state=state,
        chunk_ids=chunk_ids,
        successor_chain=chain,
        valid_from=valid_from,
        valid_until=valid_until,
        diagnostics=tuple(sorted(set(diagnostics))),
    )


def project_current_state(
    store: StateStore,
    as_of: datetime | None = None,
    known_as_of: datetime | None = None,
    source: str | None = None,
    max_records: int | None = None,
    *,
    source_allowed: Callable[[str], bool] | None = None,
) -> CurrentStateProjection:
    """Build a deterministic current state view from one generation snapshot.

    Pass an explicit ``as_of`` instant when the projection must be reproducible across calls.
    ``known_as_of`` is transaction time: supersession claims asserted after that instant are
    ignored, except one whose reference could name several files: each of those still reads
    ``ambiguous`` (unless ``invalid``).  A source first indexed after that instant is
    ``not_yet_known`` unless it is already ``invalid`` or ``ambiguous``.  ``None`` replays
    nothing.  It needs a store that dates its rows, through ``_iter_chunks_with_times`` or
    ``iter_chunks_with_times()`` as ``StateStore`` describes; a store with neither raises
    ``ValueError``.

    ``source`` keeps the records whose key, file path or any chunk's ``source`` equals it exactly.
    ``source_allowed`` keeps the records for which it accepts both the file path and the key.
    Neither narrows what is read: a source that is filtered out still decides the state of the
    others, and may be named in their ``successor_chain``.

    ``max_records`` is an optional fail closed bound for serving surfaces.  It counts only the
    records those two filters keep, while every source of the tenant is still read.  The complete
    library projection remains available when it is ``None``.  ``ValueError`` is raised when it is
    not a positive int, when it is over ``MAX_CURRENT_STATE_RECORDS``, and when more records are
    kept than it allows.
    """
    if max_records is not None and (
        isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1
    ):
        raise ValueError("max_records must be a positive int or None")
    if max_records is not None and max_records > MAX_CURRENT_STATE_RECORDS:
        raise ValueError(f"max_records must be <= {MAX_CURRENT_STATE_RECORDS}")
    instant = _utc(as_of or datetime.now(UTC))
    known_instant = None if known_as_of is None else _utc(known_as_of)
    return _in_snapshot(
        store,
        lambda generation_id: _project(
            store, instant, known_instant, source, generation_id, max_records, source_allowed
        ),
    )


def project_dependency_state(
    store: StateStore,
    as_of: datetime | None = None,
    known_as_of: datetime | None = None,
) -> DependencyProjection:
    """The dependency projection `project_current_state` carries, without its served records.

    It reads the same snapshot, rows and supersession graph and builds the dependency projection
    from the same inputs, then stops: the trust gate keeps only this. It still builds each source's
    authored state, the base states of the dependency projection, but skips each source's served
    record (`_projected_record`) and the projection id. ``as_of`` and ``known_as_of`` mean what
    they mean there.
    """
    instant = _utc(as_of or datetime.now(UTC))
    known_instant = None if known_as_of is None else _utc(known_as_of)
    return _in_snapshot(
        store,
        lambda generation_id: _authored_state(
            store, instant, known_instant, generation_id, lambda _chunks_by_source: None
        ).dependency_projection,
    )


def _in_snapshot(store: StateStore, build: Callable[[str], _T]) -> _T:
    """`build` run with the store's generation id, inside its snapshot when it offers one."""
    snapshot = getattr(store, "snapshot", None)
    if callable(snapshot):
        with snapshot() as generation_id:
            # `LiteStore.snapshot` pins a read view and yields None: read its identity inside it.
            if generation_id is None:
                generation_id = store_generation_id(store)
            return build(str(generation_id))
    return build(store_generation_id(store))


class _AuthoredProjection(NamedTuple):
    """Every source's authored state, and the dependency projection built from them."""

    chunks_by_source: dict[str, list[Chunk]]
    records: tuple[_AuthoredState, ...]
    dependency_projection: DependencyProjection
    binding: Mapping[str, str]


def _project(
    store: StateStore,
    as_of: datetime,
    known_as_of: datetime | None,
    source: str | None,
    generation_id: str,
    max_records: int | None,
    source_allowed: Callable[[str], bool] | None,
) -> CurrentStateProjection:
    def selected(key: str, chunks: list[Chunk]) -> bool:
        return _selected(key, chunks, source, source_allowed)

    # `max_records` refuses rather than trims, so it is decided before the supersession scan, a
    # record per source and the dependency build, and again once collided paths are split, which
    # adds records (2026-10-21 audit, SEC-008).
    def check_bound(chunks_by_source: dict[str, list[Chunk]]) -> None:
        if max_records is not None and sum(
            1 for key, chunks in chunks_by_source.items() if selected(key, chunks)
        ) > max_records:
            raise ValueError("current state projection exceeds max_records")

    authored = _authored_state(store, as_of, known_as_of, generation_id, check_bound)
    chunks_by_source = authored.chunks_by_source
    dependency_projection = authored.dependency_projection
    binding = authored.binding
    records = tuple(
        _projected_record(
            record, dependency_projection, str(store.tenant), generation_id, as_of, known_as_of
        )
        for record in authored.records
        if selected(record.source, chunks_by_source[record.source])
    )
    payload = {
        "schema_version": CURRENT_STATE_SCHEMA_VERSION,
        "tenant_id": str(store.tenant),
        "generation_id": generation_id,
        "as_of": as_of.isoformat(),
        "known_as_of": known_as_of.isoformat() if known_as_of else None,
        "records": [record.state_id for record in records],
        "dependency_projection_id": dependency_projection.projection_id,
    }
    return CurrentStateProjection(
        schema_version=CURRENT_STATE_SCHEMA_VERSION,
        projection_id=f"csp_{canonical_sha256(payload)[:24]}",
        tenant_id=str(store.tenant),
        generation_id=generation_id,
        pipeline_fingerprint=binding.get("pipeline_fingerprint"),
        corpus_fingerprint=binding.get("corpus_fingerprint"),
        as_of=as_of,
        records=records,
        dependency_projection=dependency_projection,
        known_as_of=known_as_of,
    )


def _authored_state(
    store: StateStore,
    as_of: datetime,
    known_as_of: datetime | None,
    generation_id: str,
    check_bound: Callable[[dict[str, list[Chunk]]], None],
) -> _AuthoredProjection:
    """The front half both projections share: the rows, the graph, each source's authored state.

    `check_bound` is handed the chunks of each source before the supersession scan and again once
    collided paths are split, so a serving bound refuses before the work it bounds.
    """
    rows_by_file = _rows_by_file(store, known_as_of is not None)
    chunks_by_source, asserted_at_by_source = _grouped(rows_by_file, source_file)
    check_bound(chunks_by_source)
    graph = store_supersession_graph(store)
    if graph.collided:
        # A root-relative path two roots hold is two documents, keyed by source
        # (`SupersessionGraph.key`); grouped by path they would be one record.
        chunks_by_source, asserted_at_by_source = _grouped(
            rows_by_file, lambda chunk: graph.key(source_file(chunk), chunk.source)
        )
        check_bound(chunks_by_source)
    all_records = tuple(
        _record(
            key,
            chunks,
            graph,
            as_of,
            known_as_of,
            asserted_at_by_source.get(key),
        )
        for key, chunks in sorted(chunks_by_source.items())
    )
    # Keyed as the records are: a path two roots hold is one node per copy in the dependency
    # projection too (`recall.dependency_invalidation.dependency_key`), each with its own state,
    # and a `depends_on` reference resolves to the dependent's own root's copy first. Merged under
    # the path, either rule was wrong for one of them: a dependent of a copy superseded in one root
    # stayed current, or a current copy was refused for its sibling (2026-10-21 audit, STAKES-004
    # and BUG-005).
    binding_reader = getattr(store, "generation_binding", None)
    binding = binding_reader() if callable(binding_reader) else {}
    dependency_projection = build_dependency_projection(
        [chunk for chunks in chunks_by_source.values() for chunk in chunks],
        tenant_id=str(store.tenant),
        generation_id=generation_id,
        base_states={record.source: record.state for record in all_records},
        as_of=as_of,
        known_as_of=known_as_of,
        asserted_at_by_source=asserted_at_by_source,
        corpus_fingerprint=binding.get("corpus_fingerprint"),
        collided=graph.collided,
    )
    return _AuthoredProjection(chunks_by_source, all_records, dependency_projection, binding)


def _rows_by_file(
    store: StateStore, needs_times: bool
) -> dict[str, list[tuple[Chunk, datetime | None]]]:
    """Every chunk of the store with the instant it was first asserted, grouped by its file.

    With `needs_times` (a `known_as_of` replay) a store that cannot date its chunks is refused:
    reading every chunk as undated would report each one as known before every instant.
    """
    # Nothing here reads chunk text, so a store that can leave it out does: it is most of the
    # bytes each row carries, and this reads every row of the corpus.
    textless_rows = textless_chunk_rows(store)
    timed_reader = getattr(store, "iter_chunks_with_times", None)
    if textless_rows is not None:
        chunk_rows = textless_rows
    elif callable(timed_reader):
        chunk_rows = timed_reader()
    elif needs_times:
        raise ValueError(
            f"known_as_of needs each chunk's assertion instant, and {type(store).__name__} "
            "offers no iter_chunks_with_times"
        )
    else:
        chunk_rows = ((chunk, None) for chunk in store.iter_chunks())
    rows_by_file: dict[str, list[tuple[Chunk, datetime | None]]] = {}
    for chunk, asserted_at in chunk_rows:
        rows_by_file.setdefault(source_file(chunk), []).append((chunk, asserted_at))
    return rows_by_file


def _grouped(
    rows_by_file: dict[str, list[tuple[Chunk, datetime | None]]], key_for: Callable[[Chunk], str]
) -> tuple[dict[str, list[Chunk]], dict[str, datetime | None]]:
    """The chunks of each record under `key_for`, and the earliest instant any of them was asserted."""
    chunks_by_source: dict[str, list[Chunk]] = {}
    asserted_at_by_source: dict[str, datetime | None] = {}
    for rows in rows_by_file.values():
        for chunk, asserted_at in rows:
            key = key_for(chunk)
            chunks_by_source.setdefault(key, []).append(chunk)
            previous = asserted_at_by_source.get(key)
            if key not in asserted_at_by_source or (
                asserted_at is not None and (previous is None or asserted_at < previous)
            ):
                asserted_at_by_source[key] = asserted_at
    return chunks_by_source, asserted_at_by_source


def _selected(
    key: str, chunks: list[Chunk], source: str | None, source_allowed: Callable[[str], bool] | None
) -> bool:
    """The final loop's filter: `source` names the record, its path, or one of its chunks."""
    if source_allowed is not None and (not source_allowed(source_file(chunks[0])) or not source_allowed(key)):
        return False
    return (
        source is None
        or key == source
        or source_file(chunks[0]) == source
        or any(chunk.source == source for chunk in chunks)
    )


def _projected_record(
    record: _AuthoredState,
    dependency_projection: DependencyProjection,
    tenant_id: str,
    generation_id: str,
    as_of: datetime,
    known_as_of: datetime | None,
) -> CurrentStateRecord:
    """`record` with its dependency authority, dependencies and invalidation folded in."""
    reason = dependency_projection.reason_for(record.source)
    diagnostics = record.diagnostics
    state: CurrentState = record.state
    invalidation_chain: tuple[str, ...] = ()
    if reason is not None:
        invalidation_chain = reason.bounded_path(MAX_INVALIDATION_CHAIN)
        diagnostics = tuple(sorted(set(diagnostics + ("dependency_invalidated",))))
        # Only a CURRENT document is relabelled. Every other state already carries a reason
        # not to trust the document, and each of those reasons is more specific than this
        # one: `superseded` tells the reader to go and read the successor, while
        # `ambiguous` and `invalid` are FAIL-CLOSED verdicts meaning "this projection cannot
        # be trusted about this source at all".
        #
        # Overwriting them was the original behaviour and it is the dangerous direction:
        # replacing "we cannot parse this document's supersession metadata" with "a
        # dependency of it was invalidated" swaps an admission of ignorance for a confident,
        # specific and WRONG explanation, and the reader acts on the explanation. It also
        # silently defeated the two guarantees named in
        # `test_current_state_fails_closed_on_multiple_live_successors` and
        # `test_current_state_fails_closed_on_malformed_supersession_metadata`.
        #
        # Nothing is lost by narrowing it: the diagnostic and the invalidation chain are
        # recorded above unconditionally, so a superseded document whose dependency also
        # failed still reports both facts, with the more actionable one as its state.
        if state == "current":
            state = "dependency_invalidated"
    served = CurrentStateRecord(
        state_id="",
        source=record.source,
        state=state,
        chunk_ids=record.chunk_ids,
        successor_chain=record.successor_chain,
        valid_from=record.valid_from,
        valid_until=record.valid_until,
        diagnostics=diagnostics,
        base_state=record.state,
        authority=dependency_projection.authorities.get(record.source, "unknown"),
        dependencies=dependency_projection.dependencies.get(record.source, ()),
        invalidation_chain=invalidation_chain,
    )
    # Read off the dataclass, so a field added to the record enters its id too.
    content = {f.name: getattr(served, f.name) for f in fields(served) if f.name != "state_id"}
    digest = canonical_sha256(
        {
            "schema_version": CURRENT_STATE_SCHEMA_VERSION,
            "tenant_id": tenant_id,
            "generation_id": generation_id,
            "as_of": as_of.isoformat(),
            "known_as_of": known_as_of.isoformat() if known_as_of else None,
            "record": {
                name: value.isoformat() if isinstance(value, datetime) else value
                for name, value in content.items()
            },
        }
    )
    return replace(served, state_id=f"state_{digest[:24]}")


__all__ = [
    "CURRENT_STATE_SCHEMA_VERSION",
    "MAX_CURRENT_STATE_RECORDS",
    "CurrentStateProjection",
    "CurrentStateRecord",
    "CurrentState",
    "project_current_state",
    "project_dependency_state",
]
