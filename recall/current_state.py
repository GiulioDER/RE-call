"""Deterministic current state projection for authored mutable memory.

This projection is intentionally separate from retrieval.  It turns authored validity windows and
supersession edges into an immutable, generation bound view without making inferred claims or
changing trust decisions.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime

from recall.authored_projection import (
    CurrentState as CurrentState,
    StateStore as StateStore,
    _AuthoredState,
    _authored_state,
    _in_snapshot,
    _rows_by_file as _rows_by_file,
    _utc,
    project_dependency_state as project_dependency_state,
)
from recall.dependency_invalidation import (
    MAX_INVALIDATION_CHAIN,
    DependencyProjection,
    source_file,
)
from recall.identity_json import canonical_sha256
from recall.types import Chunk

CURRENT_STATE_SCHEMA_VERSION = 2
MAX_CURRENT_STATE_RECORDS = 1000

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
            store, instant, generation_id, known_as_of=known_instant, source=source,
            max_records=max_records, source_allowed=source_allowed,
        ),
    )


def _project(
    store: StateStore,
    as_of: datetime,
    generation_id: str,
    *,
    known_as_of: datetime | None = None,
    source: str | None = None,
    max_records: int | None = None,
    source_allowed: Callable[[str], bool] | None = None,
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
