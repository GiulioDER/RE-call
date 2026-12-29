"""The facts whose memos are gone: retracted or withdrawn by a decision, hidden while a memo is absent.

A fact applied with `recall_apply_fact` cites evidence cards, and each card names the memo it came
from. Two things take a memo away, and they are treated differently on purpose:

- `recall_forget` is a DECISION. The memo is erased from every generation, so the facts it was
  the only evidence for get a permanent `retracted` event (`prepare_fact_erasure`, rule in
  `recall.fact_ledger.plan_retractions`), and the values it supplied are then erased from the
  ledger (`recall.fact_redaction`). `recall_withdraw` is the same decision about a mistaken memo:
  it appends `withdrawn` events instead, which also undo the supersessions those facts made.
- A memo deleted from disk, pruned by the indexer, or left out of a promoted generation is a
  STATE. A rollback, a restored file or a repaired sync brings it back, so nothing is written to
  the fact ledger: the projections hide a fact none of whose memos the store serves now
  (`served_sources`, rule in `recall.provenance_controller.absent_fact_ids`), and show it again
  when a memo returns. For a memo left out of a promoted generation this lasts while any
  generation still holds it: once generation gc deletes the last one that does, gc appends a
  permanent `retracted` event for the facts it was the only evidence for
  (`retract_collected_facts` in `recall.application.generation_facts`).
  The indexer leaves an audit record (`prune_source_chunks`) of the chunks it
  prunes, or that a memo loses when indexed again, so a later forget of another memo keeps their
  cards as evidence rather than reading the memo as forgotten; a memo left out of a promoted
  generation has no such record, and a forget still reads it by name. A lite
  or PostgreSQL store also answers with which content each memo is served and which memos its supersession
  graph retires (`recall.provenance_controller.ServedState`).
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence, Set as AbstractSet
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache, partial
import hashlib
import json
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, Protocol, TypeVar

from recall.chunk_records import (
    FORGET_SOURCE_ALIASES,
    FORGET_SOURCE_CHUNKS,
    PRUNE_SOURCE_CHUNKS,
    ChunkRecord,
)
from recall.confinement import is_full_source
from recall.fact_projection import (
    RetractionPlan,
    retracted_facts,
    retracted_keys,
    retraction_key,
    withdrawn_event_ids,
    withdrawn_facts,
)
from recall.observability import get_logger
from recall.supersession import SupersessionGraph, store_supersession_graph, window_contains

if TYPE_CHECKING:
    from recall.fact_events import FactEvent
    from recall.fact_ledger import PostgresFactLedger
    from recall.fact_redaction import FactRedactor
    from recall.generation_store import GenerationStore
    from recall.lite import LiteStore
    from recall.lite.facts import LiteFactLedger
    from recall.provenance_controller import ServedSources
    from recall.security_policy import PolicyDecision
    from recall.stating_rule import StatingRule
    from recall.store import PgVectorStore
    from recall.types import Chunk, EvidenceCard

_log = get_logger("fact_retraction")
_P = ParamSpec("_P")
_V = TypeVar("_V")

#: The variable naming the controller role's DSN; `recall.application.provenance` reads the same one.
FACT_WRITE_DSN_ENV = "RECALL_FACT_WRITE_DSN"


FactOperation = Literal["ledger", "projection", "redaction"]


class ErasureStore(Protocol):
    """What preparing a fact erasure reads from and records in a store.

    A method the erasure calls directly fails it on a store without one. An audit record method it
    looks up by name is skipped there, as on a store that keeps no such records; every backend has
    them all (`_ERASURE_STORES`).
    """

    @property
    def tenant(self) -> str: ...

    def sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]: ...

    def recorded_sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]: ...

    def pruned_sources_for_erasure(self, identifiers: list[str]) -> dict[str, list[str]]: ...

    def chunk_ids_for_sources(self, sources: Sequence[str]) -> dict[str, list[str]]: ...

    def present_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]: ...

    def _chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]: ...

    def latest_chunk_records(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]: ...

    def latest_source_records(self, sources: Sequence[str]) -> dict[str, ChunkRecord]: ...

    def sources_forgotten_as(self, names: Sequence[str]) -> dict[str, set[str]]: ...

    def sources_once_named(self, names: Sequence[str]) -> dict[str, set[str]]: ...

    def names_once_recorded(self, sources: Sequence[str]) -> dict[str, set[str]]: ...

    def names_to_record(self, sources: list[str]) -> dict[str, set[str]]: ...

    def erasure_subjects(self, sources: list[str], *, recorded: bool = False) -> dict[str, set[str]]: ...

    def forgotten_source_aliases(self, sources: Sequence[str]) -> set[str]: ...

    def append_audit_event(
        self, event_type: str, payload: dict[str, Any], *, source_uri: str | None = None, event_id: str | None = None,
    ) -> str: ...


class ErasureLedger(Protocol):
    """What a fact erasure reads from and appends to a fact ledger."""

    @property
    def events(self) -> tuple[FactEvent, ...]: ...

    def retract_forgotten(
        self, *, tenant_id: str, touched: Callable[[EvidenceCard], bool], gone: Callable[[EvidenceCard], bool],
        plans: list[RetractionPlan] | None = None,
    ) -> tuple[FactEvent, ...]: ...

    def withdraw_forgotten(
        self, *, tenant_id: str, touched: Callable[[EvidenceCard], bool], gone: Callable[[EvidenceCard], bool],
    ) -> tuple[FactEvent, ...]: ...


if TYPE_CHECKING:
    # Static conformance: a lite store reaches an erasure through a cast to `PgVectorStore`
    # (`recall.backends.open_legacy_store`), so no call site checks it.
    _ERASURE_STORES: tuple[type[ErasureStore], ...] = (LiteStore, PgVectorStore, GenerationStore)
    _ERASURE_LEDGERS: tuple[type[ErasureLedger], ...] = (LiteFactLedger, PostgresFactLedger)


def _fact_relations_in_public(dsn: str, *, operation: FactOperation = "ledger") -> bool:
    """Check that the connection resolves the managed names to the public relations."""
    import psycopg

    from recall.fact_current import CURRENT_EVENTS_TABLE, CURRENT_STATE_TABLE, CURRENT_TABLE
    from recall.fact_ledger import CONNECT_TIMEOUT_S, FACT_LEDGER_TABLE, PostgresMaterializationOutbox
    from recall.fact_ledger_records import FACT_REDACTIONS_TABLE
    from recall.schema import IDEMPOTENCY_RECEIPT_TABLES
    from recall.provenance_cards import EVIDENCE_CARD_TABLE

    projection = [CURRENT_TABLE, CURRENT_EVENTS_TABLE, CURRENT_STATE_TABLE]
    redaction = [PostgresMaterializationOutbox.TABLE, FACT_REDACTIONS_TABLE, IDEMPOTENCY_RECEIPT_TABLES[0]]
    required = [FACT_LEDGER_TABLE, EVIDENCE_CARD_TABLE]
    relations = [*required, *projection, *redaction]
    if operation == "projection":
        required += projection
    elif operation == "redaction":
        required += redaction
    with psycopg.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S) as conn:
        conn.execute("SET statement_timeout = '5s'")
        row = conn.execute(
            "SELECT pg_catalog.bool_and("
            "pg_catalog.to_regclass(name) IS NOT DISTINCT FROM "
            "pg_catalog.to_regclass('public.' || pg_catalog.quote_ident(name)) "
            "AND (NOT (name = ANY(%s::text[])) OR pg_catalog.to_regclass(name) IS NOT NULL)) "
            "FROM pg_catalog.unnest(%s::text[]) AS relations(name)",
            (required, relations),
        ).fetchone()
    return row == (True,)


def _public_fact_dsn(dsn: str) -> str:
    """Bind the search path at startup on the connection that uses these relations."""
    from psycopg.conninfo import make_conninfo

    from recall.dsn_security import _connection_parameters

    options = _connection_parameters(dsn).get("options", "")
    return make_conninfo(dsn, options=f"{options} -c search_path=pg_catalog,public,pg_temp".strip())


def fact_write_targets(
    serving_dsn: str, env: Mapping[str, str] | None = None, *, operation: FactOperation = "ledger",
) -> tuple[str, str]:
    """Select the controller and serving DSNs.

    The serving DSN is the default for both targets. With a separately configured writer,
    verify that both connections resolve the managed fact schema in the same PostgreSQL
    database and bind both DSNs to that schema. A writer `require_secure_dsn` refuses raises
    `PermissionError` before any connection, in words that carry no part of its DSN.

    On both connections, every managed fact relation that exists must resolve by its bare name to
    the one in `public`, because the returned DSNs pin the search path to `pg_catalog, public,
    pg_temp`. `operation` selects the relations that must exist: `ledger`, the ledger and evidence
    card tables; `projection`, also the three current facts tables; `redaction`, those of `ledger`
    and the outbox, redactions and receipts tables.

    `ValueError` is raised when the two targets cannot be verified or are not the same database,
    when a connection or its relation check fails (naming the side and the error class), and when
    a required relation is missing or any does not resolve in `public`.
    """
    import os

    from psycopg import Error, OperationalError, ProgrammingError

    from recall.dsn_security import INSECURE_DSN_OPT_OUT, _database_target, require_secure_dsn

    controller_dsn = (os.environ if env is None else env).get(FACT_WRITE_DSN_ENV, "").strip()
    if not controller_dsn:
        return serving_dsn, serving_dsn
    try:
        require_secure_dsn(controller_dsn)
    except PermissionError:
        raise PermissionError(
            f"refusing {FACT_WRITE_DSN_ENV}: it uses the published default credentials against a "
            "non-local host, or its credentials cannot be established. Set a real password in it, "
            f"or set {INSECURE_DSN_OPT_OUT}=1 to accept the risk deliberately."
        ) from None
    try:
        same_target = _database_target(serving_dsn) == _database_target(controller_dsn)
    except (LookupError, OperationalError, ProgrammingError, ValueError):
        raise ValueError(
            f"could not verify the serving DSN and {FACT_WRITE_DSN_ENV} targets. "
            "Specify a single database target in each DSN without a PostgreSQL service."
        ) from None
    if not same_target:
        raise ValueError(f"the serving DSN and {FACT_WRITE_DSN_ENV} must identify the same PostgreSQL database.")
    same_relations = True
    for side, dsn in (("the serving DSN", serving_dsn), (FACT_WRITE_DSN_ENV, controller_dsn)):
        try:
            same_relations = same_relations and _fact_relations_in_public(dsn, operation=operation)
        except Error as exc:
            raise ValueError(
                f"could not verify public fact relations for {side} ({type(exc).__name__})."
            ) from None
    if not same_relations:
        raise ValueError(f"the serving DSN and {FACT_WRITE_DSN_ENV} must resolve fact relations in public.")
    return _public_fact_dsn(controller_dsn), _public_fact_dsn(serving_dsn)


def fact_write_dsn_for(serving_dsn: str, env: Mapping[str, str] | None = None) -> str:
    """Select the controller DSN for a fact operation that opens only the writer."""
    controller_dsn, _ = fact_write_targets(serving_dsn, env)
    return controller_dsn


def fact_backend_for(store: Any, backend: Callable[..., _V], dsn: str) -> _V:
    """Open the fact family's PostgreSQL `backend` on `dsn` for `store`: its tenant, and its
    statement timeout when it has one. A store with none, or with its limit disabled (0), leaves
    the backend's own default, which refuses to run without a limit."""
    timeout_ms = getattr(store, "_statement_timeout_ms", None)
    if not timeout_ms:
        return backend(dsn, tenant_id=store.tenant)
    return backend(dsn, tenant_id=store.tenant, statement_timeout_ms=timeout_ms)


def fact_ledger_for(store: object, env: Mapping[str, str] | None = None) -> Any | None:
    """The fact ledger `recall_apply_fact` writes for `store`, or None for a store that has none.

    A lite store's ledger is in its own file. A PostgreSQL store's is written through the
    controller role (`RECALL_FACT_WRITE_DSN` in `env`), else the store's own DSN, as
    `recall.application.provenance` resolves it when `env` is the MCP runtime environment. With no `env`
    it reads the process environment, which lacks a DSN the server resolved from a secret, so
    an MCP caller passes its runtime environment.
    """
    from recall.lite import LiteStore
    from recall.store import PgVectorStore

    if isinstance(store, LiteStore):
        from recall.lite.facts import LiteFactLedger

        return LiteFactLedger(store)
    if isinstance(store, PgVectorStore):
        from recall.fact_ledger import PostgresFactLedger

        return fact_backend_for(store, PostgresFactLedger, fact_write_dsn_for(store.dsn, env))
    return None


@dataclass
class FactErasure:
    """What a deletion owes the fact ledger, prepared while the memos' rows still exist.

    `retract()` appends the retractions and answers how many facts left the ledger's listing for
    every date (`retracted_facts`); for a withdrawal, how many facts it takes a statement of back
    that no remaining memo lists, listed before or not (`withdrawn_facts`). `redact()`, run
    after it, erases the values those memos supplied (`recall.fact_redaction`) and answers how many
    fact values it erased. Both run after the chunks are deleted, and both are no-ops when there
    is nothing left to do, so a forget re-run with the same names completes either. `withdrew()`,
    after `retract()`, answers whether a statement of the memos it touches is withdrawn: by a
    `withdrawn` event it appended, or one an earlier withdrawal of them appended, whose restate
    may have failed or been cut short. Only that gives back a value the withdrawn statement had
    replaced. `shared_names` holds each file name the caller used that a record or a card ties to a memo
    of which a fact or saved evidence stays, with the sources of every memo it is tied to; `redact()` drops the
    names it left nothing of. No policy was asked
    about those sources, so they decide what the caller may be told and are never shown. `untraced`
    holds the sources a withdrawal found with no record of their chunks (`_left_no_record`).
    """

    retract: Callable[[], int]
    redact: Callable[[], int]
    withdrew: Callable[[], bool] = lambda: False
    shared_names: Mapping[str, set[str]] = field(default_factory=dict)
    untraced: AbstractSet[str] = frozenset()


def chunk_targets(store: ErasureStore, shadow_store: ErasureStore | None) -> list[ErasureStore]:
    """The stores whose chunks a forget erases and a prune records, by chunk id: `store` and the
    shadow, never a generation store, which reads chunks one generation at a time and keeps the
    name rule. One choice for both (CCA CODE-004 of run 20261106T212835Z)."""
    from recall.generation_store import GenerationStore

    return [
        target for target in (store, shadow_store)
        if target is not None and not isinstance(target, GenerationStore)
    ]


def _file_names(names: Collection[str]) -> list[str]:
    """Those of `names` that are no full source path."""
    return sorted(name for name in names if not is_full_source(name))


def sole_recorded_sources(targets: Sequence[ErasureStore], names: Collection[str]) -> dict[str, str]:
    """`{name: source}` for each file name in `names` that the records of one memo alone hold, when that
    memo is gone from every one of `targets`. The caller passes names no stored memo has. A name several
    memos are recorded under stands for none, one still stored under another name included, and a full
    source path is no file name. A store that keeps no names answers nothing."""
    reader = next((target for target in targets if callable(getattr(target, "sources_once_named", None))), None)
    asked = _file_names(names)
    if reader is None or not asked:
        return {}
    forgotten = reader.sources_forgotten_as(asked)
    sole = {
        name: next(iter(sources)) for name, sources in reader.sources_once_named(asked).items()
        if len(sources | forgotten.get(name, set())) == 1
    }
    return _of_gone_memos(targets, sole)


def _of_gone_memos(targets: Sequence[ErasureStore], sources: Mapping[str, str]) -> dict[str, str]:
    """The entries of `sources`, `{name: source}`, whose memo no store of `targets` holds."""
    asked = sorted(set(sources.values()))
    stored = {source for target in targets if asked for source in target.chunk_ids_for_sources(asked)}
    return {name: source for name, source in sources.items() if source not in stored}


@dataclass(frozen=True)
class _CitedMemos:
    """The memos the cards cite and the requested file names are tied to, as they are before this call
    writes anything. `latest` is the latest record of each cited chunk that has one; `memo_of` the source
    of the memo each chunk belongs to, "" for one stored by a memo no requested name is tied to; `named`
    the source of every memo each requested file name is tied to: what it serves, what the records hold
    under it, and what a card cites under it.

    A chunk belongs to the memo that stores it, else to the one its latest record names. `taken` holds
    those an erasure recorded for one memo and another stores now: their cards may be of either, and only
    the name of a card says of which, so `memo_of` and `latest` lack them."""

    latest: Mapping[str, ChunkRecord]
    memo_of: Mapping[str, str]
    named: Mapping[str, set[str]]
    taken: AbstractSet[str]


def _cited_memos(
    references: set[tuple[str, str]], targets: list[ErasureStore], requested: Collection[str],
    resolved: Mapping[str, list[str]],
) -> _CitedMemos:
    """`_CitedMemos` for the file names in `requested`; no name is tied on a store that keeps no names."""
    chunks = sorted({chunk_id for _, chunk_id in references if chunk_id})
    held = {chunk_id for target in targets if chunks for chunk_id in target.present_chunk_ids(chunks)}
    # One read: the stores of one tenant share its audit records, and the prune and the forget
    # write theirs to the primary store (CCA PERF-003 of run 20261106T212835Z).
    reader = next((target for target in targets if callable(getattr(target, "latest_chunk_records", None))), None)
    latest = reader.latest_chunk_records(chunks) if reader is not None and chunks else {}
    reader = next((target for target in targets if callable(getattr(target, "sources_once_named", None))), None)
    names = _file_names(requested)
    named = {name: set(resolved.get(name, ())) for name in names} if reader is not None else {}
    if reader is not None and names:
        # A memo recorded under a name need not be cited, and one a forget recorded has redacted cards.
        for recorded in (reader.sources_forgotten_as(names), reader.sources_once_named(names)):
            for name, sources in recorded.items():
                named[name].update(sources)
    cited = [(name, chunk_id) for name, chunk_id in references if name in named and chunk_id]
    for name, chunk_id in cited:
        if chunk_id in latest:
            named[name].add(latest[chunk_id].source)
    known = sorted({latest[chunk_id].source for chunk_id in held.intersection(latest)}.union(*named.values()))
    stored = {
        chunk_id: source for target in targets if known
        for source, ids in target.chunk_ids_for_sources(known).items() for chunk_id in ids
    }
    # A release that recorded no rename left the chunk of a memo stored under another name as its only trace.
    unrecorded = sorted({chunk_id for _, chunk_id in cited if chunk_id in held}.difference(stored))
    for target in targets if unrecorded else ():
        stored.update((chunk_id, chunk.source) for chunk_id, chunk in target._chunks_by_ids(unrecorded).items())
    for name, chunk_id in cited:
        if chunk_id in stored:
            named[name].add(stored[chunk_id])
    taken = {
        chunk_id for chunk_id in held.intersection(latest)
        if latest[chunk_id].kind == FORGET_SOURCE_CHUNKS and stored.get(chunk_id) != latest[chunk_id].source
    }
    latest = {chunk_id: record for chunk_id, record in latest.items() if chunk_id not in taken}
    memo_of = {chunk_id: record.source for chunk_id, record in latest.items()}
    memo_of.update((chunk_id, stored.get(chunk_id, "")) for chunk_id in held - taken)
    return _CitedMemos(latest, memo_of, named, taken)


def _named_by_a_record(
    cited: _CitedMemos, targets: list[ErasureStore], resolved: Mapping[str, list[str]],
) -> set[str]:
    """The absolute sources the requested file names that serve nothing stand for (`sole_recorded_sources`),
    so that such a name decides a memo a card cites, under whichever name, as its full source path does.
    A name also cited for another memo stands for none: a release that recorded no names may have
    removed or renamed that one (owner decision 2026-11-07). A memo no card cites is decided by its path
    only."""
    sole = sole_recorded_sources(targets, [name for name in cited.named if not resolved.get(name)])
    sources = {record.source for record in cited.latest.values()}
    return {source for name, source in sole.items() if source in sources and cited.named[name] == {source}}


def recorded_names(targets: Sequence[ErasureStore], sources: list[str]) -> dict[str, set[str]]:
    """`{source: {name, ...}}`: the names the removal, rename and supersession records of `targets` hold for
    each of `sources`, the source itself where one kept no file name."""
    known: dict[str, set[str]] = {}
    for target in targets if sources else ():
        for found in (target.names_once_recorded(sources), target.erasure_subjects(sources, recorded=True)):
            for source, names in found.items():
                known.setdefault(source, set()).update(names)
    return known


RecordReader = Callable[[ErasureStore, list[str]], Mapping[str, Collection[str]]]


def read_each(
    targets: Sequence[ErasureStore | None], readers: tuple[RecordReader, ...], names: list[str],
) -> dict[str, set[str]]:
    """`{name: {source, ...}}`: what every one of `readers` answers `names` on each store of `targets`."""
    found: dict[str, set[str]] = {}
    for store in [target for target in targets if target is not None]:
        for read in readers:
            for name, sources in read(store, names).items():
                found.setdefault(name, set()).update(sources)
    return found


def memos_recorded_under(targets: Sequence[ErasureStore | None], names: list[str]) -> dict[str, set[str]]:
    """`{name: {source, ...}}`: the memos recorded as having had each of `names`, or as erased by it."""
    return read_each(targets, (
        lambda store, asked: store.sources_once_named(asked),
        lambda store, asked: store.sources_forgotten_as(asked),
    ), names)


def stored_subject_rows(target: PgVectorStore, sources: list[str]) -> list[tuple[Any, ...]]:
    """`target._erasure_subject_rows(sources)` of the memos it stores. That read also answers for a memo pruned
    while its `supersedes:` waited for a person, which is gone: no index can verify it again, and its records
    decide it."""
    waiting = set(target.pruned_sources_for_erasure(sources))
    pruned = waiting - target.sources_for_identifiers(sorted(waiting)).keys() if waiting else waiting
    return [row for row in target._erasure_subject_rows(sources) if row[0] not in pruned]


def add_memos_withdrawn_by_record(
    targets: Sequence[PgVectorStore], requested: list[str], resolved: dict[str, list[str]], reader: RecordReader,
) -> None:
    """Add to `resolved` the memos with no rows of which `reader` finds what they declared to supersede, by any
    name recorded for them, each with every other memo recorded under that name, so that
    `refuse_ambiguous_names` sees them all."""
    # A memo forgotten or pruned earlier has no rows left, only the record of what it retired or
    # still asks to retire; erasing it by a name it had is how that record is reached.
    had = memos_recorded_under(targets, requested)
    known = sorted({*requested, *(source for sources in had.values() for source in sources)})
    recorded = read_each(targets, (reader,), known)
    declared = {source for sources in recorded.values() for source in sources}
    # Rows, not `sources_for_identifiers`: that also finds a forgotten memo a manifest still lists.
    stored = {row[0] for target in targets if declared for row in stored_subject_rows(target, sorted(declared))}
    gone = declared - stored
    for name in requested:
        memos = {*resolved.get(name, ()), *recorded.get(name, ()), *had.get(name, ())}
        # A name that is itself the memo's source names no other memo.
        memos = {name} if name in memos else memos
        if not gone.isdisjoint(memos):
            resolved[name] = sorted(memos)


def forgotten_under_allowed_names(
    store: PgVectorStore, shadow_store: PgVectorStore | None, source: str, decide: Callable[[str], PolicyDecision],
) -> bool:
    """Whether what an erasure left of the memo `source` may be reached by a file name, though its path is
    refused: it has no row, no rule denies its path, and `decide` allows every name an erasure of it used
    (`forget_source_aliases`) and every file name its records hold. An erasure by its path of a memo still
    indexed used the path, which no rule allows here. Records that hold no file name at all cannot rule out a
    denied one; a generation store writes none, so there the names its erasures used decide alone."""
    path = decide(source)
    if path.classification is not None and not path.allowed:
        return False
    targets = [target for target in (store, shadow_store) if target is not None]
    if any(stored_subject_rows(target, [source]) for target in targets):
        return False
    used = {name for target in targets for name in target.forgotten_source_aliases([source])}
    names = recorded_names(targets, [source]).get(source, set())
    return bool(used) and names != {source} and all(decide(name).allowed for name in used | (names - {source}))


def _names_of_nameless_memos(targets: Sequence[ErasureStore], alone: Mapping[str, str]) -> set[str]:
    """The names in `alone`, `{name: source}` of the one memo each had, that decide a memo gone from
    `targets` whose removal and supersession records hold no other name. docs/SECURITY_MODEL.md states the
    limits under a policy."""
    gone = _of_gone_memos(targets, alone) if alone else {}
    known = recorded_names(targets, sorted(set(gone.values())))
    return {name for name, source in gone.items() if source in known and known[source] <= {source, name}}


def _erased_under_a_name(
    store: ErasureStore, targets: list[ErasureStore], named: Collection[str],
    may_use: Callable[[Collection[str]], set[str]],
) -> set[str]:
    """The sources an earlier erasure recorded under a file name in `named`, which a repeat by that name
    completes though another memo had it too. Not one pruned since, which is a state and not a decision
    (differential review of CCA run 20261107T140808Z), nor one a store of `targets` holds again, nor one
    whose records hold other names only: a card alone gave it that name. `may_use` answers by which of
    the names it is given the caller may reach what an erasure left of every memo recorded under them."""
    forgotten_as = getattr(store, "sources_forgotten_as", None)
    names = _file_names(named)
    recorded: Mapping[str, Collection[str]] = forgotten_as(names) if callable(forgotten_as) and names else {}
    sources = sorted({source for found in recorded.values() for source in found})
    if not sources:
        return set()
    latest_of, names_of = getattr(store, "latest_source_records", None), getattr(store, "names_once_recorded", None)
    latest = latest_of(sources) if callable(latest_of) else {}
    known = names_of(sources) if callable(names_of) else {}
    kept = {source for target in targets for source in target.chunk_ids_for_sources(sources)}
    kept.update(source for source, record in latest.items() if record.kind == PRUNE_SOURCE_CHUNKS)
    completed = {
        (name, source) for name, found in recorded.items() for source in found
        if source not in kept and (name in known.get(source, ()) or known.get(source, set()) <= {source})
    }
    usable = may_use({name for name, _ in completed})
    return {source for name, source in completed if name in usable}


def _names_that_left_a_fact(
    references: set[tuple[str, str]], cited: _CitedMemos, decided: AbstractSet[str],
) -> dict[str, set[str]]:
    """`FactErasure.shared_names`: the requested names tied to a memo a card cites by a chunk that is not
    in `decided`, those this call erases."""
    left = {cited.memo_of[chunk] for _, chunk in references if chunk in cited.memo_of and chunk not in decided}
    return {name: sources for name, sources in cited.named.items() if not left.isdisjoint(sources)}


def _named_and_gone(
    named: Collection[str], targets: list[ErasureStore], resolved: Mapping[str, list[str]],
) -> set[str]:
    """The absolute sources in `named` that serve nothing now and that the indexer's prune or a forget
    recorded, cited by a card or not (CCA FA-1-5 of run 20261222T093725Z). A root-relative
    name decides none of them: a memo pruned by a version before prune records held
    names left no record of its name, so a namesake cannot be ruled out (CCA FA-2-1)."""
    reader = next((target for target in targets if callable(getattr(target, "latest_source_records", None))), None)
    unserved = sorted(name for name in named if not resolved.get(name))
    if reader is None or not unserved:
        return set()
    return set(reader.latest_source_records(unserved))


def _left_no_record(gone_sources: set[str], targets: list[ErasureStore]) -> set[str]:
    """The `gone_sources` with no prune or forget record of their chunks, read once this erasure wrote
    its own: they had no rows, and only the name a card cites can tie a fact to one. Empty on a store
    that keeps no such records."""
    reader = next((target for target in targets if callable(getattr(target, "latest_source_records", None))), None)
    if reader is None:
        return set()
    return gone_sources.difference(reader.latest_source_records(sorted(gone_sources)))


def prepare_fact_erasure(
    ledger: ErasureLedger,
    store: ErasureStore,
    shadow_store: ErasureStore | None,
    *,
    named: Collection[str],
    erased: Collection[str],
    redactor: FactRedactor | None = None,
    withdraw: bool = False,
    may_use: Callable[[Collection[str]], set[str]] = set,
) -> FactErasure:
    """Prepare, before any chunk is deleted, the retraction and redaction a deletion owes the ledger.

    With `withdraw` it is a withdrawal instead (`recall_withdraw`): the facts are taken back with
    `withdrawn` events, which also undo the supersessions they made
    (`recall.fact_ledger.plan_withdrawals`), on the same names. The redaction is the same either
    way, since a withdrawn memo is deleted like a forgotten one.

    A card names its memo by the root-relative file a search hit shows, while deletion keys on the
    absolute source, so every card's name is resolved here, while its rows still exist: the cards
    every ledger event cites and, with a `redactor`, the card table's. `erased` is the absolute
    sources about to be deleted; `named` is every name the caller used for them (a forget's
    requested identifiers, or the erased sources themselves); a file name nothing serves also names the
    one memo recorded as having had it (`_named_by_a_record`).

    On a lite store or the legacy table a card is of the memo its chunk belongs to (`_CitedMemos`), and
    that memo alone decides, never the card's name. This call decides the memos it deletes, those `named`
    holds by their source, those a file name in `named` stands for (`_named_by_a_record`,
    `_names_of_nameless_memos`), and those an earlier erasure recorded under such a name, so that a
    repeat completes it (`_erased_under_a_name`). A card is TOUCHED when this call decides its memo, and
    GONE when it does or when the latest record of its chunk is an erasure. A chunk stored after the
    deletion is evidence, and so is one the indexer last recorded removing (`prune_source_chunks`): a memo
    deleted from disk or shortened is a state, and only that record tells it from a forgotten one.

    The name decides a card whose chunk has neither a row nor a record, or was erased of one memo and is
    stored by another now (`_CitedMemos.taken`), and every card on a generation store, which has no such
    records: it is GONE when the name resolves to nothing outside `erased` (nothing at all when an earlier
    deletion took it), TOUCHED when `named` holds it or it stood for a memo this call decides. A card whose name was not known here (applied while this ran)
    counts as surviving: a retraction may fail to happen, never remove a fact that still has evidence.

    A redacted card (`recall.types.RedactedEvidenceCard`) is gone: its memo was forgotten. It holds a name
    and no chunk, so its name decides it on every store when `may_use` answers the name: whether the caller
    may reach by it what an erasure left of every memo recorded under it. Naming a pruned memo records it as
    forgotten (`forget_source_chunks`) here, before anything is retracted, so preparing writes as well as reads.
    """
    events = tuple(ledger.events)
    references = _card_references(events, redactor)
    cited = {name for name, _ in references}
    # The names the caller used are resolved too, so each that resolves here is recorded below as an
    # alias of the source it erases: a re-run by a root-relative name finds no rows, and that record
    # leads it back to the source and its other names (issue 1616).
    resolved = _resolve_names(store, shadow_store, sorted(cited | set(named)))
    targets = chunk_targets(store, shadow_store)
    memos = _cited_memos(references, targets, named, resolved)
    nameless = _names_of_nameless_memos(targets, {
        name: min(sources) for name, sources in memos.named.items() if not resolved.get(name) and len(sources) == 1
    })
    gone_sources = set(erased)
    by_name = _named_by_a_record(memos, targets, resolved) | _erased_under_a_name(store, targets, named, may_use)
    # Never `touched_names`: forgetting /A/x.md would decide a pruned /B/x.md (CCA BUG-001 of run 20261106T212835Z).
    decided_sources = gone_sources.union(named, by_name)
    touched_names = set(decided_sources)
    touched_names.update(name for name, values in resolved.items() if set(values) & gone_sources)
    for target in (store, shadow_store):
        recover = getattr(target, "forgotten_source_aliases", None)
        if callable(recover):
            touched_names.update(recover(sorted(decided_sources)))
    # Asked before anything is recorded, so that a memo this call erases is not counted under its names.
    redacted_names = may_use(touched_names & _redacted_names(events))
    # Keep only source names, never memo text. The mapping must commit before the chunks vanish,
    # so a failed append can be retried with the original absolute source. A source no name resolves to
    # here (a memo withdrawn after its prune) is recorded under itself when the call named it so, else
    # under no name: the record alone refuses a receipt naming it, and a name it held may be another memo's.
    append = getattr(store, "append_audit_event", None)
    names_of = _names_by_source(resolved)
    for source in sorted(gone_sources):
        _record_aliases(store, append, source, sorted(names_of.get(source, ())) or [source] * (source in named))
    erased_chunks = _record_erased_chunks(targets, append, gone_sources)
    memo_of = {**memos.memo_of, **erased_chunks}
    decided = {chunk_id for chunk_id, source in memo_of.items() if source in decided_sources}
    decided.update(chunk_id for name, chunk_id in references if name in nameless and chunk_id in memo_of)
    pruned = _record_decided(store, append, references, memos.latest, decided.difference(erased_chunks))
    # The absolute sources this erasure removes: a tool's receipt (report_use, report_stale, forget)
    # names a memo by its source, not by its card's root-relative name (CCA BUG-001 of run
    # 20261107T140808Z). One this call names by its source counts though no card cites it.
    forgotten = gone_sources | by_name | pruned | _named_and_gone(named, targets, resolved)
    # Look again after deletion, as `remaining` does: a chunk indexed again is evidence again. One ids-only
    # read per target, on the first card asked about (CCA CODE-001 and PERF-002 of run 20261106T121445Z).
    asked = sorted(({chunk_id for _, chunk_id in references if chunk_id} - memos.taken).union(erased_chunks))
    present = _settled(lambda: {cid for target in targets for cid in target.present_chunk_ids(asked)})
    prepared = _PreparedErasure(
        ledger=ledger, events=events, store=store, shadow_store=shadow_store, redactor=redactor, withdraw=withdraw,
        names=sorted(cited), known=cited, touched_names=touched_names, redacted_names=redacted_names,
        latest=memos.latest, memo_of=memo_of, decided=decided, forgotten=forgotten, targets=targets, present=present,
        names_left=partial(_names_that_left_a_fact, references, memos),
    )
    return FactErasure(
        retract=prepared.retract, redact=prepared.redact, withdrew=prepared.withdrew,
        shared_names=prepared.shared_names, untraced=_left_no_record(gone_sources, targets) if withdraw else frozenset(),
    )


def _redacted_names(events: Sequence[FactEvent]) -> set[str]:
    """The names of the cards an earlier redaction left without a chunk."""
    from recall.types import RedactedEvidenceCard

    return {
        card.source for event in events for card in event.evidence_cards if isinstance(card, RedactedEvidenceCard)
    }


def _card_references(events: Sequence[FactEvent], redactor: FactRedactor | None) -> set[tuple[str, str]]:
    """The memo names and chunk IDs from unredacted ledger and standalone cards."""
    from recall.types import RedactedEvidenceCard

    references = {
        (card.source, card.chunk_id)
        for event in events
        for card in event.evidence_cards
        if not isinstance(card, RedactedEvidenceCard)
    }
    if redactor is not None:
        references.update(redactor.card_references())
    return references


def _record_decided(
    store: ErasureStore, append: Any, references: set[tuple[str, str]], latest: Mapping[str, ChunkRecord],
    chunks: AbstractSet[str],
) -> set[str]:
    """Record as forgotten each pruned memo whose cited `chunks` this call decides without deleting them,
    and answer the sources of those memos.

    A memo pruned from disk is a state, not a decision (owner decision 2026-11-06, CCA STAKES-001
    of run 20261105T225204Z): a card whose chunk's latest record is the indexer's prune survives,
    so a fact it also states is hidden while the memo is away instead of retracted for good. No
    record means gone, as before: a memo forgotten before these records existed stays forgotten.
    A pruned memo this call names, by its source or by a root-relative name that stands for it
    alone (`prepare_fact_erasure`), is a decision; it is recorded as forgotten first, with the
    names it was decided under, so a later forget reads it so even when this call's redaction
    fails and a bare name stays ambiguous once it stood for it (CCA STAKES-001 of run
    20261107T124651Z, DOC-001). The record repeats the names that decide the memo
    (`recall.chunk_records.names_by_source`), since a policy reads a record without names as one of
    unknown name and refuses the memo's path (CCA FA-1-1 of run 20261223T123329Z).
    """
    decided: dict[str, set[str]] = {}
    for chunk_id in chunks & latest.keys():
        kind, source = latest[chunk_id]
        if kind == PRUNE_SOURCE_CHUNKS:
            decided.setdefault(source, set()).add(chunk_id)
    if not decided:
        return set()
    aliases_by_chunk: dict[str, set[str]] = {
        chunk_id: set() for chunk_ids in decided.values() for chunk_id in chunk_ids
    }
    for name, chunk_id in references:
        chunk_aliases = aliases_by_chunk.get(chunk_id)
        if chunk_aliases is not None:
            chunk_aliases.add(name)
    read_names = getattr(store, "names_once_recorded", None)
    earlier_names: dict[str, set[str]] = read_names(sorted(decided)) if callable(read_names) else {}
    for source, chunk_ids in sorted(decided.items()):
        aliases = sorted({name for chunk_id in chunk_ids for name in aliases_by_chunk[chunk_id]})
        _record_aliases(store, append, source, aliases)
        if callable(append):
            names = {"names": sorted(earlier_names[source])} if source in earlier_names else {}
            append(FORGET_SOURCE_CHUNKS, {"chunk_ids": sorted(chunk_ids), **names}, source_uri=source)
    return set(decided)


def _resolve_names(
    store: ErasureStore, shadow_store: ErasureStore | None, asked: list[str],
) -> dict[str, list[str]]:
    """What each name resolves to now in `store` and the shadow, each source once per name."""
    resolved: dict[str, list[str]] = dict(store.sources_for_identifiers(asked)) if asked else {}
    if shadow_store is not None and asked:
        for name, values in shadow_store.sources_for_identifiers(asked).items():
            bucket = resolved.setdefault(name, [])
            bucket.extend(value for value in values if value not in bucket)
    return resolved


def _names_by_source(resolved: Mapping[str, list[str]]) -> dict[str, set[str]]:
    """The names each source is resolved from, each once though a name lists the source twice."""
    names: dict[str, set[str]] = {}
    for name, sources in resolved.items():
        for source in sources:
            names.setdefault(source, set()).add(name)
    return names


def _record_aliases(store: ErasureStore, append: Any, source: str, aliases: list[str]) -> None:
    """Record `aliases` as names of `source`, through the store's `append` (None where it keeps no
    audit records); the event id hashes them, so a retry with the same names adds no second record.
    With none, the record says that `source` was erased and gives it no name."""
    if callable(append):
        identity = json.dumps([store.tenant, source, aliases], ensure_ascii=False)
        append(
            FORGET_SOURCE_ALIASES, {"aliases": aliases}, source_uri=source,
            event_id="forget_alias_" + hashlib.sha256(identity.encode()).hexdigest(),
        )


def _record_erased_chunks(
    targets: list[ErasureStore], append: Any, gone_sources: set[str],
) -> dict[str, str]:
    """`{chunk_id: source}` of what this deletion erases, each source's recorded with its file names
    before its rows vanish.

    A card citing one is gone although a memo another root holds under the same root-relative
    name is still served (owner decision 2026-11-06, CCA SEC-001). Chunk ids hash the absolute
    source, so they never name another root's chunk. A generation store reads chunks per
    generation only, so there it stays the name rule: a retraction may fail to happen, never
    remove a fact that still has evidence.
    """
    # Ids and file names only, under the erasure lock (CCA PERF-001 of run 20261106T121445Z).
    ids_of: dict[str, set[str]] = {}
    names_of: dict[str, set[str]] = {}
    for target in targets:
        for source, ids in target.chunk_ids_for_sources(sorted(gone_sources)).items():
            ids_of.setdefault(source, set()).update(ids)
        read_names = getattr(target, "names_to_record", None)
        if callable(read_names) and gone_sources:
            for source, names in read_names(sorted(gone_sources)).items():
                names_of.setdefault(source, set()).update(names)
    for source in sorted(gone_sources):
        ids = sorted(ids_of.get(source, ()))
        # Recorded before the rows vanish, like the aliases, so a forget re-run after a failed
        # retraction or redaction, which deletes nothing, still knows them (CCA BUG-001). Never text.
        # One record per forget, never merged with an earlier one: the latest record of a chunk
        # decides whether it was forgotten or only pruned. The names make a bare name ambiguous
        # later (CCA BUG-001 of run 20261223T123329Z); as aliases they would make every card of
        # that name touched by a repeat of this forget.
        if ids and callable(append):
            recorded_names = {"names": sorted(names_of[source])} if source in names_of else {}
            append(FORGET_SOURCE_CHUNKS, {"chunk_ids": ids, **recorded_names}, source_uri=source)
    return {chunk_id: source for source, ids in ids_of.items() for chunk_id in ids}


@dataclass
class _PreparedErasure:
    """The retraction and redaction `prepare_fact_erasure` prepared, run after the chunks are
    deleted. `names` are the card names known before the deletion, `touched_names` those that stand for a
    memo this call decides, and `redacted_names` those of them that reach a redacted card; `memo_of` and
    `latest` are those of `_CitedMemos`, and `decided` the chunks of the memos this call decides.
    `names_left` answers `FactErasure.shared_names` for the chunks an erasure finishes."""

    ledger: ErasureLedger
    events: tuple[FactEvent, ...]
    store: ErasureStore
    shadow_store: ErasureStore | None
    redactor: FactRedactor | None
    withdraw: bool
    names: list[str]
    known: set[str]
    touched_names: set[str]
    redacted_names: set[str]
    latest: Mapping[str, ChunkRecord]
    memo_of: Mapping[str, str]
    decided: set[str]
    forgotten: set[str]
    targets: list[ErasureStore]
    present: Callable[[], set[str]]
    names_left: Callable[[AbstractSet[str]], dict[str, set[str]]]
    shared_names: dict[str, set[str]] = field(init=False)
    remaining: Callable[[], dict[str, list[str]]] = field(init=False)
    withdrawals: list[FactEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Look again after deletion. Concurrent forgets may each have observed the other's memo
        # before either deletion; the last committer must see that both are now gone.
        self.remaining = cache(partial(_resolve_names, self.store, self.shadow_store, self.names))
        self.shared_names = self.names_left(self.decided)

    def chunk_gone(self, chunk_id: str) -> bool:
        return chunk_id in self.decided and chunk_id not in self.present()

    def touched(self, card: EvidenceCard) -> bool:
        from recall.types import RedactedEvidenceCard

        if isinstance(card, RedactedEvidenceCard):
            return card.source in self.redacted_names
        if card.chunk_id in self.memo_of:
            return card.chunk_id in self.decided
        return card.source in self.touched_names

    def gone_name(self, name: str) -> bool:
        return name in self.known and not self.remaining().get(name)

    def gone(self, card: EvidenceCard) -> bool:
        from recall.types import RedactedEvidenceCard

        if isinstance(card, RedactedEvidenceCard) or self.chunk_gone(card.chunk_id):
            return True
        if card.chunk_id in self.present():
            return False
        record = self.latest.get(card.chunk_id)
        # No record: nothing told of the chunk, or another erasure deleted it since this was prepared.
        return self.gone_name(card.source) if record is None else record.kind == FORGET_SOURCE_CHUNKS

    def kept_chunk(self, chunk_id: str) -> bool:
        """Whether the redaction leaves a card of this chunk whatever its name: the chunk is stored, or this
        call did not decide its memo. `redact` excepts those of `left_by_a_cut_erasure`."""
        return chunk_id in self.present() or chunk_id in self.memo_of and chunk_id not in self.decided

    def retract(self) -> int:
        tenant = self.store.tenant
        if self.withdraw:
            written = self.ledger.withdraw_forgotten(tenant_id=tenant, touched=self.touched, gone=self.gone)
            self.withdrawals.extend(written)
            return len(withdrawn_facts((*self.events, *written), written, gone=self.gone))
        plans: list[RetractionPlan] = []
        written = self.ledger.retract_forgotten(
            tenant_id=tenant, touched=self.touched, gone=self.gone, plans=plans
        )
        return len(retracted_facts(plans[0], written)) if plans else 0

    def withdrew(self) -> bool:
        if not self.withdraw:
            return False
        if self.withdrawals:
            return True
        earlier = withdrawn_event_ids(self.events)
        return bool(earlier) and any(
            event.event_id in earlier
            and any(self.touched(card) for card in event.evidence_cards)
            for event in self.events
        )

    def left_by_a_cut_erasure(self) -> set[str]:
        """The chunks another erasure recorded and did not redact, cited by any event of a fact this call takes
        back, a refused application included, and by no statement that stands: their cards would keep the value.
        Read from the ledger as `retract` left it, so that a repeat after a cut redaction finds them too."""
        from recall.types import RedactedEvidenceCard

        recorded = {
            chunk_id for chunk_id, record in self.latest.items()
            if record.kind == FORGET_SOURCE_CHUNKS and chunk_id not in self.decided and chunk_id not in self.present()
        }
        if not recorded:
            return set()
        events = tuple(self.ledger.events)
        keys = retracted_keys(events)
        asserted = [event for event in events if event.event_type == "asserted"]
        taken_back = [event for event in asserted if retraction_key(event) in keys]
        facts = {event.fact_id for event in taken_back if any(self.touched(card) for card in event.evidence_cards)}

        def cited(statements: Iterable[FactEvent]) -> set[str]:
            return {
                card.chunk_id for event in statements for card in event.evidence_cards
                if not isinstance(card, RedactedEvidenceCard)
            }

        supporting = cited(event for event in events if event.fact_id in facts)
        return (recorded & supporting) - cited(event for event in asserted if retraction_key(event) not in keys)

    def redact(self) -> int:
        if self.redactor is None:
            return 0
        left = self.left_by_a_cut_erasure()
        # A name nothing serves is erased, a pruned memo carrying it included: its cards and
        # facts stay, its receipts naming it go, as they do when a served memo of that name is
        # forgotten (owner decision 2026-11-07, "erase").
        targets, forgotten = self.targets, self.forgotten
        report = self.redactor.redact(
            erased=lambda name: name in self.touched_names and self.gone_name(name),
            names=sorted(self.touched_names),
            erased_chunk=lambda chunk_id: chunk_id in left or self.chunk_gone(chunk_id),
            chunk_ids=sorted(self.decided | left),
            kept_chunk=lambda chunk_id: chunk_id not in left and self.kept_chunk(chunk_id),
            name_gone=self.gone_name,
            # Only a source nothing serves now: a memo indexed again keeps its receipts.
            sources=sorted(forgotten.difference(*(target.chunk_ids_for_sources(sorted(forgotten)) for target in targets))),
        )
        for name in self.shared_names.keys() - self.names_left(self.decided | left).keys():
            del self.shared_names[name]
        return int(report.facts_redacted)


def _settled(fn: Callable[_P, _V]) -> Callable[_P, _V]:
    """`fn` run once per argument tuple, its failure remembered like its answer.

    `functools.cache` keeps no exception, so a lookup that timed out would be run, and time out,
    again for every check that reads it; here the second caller gets the same error at once.
    """
    answers: dict[tuple[object, ...], _V] = {}
    errors: dict[tuple[object, ...], Exception] = {}

    def call(*args: _P.args, **kwargs: _P.kwargs) -> _V:
        key = (args, tuple(sorted(kwargs.items())))
        if key not in answers and key not in errors:
            try:
                answers[key] = fn(*args, **kwargs)
            except Exception as exc:  # BROAD-CATCH: error-translation  # kept and raised to every caller
                errors[key] = exc
        if key in errors:
            raise errors[key]
        return answers[key]

    return call


def served_sources(
    store: object, *, failures: list[str] | None = None, strict: bool = False,
    env: Mapping[str, str] | None = None,
) -> ServedSources | None:
    """The memo names `store` serves now, with their content, supersession and stating rule on a
    lite or PostgreSQL store; None without a lookup. On a generation store every answer is the
    SERVED generation's, and ONE generation's: the first lookup reads which generation the store
    serves (pinned, fixed, else active) and every lookup is pinned to it, so a promote between two
    lookups cannot pair one generation's names with another's content. Names resolve through
    `served_sources_for_identifiers`, not `sources_for_identifiers`, which spans every generation
    for erasure, so a stated card lives only while that generation holds the content it recorded.
    Presence is the keys of the same resolution, so one query answers both.

    Presence and supersession fail open: when those lookups error every name counts as served and
    unsuperseded, so an outage shows applied facts as the ledger alone would rather than hiding
    all of them. A stated card's two checks, admission and content, fail CLOSED: stated facts are
    recorded with no review, so one whose content cannot be checked is not shown (review of PR 935,
    where a timed-out hash lookup brought an edited memo's old value back beside its new one).
    Either way the answer is incomplete, so each failed lookup is named in `failures` (`presence`,
    `supersession`, `admission`, `content`) for the caller to report (`recall_current_facts`'s
    `served_state`).

    `strict` is for authorization (`recall_apply_fact`): a failed admission or content lookup
    RAISES rather than hiding stated facts, because a hidden fact cannot conflict with anything,
    so the write would be admitted against a value it contradicts. The controller's conflict read
    then refuses the write as `LEDGER_UNAVAILABLE`. Presence and supersession still fail open,
    which on a write only keeps more facts in force.
    """
    lookup = getattr(store, "served_identifiers", None)
    if not callable(lookup):
        return None
    from recall.lite import LiteStore
    from recall.store import PgVectorStore

    if not isinstance(store, (LiteStore, PgVectorStore)):
        return _plain_served(lookup, failures)
    return _ServedLookups(store, failures=failures, strict=strict, env=env).state()


def _record_failure(failures: list[str] | None, what: str) -> None:
    """Name the failed lookup `what` in `failures` once (`served_sources`)."""
    if failures is not None and what not in failures:
        failures.append(what)


def _present(
    names: frozenset[str], look: Callable[[frozenset[str]], Collection[str]], failures: list[str] | None,
) -> Collection[str]:
    """The names `look` says are served; every name when it fails (presence fails open)."""
    try:
        return look(names)
    except Exception:  # BROAD-CATCH: fail-open  # the ledger's own answer, without hiding
        _log.exception("serving lookup for %d memo name(s) failed; hiding no fact", len(names))
        _record_failure(failures, "presence")
        return names


def _plain_served(lookup: Callable[..., Any], failures: list[str] | None) -> ServedSources:
    """Presence alone, for a store that is neither lite nor PostgreSQL."""

    @cache
    def plain(names: frozenset[str]) -> Collection[str]:
        return _present(names, lambda wanted: {str(name) for name in lookup(sorted(wanted))}, failures)

    return plain


class _ServedLookups:
    """The lookups one `served_sources` answer makes of a lite or PostgreSQL store, each run once
    per argument and, on a generation store, pinned to the generation the first one read.

    The served generation only on a generation store; a lite file or the legacy table has one set
    of rows, so its erasure resolver already answers for what it serves, and its
    `served_identifiers` is that resolver's keys.
    """

    def __init__(
        self, store: LiteStore | PgVectorStore, *, failures: list[str] | None, strict: bool,
        env: Mapping[str, str] | None,
    ) -> None:
        from recall.generation_store import GenerationStore
        from recall.stating_rule import stating_rule

        self.store = store
        self.failures = failures
        self.strict = strict
        self.resolve = store.served_sources_for_identifiers
        self.pin = store.pin_generation if isinstance(store, GenerationStore) else None
        self.generation = _settled(lambda: str(store.generation_id))
        self.resolved_names = _settled(self._resolved_names)
        self.hashes_read: dict[str, str] = {}
        self.hash_failure: Exception | None = None
        self.supersession = _settled(self._supersession)
        # Once per read: the rule resolves every prefix on disk.
        self.rule = _settled(lambda: stating_rule(store, env=env))
        self.served = cache(self._served)
        self.content_hashes = cache(self._content_hashes)
        self.stated_admitted = cache(self._stated_admitted)
        self.superseded = cache(self._superseded)

    def state(self) -> ServedSources:
        from recall.provenance_controller import ServedState

        return ServedState(
            self.served, content_hashes=self.content_hashes, superseded_at=self.superseded,
            stated_admitted=self.stated_admitted,
        )

    def pinned(self) -> AbstractContextManager[object]:
        return self.pin(self.generation()) if self.pin is not None else nullcontext()

    def _resolved_names(self, names: frozenset[str]) -> dict[str, list[str]]:
        with self.pinned():
            return dict(self.resolve(sorted(names)))

    def raw_hashes(self, sources: frozenset[str]) -> Mapping[str, str]:
        """The content hash of each of `sources`, "" for one the store lacks.

        One listing asks for several overlapping sets of names. Each source is read once, and the
        first failure answers every later call, so an outage costs one timeout, not one per set.
        """
        if self.hash_failure is not None:
            raise self.hash_failure
        unread = sources.difference(self.hashes_read)
        if unread:
            try:
                with self.pinned():
                    found = self.store.source_raw_hashes_for(sorted(unread))
            except Exception as exc:  # BROAD-CATCH: error-translation  # kept and raised to every caller
                self.hash_failure = exc
                raise
            self.hashes_read.update((source, found.get(source, "")) for source in unread)
        return self.hashes_read

    def _supersession(self) -> SupersessionGraph:
        with self.pinned():
            return store_supersession_graph(self.store)

    def admitting_rule(self) -> StatingRule | None:
        """The operator's stating rule, or None while stating is off (the rule is then a reason)."""
        admits = self.rule()
        return None if isinstance(admits, str) else admits

    def _served(self, names: frozenset[str]) -> Collection[str]:
        return _present(names, lambda wanted: set(self.resolved_names(wanted)), self.failures)

    def _content_hashes(self, names: frozenset[str]) -> dict[str, frozenset[str]]:
        try:
            admits = self.admitting_rule()
            if admits is None:
                return {}
            resolved = self.resolved_names(names)
            raw = self.raw_hashes(frozenset(source for sources in resolved.values() for source in sources))
        except Exception:  # BROAD-CATCH: fail-closed  # no stated fact is current on an error
            # Not None, which `card_liveness` reads as "no content check": that brought an edited
            # memo's old value back as current whenever this lookup timed out while admission,
            # computed from the same cached names, still passed.
            _log.exception("content lookup for %d memo name(s) failed; listing no stated fact", len(names))
            _record_failure(self.failures, "content")
            if self.strict:
                raise
            return {}
        return {
            # Admission and content must come from the same absolute source. A relative
            # alias can also resolve to an excluded namesake with a different hash.
            name: frozenset(raw[source] for source in sources if raw.get(source) and admits.admits(name, source))
            for name, sources in resolved.items()
        }

    def _stated_admitted(self, names: frozenset[str]) -> frozenset[str]:
        """The names whose memos the operator's rule lets state facts now. Fails CLOSED: a rule
        that cannot be computed admits nothing, so no memo states facts on an error."""
        try:
            admits = self.admitting_rule()
            if admits is None or not names:
                return frozenset()
            resolved = self.resolved_names(names)
        except Exception:  # BROAD-CATCH: fail-closed  # no stated fact is current on an error
            _log.exception("stating rule lookup failed; listing no stated fact")
            _record_failure(self.failures, "admission")
            if self.strict:
                raise
            return frozenset()
        return frozenset(
            name for name, sources in resolved.items() if any(admits.admits(name, s) for s in sources)
        )

    def _superseded(self, names: frozenset[str], now: datetime | None = None) -> frozenset[str]:
        """Names a served memo the operator admits supersedes at valid time `now`. A memo that
        may not state facts (an upload, a file outside the prefixes) cannot retire another memo's
        facts either, and an ambiguous reference retires nothing; search's own verdicts are not
        changed by either.

        Every claimant of a target counts, not the edge map's last-row winner: otherwise an upload
        sorting after an admitted claimant would displace it and keep the old value current. A
        claimant retires a memo only while the claimant itself is valid at `now` (the window rule,
        as search applies it); with no instant, every claim applies. A memo is also retired
        through any branch whose every member is admitted: in a, b (expired) superseding a, c
        superseding b, c retires a even when an excluded sibling wins search's single chain.
        Expired intermediates are traversed, excluded intermediates are not. A name two
        roots hold is keyed in the graph by each source (`SupersessionGraph.collided`), and is
        retired when any of them is: looked up by name, it never was (audit SEC-005). A claimant
        forgotten or pruned still retires through its standing record, admitted by the source the
        record names, as the document layer keeps it retiring; a withdrawn one never claims.
        """
        try:
            # Only admitted memos can retire facts, so with stating off nothing can be retired, and
            # the store's supersession graph is not asked at all: that lookup would otherwise run on
            # every read of every PostgreSQL deployment that never turned stating on.
            admits = self.admitting_rule()
            if admits is None:
                return frozenset()
            graph = self.supersession()
            collided = frozenset(name for name in names if name in graph.collided)
            copies = self.resolved_names(collided) if collided else {}
            keys = {
                name: tuple(copies.get(name, ())) if name in collided else (name,)
                for name in names
            }
            claims = _reachable_claims(graph, keys)
            admitted = self._admitted_claimants(admits, claims)
            return frozenset(
                name for name, group in keys.items()
                if any(_retires(key, claims, admitted, graph, now) for key in group)
            )
        except Exception:  # BROAD-CATCH: fail-open  # no memo's facts are retired
            _log.exception("supersession lookup failed; retiring no memo's facts")
            _record_failure(self.failures, "supersession")
            return frozenset()

    def _admitted_claimants(self, admits: StatingRule, claims: Mapping[str, tuple[str, ...]]) -> frozenset[str]:
        """The claimants the rule admits by every source their key resolves to, so ambiguous
        authority retires nothing; the graph's canonical keys are kept, source-qualified copies
        included."""
        wanted = frozenset(claimant for group in claims.values() for claimant in group)
        claimants = self.resolved_names(wanted)
        # A claimant the store no longer serves is a memo forgotten or pruned whose record
        # still stands in the graph; forget keeps retired what it retired (owner decision
        # 2026-10-22), so it is admitted by its record's source (CCA BUG-001).
        unserved = sorted(name for name in wanted if not claimants.get(name))
        if unserved:
            with self.pinned():
                recorded = self.store.recorded_sources_for_identifiers(unserved)
            claimants = {**claimants, **{name: list(values) for name, values in recorded.items() if values}}
        return frozenset(
            name for name, sources in claimants.items()
            if sources and all(admits.admits(name, source) for source in sources)
        )


def _reachable_claims(graph: SupersessionGraph, keys: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """The live claimants of every key reachable from `keys`, each resolved once. This structural
    walk grants no authority; `_retires` stops at every excluded claimant."""
    claims: dict[str, tuple[str, ...]] = {}
    pending = [key for group in keys.values() for key in group]
    while pending:
        key = pending.pop()
        if key in claims:
            continue
        claims[key] = graph.live_claimants(key)
        pending.extend(claimant for claimant in claims[key] if claimant not in claims)
    return claims


def _retires(
    key: str, claims: Mapping[str, tuple[str, ...]], admitted: frozenset[str], graph: SupersessionGraph,
    now: datetime | None,
) -> bool:
    """Whether an admitted claimant valid at `now` retires `key`, through admitted claimants only."""
    # Each node is visited once per starting copy, without enumerating paths. The
    # starting copy is already seen, so a cycle cannot make it retire itself.
    seen = {key}
    pending = [key]
    while pending:
        for claimant in claims.get(pending.pop(), ()):
            if claimant in seen:
                continue
            seen.add(claimant)
            if claimant not in admitted:
                continue
            if now is None or window_contains(graph.windows.get(claimant), now):
                return True
            pending.append(claimant)
    return False


__all__ = [
    "FACT_WRITE_DSN_ENV",
    "FactErasure",
    "fact_backend_for",
    "fact_ledger_for",
    "fact_write_dsn_for",
    "prepare_fact_erasure",
    "served_sources",
]
