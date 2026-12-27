"""Memories a user asked to forget, kept out of what a store returns until a person decides.

`recall.forget_requests` records a request as one `forget_request` audit event naming the sources
it hides, and the decision as one closing event whose id is derived from the request's, so the first
decision wins and nothing is edited in place. A source is hidden while an open request names it.

The rule lives in the stores because every read passes through them. A read that returns content
leaves hidden sources out unless its caller says otherwise; bookkeeping (counts, hashes, erasure
resolution) sees every row. `tests/test_hidden_sources.py` lists every read of the chunk table and
fails on one nobody classified.

An artifact built from the corpus and kept (a graph, an index of vectors) is built with
`including_hidden()`: it outlives the request, and a dismissed request must not leave a gap in it.
Its reader filters.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeVar

from recall_rules.forget_requests import (
    CLOSED_SUFFIX,
    FORGET_REQUEST_EVENT,
    HIDDEN_SOURCES_SQL,
    LITE_HIDDEN_SOURCES_SQL,
)

if TYPE_CHECKING:
    from contextlib import _GeneratorContextManager

    import psycopg

_T = TypeVar("_T")

#: One recorded request: its id, when it was recorded, its payload, and its closing payload or None.
ForgetRequestRow = tuple[str, str, dict[str, Any], dict[str, Any] | None]

#: Stands for a hidden memory that something visible points at, as `recall.records.WITHHELD` does.
WITHHELD = "<withheld>"

_Mode = Literal["exclude", "include", "only"]
_MODE: ContextVar[_Mode] = ContextVar("recall_hidden_sources", default="exclude")


@contextmanager
def _reading(mode: _Mode) -> Iterator[None]:
    token = _MODE.set(mode)
    try:
        yield
    finally:
        _MODE.reset(token)


def including_hidden() -> _GeneratorContextManager[None]:
    """Read every row in this block, or in the function it decorates: for an artifact that is kept,
    and for the person deciding.

    A generator reads the mode when it is first advanced, so drain it inside the block.
    """
    return _reading("include")


def only_hidden() -> _GeneratorContextManager[None]:
    """Read hidden rows only in this block."""
    return _reading("only")


class SourceRule(NamedTuple):
    """Which sources a read may return: all but `sources`, or `sources` alone."""

    only: bool
    sources: frozenset[str]

    def admits(self, source: str) -> bool:
        return (source in self.sources) is self.only


def source_rule(hidden: Callable[[], frozenset[str]]) -> SourceRule | None:
    """The rule for a read made now, or None when it may return every row."""
    mode = _MODE.get()
    if mode == "include":
        return None
    sources = hidden()
    return SourceRule(mode == "only", sources) if sources or mode == "only" else None


def hidden_from_reader(store: Any) -> frozenset[str]:
    """The sources a read of `store` leaves out now: what a cache of its content is keyed on, and
    empty for a store that keeps no requests."""
    read = getattr(store, "hidden_sources", None)
    if not callable(read) or _MODE.get() != "exclude":
        return frozenset()
    found: frozenset[str] = read()
    return found


def hidden_names(store: Any, names: set[str]) -> set[str]:
    """Those of `names` (a memory's file or source) that belong to a hidden memory."""
    if not names or not hidden_from_reader(store):
        return set()
    with only_hidden():
        return set(store.served_identifiers(sorted(names)))


def served_only(found: dict[str, list[str]], rule: SourceRule | None) -> dict[str, list[str]]:
    """`{identifier: [source, ...]}` with only the sources `rule` admits, and no empty entry."""
    if rule is None:
        return found
    shown = {name: [source for source in sources if rule.admits(source)] for name, sources in found.items()}
    return {name: sources for name, sources in shown.items() if sources}


class HiddenSourcesMixin:
    """The hidden sources of a PostgreSQL store, and the predicates that apply them."""

    _audit_table_seen = False

    if TYPE_CHECKING:
        _tenant: str
        _SOURCE_COL: str

        @property
        def record_scope(self) -> str: ...

        def _with_retry(self, op: Callable[[psycopg.Connection], _T]) -> _T: ...
        def _row_scope(self, alias: str = "") -> tuple[str, dict[str, Any]]: ...
        def _row_scope_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]: ...

    def _read_hidden_sources(self) -> frozenset[str]:
        def _op(conn: psycopg.Connection) -> list[tuple[Any, ...]]:
            if not self._audit_table_seen:
                # A schema from before migration 0008 has nowhere to record a request.
                row = conn.execute("SELECT to_regclass('recall_audit_events')").fetchone()
                if row is None or row[0] is None:
                    return []
                self._audit_table_seen = True
            return conn.execute(
                HIDDEN_SOURCES_SQL, (self._tenant, FORGET_REQUEST_EVENT, self.record_scope, CLOSED_SUFFIX)
            ).fetchall()

        return frozenset(str(row[0]) for row in self._with_retry(_op))

    def hidden_sources(self) -> frozenset[str]:
        """The sources open forget requests hide. A failed lookup raises: it never reads as none."""
        return self._read_hidden_sources()

    def forget_request_rows(self, ids: Sequence[str] | None = None) -> list[ForgetRequestRow]:
        """The forget requests recorded for this corpus with these ids, or without ids the open
        ones; oldest first."""
        chosen = "c.event_id IS NULL" if ids is None else "o.event_id = ANY(%s)"
        rows = self._with_retry(
            lambda conn: conn.execute(
                "SELECT o.event_id, o.created_at, o.payload, c.payload FROM recall_audit_events o "  # noqa: S608  # two fixed predicates, values bound
                "LEFT JOIN recall_audit_events c ON c.tenant_id = o.tenant_id AND c.event_id = o.event_id || %s "
                "WHERE o.tenant_id = %s AND o.event_type = %s AND o.payload->>'scope' = %s "
                f"AND {chosen} ORDER BY o.created_at, o.event_id",
                (CLOSED_SUFFIX, self._tenant, FORGET_REQUEST_EVENT, self.record_scope,
                 *(() if ids is None else (list(ids),))),
            ).fetchall()
        )
        return [(str(row[0]), row[1].isoformat(), row[2], row[3]) for row in rows]

    def _shown(self, alias: str = "") -> tuple[str, dict[str, Any]]:
        """The predicate that leaves hidden sources out of a statement with named parameters."""
        rule = source_rule(self.hidden_sources)
        if rule is None:
            return "", {}
        test = "= ANY" if rule.only else "<> ALL"
        return f" AND {alias}{self._SOURCE_COL} {test}(%(hidden_sources)s::text[])", {"hidden_sources": sorted(rule.sources)}

    def _shown_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]:
        """`_shown` for a statement with positional parameters."""
        sql, params = self._shown(alias)
        return sql.replace("%(hidden_sources)s", "%s"), tuple(params.values())

    def _shown_rows(self, alias: str = "") -> tuple[str, dict[str, Any]]:
        """`_row_scope` without hidden sources: what a read that returns content is confined to."""
        scope, params = self._row_scope(alias)
        shown, shown_params = self._shown(alias)
        return scope + shown, {**params, **shown_params}

    def _shown_rows_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]:
        """`_shown_rows` for a statement with positional parameters."""
        scope, args = self._row_scope_args(alias)
        shown, shown_args = self._shown_args(alias)
        return scope + shown, (*args, *shown_args)


class LiteHiddenSourcesMixin:
    """The hidden sources of a lite store, and the SQL that applies them."""

    if TYPE_CHECKING:
        _table: str

        def _metadata_values(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]: ...

    def hidden_sources(self) -> frozenset[str]:
        """The sources open forget requests hide. A failed lookup raises: it never reads as none."""
        rows = self._metadata_values(LITE_HIDDEN_SOURCES_SQL, (FORGET_REQUEST_EVENT, CLOSED_SUFFIX))
        return frozenset(str(row[0]) for row in rows)

    def forget_request_rows(self, ids: Sequence[str] | None = None) -> list[ForgetRequestRow]:
        """The forget requests recorded in this file with these ids, or without ids the open ones;
        oldest first."""
        chosen = "c.event_id IS NULL" if ids is None else "o.event_id IN (SELECT value FROM json_each(?))"
        rows = self._metadata_values(
            "SELECT o.event_id, o.created_at, o.payload, c.payload FROM audit_events o "  # noqa: S608  # two fixed predicates, values bound
            "LEFT JOIN audit_events c ON c.event_id = o.event_id || ? WHERE o.event_type = ? "
            f"AND {chosen} ORDER BY o.created_at, o.rowid",
            (CLOSED_SUFFIX, FORGET_REQUEST_EVENT, *(() if ids is None else (json.dumps(list(ids)),))),
        )
        return [
            (str(request), str(created), json.loads(opened), None if closed is None else json.loads(closed))
            for request, created, opened, closed in rows
        ]

    def _source_rule(self) -> SourceRule | None:
        return source_rule(self.hidden_sources)

    def _shown_sql(self, joiner: str, column: str = "source") -> tuple[str, tuple[str, ...]]:
        """` {joiner} source [NOT] IN (...)` and its parameter; empty when every row may be read."""
        rule = self._source_rule()
        if rule is None:
            return "", ()
        test = "IN" if rule.only else "NOT IN"
        shown = f" {joiner} {column} {test} (SELECT value FROM json_each(?))"  # noqa: S608  # fixed words, values bound
        return shown, (json.dumps(sorted(rule.sources)),)
