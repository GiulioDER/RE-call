"""PostgreSQL chunk lookup, streaming, and source-neighbor reads."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import uuid4

import psycopg

from recall.source_scope import Scope
from recall.store_sql import _first_write_sql, _integer_ord_sql, _ord_rank_sql
from recall.types import Chunk

_T = TypeVar("_T")

#: Rows per round trip of a whole corpus scan that leaves the text out (`textless_chunk_rows`).
TEXTLESS_BATCH_SIZE = 1000


def textless_chunk_rows(store: object) -> Iterator[tuple[Chunk, datetime | None]] | None:
    """Every chunk of `store` without its text, beside the instant it was first indexed.

    None when the store has no such reader; what to read instead is the caller's decision.
    """
    reader = getattr(store, "_iter_chunks_with_times", None)
    if not callable(reader):
        return None
    rows: Iterator[tuple[Chunk, datetime | None]] = reader(TEXTLESS_BATCH_SIZE, include_text=False)
    return rows


def _wanted_chunk_ids(chunk_ids: Sequence[str]) -> list[str]:
    """Validate a batch of chunk ids and return them deduplicated in request order."""
    if isinstance(chunk_ids, (str, bytes, bytearray)):
        raise ValueError("chunk_ids must be a sequence of strings")
    wanted = list(dict.fromkeys(chunk_ids))
    if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in wanted):
        raise ValueError("chunk_ids must contain only non-empty strings")
    return wanted


def _in_request_order(wanted: list[str], chunks: Iterable[Chunk]) -> dict[str, Chunk]:
    """Key fetched chunks by id, in the order they were requested, dropping ids not found."""
    found = {str(chunk.id): chunk for chunk in chunks}
    return {chunk_id: found[chunk_id] for chunk_id in wanted if chunk_id in found}


class ChunkReadMixin:
    if TYPE_CHECKING:
        _table: str
        _tenant: str
        _ID_COL: str
        _SOURCE_COL: str

        def _with_retry(self, op: Callable[[psycopg.Connection], _T]) -> _T: ...
        def _borrowed(self) -> AbstractContextManager[psycopg.Connection]: ...
        def _shown_rows(self, alias: str = "") -> tuple[str, dict[str, Any]]: ...
        def _shown_rows_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]: ...
        def _shown_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]: ...

    def chunk_by_id(self, chunk_id: str) -> Chunk | None:
        """Return one tenant and generation bound chunk without exposing its embedding."""
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("chunk_id must be a non-empty string")
        shown, shown_args = self._shown_args()
        row = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT id, source, text, metadata FROM {self._table} "
                f"WHERE tenant_id = %s{shown} AND id = %s",
                (self._tenant, *shown_args, chunk_id),
            ).fetchone()
        )
        if row is None:
            return None
        return Chunk(id=row[0], source=row[1], text=row[2], metadata=row[3] or {})

    def chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """Return a tenant scoped batch of chunks without exposing embeddings.

        Serving paths often have a bounded set of opaque candidate ids after ranking. Fetching
        that set in one statement keeps database round trips constant and keeps text transfer
        proportional to the admitted candidates rather than the corpus.
        """
        wanted = _wanted_chunk_ids(chunk_ids)
        if not wanted:
            return {}
        scope, scope_args = self._shown_rows_args()
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT {self._ID_COL}, {self._SOURCE_COL}, text, metadata FROM {self._table} "
                f"WHERE tenant_id = %s{scope} AND {self._ID_COL} = ANY(%s)",
                (self._tenant, *scope_args, wanted),
            ).fetchall()
        )
        return _in_request_order(
            wanted,
            (Chunk(id=row[0], source=row[1], text=row[2], metadata=row[3] or {}) for row in rows),
        )

    def chunk_metadata_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """Return candidate identity and metadata without transferring passage text."""
        wanted = _wanted_chunk_ids(chunk_ids)
        if not wanted:
            return {}
        scope, scope_args = self._shown_rows_args()
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT {self._ID_COL}, {self._SOURCE_COL}, metadata FROM {self._table} "
                f"WHERE tenant_id = %s{scope} AND {self._ID_COL} = ANY(%s)",
                (self._tenant, *scope_args, wanted),
            ).fetchall()
        )
        return _in_request_order(
            wanted,
            (Chunk(id=row[0], source=row[1], text="", metadata=row[2] or {}) for row in rows),
        )

    def chunks_for_source(self, source: str) -> list[Chunk]:
        """Return all chunks for one exact source in stable ingestion order.

        Hosted ingestion uses one opaque source per session.  This bounded read gives a compiler
        the earlier records for that session without weakening the tenant boundary or searching
        unrelated memories.
        """
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        shown, shown_args = self._shown_args()
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT id, source, text, metadata FROM {self._table} "
                f"WHERE tenant_id = %s{shown} AND source = %s ORDER BY indexed_at, id",
                (self._tenant, *shown_args, source),
            ).fetchall()
        )
        return [Chunk(id=row[0], source=row[1], text=row[2], metadata=row[3] or {}) for row in rows]

    def texts_for_sources(self, sources: Sequence[str]) -> list[tuple[str, dict[str, Any]]]:
        """`(text, metadata)` of every chunk of these exact sources in this tenant, in one read:
        what a forget digests to erase their vectors from the embedding cache."""
        if not sources:
            return []
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT text, metadata FROM {self._table} WHERE tenant_id = %s AND source = ANY(%s)",
                (self._tenant, list(sources)),
            ).fetchall()
        )
        return [(str(row[0]), row[1] or {}) for row in rows]

    def chunk_ids_for_sources(self, sources: Sequence[str]) -> dict[str, list[str]]:
        """`{source: [chunk id, ...]}` of these exact sources in this tenant, ids only, in one
        read: what the indexer's prune records (CCA PERF-001 of run 20261106T212835Z)."""
        found: dict[str, list[str]] = {}
        if not sources:
            return found
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT source, id FROM {self._table} "
                "WHERE tenant_id = %s AND source = ANY(%s) ORDER BY source, id",
                (self._tenant, list(sources)),
            ).fetchall()
        )
        for source, chunk_id in rows:
            found.setdefault(str(source), []).append(str(chunk_id))
        return found

    def present_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        """Which of these chunk ids exist in this tenant, ids only, in one read: what a forget
        asks after deletion, where `chunk_by_id` per id read every text (CCA PERF-002 of run
        20261106T121445Z)."""
        if not chunk_ids:
            return set()
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT id FROM {self._table} WHERE tenant_id = %s AND id = ANY(%s)",
                (self._tenant, list(chunk_ids)),
            ).fetchall()
        )
        return {str(row[0]) for row in rows}

    def compiled_chunks_for_source_newest_first(
        self,
        source: str,
        *,
        limit: int,
        before: tuple[datetime, str] | None = None,
    ) -> list[tuple[datetime, Chunk]]:
        """One page of a source's compiled chunks, newest first, with each row's ``indexed_at``.

        The order is exactly ``chunks_for_source`` reversed (``indexed_at, id``), restricted to rows
        whose ``record_type`` is ``compiled``. ``before`` is the ``(indexed_at, id)`` of the last
        row of the previous page, so a caller that only needs a session's latest records can page
        backwards instead of reading every row the session ever wrote.
        """
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        if limit <= 0:
            raise ValueError("limit must be positive")
        cursor = "" if before is None else " AND (indexed_at, id) < (%s, %s)"
        shown, shown_args = self._shown_args()
        params: tuple[Any, ...] = (self._tenant, *shown_args, source, *(before or ()), limit)
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT id, source, text, metadata, indexed_at FROM {self._table} "
                f"WHERE tenant_id = %s{shown} AND source = %s "
                f"AND metadata->>'record_type' = 'compiled'{cursor} "
                "ORDER BY indexed_at DESC, id DESC LIMIT %s",
                params,
            ).fetchall()
        )
        return [
            (row[4], Chunk(id=row[0], source=row[1], text=row[2], metadata=row[3] or {}))
            for row in rows
        ]

    def iter_chunks(self, batch_size: int = 1000) -> "Iterator[Chunk]":
        """Yield every chunk for this tenant, text and metadata but NOT the embedding.

        Streams through a server-side cursor so a corpus larger than memory does not have to be
        materialised client-side — the same reason `Indexer` writes in batches.

        Embeddings are deliberately excluded: the callers are text-side (the lexical baseline in
        `recall.eval.bm25`, corpus export, audit), the vector column is the overwhelming majority
        of each row's bytes, and returning it would make the bounded-memory cursor pointless.

        Snapshot-consistent for the life of the iterator: rows written after it opened are not
        seen. Nothing here mutates, so a concurrent index run is safe — merely not fully visible.

        `batch_size` must be >= 1; it is the FETCH size, so 0 would ask the server for nothing
        and hang the iteration rather than raising.
        """
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive int")
        # Deliberately NOT wrapped in `_with_retry`. A reconnect halfway through a cursor scan
        # would restart it from the top on the new session and yield the earlier rows a second
        # time; a caller building an index over the result would silently double-count. A lost
        # connection raises here instead, which is the honest outcome.
        scope, scope_args = self._shown_rows_args()
        with self._borrowed() as conn:
            # An explicit transaction even though the connection is autocommit: a server-side
            # cursor is transaction-scoped, and under autocommit each FETCH would otherwise land
            # in its own transaction, where the cursor no longer exists.
            with conn.transaction():
                with conn.cursor(name=f"recall_iter_{uuid4().hex[:12]}") as cur:
                    cur.itersize = batch_size
                    cur.execute(
                        f"SELECT {self._ID_COL}, {self._SOURCE_COL}, text, metadata "
                        f"FROM {self._table} "
                        f"WHERE tenant_id = %s{scope} ORDER BY {self._ID_COL}",
                        (self._tenant, *scope_args),
                    )
                    for cid, source, text, metadata in cur:
                        yield Chunk(id=cid, source=source, text=text, metadata=metadata or {})

    def iter_scoped_chunks(
        self, scope: Scope, *, sources: Sequence[str] | None = None,
        basenames: Sequence[str] = (), include_text: bool = True,
    ) -> "Iterator[Chunk]":
        """Stream only serving rows within a source scope, optionally for specific names."""
        with self._scoped_chunk_rows(scope, sources, basenames, include_text) as rows:
            for cid, source, text, metadata in rows:
                yield Chunk(id=cid, source=source, text=text, metadata=metadata or {})

    def iter_scoped_chunks_with_times(
        self, scope: Scope, *, sources: Sequence[str] | None = None,
        basenames: Sequence[str] = (), include_text: bool = True,
    ) -> "Iterator[tuple[Chunk, datetime | None]]":
        """Stream scoped chunks with their first transaction-time visibility instant."""
        with self._scoped_chunk_rows(
            scope, sources, basenames, include_text, with_first_write=True,
        ) as rows:
            for cid, source, text, metadata, first_write in rows:
                yield Chunk(id=cid, source=source, text=text, metadata=metadata or {}), first_write

    @contextmanager
    def _scoped_chunk_rows(
        self, scope: Scope, sources: Sequence[str] | None, basenames: Sequence[str],
        include_text: bool, *, with_first_write: bool = False,
    ) -> "Iterator[Iterable[tuple[Any, ...]]]":
        policy_sql, policy_args = scope.predicate("c", self._SOURCE_COL)
        row_sql, row_args = self._shown_rows("c.")
        text_column = "c.text" if include_text else "''"
        time_column = f", {_first_write_sql('c.')}" if with_first_write else ""
        source_sql = ""
        params: dict[str, object] = {"tenant": self._tenant, **policy_args, **row_args}
        if sources is not None:
            source_column = f"c.{self._SOURCE_COL}"
            source_sql = f" AND ({source_column} = ANY(%(sources)s)"
            params["sources"] = list(sources)
            if basenames:
                source_sql += (
                    f" OR regexp_replace(rtrim(replace({source_column}, chr(92), '/'), '/'), '^.*/', '')"
                    " = ANY(%(basenames)s)"
                )
                params["basenames"] = list(basenames)
            source_sql += ")"
        with self._borrowed() as conn, conn.transaction():
            with conn.cursor(name=f"recall_scoped_{uuid4().hex[:12]}") as cur:
                cur.itersize = 1000
                cur.execute(
                    f"SELECT c.{self._ID_COL}, c.{self._SOURCE_COL}, {text_column}, c.metadata{time_column} "
                    f"FROM {self._table} AS c WHERE c.tenant_id = %(tenant)s{row_sql} {policy_sql}{source_sql} "
                    f"ORDER BY c.{self._ID_COL}",
                    params,
                )
                yield cur

    def iter_chunks_with_times(
        self, batch_size: int = 1000
    ) -> "Iterator[tuple[Chunk, datetime | None]]":
        """Yield chunks with their first transaction-time visibility instant.

        Dependency replay needs the same first-write timestamp used by supersession and trust.
        The timestamp is returned beside the chunk rather than injected into corpus metadata, so
        the authored document remains the only source of metadata values.
        """
        yield from self._iter_chunks_with_times(batch_size, include_text=True)

    def _iter_chunks_with_times(
        self, batch_size: int, *, include_text: bool
    ) -> "Iterator[tuple[Chunk, datetime | None]]":
        """`iter_chunks_with_times`, optionally without transferring chunk text (yielded as "").

        The current state projection reads every chunk of the corpus and never its text, which is
        most of the bytes a row carries.
        """
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive int")
        text_column = "text" if include_text else "''"
        scope, scope_args = self._shown_rows_args()
        with self._borrowed() as conn:
            with conn.transaction():
                with conn.cursor(name=f"recall_iter_times_{uuid4().hex[:12]}") as cur:
                    cur.itersize = batch_size
                    cur.execute(
                        f"SELECT {self._ID_COL}, {self._SOURCE_COL}, {text_column}, metadata, "
                        f"{_first_write_sql()} FROM {self._table} "
                        f"WHERE tenant_id = %s{scope} ORDER BY {self._ID_COL}",
                        (self._tenant, *scope_args),
                    )
                    for cid, source, text, metadata, first_indexed_at in cur:
                        yield (
                            Chunk(id=cid, source=source, text=text, metadata=metadata or {}),
                            first_indexed_at,
                        )

    def related_chunks(
        self, seed_chunk_id: str, relation: str, max_items: int
    ) -> tuple[Chunk, list[Chunk]] | None:
        """Fetch bounded source or ordinal neighbors without materializing the corpus.

        Supersession relations still use the shared lineage resolver because that relation must
        inspect every authored edge. Returning ``None`` for that relation keeps the generic
        fallback explicit while making the common source and ordinal paths bounded at the store.

        ``source`` keeps the ``max_items`` chunks that ``recall.related.trusted_related`` would
        rank first over the whole source, by its own key ``(abs(rank - centre), id)``: rank is
        ``_ord_rank_sql()`` and centre the seed's integer ord, else 0. Ordering by ordinal
        ascending before the LIMIT returned a long memo's first chunks for a seed deep inside it.
        ``ordinal`` keeps only what the resolver calls adjacent, an integer ord (``_integer_ord_sql``)
        within ``recall.types.ORDINAL_WINDOW`` of the seed's, by the same key: a string ``"2"``
        used to take a LIMIT slot the resolver then dropped. Ties order by ``id COLLATE "C"``, which is Python's code point order for a UTF-8 database
        only; under another server encoding a tie at the cut can keep a different chunk.
        """
        if relation not in {"source", "ordinal"}:
            return None
        if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
            raise ValueError("max_items must be a positive int")

        shown, shown_args = self._shown_args()
        seed_row = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT id, source, text, metadata FROM {self._table} "
                f"WHERE tenant_id = %s{shown} AND id = %s",
                (self._tenant, *shown_args, seed_chunk_id),
            ).fetchone()
        )
        if seed_row is None:
            raise ValueError(f"seed chunk not found: {seed_chunk_id!r}")
        seed_id, seed_source, seed_text, seed_metadata = seed_row
        seed_metadata = seed_metadata or {}
        from recall.types import ORDINAL_WINDOW, metadata_ordinal

        seed_ord = metadata_ordinal(seed_metadata)

        source_match = "source = %s"
        if relation == "source":
            where = source_match
            params: tuple[object, ...] = (self._tenant, seed_source, seed_id, seed_ord or 0, max_items)
            order = f"abs({_ord_rank_sql()} - %s), id COLLATE \"C\""
        else:
            if seed_ord is None:
                return (
                    Chunk(seed_id, seed_source, seed_text, seed_metadata),
                    [],
                )
            # The resolver's window, not a copy of it, so the LIMIT cannot drift from it (CCA CODE-001).
            where = (
                f"{source_match} AND {_integer_ord_sql()} AND abs({_ord_rank_sql()} - %s) <= {ORDINAL_WINDOW}"
            )
            order = f"abs({_ord_rank_sql()} - %s), id COLLATE \"C\""
            params = (
                self._tenant,
                seed_source,
                seed_ord,
                seed_id,
                seed_ord,
                max_items,
            )

        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT id, source, text, metadata FROM {self._table} "
                f"WHERE tenant_id = %s AND {where} AND id <> %s "
                f"ORDER BY {order} LIMIT %s",
                params,
            ).fetchall()
        )
        seed = Chunk(seed_id, seed_source, seed_text, seed_metadata)
        return seed, [
            Chunk(cid, source, text, metadata or {}) for cid, source, text, metadata in rows
        ]
