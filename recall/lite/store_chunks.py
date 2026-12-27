"""SQLite chunk reads using LiteStore's connection and snapshot when one is active."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Generator, Iterator, Sequence
from contextlib import AbstractContextManager, closing
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall.lite.store_query import _Matrix
from recall.lite.store_schema import _BUSY_TIMEOUT_S
from recall.scope_predicates import _normalize_path
from recall.source_scope import Scope
from recall.types import Chunk, ORDINAL_WINDOW, metadata_ordinal

def _parse_time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class LiteChunkReadsMixin:
    if TYPE_CHECKING:
        _conn: sqlite3.Connection
        _lock: threading.RLock
        path: Path

        def _load(self) -> _Matrix: ...
        def _metadata_values(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]: ...
        def snapshot(self) -> AbstractContextManager[None]: ...
        def _shown_sql(self, joiner: str, column: str = "source") -> tuple[str, tuple[str, ...]]: ...

    def count(self) -> int:
        return int(self._metadata_values("SELECT count(*) FROM chunks")[0][0])

    def count_up_to(self, limit: int) -> int:
        """Count at most `limit` chunks in the bound snapshot."""
        return int(self._metadata_values("SELECT count(*) FROM (SELECT 1 FROM chunks LIMIT ?)", (limit,))[0][0])

    def newest_indexed_at(self) -> datetime | None:
        # From the cached rows, not SQL: `trusted_search` asks on every search, and `max(indexed_at)`
        # has no index to use, so it read the whole table, embeddings included. Measured 2026-10-07
        # on the 13,304 chunk memory corpus: 134 ms of a 200 ms strict search.
        return _parse_time(self._load().newest)

    def iter_chunks(self, batch_size: int = 1000) -> Iterator[Chunk]:
        """Every chunk by id, fetched `batch_size` rows at a time, as `PgVectorStore.iter_chunks`
        streams them: no embeddings are read and the search matrix is not built.

        Inside a trust snapshot, use that pinned connection. Otherwise one SELECT
        on an independent reader sees one snapshot without holding the store lock
        between rows.
        """
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive int")
        shown, params = self._shown_sql("WHERE")
        statement = f"SELECT id, source, text, metadata FROM chunks{shown} ORDER BY id"  # noqa: S608  # a fixed predicate, values bound
        yield from self._iter_chunk_rows(statement, params, batch_size)

    def iter_scoped_chunks(
        self, scope: Scope, *, sources: Sequence[str] | None = None,
        basenames: Sequence[str] = (), include_text: bool = True,
    ) -> Iterator[Chunk]:
        """Stream eligible source rows without reading unrelated passage text."""
        statement, params = self._scoped_chunk_statement(scope, sources, basenames, include_text)
        yield from self._iter_chunk_rows(statement, params, 1000)

    def iter_scoped_chunks_with_times(
        self, scope: Scope, *, sources: Sequence[str] | None = None,
        basenames: Sequence[str] = (), include_text: bool = True,
    ) -> Iterator[tuple[Chunk, datetime | None]]:
        """Stream scoped chunks with their first transaction-time visibility instant."""
        statement, params = self._scoped_chunk_statement(
            scope, sources, basenames, include_text, with_first_write=True,
        )
        yield from self._iter_timed_chunk_rows(statement, params, 1000)

    def _scoped_chunk_statement(
        self, scope: Scope, sources: Sequence[str] | None, basenames: Sequence[str],
        include_text: bool, *, with_first_write: bool = False,
    ) -> tuple[str, list[str]]:
        if scope.source is not None or scope.folder is not None or scope.facet is not None:
            raise ValueError("scoped row reads accept only source policy predicates")
        clauses: list[str] = []
        params: list[str] = []
        if sources is not None:
            names = "source IN (SELECT value FROM json_each(?))"
            params.append(json.dumps(list(sources)))
            if basenames:
                names += (
                    " OR EXISTS (SELECT 1 FROM json_each(?) AS b "
                    "WHERE substr(rtrim(replace(source, char(92), '/'), '/'), -length(b.value) - 1) = '/' || b.value)"
                )
                params.append(json.dumps(list(basenames)))
            clauses.append(f"({names})")
        if scope.security_policy_digest is not None:
            clauses.append("json_extract(metadata, '$.security_policy_digest') = ?")
            params.append(scope.security_policy_digest)
        if scope.source_prefixes is not None:
            file = (
                "COALESCE(NULLIF(CASE WHEN json_type(metadata, '$.file') = 'text' "
                "THEN json_extract(metadata, '$.file') END, ''), source)"
            )
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(?) AS p WHERE "  # noqa: S608  # fixed file expression
                f"{file} = p.value OR substr({file}, 1, length(p.value) + 1) = p.value || '/')"
            )
            params.append(json.dumps([_normalize_path(prefix) for prefix in scope.source_prefixes]))
        shown, shown_params = self._shown_sql("AND" if clauses else "WHERE")
        params.extend(shown_params)
        where = (" WHERE " + " AND ".join(clauses) if clauses else "") + shown
        text_column = "text" if include_text else "''"
        time_column = ", first_indexed_at" if with_first_write else ""
        statement = f"SELECT id, source, {text_column}, metadata{time_column} FROM chunks{where} ORDER BY id"  # noqa: S608  # fixed clauses, bound data
        return statement, params

    def iter_chunks_with_times(self, batch_size: int = 1000) -> Iterator[tuple[Chunk, datetime | None]]:
        """Yield chunks with their first transaction-time visibility instant.

        The instant is the row's `first_indexed_at`, the one `supersession_graph` dates its edges
        by, returned beside the chunk as `PgVectorStore.iter_chunks_with_times` returns it.
        """
        yield from self._iter_chunks_with_times(batch_size, include_text=True)

    def _iter_chunks_with_times(
        self, batch_size: int, *, include_text: bool
    ) -> Iterator[tuple[Chunk, datetime | None]]:
        """`iter_chunks_with_times`, optionally without reading chunk text (yielded as "")."""
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive int")
        text_column = "text" if include_text else "''"
        shown, params = self._shown_sql("WHERE")
        statement = f"SELECT id, source, {text_column}, metadata, first_indexed_at FROM chunks{shown} ORDER BY id"  # noqa: S608  # a fixed column choice and predicate, values bound
        yield from self._iter_timed_chunk_rows(statement, params, batch_size)

    def _iter_timed_chunk_rows(
        self, statement: str, params: Sequence[str], batch_size: int,
    ) -> Iterator[tuple[Chunk, datetime | None]]:
        with closing(self._iter_rows(statement, params, batch_size)) as rows:
            for cid, source, text, metadata, first_indexed_at in rows:
                chunk = Chunk(id=cid, source=source, text=text, metadata=json.loads(metadata))
                yield chunk, _parse_time(first_indexed_at)

    def _iter_chunk_rows(
        self, statement: str, params: Sequence[str], batch_size: int,
    ) -> Iterator[Chunk]:
        for cid, source, text, metadata in self._iter_rows(statement, params, batch_size):
            yield Chunk(id=cid, source=source, text=text, metadata=json.loads(metadata))

    def _iter_rows(
        self, statement: str, params: Sequence[str], batch_size: int,
    ) -> Generator[tuple[Any, ...], None, None]:
        with self._lock:
            if self._conn.in_transaction:
                cursor = self._conn.execute(statement, params)
                try:
                    while rows := cursor.fetchmany(batch_size):
                        yield from rows
                finally:
                    cursor.close()
                return
        reader = sqlite3.connect(self.path, timeout=_BUSY_TIMEOUT_S)
        try:
            cursor = reader.execute(statement, params)
            while rows := cursor.fetchmany(batch_size):
                yield from rows
        finally:
            reader.close()

    def record_chunks(self, code_files: Sequence[str] | None = None) -> list[Chunk]:
        """Every chunk carrying an audit record or a code anchor (with `code_files`, only the code
        anchors in those files), without passage text: the read behind
        `recall.records.lookup_records`, the same rows its PostgreSQL query returns."""
        from recall.records import record_rows_condition

        condition, params = record_rows_condition("sqlite", code_files)
        shown, shown_params = self._shown_sql("AND")
        rows = self._metadata_values(
            f"SELECT id, source, metadata FROM chunks WHERE {condition}{shown} ORDER BY id",  # noqa: S608  # a fixed condition, values bound
            (*params, *shown_params),
        )
        return [Chunk(id=cid, source=source, text="", metadata=json.loads(metadata)) for cid, source, metadata in rows]

    def chunks_for_source(self, source: str) -> list[Chunk]:
        """One exact source's chunks in ingestion order, `(indexed_at, id)`, as Postgres orders them."""
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        shown, params = self._shown_sql("AND")
        rows = self._metadata_values(
            f"SELECT id, source, text, metadata FROM chunks WHERE source = ?{shown} ORDER BY indexed_at, id",  # noqa: S608  # a fixed predicate, values bound
            (source, *params),
        )
        return [Chunk(id=cid, source=src, text=text, metadata=json.loads(metadata)) for cid, src, text, metadata in rows]

    def texts_for_sources(self, sources: Sequence[str]) -> list[tuple[str, dict[str, Any]]]:
        """`(text, metadata)` of every chunk of these exact sources, in one read: what a forget
        digests to erase their vectors from the embedding cache."""
        if not sources:
            return []
        rows = self._metadata_values(
            "SELECT text, metadata FROM chunks WHERE source IN (SELECT value FROM json_each(?))",
            (json.dumps(list(sources)),),
        )
        return [(str(text), json.loads(metadata)) for text, metadata in rows]

    def chunk_ids_for_sources(self, sources: Sequence[str]) -> dict[str, list[str]]:
        """`{source: [chunk id, ...]}` of these exact sources, ids only, in one read: what the
        indexer's prune records (CCA PERF-001 of run 20261106T212835Z)."""
        found: dict[str, list[str]] = {}
        if not sources:
            return found
        rows = self._metadata_values(
            "SELECT source, id FROM chunks WHERE source IN (SELECT value FROM json_each(?)) ORDER BY source, id",
            (json.dumps(list(sources)),),
        )
        for source, chunk_id in rows:
            found.setdefault(str(source), []).append(str(chunk_id))
        return found

    def chunk_by_id(self, chunk_id: str) -> Chunk | None:
        """One chunk by id without its embedding, as `PgVectorStore.chunk_by_id`; None when absent."""
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("chunk_id must be a non-empty string")
        shown, params = self._shown_sql("AND")
        rows = self._metadata_values(
            f"SELECT id, source, text, metadata FROM chunks WHERE id = ?{shown}",  # noqa: S608  # a fixed predicate, values bound
            (chunk_id, *params),
        )
        if not rows:
            return None
        cid, source, text, metadata = rows[0]
        return Chunk(id=cid, source=source, text=text, metadata=json.loads(metadata) or {})

    def _chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """Load found chunks in input order, using the active transaction when present."""
        if isinstance(chunk_ids, (str, bytes, bytearray)):
            raise ValueError("chunk_ids must be a sequence of strings")
        if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in chunk_ids):
            raise ValueError("chunk_ids must contain only non-empty strings")
        wanted = list(dict.fromkeys(chunk_ids))
        if not wanted:
            return {}
        shown, params = self._shown_sql("AND")
        chunks = self._iter_chunk_rows(
            f"SELECT id, source, text, metadata FROM chunks WHERE id IN (SELECT value FROM json_each(?)){shown}",  # noqa: S608  # a fixed predicate, values bound
            (json.dumps(wanted), *params),
            1000,
        )
        found = {chunk.id: chunk for chunk in chunks}
        return {chunk_id: found[chunk_id] for chunk_id in wanted if chunk_id in found}

    def present_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        """Which of these chunk ids exist, ids only, in one read, as
        `PgVectorStore.present_chunk_ids` (CCA PERF-002 of run 20261106T121445Z)."""
        if not chunk_ids:
            return set()
        rows = self._metadata_values(
            "SELECT id FROM chunks WHERE id IN (SELECT value FROM json_each(?))", (json.dumps(list(chunk_ids)),)
        )
        return {str(row[0]) for row in rows}

    def related_chunks(
        self, seed_chunk_id: str, relation: str, max_items: int
    ) -> tuple[Chunk, list[Chunk]] | None:
        """`PgVectorStore.related_chunks`: the seed and at most `max_items` source or ordinal
        neighbours, read from the source's rows rather than by scanning the corpus.

        None for the other relations, which the shared resolver answers (`recall.related`).
        Ordered by the resolver's own key, distance from the seed's ordinal with an unnumbered row
        at 0, then id. Integer distances stay exact in Python; only selected texts are loaded. For `ordinal` the
        Postgres window, `recall.related.ORDINAL_WINDOW` either
        side. `PgVectorStore` ranks both relations by the same key.
        """
        if relation not in {"source", "ordinal"}:
            return None
        if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
            raise ValueError("max_items must be a positive int")
        from heapq import nsmallest

        with self.snapshot():
            seed = self.chunk_by_id(seed_chunk_id)
            if seed is None:
                raise ValueError(f"seed chunk not found: {seed_chunk_id!r}")
            seed_ord = metadata_ordinal(seed.metadata)
            if relation == "ordinal" and seed_ord is None:
                return seed, []
            rows = self._conn.execute(
                "SELECT id, metadata FROM chunks WHERE source = ? AND id <> ?", (seed.source, seed.id)
            )

            def ranked() -> Iterator[tuple[int, str]]:
                for cid, metadata in rows:
                    ordinal = metadata_ordinal(json.loads(metadata))
                    distance = abs((ordinal or 0) - (seed_ord or 0))
                    if relation == "ordinal" and (ordinal is None or distance > ORDINAL_WINDOW):
                        continue
                    yield distance, cid

            selected = [cid for _, cid in nsmallest(max_items, ranked())]
            chunks = self._chunks_by_ids(selected)
            return seed, [chunks[cid] for cid in selected]
