"""`PgVectorStore`'s audit events and idempotency receipts.

A mixin of `recall.store.PgVectorStore` (architecture step S7d); it owns no state of its own.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb

from recall.constants import IDEMPOTENCY_RECEIPT_RETENTION_SECONDS
from recall.chunk_records import (
    FORGET_SOURCE_ALIASES,
    FORGET_SOURCE_CHUNKS,
    NAME_RECORDS,
    PRUNE_SOURCE_CHUNKS,
    ChunkRecord,
    latest_chunk_records,
    names_by_source,
    sources_by_name,
)
from recall.fact_lock import fact_erasure_lock
from recall.idempotency_receipts import (
    ANY_OPERATION,
    check_receipt_matches,
    check_result_size,
    receipt_key_hash,
)
from recall.identity_json import canonical_sha256
from recall.observability import get_logger
from recall.types import Chunk

_log = get_logger("store")  # the store's own logger name, which tests filter on

_T = TypeVar("_T")


class ReceiptsAuditMixin:
    if TYPE_CHECKING:  # what this mixin uses of the store it is mixed into
        _tenant: str
        _table: str
        _SOURCE_COL: str
        _supersession_cache: tuple | None
        _supersession_scans: int

        def _row_scope_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]: ...

        def _with_retry(self, op: Callable[["psycopg.Connection"], _T]) -> _T: ...

        def _with_read_committed_transaction(
            self, op: Callable[["psycopg.Connection"], _T]
        ) -> _T: ...

        def _borrowed(self) -> "AbstractContextManager[psycopg.Connection]": ...

        def _upsert_in(
            self, conn: "psycopg.Connection", chunks: list[Chunk], embeddings: list[list[float]]
        ) -> None: ...

        def _scrub_sparse_rows(
            self, conn: "psycopg.Connection", chunk_table: str, chunk_ids: list[str]
        ) -> int: ...

        @property
        def record_scope(self) -> str: ...

        @property
        def generation_id(self) -> str: ...

    def append_audit_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        generation_id: str | None = None,
        source_uri: str | None = None,
        actor: str = "serving",
        event_id: str | None = None,
    ) -> str:
        """Append one event to this tenant's audit ledger (``recall_audit_events``).

        The write side (generation and calibration lifecycle) has appended to that table since
        migration 0008 through its own repositories; this is the read side's pen, used by
        `recall.decision_ledger` to witness search decisions. It runs on the store's own
        tenant-scoped connections, so the row satisfies the table's RLS policy exactly when
        every other statement here does. Append is the ONLY verb on this surface — no update or
        delete exists, because a ledger that can be edited in place is a draft, not a record.

        ``ON CONFLICT DO NOTHING`` makes the append idempotent PER EVENT ID, which is not a
        loophole in append-only (nothing is ever updated) but the honest answer to the
        indeterminate-commit window: `_with_retry` re-runs the INSERT when the connection dies
        after the server committed but before the client heard, and the pre-generated id means
        the collision can only be this call's own earlier success. Without it, that window
        reported a failure for a row that exists, so the failure counter disagreed with the
        table. A caller passing an explicit ``event_id`` twice gets one row and two successes,
        by the same rule.

        The write inherits the store's single reconnect-retry, so under a degraded connection
        it can cost the caller up to two attempts of latency before failing — a deliberate
        trade for a best-effort caller that shares the search path's connection anyway.

        Raises on failure (a schema predating 0008, a connection dead after the retry): whether
        the write is load-bearing is the CALLER's decision, and `DecisionLedger` decides it is
        not by catching here.
        """
        if not isinstance(event_type, str) or not event_type:
            raise ValueError("event_type must be a non-empty str")
        event_id = event_id or f"evt_{uuid4().hex}"

        def _op(conn: "psycopg.Connection") -> None:
            conn.execute(
                "INSERT INTO recall_audit_events "
                "(tenant_id, event_id, event_type, actor, generation_id, source_uri, payload) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, event_id) DO NOTHING",
                (
                    self._tenant,
                    event_id,
                    event_type,
                    actor,
                    generation_id,
                    source_uri,
                    Jsonb(dict(payload)),
                ),
            )

        self._with_retry(_op)
        return event_id

    def recorded_memo_journals(self, sources: Sequence[str]) -> set[str]:
        """The `sources` a forget recorded deleting as assistant memos (`forget_memo_journal`)."""
        if not sources:
            return set()

        def _op(conn: "psycopg.Connection") -> set[str]:
            rows = conn.execute(
                "SELECT DISTINCT source_uri FROM recall_audit_events WHERE tenant_id = %s "
                "AND event_type = 'forget_memo_journal' AND source_uri = ANY(%s)",
                (self._tenant, list(sources)),
            ).fetchall()
            return {str(source) for (source,) in rows if source}

        return self._with_retry(_op)

    def recorded_memo_journal_roots(self, sources: Sequence[str]) -> dict[str, list[str]]:
        """Verified indexing roots recorded before these exact tenant sources were deleted."""
        if not sources:
            return {}

        def _op(conn: "psycopg.Connection") -> dict[str, list[str]]:
            rows = conn.execute(
                "SELECT source_uri, payload FROM recall_audit_events WHERE tenant_id = %s "
                "AND event_type = 'forget_memo_journal' AND source_uri = ANY(%s)",
                (self._tenant, list(sources)),
            ).fetchall()
            roots: dict[str, set[str]] = {}
            for source, payload in rows:
                for root in payload.get("index_roots", []):
                    if isinstance(root, str):
                        roots.setdefault(str(source), set()).add(root)
            return {source: sorted(values) for source, values in roots.items()}

        return self._with_retry(_op)

    def forgotten_source_aliases(self, sources: Sequence[str]) -> set[str]:
        """Recover card names recorded before these exact sources were forgotten."""
        if not sources:
            return set()

        def _op(conn: "psycopg.Connection") -> set[str]:
            rows = conn.execute(
                "SELECT payload FROM recall_audit_events WHERE tenant_id = %s "
                "AND event_type = %s AND source_uri = ANY(%s)",
                (self._tenant, FORGET_SOURCE_ALIASES, list(sources)),
            ).fetchall()
            return {name for (payload,) in rows for name in payload.get("aliases", ())
                    if isinstance(name, str)}

        return self._with_retry(_op)

    def sources_forgotten_as(self, names: Sequence[str]) -> dict[str, set[str]]:
        """`LiteStore.sources_forgotten_as` for this tenant."""
        return self._sources_recorded_as(names, (FORGET_SOURCE_ALIASES,))

    def sources_once_named(self, names: Sequence[str]) -> dict[str, set[str]]:
        """`LiteStore.sources_once_named` for this tenant."""
        return self._sources_recorded_as(names, NAME_RECORDS)

    def names_once_recorded(self, sources: Sequence[str]) -> dict[str, set[str]]:
        """`LiteStore.names_once_recorded` for this tenant, ordered as `latest_chunk_records`."""
        if not sources:
            return {}

        def _op(conn: "psycopg.Connection") -> list[tuple[str, str, list[str] | None, list[str] | None]]:
            return conn.execute(
                "SELECT source_uri, event_type, payload->'names', payload->'aliases' FROM recall_audit_events "
                "WHERE tenant_id = %s AND event_type = ANY(%s) AND source_uri = ANY(%s) "
                "ORDER BY created_at, (event_type = %s)",
                (self._tenant, list(NAME_RECORDS), list(sources), FORGET_SOURCE_CHUNKS),
            ).fetchall()

        return names_by_source(self._with_retry(_op))

    def _sources_recorded_as(self, names: Sequence[str], event_types: Sequence[str]) -> dict[str, set[str]]:
        if not names:
            return {}

        def _op(conn: "psycopg.Connection") -> list[tuple[str, str]]:
            return conn.execute(
                "SELECT recorded, source_uri FROM recall_audit_events, "
                "jsonb_array_elements_text(COALESCE(payload->'names', payload->'aliases')) AS recorded "
                "WHERE tenant_id = %s AND event_type = ANY(%s) "
                "AND COALESCE(payload->'names', payload->'aliases') ?| %s::text[] AND recorded = ANY(%s)",
                (self._tenant, list(event_types), list(names), list(names)),
            ).fetchall()

        return sources_by_name(self._with_retry(_op))

    def latest_chunk_records(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        """`LiteStore.latest_chunk_records` for this tenant: the latest prune or forget record per
        chunk id, in the order they were appended."""
        if not chunk_ids:
            return {}

        def _op(conn: "psycopg.Connection") -> dict[str, ChunkRecord]:
            # `created_at` is the server's clock_timestamp() (migration 0008), so it orders by
            # append; at one instant a forget sorts last, so a tie never keeps a forgotten memo.
            # `?|` keeps only the records naming one of these chunks before their arrays are
            # expanded, rather than every record the tenant ever wrote (CCA PERF-002 of run
            # 20261106T212835Z).
            rows = conn.execute(
                "SELECT chunk, event_type, source_uri FROM recall_audit_events, "
                "jsonb_array_elements_text(payload->'chunk_ids') AS chunk "
                "WHERE tenant_id = %s AND event_type IN (%s, %s) AND payload->'chunk_ids' ?| %s::text[] "
                "AND chunk = ANY(%s) ORDER BY created_at, (event_type = %s)",
                (self._tenant, PRUNE_SOURCE_CHUNKS, FORGET_SOURCE_CHUNKS, list(chunk_ids), list(chunk_ids),
                 FORGET_SOURCE_CHUNKS),
            ).fetchall()
            return latest_chunk_records(rows)

        return self._with_retry(_op)

    def latest_source_records(self, sources: Sequence[str]) -> dict[str, ChunkRecord]:
        """`LiteStore.latest_source_records` for this tenant, ordered as `latest_chunk_records`."""
        if not sources:
            return {}

        def _op(conn: "psycopg.Connection") -> dict[str, ChunkRecord]:
            rows = conn.execute(
                "SELECT source_uri, event_type, source_uri FROM recall_audit_events "
                "WHERE tenant_id = %s AND event_type IN (%s, %s) AND source_uri = ANY(%s) "
                "ORDER BY created_at, (event_type = %s)",
                (self._tenant, PRUNE_SOURCE_CHUNKS, FORGET_SOURCE_CHUNKS, list(sources), FORGET_SOURCE_CHUNKS),
            ).fetchall()
            return latest_chunk_records(rows)

        return self._with_retry(_op)

    def forgotten_source_chunks(self, sources: Sequence[str]) -> set[str]:
        """Recover the chunk ids recorded before these exact sources were forgotten."""
        if not sources:
            return set()

        def _op(conn: "psycopg.Connection") -> set[str]:
            rows = conn.execute(
                "SELECT payload FROM recall_audit_events WHERE tenant_id = %s "
                "AND event_type = %s AND source_uri = ANY(%s)",
                (self._tenant, FORGET_SOURCE_CHUNKS, list(sources)),
            ).fetchall()
            return {chunk for (payload,) in rows for chunk in payload.get("chunk_ids", ())
                    if isinstance(chunk, str)}

        return self._with_retry(_op)

    @staticmethod
    def _operation_receipt_event_id(idempotency_key: str, operation: str = ANY_OPERATION) -> str:
        """Derive one bounded, nonrevealing audit identity from the request key.

        Kept for existing callers; the rule is `recall.idempotency_receipts.receipt_key_hash`,
        which the lite store uses too.
        """
        return receipt_key_hash(idempotency_key, operation)

    def get_operation_receipt(
        self,
        idempotency_key: str,
        *,
        operation: str = ANY_OPERATION,
        request_fingerprint: str | None = None,
    ) -> str | None:
        """Return the durable response for an idempotent operation, when one exists."""
        event_id = self._operation_receipt_event_id(idempotency_key, operation)

        def _op(conn: "psycopg.Connection") -> str | None:
            row = conn.execute(
                "SELECT result, operation, request_fingerprint "
                "FROM recall_idempotency_receipts "
                "WHERE tenant_id = %s AND idempotency_key_hash = %s "
                "AND expires_at > clock_timestamp()",
                (self._tenant, event_id),
            ).fetchone()
            if not row or row[0] is None:
                return None
            check_receipt_matches(
                row[1], row[2], operation=operation, request_fingerprint=request_fingerprint
            )
            return str(row[0])

        return self._with_retry(_op)

    @contextmanager
    def operation_lock(self, key: str) -> "Iterator[None]":
        """Serialize one named operation across processes using a PostgreSQL advisory lock."""
        if not isinstance(key, str) or not key:
            raise ValueError("operation lock key must be a non-empty string")
        digest = canonical_sha256({"tenant": self._tenant, "operation_key": key})
        lock_id = int(digest[:16], 16)
        if lock_id >= 2**63:
            lock_id -= 2**64
        with self._borrowed() as conn:
            conn.execute("SELECT pg_advisory_lock(%s)", (lock_id,))
            try:
                yield
            finally:
                row = conn.execute("SELECT pg_advisory_unlock(%s)", (lock_id,)).fetchone()
                if not row or row[0] is not True:
                    _log.error("PostgreSQL reported a hosted operation lock was not held")

    def _served_memo_scope(self, alias: str) -> tuple[str, tuple[Any, ...]]:
        """The predicate that confines the receipt check to the rows this store serves."""
        return self._row_scope_args(alias)

    def _forgotten_memo_query(self, sources: Sequence[str]) -> tuple[str, tuple[Any, ...]]:
        """The statement that finds a row when a forget recorded one of `sources` and no row this
        store serves holds it."""
        scope, scope_args = self._served_memo_scope("memo.")
        # CASE fixes the order: a name no forget recorded never reads the chunk table.
        return (
            "SELECT 1 FROM unnest(%s::text[]) AS held(name) WHERE CASE WHEN EXISTS ("  # noqa: S608  # the store's own table and column names, values bound
            "SELECT 1 FROM recall_audit_events AS event WHERE event.tenant_id = %s "
            "AND event.source_uri = held.name AND event.event_type = %s) "
            f"THEN NOT EXISTS (SELECT 1 FROM {self._table} AS memo WHERE memo.tenant_id = %s{scope} "
            f"AND memo.{self._SOURCE_COL} = held.name) ELSE false END LIMIT 1",
            (list(sources), self._tenant, FORGET_SOURCE_ALIASES, self._tenant, *scope_args),
        )

    def record_operation_receipt(
        self,
        idempotency_key: str,
        result: str,
        *,
        operation: str = ANY_OPERATION,
        request_fingerprint: str | None = None,
        held_ids: Sequence[str] = (),
        held_sources: Sequence[str] = (),
    ) -> bool:
        """Persist a completed mutation response before any cache response is attempted.

        `held_ids` are the fact event and evidence card ids `result` names, which hash a fact's
        value. An erasure replaces them, so when one is gone, or an erasure is running, nothing is
        stored and this returns False: a receipt written then would outlive the erasure.
        `held_sources` are the stored sources of the memos `result` names. Nothing is stored either
        when a forget recorded one (`forget_source_aliases`) and the store does not serve it now. A
        name no forget recorded is kept, since a tool can name a file that was never indexed.
        """
        if request_fingerprint is None:
            request_fingerprint = ""
        check_result_size(result)
        key_hash = self._operation_receipt_event_id(idempotency_key, operation)
        checked = bool(held_ids or held_sources)
        forgotten = self._forgotten_memo_query(held_sources) if held_sources else None

        def _held(conn: "psycopg.Connection") -> bool:
            locked = conn.execute(
                "SELECT pg_try_advisory_xact_lock_shared(hashtextextended(%s, 0))",
                (fact_erasure_lock(self._tenant),),
            ).fetchone()
            if locked is None or not locked[0]:
                return False
            if held_ids and conn.execute(
                "SELECT 1 FROM unnest(%s::text[]) AS held(id) WHERE NOT EXISTS ("
                "SELECT 1 FROM recall_fact_ledger_events WHERE tenant_id = %s AND event_id = held.id) "
                "AND NOT EXISTS (SELECT 1 FROM recall_evidence_cards WHERE tenant_id = %s AND card_id = held.id) "
                "LIMIT 1",
                (list(held_ids), self._tenant, self._tenant),
            ).fetchone():
                return False
            return forgotten is None or conn.execute(*forgotten).fetchone() is None

        def _op(conn: "psycopg.Connection") -> bool:
            if checked and not _held(conn):
                return False
            conn.execute(
                "DELETE FROM recall_idempotency_receipts "
                "WHERE tenant_id = %s AND expires_at <= clock_timestamp()",
                (self._tenant,),
            )
            conn.execute(
                "INSERT INTO recall_idempotency_receipts "
                "(tenant_id, idempotency_key_hash, operation, request_fingerprint, result, expires_at) "
                "VALUES (%s, %s, %s, %s, %s, clock_timestamp() + (%s * interval '1 second')) "
                "ON CONFLICT (tenant_id, idempotency_key_hash) DO NOTHING",
                (
                    self._tenant,
                    key_hash,
                    operation,
                    request_fingerprint,
                    result,
                    IDEMPOTENCY_RECEIPT_RETENTION_SECONDS,
                ),
            )
            return True

        # Read committed, in one transaction: the ids and memos are read after the lock is held, and
        # the lock is held until the receipt commits.
        return self._with_read_committed_transaction(_op) if checked else self._with_retry(_op)
