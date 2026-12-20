"""Persisting server-created evidence cards: a leaf shared by retrieval and provenance.

Moved out of `recall.application.provenance`, which re-exports it, so that `recall.application.retrieval` can
register cards without importing provenance, which imports retrieval for its fresh search.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from psycopg import sql

from recall.errors import RecallError
from recall.evidence import evidence_source_digest
from recall.fact_ledger import PostgresFactLedger, fact_erasure_lock
from recall.provenance_cards import _put_cards, _sqlite_put_cards
from recall.types import Chunk

if TYPE_CHECKING:
    from recall.lite import LiteStore
    from recall.provenance_ledger import FactLedger
    from recall.store import PgVectorStore
    from recall.types import EvidenceCard


class EvidenceRegistrationStale(RecallError):
    """The served evidence changed before its cards could be persisted."""


class EvidenceRegistrationBusy(EvidenceRegistrationStale):
    """The serving transaction could not acquire the shared erasure lock."""


def _matches_served_chunk(card: EvidenceCard, chunk: Chunk) -> bool:
    metadata = chunk.metadata or {}
    digest = evidence_source_digest(chunk)
    return card.source in (chunk.source, metadata.get("file")) and card.source_digest == digest


def _register_postgres_cards_locked(
    store: PgVectorStore, cards: tuple[EvidenceCard, ...], *, erasure_lock_held: bool = False
) -> None:
    scope, scope_args = store._row_scope_args()
    generation = str(scope_args[0]) if scope_args else store.generation_id
    if any(card.generation_id != generation for card in cards):
        raise EvidenceRegistrationStale("evidence changed before it could be saved")

    def persist(conn: Any) -> None:
        # The controller and serving credentials target the same database. Read
        # committed gives the chunk query its own snapshot after lock acquisition.
        if not erasure_lock_held:
            locked = conn.execute(
                "SELECT pg_try_advisory_xact_lock_shared(hashtextextended(%s, 0))",
                (fact_erasure_lock(store.tenant),),
            ).fetchone()
            if locked is None or not locked[0]:
                raise EvidenceRegistrationBusy("evidence registration lock unavailable")
        rows = conn.execute(
            sql.SQL(
                "SELECT {id}, {source}, text, metadata FROM {table} "
                "WHERE tenant_id = %s{scope} AND {id} = ANY(%s)"
            ).format(
                id=sql.Identifier(store._ID_COL),
                source=sql.Identifier(store._SOURCE_COL),
                table=sql.SQL(store._table),
                scope=sql.SQL(scope),
            ),
            (store.tenant, *scope_args, list({card.chunk_id for card in cards})),
        ).fetchall()
        live = {row[0]: Chunk(row[0], row[1], row[2], row[3] or {}) for row in rows}
        if any(
            card.chunk_id not in live or not _matches_served_chunk(card, live[card.chunk_id])
            for card in cards
        ):
            raise EvidenceRegistrationStale("evidence changed before it could be saved")
        _put_cards(conn, store.tenant, cards)

    store._with_read_committed_transaction(persist)


def register_evidence_cards(
    cards: Sequence[EvidenceCard],
    *,
    store: PgVectorStore | LiteStore | None = None,
    controller_ledger: FactLedger | None = None,
) -> None:
    """Persist server-created cards in the store's own database: PostgreSQL, or a lite file.

    The served chunk identity is checked in the same transaction that writes the card.
    PostgreSQL orders the transaction against forget and withdraw with the tenant erasure lock.
    A fact application supplies its ledger to retain the writer's wait for that lock.
    Lite serializes the check and insert in its write transaction.
    """
    if store is None:
        return
    materialized = tuple(cards)
    if not materialized:
        return
    from recall.lite import LiteStore
    from recall.store import PgVectorStore

    if isinstance(store, LiteStore):
        from recall.lite.facts import ensure_fact_tables

        if any(card.tenant_id != store.tenant for card in materialized):
            raise ValueError("evidence card tenant mismatch")
        ensure_fact_tables(store)
        with store._write():
            generation = store.generation_id
            if any(card.generation_id != generation for card in materialized):
                raise EvidenceRegistrationStale("evidence changed before it could be saved")
            live = store._chunks_by_ids([card.chunk_id for card in materialized])
            if any(
                card.chunk_id not in live or not _matches_served_chunk(card, live[card.chunk_id])
                for card in materialized
            ):
                raise EvidenceRegistrationStale("evidence changed before it could be saved")
            _sqlite_put_cards(store._conn, store.tenant, materialized)
    elif isinstance(store, PgVectorStore):
        if any(card.tenant_id != store.tenant for card in materialized):
            raise ValueError("evidence card tenant mismatch")
        if isinstance(controller_ledger, PostgresFactLedger):
            if controller_ledger.tenant_id != store.tenant:
                raise ValueError("fact ledger tenant mismatch")
            with controller_ledger.erasure_lock(shared=True):
                _register_postgres_cards_locked(store, materialized, erasure_lock_held=True)
        else:
            _register_postgres_cards_locked(store, materialized)
