"""Durable evidence-card projection used by the provenance controller.

Cards are immutable server-created projections.  The application request contains only a card
identifier; this store resolves the identifier again from PostgreSQL under the current tenant.
There is deliberately no update or delete API, and the database trigger is the final backstop.
"""
# The SQL identifiers in this module are fixed module constants. Card and tenant values remain
# bound parameters; the file-level exemption covers only identifier interpolation.
# ruff: noqa: S608
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from recall.fact_ledger import SQLITE_REDACTION_SESSION_DDL, connect_tenant
from recall.fact_ledger_local import _immediate_transaction, connect_fact_file
from recall.fact_ledger_records import REDACTION_SESSION_TABLE
from recall.provenance_controller import EvidenceCardStore, evidence_card_from_payload
from recall.jsonb_values import encode_jsonb, storage_json
from recall.types import EvidenceCard, RedactedEvidenceCard


EVIDENCE_CARD_TABLE = "recall_evidence_cards"
_POSTGRES_CARD_INSERT_BATCH_SIZE = 9_000

# The SQLite card table: `SQLiteEvidenceCardStore` and the lite store's `recall.lite.facts` run it.
# As on PostgreSQL (migration 0029), an UPDATE is admitted only inside a redaction session, and only
# into the redacted-card shape (`recall.types.RedactedEvidenceCard`); a DELETE never is.
SQLITE_EVIDENCE_CARD_DDL = SQLITE_REDACTION_SESSION_DDL + f"""
CREATE TABLE IF NOT EXISTS {EVIDENCE_CARD_TABLE} (
    card_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    generation_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    source_digest TEXT NOT NULL,
    card TEXT NOT NULL,
    indexed_at TEXT
);
CREATE INDEX IF NOT EXISTS {EVIDENCE_CARD_TABLE}_lookup_idx
    ON {EVIDENCE_CARD_TABLE} (tenant_id, generation_id, chunk_id);
CREATE TRIGGER IF NOT EXISTS {EVIDENCE_CARD_TABLE}_no_update BEFORE UPDATE ON {EVIDENCE_CARD_TABLE}
WHEN NOT EXISTS (SELECT 1 FROM {REDACTION_SESSION_TABLE})
BEGIN SELECT RAISE(ABORT, 'recall evidence cards are immutable'); END;
CREATE TRIGGER IF NOT EXISTS {EVIDENCE_CARD_TABLE}_redaction_shape BEFORE UPDATE ON {EVIDENCE_CARD_TABLE}
WHEN EXISTS (SELECT 1 FROM {REDACTION_SESSION_TABLE}) AND NOT (
    NEW.tenant_id IS OLD.tenant_id AND NEW.generation_id IS OLD.generation_id
    AND NEW.indexed_at IS OLD.indexed_at
    AND NEW.chunk_id = 'redacted' AND NEW.source_digest = 'redacted'
    AND json_extract(NEW.card, '$.card_id') IS NEW.card_id
    AND json_type(NEW.card, '$.redacted') IS 'true'
    AND json_extract(NEW.card, '$.redaction_id') IS (SELECT max(redaction_id) FROM {REDACTION_SESSION_TABLE})
    AND json_extract(NEW.card, '$.tenant_id') IS json_extract(OLD.card, '$.tenant_id')
    AND json_extract(NEW.card, '$.generation_id') IS json_extract(OLD.card, '$.generation_id')
    AND json_extract(NEW.card, '$.source') IS json_extract(OLD.card, '$.source')
    AND (SELECT count(*) FROM json_each(NEW.card)) = 6
)
BEGIN SELECT RAISE(ABORT, 'recall evidence card redaction may change only what it erases'); END;
CREATE TRIGGER IF NOT EXISTS {EVIDENCE_CARD_TABLE}_no_delete BEFORE DELETE ON {EVIDENCE_CARD_TABLE}
BEGIN SELECT RAISE(ABORT, 'recall evidence cards are immutable'); END;
"""

# The ledger's replace trigger (`recall.fact_ledger_local.SQLITE_FACT_LEDGER_NO_REPLACE_DDL`) for cards,
# except that it skips the insert and keeps the stored card. It also runs for the INSERT OR IGNORE with
# which every release puts a card again, and an ABORT there would refuse that card.
SQLITE_EVIDENCE_CARD_NO_REPLACE_DDL = f"""
CREATE TRIGGER IF NOT EXISTS {EVIDENCE_CARD_TABLE}_no_replace BEFORE INSERT ON {EVIDENCE_CARD_TABLE}
WHEN EXISTS (SELECT 1 FROM {EVIDENCE_CARD_TABLE} WHERE card_id = NEW.card_id)
    OR (NEW.rowid <> -1 AND EXISTS (SELECT 1 FROM {EVIDENCE_CARD_TABLE} WHERE rowid = NEW.rowid))
BEGIN SELECT RAISE(IGNORE); END;
"""


def _card_json(card: EvidenceCard) -> str:
    """`card` as the compact, key-sorted JSON text a store holds, the form in which two cards compare.

    A fact may hold integer keys or tuples, which the card id hashes as JSON writes them and a stored
    card reads back as strings and lists. The keys become strings before they are sorted, because
    integer and string keys have no order between them. Raises ``ValueError`` for a non-finite number.
    """
    return storage_json(card.to_payload(), allow_nan=False)


def _put_cards(conn: Any, tenant_id: str, cards: tuple[EvidenceCard, ...]) -> None:
    """Insert `cards` on a caller-held connection whose transaction and tenant are already set.

    The one implementation of `PostgresEvidenceCardStore.put`, shared with the MCP evidence path
    so it can write on the serving store's own connection instead of opening a new one per call.
    Idempotent: a card already present with identical content is accepted, a different card under
    the same identity is refused.
    """
    unique_cards: dict[str, EvidenceCard] = {}
    for card in cards:
        existing_input = unique_cards.get(card.card_id)
        if existing_input is not None:
            if _card_json(existing_input) != _card_json(card):
                raise ValueError(f"evidence card identity collision for {card.card_id}")
            continue
        unique_cards[card.card_id] = card

    batch = tuple(unique_cards.values())
    if not batch:
        return

    payloads = {card.card_id: encode_jsonb(card.to_payload()) for card in batch}
    for offset in range(0, len(batch), _POSTGRES_CARD_INSERT_BATCH_SIZE):
        chunk = batch[offset : offset + _POSTGRES_CARD_INSERT_BATCH_SIZE]
        values = ", ".join(["(%s, %s, %s, %s, %s, %s, %s)"] * len(chunk))
        params = tuple(
            value
            for card in chunk
            for value in (
                card.card_id,
                tenant_id,
                card.generation_id,
                card.chunk_id,
                card.source_digest,
                Jsonb(payloads[card.card_id]),
                card.indexed_at,
            )
        )
        insert_sql = (
            f"INSERT INTO {EVIDENCE_CARD_TABLE} "
            "(card_id, tenant_id, generation_id, chunk_id, source_digest, card, indexed_at) "
            f"VALUES {values} ON CONFLICT (card_id) DO NOTHING RETURNING card_id"
        )
        inserted_rows = conn.execute(insert_sql, params).fetchall()
        inserted_ids = {row[0] for row in inserted_rows}

        pending = tuple(card for card in chunk if card.card_id not in inserted_ids)
        if not pending:
            continue

        existing_rows = conn.execute(
            f"SELECT card_id, card FROM {EVIDENCE_CARD_TABLE} WHERE card_id = ANY(%s)",
            ([card.card_id for card in pending],),
        ).fetchall()
        existing_by_id = {
            card_id: (
                _card_json(evidence_card_from_payload(payload))
                if isinstance(payload, Mapping)
                else None
            )
            for card_id, payload in existing_rows
        }
        for card in pending:
            if existing_by_id.get(card.card_id) != _card_json(card):
                raise ValueError(f"evidence card identity collision for {card.card_id}")


def _sqlite_put_cards(conn: sqlite3.Connection, tenant_id: str, cards: tuple[EvidenceCard, ...]) -> None:
    """Insert `cards` on a SQLite connection whose transaction the caller holds.

    `SQLiteEvidenceCardStore.put` and the lite store's card store share it: a card already present
    with identical content is accepted, a different card under the same identity is refused.
    """
    prepared = [(card, _card_json(card)) for card in cards]
    conn.execute(SQLITE_EVIDENCE_CARD_NO_REPLACE_DDL)
    for card, encoded in prepared:
        conn.execute(
            f"INSERT OR IGNORE INTO {EVIDENCE_CARD_TABLE} "
            "(card_id, tenant_id, generation_id, chunk_id, source_digest, card, indexed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                card.card_id,
                tenant_id,
                card.generation_id,
                card.chunk_id,
                card.source_digest,
                encoded,
                card.indexed_at.isoformat() if card.indexed_at else None,
            ),
        )
        existing = conn.execute(
            f"SELECT card FROM {EVIDENCE_CARD_TABLE} WHERE card_id = ?",
            (card.card_id,),
        ).fetchone()
        if existing is None or _card_json(evidence_card_from_payload(json.loads(existing[0]))) != encoded:
            raise ValueError(f"evidence card identity collision for {card.card_id}")


def _sqlite_resolved_card(card_id: str, tenant_id: str, row: tuple[Any, ...]) -> EvidenceCard | None:
    """Revalidate a card read back from SQLite: `(generation_id, chunk_id, digest, indexed_at, card)`.

    None for a card a redaction erased: it supports nothing, as a card never written would not.
    """
    generation_id, chunk_id, source_digest_value, indexed_at, encoded = row
    payload = json.loads(encoded)
    if not isinstance(payload, Mapping):
        raise ValueError("durable evidence card payload is not an object")
    card = evidence_card_from_payload(payload)
    if card.card_id != card_id or card.tenant_id != tenant_id:
        raise ValueError("durable evidence card identity mismatch")
    if isinstance(card, RedactedEvidenceCard):
        return None
    stored_indexed_at = card.indexed_at.isoformat() if card.indexed_at is not None else None
    if (
        card.generation_id != generation_id
        or card.chunk_id != chunk_id
        or card.source_digest != source_digest_value
        or stored_indexed_at != indexed_at
    ):
        raise ValueError("durable evidence card projection mismatch")
    return card


class PostgresEvidenceCardStore:
    """Tenant-scoped immutable evidence-card projection."""

    def __init__(self, dsn: str, *, tenant_id: str, statement_timeout_ms: int = 15000) -> None:
        if not dsn or not tenant_id:
            raise ValueError("dsn and tenant_id must be non-empty")
        if statement_timeout_ms < 1:
            raise ValueError("statement_timeout_ms must be positive")
        self.dsn = dsn
        self.tenant_id = tenant_id
        self.statement_timeout_ms = statement_timeout_ms
        self._held: psycopg.Connection | None = None

    def _connect(self) -> psycopg.Connection:
        return connect_tenant(self.dsn, self.tenant_id, self.statement_timeout_ms)

    def put(self, cards: Iterable[EvidenceCard]) -> None:
        """Insert cards idempotently, rejecting an identity collision with different content."""
        materialized = tuple(cards)
        if any(card.tenant_id != self.tenant_id for card in materialized):
            raise ValueError("evidence card tenant mismatch")
        if not materialized:
            return
        with self._connect() as conn, conn.transaction():
            _put_cards(conn, self.tenant_id, materialized)

    @contextmanager
    def one_connection(self) -> Iterator[None]:
        """Serve every `resolve` inside the block from one connection, opened once.

        An application waits inside the block for a rebuild or a forget
        (`PostgresFactLedger.application_lock`), so the connection turns the server's idle-session
        timeout off, as the lock's own session does.
        """
        if self._held is not None:
            yield
            return
        with self._connect() as conn:
            conn.execute("SET idle_session_timeout = 0")
            self._held = conn
            try:
                yield
            finally:
                self._held = None

    @contextmanager
    def _reader(self) -> Iterator[psycopg.Connection]:
        if self._held is not None:
            yield self._held
            return
        with self._connect() as conn:
            yield conn

    def resolve(self, card_id: str) -> EvidenceCard | None:
        """Resolve and revalidate one card from the authoritative durable projection."""
        with self._reader() as conn:
            row = conn.execute(
                f"SELECT generation_id, chunk_id, source_digest, indexed_at, card "
                f"FROM {EVIDENCE_CARD_TABLE} "
                "WHERE tenant_id = %s AND card_id = %s",
                (self.tenant_id, card_id),
            ).fetchone()
        if row is None:
            return None
        generation_id, chunk_id, source_digest_value, indexed_at, payload = row
        if not isinstance(payload, Mapping):
            raise ValueError("durable evidence card payload is not an object")
        card = evidence_card_from_payload(payload)
        if card.card_id != card_id or card.tenant_id != self.tenant_id:
            raise ValueError("durable evidence card identity mismatch")
        if isinstance(card, RedactedEvidenceCard):
            return None  # erased by a redaction: it supports nothing
        if (
            card.generation_id != generation_id
            or card.chunk_id != chunk_id
            or card.source_digest != source_digest_value
            or card.indexed_at != indexed_at
        ):
            raise ValueError("durable evidence card projection mismatch")
        return card


class SQLiteEvidenceCardStore(EvidenceCardStore):
    """Durable local card projection with the same immutable contract as PostgreSQL."""

    def __init__(self, path: str, *, tenant_id: str) -> None:
        if not path or not tenant_id:
            raise ValueError("path and tenant_id must be non-empty")
        super().__init__()
        self.path = path
        self.tenant_id = tenant_id
        self._conn = connect_fact_file(path)
        self._conn.executescript(SQLITE_EVIDENCE_CARD_DDL)

    def put(self, cards: Iterable[EvidenceCard]) -> None:
        materialized = tuple(cards)
        if any(card.tenant_id != self.tenant_id for card in materialized):
            raise ValueError("evidence card tenant mismatch")
        if not materialized:
            return
        with self._lock, _immediate_transaction(self._conn):
            _sqlite_put_cards(self._conn, self.tenant_id, materialized)

    def resolve(self, card_id: str) -> EvidenceCard | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT generation_id, chunk_id, source_digest, indexed_at, card "
                f"FROM {EVIDENCE_CARD_TABLE} WHERE tenant_id = ? AND card_id = ?",
                (self.tenant_id, card_id),
            ).fetchone()
        if row is None:
            return None
        card = _sqlite_resolved_card(card_id, self.tenant_id, tuple(row))
        return card

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "SQLiteEvidenceCardStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = ["EVIDENCE_CARD_TABLE", "PostgresEvidenceCardStore", "SQLiteEvidenceCardStore"]
