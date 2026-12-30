"""A route change writes the notes it changes in one batch, however many they are."""

from __future__ import annotations

import uuid
from typing import Any

import psycopg

from recall.embeddings import HashingEmbedder
from recall.store import PgVectorStore
from recall.supersession_carry import carry_supersession_state
from recall.types import Chunk
from tests.conftest import TEST_DSN, requires_db

DIM = 64


class CountingCursor(psycopg.Cursor[Any]):
    """Counts the calls that send SQL; `Connection.execute` goes through its cursor too."""

    calls = 0

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        CountingCursor.calls += 1
        return super().execute(*args, **kwargs)

    def executemany(self, *args: Any, **kwargs: Any) -> None:
        CountingCursor.calls += 1
        super().executemany(*args, **kwargs)


def _index(store: PgVectorStore, key: str, count: int) -> None:
    chunks = [
        Chunk(id=f"new{n}#0", source=f"/notes/new{n}.md", text=f"note {n}",
              metadata={"file": f"new{n}.md", key: f"old{n}"})
        for n in range(count)
    ]
    store.upsert(chunks, HashingEmbedder(dim=DIM).embed([chunk.text for chunk in chunks]))


def _calls_to_carry(count: int) -> int:
    """Carry `count` held notes onto a table where each is in effect; how many calls sent SQL."""
    suffix = uuid.uuid4().hex[:10]
    tenant, outgoing, incoming = f"batch-{suffix}", f"batch_out_{suffix}", f"batch_in_{suffix}"
    with (
        PgVectorStore(TEST_DSN, dim=DIM, table=outgoing, tenant=tenant) as served,
        PgVectorStore(TEST_DSN, dim=DIM, table=incoming, tenant=tenant) as promoted,
    ):
        try:
            served.ensure_schema()
            promoted.ensure_schema()
            _index(served, "supersedes_held", count)
            _index(promoted, "supersedes", count)
            with psycopg.connect(TEST_DSN, cursor_factory=CountingCursor) as conn:
                before = CountingCursor.calls
                carry_supersession_state(conn, tenant, outgoing, incoming)
                calls = CountingCursor.calls - before
            with psycopg.connect(TEST_DSN) as conn:
                stored = conn.execute(
                    f"SELECT id, metadata->>'supersedes', metadata->>'supersedes_held' FROM {incoming}"  # noqa: S608 (a table name this test made)
                ).fetchall()
            assert sorted(stored) == sorted((f"new{n}#0", None, f"old{n}") for n in range(count))
        finally:
            served.drop_table()
            promoted.drop_table()
            with psycopg.connect(TEST_DSN) as conn:
                conn.execute("DELETE FROM recall_supersession_revisions WHERE tenant_id = %s", (tenant,))
    return calls


@requires_db
def test_a_route_change_sends_one_batch_however_many_notes_changed() -> None:
    """red_proofs.toml#supersession-carry-updates-one-note-at-a-time"""
    few = _calls_to_carry(2)
    assert few > 0
    assert _calls_to_carry(20) == few
