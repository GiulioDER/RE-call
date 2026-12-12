"""`lookup_records`, step by step: the refusals of a malformed query and the successor read.

Characterisation tests written before `lookup_records` was split into its steps, so each step
keeps the behaviour the unsplit function had. No database: the stores are namespaces answering
what `lookup_records` asks of them.
"""

from __future__ import annotations

import types
from datetime import UTC, datetime
from typing import Any

from recall.records import RecordsQueryError, lookup_records
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.supersession import ReferenceIndex, SupersessionGraph
from recall.types import Chunk
from tests.audit_memory_support import EXPECTED

BUG = EXPECTED["RE-call__0123456789ab__BUG-001.md"]
NOW = datetime(2026, 11, 1, tzinfo=UTC)


def _store(**members: Any) -> Any:
    chunk = Chunk("c", "/corpus/c.md", "", {"file": "c.md", "recall_record": {**BUG, "id": "C"}})
    graph = SupersessionGraph(edges={})
    defaults: dict[str, Any] = {
        "tenant": "t",
        "record_chunks": lambda **_kwargs: [chunk],
        "supersession_graph": lambda: graph,
    }
    return types.SimpleNamespace(**{**defaults, **members})


def _refusal(**query: Any) -> str:
    try:
        lookup_records(_store(), **query)
    except (RecordsQueryError, PermissionError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return "no refusal"


def test_a_malformed_limit_or_policy_is_refused_with_its_reason() -> None:
    """red_proofs.toml#records-lookup-step-refusals"""
    assert _refusal(ids=["C"], limit=None) == (
        "RecordsQueryError: an unbounded limit is only for an all_records dump"
    )
    for limit in (0, 501, True, "5"):
        assert _refusal(ids=["C"], limit=limit) == (
            "RecordsQueryError: limit must be an integer from 1 to 500"
        ), limit
    policy = SourceSecurityPolicy((SourceRule("c.md"),))
    assert _refusal(ids=["C"], security_policy=policy) == (
        "RecordsQueryError: access_context is required when security_policy is configured"
    )
    assert _refusal(ids=["C"], security_policy=policy, access_context=AccessContext("reader", "other")) == (
        "PermissionError: access context tenant does not match the serving store"
    )
    assert [r["id"] for r in lookup_records(_store(), ids=["C"], limit=1)["records"]] == ["C"]


def test_a_row_whose_record_cannot_be_read_is_not_a_record() -> None:
    """red_proofs.toml#records-lookup-step-unreadable-record-skipped"""
    good = Chunk("c", "/corpus/c.md", "", {"file": "c.md", "recall_record": {**BUG, "id": "C"}})
    unreadable = Chunk("u", "/corpus/u.md", "", {"file": "u.md", "recall_record": {**BUG, "id": 7}})
    store = _store(record_chunks=lambda **_kwargs: [unreadable, good])
    found = lookup_records(store, all_records=True)
    assert [(r["id"], r["chunk_ids"]) for r in found["records"]] == [("C", ["c"])]


def test_a_successor_outside_the_record_rows_is_read_through_iter_chunks() -> None:
    """A store with no scoped reader is read whole for the successor a policy must decide on.

    red_proofs.toml#records-lookup-step-successor-fallback
    """
    policy = SourceSecurityPolicy((SourceRule("docs"),))
    old = Chunk("old", "/corpus/docs/old.md", "", {
        "file": "docs/old.md", "security_policy_digest": policy.digest,
        "recall_record": {**BUG, "id": "OLD"},
    })
    new = Chunk("new", "/corpus/docs/new.md", "", {
        "file": "docs/new.md", "security_policy_digest": policy.digest,
    })
    graph = SupersessionGraph(
        edges={"docs/old.md": "docs/new.md"},
        references=ReferenceIndex([(row.metadata["file"], row.source) for row in (old, new)]),
    )
    store = _store(
        record_chunks=lambda **_kwargs: [old],
        supersession_graph=lambda: graph,
        iter_chunks=lambda: [old, new],
    )
    result = lookup_records(
        store, ids=["OLD"], security_policy=policy, access_context=AccessContext("reader", "t"), now=NOW,
    )
    assert result["records"][0]["superseded_by"] == "docs/new.md"
    assert (result["tenant_id"], result["generation_id"], result["truncated"]) == ("t", "legacy", False)
    withheld = lookup_records(
        _store(record_chunks=lambda **_kwargs: [old], supersession_graph=lambda: graph, iter_chunks=lambda: [old]),
        ids=["OLD"], security_policy=policy, access_context=AccessContext("reader", "t"), now=NOW,
    )
    assert withheld["records"][0]["superseded_by"] == "<withheld>"


def test_legacy_postgres_records_and_graph_share_one_read_snapshot() -> None:
    """red_proofs.toml#records-legacy-shared-read-snapshot"""
    from contextlib import contextmanager

    from recall.store import PgVectorStore

    class State:
        version = 1

    state = State()

    class Connection:
        snapshot_version: int | None = None
        repeatable_read = False

        @contextmanager
        def transaction(self):
            try:
                yield self
            finally:
                self.snapshot_version = None
                self.repeatable_read = False

        def execute(self, query: str) -> None:
            self.repeatable_read = "REPEATABLE READ" in query
            return None

        def records(self):
            if self.repeatable_read and self.snapshot_version is None:
                self.snapshot_version = state.version
            version = state.version if self.snapshot_version is None else self.snapshot_version
            result = [Chunk("old", "/corpus/old.md", "", {
                "file": "old.md", "recall_record": BUG,
            })]
            state.version = 2
            return version, result

        def graph(self):
            from recall.supersession import SupersessionGraph

            if self.repeatable_read and self.snapshot_version is None:
                self.snapshot_version = state.version
            version = state.version if self.snapshot_version is None else self.snapshot_version
            edges = {"old.md": "new.md"} if version == 2 else {}
            return SupersessionGraph(edges=edges)

    class Pool:
        def __init__(self, conn):
            self.conn = conn

        @contextmanager
        def connection(self):
            yield self.conn

    class SharedPool:
        def __init__(self, conn):
            self.conn = conn

        @contextmanager
        def tenant_transaction(self, _tenant, *, repeatable_read=False):
            with self.conn.transaction():
                if repeatable_read:
                    self.conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                yield self.conn

    class LegacyStore(PgVectorStore):
        def record_chunks(self, **_kwargs):
            return self._with_retry(lambda conn: conn.records())[1]

        def supersession_graph(self):
            return self._with_retry(lambda conn: conn.graph())

    for mode in ("direct", "pool", "shared"):
        state.version = 1
        connection = Connection()
        store = object.__new__(LegacyStore)
        store._conn = connection
        store._pool = Pool(connection) if mode == "pool" else None
        store._shared = SharedPool(connection) if mode == "shared" else None
        store._closed = False
        store._tenant = "t"
        store._index_generation_id = "legacy"
        store._statement_timeout_ms = None
        store._connect_timeout_s = 1

        result = lookup_records(store, ids=[BUG["id"]], now=NOW)
        assert result["records"][0]["superseded_by"] is None, mode
