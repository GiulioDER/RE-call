"""Generation-backed graph serving must not rescan immutable chunk metadata per request."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from sqlite3 import Connection

import psycopg
import pytest
from psycopg.types.json import Jsonb

from recall import generation_validation
from recall.generation_store import GenerationStore
from recall.index_graph import GraphReadiness, SemanticGraphProjection
from recall.lite import graph as lite_graph
from recall.lite.store import LiteStore
from recall.supersession_hold import APPROVED_EVENT
from recall.supersession_records import pg_record_revision
from recall.types import Chunk
from tests.conftest import TEST_DSN, requires_db
from tests.test_semantic_graph_db import graph_rows as graph_rows


class _Result:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class _Connection:
    """Count chunk scans separately from bounded revision lookups and record reads."""

    def __init__(self, rows):
        self.rows = rows
        self.calls = 0
        self.record_reads = 0
        self.held_scans = 0

    def execute(self, query, _params):
        if "recall_supersession_revisions" in query:
            return _Result([(0,)])
        if "recall_audit_events" in query:
            self.record_reads += 1
            return _Result([(0,)] if "count(*)" in query else [])
        if "supersedes_held" in query:
            self.held_scans += 1
        self.calls += 1
        return _Result(self.rows)


class _Store(GenerationStore):
    def __init__(self, connection):
        self._tenant = "tenant-1"
        self._init_generation_state()
        self._supersession_cache = None
        self._supersession_scans = 0
        self._connection = connection
        self.generation = "generation-1"
        self.corpus_fingerprint = "corpus-1"

    def _generation_id(self):  # type: ignore[no-untyped-def]
        return self.generation

    def _serving_identity(self, generation_id=None):  # type: ignore[no-untyped-def]
        return generation_id or self.generation, self.corpus_fingerprint

    def _active_generation_state(self) -> tuple[str, str]:
        return self.generation, self.corpus_fingerprint

    def _with_retry(self, operation):  # type: ignore[no-untyped-def]
        return operation(self._connection)

    def _read_hidden_sources(self) -> frozenset[str]:
        return frozenset()


def test_generation_store_caches_supersession_scan_per_generation() -> None:
    """The immutable serving store should transfer the full supersession result only once.

    Red proof node: ``generation-supersession-cache-001`` targets
    ``recall.generation_store.GenerationStore.supersession_all``. Mutating the implementation to
    execute the SQL on every call makes ``connection.calls`` equal 2 and fails because the old
    path repeated the full generation scan and its payload for every graph request.

    Stub changed 2026-10-23: the store also reads the audit ledger (the records of removed memos,
    and their count, read on every call as part of the cache key), which `_Connection` answers
    apart from the scans it counts. Re-proved red the same day by disabling the cache hit in
    `GenerationStore.supersession_graph` (recall/generation_store.py): fails on
    ``connection.calls == 1`` with 2.

    FIX-004 (2026-10-26) replaces that history count with a bounded revision lookup. The stub
    now recognizes this deliberately changed query contract; the scan assertions remain intact.
    A cache-hit comparison mutation supplies the new fixture's required RED/GREEN receipt.

    The references that wait for a person are read in the same scan and cached with the rest:
    ``red_proofs.toml#supersession-hold-scanned-on-every-request``.
    """
    connection = _Connection([("old.md", "new.md", None, None, None, None, None)])
    store = _Store(connection)

    first = store.supersession_all()
    second = store.supersession_all()

    assert first == second
    assert connection.held_scans == 1, "the waiting references were scanned again on a cached read"
    assert connection.calls == 1
    assert store._supersession_scans == 1


def test_generation_store_retires_supersession_cache_when_generation_changes() -> None:
    """A generation switch must not reuse the previous generation's closure."""
    connection = _Connection([("old.md", "new.md", None, None, None, None, None)])
    store = _Store(connection)

    store.supersession_all()
    store.generation = "generation-2"
    store.supersession_all()

    assert connection.calls == 2
    assert store._supersession_scans == 2


def test_generation_store_caches_ready_marker_without_caching_not_ready(monkeypatch) -> None:
    """Cache only a positive immutable marker so a later build can become ready.

    Red proof node: ``generation-readiness-cache-001`` targets
    ``recall.generation_store.GenerationStore.graph_readiness``. Mutating the implementation to
    cache every result makes the second call after ``GRAPH_NOT_READY`` return the stale negative
    result and fails because the serving path would refuse a graph that became ready.
    """
    calls: list[str] = []
    ready = GraphReadiness(
        ready=True,
        tenant_id="tenant-1",
        generation_id="generation-1",
        graph_id="graph-1",
        graph_fingerprint="fingerprint-1",
        entity_count=1,
        mention_count=1,
        relation_count=1,
        diagnostic_count=0,
    )
    not_ready = GraphReadiness(
        ready=False,
        tenant_id="tenant-1",
        generation_id="generation-1",
        graph_id=None,
        graph_fingerprint=None,
        entity_count=0,
        mention_count=0,
        relation_count=0,
        diagnostic_count=0,
        reason="GRAPH_NOT_READY",
    )
    outcomes = iter((ready, ready))

    def read(_connection, _tenant, generation):  # type: ignore[no-untyped-def]
        calls.append(generation)
        return next(outcomes)

    monkeypatch.setattr("recall.generation_store.read_graph_readiness", read)
    store = _Store(_Connection([]))

    with store.snapshot():
        assert store.graph_readiness() is ready
        assert store.graph_readiness() is ready
        assert calls == ["generation-1"]

        store.invalidate_graph_readiness()
        outcomes = iter((not_ready, ready))
        assert store.graph_readiness() is not_ready
        assert store.graph_readiness() is ready
        assert calls == ["generation-1", "generation-1", "generation-1"]


def test_generation_store_rereads_ready_marker_after_rebuild(monkeypatch) -> None:
    """red_proofs.toml#hunt-graph-readiness-across-snapshots."""
    store = object.__new__(GenerationStore)
    store._tenant = "tenant-1"
    store._init_generation_state()
    monkeypatch.setattr(store, "_active_generation_state", lambda: ("generation-1", "corpus-1"))
    monkeypatch.setattr(store, "_read_hidden_sources", frozenset)
    monkeypatch.setattr(store, "_with_retry", lambda operation: operation(None))
    readiness = GraphReadiness(
        ready=True,
        tenant_id="tenant-1",
        generation_id="generation-1",
        graph_id="graph-1",
        graph_fingerprint="fingerprint-1",
        entity_count=1,
        mention_count=1,
        relation_count=1,
        diagnostic_count=0,
    )
    monkeypatch.setattr("recall.generation_store.read_graph_readiness", lambda *_args: readiness)

    with store.snapshot():
        assert store.graph_readiness().graph_fingerprint == "fingerprint-1"

    readiness = replace(readiness, graph_id="graph-2", graph_fingerprint="fingerprint-2")
    with store.snapshot():
        assert store.graph_readiness().graph_fingerprint == "fingerprint-2"


@pytest.mark.parametrize("explicit", [False, True], ids=["snapshot", "explicit"])
def test_generation_store_releases_ready_marker_on_pin_exit(monkeypatch, explicit: bool) -> None:
    """red_proofs.toml#hunt-graph-readiness-releases-pin."""
    store = _Store(_Connection([]))
    monkeypatch.setattr(store, "_read_corpus_fingerprint", lambda *_args, **_kwargs: "corpus-1")
    reads: list[str] = []

    def read(_connection: object, tenant: str, generation: str) -> GraphReadiness:
        reads.append(generation)
        return GraphReadiness(
            ready=True,
            tenant_id=tenant,
            generation_id=generation,
            graph_id="graph-1",
            graph_fingerprint="fingerprint-1",
            entity_count=1,
            mention_count=1,
            relation_count=1,
            diagnostic_count=0,
        )

    monkeypatch.setattr("recall.generation_store.read_graph_readiness", read)
    pin = store.pin_generation(store.generation) if explicit else store.snapshot()
    with pin:
        readiness = store.graph_readiness()
        assert readiness.ready
        assert store.graph_readiness() is readiness
        assert reads == ["generation-1"]

    assert store._graph_readiness_cache.get() is None


def test_lite_graph_write_failure_leaves_supersession_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#lite-supersession-commits-before-graph."""
    write_graph = lite_graph.write_graph

    def fail_write(conn: Connection, graph: SemanticGraphProjection, version: int) -> None:
        write_graph(conn, graph, version)
        raise RuntimeError("controlled graph write failure")

    chunks = [
        Chunk("old", "file:///notes/old.md", "The lift is inspected in April.", {"file": "old.md"}),
        Chunk("new", "file:///notes/new.md", "The lift is inspected in May.",
              {"file": "new.md", "supersedes_held": "old", "content_hash": "a" * 64}),
    ]
    with LiteStore(tmp_path / "memory.db", dim=2) as store:
        store.upsert(chunks, [[1.0, 0.0], [1.0, 0.0]])
        (claim,) = store.held_supersessions()
        store.rebuild_semantic_graph()
        readiness = store.graph_readiness()
        assert readiness.ready
        revision = store.corpus_revision()
        monkeypatch.setattr(lite_graph, "write_graph", fail_write)

        with pytest.raises(RuntimeError, match="controlled graph write failure"):
            store.approve_supersession(claim, approved_by="a person")

        assert store.held_supersessions() == [claim], "approval took effect despite the graph write failure"
        assert store.corpus_revision() == revision
        assert store.graph_readiness() == readiness
        assert store._metadata_values(
            "SELECT event_type FROM audit_events WHERE event_type = ?", (APPROVED_EVENT,),
        ) == []


@requires_db
def test_generation_graph_write_failure_leaves_supersession_held(
    graph_rows: tuple[str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#generation-supersession-commits-before-graph."""
    tenant, generation = graph_rows
    write_graph = generation_validation.write_semantic_graph

    def fail_write(conn: psycopg.Connection, graph: SemanticGraphProjection) -> None:
        write_graph(conn, graph)
        raise RuntimeError("controlled graph write failure")

    with psycopg.connect(TEST_DSN, autocommit=True) as conn, GenerationStore(TEST_DSN, 64, tenant=tenant) as store:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        with conn.cursor() as cursor:
            cursor.executemany(
                "UPDATE recall_chunks_v1 SET metadata = %s "
                "WHERE tenant_id = %s AND generation_id = %s AND chunk_id = %s",
                [
                    (Jsonb({"file": "memo.md"}), tenant, generation, "chunk-1"),
                    (Jsonb({"file": "new.md", "supersedes_held": "memo", "content_hash": "a" * 64}),
                     tenant, generation, "chunk-2"),
                ],
            )
        (claim,) = store.held_supersessions()
        revision = pg_record_revision(conn, tenant)
        monkeypatch.setattr(generation_validation, "write_semantic_graph", fail_write)

        with pytest.raises(RuntimeError, match="controlled graph write failure"):
            store.approve_supersession(claim, approved_by="a person")

        assert store.held_supersessions() == [claim], "approval took effect despite the graph write failure"
        assert pg_record_revision(conn, tenant) == revision
        assert conn.execute(
            "SELECT event_type FROM recall_audit_events WHERE tenant_id = %s AND event_type = %s",
            (tenant, APPROVED_EVENT),
        ).fetchall() == []


@requires_db
def test_generation_graph_keeps_claim_across_approval(
    graph_rows: tuple[str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """See `red_proofs.toml#supersession-hold-graph-mixes-snapshots`."""
    tenant, generation = graph_rows
    execute = psycopg.Connection.execute
    approved = False

    def approve_after_metadata_scan(connection, query, *args, **kwargs):
        nonlocal approved
        cursor = execute(connection, query, *args, **kwargs)
        if not approved and isinstance(query, str) and "t.supersedes AS supersedes" in query:
            approved = True
            store.approve_supersession(claim, approved_by="a person")
        return cursor

    with psycopg.connect(TEST_DSN, autocommit=True) as conn, GenerationStore(TEST_DSN, 64, tenant=tenant) as store:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        with conn.cursor() as cursor:
            cursor.executemany(
                "UPDATE recall_chunks_v1 SET metadata = %s "
                "WHERE tenant_id = %s AND generation_id = %s AND chunk_id = %s",
                [
                    (Jsonb({"file": "memo.md"}), tenant, generation, "chunk-1"),
                    (Jsonb({"file": "new.md", "supersedes_held": "memo", "content_hash": "a" * 64}),
                     tenant, generation, "chunk-2"),
                ],
            )
        (claim,) = store.held_supersessions()
        monkeypatch.setattr(psycopg.Connection, "execute", approve_after_metadata_scan)

        with store.pin_generation(generation):
            graph = store.supersession_graph()
            assert approved
            assert (graph.edges, graph.held) == ({}, {"memo.md": ("new.md",)})
            graph = store.supersession_graph()
            assert (graph.edges, graph.held) == ({"memo.md": "new.md"}, {})
