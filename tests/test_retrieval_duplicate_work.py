"""Per-query work done once, not repeated: P4 of the core-module optimization.

Invariants:

1. One `trusted_search` embeds each distinct query text once, however many expansion searches
   it runs (`recall.trust._RequestQueryMemo`). Document, structural and successor expansion
   re-search with the same text, and each call used to embed it again.
2. `register_evidence_cards` writes on the serving store's tenant-bound connection
   (`recall.provenance_cards._put_cards`) while the erasure lock is held.
3. `trusted_related(relation="supersession")` on a store without a bounded path fetches the
   seed by id, and scans the corpus only when the seed has supersession edges at all.

Red proof, recorded 2026-09-23 against this branch's base (`763bad2e`, P3) by restoring the
pre-change `recall/trust.py`, `recall/provenance_cards.py`, `recall_mcp/provenance.py` and
`recall/related.py`:

* `test_a_search_with_document_expansion_embeds_its_query_once` failed with `assert 3 == 1`.
* `test_evidence_cards_are_written_on_the_store_connection` failed at `register_evidence_cards`
  with `AssertionError: a new database connection was opened for the evidence cards`.
* `test_supersession_without_edges_reads_no_corpus` failed with `assert 2 == 0`.
* `test_supersession_with_an_edge_scans_once_and_finds_the_successor` failed with
  `assert 2 == 1`.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from recall.calibration import Calibration
from recall.related import trusted_related
from recall.retriever import DocumentExpansionPolicy
from recall.trust import trusted_search
from recall.trust_policy import TrustPolicy
from recall.types import Chunk, ScoredChunk
from tests.conftest import requires_db


# --- 1. one embedding per query text -----------------------------------------------------------


class _CountingEmbedder:
    dim = 2
    name = "counting"

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [1.0, 0.0]


class _SearchStore:
    tenant = "acme"

    def __init__(self) -> None:
        self.dense_calls = 0

    def query_dense(self, vector, k, source=None, scope=None):  # type: ignore[no-untyped-def]
        self.dense_calls += 1
        return [
            ScoredChunk(Chunk(f"c{i}", f"s{i % 2}.md", f"text {i}", {"file": f"s{i % 2}.md"}), 0.9)
            for i in range(4)
        ][:k]

    def query_sparse(self, query, k, source=None, vec=None, scope=None):  # type: ignore[no-untyped-def]
        return []

    def newest_indexed_at(self):  # type: ignore[no-untyped-def]
        return None

    def supersession(self):  # type: ignore[no-untyped-def]
        return {}, frozenset()


def test_a_search_with_document_expansion_embeds_its_query_once() -> None:
    embedder = _CountingEmbedder()
    store = _SearchStore()

    trusted_search(
        store,  # type: ignore[arg-type]
        embedder,
        "what changed",
        k=4,
        calibration=Calibration(embedder="counting", threshold=0.1, scale=0.1),
        policy=TrustPolicy.development(),
        document_expansion=DocumentExpansionPolicy(
            enabled=True, max_sources=2, chunks_per_source=2, relational_query_only=False
        ),
    )

    assert store.dense_calls > 1  # the expansion searches really ran
    assert len(embedder.queries) == 1


# --- 2. evidence cards on the store's connection -----------------------------------------------


@requires_db
@pytest.mark.parametrize("shared", [False, True], ids=["direct", "shared"])
def test_evidence_cards_are_written_on_the_store_connection(monkeypatch, make_store, request, shared) -> None:
    """Red proof: red_proofs.toml#evidence-registration-uses-serving-connection."""
    from recall.pool import SharedPool
    from recall.provenance_cards import PostgresEvidenceCardStore
    from recall.store import PgVectorStore
    from recall.types import EvidenceCard
    from recall.application import evidence_cards

    store = make_store(2)
    if shared:
        pool = SharedPool(
            store.dsn,
            min_size=1,
            max_size=1,
            connect_kwargs={"options": "-c default_transaction_isolation=repeatable\\ read"},
        )
        request.addfinalizer(pool.close)
        store = PgVectorStore(store.dsn, dim=2, table=store.table, shared_pool=pool)
        request.addfinalizer(store.close)
    store.upsert(
        [Chunk("chunk-1", "notes.md", "notes", {"file": "notes.md", "content_hash": "digest"})],
        [[1.0, 0.0]],
    )
    serving_connections = []
    card_writes = []
    transaction_method = (
        "_with_read_committed_transaction"
        if hasattr(store, "_with_read_committed_transaction")
        else "_with_retry"
    )
    borrow = getattr(store, transaction_method)
    put = evidence_cards._put_cards

    def observe_borrow(op):
        def capture(conn):
            serving_connections.append(conn)
            return op(conn)

        return borrow(capture)

    def observe_put(conn, tenant, cards):
        assert any(conn is serving for serving in serving_connections)
        assert conn.execute(
            "SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND mode = 'ShareLock' "
            "AND granted AND pid = pg_backend_pid()"
        ).fetchone(), "the serving connection must hold the shared erasure lock"
        assert conn.execute("SHOW transaction_isolation").fetchone() == ("read committed",)
        card_writes.append(conn)
        put(conn, tenant, cards)

    monkeypatch.setattr(store, transaction_method, observe_borrow)
    monkeypatch.setattr(evidence_cards, "_put_cards", observe_put)
    monkeypatch.delenv("RECALL_FACT_WRITE_DSN", raising=False)

    card = EvidenceCard(
        card_id="",
        chunk_id="chunk-1",
        source="notes.md",
        source_digest="digest",
        valid_from=None,
        valid_until=None,
        first_indexed_at=datetime(2026, 8, 31, tzinfo=UTC),
        indexed_at=datetime(2026, 9, 1, tzinfo=UTC),
        tenant_id=store.tenant,
        generation_id=store.generation_id,
        pipeline_fingerprint="p" * 64,
        corpus_fingerprint="c" * 64,
        calibration_id="cal-1",
        calibration_status="certified",
        trust_state="trusted",
        verdict="ok",
        confidence=0.99,
        rank=1,
    )

    evidence_cards.register_evidence_cards([card], store=store)

    assert len(card_writes) == 1
    assert PostgresEvidenceCardStore(store.dsn, tenant_id=store.tenant).resolve(card.card_id) == card


# --- 3. supersession without a corpus scan -----------------------------------------------------


class _RelatedStore:
    tenant = "tenant-a"
    generation_id = "gen-1"

    def __init__(self, edges: dict[str, str]) -> None:
        self.chunks = [
            Chunk("seed", "old.md", "seed", {"file": "old.md", "ord": 1}),
            Chunk("successor", "new.md", "successor", {"file": "new.md", "ord": 1}),
            Chunk("other", "other.md", "other", {"file": "other.md", "ord": 1}),
        ]
        self.edges = edges
        self.scans = 0

    def iter_chunks(self, batch_size=1000):  # type: ignore[no-untyped-def]
        self.scans += 1
        return iter(self.chunks)

    def chunks_by_ids(self, chunk_ids):  # type: ignore[no-untyped-def]
        return {c.id: c for c in self.chunks if c.id in set(chunk_ids)}

    def supersession_all(self):  # type: ignore[no-untyped-def]
        return dict(self.edges), frozenset(), {}


def _related(store: _RelatedStore):  # type: ignore[no-untyped-def]
    return trusted_related(
        store,  # type: ignore[arg-type]
        "seed",
        relation="supersession",
        calibration=Calibration(embedder="fixture", threshold=0.5),
        policy=TrustPolicy.development(),
        now=datetime(2026, 8, 24, tzinfo=UTC),
    )


def test_supersession_without_edges_reads_no_corpus() -> None:
    store = _RelatedStore(edges={})

    result = _related(store)

    assert [item.chunk.id for item in result.items] == []
    assert store.scans == 0


def test_supersession_with_an_edge_scans_once_and_finds_the_successor() -> None:
    store = _RelatedStore(edges={"old.md": "new.md"})

    result = _related(store)

    assert [item.chunk.id for item in result.items] == ["successor"]
    assert store.scans == 1


class _ScopedRelatedStore(_RelatedStore):
    def __init__(self, edges: dict[str, str]) -> None:
        super().__init__(edges)
        self.hydrated: list[str] = []

    def iter_scoped_chunks(self, scope, *, include_text=True):
        assert not include_text, "the lineage match reads metadata only"
        return iter(Chunk(c.id, c.source, "", c.metadata) for c in self.chunks)

    def chunks_by_ids(self, chunk_ids):
        self.hydrated.extend(chunk_ids)
        return super().chunks_by_ids(chunk_ids)


def test_supersession_with_an_edge_reads_text_for_the_lineage_only() -> None:
    """red_proofs.toml#supersession-related-scans-the-corpus"""
    store = _ScopedRelatedStore(edges={"old.md": "new.md"})

    result = _related(store)

    assert [item.chunk.id for item in result.items] == ["successor"]
    assert store.scans == 0
    assert store.hydrated == ["seed", "successor"]
