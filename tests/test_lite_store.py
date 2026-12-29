"""`LiteStore` answers the store calls the indexer and the retriever make, with the Postgres rules.

No database server: each test gets its own SQLite file under `tmp_path`.

Invariants and the failure each one catches:
- S1 dense search is an exact cosine ranking, best first, with the true cosine as the score.
- S2 a `source=` filter matches the root-relative `file` or the absolute source, as Postgres does.
- S3 the keyword leg matches stemmed terms, ignores stop words, and puts numeric matches first.
- S4 a keyword search given `vec` scores its hits by dense cosine, keeping keyword order.
- S5 re-indexing a source keeps each chunk's `first_indexed_at` (the trust layer dates
  supersession by it) while moving `indexed_at`.
- S6 a file re-indexed from another root (same project, same relative file) replaces its old rows
  instead of landing beside them.
- S7 folder, facet and prefix scopes filter exactly like `Scope.predicate`.
- S8 one file holds one tenant and one embedding width; opening it otherwise is refused.
- S9 the real `Indexer` indexes, skips unchanged files and prunes vanished ones on a lite store.
- S24 a keyword score is PostgreSQL's `ts_rank` value; repeats add with diminishing returns.
- S25 no length penalty: a long chunk ties a short one on equal counts (BM25 would not).
- S26 two matched words outrank one word repeated three times.
- S27 a query number found in `numeric_values` adds the Postgres store's 0.25.
- S28 the numpy top-k returns exactly what sorting every row would, ties broken by chunk id.
- S29 `newest_indexed_at` moves with every write (it is served from the cached rows).
- S30 a scoped keyword search still filters by scope.
- S31 a scoped dense search filters the rows once per corpus version and scope, and a write
  that adds an in-scope row is seen by the very next scoped search.
- S32 a prefix scope builds each prefix's pattern once, not once per row.

Red proof, 2026-10-07, each mutation alone against `recall/lite/store.py`, failing in the named
assertion (JUnit XML), then restored byte for byte and green:
- M1 (S1) the matrix left unnormalised: the ranking came back `['a2', 'a1', 'a3']`.
- M2 (S2) `source=` compared to the absolute source only: `[] == ['b1']`.
- M3 (S3) stop words kept in the query: "a query of stop words matched something".
- M4 (S3) numeric matches not sorted first: "numeric matches were not ranked first".
- M5 (S4) keyword hits re-sorted by cosine: "the vector changed the keyword order".
- M6 (S5) the `first_indexed_at` restore skipped: "re-indexing moved the first write forward".
- M7 (S6) the project and file delete skipped: "the old root's rows stayed beside the new ones".
- M8 (S7) the folder arm without the separator: "a folder matched a sibling with the same prefix".
- M9 (S8) the tenant and width check skipped: `DID NOT RAISE LiteStoreError`.
- M10 (S9) `source_content_hashes` forgetting every hash: "an unchanged file was re-indexed".

Audit of PR 894, 2026-10-07. Invariants added (S7's facet rows moved from a `facet` key to
`FACET_METADATA_KEY`, `type`, because the old fixture pinned the defect; a `facet` row stays as a
control that must not match):
- S10 a delete whose version bump fails leaves the cache and the file agreeing.
- S11 an error after which SQLite already rolled back reaches the caller unmasked.
- S12 a newline in a file name changes nothing an authorization prefix admits.
- S13 `_matches` knows every `Scope` field, and the digest arm filters.
- S14 a rowid freed by a delete is never given to a new row, so a stale read cannot alias it.
- S15 NaN and infinite embeddings are refused, as pgvector refuses them.
- S16 two first opens with different tenants cannot both claim one file.
- S17 the (project, file) delete each indexer flush runs uses its index.
- S18 `k` must be positive, as in the Postgres store.
- S19 a table name other than `chunks` is refused rather than ignored.
- S20 the helpers copied from `recall.store` still match it.
- S21 `chunks_for_source` and `iter_chunks` return Postgres's order without building the matrix.
- S22 a failed COMMIT does not leave the transaction open.
- S23 `iter_chunks` sees one snapshot and every id, the empty one included.

Red proof, run on the remote test host: the pre-fix `recall/lite` (PR head `f9d08cf5`) under these
tests failed S7 "the facet arm did not read FACET_METADATA_KEY", S10 "the delete committed without
moving the corpus version", S11 "the rollback masked the real error", S12 "a newline changed what
an authorization prefix admits", S14 "a reused rowid resolved to a deleted chunk", S15 and S16
`DID NOT RAISE LiteStoreError`, S18 `DID NOT RAISE ValueError`, S19 `DID NOT RAISE
LiteStoreError`, S21 "not in ingestion order". Where the pre-fix code lacks the symbol or the test
is a pin, a mutation of the fixed code, each alone, failed in the named assertion:
- MT (S10) `delete_sources` back under the bare lock, no transaction, `_bump` kept as fixed: "the
  delete committed without moving the corpus version, so another store still serves it".
- MI (S17) `chunks_project_file` index removed: "every indexer flush scans the table".
- MR (S20) `%?` dropped from the lite numeric regex: the pattern assertion.
- MC (S20) `_chunk_identity` accepting a mixed-project batch: the batch assertion.
- MS (S13) an `owner` field added to `Scope`: "Scope gained a field that ... `_matches` does not evaluate".
- MD (S13) the digest arm skipped: `{'d1', 'd2'} == {'d1'}`.
- MW (S11) ROLLBACK issued unconditionally: "the rollback masked the real error".
- W2 (S22) COMMIT moved outside the guarded `try`: "the failed commit left the transaction open".
- I2 (S23) keyset pages under separate reads: "the iteration mixed two corpus states".

Second round, same day, for the `ts_rank` leg and the faster dense selection:
- P1 (S24) the raw occurrence weight returned as the rank: "the keyword score is not ts_rank".
- P2 (S25) a length penalty added: "a longer chunk was penalised for its length".
- P3 (S26) raw counts instead of the 1/n**2 series: "one repeated word outranked two matched words".
- P4 (S27) the numeric boost removed: the score lacked the 0.25.
- P5 (S28) selecting exactly k with `argpartition`: "ties straddling the cut were not ordered by
  id". S28 also failed against the FIRST version of the fix, which kept a fixed margin of k + 32
  rows and dropped some of 40 tied rows; that is the defect it was written for.

Third round, same day, after a profile on the real corpus put two thirds of a strict search in
`newest_indexed_at` (a full table scan) and the dense leg in a copy of the whole matrix:
- Q1 (S29) `min` for the cached newest time: "the newest write time did not move with a write".
- Q2 (S29) the newest time frozen at the first call: the same assertion (`None is not None`).
- Q3 (S30) the keyword leg's scope check dropped: "a scoped keyword search returned a row outside
  its scope".
The unscoped dense leg now multiplies the cached matrix instead of a copy of it. That is a speed
change with no new behaviour, so it has no test of its own; S1, S7 and S14 still pin its results.

Fourth round, 2026-11-18 (CCA PERF-004), on the test host, failing in the named assertion:
- R1 (S31) against the pre-fix `_allowed` (master 9b98a18f5): "a repeated scoped search filtered
  the corpus again".
- R2 (S31) the cache kept on the store instead of the matrix (`self.__dict__.setdefault`), so a
  write does not drop it: "a scoped search did not see the row a write added".
- R3 (S32) against the pre-fix `_matches`: "the prefix pattern was built once per row".
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from recall.lite import LiteStore, LiteStoreError
from recall.scope import Scope
from recall.types import Chunk

DIM = 8


def _unit(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def _vec(*head: float) -> list[float]:
    return [*head, *([0.0] * (DIM - len(head)))]


def _chunk(cid: str, text: str, *, source: str = "/m/a.md", **metadata: object) -> Chunk:
    return Chunk(id=cid, source=source, text=text, metadata={"file": source.rsplit("/", 1)[-1], **metadata})


@pytest.fixture
def store(tmp_path: Path) -> LiteStore:
    return LiteStore(tmp_path / "memory.db", dim=DIM)


def test_dense_is_an_exact_cosine_ranking(store: LiteStore) -> None:
    store.replace_sources(
        ["/m/a.md"],
        [_chunk("a1", "alpha"), _chunk("a2", "beta"), _chunk("a3", "gamma")],
        [_vec(1, 0), _vec(1, 1), _vec(0, 1)],
    )
    hits = store.query_dense(_vec(1, 0.2), k=3)
    assert [h.chunk.id for h in hits] == ["a1", "a2", "a3"]
    expected = sum(a * b for a, b in zip(_unit(_vec(1, 0.2)), _unit(_vec(1, 1)), strict=True))
    assert hits[1].score == pytest.approx(expected, abs=1e-5), "the score is not the cosine"
    assert store.top_cosine(_vec(0, 1)) == pytest.approx(1.0, abs=1e-6)
    assert store.cosines_for(["a3", "missing"], _vec(0, 1)) == {"a3": pytest.approx(1.0, abs=1e-6)}


def test_a_source_filter_matches_the_file_or_the_source(store: LiteStore) -> None:
    store.replace_sources(["/m/a.md"], [_chunk("a1", "alpha", source="/m/a.md")], [_vec(1, 0)])
    store.replace_sources(["/m/b.md"], [_chunk("b1", "beta", source="/m/b.md")], [_vec(1, 0)])
    assert [h.chunk.id for h in store.query_dense(_vec(1, 0), k=5, source="b.md")] == ["b1"]
    assert [h.chunk.id for h in store.query_dense(_vec(1, 0), k=5, source="/m/a.md")] == ["a1"]


def test_keywords_are_stemmed_stop_words_ignored_numbers_first(store: LiteStore) -> None:
    store.replace_sources(
        ["/m/a.md"],
        [
            _chunk("c1", "The cache is warmed every night.", numeric_values=["5"]),
            _chunk("c2", "Caching prices for 5 minutes keeps the caches warm and the caches fresh.", numeric_values=["5"]),
            _chunk("c3", "Many caches caches caches serve stale prices.", numeric_values=[]),
            _chunk("c4", "Deploy region is eu-west.", numeric_values=[]),
        ],
        [_vec(1, 0), _vec(0, 1), _vec(1, 1), _vec(0, 0, 1)],
    )
    hits = store.query_sparse("how long are caches kept, 5 minutes?", k=10)
    ids = [h.chunk.id for h in hits]
    assert "c4" not in ids
    assert set(ids) == {"c1", "c2", "c3"}, "the stemmed term did not match every form of it"
    assert ids.index("c2") < ids.index("c3") and ids.index("c1") < ids.index("c3"), "numeric matches were not ranked first"
    assert store.query_sparse("the and of", k=5) == [], "a query of stop words matched something"


def test_keywords_with_a_vector_score_by_cosine(store: LiteStore) -> None:
    store.replace_sources(["/m/a.md"], [_chunk("c1", "cache warm"), _chunk("c2", "cache cache cache")], [_vec(1, 0), _vec(0, 1)])
    hits = store.query_sparse("cache", k=5, vec=_vec(1, 0))
    assert [h.chunk.id for h in hits] == ["c2", "c1"], "the vector changed the keyword order"
    assert {h.chunk.id: round(h.score, 5) for h in hits} == {"c2": 0.0, "c1": 1.0}


def test_reindexing_keeps_first_indexed_at(store: LiteStore) -> None:
    store.replace_sources(["/m/a.md"], [_chunk("a1", "v1")], [_vec(1, 0)])
    first = store.query_dense(_vec(1, 0), k=1)[0]
    time.sleep(0.01)
    store.replace_sources(["/m/a.md"], [_chunk("a1", "v2")], [_vec(1, 0)])
    second = store.query_dense(_vec(1, 0), k=1)[0]
    assert second.chunk.text == "v2"
    assert second.first_indexed_at == first.first_indexed_at, "re-indexing moved the first write forward"
    assert second.indexed_at is not None and first.indexed_at is not None and second.indexed_at > first.indexed_at


def test_a_file_from_another_root_replaces_its_old_rows(store: LiteStore) -> None:
    old = Chunk(id="x1", source="/home/a/memory/note.md", text="old", metadata={"project": "acme", "file": "note.md"})
    new = Chunk(id="y1", source="C:/memstores/acme/note.md", text="new", metadata={"project": "acme", "file": "note.md"})
    store.replace_sources([old.source], [old], [_vec(1, 0)])
    store.replace_sources([new.source], [new], [_vec(1, 0)])
    assert [h.chunk.text for h in store.query_dense(_vec(1, 0), k=5)] == ["new"], "the old root's rows stayed beside the new ones"
    assert store.project_file_hashes("acme") == {"note.md": ""}


def test_a_file_from_another_root_keeps_its_first_write(store: LiteStore) -> None:
    """The rows of another root have other ids, so their first write is found by file and ordinal.

    `red_proofs.toml#lite-replace-sources-keeps-first-write-across-roots`
    """
    aged = "2001-01-01T00:00:00.000000+00:00"
    old = Chunk(id="x1", source="/home/a/memory/note.md", text="old", metadata={"project": "acme", "file": "note.md", "ord": 0})
    store.replace_sources([old.source], [old], [_vec(1, 0)])
    with store._write():
        store._conn.execute("UPDATE chunks SET first_indexed_at = ?", (aged,))
    new = [
        Chunk(id=f"y{i}", source="C:/memstores/acme/note.md", text=f"new {i}", metadata={"project": "acme", "file": "note.md", "ord": i})
        for i in (0, 1)
    ]
    store.replace_sources([new[0].source], new, [_vec(1, 0), _vec(0, 1)])
    firsts = dict(store._conn.execute("SELECT id, first_indexed_at FROM chunks").fetchall())
    assert firsts["y0"] == aged, "re-indexing from another root moved the first write forward"
    assert firsts["y1"] > aged, "an ordinal the old rows lacked took the file's first write"


def test_scopes_filter_like_the_postgres_predicate(store: LiteStore) -> None:
    rows = [
        Chunk(id="r1", source="/m/top.md", text="t", metadata={"file": "top.md", "type": "Decision"}),
        Chunk(id="r2", source="/m/ops/run.md", text="t", metadata={"file": "ops/run.md", "type": "decision"}),
        Chunk(id="r3", source="/m/ops/deep/x.md", text="t", metadata={"file": "ops/deep/x.md"}),
        Chunk(id="r4", source="/m/opsx/y.md", text="t", metadata={"file": "opsx/y.md", "facet": "decision"}),
    ]
    store.upsert(rows, [_vec(1, 0)] * 4)

    def ids(scope: Scope) -> set[str]:
        return {h.chunk.id for h in store.query_dense(_vec(1, 0), k=10, scope=scope)}

    assert ids(Scope(folder="ops")) == {"r2", "r3"}, "a folder matched a sibling with the same prefix"
    assert ids(Scope(folder="/")) == {"r1"}
    assert ids(Scope(facet="DECISION")) == {"r1", "r2"}, "the facet arm did not read FACET_METADATA_KEY"
    assert ids(Scope(source_prefixes=("ops",))) == {"r2", "r3"}
    assert ids(Scope(source_prefixes=())) == set()


def test_one_file_holds_one_tenant_and_one_width(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    LiteStore(path, dim=DIM, tenant="memory").close()
    with pytest.raises(LiteStoreError, match="tenant"):
        LiteStore(path, dim=DIM, tenant="other")
    with pytest.raises(LiteStoreError, match="dim"):
        LiteStore(path, dim=DIM + 1, tenant="memory")
    reopened = LiteStore(path, dim=DIM, tenant="memory")
    with pytest.raises(LiteStoreError, match="wide"):
        reopened.replace_sources(["/m/a.md"], [_chunk("a1", "x")], [[1.0, 0.0]])


class HashEmbedder:
    """Deterministic bag-of-words vectors: same words, same direction; no model, no network."""

    dim = DIM
    name = "test-hash"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * DIM
            for word in text.lower().split():
                vec[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1.0
            out.append(vec if any(vec) else [1.0] + [0.0] * (DIM - 1))
        return out


def test_the_real_indexer_runs_on_a_lite_store(store: LiteStore, tmp_path: Path) -> None:
    from recall.index import Indexer

    root = tmp_path / "memos"
    root.mkdir()
    (root / "port.md").write_text("# Port\n\nThe API listens on port 9090.\n", encoding="utf-8")
    (root / "region.md").write_text("# Region\n\nThe service runs in eu-west.\n", encoding="utf-8")
    indexer = Indexer(store, HashEmbedder(), allow_prune=True, env={})
    first = indexer.index_path(root)
    assert first.files == 2 and store.count() >= 2
    again = indexer.index_path(root)
    assert again.files == 0 and again.skipped == 2, "an unchanged file was re-indexed"
    (root / "region.md").unlink()
    pruned = indexer.index_path(root)
    assert pruned.deleted == 1
    assert {h.chunk.metadata.get("file") for h in store.query_dense(HashEmbedder().embed(["port"])[0], k=10)} == {"port.md"}


# ---------------------------------------------------------------------- audit fixes, 2026-10-07


def _raw(path: Path, sql: str) -> None:
    """Run DDL through a second connection, as another process would."""
    conn = sqlite3.connect(path)
    try:
        conn.executescript(sql)
    finally:
        conn.close()


def test_a_failed_delete_leaves_cache_and_file_agreeing(store: LiteStore) -> None:
    store.replace_sources(["/m/a.md"], [_chunk("a1", "alpha")], [_vec(1, 0)])
    assert [h.chunk.id for h in store.query_dense(_vec(1, 0), k=5)] == ["a1"]
    # Another process with the corpus already cached: only the version tells it to reload.
    other = LiteStore(store.path, dim=DIM)
    assert [h.chunk.id for h in other.query_dense(_vec(1, 0), k=5)] == ["a1"]
    _raw(store.path, "CREATE TRIGGER fail_bump BEFORE UPDATE ON meta BEGIN SELECT RAISE(ROLLBACK, 'bump refused'); END;")
    with pytest.raises(sqlite3.Error, match="bump refused"):
        store.delete_sources(["/m/a.md"])
    cached = [h.chunk.id for h in store.query_dense(_vec(1, 0), k=5)]
    on_disk = [h.chunk.id for h in LiteStore(store.path, dim=DIM).query_dense(_vec(1, 0), k=5)]
    assert cached == on_disk, "the delete committed without moving the corpus version"
    assert [h.chunk.id for h in other.query_dense(_vec(1, 0), k=5)] == on_disk, (
        "the delete committed without moving the corpus version, so another store still serves it"
    )


def test_a_rollback_sqlite_already_made_surfaces_the_real_error(store: LiteStore) -> None:
    _raw(store.path, "CREATE TRIGGER fail_insert BEFORE INSERT ON chunks BEGIN SELECT RAISE(ROLLBACK, 'insert refused'); END;")
    with pytest.raises(sqlite3.Error) as caught:
        store.upsert([_chunk("a1", "alpha")], [_vec(1, 0)])
    assert "insert refused" in str(caught.value), "the rollback masked the real error"
    _raw(store.path, "DROP TRIGGER fail_insert;")
    assert store.upsert([_chunk("a1", "alpha")], [_vec(1, 0)]) == 1


def test_source_prefixes_match_as_the_postgres_regex_does(store: LiteStore) -> None:
    rows = [
        Chunk(id="n1", source="/m/n1", text="t", metadata={"file": "ops\n"}),
        Chunk(id="n2", source="/m/n2", text="t", metadata={"file": "ops/a\nb"}),
    ]
    store.upsert(rows, [_vec(1, 0)] * 2)
    hits = {h.chunk.id for h in store.query_dense(_vec(1, 0), k=5, scope=Scope(source_prefixes=("ops",)))}
    assert hits == {"n2"}, "a newline changed what an authorization prefix admits"


def test_matches_knows_every_scope_field(store: LiteStore) -> None:
    assert {f.name for f in dataclasses.fields(Scope)} == {
        "source",
        "folder",
        "facet",
        "source_prefixes",
        "security_policy_digest",
    }, "Scope gained a field that recall.lite.store._matches does not evaluate"
    rows = [
        Chunk(id="d1", source="/m/d1.md", text="t", metadata={"file": "d1.md", "security_policy_digest": "p1"}),
        Chunk(id="d2", source="/m/d2.md", text="t", metadata={"file": "d2.md", "security_policy_digest": "p2"}),
    ]
    store.upsert(rows, [_vec(1, 0)] * 2)
    hits = {h.chunk.id for h in store.query_dense(_vec(1, 0), k=5, scope=Scope(security_policy_digest="p1"))}
    assert hits == {"d1"}


def test_a_reused_rowid_never_aliases_a_deleted_chunk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "memory.db"
    writer, reader = LiteStore(path, dim=DIM), LiteStore(path, dim=DIM)
    writer.replace_sources(["/m/a.md"], [_chunk("c1", "alpha", source="/m/a.md")], [_vec(1, 0)])
    writer.replace_sources(["/m/c.md"], [_chunk("c2", "charlie", source="/m/c.md")], [_vec(0, 1)])
    stale = reader._load()
    writer.delete_sources(["/m/c.md"])
    writer.replace_sources(["/m/d.md"], [_chunk("c3", "delta", source="/m/d.md")], [_vec(0, 1)])
    # The write lands between the reader's matrix read and its keyword read.
    monkeypatch.setattr(reader, "_load", lambda: stale)
    hits = reader.query_sparse("delta", k=5)
    assert all("delta" in h.chunk.text for h in hits), "a reused rowid resolved to a deleted chunk"


def test_nan_and_infinite_embeddings_are_refused(store: LiteStore) -> None:
    for bad in (float("nan"), float("inf")):
        with pytest.raises(LiteStoreError, match="NaN or infinite"):
            store.upsert([_chunk("a1", "alpha")], [_vec(bad)])
    assert store.count() == 0


def test_two_first_opens_cannot_both_claim_the_file(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    # Another process claims the file between this open's read of `meta` and its own insert.
    _raw(
        path,
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TRIGGER other_open BEFORE INSERT ON meta WHEN NEW.key = 'schema_version' BEGIN "
        "INSERT OR IGNORE INTO meta VALUES ('tenant', 'first'); "
        f"INSERT OR IGNORE INTO meta VALUES ('dim', '{DIM}'); END;",
    )
    with pytest.raises(LiteStoreError, match="tenant"):
        LiteStore(path, dim=DIM, tenant="second")


def test_the_project_file_delete_uses_its_index(store: LiteStore) -> None:
    from recall.lite.store import _DELETE_PROJECT_FILES

    plan = store._conn.execute("EXPLAIN QUERY PLAN " + _DELETE_PROJECT_FILES, ("acme", '["note.md"]')).fetchall()
    assert any("chunks_project_file" in str(row[-1]) for row in plan), f"every indexer flush scans the table: {plan}"


@pytest.mark.parametrize("made", ["now", "before-the-index"])
def test_the_names_recorded_for_a_memo_are_found_through_an_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, made: str
) -> None:
    """An erasure under a policy reads them for each memo, so a scan of every removal record is paid as often
    (CCA PERF-001 of run 20261226T164559Z, `red_proofs.toml#lite-recorded-names-found-by-a-scan`)."""
    path = tmp_path / "memory.db"
    if made == "before-the-index":
        LiteStore(path, dim=DIM).close()
        _raw(path, "DROP INDEX IF EXISTS audit_events_source;")
    store = LiteStore(path, dim=DIM)
    asked: list[tuple[str, Any]] = []
    monkeypatch.setattr(store, "_metadata_values", lambda sql, params=(): asked.append((sql, params)) or [])

    store.names_once_recorded(["/m/a.md"])

    [(sql, params)] = asked
    plan = [str(row[-1]) for row in store._conn.execute(f"EXPLAIN QUERY PLAN {sql}", params)]
    assert any("audit_events_source (source_uri=? AND event_type=?)" in step for step in plan), plan


def test_k_must_be_positive(store: LiteStore) -> None:
    store.upsert([_chunk("a1", "alpha")], [_vec(1, 0)])
    with pytest.raises(ValueError, match="k must be a positive int"):
        store.query_dense(_vec(1, 0), k=0)
    with pytest.raises(ValueError, match="k must be a positive int"):
        store.query_sparse("alpha", k=0)


def test_a_table_other_than_chunks_is_refused(tmp_path: Path) -> None:
    with pytest.raises(LiteStoreError, match="one table"):
        LiteStore(tmp_path / "memory.db", dim=DIM, table="shadow_chunks")


def test_copied_helpers_match_the_postgres_store() -> None:
    from recall import store as pg
    from recall.lite import store as lite
    from recall.lite import store_query as lite_query

    assert lite_query._NUMERIC_TOKEN.pattern == pg._NUMERIC_TOKEN_RE.pattern
    for text in ["5", "5,5% of 12 and 5", "v1.2 -3 +4.0 3.50", "", "no numbers"]:
        assert lite_query._numeric_terms(text) == pg._numeric_query_terms(text), text
    batches = [
        [],
        [_chunk("a", "t", project="p"), _chunk("b", "t", source="/m/b.md", project="p")],
        [_chunk("a", "t", project="p"), _chunk("b", "t", project="q")],
        [_chunk("a", "t")],
        [_chunk("a", "t", project="p", file=""), _chunk("b", "t", project="p")],
    ]
    for batch in batches:
        assert lite._chunk_identity(batch) == pg._chunk_identity(batch), batch


def test_reads_come_back_in_postgres_order_without_the_matrix(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    writer = LiteStore(path, dim=DIM)
    writer.upsert([_chunk("b1", "beta", source="/m/s.md"), _chunk("a1", "alpha", source="/m/s.md")], [_vec(1, 0)] * 2)
    time.sleep(0.02)
    writer.upsert([_chunk("b1", "beta again", source="/m/s.md")], [_vec(1, 0)])
    assert [c.id for c in writer.chunks_for_source("/m/s.md")] == ["a1", "b1"], "not in ingestion order"
    reader = LiteStore(path, dim=DIM)
    assert [c.id for c in reader.iter_chunks(batch_size=1)] == ["a1", "b1"], "not in id order"
    assert reader._matrix is None, "iterating text built the whole embedding matrix"


class _CommitFailsOnce:
    """The store's connection, except that its next COMMIT fails, as a busy or full disk makes it."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.failed = False

    def __getattr__(self, name: str) -> object:
        return getattr(self._conn, name)

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        if sql == "COMMIT" and not self.failed:
            self.failed = True
            raise sqlite3.OperationalError("database is locked")
        return self._conn.execute(sql, *args)


def test_a_failed_commit_does_not_leave_the_write_lock_held(store: LiteStore) -> None:
    real = store._conn
    store._conn = _CommitFailsOnce(real)  # type: ignore[assignment]
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        store.upsert([_chunk("a1", "alpha")], [_vec(1, 0)])
    store._conn = real
    assert not real.in_transaction, "the failed commit left the transaction open"
    assert LiteStore(store.path, dim=DIM).upsert([_chunk("b1", "beta")], [_vec(1, 0)]) == 1
    assert store.upsert([_chunk("a1", "alpha")], [_vec(1, 0)]) == 1


def test_iterating_sees_one_snapshot_and_every_id(store: LiteStore) -> None:
    store.upsert([_chunk("", "empty id"), _chunk("a1", "alpha"), _chunk("b1", "beta")], [_vec(1, 0)] * 3)
    stream = store.iter_chunks(batch_size=1)
    first = next(stream)
    store.delete_sources(["/m/a.md"])
    store.upsert([_chunk("c1", "charlie", source="/m/c.md")], [_vec(1, 0)])
    assert [first.id, *(c.id for c in stream)] == ["", "a1", "b1"], "the iteration mixed two corpus states"
    with pytest.raises(ValueError, match="batch_size"):
        next(store.iter_chunks(batch_size=0))


def _ts_rank(occurrences: int, query_terms: int = 1) -> float:
    """PostgreSQL's ts_rank for one matched lexeme at weight D with no normalisation."""
    return 0.1 * sum(1.0 / (n * n) for n in range(1, occurrences + 1)) / 1.64493406685 / query_terms


def test_keyword_scores_are_postgres_ts_rank(store: LiteStore) -> None:
    """S24: the keyword score is ts_rank's value, so repeats add with diminishing returns."""
    store.replace_sources(
        ["/m/a.md"],
        [_chunk("t1", "valve"), _chunk("t2", "valve valve"), _chunk("t3", "valve valve valve")],
        [_vec(1, 0)] * 3,
    )
    hits = store.query_sparse("valve", k=5)
    assert [h.chunk.id for h in hits] == ["t3", "t2", "t1"]
    assert hits[1].score == pytest.approx(_ts_rank(2), rel=1e-6), "the keyword score is not ts_rank"


def test_keyword_rank_has_no_length_penalty(store: LiteStore) -> None:
    """S25: like ts_rank with no normalisation, a long chunk ties a short one on the same counts.

    BM25 would rank the short chunk first; equal ranks fall back to chunk id here.
    """
    long_text = "valve " + " ".join(f"filler{i}" for i in range(200))
    store.replace_sources(["/m/a.md"], [_chunk("a-long", long_text), _chunk("b-short", "valve")], [_vec(1, 0)] * 2)
    hits = store.query_sparse("valve", k=5)
    assert [h.chunk.id for h in hits] == ["a-long", "b-short"], "a longer chunk was penalised for its length"
    assert hits[0].score == pytest.approx(hits[1].score)


def test_two_matched_words_beat_one_word_repeated(store: LiteStore) -> None:
    """S26: ts_rank sums over matched terms, and a repeat is worth less than a second term."""
    store.replace_sources(
        ["/m/a.md"], [_chunk("r1", "valve valve valve"), _chunk("r2", "valve gasket")], [_vec(1, 0)] * 2
    )
    hits = store.query_sparse("valve gasket", k=5)
    assert [h.chunk.id for h in hits] == ["r2", "r1"], "one repeated word outranked two matched words"
    assert hits[0].score == pytest.approx(_ts_rank(1, 2) * 2, rel=1e-6)


def test_a_numeric_match_adds_the_postgres_boost(store: LiteStore) -> None:
    """S27: the 0.25 the Postgres store adds when a query number is in `numeric_values`."""
    store.replace_sources(
        ["/m/a.md"], [_chunk("n1", "port 9090", numeric_values=["9090"]), _chunk("n2", "port port")], [_vec(1, 0)] * 2
    )
    hits = store.query_sparse("port 9090", k=5)
    assert [h.chunk.id for h in hits] == ["n1", "n2"]
    assert hits[0].score == pytest.approx(_ts_rank(1, 2) * 2 + 0.25, rel=1e-6)


def test_dense_top_k_matches_a_full_sort_including_ties(store: LiteStore) -> None:
    """S28: the numpy selection returns exactly what sorting every row would, ties by chunk id."""
    chunks = [_chunk(f"c{i:03d}", f"text {i}") for i in range(120)]
    vectors = [_vec(1, 0) if i % 3 == 0 else _vec(0, 1, i / 200) for i in range(120)]
    store.replace_sources(["/m/a.md"], chunks, vectors)
    tied_best = sorted(c.id for i, c in enumerate(chunks) if i % 3 == 0)
    assert [h.chunk.id for h in store.query_dense(_vec(1, 0), k=5)] == tied_best[:5], "ties straddling the cut were not ordered by id"


def test_newest_indexed_at_follows_every_write(store: LiteStore) -> None:
    """S29: the newest write time, read from the cached rows, moves with each write."""
    assert store.newest_indexed_at() is None
    store.replace_sources(["/m/a.md"], [_chunk("a1", "v1")], [_vec(1, 0)])
    first = store.newest_indexed_at()
    time.sleep(0.01)
    store.replace_sources(["/m/b.md"], [_chunk("b1", "v1", source="/m/b.md")], [_vec(0, 1)])
    second = store.newest_indexed_at()
    assert first is not None and second is not None and second > first, "the newest write time did not move with a write"
    assert second == max(h.indexed_at for h in store.query_dense(_vec(1, 1), k=5) if h.indexed_at is not None)


def test_a_scoped_keyword_search_filters_like_a_scoped_dense_one(store: LiteStore) -> None:
    """S30: skipping the scope check for an empty scope must not skip it for a real one."""
    store.upsert(
        [
            Chunk(id="k1", source="/m/ops/run.md", text="rotate the cache key", metadata={"file": "ops/run.md"}),
            Chunk(id="k2", source="/m/top.md", text="rotate the cache key", metadata={"file": "top.md"}),
        ],
        [_vec(1, 0), _vec(1, 0)],
    )
    assert {h.chunk.id for h in store.query_sparse("cache key", k=5)} == {"k1", "k2"}
    assert [h.chunk.id for h in store.query_sparse("cache key", k=5, scope=Scope(folder="ops"))] == ["k1"], (
        "a scoped keyword search returned a row outside its scope"
    )


def test_a_scoped_search_filters_once_per_corpus_version(store: LiteStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """S31: the allowed rows of a scope are computed once per corpus version, and a write drops them."""
    from recall.lite import store_query

    store.upsert(
        [_chunk(f"r{i}", f"memo {i}", source=f"/m/ops/r{i}.md", file=f"ops/r{i}.md") for i in range(5)]
        + [_chunk("x", "elsewhere", source="/m/x.md", file="x.md")],
        [_vec(1, 0)] * 5 + [_vec(1, 0)],
    )
    scope = Scope(source_prefixes=("ops",), security_policy_digest=None)
    real, calls = store_query._matches, []

    def counting(scope_: Scope, row: Any) -> bool:
        calls.append(row.id)
        return real(scope_, row)

    monkeypatch.setattr(store_query, "_matches", counting)
    first = {h.chunk.id for h in store.query_dense(_vec(1, 0), k=10, scope=scope)}
    assert first == {f"r{i}" for i in range(5)}
    calls.clear()
    assert {h.chunk.id for h in store.query_dense(_vec(1, 0), k=10, scope=scope)} == first
    assert not calls, "a repeated scoped search filtered the corpus again"
    store.upsert([_chunk("r9", "new", source="/m/ops/r9.md", file="ops/r9.md")], [_vec(0, 1)])
    hits = {h.chunk.id for h in store.query_dense(_vec(0, 1), k=10, scope=scope)}
    assert "r9" in hits, "a scoped search did not see the row a write added"
    assert "x" not in hits


def test_a_prefix_scope_builds_each_pattern_once(store: LiteStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """S32: a prefix pattern is built per prefix, not per row and prefix."""
    from recall.lite import store_query

    store.upsert(
        [_chunk(f"r{i}", f"memo {i}", source=f"/m/ops/r{i}.md", file=f"ops/r{i}.md") for i in range(20)],
        [_vec(1, 0)] * 20,
    )
    built: list[str] = []
    real = store_query._source_prefix_regex_pattern

    def counting(prefix: str) -> str:
        built.append(prefix)
        return real(prefix)

    monkeypatch.setattr(store_query, "_source_prefix_regex_pattern", counting)
    # Prefixes no other test uses, so a process-wide cache of patterns cannot hide the count.
    prefixes = ("zz-s32-a", "zz-s32-b", "ops")
    assert len(store.query_dense(_vec(1, 0), k=30, scope=Scope(source_prefixes=prefixes))) == 20
    assert len(built) <= len(prefixes), f"the prefix pattern was built once per row: {len(built)} builds"
