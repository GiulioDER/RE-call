"""No read that returns content returns a memory an open forget request hides (`recall.hidden_sources`).

The guarantee is inherited: every read a store has must apply it, and a new one can forget to
without anything failing. So the reads are derived from the source, and one that is neither called
here nor exempted with a reason fails by name.

The PostgreSQL statements are checked on a recording connection, without a database; the lite reads
are run. `test_a_hidden_memory_leaves_and_returns` then drives all three stores for real.
"""

from __future__ import annotations

import ast
import inspect
import re
import sys
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest

from recall import generation_store as generation_store_mod
from recall.generation_store import GenerationStore
from recall.hidden_sources import including_hidden, only_hidden
from recall.lite import LiteStore
from recall.records import RECORD_KEY, _record_chunks
from recall.source_scope import Scope
from recall.store import PgVectorStore
from recall.types import Chunk
from recall_rules.forget_requests import CLOSED_SUFFIX, FORGET_REQUEST_CLOSED_EVENT, FORGET_REQUEST_EVENT
from tests.conftest import TEST_DSN, requires_db
from tests.test_absent_memo_facts import _corpus, manager  # noqa: F401  # `manager` is a fixture
from tests.test_forget_requests import refusal
from tests.test_generation_store_row_scope import CALLS as ROW_SCOPE_CALLS
from tests.test_generation_store_row_scope import _Connection, _Cursor

DIM = 4
VEC = [1.0, 0.0, 0.0, 0.0]
GONE = "gone.md"
KEPT = "kept.md"

Call = Callable[[Any], object]

#: Content reads of both PostgreSQL stores, called as a caller calls them.
SHARED_CALLS: dict[str, Call] = {
    name: ROW_SCOPE_CALLS[name]
    for name in (
        "_cosines_for", "_iter_chunks_with_times", "_query_dense_exact", "_scoped_chunk_rows", "chunk_metadata_by_ids",
        "chunks_by_ids", "holds_record_type", "iter_chunks", "scope_centroids", "scope_inventory",
        "scope_undeclared_count", "top_cosine",
    )
} | {
    "_query_dense": lambda s: s._query_dense(VEC, 5),
    "_query_sparse": lambda s: (s._query_sparse("alpha", 5), s._query_sparse("alpha", 5, vec=VEC)),
    "related_chunks": lambda s: _refused(lambda: s.related_chunks("c1", "source", 3)),
}
LEGACY_CALLS: dict[str, Call] = SHARED_CALLS | {
    "_query_learned_sparse": lambda s: s._query_learned_sparse({1: 1.0}, 5, "profile"),
    "chunk_by_id": lambda s: s.chunk_by_id("c1"),
    "chunks_for_source": lambda s: s.chunks_for_source(KEPT),
    "compiled_chunks_for_source_newest_first": lambda s: s.compiled_chunks_for_source_newest_first(KEPT, limit=2),
}
GENERATION_CALLS: dict[str, Call] = SHARED_CALLS | {
    "record_chunks": lambda s: s.record_chunks(),
    "scored_chunk_by_id": lambda s: s.scored_chunk_by_id("c1", 0.5),
    "scored_chunk_for_query": lambda s: s.scored_chunk_for_query("c1", VEC),
    "served_sources_for_identifiers": lambda s: s.served_sources_for_identifiers([KEPT]),
    "source_chunk_texts": lambda s: s.source_chunk_texts(KEPT),
    "unknown_terms": lambda s: s.unknown_terms(["alpha"]),
}
#: Reads of the lite store. Each must return the hidden memory before the request, and not after.
LITE_CALLS: dict[str, Call] = {
    "_chunks_by_ids": lambda s: s._chunks_by_ids(["gone", "kept"]),
    "_iter_chunks_with_times": lambda s: list(s._iter_chunks_with_times(10, include_text=True)),
    "_scope_rows": lambda s: list(s._scope_rows("folder")),
    "_scoped_chunk_statement": lambda s: list(s.iter_scoped_chunks(Scope(), sources=[GONE, KEPT])),
    "chunk_by_id": lambda s: s.chunk_by_id("gone"),
    "chunks_for_source": lambda s: s.chunks_for_source(GONE),
    "cosines_for": lambda s: s.cosines_for(["gone", "kept"], VEC),
    "iter_chunks": lambda s: list(s.iter_chunks()),
    "query_dense": lambda s: s.query_dense(VEC, 5),
    "query_sparse": lambda s: s.query_sparse("alpha", 5),
    "record_chunks": lambda s: s.record_chunks(),
    "related_chunks": lambda s: _refused(lambda: s.related_chunks("gone", "source", 3)),
    "scored_chunk_by_id": lambda s: s.scored_chunk_by_id("gone", 0.5),
    "scored_chunk_for_query": lambda s: s.scored_chunk_for_query("gone", VEC),
    "served_identifiers": lambda s: s.served_identifiers([GONE, KEPT]),
    "similar_sources_many": lambda s: s.similar_sources_many(("kept",), {GONE, KEPT}, 5),
    "top_cosine": lambda s: GONE if s.top_cosine(VEC) > 0.99 else "",
    "unknown_terms": lambda s: "" if s.unknown_terms(["zebra"]) else GONE,
}

BOOKKEEPING = "counts, hashes, times or ids of stored rows; what an index run and an erasure must see whole"
ERASURE = "resolves or deletes what an erasure must reach, hidden or not"
WRITE = "a write"
RELATION = "the supersession relation: a hidden memory that replaced another must not bring it back"
OPERATOR = "an operator's review of held declarations"
CATALOG = "table identity or maintenance; reads no row"
#: Methods that name the chunk table and return no memory's content to a reader, each with why.
PG_EXEMPT: dict[str, str] = {
    "__init__": CATALOG,
    "_dense_exact_fallback": "runs the statement its caller built",
    "_erasure_subject_rows": ERASURE,
    "_forgotten_memo_query": BOOKKEEPING,
    "_has_sparse_rows": BOOKKEEPING,
    "_legacy_rows_for_identifiers": ERASURE,
    "_newest_indexed_at": BOOKKEEPING,
    "_source_content_hashes": BOOKKEEPING,
    "_upsert_in": WRITE,
    "analyze": CATALOG,
    "analyze_if_stale": CATALOG,
    "approve_supersession": WRITE,
    "catalog_facts": CATALOG,
    "check_schema": CATALOG,
    "chunk_ids_for_sources": ERASURE,
    "count": BOOKKEEPING,
    "count_up_to": BOOKKEEPING,
    "delete_sources": ERASURE,
    "delete_tenant_data": ERASURE,
    "drop_table": CATALOG,
    "ensure_schema": CATALOG,
    "explicit_superseded_chunk_ids": RELATION,
    "held_supersessions": OPERATOR,
    "indexed_via_for": BOOKKEEPING,
    "migrate_schema": CATALOG,
    "present_chunk_ids": ERASURE,
    "project_file_hashes": BOOKKEEPING,
    "pruned_sources_for_erasure": ERASURE,
    "readiness_facts": BOOKKEEPING,
    "record_scope": CATALOG,
    "replace_sources": WRITE,
    "source_chunk_counts": BOOKKEEPING,
    "source_raw_hashes": BOOKKEEPING,
    "source_raw_hashes_for": BOOKKEEPING,
    "sources_for_identifiers": ERASURE,
    "sources_in_generation": BOOKKEEPING,
    "sources_present": BOOKKEEPING,
    "sparse_covered_sources": BOOKKEEPING,
    "sparse_row_count": BOOKKEEPING,
    "supersession_graph": RELATION,
    "supersession_standing": RELATION,
    "table": CATALOG,
    "texts_for_sources": ERASURE,
    "touch_files": WRITE,
    "upsert_sparse": WRITE,
}
LITE_EXEMPT: dict[str, str] = {
    name: PG_EXEMPT[name]
    for name in (
        "__init__", "_erasure_subject_rows", "approve_supersession", "chunk_ids_for_sources", "count", "count_up_to",
        "delete_sources", "held_supersessions", "indexed_via_for", "present_chunk_ids", "project_file_hashes",
        "replace_sources", "source_raw_hashes", "source_raw_hashes_for", "sources_for_identifiers", "sources_present",
        "supersession_graph", "supersession_standing", "texts_for_sources",
    )
} | {
    "_allowed": "computes the positions a dense query may use; checked through query_dense",
    "_calibration_state": BOOKKEEPING,
    "_check_batch": WRITE,
    "_insert": WRITE,
    "_load": "the matrix every query filters",
    "_rebuild_semantic_graph_in_write": "builds a kept artifact, whose reader filters",
    "calibration_snapshot": BOOKKEEPING,
    "corpus_fingerprint": BOOKKEEPING,
    "embedding_fingerprints": BOOKKEEPING,
    "erase_atomic_rescue": ERASURE,
    "erasing": ERASURE,
    "from_dsn": CATALOG,
    "iter_chunks_with_times": "checked through _iter_chunks_with_times",
    "iter_scoped_chunks_with_times": "checked through _scoped_chunk_statement",
    "newest_indexed_at": BOOKKEEPING,
    "rebuild_semantic_graph": "builds a kept artifact, whose reader filters",
    "save_calibration": WRITE,
    "scope_summary": "checked through _scope_rows",
    "scope_undeclared_count": "checked through _scope_rows",
    "source_content_hashes": BOOKKEEPING,
    "source_manifest": BOOKKEEPING,
    "source_raw_hash": BOOKKEEPING,
    "sources_pruned_as": ERASURE,
    "supersession_all": RELATION,
    "upsert": WRITE,
}


def _refused(call: Callable[[], object]) -> object:
    try:
        return call()
    except ValueError:
        return None


def _methods_touching(cls: type, pattern: str) -> set[str]:
    bodies: dict[str, str] = {}
    for klass in reversed(cls.__mro__):
        if not klass.__module__.startswith("recall"):
            continue
        tree = ast.parse(Path(inspect.getfile(sys.modules[klass.__module__])).read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == klass.__name__)
        bodies.update({
            n.name: ast.unparse(n)
            for n in node.body
            if isinstance(n, ast.FunctionDef) and "__mutmut_" not in n.name
        })
    return {name for name, body in bodies.items() if re.search(pattern, body)}


@pytest.mark.parametrize(
    ("cls", "pattern", "calls", "exempt"),
    [
        (PgVectorStore, r"self\._table", LEGACY_CALLS, PG_EXEMPT),
        (GenerationStore, r"self\._table|recall_chunks_v1|_migration_target", GENERATION_CALLS, PG_EXEMPT),
        (LiteStore, r"\bchunks\b|self\._load\(\)|chunks_vocab", LITE_CALLS, LITE_EXEMPT),
    ],
    ids=["legacy", "generation", "lite"],
)
def test_every_read_of_the_chunk_table_is_checked_or_exempt(
    cls: type, pattern: str, calls: dict[str, Call], exempt: dict[str, str]
) -> None:
    """`red_proofs.toml#hidden-sources-unlisted-read`."""
    touching = _methods_touching(cls, pattern)
    assert touching, "found no method that reads the chunk table; the source walk is vacuous"
    unaccounted = touching - set(calls) - set(exempt)
    assert not unaccounted, (
        f"{cls.__name__} reads chunks where nothing checks for hidden memories: {sorted(unaccounted)}. "
        "Leave hidden sources out through `_shown_rows` (or `_shown_sql`) and call it here, or exempt it with a reason."
    )


def _recording(cls: type[PgVectorStore], monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[tuple[str, Any]]]:
    log: list[tuple[str, Any]] = []
    monkeypatch.setattr(PgVectorStore, "_connect", lambda self: _Connection(log))
    store = cls("postgresql://u@localhost/db", DIM, tenant="t1")
    if cls is GenerationStore:
        monkeypatch.setattr(store, "_generation_id", lambda: "gen_1")
    monkeypatch.setattr(store, "_read_hidden_sources", lambda: frozenset({GONE}))
    monkeypatch.setattr(store, "_has_sparse_rows", lambda profile_id: True)
    # `unknown_terms` confirms a missing token with a second statement, only when the first finds one.
    monkeypatch.setattr(
        _Cursor, "fetchall", lambda self: [("alpha", 1)] if "AS lexeme" in self._log[-1][0] or "l.lexeme" in self._log[-1][0] else []
    )
    return store, log


@pytest.mark.parametrize(
    ("cls", "name"),
    [(PgVectorStore, name) for name in sorted(LEGACY_CALLS)] + [(GenerationStore, name) for name in sorted(GENERATION_CALLS)],
)
def test_a_postgres_read_leaves_hidden_sources_out(
    cls: type[PgVectorStore], name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`red_proofs.toml#hidden-sources-keyword-search-shows-them`."""
    monkeypatch.setenv(generation_store_mod.GENERATION_DENSE_SEARCH_ENV, "hnsw")
    store, log = _recording(cls, monkeypatch)
    calls = LEGACY_CALLS if cls is PgVectorStore else GENERATION_CALLS
    calls[name](store)
    table = store.table
    reads = [(sql, params) for sql, params in log if re.search(rf"(FROM|JOIN) {table}\b", sql)]
    assert reads, f"{name} sent no statement to {table}; the case checks nothing"
    for sql, params in reads:
        assert re.search(rf"{store._SOURCE_COL} <> ALL\(%(\(hidden_sources\))?s::text\[\]\)", sql), (
            f"{name} sent a statement that returns hidden memories: {sql}"
        )
        bound = params.values() if isinstance(params, dict) else params
        assert [GONE] in list(bound), f"{name} did not bind the hidden sources: {params}"


def test_the_records_lookup_of_the_legacy_table_leaves_hidden_sources_out(monkeypatch: pytest.MonkeyPatch) -> None:
    store, log = _recording(PgVectorStore, monkeypatch)
    _record_chunks(store)
    (sql, params) = log[-1]
    assert "source <> ALL(%s::text[])" in sql and [GONE] in list(params)


@pytest.mark.parametrize("cls", [PgVectorStore, GenerationStore])
def test_nothing_hidden_sends_the_statement_as_it_was(cls: type[PgVectorStore], monkeypatch: pytest.MonkeyPatch) -> None:
    store, log = _recording(cls, monkeypatch)
    monkeypatch.setattr(store, "_read_hidden_sources", lambda: frozenset())
    list(store.iter_chunks())
    assert "ALL(" not in log[-1][0]


def test_a_failed_lookup_is_raised_not_read_as_nothing_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    """`red_proofs.toml#hidden-sources-lookup-failure-read-as-none`."""
    store, _log = _recording(PgVectorStore, monkeypatch)
    monkeypatch.undo()

    def refused(op: object) -> object:
        raise psycopg.errors.InsufficientPrivilege("permission denied for table recall_audit_events")

    monkeypatch.setattr(store, "_with_retry", refused)
    assert refusal(store.hidden_sources).startswith("InsufficientPrivilege")


def _chunks() -> tuple[list[Chunk], list[list[float]]]:
    record = {RECORD_KEY: {"id": "r"}}
    return (
        [
            Chunk("gone", GONE, "alpha zebra", {"file": GONE, "ord": 0, **record}),
            Chunk("kept", KEPT, "alpha horse", {"file": KEPT, "ord": 0, **record}),
        ],
        [[1.0, 0.0, 0.0, 0.0], [0.8, 0.6, 0.0, 0.0]],
    )


def _open(store: Any, request_id: str) -> None:
    store.append_audit_event(
        FORGET_REQUEST_EVENT, {"hidden": [GONE], "scope": getattr(store, "record_scope", "")}, event_id=request_id
    )


def _close(store: Any, request_id: str) -> None:
    store.append_audit_event(FORGET_REQUEST_CLOSED_EVENT, {}, event_id=request_id + CLOSED_SUFFIX)


@pytest.fixture
def lite(tmp_path: Path) -> Iterator[LiteStore]:
    with LiteStore(tmp_path / "memory.db", dim=DIM) as store:
        store.upsert(*_chunks())
        yield store


@pytest.mark.parametrize("name", sorted(LITE_CALLS))
def test_a_lite_read_leaves_hidden_sources_out(lite: LiteStore, name: str) -> None:
    """`red_proofs.toml#hidden-sources-lite-scored-chunk-shows-them`."""
    call = LITE_CALLS[name]
    before = repr(call(lite))
    assert "gone" in before, f"{name} never returned the memory, so the case checks nothing"
    _open(lite, "freq_1")
    assert "gone" not in repr(call(lite)), f"{name} returned a hidden memory"
    with including_hidden():
        assert repr(call(lite)) == before
    _close(lite, "freq_1")
    assert repr(call(lite)) == before


def _promoted(build: Any) -> GenerationStore:
    """The active generation of `gone.md` and `kept.md`."""
    from tests.test_generations import _Embedder, _pipeline

    manifest, reader = _corpus(build.tenant_id, {GONE: b"alpha zebra", KEPT: b"alpha horse"}, "corpus-v1")
    generation = build.create(manifest, _pipeline("model-a"))
    build.build(generation.generation_id, reader, _Embedder(1), lambda text: [text])
    build.validate(generation.generation_id)
    build.promote(generation.generation_id, unsafe_development=True)
    return GenerationStore(TEST_DSN, 64, tenant=build.tenant_id)


@pytest.fixture(params=["lite", pytest.param("legacy", marks=requires_db), pytest.param("generation", marks=requires_db)])
def served(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Any]:
    """Each store holding `gone.md` and `kept.md`, both about "alpha"."""
    if request.param == "lite":
        yield request.getfixturevalue("lite")
    elif request.param == "legacy":
        store = request.getfixturevalue("make_store")(DIM)
        store.upsert(*_chunks())
        yield store
    else:
        with _promoted(request.getfixturevalue("manager")) as store:
            yield store


def test_a_hidden_memory_leaves_and_returns(served: Any) -> None:
    """On every store: an open request hides its memory from keyword search, dense search and a full
    read, `only_hidden` finds it alone, and closing the request brings it back.
    `red_proofs.toml#hidden-sources-closed-request-still-hides`."""

    def texts() -> list[list[str]]:
        dense = served.query_dense([1.0] + [0.0] * (served._dim - 1), 5)
        return [
            sorted(hit.chunk.text for hit in served.query_sparse("alpha", 5)),
            sorted(hit.chunk.text for hit in dense),
            sorted(chunk.text for chunk in served.iter_chunks()),
        ]

    both, kept, gone = ["alpha horse", "alpha zebra"], ["alpha horse"], ["alpha zebra"]
    assert texts() == [both] * 3
    hidden = next(chunk.source for chunk in served.iter_chunks() if "zebra" in chunk.text)
    request_id = f"freq_{uuid.uuid4().hex}"
    served.append_audit_event(
        FORGET_REQUEST_EVENT, {"hidden": [hidden], "scope": getattr(served, "record_scope", "")}, event_id=request_id
    )
    assert served.hidden_sources() == {hidden}
    assert texts() == [kept] * 3
    with only_hidden():
        assert texts() == [gone] * 3
    with including_hidden():
        assert texts() == [both] * 3
    _close(served, request_id)
    assert texts() == [both] * 3


def test_a_request_hides_nothing_in_another_table(make_store: Callable[[int], PgVectorStore]) -> None:
    """Two tables of one tenant are two corpora; `red_proofs.toml#hidden-sources-cross-a-table`."""
    first, second = make_store(DIM), make_store(DIM)
    for store in (first, second):
        store.upsert(*_chunks())
    _open(first, f"freq_{uuid.uuid4().hex}")
    assert first.hidden_sources() == {GONE}
    assert second.hidden_sources() == frozenset()


def test_one_snapshot_gives_one_answer(manager: Any) -> None:  # noqa: F811  # the imported fixture
    """A request opened during a search takes effect at the next one, never between two legs of it.
    `red_proofs.toml#hidden-sources-change-inside-a-snapshot`."""
    with _promoted(manager) as store:
        hidden = next(chunk.source for chunk in store.iter_chunks() if "zebra" in chunk.text)
        with store.snapshot():
            store.append_audit_event(
                FORGET_REQUEST_EVENT, {"hidden": [hidden], "scope": store.record_scope}, event_id="freq_mid"
            )
            assert len(list(store.iter_chunks())) == 2
        assert len(list(store.iter_chunks())) == 1
