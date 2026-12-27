"""What is worked out FROM memories leaves a hidden one out too (`recall.hidden_sources`).

`tests/test_hidden_sources.py` covers the reads of the stores. These are the answers built on top of
them, each of which could name a memory a user asked to forget: the kept graph and its caches, the
rescue's pick, the name of what replaced a memory, the facts it stated, and the hooks' own search.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from recall.application.graph_projection import _store_graph
from recall.application.provenance import current_facts_memory
from recall.application.semantic_graph_cache import _cached_semantic_graph
from recall.authored_projection import project_dependency_state
from recall.atomic_rescue import clear_atomic_rescue_artifact_cache
from recall.atomic_rescue_ranking import AtomicRescueSelectionError
from recall.hidden_sources import including_hidden
from recall.lite import LiteStore
from recall.lite.atomic import ensure_rescue_artifact
from recall.lite.graph import load_graph
from recall.lite.refresh import refresh
from recall.memory_inspection import ambiguous_references, resolve_served_reference
from recall.records import RECORD_KEY, WITHHELD, lookup_records
from recall.trust import _WITHHELD, trusted_search
from recall.trust_policy import TrustPolicy
from recall.types import Chunk
from recall_hooks.legacy_search import _search_connection
from recall_rules.forget_requests import CLOSED_SUFFIX, FORGET_REQUEST_CLOSED_EVENT, FORGET_REQUEST_EVENT
from tests import test_absent_memo_facts as facts
from tests import test_lite_atomic_rescue as rescue
from tests.conftest import TEST_DSN, requires_db
from tests.test_absent_memo_facts import manager as manager  # noqa: F401  # a fixture
from tests.test_lite_calibration import ContentWordEmbedder
from tests.test_lite_semantic_graph import _source
from tests.test_lite_semantic_graph import folder as folder  # noqa: F401  # a fixture
from tests.test_lite_semantic_graph import store as store  # noqa: F401  # a fixture

DEVELOPMENT = TrustPolicy.development()


def _hide(store: Any, *sources: str) -> Callable[[], None]:
    """Hide `sources` as an open request does; the returned call closes the request."""
    request_id = f"fr_{uuid.uuid4().hex}"
    scope = getattr(store, "record_scope", "")
    store.append_audit_event(FORGET_REQUEST_EVENT, {"hidden": list(sources), "scope": scope}, event_id=request_id)
    return lambda: store.append_audit_event(FORGET_REQUEST_CLOSED_EVENT, {}, event_id=request_id + CLOSED_SUFFIX)


def test_the_kept_graph_and_its_caches_leave_a_hidden_memory_out(
    store: LiteStore,  # noqa: F811  # the imported fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`red_proofs.toml#hidden-sources-kept-graph-names-them` and
    `red_proofs.toml#hidden-sources-graph-cache-outlives-a-request`."""

    kept = store.rebuild_semantic_graph()
    monkeypatch.setattr(store, "load_semantic_graph", lambda _generation: kept, raising=False)

    def graphs() -> list[str]:
        semantic = _cached_semantic_graph(store, store.lite_generation_id(), store.graph_readiness(), None)
        assert semantic is not None
        return [repr(semantic), repr(_store_graph(store, include_text=True))]

    # `alpha.md` links to `beta.md` and still says so; the heading is in the hidden memory alone.
    heading = "canonical_name='Beta'"
    assert all(heading in graph for graph in graphs())
    reopen = _hide(store, _source(store, "beta.md"))
    for graph in graphs():
        assert heading not in graph, "a graph holds the text of a hidden memory"
        assert "alpha.md" in graph and "gamma.md" in graph, "hiding one memory took others out of the graph"
    reopen()
    assert all(heading in graph for graph in graphs())


def test_the_rescue_never_picks_a_hidden_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`red_proofs.toml#hidden-sources-rescue-picks-them`."""
    clear_atomic_rescue_artifact_cache()
    env = rescue._env(tmp_path / "atomic")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    store, embedder = rescue._certified(tmp_path)
    assert ensure_rescue_artifact(store, embedder, env=env) is not None

    def served() -> list[str]:
        result = trusted_search(store, embedder, rescue.QUERY, k=8, candidate_k=20, env=env)
        return [Path(hit.chunk.source).name for hit in result.hits]

    assert served()[5] == "ops-log.md"
    _hide(store, _source(store, "ops-log.md"))
    try:
        shown = served()
    except AtomicRescueSelectionError:
        shown = []  # it picked the hidden memory and could not read it
    assert "ops-log.md" not in shown and len(shown) == 8


def test_a_memory_replaced_by_a_hidden_one_does_not_name_it(store: LiteStore) -> None:  # noqa: F811  # the imported fixture
    """The replaced memory stays replaced. `red_proofs.toml#hidden-sources-successor-is-named`."""

    def verdict() -> Any:
        result = trusted_search(store, ContentWordEmbedder(), "gamma plan retired", k=5, policy=DEVELOPMENT)
        return next(hit.validity for hit in result.hits if hit.chunk.source.endswith("gamma.md"))

    assert "beta.md" in str(verdict().superseded_by)
    _hide(store, _source(store, "beta.md"))
    assert verdict().superseded_by == _WITHHELD


def test_a_record_replaced_by_a_hidden_one_does_not_name_it(tmp_path: Path) -> None:
    """`red_proofs.toml#hidden-sources-record-successor-is-named`."""
    chunks = [
        Chunk("old", "old.md", "old", {"file": "old.md", "ord": 0, RECORD_KEY: {"id": "r-old"}}),
        Chunk("new", "new.md", "new", {"file": "new.md", "ord": 0, "supersedes": "old.md", RECORD_KEY: {"id": "r-new"}}),
    ]
    with LiteStore(tmp_path / "memory.db", dim=2) as store:
        store.upsert(chunks, [[1.0, 0.0], [0.0, 1.0]])

        def records() -> dict[str, object]:
            return {item["id"]: item["superseded_by"] for item in lookup_records(store, all_records=True)["records"]}

        assert records() == {"r-old": "new.md", "r-new": None}
        _hide(store, "new.md")
        assert records() == {"r-old": WITHHELD}


def test_a_fact_only_a_hidden_memory_states_is_not_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`red_proofs.toml#hidden-sources-lite-presence-counts-them`."""
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    facts._write_memos(tmp_path / "memory", 4)
    with LiteStore(tmp_path / ".recall" / "memory.db", dim=facts.DIM) as store:
        facts._refresh(store, tmp_path / "memory")
        facts._apply(store, facts.DOOR, "memo-001.md", "r1")

        def listed() -> list[object]:
            return [item["fact"]["object"] for item in current_facts_memory(store, as_of=facts.NOW)["facts"]]

        assert listed() == ["4512"]
        reopen = _hide(store, _source(store, "memo-001.md"))
        assert listed() == []
        reopen()
        assert listed() == ["4512"]


def test_a_rebuild_while_a_request_waits_keeps_the_hidden_memory(store: LiteStore, folder: Path) -> None:  # noqa: F811  # the imported fixtures
    """A dismissal has to bring the memory back whole, so a refresh must not drop what it hides.
    `red_proofs.toml#hidden-sources-refresh-drops-them`."""
    beta = _source(store, "beta.md")
    reopen = _hide(store, beta)
    (folder / "delta.md").write_bytes(b"# Delta\n\nThe delta plan builds on [the beta plan](beta.md).\n")
    refresh(store, [folder], ContentWordEmbedder(), force=True)  # type: ignore[arg-type]  # a test embedder
    with including_hidden():
        assert beta in {chunk.source for chunk in store.iter_chunks()}
    assert beta not in {chunk.source for chunk in store.iter_chunks()}
    reopen()
    kept = repr(load_graph(store._conn, store.tenant))
    assert "beta.md" in kept and "delta.md" in kept


def test_an_approval_while_a_request_waits_keeps_the_hidden_memory(store: LiteStore) -> None:  # noqa: F811  # the imported fixture
    """`LiteStore.approve_supersession` rebuilds the graph inside its own write.
    `red_proofs.toml#hidden-sources-approval-drops-them`."""
    _hide(store, _source(store, "beta.md"))
    with store._write():
        store._bump()
        store._rebuild_semantic_graph_in_write(store.corpus_fingerprint())
    assert "beta.md" in repr(load_graph(store._conn, store.tenant))


@requires_db
@pytest.mark.parametrize("kind", ["generation", "legacy"])
def test_the_hooks_search_leaves_a_hidden_memory_out(request: pytest.FixtureRequest, kind: str) -> None:
    """`red_proofs.toml#hidden-sources-hook-shows-them`."""
    import psycopg

    from recall.generation_store import GenerationStore
    from tests.test_gc_retraction import _promote

    if kind == "generation":
        build = request.getfixturevalue("manager")
        _promote(build, {"gone.md": b"quokka lantern gone", "kept.md": b"quokka lantern kept"}, "v1")
        store: Any = GenerationStore(TEST_DSN, 64, tenant=build.tenant_id)
        table = "chunks"
    else:
        store = request.getfixturevalue("make_store")(2)
        store.upsert(
            [Chunk(name, name, f"quokka lantern {name}", {"file": name, "ord": 0}) for name in ("gone.md", "kept.md")],
            [[1.0, 0.0], [0.0, 1.0]],
        )
        table = store.table

    def found() -> list[str]:
        with psycopg.connect(TEST_DSN) as connection:
            return sorted(Path(row[0]).name for row in _search_connection(
                connection, "quokka | lantern", {"tenant": store.tenant, "table": table}, {"k": 5}
            ))

    assert found() == ["gone.md", "kept.md"]
    reopen = _hide(store, next(chunk.source for chunk in store.iter_chunks() if "gone" in chunk.text))
    assert found() == ["kept.md"]
    reopen()
    assert found() == ["gone.md", "kept.md"]


def test_the_date_of_a_request_is_kept(store: LiteStore) -> None:  # noqa: F811  # the imported fixture
    """A person deciding a request sees when it was made."""
    _hide(store, _source(store, "beta.md"))
    ((_id, created, _payload, closed),) = store.forget_request_rows()
    assert datetime.fromisoformat(created).tzinfo is not None and closed is None


def test_hiding_a_dependency_leaves_the_dependency_state_whole(tmp_path: Path) -> None:
    """A generation compares it with the edges it stored, and refuses every search when they differ.
    `red_proofs.toml#hidden-sources-break-the-dependency-state`."""
    chunks = [
        Chunk("base", "base.md", "base", {"file": "base.md", "ord": 0}),
        Chunk("on", "on.md", "on", {"file": "on.md", "ord": 0, "recall_graph": {"schema_version": 1, "depends_on": ["base.md"]}}),
    ]
    with LiteStore(tmp_path / "memory.db", dim=2) as store:
        store.upsert(chunks, [[1.0, 0.0], [0.0, 1.0]])
        whole = project_dependency_state(store)
        assert whole.edges
        _hide(store, "base.md")
        held = project_dependency_state(store)
        assert (held.edges, held.diagnostics) == (whole.edges, whole.diagnostics)


def test_the_graph_keeps_a_replaced_memory_replaced(store: LiteStore) -> None:  # noqa: F811  # the imported fixture
    """`red_proofs.toml#hidden-sources-graph-forgets-the-replacement`."""

    def replaced_by() -> list[str]:
        edges = _store_graph(store, include_text=True).authored_edges
        return [Path(e.to_file).name for e in edges if e.kind == "authored_supersedes" and Path(e.from_file).name == "gamma.md"]

    assert replaced_by() == ["beta.md"]
    _hide(store, _source(store, "beta.md"))
    assert replaced_by() == [WITHHELD]


def test_a_reference_does_not_resolve_to_a_hidden_memory(store: LiteStore) -> None:  # noqa: F811  # the imported fixture
    """`red_proofs.toml#hidden-sources-reference-names-them`."""
    assert resolve_served_reference(store, "beta").status == "resolved"
    _hide(store, _source(store, "beta.md"))
    answer = resolve_served_reference(store, "beta")
    assert (answer.status, answer.candidates, answer.write) == ("dangling", [], None)
    assert "beta.md" not in answer.message


def _two_roots(path: Path) -> LiteStore:
    """Two memos of the file `a.md` under two roots, and one that replaces the second."""
    held = LiteStore(path, dim=2)
    held.upsert(
        [
            Chunk("one", "r1/a.md", "one", {"file": "a.md", "ord": 0}),
            Chunk("two", "r2/a.md", "two", {"file": "a.md", "ord": 0}),
            Chunk("new", "r2/new.md", "new", {"file": "new.md", "ord": 0, "supersedes": "a.md"}),
        ],
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )
    return held


def test_the_graph_keeps_an_edge_when_its_target_s_namesake_is_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`red_proofs.toml#hidden-sources-graph-loses-a-renamed-node`."""
    with _two_roots(tmp_path / "memory.db") as held:
        whole = {"r2/a.md": [("new.md", None)]}
        monkeypatch.setattr(held, "supersession_all", lambda: ({}, frozenset(), whole))
        _hide(held, "r1/a.md")
        edges = [e for e in _store_graph(held, include_text=True).authored_edges if e.kind == "authored_supersedes"]
        assert [(e.from_file, e.to_file) for e in edges] == [("a.md", "new.md")]


def test_no_write_advice_that_search_would_not_follow(tmp_path: Path) -> None:
    """`red_proofs.toml#hidden-sources-wrong-write-advice`."""
    with LiteStore(tmp_path / "memory.db", dim=2) as held:
        names = ["beta.md", "sub/beta.md"]
        held.upsert([Chunk(n, n, n, {"file": n, "ord": 0}) for n in names], [[1.0, 0.0], [0.0, 1.0]])
        assert resolve_served_reference(held, "beta").status == "ambiguous"
        _hide(held, "sub/beta.md")
        answer = resolve_served_reference(held, "beta")
        assert (answer.status, [c.file for c in answer.candidates], answer.write) == ("resolved", ["beta.md"], None)
        assert "sub/beta.md" not in answer.message


def test_a_write_receipt_does_not_list_a_hidden_memory(tmp_path: Path) -> None:
    """`red_proofs.toml#hidden-sources-ambiguity-names-them`."""
    with LiteStore(tmp_path / "memory.db", dim=2) as held:
        rows = {"beta.md": {}, "sub/beta.md": {}, "new.md": {"supersedes": "beta"}}
        held.upsert(
            [Chunk(n, n, n, {"file": n, "ord": 0, **more}) for n, more in rows.items()], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        )
        assert [found.memo for found in ambiguous_references(held)] == ["new.md"]
        _hide(held, "new.md")
        assert ambiguous_references(held) == []
