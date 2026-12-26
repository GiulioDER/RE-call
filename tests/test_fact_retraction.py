"""Forgetting a memo retracts the facts it was the only evidence for (lite store, no database).

`recall_forget` deleted a source's chunks and left the fact ledger alone, so a fact applied with
`recall_apply_fact` from a memo stayed in `recall_current_facts` after the memo was forgotten: "forget
my door code" was not honoured. `forget_memory` now appends a `retracted` event for each live
assertion of a fact whose every evidence card names a source that is gone, and both projections
(`project_current`, `project_candidates`) skip a retracted assertion.

Invariants and the failure each one catches:
- R1 a fact whose only memo is forgotten is no longer current.
- R2 a fact with evidence in a memo that survives stays current; it goes when its last memo does,
  including when the earlier memo was forgotten by an earlier call.
- R3 a fact learned again from a new memo after forgetting is a new application and is listed.
- R4 a retracted fact no longer blocks a different value of the same predicate.
- R5 forgetting the memo that superseded a fact does not bring the superseded fact back.
- R6 a forget re-run after its retraction failed completes the retraction, though the chunks are
  already gone.
- R7 a ledger table made before `retracted` existed accepts one, keeping its rows and its
  append-only triggers.

Red proof (2026-10-14), each against the chain end `3d7d42b27` (pre-fix) unless a mutation is named,
then restored and green; the node ids and failure lines are in each test's docstring.
"""

from __future__ import annotations

import inspect
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from recall import fact_retraction
from recall.application import provenance
from recall.chunk_records import PRUNE_SOURCE_CHUNKS, ChunkRecord
from recall.fact_retraction import served_sources
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger
from recall.memory_lifecycle import forget_memory
from recall.provenance_controller import (
    ControllerDecision,
    DecisionCode,
    FactApplicationRequest,
    ProvenanceController,
)
from recall.stated_facts import reconcile_stated_facts
from recall.types import AtomicFact, Chunk
from recall_mcp.provenance import apply_fact_memory, current_facts_memory
from recall_mcp.settings import Settings, activate_runtime_settings, reset_runtime_settings
from tests.fact_fixtures import COFFEE, NOW, TEA, evidence_card

DIM = 8
DOOR = AtomicFact(namespace="memory", subject="user", predicate="door_code", object="4512")


@pytest.fixture
def store(tmp_path: Path) -> LiteStore:
    return LiteStore(tmp_path / "memory.db", dim=DIM)


def remember(store: LiteStore, name: str) -> None:
    """Index one memo: stored under an absolute source, named by its root-relative file."""
    store.upsert(
        [Chunk(f"chunk-{name}", f"/notes/{name}", f"text of {name}", {"file": name})],
        [[1.0] + [0.0] * (DIM - 1)],
    )


def apply(
    store: LiteStore, fact: AtomicFact, name: str, request_id: str, links: tuple[str, ...] = ()
) -> ControllerDecision:
    """Apply `fact` with one card citing memo `name`, as `recall_apply_fact` does."""
    card = evidence_card(
        fact, tenant=store.tenant, generation="g1", chunk=f"chunk-{name}", source=name, links=links
    )
    cards = LiteEvidenceCardStore(store)
    cards.put((card,))
    return ProvenanceController(
        tenant_id=store.tenant, generation_id="g1", cards=cards, ledger=LiteFactLedger(store),
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="retraction-test",
    ).apply_fact(FactApplicationRequest(fact, (card.card_id,), request_id))


def current(store: LiteStore) -> list[object]:
    return [event.fact.object for event in LiteFactLedger(store).current(tenant_id=store.tenant, now=NOW) if event.fact]


def test_r1_forgetting_a_facts_only_memo_retracts_it(store: LiteStore) -> None:
    """Node tests/test_fact_retraction.py::test_r1_forgetting_a_facts_only_memo_retracts_it.

    Red against the pre-fix chain end: `forget_memory` never touches the ledger, so it fails on
    "the fact outlived its forgotten memo: ['4512']".
    """
    remember(store, "door.md")
    assert apply(store, DOOR, "door.md", "r1").code == DecisionCode.APPLIED
    assert current(store) == ["4512"]

    result = forget_memory(store, ["door.md"])

    assert result.sources_removed == ["door.md"]
    assert current(store) == [], f"the fact outlived its forgotten memo: {current(store)}"
    assert result.facts_retracted == 1
    retractions = [e for e in LiteFactLedger(store).events if e.event_type == "retracted"]
    assert [(e.decision_code, e.writer) for e in retractions] == [(DecisionCode.SOURCE_FORGOTTEN, "recall_forget")]


def test_r2_a_fact_stays_while_any_of_its_memos_survives(store: LiteStore) -> None:
    """Node tests/test_fact_retraction.py::test_r2_a_fact_stays_while_any_of_its_memos_survives.

    Red, mutation of `plan_retractions` (recall/fact_ledger.py): the surviving-evidence test
    removed (`all(gone(card) ...)` dropped, so a touched fact is retracted), fails on "a fact with
    a surviving memo was retracted". Red, mutation of `prepare_fact_erasure`
    (recall/fact_retraction.py; `_forget_retractions` in recall_mcp/lifecycle.py before the prune
    follow-up): a card counted as gone only when this call names its source
    (`gone=lambda card: touched(card) and card.source in touched_names`), fails on "the fact outlived
    its last memo". Red against the pre-fix chain end: fails on "the fact outlived its last memo".
    """
    remember(store, "a.md")
    remember(store, "b.md")
    assert apply(store, DOOR, "a.md", "r1").code == DecisionCode.APPLIED
    assert apply(store, DOOR, "b.md", "r2").code == DecisionCode.DUPLICATE

    first = forget_memory(store, ["a.md"])
    assert current(store) == ["4512"], "a fact with a surviving memo was retracted"

    forget_memory(store, ["b.md"])
    assert current(store) == [], f"the fact outlived its last memo: {current(store)}"
    assert first.facts_retracted == 0


def test_r3_a_fact_learned_again_after_forgetting_is_a_new_application(store: LiteStore) -> None:
    """Node tests/test_fact_retraction.py::test_r3_a_fact_learned_again_after_forgetting_is_a_new_application.

    Red against the pre-fix chain end: the forgotten assertion is still a candidate, so the new
    one is coded DUPLICATE and fails on "re-learning was decided against the forgotten fact".
    Red, mutation of `retraction_key` and `retracted_keys` (recall/provenance_controller.py) to
    keep only the fact id (generation and cards blanked), so a retraction hides every assertion of
    the fact: fails on "the re-learned fact is hidden by the old retraction".
    """
    remember(store, "door.md")
    apply(store, DOOR, "door.md", "r1")
    forget_memory(store, ["door.md"])

    remember(store, "door-again.md")
    again = apply(store, DOOR, "door-again.md", "r2")
    assert again.code == DecisionCode.APPLIED, f"re-learning was decided against the forgotten fact: {again.code}"
    assert current(store) == ["4512"], "the re-learned fact is hidden by the old retraction"


def test_r4_a_retracted_fact_no_longer_blocks_a_new_value(store: LiteStore) -> None:
    """Node tests/test_fact_retraction.py::test_r4_a_retracted_fact_no_longer_blocks_a_new_value.

    Red against the pre-fix chain end: fails on "a forgotten value still contradicts the new one:
    CONTRADICTION_WITHOUT_SUPERSESSION". Red, mutation of `project_candidates`
    (recall/fact_ledger.py) without its retraction filter: the same failure.
    """
    remember(store, "tea.md")
    apply(store, TEA, "tea.md", "r1")
    forget_memory(store, ["tea.md"])

    remember(store, "coffee.md")
    coffee = apply(store, COFFEE, "coffee.md", "r2")
    assert coffee.code == DecisionCode.APPLIED, f"a forgotten value still contradicts the new one: {coffee.code}"
    assert current(store) == ["coffee"]


def test_r5_forgetting_a_successor_does_not_revive_what_it_superseded(store: LiteStore) -> None:
    """Node tests/test_fact_retraction.py::test_r5_forgetting_a_successor_does_not_revive_what_it_superseded.

    Forgetting may only remove facts, never make one current: the supersession was a statement
    that the old value stopped holding, and nothing that remains says it holds again.
    Red against the pre-fix chain end: fails on "the forgotten successor is still listed:
    ['coffee']".
    """
    remember(store, "tea.md")
    remember(store, "coffee.md")
    apply(store, TEA, "tea.md", "r1")
    assert apply(store, COFFEE, "coffee.md", "r2", links=("tea.md",)).code == DecisionCode.APPLIED

    forget_memory(store, ["coffee.md"])
    assert current(store) == [], f"the forgotten successor is still listed: {current(store)}"


def test_r6_a_rerun_completes_a_failed_retraction(store: LiteStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Node tests/test_fact_retraction.py::test_r6_a_rerun_completes_a_failed_retraction.

    Red, mutation of `prepare_fact_erasure` (recall/fact_retraction.py; `_forget_retractions` in
    recall_mcp/lifecycle.py before the prune follow-up): `touched` matching only the sources this
    call deletes (the requested names dropped), so a re-run, which deletes nothing,
    touches nothing: fails on "the re-run did not retract the fact".
    """
    remember(store, "door.md")
    apply(store, DOOR, "door.md", "r1")

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patch:
        patch.setattr(LiteFactLedger, "retract_forgotten", refuse)
        failed = forget_memory(store, ["door.md"])
    assert failed.sources_removed == ["door.md"] and failed.facts_retracted == -1
    assert "WARNING" in failed.message and "re-run this forget" in failed.message
    assert current(store) == ["4512"]

    rerun = forget_memory(store, ["door.md"])
    assert rerun.sources_not_found == ["door.md"]
    assert current(store) == [], "the re-run did not retract the fact"
    assert rerun.facts_retracted == 1


#: `recall_fact_ledger_events` as the lite stack created it before `retracted` existed.
_OLD_LEDGER_DDL = """
CREATE TABLE recall_fact_ledger_events (
    event_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    generation_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('asserted', 'superseded', 'rejected', 'abstained')),
    fact_id TEXT,
    fact TEXT,
    evidence_cards TEXT NOT NULL,
    supersedes_fact_ids TEXT NOT NULL,
    request_id TEXT NOT NULL,
    writer TEXT NOT NULL,
    decision_code TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    controller_version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (tenant_id, request_id),
    CHECK ((event_type IN ('asserted', 'rejected') AND fact IS NOT NULL) OR event_type IN ('superseded', 'abstained'))
);
CREATE INDEX recall_fact_ledger_current_idx ON recall_fact_ledger_events (tenant_id, fact_id, created_at);
CREATE TRIGGER recall_fact_ledger_no_update BEFORE UPDATE ON recall_fact_ledger_events
BEGIN SELECT RAISE(ABORT, 'recall fact ledger is append-only'); END;
CREATE TRIGGER recall_fact_ledger_no_delete BEFORE DELETE ON recall_fact_ledger_events
BEGIN SELECT RAISE(ABORT, 'recall fact ledger is append-only'); END;
"""


def test_r7_a_ledger_made_before_retraction_accepts_one(tmp_path: Path) -> None:
    """Node tests/test_fact_retraction.py::test_r7_a_ledger_made_before_retraction_accepts_one.

    Red, mutation of `ensure_fact_tables` (recall/lite/facts.py) without its upgrade call: the
    old CHECK refuses the `retracted` row, the forget reports -1, and it fails on "a ledger made
    before retraction refused it". Red against the pre-fix chain end: the same failure line.
    """
    path = tmp_path / "old.db"
    LiteStore(path, dim=DIM).close()
    with sqlite3.connect(path) as conn:
        conn.executescript(_OLD_LEDGER_DDL)
    store = LiteStore(path, dim=DIM)
    remember(store, "tea.md")
    remember(store, "door.md")
    apply(store, TEA, "tea.md", "r1")
    apply(store, DOOR, "door.md", "r2")

    forget_memory(store, ["door.md"])

    assert current(store) == ["tea"], f"a ledger made before retraction refused it: {current(store)}"
    # Its rows are kept: r1's as it was, r2's with the request id forget's redaction gave it
    # (`recall.fact_redaction`), since the forgotten memo's value is erased.
    request_ids = {e.request_id for e in LiteFactLedger(store).events}
    assert "r1" in request_ids and any(rid.startswith("redacted:") for rid in request_ids), request_ids
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        store._conn.execute("DELETE FROM recall_fact_ledger_events")


def test_current_facts_uses_active_server_settings(
    store: LiteStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The listing uses the active request's configuration.

    red_proofs.toml#fact-current-serving-environment
    """
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", "none")
    env = {"RECALL_STATED_FACT_SOURCES": "memos"}
    chunk = Chunk(
        "drink", (tmp_path / "memos" / "drink.md").as_posix(), "Tea is my usual drink.",
        {"file": "memos/drink.md", "content_hash": "a" * 64, "recall_graph": {"facts": [TEA.to_payload()]}},
    )
    store.upsert([chunk], [[1.0] + [0.0] * (DIM - 1)])
    report = reconcile_stated_facts(store, env=env)
    assert report.facts_stated == 1, report.to_dict()

    def listed() -> object:
        return current_facts_memory(store)["facts"]  # type: ignore[arg-type] the listing supports lite stores

    assert listed() == []
    token = activate_runtime_settings(Settings.from_env(env))
    try:
        facts = listed()
    finally:
        reset_runtime_settings(token)

    assert isinstance(facts, list)
    assert [item["fact"]["object"] for item in facts] == ["tea"]
    assert listed() == []


def test_apply_fact_forwards_active_settings_to_the_strict_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """The strict serving lookup receives the active request settings.

    red_proofs.toml#apply-fact-strict-serving-environment
    """
    class StopAfterLookup(Exception):
        pass

    store = Mock(tenant="test-tenant", generation_id="test-generation")
    lookup = Mock(side_effect=StopAfterLookup)
    monkeypatch.setattr(provenance, "_fact_backends", Mock(return_value=(None, None, None)))
    monkeypatch.setattr(provenance, "served_sources", lookup)

    settings = Settings.from_env({"RECALL_STATED_FACT_SOURCES": "memos"})
    token = activate_runtime_settings(settings)
    try:
        with pytest.raises(StopAfterLookup):
            apply_fact_memory(
                store, Mock(), claim=TEA.to_payload(), evidence_card_ids=["synthetic-card"],
                request_id="synthetic-request", writer="settings-test",
            )
    finally:
        reset_runtime_settings(token)

    lookup.assert_called_once_with(store, strict=True, env=settings.env)


@pytest.mark.parametrize("collided", [False, True], ids=["single-source", "collided-source"])
def test_admitted_branch_retires_fact_despite_excluded_primary(
    store: LiteStore, monkeypatch: pytest.MonkeyPatch, collided: bool,
) -> None:
    """Node tests/test_fact_retraction.py::test_admitted_branch_retires_fact_despite_excluded_primary.

    An admitted branch must retire the fact despite an excluded primary successor.
    Red-proved against 50cb206e1a4e593d495fca931570d6c303016154:
    served_sources selected one chain and the ledger-current assertion retained the fact.
    Both plain and source-qualified identities were exercised.
    """
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", "mem")
    remember(store, "mem/a.md")
    assert apply(store, DOOR, "mem/a.md", "branch-fact").code == DecisionCode.APPLIED
    chunks = [
        Chunk("b", "/notes/mem/b.md", "b", {
            "file": "mem/b.md", "supersedes": "mem/a.md", "valid_until": "2025-06-30",
        }),
        Chunk("c", "/notes/mem/c.md", "c", {"file": "mem/c.md", "supersedes": "mem/b.md"}),
        Chunk("z", "/notes/z.md", "z", {"file": "z.md", "supersedes": "mem/a.md"}),
    ]
    if collided:
        chunks.append(Chunk("other-a", "/other/mem/a.md", "a copy", {"file": "mem/a.md"}))
    store.upsert(chunks, [[1.0] + [0.0] * (DIM - 1) for _ in chunks])
    graph = store.supersession_graph()
    assert graph.successor(graph.key("mem/a.md", "/notes/mem/a.md"), now=NOW) == "z.md"
    failures: list[str] = []
    served = served_sources(store, failures=failures)
    assert served is not None

    events = LiteFactLedger(store).current(tenant_id=store.tenant, now=NOW, served=served)

    assert events == (), "an excluded primary hid an admitted retirement branch"
    assert failures == []
    assert current(store) == ["4512"], "memo retirement must not permanently retract the ledger fact"


def test_excluded_intermediate_cannot_retire_fact_through_admitted_descendant(
    store: LiteStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Node tests/test_fact_retraction.py::test_excluded_intermediate_cannot_retire_fact_through_admitted_descendant.

    Retirement must stop at an excluded intermediate.
    Red-proved by removing retires' admission guard in served_sources;
    the ledger-current assertion detected unauthorized retirement.
    """
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", "mem")
    remember(store, "mem/a.md")
    assert apply(store, DOOR, "mem/a.md", "excluded-intermediate").code == DecisionCode.APPLIED
    chunks = [
        Chunk("b", "/notes/other/b.md", "b", {
            "file": "other/b.md", "supersedes": "mem/a.md", "valid_until": "2025-06-30",
        }),
        Chunk("c", "/notes/mem/c.md", "c", {"file": "mem/c.md", "supersedes": "other/b.md"}),
    ]
    store.upsert(chunks, [[1.0] + [0.0] * (DIM - 1) for _ in chunks])
    failures: list[str] = []
    served = served_sources(store, failures=failures)
    assert served is not None

    events = LiteFactLedger(store).current(tenant_id=store.tenant, now=NOW, served=served)

    assert [event.fact.object for event in events if event.fact] == ["4512"], (
        "an excluded intermediate authorized its admitted descendant"
    )
    assert failures == []


def test_expired_admitted_cycle_does_not_retire_its_starting_fact(
    store: LiteStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Node tests/test_fact_retraction.py::test_expired_admitted_cycle_does_not_retire_its_starting_fact.

    An expired admitted cycle must not retire its starting fact.
    Red-proved by initializing retires' seen set to set() instead of {key};
    the ledger-current assertion detected self-retirement.
    """
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", "mem")
    chunks = [
        Chunk("a", "/notes/mem/a.md", "a", {"file": "mem/a.md", "supersedes": "mem/b.md"}),
        Chunk("b", "/notes/mem/b.md", "b", {
            "file": "mem/b.md", "supersedes": "mem/a.md", "valid_until": "2025-06-30",
        }),
    ]
    store.upsert(chunks, [[1.0] + [0.0] * (DIM - 1) for _ in chunks])
    assert apply(store, DOOR, "mem/a.md", "cycle-fact").code == DecisionCode.APPLIED
    failures: list[str] = []
    served = served_sources(store, failures=failures)
    assert served is not None

    events = LiteFactLedger(store).current(tenant_id=store.tenant, now=NOW, served=served)

    assert [event.fact.object for event in events if event.fact] == ["4512"], (
        "a cycle let a memo retire its own starting fact"
    )
    assert failures == []


def test_every_exported_erasure_entry_point_takes_a_redactor() -> None:
    """A caller that prepares an erasure can always have the forgotten values redacted.

    red_proofs.toml#fact-erasure-entry-point-without-redactor
    """
    entry_points = [name for name in fact_retraction.__all__ if name.startswith("prepare")]
    assert entry_points, "the module exports no erasure entry point"
    without = [
        name for name in entry_points
        if "redactor" not in inspect.signature(getattr(fact_retraction, name)).parameters
    ]
    assert without == [], f"erasure entry points that cannot redact: {without}"


def test_erased_source_aliases_do_not_rescan_resolved_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#fact-retraction-erased-aliases-indexed-once,
    red_proofs.toml#fact-retraction-erased-aliases-rebuild-the-index,
    red_proofs.toml#fact-retraction-erased-aliases-scan-for-named-sources and
    red_proofs.toml#fact-retraction-erased-aliases-scan-sets-of-sources"""

    class CountingSource(str):
        lookups = 0

        def __hash__(self) -> int:
            type(self).lookups += 1
            return str.__hash__(self)

        def __eq__(self, other: object) -> bool:
            type(self).lookups += 1
            return str.__eq__(self, other)

    names_of = {
        "/memos/first.md": ["first.md", "shared.md", "z/first.md"],
        "/memos/second.md": ["second.md", "shared.md"],
        "/memos/unnamed.md": ["/memos/unnamed.md"],
    }

    def prepare(unrelated: int, erased: list[str]) -> int:
        """How often preparing hashes or compares a source, once the aliases it records are checked."""
        first, second = CountingSource("/memos/first.md"), CountingSource("/memos/second.md")
        resolved: dict[str, list[str]] = {
            "z/first.md": [first],
            "shared.md": [second, first],
            "first.md": [first, first],
            "second.md": [second],
            **{f"unrelated_{n}.md": [CountingSource(f"/memos/unrelated_{n}.md")] for n in range(unrelated)},
        }
        written: list[tuple[str, list[str]]] = []

        def record_aliases(_store: object, _append: object, source: str, aliases: list[str]) -> None:
            written.append((source, aliases))

        monkeypatch.setattr(fact_retraction, "_record_aliases", record_aliases)
        store = SimpleNamespace(sources_for_identifiers=lambda _: resolved, chunk_ids_for_sources=lambda _: {})
        sources = [CountingSource(source) for source in erased]
        CountingSource.lookups = 0
        fact_retraction.prepare_fact_erasure(
            SimpleNamespace(events=()), store, None, named=["/memos/first.md"], erased=sources,
        )
        lookups = CountingSource.lookups
        assert written == [(source, names_of[source]) for source in sorted(erased)]
        return lookups

    def growth(erased: list[str]) -> int:
        return prepare(50, erased) - prepare(1, erased)

    one = growth(["/memos/first.md"])
    three = growth(["/memos/unnamed.md", "/memos/second.md", "/memos/first.md"])
    assert one > 0, "the counter saw no lookup of a resolved source"
    assert three == one, "the hash and equality work per resolved name depends on how many sources are erased"


def test_pruned_references_do_not_rebuild_the_named_and_erased_union() -> None:
    """red_proofs.toml#fact-retraction-named-or-erased-union-per-reference"""

    class CountingSource(str):
        comparisons = 0

        def __eq__(self, other: object) -> bool:
            type(self).comparisons += 1
            return str.__eq__(self, other)

        __hash__ = str.__hash__

    def comparisons_for(references: int) -> int:
        """How often preparing compares the source both named and erased with its equal copy:
        once each time the two sets are merged."""
        latest = {
            f"chunk-{i}": ChunkRecord(PRUNE_SOURCE_CHUNKS, "/memos/pruned.md") for i in range(references)
        }
        store = SimpleNamespace(
            sources_for_identifiers=lambda _: {},
            chunk_ids_for_sources=lambda _: {},
            present_chunk_ids=lambda _: set(),
            latest_chunk_records=lambda _: latest,
        )
        redactor = Mock(card_references=lambda: {("pruned.md", chunk_id) for chunk_id in latest})
        CountingSource.comparisons = 0
        fact_retraction.prepare_fact_erasure(
            SimpleNamespace(events=()), store, None,
            named=[CountingSource("/memos/erased.md")], erased=[CountingSource("/memos/erased.md")],
            redactor=redactor,
        )
        return CountingSource.comparisons

    one_reference = comparisons_for(1)
    assert one_reference > 0, "the counter saw no merge of the named and erased sources"
    assert comparisons_for(20) == one_reference, "each pruned reference merged the named and erased sources again"
