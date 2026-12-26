"""What a memo states again when it returns after generation gc removed it.

CCA run 20261216T125012Z, STAKES-006 and FA-1-1. gc retracts the facts of a memo no generation
holds, and the memo coming back states them again. A value another had replaced was not lost by that:
recorded again, it dated from after its replacement, so the ledger listed both.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from recall.embeddings import resolve_embedder
from recall.lite import LiteStore
from recall.lite.facts import LiteFactLedger
from recall.provenance_controller import DecisionCode
from recall.types import AtomicFact
from recall.memory_lifecycle import withdraw_memory
from tests.test_absent_memo_facts import manager as manager  # noqa: F401  # the fixture
from tests.test_fact_current import apply
from tests.test_lite_calibration import DIM, _write_memos
from tests.test_stated_facts import reconcile, refreshed
from tests.test_stated_facts_postgres import DOOR, body, contested, listed, promote, served, uri

CHANGE, OTHER = "memory/change.md", "docs/gate.md"
STATING = ("memory/a.md", "memory/d.md")
LATER = datetime(2099, 1, 1, tzinfo=UTC)
HASHING_DIM = resolve_embedder("hashing", env={}).dim


class Corpus:
    """Memos with their fact ledger. `serve(*names)` serves the memos of `names`, which state the door
    code, with two that state nothing; `collect()` is gc, and answers how many statements it retracted."""

    ledger: Any
    tenant: str

    def __init__(self) -> None:
        self.version = 0

    def memos(self, names: tuple[str, ...]) -> dict[str, bytes]:
        self.version += 1
        return {
            CHANGE: body(text="The front door was rekeyed."), OTHER: body(text=f"Version {self.version}."),
            **{name: body([DOOR], text=f"The door, in {name}.") for name in names},
        }

    def serve(self, *names: str) -> None:
        raise NotImplementedError

    def collect(self) -> int:
        raise NotImplementedError

    def reconcile(self) -> None:
        raise NotImplementedError

    def answer(self) -> tuple[list[str], int]:
        """The values `recall_current_facts` lists, and how many keys it lists as contested."""
        raise NotImplementedError

    def replace_code(self, code: str, request_id: str = "change", **window: datetime) -> None:
        """Apply the change memo's door code in place of the stated one."""
        stated: AtomicFact = next(
            event.fact for event in self.ledger.events if event.fact and event.fact.object == DOOR["object"]
        )
        event = apply(
            self.ledger, replace(stated, object=code, **window), request_id, source=CHANGE, supersedes=(stated,),
            now=datetime.now(UTC), tenant=self.tenant,
        )
        assert event.decision_code == DecisionCode.APPLIED

    def withdraw_change(self) -> None:
        """`recall withdraw` of the change memo, as the CLI and MCP run it (`withdraw_memory`)."""
        with self.opened() as store:
            assert withdraw_memory(store, [CHANGE]).facts_withdrawn == 1

    def opened(self) -> AbstractContextManager[Any]:
        raise NotImplementedError

    def reconciled_again(self) -> int:
        """How many events a reconcile appends now."""
        before = len(self.ledger.events)
        self.reconcile()
        return len(self.ledger.events) - before

    def ledgered(self, now: datetime | None = None) -> list[str]:
        """The values the ledger lists, served or not."""
        events = self.ledger.current(tenant_id=self.tenant, now=now or datetime.now(UTC))
        return sorted(str(event.fact.object) for event in events)


class LiteCorpus(Corpus):
    """A lite store has no generations: `collect` writes what gc writes, for the memos not served."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        _write_memos(root / "memory", 4)
        self.store = LiteStore(root / ".recall" / "memory.db", dim=DIM)
        self.ledger, self.tenant = LiteFactLedger(self.store), self.store.tenant
        self.names: tuple[str, ...] = ()

    def serve(self, *names: str) -> None:
        self.names = names
        for name in STATING:
            (self.root / name).unlink(missing_ok=True)
        for name, content in self.memos(names).items():
            (self.root / name).parent.mkdir(exist_ok=True)
            (self.root / name).write_bytes(content)
        refreshed(self.store, self.root / "memory", self.root / "docs", key_root=self.root)
        self.reconcile()

    def collect(self) -> int:
        def gone(card: Any) -> bool:
            return card.source in STATING and card.source not in self.names

        return len(self.ledger.retract_forgotten(
            tenant_id=self.tenant, touched=gone, gone=gone, writer="recall_generation_gc",
            decision_code=DecisionCode.SOURCE_REMOVED,
        ))

    def reconcile(self) -> None:
        assert reconcile(self.store, self.root / "memory", self.root / "docs").facts_stated >= 0

    def opened(self) -> AbstractContextManager[Any]:
        return nullcontext(self.store)

    def answer(self) -> tuple[list[str], int]:
        return [value for value, _sources in listed(self.store)], len(contested(self.store))


class PostgresCorpus(Corpus):
    def __init__(self, generations: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        from recall.fact_ledger import PostgresFactLedger
        from tests.conftest import TEST_DSN

        super().__init__()
        monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", uri(generations, "memory"))
        self.generations, self.tenant = generations, generations.tenant_id
        self.ledger = PostgresFactLedger(TEST_DSN, tenant_id=self.tenant)
        self.active = ""

    def serve(self, *names: str) -> None:
        # Twice: gc keeps the previous generation, which then holds the same memos.
        for _turn in range(2):
            memos = self.memos(names)
            self.active = promote(self.generations, memos, f"corpus-v{self.version}")

    def collect(self) -> int:
        before = len(self.ledger.events)
        assert self.generations.gc(now=datetime.now(UTC) + timedelta(days=30), retention_days=0, retain_previous=0)
        assert self.generations.last_gc_facts_retracted >= 0
        return len(self.ledger.events) - before

    def reconcile(self) -> None:
        assert self.generations.record_stated_facts(self.active) >= 0

    def opened(self) -> AbstractContextManager[Any]:
        store: AbstractContextManager[Any] = served(self.generations)
        return store

    def answer(self) -> tuple[list[str], int]:
        with served(self.generations) as store:
            return [value for value, _sources in listed(store)], len(contested(store))


@pytest.fixture(params=["lite", "postgres"])
def corpus(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Corpus]:
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    monkeypatch.delenv("RECALL_STATED_FACT_SOURCES", raising=False)
    if request.param == "postgres":
        yield PostgresCorpus(request.getfixturevalue("manager"), monkeypatch)
        return
    built = LiteCorpus(tmp_path)
    with built.store:
        yield built


@pytest.mark.parametrize("returns", STATING, ids=["first-statement", "repeat"])
def test_a_replaced_value_is_not_stated_again_when_its_memo_returns(corpus: Corpus, returns: str) -> None:
    """Memos a and d state the door code, the change memo replaces it, both leave and gc runs. Either
    one coming back byte for byte changes no list while the replacement stands, and its value is
    listed as soon as `withdraw_memory` withdraws the replacement, once.
    Red proof: red_proofs.toml#stated-fact-return-records-a-replaced-value,
    red_proofs.toml#stated-fact-return-keeps-a-value-replaced-for-good,
    red_proofs.toml#fact-retraction-replaced-duplicate-counts-as-support,
    red_proofs.toml#stated-fact-return-waits-for-a-reconcile-after-withdrawal
    """
    corpus.serve(*STATING)
    assert [event.decision_code for event in corpus.ledger.events] == [DecisionCode.APPLIED, DecisionCode.DUPLICATE]
    corpus.replace_code("9999")
    corpus.serve()
    assert corpus.collect() == 2, "gc left a statement, so the return of its memo proves nothing"
    corpus.serve(returns)
    assert corpus.ledgered() == ["9999"], f"the replaced value is in force again: {corpus.ledgered()}"
    assert corpus.answer() == (["9999"], 0)
    corpus.withdraw_change()
    assert corpus.answer() == (["4512"], 0), f"the value the memo states is not listed: {corpus.answer()}"
    assert corpus.ledgered() == ["4512"]
    assert corpus.reconciled_again() == 0, "a reconcile after the withdrawal recorded the value twice"


def test_a_value_nothing_replaced_is_stated_again_at_every_return(corpus: Corpus) -> None:
    """The memo that states the door code leaves, gc runs and it comes back, twice: it is listed each
    time. Replaced after that, it leaves and returns once more without being listed, until the
    withdrawal of the replacement lists it.
    Red proof: red_proofs.toml#stated-fact-return-forgets-a-value-gc-took,
    red_proofs.toml#stated-fact-return-records-a-replaced-value,
    red_proofs.toml#stated-fact-return-waits-for-a-reconcile-after-withdrawal
    """
    corpus.serve("memory/a.md")
    for _round in range(2):
        corpus.serve()
        assert corpus.collect() == 1
        assert corpus.ledgered() == []
        corpus.serve("memory/a.md")
        assert corpus.answer() == (["4512"], 0), f"a memo that returned states nothing: {corpus.answer()}"
        assert corpus.ledgered() == ["4512"]
    corpus.replace_code("9999")
    corpus.serve()
    assert corpus.collect() == 1
    corpus.serve("memory/a.md")
    assert corpus.ledgered() == ["9999"], f"the replaced value is in force again: {corpus.ledgered()}"
    corpus.withdraw_change()
    assert (corpus.answer(), corpus.ledgered()) == ((["4512"], 0), ["4512"]), "the withdrawal listed nothing"
    assert corpus.reconciled_again() == 0


def test_a_returned_value_is_judged_by_its_last_statement(corpus: Corpus) -> None:
    """The door code is replaced from 2090 on, its memo leaves and returns, and another value then
    replaces it until 2090. Together they hide the first statement at every date, and the second
    statement only until 2090: after another gc and return it is listed again for 2099.
    Red proof: red_proofs.toml#stated-fact-return-judged-by-its-first-statement
    """
    turn = datetime(2090, 1, 1, tzinfo=UTC)
    corpus.serve("memory/a.md")
    corpus.replace_code("7777", "later", valid_from=turn)
    corpus.serve()
    assert corpus.collect() == 1
    corpus.serve("memory/a.md")
    corpus.replace_code("9999", "sooner", valid_until=turn)
    assert corpus.ledgered(LATER) == ["4512", "7777"]
    corpus.serve()
    assert corpus.collect() == 1
    assert corpus.ledgered(LATER) == ["7777"]
    corpus.serve("memory/a.md")
    assert corpus.ledgered(LATER) == ["4512", "7777"], "the value the memo stated for 2099 did not return with it"


def test_supersessions_are_computed_only_for_a_memo_gc_had_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reconcile that records nothing computes the ledger's supersessions once when a memo it reads
    had a statement retracted by gc and not recorded again, and not at all when none had or once the
    withdrawal of the replacement has recorded it again.
    Red proof: red_proofs.toml#stated-fact-return-replays-for-every-reconcile,
    red_proofs.toml#stated-fact-return-replays-after-the-value-returned
    """
    import recall.fact_projection as projection

    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    monkeypatch.delenv("RECALL_STATED_FACT_SOURCES", raising=False)
    computed: list[int] = []
    real: Callable[..., Any] = projection.fact_supersession

    def counted(events: Any) -> Any:
        computed.append(len(events))
        return real(events)

    def reconciled() -> int:
        computed.clear()
        with monkeypatch.context() as patched:
            patched.setattr(projection, "fact_supersession", counted)
            corpus.reconcile()
        return len(computed)

    corpus = LiteCorpus(tmp_path)
    with corpus.store:
        corpus.serve(*STATING)
        corpus.replace_code("9999")
        corpus.serve("memory/d.md")
        # Memo d still repeats the replaced code, which keeps memo a's statement; it leaves too.
        corpus.serve()
        assert corpus.collect() == 2
        corpus.serve("memory/b.md")
        assert reconciled() == 0, "the supersessions were computed for a memo gc never removed"
        corpus.serve(*STATING)
        assert reconciled() == 1
        corpus.withdraw_change()
        assert corpus.ledgered() == ["4512"]
        assert reconciled() == 0, "the supersessions were computed for a value already recorded again"


def counted_reconciles(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The stated reconciles run from now on, one entry each."""
    import recall.stated_facts as stated

    calls: list[str] = []
    real: Callable[..., Any] = stated.reconcile_stated_facts

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append("reconcile")
        return real(*args, **kwargs)

    monkeypatch.setattr(stated, "reconcile_stated_facts", counted)
    return calls


def held_back(corpus: Corpus) -> None:
    """Memo a states the door code, the change memo replaces it, a leaves, gc runs and a returns."""
    corpus.serve("memory/a.md")
    corpus.replace_code("9999")
    corpus.serve()
    assert corpus.collect() == 1
    corpus.serve("memory/a.md")
    assert corpus.ledgered() == ["9999"]


def test_only_a_withdrawal_that_withdrew_a_statement_records_the_stated_facts(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Withdrawing a name nothing has and a memo that states nothing withdraws no statement, so it
    cannot free a value and records nothing, though the ledger holds an earlier withdrawal of another
    memo; withdrawing the change memo records the door code once.
    Red proof: red_proofs.toml#stated-fact-return-reconciles-after-every-withdrawal,
    red_proofs.toml#stated-fact-return-restates-for-an-unrelated-withdrawal
    """
    corpus.serve("memory/a.md")
    stated = next(event.fact for event in corpus.ledger.events if event.fact)
    unrelated = replace(stated, predicate="gate_code", object="0000")
    apply(corpus.ledger, unrelated, "unrelated", source=CHANGE, now=datetime.now(UTC), tenant=corpus.tenant)
    corpus.withdraw_change()
    held_back(corpus)
    calls = counted_reconciles(monkeypatch)
    with corpus.opened() as store:
        assert withdraw_memory(store, ["memory/nothing-here.md"]).facts_withdrawn == 0
        stating_nothing = withdraw_memory(store, [OTHER])
    assert (stating_nothing.chunks_removed > 0, stating_nothing.facts_withdrawn) == (True, 0)
    assert calls == [], f"a withdrawal of no statement recorded the stated facts {len(calls)} time(s)"
    corpus.withdraw_change()
    assert (calls, corpus.ledgered()) == (["reconcile"], ["4512"])


@pytest.mark.parametrize("stops", ["failed", "interrupted"])
def test_withdrawing_again_records_what_a_stopped_withdrawal_freed(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch, stops: str
) -> None:
    """A withdrawal whose `withdrawn` event committed but whose stated reconcile failed, or whose
    process stopped before that reconcile, is completed by withdrawing the same memo again: the freed
    door code is listed when that call returns.
    Red proof: red_proofs.toml#stated-fact-return-rerun-forgets-an-earlier-withdrawal
    """
    import recall.stated_facts as stated

    held_back(corpus)

    def stopped(*_args: Any, **_kwargs: Any) -> Any:
        if stops == "interrupted":
            raise KeyboardInterrupt("the process stopped after the ledger commit")
        return stated.StatedFactsReport(True, "OperationalError: database is locked", facts_stated=-1)

    interrupted: list[str] = []
    with monkeypatch.context() as patched, corpus.opened() as store:
        patched.setattr(stated, "reconcile_stated_facts", stopped)
        try:
            assert withdraw_memory(store, [CHANGE]).facts_withdrawn == 1
        except KeyboardInterrupt as exc:
            interrupted.append(str(exc))
    assert (bool(interrupted), corpus.ledgered()) == (stops == "interrupted", [])
    calls = counted_reconciles(monkeypatch)
    with corpus.opened() as store:
        again = withdraw_memory(store, [CHANGE])
    assert (again.chunks_removed, again.facts_withdrawn) == (0, 0)
    assert (calls, corpus.ledgered(), corpus.answer()) == (["reconcile"], ["4512"], (["4512"], 0))


def test_a_lite_withdrawal_with_an_embedder_records_the_stated_facts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The upkeep a lite withdrawal runs with an embedder records the stated facts, and nothing
    records them a second time; the freed door code is listed when the withdrawal returns.
    Red proof: red_proofs.toml#stated-fact-return-reconciles-beside-the-lite-upkeep
    """
    from tests.test_lite_calibration import ContentWordEmbedder

    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    monkeypatch.delenv("RECALL_STATED_FACT_SOURCES", raising=False)
    corpus = LiteCorpus(tmp_path)
    with corpus.store:
        held_back(corpus)
        calls = counted_reconciles(monkeypatch)
        result = withdraw_memory(corpus.store, [CHANGE], embedder=ContentWordEmbedder())  # type: ignore[arg-type]  # arg-type: the test double has the embedder's shape
        assert (result.chunks_removed > 0, result.facts_withdrawn) == (True, 1)
        assert calls == ["reconcile"], f"the withdrawal recorded the stated facts {len(calls)} time(s)"
        assert corpus.answer() == (["4512"], 0)


def test_a_lite_cli_withdrawal_records_the_stated_facts_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`recall withdraw --yes` on a lite DSN of the only memo stating the door code withdraws its
    statement; the upkeep after it records the stated facts, and nothing records them a second time.
    Red proof: red_proofs.toml#stated-fact-return-reconciles-before-the-cli-upkeep
    """
    from tests.lite_cli_support import run_cli
    from tests.test_lite_cli import _dsn

    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", "RECALL_DSN", "RECALL_TRUST_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", "memory")
    folder = tmp_path / "notes" / "memory"
    folder.mkdir(parents=True)
    (folder / "a.md").write_bytes(body([DOOR], text="The door code, in a."))
    (folder / "b.md").write_bytes(body(text="A note about the garden."))
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    run_cli([*base, "index", str(folder.parent)])
    with LiteStore(tmp_path / "store" / "memory.db", dim=HASHING_DIM) as store:
        assert [str(event.fact.object) for event in LiteFactLedger(store).events if event.fact] == ["4512"]
    calls = counted_reconciles(monkeypatch)
    done = run_cli([*base, "withdraw", str((folder / "a.md").resolve()), "--yes"])
    assert "withdrew 1 chunk(s) from 1 source(s)" in done, done
    with LiteStore(tmp_path / "store" / "memory.db", dim=HASHING_DIM) as store:
        assert "withdrawn" in [event.event_type for event in LiteFactLedger(store).events], done
    assert calls == ["reconcile"], f"the withdrawal recorded the stated facts {len(calls)} time(s): {done}"


def test_a_withdrawal_whose_presence_read_failed_still_says_it_freed_a_value() -> None:
    """A withdrawal run again after its erasure committed asks whether it freed a value; a chunk
    presence read that failed during the erasure does not make that answer raise, which would lose
    the withdrawal's result, and the answer is yes, so the stated facts are recorded again.
    Red proof: red_proofs.toml#stated-fact-return-withdrew-reads-presence
    """
    from types import SimpleNamespace

    from recall.fact_retraction import _PreparedErasure, _settled

    def unreadable() -> set[str]:
        raise TimeoutError("present_chunk_ids timed out")

    card = SimpleNamespace(source="memory/change.md", chunk_id="chunk-1")
    asserted = SimpleNamespace(event_id="a1", event_type="asserted", request_id="change", evidence_cards=(card,))
    withdrawn = SimpleNamespace(
        event_id="w1", event_type="withdrawn", request_id="withdrawal:a1", evidence_cards=(),
    )
    prepared = _PreparedErasure(
        ledger=None, events=(asserted, withdrawn), store=None, shadow_store=None, redactor=None,  # type: ignore[arg-type]  # arg-type: the events are doubles with a fact event's fields
        withdraw=True, names=[], known=set(), touched_names={"/root/memory/change.md"},
        redacted_names=set(), latest={}, memo_of={"chunk-1": "/root/memory/change.md"}, decided={"chunk-1"}, forgotten=set(), targets=[], present=_settled(unreadable),
        names_left=lambda _chunks: {},
    )
    failure: Exception | None = None
    answer: bool | None = None
    try:
        answer = prepared.withdrew()
    except TimeoutError as exc:
        failure = exc
    assert (failure, answer) == (None, True)
