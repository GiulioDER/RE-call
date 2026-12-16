"""An interrupted write leaves a SQLite fact ledger, outbox or card store as its file says, and unlocked."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from recall import fact_ledger_local, provenance_cards
from recall.fact_ledger import SQLiteFactLedger, SQLiteMaterializationOutbox
from recall.provenance_cards import SQLiteEvidenceCardStore
from recall.provenance_controller import (
    EvidenceCardStore,
    FactApplicationRequest,
    InMemoryFactLedger,
    ProvenanceController,
)
from tests.fact_fixtures import NOW, COFFEE, TEA, evidence_card

TENANT = "t"
CARD = evidence_card(TEA, tenant=TENANT, generation="g1", chunk="a.md", source="a.md")
SECOND_CARD = evidence_card(TEA, tenant=TENANT, generation="g1", chunk="c.md", source="c.md")
OTHER_CARD = evidence_card(COFFEE, tenant=TENANT, generation="g1", chunk="b.md", source="b.md")


def _apply(ledger: InMemoryFactLedger, request_id: str) -> object:
    cards = EvidenceCardStore()
    cards.put((CARD,))
    return ProvenanceController(
        tenant_id=TENANT, generation_id="g1", cards=cards, ledger=ledger,
        source_digest_for=lambda _: "digest", now=lambda: NOW, writer="w",
    ).apply_fact(FactApplicationRequest(TEA, (CARD.card_id,), request_id))


def _decide(ledger: InMemoryFactLedger, request_id: str) -> object:
    return ledger.record_decision(
        tenant_id=TENANT, generation_id="g1", fact=TEA, cards=(CARD,), request_id=request_id, writer="w",
        decision_code="CARD_TAMPERED", now=NOW,
    )


every_write = pytest.mark.parametrize("write", [
    pytest.param(_apply, id="apply_assertion"), pytest.param(_decide, id="record_decision"),
])


def _interrupted(act: Callable[[], object]) -> bool:
    """Run `act`; True when the interrupt it raised came through to the caller."""
    try:
        act()
    except KeyboardInterrupt:
        return True
    return False


def _another_connection(path: str, query: str) -> tuple[list[Any], str | None]:
    """What a second connection reads, and why it could not take the write lock (None: it could)."""
    other = sqlite3.connect(path, timeout=0.1, isolation_level=None)
    try:
        rows = other.execute(query).fetchall()
        try:
            other.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            return rows, str(error)
        return rows, None
    finally:
        other.close()


class _InterruptedAfter:
    """A connection whose `statement` runs and is then interrupted."""

    def __init__(self, conn: sqlite3.Connection, statement: str) -> None:
        self._real = conn
        self._statement = statement

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        cursor = self._real.execute(sql, *args)
        if sql == self._statement:
            raise KeyboardInterrupt
        return cursor

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


@every_write
def test_an_interrupted_ledger_write_is_rolled_back(
    write: Callable[[InMemoryFactLedger, str], object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ledger serves only what its file holds, and the next writer is not locked out
    (`red_proofs.toml#fact-ledger-sqlite-interrupt-leaves-the-transaction-open`)."""
    path = str(tmp_path / "ledger.sqlite")
    with SQLiteFactLedger(path, tenant_id=TENANT) as ledger:
        write(ledger, "before")
        persist = ledger._persist_in_transaction

        def interrupt(events: Any) -> None:
            persist(events)
            raise KeyboardInterrupt

        monkeypatch.setattr(ledger, "_persist_in_transaction", interrupt)
        assert _interrupted(lambda: write(ledger, "interrupted"))

        rows, refused = _another_connection(path, "SELECT request_id FROM recall_fact_ledger_events")
        assert (ledger._conn.in_transaction, refused) == (False, None)
        assert [(event.request_id,) for event in ledger.events] == rows == [("before",)]


@every_write
def test_an_interrupt_after_the_commit_does_not_hide_the_committed_event(
    write: Callable[[InMemoryFactLedger, str], object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next write decides over the event that reached the file
    (`red_proofs.toml#fact-ledger-sqlite-interrupt-hides-a-committed-event`)."""
    with SQLiteFactLedger(str(tmp_path / "ledger.sqlite"), tenant_id=TENANT) as ledger:
        write(ledger, "before")
        with monkeypatch.context() as patch:
            patch.setattr(ledger, "_conn", _InterruptedAfter(ledger._conn, "COMMIT"))
            assert _interrupted(lambda: write(ledger, "committed"))
        write(ledger, "after")
        assert sorted(event.request_id for event in ledger.events) == ["after", "before", "committed"]


def test_an_interrupted_card_write_is_rolled_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No card is kept and the next writer is not locked out
    (`red_proofs.toml#fact-ledger-sqlite-interrupt-leaves-the-transaction-open`)."""
    path = str(tmp_path / "cards.sqlite")
    put_cards = provenance_cards._sqlite_put_cards

    def interrupt(*args: Any) -> None:
        put_cards(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(provenance_cards, "_sqlite_put_cards", interrupt)
    with SQLiteEvidenceCardStore(path, tenant_id=TENANT) as store:
        assert _interrupted(lambda: store.put((CARD,)))

        rows, refused = _another_connection(path, "SELECT card_id FROM recall_evidence_cards")
        assert (store._conn.in_transaction, refused) == (False, None)
        assert rows == []
        assert store.resolve(CARD.card_id) is None


def test_an_interrupted_claim_is_rolled_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The event stays pending and the next worker is not locked out
    (`red_proofs.toml#fact-ledger-sqlite-interrupt-leaves-the-transaction-open`)."""
    recorder = InMemoryFactLedger()
    _decide(recorder, "r")
    path = str(tmp_path / "outbox.sqlite")
    outbox = SQLiteMaterializationOutbox(path, tenant_id=TENANT)
    try:
        outbox.enqueue(recorder.events[0])

        def interrupt(_payload: object) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(fact_ledger_local, "_event_from_payload", interrupt)
        assert _interrupted(lambda: outbox.claim(tenant_id=TENANT, now=NOW))

        rows, refused = _another_connection(
            path, "SELECT status, attempts FROM recall_fact_materialization_outbox",
        )
        assert (outbox._conn.in_transaction, refused) == (False, None)
        assert rows == [("pending", 0)]
    finally:
        outbox.close()


def test_an_interrupt_right_after_begin_is_rolled_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The next writer is not locked out (`red_proofs.toml#fact-ledger-sqlite-begin-outside-the-rollback`)."""
    path = str(tmp_path / "cards.sqlite")
    with SQLiteEvidenceCardStore(path, tenant_id=TENANT) as store:
        with monkeypatch.context() as patch:
            patch.setattr(store, "_conn", _InterruptedAfter(store._conn, "BEGIN IMMEDIATE"))
            assert _interrupted(lambda: store.put((CARD,)))

        _, refused = _another_connection(path, "SELECT card_id FROM recall_evidence_cards")
        assert (store._conn.in_transaction, refused) == (False, None)


def test_a_refused_begin_leaves_the_open_transaction_alone(tmp_path: Path) -> None:
    """The caller that opened the transaction still commits its row
    (`red_proofs.toml#fact-ledger-sqlite-refused-begin-rolls-back-the-open-transaction`)."""
    path = str(tmp_path / "shared.sqlite")
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        conn.execute("CREATE TABLE kept (value TEXT)")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO kept VALUES ('outer')")

        refused = None
        try:
            with fact_ledger_local._immediate_transaction(conn):
                pass
        except sqlite3.OperationalError as error:
            refused = str(error)
        assert (refused, conn.in_transaction) == ("cannot start a transaction within a transaction", True)
        assert _another_connection(path, "SELECT value FROM kept") == ([], "database is locked")

        conn.execute("COMMIT")
        assert _another_connection(path, "SELECT value FROM kept") == ([("outer",)], None)
    finally:
        conn.close()


class _AnnouncedLock:
    """A lock that sets `met` when the thread named "second" asks for it."""

    def __init__(self, met: threading.Event) -> None:
        self._lock = threading.RLock()
        self._met = met

    def __enter__(self) -> None:
        if threading.current_thread().name == "second":
            self._met.set()
        self._lock.acquire()

    def __exit__(self, *_: object) -> None:
        self._lock.release()


def _during_a_put(
    store: SQLiteEvidenceCardStore, second: Callable[[], object], monkeypatch: pytest.MonkeyPatch,
    then: Callable[[], None] = lambda: None,
) -> tuple[str | None, list[object]]:
    """Put two cards while another thread runs `second` after the first card, then call `then`.

    The put goes on once `second` has ended or is waiting for the store's lock. Returns why the put
    failed (None: it did not), and what `second` returned or raised.
    """
    met = threading.Event()
    answers: list[object] = []
    put_cards = provenance_cards._sqlite_put_cards

    def run_second() -> None:
        try:
            answers.append(second())
        except sqlite3.Error as error:
            answers.append(str(error))
        finally:
            met.set()

    other = threading.Thread(target=run_second, name="second")

    def put_and_meet(conn: sqlite3.Connection, tenant_id: str, cards: Any) -> None:
        if threading.current_thread() is other:
            put_cards(conn, tenant_id, cards)
            return
        put_cards(conn, tenant_id, cards[:1])
        other.start()
        assert met.wait(30)
        put_cards(conn, tenant_id, cards[1:])
        then()

    monkeypatch.setattr(store, "_lock", _AnnouncedLock(met))
    monkeypatch.setattr(provenance_cards, "_sqlite_put_cards", put_and_meet)
    failed = None
    try:
        store.put((CARD, SECOND_CARD))
    except (sqlite3.Error, KeyboardInterrupt) as error:
        failed = repr(error)
    other.join(30)
    return failed, answers


def test_two_threads_put_cards_one_after_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both batches are stored whole (`red_proofs.toml#fact-ledger-sqlite-card-puts-share-a-transaction`)."""
    with SQLiteEvidenceCardStore(str(tmp_path / "cards.sqlite"), tenant_id=TENANT) as store:
        outcome = _during_a_put(store, lambda: store.put((OTHER_CARD,)), monkeypatch)
        stored = [store.resolve(card.card_id) for card in (CARD, SECOND_CARD, OTHER_CARD)]
        assert (outcome, stored) == ((None, [None]), [CARD, SECOND_CARD, OTHER_CARD])


def test_a_card_is_not_resolved_before_its_put_commits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A card whose put is undone is never served to another thread
    (`red_proofs.toml#fact-ledger-sqlite-card-resolve-reads-an-open-put`)."""

    def interrupt() -> None:
        raise KeyboardInterrupt

    with SQLiteEvidenceCardStore(str(tmp_path / "cards.sqlite"), tenant_id=TENANT) as store:
        outcome = _during_a_put(store, lambda: store.resolve(CARD.card_id), monkeypatch, interrupt)
        assert outcome == ("KeyboardInterrupt()", [None])
