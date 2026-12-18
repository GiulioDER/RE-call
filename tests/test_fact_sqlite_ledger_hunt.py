"""An interrupted write leaves a SQLite fact ledger, outbox or card store as its file says, and unlocked."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import nullcontext, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from recall import fact_ledger_local, provenance_cards
from recall.fact_ledger import (
    FACT_LEDGER_TABLE,
    LEDGER_COLUMNS,
    SQLITE_FACT_LEDGER_DDL,
    SQLiteFactLedger,
    SQLiteMaterializationOutbox,
)
from recall.fact_ledger_records import LEDGER_COLUMN_NAMES, _event_from_payload, _event_to_payload, decode_ledger_row
from recall.lite import LiteStore
from recall.lite.facts import LiteFactLedger
from recall.provenance_cards import SQLiteEvidenceCardStore
from recall.provenance_controller import (
    _PERMIT_SENTINEL,
    EvidenceCardStore,
    FactApplicationPermit,
    FactApplicationRequest,
    InMemoryFactLedger,
    ProvenanceController,
    fact_identity,
)
from recall.types import EvidenceCard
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


@pytest.mark.parametrize("failure", [
    pytest.param(None, id="committed"),
    pytest.param(sqlite3.OperationalError("disk I/O error"), id="rolled_back"),
])
@pytest.mark.parametrize(("write", "read"), [
    pytest.param(_apply, lambda ledger: ledger.current(tenant_id=TENANT, now=NOW), id="current"),
    pytest.param(_apply, lambda ledger: ledger.events, id="events"),
    pytest.param(_decide, lambda ledger: ledger.events, id="events_of_a_decision"),
])
def test_another_thread_reads_only_committed_events(
    write: Callable[[InMemoryFactLedger, str], object], read: Callable[[SQLiteFactLedger], Any],
    failure: sqlite3.Error | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read that meets a write in progress answers what the file holds once the write has ended
    (`red_proofs.toml#fact-ledger-sqlite-current-reads-an-open-write`,
    `red_proofs.toml#fact-ledger-sqlite-events-read-an-open-write`)."""
    path = str(tmp_path / "ledger.sqlite")
    met = threading.Event()
    answers: list[tuple[list[str], list[str]]] = []
    with SQLiteFactLedger(path, tenant_id=TENANT) as ledger:
        persist = ledger._persist_in_transaction

        def read_both() -> None:
            served = [event.request_id for event in read(ledger)]
            rows, _ = _another_connection(path, f"SELECT request_id FROM {FACT_LEDGER_TABLE}")
            answers.append((served, [row[0] for row in rows]))
            met.set()

        other = threading.Thread(target=read_both, name="second", daemon=True)

        def persist_and_meet(events: Any) -> None:
            persist(events)
            other.start()
            assert met.wait(30)
            if failure is not None:
                raise failure

        monkeypatch.setattr(ledger, "_sqlite_lock", _AnnouncedLock(met))
        monkeypatch.setattr(ledger, "_persist_in_transaction", persist_and_meet)
        with suppress(sqlite3.OperationalError):
            write(ledger, "during")
        other.join(30)
        held = [] if failure else ["during"]
        assert answers == [(held, held)]


def test_a_handle_opens_and_first_writes_with_what_the_loader_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first write reads the file again, for what committed while the handle opened
    (`red_proofs.toml#fact-ledger-sqlite-open-copies-the-loader`,
    `red_proofs.toml#fact-ledger-sqlite-open-counts-as-current`)."""
    path = str(tmp_path / "ledger.sqlite")
    with SQLiteFactLedger(path, tenant_id=TENANT) as ledger:
        _decide(ledger, "before")
        (stored,) = ledger.events
    reads = iter([[replace(stored, writer="opened")], [replace(stored, writer="written")]])
    monkeypatch.setattr(SQLiteFactLedger, "_read_events", lambda _: next(reads))
    with SQLiteFactLedger(path, tenant_id=TENANT) as ledger:
        assert [event.writer for event in ledger.events] == ["opened"]
        _decide(ledger, "after")
        assert [event.writer for event in ledger.events] == ["written", "w"]


def _decide_in_a_sqlite_ledger(path: Path, *requests: str) -> None:
    with SQLiteFactLedger(str(path), tenant_id=TENANT) as ledger:
        for request_id in requests:
            _decide(ledger, request_id)


def _decide_in_a_lite_store(path: Path, *requests: str) -> None:
    store = LiteStore(path, dim=8, tenant=TENANT)
    try:
        ledger = LiteFactLedger(store)
        for request_id in requests:
            _decide(ledger, request_id)
    finally:
        store.close()


every_ledger_file = pytest.mark.parametrize("decide", [
    pytest.param(_decide_in_a_sqlite_ledger, id="sqlite"), pytest.param(_decide_in_a_lite_store, id="lite"),
])


def _replace_first_event(path: Path, **new: str) -> tuple[str | None, bool]:
    """Why the file refused an `INSERT OR REPLACE` of its first event with the `new` SQL values
    (None: it did not), and whether its rows are unchanged."""
    columns = ["rowid", "fact_id", *LEDGER_COLUMNS.split(", ")]
    values = {"rowid": "NULL", "writer": "'forged'", **new}
    everything = f"SELECT rowid, * FROM {FACT_LEDGER_TABLE} ORDER BY rowid"
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        before = conn.execute(everything).fetchall()
        refused = None
        try:
            conn.execute(
                f"INSERT OR REPLACE INTO {FACT_LEDGER_TABLE} ({', '.join(columns)}) "
                f"SELECT {', '.join(values.get(name, name) for name in columns)} "
                f"FROM {FACT_LEDGER_TABLE} ORDER BY rowid LIMIT 1"
            )
        except sqlite3.IntegrityError as error:
            refused = str(error)
        return refused, conn.execute(everything).fetchall() == before
    finally:
        conn.close()


REFUSED = ("recall fact ledger is append-only", True)


@every_ledger_file
@pytest.mark.parametrize("new", [
    pytest.param({"request_id": "'other'"}, id="event_id"),
    pytest.param({"event_id": "'evt_other'"}, id="request_id"),
    pytest.param({"event_id": "'evt_other'", "request_id": "'other'", "rowid": "rowid"}, id="rowid"),
])
def test_a_stored_event_cannot_be_replaced(
    tmp_path: Path, decide: Callable[..., None], new: dict[str, str]
) -> None:
    """Whichever key the new row shares with it (`red_proofs.toml#fact-ledger-sqlite-replace-by-event-id`,
    `red_proofs.toml#fact-ledger-sqlite-replace-by-request-id`,
    `red_proofs.toml#fact-ledger-sqlite-replace-by-rowid`); an event with new keys is still appended."""
    path = tmp_path / "ledger.sqlite"
    decide(path, "r1", "r2")
    assert _replace_first_event(path, **new) == REFUSED
    assert _replace_first_event(path, event_id="'evt_new'", request_id="'new'") == (None, False)


def _run(path: Path | str, *statements: str) -> None:
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        for statement in statements:
            conn.execute(statement)
    finally:
        conn.close()


#: What makes a file one of a release that had no such triggers.
OLDER = (
    "DROP TRIGGER IF EXISTS recall_fact_ledger_no_replace",
    "DROP TRIGGER IF EXISTS recall_fact_redactions_no_replace",
)


@every_ledger_file
def test_an_older_file_refuses_a_replaced_event_once_written(
    tmp_path: Path, decide: Callable[..., None]
) -> None:
    """A file made without the trigger gains it with its next event
    (`red_proofs.toml#fact-ledger-sqlite-replace-is-not-watched`,
    `red_proofs.toml#fact-ledger-sqlite-write-adds-no-trigger`,
    `red_proofs.toml#fact-ledger-lite-write-adds-no-trigger`)."""
    path = tmp_path / "ledger.sqlite"
    decide(path, "r1")
    _run(path, *OLDER)
    assert _replace_first_event(path) == (None, False)
    decide(path, "r2")
    assert _replace_first_event(path) == REFUSED


@every_ledger_file
def test_a_first_write_that_fails_leaves_an_older_file_as_it_was(
    tmp_path: Path, decide: Callable[..., None]
) -> None:
    """Neither the event nor the trigger is kept, and the next write adds both
    (`red_proofs.toml#fact-ledger-sqlite-write-commits-the-trigger-first`,
    `red_proofs.toml#fact-ledger-lite-write-commits-the-trigger-first`)."""
    path = tmp_path / "ledger.sqlite"
    decide(path, "r1")
    _run(path, *OLDER, f"CREATE TRIGGER fault AFTER INSERT ON {FACT_LEDGER_TABLE} BEGIN SELECT RAISE(ABORT, 'fault'); END")
    state = (
        f"SELECT request_id FROM {FACT_LEDGER_TABLE} "
        "UNION ALL SELECT name FROM sqlite_master WHERE name = 'recall_fact_ledger_no_replace'"
    )
    refused = None
    try:
        decide(path, "r2")
    except sqlite3.IntegrityError as error:
        refused = str(error)
    assert (refused, _another_connection(str(path), state)) == ("fault", ([("r1",)], None))
    _run(path, "DROP TRIGGER fault")
    decide(path, "r2")
    assert _another_connection(str(path), state) == ([("r1",), ("r2",), ("recall_fact_ledger_no_replace",)], None)


@every_ledger_file
@pytest.mark.parametrize("rowid", [-1, -2, -3])
def test_a_stored_negative_rowid_does_not_stop_the_appends(
    tmp_path: Path, decide: Callable[..., None], rowid: int
) -> None:
    """An older file may hold one (`red_proofs.toml#fact-ledger-sqlite-negative-rowid-blocks-appends`)."""
    path = tmp_path / "ledger.sqlite"
    decide(path, "r0")
    _run(path, *OLDER, "DROP TRIGGER recall_fact_ledger_no_update", f"UPDATE {FACT_LEDGER_TABLE} SET rowid = {rowid}")
    refused = None
    try:
        decide(path, "r1", "r2", "r3")
    except sqlite3.IntegrityError as error:
        refused = str(error)
    rows, _ = _another_connection(str(path), f"SELECT rowid, request_id FROM {FACT_LEDGER_TABLE} ORDER BY rowid")
    assert (refused, rows) == (None, [(rowid + n, f"r{n}") for n in range(4)])


def test_an_older_read_only_ledger_still_opens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its events are listed and an append is refused (`red_proofs.toml#fact-ledger-sqlite-open-adds-the-trigger`).

    SQLite enforces `mode=ro` for root too, which file permissions do not bind.
    """
    path = tmp_path / "ledger.sqlite"
    _decide_in_a_sqlite_ledger(path, "r1")
    _run(path, *OLDER)
    connect = sqlite3.connect
    uri = f"{path.resolve().as_uri()}?mode=ro"
    monkeypatch.setattr(sqlite3, "connect", lambda _, **kwargs: connect(uri, uri=True, **kwargs))
    listed, refused = None, None
    try:
        with SQLiteFactLedger(str(path), tenant_id=TENANT) as ledger:
            listed = [event.request_id for event in ledger.events]
            _decide(ledger, "r2")
    except sqlite3.OperationalError as error:
        refused = str(error)
    assert (listed, refused) == (["r1"], "attempt to write a readonly database")


def test_a_rebuilt_lite_ledger_refuses_a_replaced_event(tmp_path: Path) -> None:
    """The rebuild that admits `withdrawn` keeps the rows, and the next event adds the trigger
    (`red_proofs.toml#fact-ledger-lite-write-adds-no-trigger`)."""
    path = tmp_path / "ledger.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(SQLITE_FACT_LEDGER_DDL.replace(", 'withdrawn'", ""))
    conn.close()
    _decide_in_a_sqlite_ledger(path, "r1")
    _decide_in_a_lite_store(path, "r2")
    conn = sqlite3.connect(path)
    (table,), = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (FACT_LEDGER_TABLE,)).fetchall()
    requests = [row[0] for row in conn.execute(f"SELECT request_id FROM {FACT_LEDGER_TABLE} ORDER BY rowid")]
    conn.close()
    assert ("'withdrawn'" in table, requests) == (True, ["r1", "r2"])
    assert _replace_first_event(path) == REFUSED


def _assert_with(ledger: Any, cards: tuple[EvidenceCard, ...], request_id: str) -> object:
    permit = FactApplicationPermit(
        tenant_id=TENANT, generation_id="g1", request_id=request_id, fact_id=fact_identity(TEA),
        card_ids=tuple(card.card_id for card in cards), _token=_PERMIT_SENTINEL,
    )
    return ledger.apply_assertion(
        tenant_id=TENANT, generation_id="g1", fact=TEA, cards=cards, request_id=request_id, writer="w",
        permit=permit, now=NOW,
    )


def _refuse_with(ledger: Any, cards: tuple[EvidenceCard, ...], request_id: str) -> object:
    return ledger.record_decision(
        tenant_id=TENANT, generation_id="g1", fact=TEA, cards=cards, request_id=request_id, writer="w",
        decision_code="CARD_TAMPERED", now=NOW,
    )


@pytest.fixture(params=["sqlite", "lite"])
def ledger_file(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[tuple[Any, str]]:
    """A SQLite ledger of each kind, and its file."""
    path = tmp_path / "ledger.sqlite"
    opened = (
        SQLiteFactLedger(str(path), tenant_id=TENANT) if request.param == "sqlite"
        else LiteStore(path, dim=8, tenant=TENANT)
    )
    try:
        yield (LiteFactLedger(opened) if isinstance(opened, LiteStore) else opened), str(path)
    finally:
        opened.close()


def test_an_older_ledger_opens_while_another_connection_writes(ledger_file: tuple[Any, str]) -> None:
    """Opening it needs no write lock (`red_proofs.toml#fact-ledger-sqlite-open-adds-the-trigger`,
    `red_proofs.toml#fact-ledger-lite-open-adds-the-trigger`)."""
    ledger, path = ledger_file
    _decide(ledger, "r1")
    _run(path, *OLDER)
    writer = sqlite3.connect(path, isolation_level=None)
    listed, refused = None, None
    try:
        writer.execute("BEGIN IMMEDIATE")
        if isinstance(ledger, LiteFactLedger):
            ledger._store._conn.execute("PRAGMA busy_timeout = 100")
        with (
            nullcontext(LiteFactLedger(ledger._store)) if isinstance(ledger, LiteFactLedger)
            else SQLiteFactLedger(path, tenant_id=TENANT)
        ) as opened:
            listed = [event.request_id for event in opened.events]
    except sqlite3.OperationalError as error:
        refused = str(error)
    finally:
        writer.close()
    assert (listed, refused) == (["r1"], None)


@pytest.mark.parametrize("write", [
    pytest.param(_assert_with, id="apply_assertion"), pytest.param(_refuse_with, id="record_decision"),
])
@pytest.mark.parametrize("whose", [
    pytest.param({"tenant": "other", "generation": "g1"}, id="tenant"),
    pytest.param({"tenant": TENANT, "generation": "g2"}, id="generation"),
])
def test_an_event_takes_no_card_of_another_tenant_or_generation(
    ledger_file: tuple[Any, str], write: Callable[..., object], whose: dict[str, str]
) -> None:
    """Nothing is stored or served, and the request id stays free for the event's own card
    (`red_proofs.toml#fact-ledger-lite-event-takes-a-foreign-card`,
    `red_proofs.toml#fact-ledger-sqlite-event-takes-a-foreign-card`,
    `red_proofs.toml#fact-ledger-sqlite-event-takes-another-tenants-card`,
    `red_proofs.toml#fact-ledger-sqlite-event-takes-another-generations-card`)."""
    ledger, path = ledger_file
    foreign = evidence_card(TEA, chunk="a.md", source="a.md", **whose)
    write(ledger, (SECOND_CARD,), "before")
    before = ledger.events
    refused = None
    try:
        write(ledger, (CARD, foreign), "r")
    except ValueError as error:
        refused = str(error)
    rows, locked = _another_connection(path, f"SELECT request_id FROM {FACT_LEDGER_TABLE}")
    assert (refused, rows, locked) == ("evidence card tenant or generation mismatch", [("before",)], None)
    assert ledger.events == before
    write(ledger, (CARD,), "r")
    assert {event.request_id: event.evidence_cards for event in ledger.events} == {
        "before": (SECOND_CARD,), "r": (CARD,),
    }


@pytest.mark.parametrize("value", [{}, 0, None, "fact_1"], ids=["object", "zero", "null", "text"])
@pytest.mark.parametrize("column", ["supersedes_fact_ids", "evidence_cards"])
def test_a_stored_event_whose_list_is_not_a_list_is_refused(column: str, value: object) -> None:
    """Read as no ids, a damaged successor would give back what it replaced.

    Red proof: red_proofs.toml#fact-ledger-damaged-list-read-as-empty
    """
    ledger = InMemoryFactLedger()
    _apply(ledger, "r")
    payload = _event_to_payload(ledger.events[0])
    assert _event_from_payload(payload) == ledger.events[0]
    damaged = {**payload, column: value}
    row = [
        json.dumps(damaged[name]) if name in ("fact", "evidence_cards", "supersedes_fact_ids") else damaged[name]
        for name in LEDGER_COLUMN_NAMES
    ]
    refusals = []
    for decode in (lambda: decode_ledger_row(row), lambda: _event_from_payload(damaged)):
        try:
            decode()
            refusals.append("read")
        except (AttributeError, TypeError, ValueError) as error:
            refusals.append(str(error))
    assert refusals == [f"a ledger event's {column} must be a JSON list"] * 2
