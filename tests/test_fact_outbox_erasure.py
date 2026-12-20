"""Erasing a fact erases it from the materialization outbox, and nothing queues it again.

An outbox row holds a snapshot of the event and, after a failed delivery, the materializer's error
text, which may quote the fact value. A lite erase reaches the outbox kept in the store's own file.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from recall import fact_ledger, fact_redaction
from recall.fact_events import FactEvent
from recall.fact_ledger import PostgresMaterializationOutbox, SQLiteMaterializationOutbox
from recall.fact_ledger_records import _event_to_payload
from recall.fact_redaction import LiteFactRedactor, PostgresFactRedactor
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import (
    FactApplicationRequest,
    MaterializationRecovery,
    ProvenanceController,
    fact_identity,
)
from recall.schema import controller_grants
from recall.store import PgVectorStore
from recall.types import AtomicFact
from recall.memory_lifecycle import forget_memory, withdraw_memory
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.test_fact_redaction import CITY, DIM, DOOR, GEN, PET, PLATE, REFUSED, Backend, _holds

UNRELATED_ERROR = "TimeoutError: Turin did not answer"
OTHERS_ERROR = "ValueError: 4512 is the code of another fact"


@pytest.fixture
def pg(make_store: Callable[[int], PgVectorStore]) -> Iterator[Backend]:
    tenant = f"outbox-erasure-{uuid4().hex}"
    store = PgVectorStore(TEST_DSN, dim=DIM, table=make_store(DIM).table, tenant=tenant)
    yield Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))
    store.close()


def _fail_delivery(pg: Backend, fact: AtomicFact, name: str, error: str) -> None:
    pg.remember(name)
    assert pg.apply(fact, name, f"r-{name}") == "APPLIED"
    event = next(e for e in pg.ledger().events if e.event_type == "asserted" and e.fact == fact)
    outbox = PostgresMaterializationOutbox(TEST_DSN, tenant_id=pg.tenant)
    outbox.enqueue(event)
    outbox.mark_failed(tenant_id=pg.tenant, event_id=event.event_id, error=error)


def _outbox(pg: Backend) -> list[dict[str, object]]:
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (pg.tenant,))
        rows = conn.execute(
            "SELECT to_jsonb(o) FROM recall_fact_materialization_outbox AS o WHERE tenant_id = %s", (pg.tenant,)
        ).fetchall()
    return [row for (row,) in rows]


def _erase_tenant(pg: Backend) -> None:
    PostgresFactRedactor(TEST_DSN, tenant_id=pg.tenant).redact(everything=True, reason="tenant_erase")


@requires_db
def test_a_forget_erases_every_delivery_error(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-redaction-keeps-the-delivery-error` and
    `red_proofs.toml#fact-ledger-forget-keeps-another-events-delivery-error`."""
    _fail_delivery(pg, DOOR, "a.md", "ValueError: cannot store 4512")
    _fail_delivery(pg, CITY, "k.md", OTHERS_ERROR)
    assert _holds("4512", json.dumps(_outbox(pg)))

    assert forget_memory(pg.store, ["a.md"]).facts_redacted == 1

    rows = _outbox(pg)
    assert len(rows) == 2 and not _holds("4512", json.dumps(rows)), f"the outbox still holds the value: {rows}"
    assert [row["last_error"] for row in rows] == [None, None]


@requires_db
def test_a_tenant_erase_erases_every_delivery_error(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-redaction-keeps-the-delivery-error`."""
    _fail_delivery(pg, DOOR, "a.md", "ValueError: cannot store 4512")
    _fail_delivery(pg, CITY, "k.md", OTHERS_ERROR)

    _erase_tenant(pg)

    rows = _outbox(pg)
    assert len(rows) == 2 and not _holds("4512", json.dumps(rows)), f"the outbox still holds the value: {rows}"


@requires_db
def test_a_second_tenant_erase_erases_an_error_the_first_left(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-empty-erase-keeps-the-delivery-error`."""
    _fail_delivery(pg, DOOR, "a.md", "ValueError: cannot store 4512")
    _erase_tenant(pg)
    (row,) = _outbox(pg)
    # The row as an erase before 2026-12-15 left it: a redacted snapshot beside the old error.
    PostgresMaterializationOutbox(TEST_DSN, tenant_id=pg.tenant).mark_failed(
        tenant_id=pg.tenant, event_id=str(row["event_id"]), error="ValueError: cannot store 4512",
    )
    preview = PostgresFactRedactor(TEST_DSN, tenant_id=pg.tenant).preview()
    assert preview.events_rewritten == 0 and _holds("4512", json.dumps(_outbox(pg)))

    _erase_tenant(pg)

    rows = _outbox(pg)
    assert not _holds("4512", json.dumps(rows)), f"the outbox still holds the value: {rows}"


def _refusal(
    outbox: PostgresMaterializationOutbox | SQLiteMaterializationOutbox, event: FactEvent,
) -> str | None:
    try:
        outbox.enqueue(event)
    except (ValueError, sqlite3.Error) as error:
        return str(error)
    return None


class _Sink:
    """A materializer that records the events it is given."""

    def __init__(self) -> None:
        self.offered: list[str] = []

    def materialize(self, event: FactEvent) -> None:
        self.offered.append(event.event_id)


def _pg_queue(pg: Backend, dsn: str = TEST_DSN) -> PostgresMaterializationOutbox:
    return PostgresMaterializationOutbox(dsn, tenant_id=pg.tenant)


def _apply(pg: Backend, fact: AtomicFact, name: str, links: tuple[str, ...] = ()) -> None:
    pg.remember(name)
    code = pg.apply(fact, name, f"r-{name}", links)
    assert code in ("APPLIED", "DUPLICATE"), code


@requires_db
def test_postgres_refuses_an_event_read_before_the_erase(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-postgres-outbox-queues-an-erased-event`."""
    _apply(pg, DOOR, "a.md")
    stale = pg.ledger().events
    assert forget_memory(pg.store, ["a.md"]).facts_redacted == 1
    sink = _Sink()
    recovery = MaterializationRecovery(tenant_id=pg.tenant, outbox=_pg_queue(pg), materializer=sink)

    refusal = None
    try:
        recovery.reconcile(stale, now=NOW)
    except ValueError as error:
        refusal = str(error)

    rows = json.dumps(_outbox(pg))
    assert refusal is not None and not _holds("4512", rows), f"the erased value was queued again: {rows}"
    assert not _holds("4512", refusal) and stale[0].event_id not in refusal and sink.offered == []
    [redacted] = [event for event in pg.ledger().events if event.event_type == "asserted"]
    assert recovery.reconcile(pg.ledger().events, now=NOW) == 1
    assert sink.offered == [redacted.event_id]


@requires_db
@pytest.mark.parametrize("queued", [False, True], ids=["not-queued", "queued-before"])
def test_postgres_refuses_a_card_erased_under_an_unchanged_event_id(pg: Backend, queued: bool) -> None:
    """The fact stays, for another memo supports it, so only the event's card differs.

    Red proof: `red_proofs.toml#fact-ledger-outbox-ignores-a-changed-ledger-event`."""
    _apply(pg, PET, "a.md")
    _apply(pg, PET, "s.md")
    [stale] = [event for event in pg.ledger().events if event.request_id == "r-a.md"]
    if queued:
        _pg_queue(pg).enqueue(stale)
    forget_memory(pg.store, ["a.md"])
    [fresh] = [event for event in pg.ledger().events if event.request_id == "r-a.md"]
    assert fresh.event_id == stale.event_id and fresh != stale

    refusal = _refusal(_pg_queue(pg), stale)

    assert refusal is not None and "chunk-a.md" not in json.dumps(_outbox(pg)), "the erased card was queued again"
    assert _refusal(_pg_queue(pg), fresh) is None and len(_outbox(pg)) == 1


def _read_asserted(pg: Backend) -> FactEvent:
    _apply(pg, DOOR, "a.md")
    event: FactEvent = pg.ledger().events[0]
    return event


def _read_superseded(pg: Backend) -> FactEvent:
    _apply(pg, DOOR, "a.md")
    _apply(pg, REFUSED, "b.md", (fact_identity(DOOR),))
    event: FactEvent
    [event] = [event for event in pg.ledger().events if event.event_type == "superseded"]
    return event


def _read_superseded_after_an_erase(pg: Backend) -> FactEvent:
    """The fact the event supersedes is erased already; its successor is not."""
    _read_superseded(pg)
    forget_memory(pg.store, ["a.md"])
    event: FactEvent
    [event] = [event for event in pg.ledger().events if event.event_type == "superseded"]
    return event


def _read_retracted(pg: Backend) -> FactEvent:
    _apply(pg, DOOR, "a.md")
    event: FactEvent
    [event] = pg.ledger().retract_forgotten(
        tenant_id=pg.tenant, touched=lambda _card: True, gone=lambda _card: True,
    )
    return event


def _until_done_or_blocked_by(pid: int, work: Future[Any]) -> None:
    with psycopg.connect(TEST_DSN, autocommit=True) as observer:
        deadline = monotonic() + 10
        while not work.done() and observer.execute(
            "SELECT 1 FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))", (pid,)
        ).fetchone() is None:
            assert monotonic() < deadline, f"the work neither finished nor waited for backend {pid}"
            wait([work], timeout=0.02)


@requires_db
@pytest.mark.parametrize("read", [
    pytest.param(_read_asserted, id="asserted"),
    pytest.param(_read_superseded, id="superseded"),
    pytest.param(_read_superseded_after_an_erase, id="superseded-fact-erased"),
    pytest.param(_read_retracted, id="retracted"),
])
def test_an_enqueue_waits_for_the_erase_of_its_fact(
    pg: Backend, monkeypatch: pytest.MonkeyPatch, read: Callable[[Backend], FactEvent],
) -> None:
    """The erase has rewritten its rows and not committed when the enqueue starts.

    Red proof: `red_proofs.toml#fact-ledger-postgres-enqueue-ignores-a-running-erase`,
    `red_proofs.toml#fact-ledger-postgres-enqueue-ignores-the-named-fact` and
    `red_proofs.toml#fact-ledger-postgres-enqueue-ignores-the-superseding-fact`."""
    stale = read(pg)
    rewritten, release = Event(), Event()
    pids: list[int] = []
    rebuild = fact_redaction._rebuild_pg_current_facts

    def paused(conn: Any, tenant_id: str) -> None:
        pids.append(conn.info.backend_pid)
        rewritten.set()
        assert release.wait(30), "the test did not release the erase"
        rebuild(conn, tenant_id)

    monkeypatch.setattr(fact_redaction, "_rebuild_pg_current_facts", paused)
    with ThreadPoolExecutor(2) as pool:
        try:
            erase = pool.submit(_erase_tenant, pg)
            assert rewritten.wait(20), "the erase did not reach its rebuild"
            queued = pool.submit(_refusal, _pg_queue(pg), stale)
            _until_done_or_blocked_by(pids[0], queued)
        finally:
            release.set()
        erase.result(30)
        refusal = queued.result(30)

    rows = _outbox(pg)
    assert refusal is not None and rows == [], f"the enqueue did not wait for the erase: {rows}"
    [fresh] = [event for event in pg.ledger().events if event.event_type == stale.event_type]
    assert _refusal(_pg_queue(pg), fresh) is None


@requires_db
def test_postgres_queues_an_event_of_another_ledger_without_a_redaction(pg: Backend) -> None:
    """An outbox whose ledger is elsewhere finds no row for the event here.

    Red proof: `red_proofs.toml#fact-ledger-postgres-outbox-needs-the-ledger-without-a-redaction`."""
    _apply(pg, DOOR, "a.md")
    event = replace(pg.ledger().events[0], event_id=f"evt_{uuid4().hex}")
    refusal = _refusal(_pg_queue(pg), event)
    assert refusal is None, f"an event of another ledger was refused: {refusal}"
    assert [row["event_id"] for row in _outbox(pg)] == [event.event_id]


@requires_db
def test_postgres_queues_a_held_event_after_an_unrelated_erase(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-postgres-outbox-finds-no-ledger-event`."""
    _apply(pg, DOOR, "a.md")
    _apply(pg, CITY, "k.md")
    [event] = [event for event in pg.ledger().events if event.fact == CITY]
    assert forget_memory(pg.store, ["a.md"]).facts_redacted == 1
    refusals = [_refusal(_pg_queue(pg), event) for _ in range(2)]
    assert refusals == [None, None], f"an event the ledger holds was refused: {refusals}"
    assert [row["event_id"] for row in _outbox(pg)] == [event.event_id]


@requires_db
def test_a_controller_still_delivers_after_an_unrelated_erase(pg: Backend) -> None:
    """The ledger's append and its enqueue share one transaction and one conflict key lock.

    Red proof: `red_proofs.toml#fact-ledger-postgres-outbox-finds-no-ledger-event`."""
    _apply(pg, DOOR, "a.md")
    assert forget_memory(pg.store, ["a.md"]).facts_redacted == 1
    card = evidence_card(CITY, tenant=pg.tenant, generation=GEN, chunk="chunk-k.md", source="k.md")
    pg.cards.put((card,))
    sink = _Sink()
    decision = ProvenanceController(
        tenant_id=pg.tenant, generation_id=GEN, cards=pg.cards, ledger=pg.ledger(), materializer=sink,
        materialization_outbox=_pg_queue(pg), source_digest_for=lambda _card: "digest", now=lambda: NOW,
        writer="outbox-erasure-test",
    ).apply_fact(FactApplicationRequest(CITY, (card.card_id,), "r-city"))
    assert decision.code == "APPLIED" and decision.event is not None, f"the fact was refused: {decision.code}"
    assert sink.offered == [decision.event.event_id]


@pytest.fixture
def writer_role(pg: Backend) -> Iterator[str]:
    """A fact writer whose grants predate migration 0029, which made the redactions table."""
    role = f"outbox_writer_{uuid4().hex[:12]}"
    with psycopg.connect(TEST_DSN, autocommit=True) as admin:
        admin.execute(f"CREATE ROLE {role}")
        try:
            for statement in controller_grants(role):
                admin.execute(statement)
            admin.execute(f"REVOKE ALL ON recall_fact_redactions FROM {role}")
            yield role
        finally:
            admin.execute(f"DROP OWNED BY {role}")
            admin.execute(f"DROP ROLE {role}")


@requires_db
@pytest.mark.parametrize("missing", ["grant", "table"])
def test_an_outbox_that_cannot_read_the_redactions_queues(
    pg: Backend, writer_role: str, monkeypatch: pytest.MonkeyPatch, missing: str,
) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-postgres-outbox-needs-the-redactions-grant` and
    `red_proofs.toml#fact-ledger-postgres-outbox-needs-the-redactions-table`."""
    _apply(pg, DOOR, "a.md")
    [event] = pg.ledger().events
    dsn = TEST_DSN
    if missing == "grant":
        dsn = make_conninfo(TEST_DSN, options=f"-c role={writer_role}")
    else:
        monkeypatch.setattr(fact_ledger, "FACT_REDACTIONS_TABLE", "recall_no_redactions_table")
    failure = None
    try:
        _pg_queue(pg, dsn).enqueue(event)
    except psycopg.Error as error:
        failure = repr(error)
    assert failure is None, f"the outbox needs the redactions table: {failure}"
    assert [row["event_id"] for row in _outbox(pg)] == [event.event_id]


# ------------------------------------------------------------------ a lite store and its own outbox

#: The delete trigger of a file made by 0.18.0 or earlier.
OLD_DELETE_TRIGGER = """CREATE TRIGGER recall_fact_materialization_no_delete
    BEFORE DELETE ON recall_fact_materialization_outbox
    BEGIN SELECT RAISE(ABORT, 'recall materialization outbox is append-only history'); END"""
QUEUE_ROW = (
    "INSERT INTO recall_fact_materialization_outbox (event_id, tenant_id, event, status, created_at, updated_at) "
    "VALUES ('{0}', 't', {1}, 'pending', '2026-10-12T12:00:00+00:00', '2026-10-12T12:00:00+00:00')"
)


@pytest.fixture
def lite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Backend]:
    """A lite store. Some SQLite builds zero freed bytes by default; here only code that asks does."""
    connect = sqlite3.connect

    def unzeroed(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = connect(*args, **kwargs)
        conn.execute("PRAGMA secure_delete = OFF")
        return conn

    monkeypatch.setattr(sqlite3, "connect", unzeroed)
    store = LiteStore(tmp_path / "memory.db", dim=DIM, tenant="t")
    yield Backend("lite", store, "t", LiteEvidenceCardStore(store))
    store.close()


def _queue(lite: Backend, tenant: str = "t") -> SQLiteMaterializationOutbox:
    return SQLiteMaterializationOutbox(str(lite.store.path), tenant_id=tenant)


def _sql(path: object, *statements: str) -> list[dict[str, Any]]:
    """The outbox rows after `statements`, read on a connection of their own."""
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.text_factory = lambda raw: raw.decode("utf-8", "replace")
    try:
        for statement in statements:
            conn.execute(statement)
        return [dict(row) for row in conn.execute("SELECT * FROM recall_fact_materialization_outbox")]
    finally:
        conn.close()


def _event(lite: Backend, name: str) -> FactEvent:
    event: FactEvent
    [event] = [event for event in lite.ledger().events if event.request_id == f"r-{name}"]
    return event


def _queue_fact(lite: Backend, fact: AtomicFact, name: str, links: tuple[str, ...] = ()) -> FactEvent:
    _apply(lite, fact, name, links)
    event = _event(lite, name)
    with _queue(lite) as outbox:
        outbox.enqueue(event)
    return event


def _erase(lite: Backend, name: str | None) -> str | None:
    """Forget `name`, or erase the tenant for None; return the failure, or None."""
    try:
        with lite.store.erasing():
            LiteFactRedactor(lite.store).redact(
                erased=lambda memo: memo == name, everything=name is None,
                reason="tenant_erase" if name is None else "forget",
            )
    except (TypeError, ValueError, sqlite3.Error) as error:
        return repr(error)
    return None


def _erase_as_before(lite: Backend, name: str) -> None:
    """Forget `name` as 0.18.0 and earlier did: the outbox keeps its events as queued."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(LiteFactRedactor, "_drop_erased_deliveries", lambda *_a, **_k: None, raising=False)
        assert forget_memory(lite.store, [name]).facts_redacted >= 0


def _reconcile(lite: Backend) -> tuple[list[str], str | None]:
    """The ids delivered after queueing every event the ledger holds now, and the failure or None."""
    sink = _Sink()
    with _queue(lite) as outbox:
        try:
            MaterializationRecovery(tenant_id="t", outbox=outbox, materializer=sink).reconcile(lite.ledger().events)
        except ValueError as error:
            return sink.offered, str(error)
    return sink.offered, None


@pytest.mark.parametrize("name", ["a.md", None], ids=["forget", "tenant-erase"])
@pytest.mark.parametrize("old_file", [False, True], ids=["new-file", "old-file"])
def test_a_lite_erase_drops_the_delivery_of_its_fact(lite: Backend, name: str | None, old_file: bool) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-lite-redaction-skips-the-outbox`,
    `red_proofs.toml#fact-ledger-lite-redaction-meets-the-old-delete-trigger`,
    `red_proofs.toml#fact-ledger-lite-forget-drops-every-delivery`,
    `red_proofs.toml#fact-ledger-redaction-clears-another-tenants-delivery-error` and
    `red_proofs.toml#fact-ledger-lite-redaction-drops-another-tenants-delivery`."""
    door, city = _queue_fact(lite, DOOR, "a.md"), _queue_fact(lite, CITY, "k.md")
    with _queue(lite) as outbox, _queue(lite, "other") as other:
        other.enqueue(replace(door, event_id="evt_other", tenant_id="other"))
        other.mark_failed(tenant_id="other", event_id="evt_other", error=UNRELATED_ERROR)
        for event, error in ((door, "ValueError: cannot store 4512"), (city, UNRELATED_ERROR)):
            outbox.mark_failed(tenant_id="t", event_id=event.event_id, error=error)
        [flying, _] = sorted(outbox.claim(tenant_id="t"), key=lambda event: event.event_id != door.event_id)
    before = {row["event_id"]: row for row in _sql(lite.store.path)}
    if old_file:
        _sql(
            lite.store.path, "DROP TRIGGER IF EXISTS recall_fact_materialization_delete_in_redaction",
            "DROP TRIGGER IF EXISTS recall_fact_materialization_no_delete", OLD_DELETE_TRIGGER,
        )

    failure = _erase(lite, name)

    assert failure is None, f"the erase failed: {failure}"
    rows = {row["event_id"]: row for row in _sql(lite.store.path)}
    kept = {"evt_other": before["evt_other"]}
    if name is not None:
        kept[city.event_id] = {**before[city.event_id], "last_error": SQLiteMaterializationOutbox.ERASED_IN_DELIVERY}
    assert rows == kept, f"the outbox holds other rows: {rows}"
    with _queue(lite) as outbox:
        lost = None
        try:
            outbox.mark_applied(tenant_id="t", event_id=door.event_id, lease_token=flying.lease_token)
        except ValueError as error:
            lost = str(error)
        assert lost == "outbox lease lost", f"a delivery in flight during the erase ended as: {lost}"
    offered, failure = _reconcile(lite)
    [redacted] = [e for e in lite.ledger().events if e.event_type == "asserted" and e.evidence_cards[0].source == "a.md"]
    assert failure is None and redacted.event_id in offered and door.event_id not in offered


def test_a_lite_erase_zeroes_the_rows_a_delivery_moved(lite: Backend) -> None:
    """An error text makes the row longer, so SQLite writes it elsewhere on its page.

    Red proof: `red_proofs.toml#fact-ledger-sqlite-outbox-leaves-freed-bytes`."""
    door = _queue_fact(lite, DOOR, "a.md")
    with _queue(lite) as outbox:
        for number in range(6):
            outbox.enqueue(replace(door, event_id=f"evt_{number}", fact=CITY, evidence_cards=()))
        outbox.mark_failed(tenant_id="t", event_id=door.event_id, error="x" * 100)

    assert _erase(lite, "a.md") is None

    assert not _holds("4512", lite.file_bytes()), "the value is still in the file's bytes"


def _left_raw(lite: Backend) -> None:
    _queue_fact(lite, DOOR, "a.md")
    _erase_as_before(lite, "a.md")


def _left_card(lite: Backend) -> None:
    """PET stays, for s.md states it too, and its queued event keeps a.md's card."""
    _apply(lite, PET, "s.md")
    _queue_fact(lite, PET, "a.md")
    _erase_as_before(lite, "a.md")


def _left_superseded_id(lite: Backend) -> None:
    """The successor keeps its event id; only the fact id it supersedes changed."""
    _apply(lite, DOOR, "a.md")
    _queue_fact(lite, REFUSED, "s.md", ("a.md",))
    _erase_as_before(lite, "a.md")


def _other_superseded_count(lite: Backend, *, applied: bool = False) -> None:
    """An event of the ledger's id, queued from another ledger file with one superseded fact more."""
    _apply(lite, PLATE, "s.md")
    event = _event(lite, "s.md")
    with _queue(lite) as outbox:
        outbox.enqueue(replace(event, supersedes_fact_ids=(fact_identity(DOOR),)))
        if applied:
            outbox.mark_applied(tenant_id="t", event_id=event.event_id)
    _left_raw(lite)


def _applied_superseded_count(lite: Backend) -> None:
    _other_superseded_count(lite, applied=True)


def _damaged_payload(lite: Backend) -> None:
    """A queued payload that is neither UTF-8 nor JSON, under an id the ledger holds."""
    _apply(lite, PLATE, "s.md")
    event = _event(lite, "s.md")
    _left_raw(lite)
    _sql(lite.store.path, QUEUE_ROW.format(event.event_id, "CAST(X'FF2034353132' AS TEXT)"))


#: A queued event whose id is not UTF-8.
DAMAGED_ID = QUEUE_ROW.replace("'{0}'", "CAST(X'FF34353132' AS TEXT)").format(None, "'{}'")


def _damaged_id(lite: Backend) -> None:
    _left_raw(lite)
    _sql(lite.store.path, DAMAGED_ID)


def _no_id(lite: Backend) -> None:
    _left_raw(lite)
    _sql(lite.store.path, QUEUE_ROW.replace("'{0}'", "NULL").format(None, "'{}'"))


@pytest.mark.parametrize("name", ["a.md", "s.md", "k.md", "none.md", None], ids=[
    "same-forget", "its-memo", "another-memo", "no-memo", "tenant-erase",
])
@pytest.mark.parametrize("leave", [
    _left_raw, _left_card, _left_superseded_id, _other_superseded_count, _applied_superseded_count, _damaged_payload,
    _damaged_id, _no_id,
])
def test_the_next_lite_erase_heals_the_outbox(
    lite: Backend, leave: Callable[[Backend], None], name: str | None,
) -> None:
    """Whatever an earlier erase left queued, the next one leaves only events the ledger holds.

    Red proof: `red_proofs.toml#fact-ledger-lite-empty-redaction-skips-the-outbox`,
    `red_proofs.toml#fact-ledger-lite-empty-redaction-keeps-its-session`,
    `red_proofs.toml#fact-ledger-lite-redaction-keeps-a-changed-event`,
    `red_proofs.toml#fact-ledger-lite-redaction-stops-at-a-damaged-id`,
    `red_proofs.toml#fact-ledger-lite-redaction-stops-at-a-null-id` and
    `red_proofs.toml#fact-ledger-lite-redaction-stops-at-a-damaged-payload`."""
    _apply(lite, CITY, "k.md")
    leave(lite)
    assert _sql(lite.store.path) != []

    failure = _erase(lite, name)

    assert failure is None, f"the erase failed: {failure}"
    rows = _sql(lite.store.path)
    assert rows == [], f"the outbox still holds an event the ledger does not: {rows}"
    assert lite.store._metadata_values("SELECT * FROM recall_redaction_session") == [], "the session stayed open"
    offered, failure = _reconcile(lite)
    asserted = {event.event_id for event in lite.ledger().events if event.event_type == "asserted"}
    assert failure is None and set(offered) == asserted, f"the recovery failed: {failure}"


@pytest.mark.parametrize("remove", [forget_memory, withdraw_memory])
def test_a_repeated_forget_heals_the_outbox(lite: Backend, remove: Callable[..., Any]) -> None:
    """The memo is gone already, and the repeat still reaches the outbox.

    Red proof: `red_proofs.toml#fact-ledger-lite-empty-redaction-skips-the-outbox`."""
    _left_raw(lite)
    result = remove(lite.store, ["a.md"])
    rows = _sql(lite.store.path)
    assert result.facts_redacted == 0 and rows == [], f"the outbox still holds the erased event: {rows}"


def test_an_erase_passes_a_ledger_row_that_does_not_decode(lite: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-sqlite-ledger-event-must-decode`."""
    _left_raw(lite)
    _queue_fact(lite, CITY, "k.md")
    _sql(
        lite.store.path, "DROP TRIGGER recall_fact_ledger_no_update",
        "UPDATE recall_fact_ledger_events SET created_at = 'damaged' WHERE request_id = 'r-k.md'",
    )

    failure = _erase(lite, "a.md")

    assert failure is None and _sql(lite.store.path) == [], f"the erase stopped at a damaged row: {failure}"


def test_a_second_lite_tenant_erase_clears_an_error_and_records_nothing(lite: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-lite-tenant-erase-keeps-the-delivery-error`."""
    _apply(lite, DOOR, "a.md")
    assert _erase(lite, None) is None
    offered, failure = _reconcile(lite)
    assert failure is None and len(offered) == 1
    with _queue(lite) as outbox:
        outbox.mark_failed(tenant_id="t", event_id=offered[0], error="ValueError: cannot store 4512")

    assert _erase(lite, None) is None

    [row] = _sql(lite.store.path)
    assert (row["event_id"], row["status"], row["last_error"]) == (offered[0], "failed", None)
    assert len(lite.store._metadata_values("SELECT * FROM recall_fact_redactions")) == 1


@pytest.mark.parametrize("left", [False, True], ids=["first-forget", "left-by-an-older-erase"])
def test_a_lite_forget_erases_every_delivery_error(lite: Backend, left: bool) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-lite-forget-keeps-another-events-delivery-error` and
    `red_proofs.toml#fact-ledger-lite-dropped-delivery-keeps-another-events-error`."""
    if left:
        _left_raw(lite)
    else:
        _apply(lite, DOOR, "a.md")
    city = _queue_fact(lite, CITY, "k.md")
    with _queue(lite) as outbox:
        outbox.mark_failed(tenant_id="t", event_id=city.event_id, error=OTHERS_ERROR)

    assert _erase(lite, "a.md") is None

    [row] = _sql(lite.store.path)
    assert (row["event_id"], row["status"], row["last_error"]) == (city.event_id, "failed", None)


@pytest.mark.parametrize(("earlier", "name", "kept"), [
    (False, "a.md", True), (True, "k.md", False), (False, None, False),
], ids=["first-forget", "later-forget", "tenant-erase"])
def test_only_a_first_forget_keeps_an_event_of_another_ledger(
    lite: Backend, earlier: bool, name: str | None, kept: bool,
) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-lite-first-forget-drops-a-foreign-event`,
    `red_proofs.toml#fact-ledger-lite-later-forget-keeps-an-unknown-event` and
    `red_proofs.toml#fact-ledger-sqlite-outbox-needs-the-ledger-without-a-redaction`."""
    _apply(lite, DOOR, "a.md")
    _apply(lite, CITY, "k.md")
    with _queue(lite) as outbox:
        refusal = _refusal(outbox, replace(lite.ledger().events[0], event_id="evt_foreign", fact=PLATE))
    assert refusal is None, f"an event of another ledger was refused: {refusal}"
    before = _sql(lite.store.path)
    if earlier:
        _erase_as_before(lite, "a.md")

    assert _erase(lite, name) is None

    rows = _sql(lite.store.path)
    assert rows == (before if kept else []), f"the erase left: {rows}"


def _pass_with_an_erase(
    outbox: PostgresMaterializationOutbox | SQLiteMaterializationOutbox, tenant: str,
    door: FactEvent, city: FactEvent, erase: Callable[[], object], *, fails: bool,
) -> None:
    """Deliver both events while `erase` takes `door`, claimed with `city`, from the outbox."""

    class Erasing(_Sink):
        def materialize(self, event: FactEvent) -> None:
            super().materialize(event)
            if event.event_id == door.event_id:
                erase()
                if fails:
                    raise OSError("offline")

    sink = Erasing()
    failure, delivered = None, 0
    try:
        delivered = MaterializationRecovery(tenant_id=tenant, outbox=outbox, materializer=sink).run_once()
    except ValueError as error:
        failure = str(error)
    assert (failure, delivered) == (None, 1), f"the pass ended after {len(sink.offered)} events: {failure}"
    assert sorted(sink.offered) == sorted([door.event_id, city.event_id])
    assert (outbox.status(door.event_id), outbox.status(city.event_id)) == (None, "applied")


during_a_pass = pytest.mark.parametrize("fails", [False, True], ids=["delivered", "refused"])


@during_a_pass
def test_an_erase_during_a_delivery_pass_skips_only_its_event(lite: Backend, fails: bool) -> None:
    """Red proof: `red_proofs.toml#materialization-pass-stops-at-an-erased-event`."""
    door, city = _queue_fact(lite, DOOR, "a.md"), _queue_fact(lite, CITY, "k.md")
    with _queue(lite) as outbox:
        _pass_with_an_erase(outbox, "t", door, city, lambda: _erase(lite, "a.md"), fails=fails)


@requires_db
@during_a_pass
def test_a_postgres_erase_during_a_delivery_pass_skips_only_its_event(pg: Backend, fails: bool) -> None:
    """Red proof: `red_proofs.toml#materialization-pass-stops-at-an-erased-event`."""
    _apply(pg, DOOR, "a.md")
    _apply(pg, CITY, "k.md")
    outbox = _pg_queue(pg)
    door, city = _event(pg, "a.md"), _event(pg, "k.md")
    for event in (door, city):
        outbox.enqueue(event)
    _pass_with_an_erase(outbox, pg.tenant, door, city, lambda: forget_memory(pg.store, ["a.md"]), fails=fails)


def _offered_around_an_erase(
    outbox: PostgresMaterializationOutbox | SQLiteMaterializationOutbox, tenant: str, erase: Callable[[], object],
) -> tuple[int, int]:
    """Erase while the first claimed event is delivered: (events offered, events counted)."""

    class Erasing(_Sink):
        def materialize(self, event: FactEvent) -> None:
            super().materialize(event)
            if len(self.offered) == 1:
                erase()

    sink = Erasing()
    delivered = MaterializationRecovery(tenant_id=tenant, outbox=outbox, materializer=sink).run_once()
    return len(sink.offered), delivered


def test_a_claimed_event_erased_before_its_turn_is_not_delivered(lite: Backend) -> None:
    """Red proof: `red_proofs.toml#materialization-pass-delivers-an-event-erased-since-the-claim`."""
    _queue_fact(lite, DOOR, "a.md")
    _queue_fact(lite, CITY, "k.md")
    with _queue(lite) as outbox:
        around = _offered_around_an_erase(outbox, "t", lambda: _erase(lite, None))
    assert around == (1, 0), f"(offered, counted): {around}"


@requires_db
def test_a_claimed_postgres_event_erased_before_its_turn_is_not_delivered(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#materialization-pass-delivers-an-event-erased-since-the-claim`."""
    _apply(pg, DOOR, "a.md")
    _apply(pg, CITY, "k.md")
    outbox = _pg_queue(pg)
    for name in ("a.md", "k.md"):
        outbox.enqueue(_event(pg, name))
    around = _offered_around_an_erase(outbox, pg.tenant, lambda: _erase_tenant(pg))
    assert around == (1, 0), f"(offered, counted): {around}"


def _queue_shared_fact(
    backend: Backend, outbox: PostgresMaterializationOutbox | SQLiteMaterializationOutbox, *, tried: bool = True,
) -> FactEvent:
    """Queue `CITY`, then `PET` with the card of `a.md`, which also states `DOOR`; `s.md` supports `PET` too.

    `tried` gives `PET` a failed delivery."""
    _apply(backend, CITY, "k.md")
    backend.remember("a.md")
    card = replace(
        evidence_card(PET, tenant=backend.tenant, generation=GEN, chunk="chunk-a.md", source="a.md"),
        card_id="", structured_facts=(PET, DOOR),
    )
    backend.cards.put((card,))
    decision = ProvenanceController(
        tenant_id=backend.tenant, generation_id=GEN, cards=backend.cards, ledger=backend.ledger(),
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="redaction-test",
    ).apply_fact(FactApplicationRequest(PET, (card.card_id,), "r-a.md"))
    assert str(decision.code) == "APPLIED"
    _apply(backend, PET, "s.md")
    shared = _event(backend, "a.md")
    for event in (_event(backend, "k.md"), shared):
        outbox.enqueue(event)
    if not tried:
        return shared
    # One attempt more, so a pass claims it after CITY.
    [tried] = outbox.claim(tenant_id=backend.tenant, event_id=shared.event_id)
    outbox.mark_failed(
        tenant_id=backend.tenant, event_id=shared.event_id, error="offline", lease_token=tried.lease_token,
    )
    return shared


class _EventSink:
    """Keeps the events it is given, and calls `during` while the first is delivered."""

    def __init__(self, during: Callable[[], object]) -> None:
        self.events: list[FactEvent] = []
        self.during = during

    def materialize(self, event: FactEvent) -> None:
        self.events.append(event)
        if len(self.events) == 1:
            self.during()

    def text(self) -> str:
        return json.dumps([_event_to_payload(event) for event in self.events])


@requires_db
def test_a_card_erased_after_the_claim_is_delivered_redacted(pg: Backend) -> None:
    """The event stays, for `s.md` supports its fact, and the erased card also stated the door code.

    Red proof: `red_proofs.toml#materialization-pass-delivers-the-claimed-copy`."""
    outbox = _pg_queue(pg)
    shared = _queue_shared_fact(pg, outbox)
    sink = _EventSink(lambda: forget_memory(pg.store, ["a.md"]))

    delivered = MaterializationRecovery(tenant_id=pg.tenant, outbox=outbox, materializer=sink).run_once()

    assert not _holds("4512", sink.text()), f"the erased door code was delivered: {sink.text()}"
    assert "chunk-a.md" not in sink.text()
    assert [event.event_id for event in sink.events][1:] == [shared.event_id]
    assert (delivered, outbox.status(shared.event_id)) == (2, "applied")


class _Refusing:
    """A materializer that calls `during` while it holds `event_id`, then refuses it quoting the door code."""

    def __init__(self, event_id: str, during: Callable[[], object]) -> None:
        self.event_id = event_id
        self.during = during
        self.offers = 0

    def materialize(self, event: FactEvent) -> None:
        if event.event_id == self.event_id:
            self.offers += 1
            self.during()
            raise ValueError("cannot store 4512")


def _row(pg: Backend, event_id: str) -> dict[str, object]:
    [row] = [row for row in _outbox(pg) if row["event_id"] == event_id]
    return row


@requires_db
@pytest.mark.parametrize("tried", [False, True], ids=["first-delivery", "after-a-failure"])
def test_an_error_raised_after_the_erase_of_its_card_is_not_recorded(pg: Backend, tried: bool) -> None:
    """The event stays, for `s.md` supports its fact, so the refused delivery is recorded on its row.

    Red proof: `red_proofs.toml#fact-ledger-redaction-leaves-a-delivery-in-flight-unmarked`,
    `red_proofs.toml#fact-ledger-redaction-marks-only-a-delivery-that-failed-before` and
    `red_proofs.toml#fact-ledger-postgres-outbox-records-an-error-about-an-erased-card`."""
    outbox = _pg_queue(pg)
    shared = _queue_shared_fact(pg, outbox, tried=tried)
    refusing = _Refusing(shared.event_id, lambda: forget_memory(pg.store, ["a.md"]))

    MaterializationRecovery(tenant_id=pg.tenant, outbox=outbox, materializer=refusing).run_once()

    row = _row(pg, shared.event_id)
    assert (refusing.offers, row["status"], row["lease_token"]) == (1, "failed", None)
    assert not _holds("4512", json.dumps(row)), f"the outbox holds the erased door code: {row}"


@requires_db
def test_a_delivery_after_the_erase_records_its_own_error(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-postgres-outbox-claim-keeps-the-erase-note`."""
    outbox = _pg_queue(pg)
    shared = _queue_shared_fact(pg, outbox)
    refusing = _Refusing(shared.event_id, lambda: forget_memory(pg.store, ["a.md"]))
    recovery = MaterializationRecovery(tenant_id=pg.tenant, outbox=outbox, materializer=refusing)
    recovery.run_once()

    refusing.during = lambda: None
    recovery.run_once()

    assert (refusing.offers, _row(pg, shared.event_id)["last_error"]) == (2, "ValueError: cannot store 4512")


@requires_db
def test_a_delivery_that_succeeds_after_the_erase_records_no_error(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-postgres-outbox-applied-keeps-the-erase-note`."""
    outbox = _pg_queue(pg)
    shared = _queue_shared_fact(pg, outbox, tried=False)

    class Erasing(_Sink):
        def materialize(self, event: FactEvent) -> None:
            super().materialize(event)
            if event.event_id == shared.event_id:
                forget_memory(pg.store, ["a.md"])

    MaterializationRecovery(tenant_id=pg.tenant, outbox=outbox, materializer=Erasing()).run_once()

    row = _row(pg, shared.event_id)
    assert (row["status"], row["last_error"]) == ("applied", None)


@requires_db
def test_an_erase_withholds_the_error_of_another_delivery_in_flight(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-forget-keeps-another-events-delivery-error`."""
    _apply(pg, DOOR, "a.md")
    _apply(pg, CITY, "k.md")
    outbox = _pg_queue(pg)
    city = _event(pg, "k.md")
    outbox.enqueue(city)
    [held] = outbox.claim(tenant_id=pg.tenant, event_id=city.event_id)

    assert forget_memory(pg.store, ["a.md"]).facts_redacted == 1
    outbox.mark_failed(
        tenant_id=pg.tenant, event_id=city.event_id, error=OTHERS_ERROR, lease_token=held.lease_token,
    )

    assert _row(pg, city.event_id)["last_error"] == outbox.ERASED_IN_DELIVERY


@requires_db
def test_a_delivery_run_before_the_erase_commits_leaves_no_error_quoting_the_value(
    pg: Backend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The event never failed and waits when the erase clears the errors.

    Red proof: `red_proofs.toml#fact-ledger-redaction-leaves-a-waiting-delivery-unlocked`."""
    _apply(pg, DOOR, "a.md")
    _apply(pg, CITY, "k.md")
    outbox = _pg_queue(pg)
    city = _event(pg, "k.md")
    outbox.enqueue(city)
    recovery = MaterializationRecovery(
        tenant_id=pg.tenant, outbox=outbox, materializer=_Refusing(city.event_id, lambda: None),
    )
    clear = fact_redaction._clear_delivery_errors
    delivered: list[int] = []

    def clear_then_deliver(conn: Any, tenant_id: str, mark: str) -> None:
        clear(conn, tenant_id, mark)
        delivered.append(recovery.run_once())

    monkeypatch.setattr(fact_redaction, "_clear_delivery_errors", clear_then_deliver)
    assert forget_memory(pg.store, ["a.md"]).facts_redacted == 1

    error = _row(pg, city.event_id)["last_error"]
    assert delivered == [0] and "4512" not in str(error), f"the outbox holds the erased value: {error}"


@requires_db
def test_a_delivery_ends_while_an_erase_rebuilds_the_current_facts(
    pg: Backend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The erase does not hold the row of an event it does not rewrite while it rebuilds.

    Red proof: `red_proofs.toml#fact-ledger-redaction-holds-every-delivery-for-the-rebuild`."""
    _apply(pg, DOOR, "a.md")
    _apply(pg, CITY, "k.md")
    outbox = PostgresMaterializationOutbox(TEST_DSN, tenant_id=pg.tenant, statement_timeout_ms=1500)
    city = _event(pg, "k.md")
    outbox.enqueue(city)
    [held] = outbox.claim(tenant_id=pg.tenant, event_id=city.event_id)
    rebuild = fact_redaction._rebuild_pg_current_facts
    outcomes: list[str] = []

    def deliver_then_rebuild(conn: Any, tenant_id: str) -> None:
        try:
            outbox.mark_applied(tenant_id=pg.tenant, event_id=city.event_id, lease_token=held.lease_token)
            outcomes.append("applied")
        except psycopg.errors.QueryCanceled as error:
            outcomes.append(repr(error))
        rebuild(conn, tenant_id)

    monkeypatch.setattr(fact_redaction, "_rebuild_pg_current_facts", deliver_then_rebuild)
    assert forget_memory(pg.store, ["a.md"]).facts_redacted == 1

    assert outcomes == ["applied"], f"the delivery waited for the erase: {outcomes}"
    assert _row(pg, city.event_id)["status"] == "applied"


@requires_db
def test_an_erase_withholds_the_error_of_a_claim_not_committed_yet(
    pg: Backend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-redaction-leaves-a-waiting-delivery-unlocked`."""
    _apply(pg, DOOR, "a.md")
    _apply(pg, CITY, "k.md")
    outbox = _pg_queue(pg)
    city = _event(pg, "k.md")
    outbox.enqueue(city)
    with ThreadPoolExecutor(1) as pool, outbox._connect() as conn:
        with conn.transaction():
            with monkeypatch.context() as patch:
                patch.setattr(outbox._connections, "borrow", lambda: nullcontext(conn))
                [held] = outbox.claim(tenant_id=pg.tenant, event_id=city.event_id)
            erase = pool.submit(forget_memory, pg.store, ["a.md"])
            _until_done_or_blocked_by(conn.info.backend_pid, erase)
        assert erase.result(30).facts_redacted == 1
    outbox.mark_failed(
        tenant_id=pg.tenant, event_id=city.event_id, error=OTHERS_ERROR, lease_token=held.lease_token,
    )

    assert _row(pg, city.event_id)["last_error"] == outbox.ERASED_IN_DELIVERY


@requires_db
def test_an_erase_does_not_rewrite_a_waiting_event_without_an_error(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-redaction-rewrites-every-waiting-delivery`."""
    _apply(pg, DOOR, "a.md")
    _apply(pg, CITY, "k.md")
    _pg_queue(pg).enqueue(_event(pg, "k.md"))

    def versions() -> list[tuple[Any, ...]]:
        with _pg_queue(pg)._connect() as conn:
            return conn.execute(
                "SELECT ctid::text, xmin::text FROM recall_fact_materialization_outbox WHERE tenant_id = %s", (pg.tenant,)
            ).fetchall()

    before = versions()
    assert forget_memory(pg.store, ["a.md"]).facts_redacted == 1

    after = versions()
    assert len(before) == 1 and after == before, f"the erase rewrote the waiting event: {before}, then {after}"


def test_a_lite_error_of_another_delivery_in_flight_is_withheld_once(lite: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-sqlite-outbox-records-an-error-about-an-erased-card` and
    `red_proofs.toml#fact-ledger-sqlite-outbox-claim-keeps-the-erase-note`."""
    _apply(lite, DOOR, "a.md")
    city = _queue_fact(lite, CITY, "k.md")
    refusing = _Refusing(city.event_id, lambda: _erase(lite, "a.md"))
    errors = []
    with _queue(lite) as outbox:
        recovery = MaterializationRecovery(tenant_id="t", outbox=outbox, materializer=refusing)
        for _ in range(2):
            recovery.run_once()
            [row] = _sql(lite.store.path)
            errors.append((row["status"], row["last_error"]))
            refusing.during = lambda: None

    assert errors == [("failed", outbox.ERASED_IN_DELIVERY), ("failed", "ValueError: cannot store 4512")]


def test_a_lite_delivery_that_succeeds_after_the_erase_records_no_error(lite: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-sqlite-outbox-applied-keeps-the-erase-note`."""
    _apply(lite, DOOR, "a.md")
    _queue_fact(lite, CITY, "k.md")

    class Erasing(_Sink):
        def materialize(self, event: FactEvent) -> None:
            super().materialize(event)
            assert _erase(lite, "a.md") is None

    with _queue(lite) as outbox:
        MaterializationRecovery(tenant_id="t", outbox=outbox, materializer=Erasing()).run_once()

    [row] = _sql(lite.store.path)
    assert (row["status"], row["last_error"]) == ("applied", None)


def test_a_lite_error_raised_after_the_erase_of_its_card_is_not_recorded(lite: Backend) -> None:
    """The erase deletes the row, and another worker queues the redacted event under the same id.

    Red proof: `red_proofs.toml#fact-ledger-sqlite-outbox-failure-ignores-the-token`."""
    with _queue(lite) as outbox, _queue(lite) as other:
        shared = _queue_shared_fact(lite, outbox)

        def erase_and_queue_again() -> None:
            assert _erase(lite, "a.md") is None and other.status(shared.event_id) is None
            other.enqueue(_event(lite, "a.md"))

        refusing = _Refusing(shared.event_id, erase_and_queue_again)
        failure = None
        try:
            MaterializationRecovery(tenant_id="t", outbox=outbox, materializer=refusing).run_once()
        except ValueError as error:
            failure = str(error)
        rows = _sql(lite.store.path, "SELECT * FROM recall_fact_materialization_outbox")

    assert not _holds("4512", json.dumps(rows)), f"the outbox holds the erased door code: {rows}"
    assert (refusing.offers, failure) == (1, "outbox lease lost")


def test_a_lite_event_queued_again_after_the_claim_is_left_to_its_next_claim(lite: Backend) -> None:
    """The erase deletes the row and another worker queues the redacted event under the same id.

    Red proof: `red_proofs.toml#materialization-pass-delivers-the-claimed-copy` and
    `red_proofs.toml#fact-ledger-sqlite-outbox-leased-event-ignores-the-token`."""
    with _queue(lite) as outbox, _queue(lite) as other:
        shared = _queue_shared_fact(lite, outbox)

        def erase_and_queue_again() -> None:
            assert _erase(lite, "a.md") is None and other.status(shared.event_id) is None
            other.enqueue(_event(lite, "a.md"))

        sink = _EventSink(erase_and_queue_again)
        recovery = MaterializationRecovery(tenant_id="t", outbox=outbox, materializer=sink)
        failure, delivered = None, 0
        try:
            delivered = recovery.run_once()
        except ValueError as error:
            failure = str(error)

        assert not _holds("4512", sink.text()), f"the erased door code was delivered: {sink.text()}"
        assert (failure, delivered, len(sink.events), outbox.status(shared.event_id)) == (None, 1, 1, "pending")
        assert (recovery.run_once(), sink.events[1].event_id) == (1, shared.event_id)
        assert not _holds("4512", sink.text())


def test_a_lease_lost_to_another_worker_still_stops_the_pass(lite: Backend) -> None:
    """Red proof: `red_proofs.toml#materialization-pass-hides-a-lost-lease`."""
    _queue_fact(lite, CITY, "k.md")

    class Slow(_Sink):
        def materialize(self, event: FactEvent) -> None:
            _sql(lite.store.path, "UPDATE recall_fact_materialization_outbox SET lease_token = 'another'")

    lost = None
    with _queue(lite) as outbox:
        try:
            MaterializationRecovery(tenant_id="t", outbox=outbox, materializer=Slow()).run_once()
        except ValueError as error:
            lost = str(error)
    assert lost == "outbox lease lost"


def test_an_outbox_of_an_older_file_opens_while_another_connection_writes(lite: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-sqlite-outbox-open-needs-the-write-lock`."""
    event = _queue_fact(lite, CITY, "k.md")
    _sql(
        lite.store.path, "DROP TRIGGER recall_fact_materialization_delete_in_redaction", OLD_DELETE_TRIGGER,
    )
    writer = sqlite3.connect(str(lite.store.path), isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        with _queue(lite) as outbox:
            status: str | None = outbox.status(event.event_id)
    except sqlite3.Error as error:
        status = repr(error)
    finally:
        writer.close()
    assert status == "pending", f"the outbox did not open: {status}"


def test_a_first_forget_drops_an_event_whose_id_does_not_decode(lite: Backend) -> None:
    """No ledger can hold it, and it stops every claim of the outbox.

    Red proof: `red_proofs.toml#fact-ledger-lite-first-forget-keeps-a-damaged-id`."""
    _apply(lite, DOOR, "a.md")
    with _queue(lite):
        _sql(lite.store.path, DAMAGED_ID)

    failure = _erase(lite, "a.md")

    rows = _sql(lite.store.path)
    assert failure is None and rows == [], f"the erase left: {failure}, {rows}"


@pytest.mark.parametrize("queued", [False, True], ids=["not-queued", "queued-before"])
@pytest.mark.parametrize("fact", [DOOR, PET], ids=["erased-value", "erased-card"])
def test_a_lite_outbox_refuses_an_event_read_before_the_erase(lite: Backend, fact: AtomicFact, queued: bool) -> None:
    """PET stays, for s.md states it too, so only the card of its event changes.

    Red proof: `red_proofs.toml#fact-ledger-sqlite-outbox-queues-an-erased-event`."""
    _apply(lite, CITY, "k.md")
    _apply(lite, PET, "s.md")
    _apply(lite, fact, "a.md")
    held, stale = _event(lite, "k.md"), _event(lite, "a.md")
    with _queue(lite) as outbox:
        if queued:
            outbox.enqueue(stale)
        assert _erase(lite, "a.md") is None

        refusal = _refusal(outbox, stale)

        rows = _sql(lite.store.path)
        assert refusal is not None and rows == [], f"the erased event was queued again: {rows}"
        assert stale.event_id not in refusal, "the refusal names an id that may hash the value"
        assert _refusal(outbox, held) is None and len(_sql(lite.store.path)) == 1


@pytest.mark.parametrize("own_file", [False, True], ids=["shared-file", "own-file"])
def test_a_sqlite_outbox_stays_append_only(lite: Backend, tmp_path: Path, own_file: bool) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-sqlite-outbox-admits-any-delete`,
    `red_proofs.toml#fact-ledger-sqlite-outbox-event-is-mutable-in-a-redaction` and
    `red_proofs.toml#fact-ledger-sqlite-outbox-needs-the-ledger-tables`."""
    _apply(lite, DOOR, "a.md")
    path = tmp_path / "outbox.db" if own_file else lite.store.path
    with SQLiteMaterializationOutbox(str(path), tenant_id="t") as outbox:
        refusal = _refusal(outbox, lite.ledger().events[0])
    assert refusal is None, f"the outbox refused an event: {refusal}"
    before = _sql(path)
    session = "INSERT INTO recall_redaction_session VALUES ('red_x')"
    admitted = []
    for statements in (
        ["DELETE FROM recall_fact_materialization_outbox"],
        ["UPDATE recall_fact_materialization_outbox SET event = '{}'"],
        ["BEGIN", session, "UPDATE recall_fact_materialization_outbox SET event = '{}'"],
        ["BEGIN", session, "UPDATE recall_fact_materialization_outbox SET event_id = 'evt_x'"],
    ):
        try:
            _sql(path, *statements)
            admitted.append(statements[-1])
        except sqlite3.IntegrityError as refused:
            assert "append-only" in str(refused) or "immutable" in str(refused)
    assert admitted == [] and _sql(path) == before, f"the outbox admitted: {admitted}"
