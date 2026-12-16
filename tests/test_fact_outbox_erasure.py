"""On PostgreSQL, erasing a fact erases it from the materialization outbox, and nothing queues it again.

An outbox row holds a snapshot of the event and, after a failed delivery, the materializer's error
text, which may quote the fact value.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from threading import Event
from time import monotonic
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from recall import fact_ledger, fact_redaction
from recall.fact_events import FactEvent
from recall.fact_ledger import PostgresMaterializationOutbox
from recall.fact_redaction import PostgresFactRedactor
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
from recall_mcp.lifecycle import forget_memory
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.test_fact_redaction import CITY, DIM, DOOR, GEN, PET, REFUSED, Backend, _holds

UNRELATED_ERROR = "TimeoutError: Turin did not answer"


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
def test_a_forget_erases_the_error_of_its_fact_and_no_other(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-redaction-keeps-the-delivery-error` and
    `red_proofs.toml#fact-ledger-forget-clears-every-delivery-error`."""
    _fail_delivery(pg, DOOR, "a.md", "ValueError: cannot store 4512")
    _fail_delivery(pg, CITY, "k.md", UNRELATED_ERROR)
    assert _holds("4512", json.dumps(_outbox(pg)))

    assert forget_memory(pg.store, ["a.md"]).facts_redacted == 1

    rows = _outbox(pg)
    assert len(rows) == 2 and not _holds("4512", json.dumps(rows)), f"the outbox still holds the value: {rows}"
    errors = [row["last_error"] for row in rows if row["last_error"] is not None]
    assert errors == [UNRELATED_ERROR], f"the forget changed the error of a fact it did not touch: {errors}"


@requires_db
def test_a_tenant_erase_erases_every_delivery_error(pg: Backend) -> None:
    """Red proof: `red_proofs.toml#fact-ledger-redaction-keeps-the-delivery-error`."""
    _fail_delivery(pg, DOOR, "a.md", "ValueError: cannot store 4512")
    _fail_delivery(pg, CITY, "k.md", "ValueError: 4512 is the code of another fact")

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


def _refusal(outbox: PostgresMaterializationOutbox, event: FactEvent) -> str | None:
    try:
        outbox.enqueue(event)
    except ValueError as error:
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
    with ThreadPoolExecutor(2) as pool, psycopg.connect(TEST_DSN, autocommit=True) as observer:
        try:
            erase = pool.submit(_erase_tenant, pg)
            assert rewritten.wait(20), "the erase did not reach its rebuild"
            queued = pool.submit(_refusal, _pg_queue(pg), stale)
            deadline = monotonic() + 10
            while not queued.done() and observer.execute(
                "SELECT 1 FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))", (pids[0],)
            ).fetchone() is None:
                assert monotonic() < deadline, "the enqueue neither finished nor waited for the erase"
                wait([queued], timeout=0.02)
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
