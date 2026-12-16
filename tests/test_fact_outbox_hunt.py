"""The materialization outboxes keep one delivery contract, whichever handle or adapter asks."""
import json
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from recall.fact_events import FactEvent
from recall.fact_ledger import (
    InMemoryMaterializationOutbox,
    PostgresFactLedger,
    PostgresMaterializationOutbox,
    SQLiteMaterializationOutbox,
    connect_tenant,
)
from recall.fact_ledger_records import _event_to_payload
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import FactApplicationRequest, ProvenanceController
from recall.provenance_ledger import FactMaterializationOutbox, MaterializationRecovery
from tests.conftest import TEST_DSN, requires_db
from tests.test_provenance_controller import NOW, fact
from tests.test_provenance_postgres import _fixture


def _in_memory(_tmp_path: Path, _tenant_id: str) -> FactMaterializationOutbox:
    return InMemoryMaterializationOutbox()


def _sqlite(tmp_path: Path, tenant_id: str) -> FactMaterializationOutbox:
    return SQLiteMaterializationOutbox(str(tmp_path / "outbox.sqlite"), tenant_id=tenant_id)


def _postgres(_tmp_path: Path, tenant_id: str) -> FactMaterializationOutbox:
    return PostgresMaterializationOutbox(TEST_DSN, tenant_id=tenant_id)


#: Opens one adapter for a tenant; a test that takes it runs on all three.
every_outbox = pytest.mark.parametrize("open_outbox", [
    pytest.param(_in_memory, id="memory"),
    pytest.param(_sqlite, id="sqlite"),
    pytest.param(_postgres, id="postgres", marks=requires_db),
])


def _event(tenant: str = "tenant-a", event_id: str = "event-a") -> FactEvent:
    return FactEvent(
        event_id=event_id, event_type="asserted", tenant_id=tenant,
        generation_id="gen-a", fact=fact("team:platform"), fact_id="fact-a",
        evidence_cards=(), supersedes_fact_ids=(), request_id="request-a", writer="test",
        decision_code="APPLIED", policy_version="1", controller_version=1, created_at=NOW,
    )


def _row(path: str) -> tuple[object, ...]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(
            "SELECT status, attempts, lease_until, lease_token, last_error "
            "FROM recall_fact_materialization_outbox WHERE event_id = 'event-a'"
        ).fetchone()
    finally:
        conn.close()


def _mark(
    outbox: FactMaterializationOutbox, outcome: str, *, tenant_id: str, lease_token: str | None,
    event_id: str = "event-a",
) -> str | None:
    """Mark the event through `outbox`; return the refusal, or None when it was accepted."""
    try:
        if outcome == "applied":
            outbox.mark_applied(tenant_id=tenant_id, event_id=event_id, lease_token=lease_token)
        else:
            outbox.mark_failed(
                tenant_id=tenant_id, event_id=event_id, error="OSError: offline", lease_token=lease_token,
            )
    except (KeyError, ValueError) as error:
        return repr(error)
    return None


@pytest.mark.parametrize("opened", ["before the enqueue", "before the claim"])
@pytest.mark.parametrize("outcome,last_error", [("applied", None), ("failed", "OSError: offline")])
def test_a_handle_marks_a_delivery_another_handle_claimed(tmp_path, outcome, last_error, opened):
    """The lease token is the whole claim: any handle on the file may use it, and the count stays.

    See red_proofs.toml#fact-ledger-sqlite-outbox-applied-keeps-attempts and
    red_proofs.toml#fact-ledger-sqlite-outbox-failed-keeps-attempts.
    """
    path = str(tmp_path / "outbox.sqlite")
    with SQLiteMaterializationOutbox(path, tenant_id="tenant-a") as worker:
        if opened == "before the claim":
            worker.enqueue(_event())
        with SQLiteMaterializationOutbox(path, tenant_id="tenant-a") as other:
            if opened == "before the enqueue":
                worker.enqueue(_event())
            token = worker.claim(tenant_id="tenant-a", now=NOW)[0].lease_token
            refusal = _mark(other, outcome, tenant_id="tenant-a", lease_token=token)
    assert (refusal, _row(path)) == (None, (outcome, 1, None, None, last_error))


@pytest.mark.parametrize("outcome", ["applied", "failed"])
def test_marking_an_event_the_table_does_not_hold_is_a_lost_lease(tmp_path, outcome):
    """No matching row is refused as the PostgreSQL outbox refuses it.

    See red_proofs.toml#fact-ledger-sqlite-outbox-applied-needs-a-row and
    red_proofs.toml#fact-ledger-sqlite-outbox-failed-needs-a-row.
    """
    with SQLiteMaterializationOutbox(str(tmp_path / "outbox.sqlite"), tenant_id="tenant-a") as outbox:
        refusal = _mark(outbox, outcome, tenant_id="tenant-a", lease_token=None)
    assert refusal == "ValueError('outbox lease lost')"


@pytest.mark.parametrize("outcome", ["applied", "failed"])
def test_a_handle_cannot_mark_another_tenants_event(tmp_path, outcome):
    """A handle marks its own tenant's rows only, although the file holds every tenant's.

    See red_proofs.toml#fact-ledger-sqlite-outbox-applied-tenant and
    red_proofs.toml#fact-ledger-sqlite-outbox-failed-tenant.
    """
    path = str(tmp_path / "outbox.sqlite")
    with SQLiteMaterializationOutbox(path, tenant_id="tenant-b") as owner:
        owner.enqueue(_event("tenant-b"))
    with SQLiteMaterializationOutbox(path, tenant_id="tenant-a") as outbox:
        refusal = _mark(outbox, outcome, tenant_id="tenant-b", lease_token=None)
    assert (refusal, _row(path)) == (
        "ValueError('outbox tenant mismatch')", ("pending", 0, None, None, None),
    )


@every_outbox
@pytest.mark.parametrize("first,second", [("applied", "failed"), ("failed", "applied")])
def test_a_lease_finishes_its_delivery_once(
    tmp_path: Path, open_outbox: Callable[[Path, str], FactMaterializationOutbox], first: str, second: str,
) -> None:
    """The token of a finished delivery is spent, so the row keeps its first outcome.

    See red_proofs.toml#fact-ledger-memory-outbox-applied-ends-the-lease,
    red_proofs.toml#fact-ledger-memory-outbox-failed-ends-the-lease,
    red_proofs.toml#fact-ledger-postgres-outbox-applied-ends-the-lease,
    red_proofs.toml#fact-ledger-postgres-outbox-failed-ends-the-lease,
    red_proofs.toml#fact-ledger-sqlite-outbox-applied-ends-the-lease and
    red_proofs.toml#fact-ledger-sqlite-outbox-failed-ends-the-lease.
    """
    tenant, event_id = f"lease-{uuid4().hex}", f"evt_{uuid4().hex}"
    outbox = open_outbox(tmp_path, tenant)
    outbox.enqueue(_event(tenant, event_id))
    token = outbox.claim(tenant_id=tenant, now=NOW)[0].lease_token
    assert token is not None
    refusals = [
        _mark(outbox, outcome, tenant_id=tenant, lease_token=token, event_id=event_id)
        for outcome in (first, second)
    ]
    assert (refusals, outbox.status(event_id)) == ([None, "ValueError('outbox lease lost')"], first)


class _RefusingSink:
    """A materializer that refuses the events in `refused`, and keeps every id it was offered."""

    def __init__(self, *refused: str) -> None:
        self.refused = refused
        self.offered: list[str] = []

    def materialize(self, event: FactEvent) -> None:
        self.offered.append(event.event_id)
        if event.event_id in self.refused:
            raise OSError("refused for good")


@every_outbox
def test_failing_events_do_not_keep_a_newer_event_waiting(
    tmp_path: Path, open_outbox: Callable[[Path, str], FactMaterializationOutbox],
) -> None:
    """The least attempted events are claimed first, and equal attempts keep the queue's order.

    See red_proofs.toml#fact-ledger-memory-outbox-claims-fewest-attempts-first,
    red_proofs.toml#fact-ledger-postgres-outbox-claims-fewest-attempts-first and
    red_proofs.toml#fact-ledger-sqlite-outbox-claims-fewest-attempts-first.
    """
    tenant = f"queue-{uuid4().hex}"
    bad1, bad2, new = sorted(f"evt_{uuid4().hex}" for _ in range(3))
    outbox, sink = open_outbox(tmp_path, tenant), _RefusingSink(bad1, bad2)
    for event_id in (bad1, bad2, new):
        outbox.enqueue(_event(tenant, event_id))
    recovery = MaterializationRecovery(tenant_id=tenant, outbox=outbox, materializer=sink)
    delivered = [recovery.run_once(limit=2, now=NOW) for _ in range(3)]
    assert (delivered, sink.offered) == ([0, 1, 0], [bad1, bad2, new, bad1, bad2, bad1])


@pytest.mark.parametrize("open_outbox", [pytest.param(_in_memory, id="memory"), pytest.param(_sqlite, id="sqlite")])
def test_the_earlier_instant_is_claimed_first_whatever_its_offset(
    tmp_path: Path, open_outbox: Callable[[Path, str], FactMaterializationOutbox],
) -> None:
    """14:00+02:00 is 12:00 UTC, so it is claimed before 13:00+00:00.

    PostgreSQL is left out: it stamps `created_at` with its own clock at the insert, never the event's.
    See red_proofs.toml#fact-ledger-sqlite-outbox-claims-by-instant.
    """
    outbox = open_outbox(tmp_path, "tenant-a")
    for event_id, created_at in (("event-b", "2026-12-15T14:00:00+02:00"), ("event-a", "2026-12-15T13:00:00+00:00")):
        outbox.enqueue(replace(_event(event_id=event_id), created_at=datetime.fromisoformat(created_at)))
    claimed = [event.event_id for _ in range(2) for event in outbox.claim(tenant_id="tenant-a", limit=1, now=NOW)]
    assert claimed == ["event-b", "event-a"]


#: Rome's offset in summer, fixed so a test needs no time zone database.
ROME = timezone(timedelta(hours=2))


def _enqueue(outbox: FactMaterializationOutbox, event: FactEvent) -> str | None:
    """Enqueue through `outbox`; return the refusal, or None when it was accepted."""
    try:
        outbox.enqueue(event)
    except (ValueError, psycopg.Error) as error:
        return str(error).splitlines()[0]
    return None


@every_outbox
@pytest.mark.parametrize("first,second", [
    pytest.param(ROME, UTC, id="rome-first"), pytest.param(UTC, ROME, id="utc-first"),
])
def test_one_instant_in_two_zones_is_one_event(
    tmp_path: Path, open_outbox: Callable[[Path, str], FactMaterializationOutbox], first: tzinfo, second: tzinfo,
) -> None:
    """The zone `created_at` was read in is not part of the event.

    See red_proofs.toml#fact-ledger-outbox-payload-keeps-the-offset.
    """
    tenant, event_id = f"zone-{uuid4().hex}", f"evt_{uuid4().hex}"
    outbox, event = open_outbox(tmp_path, tenant), _event(tenant, event_id)
    refusals = [_enqueue(outbox, replace(event, created_at=NOW.astimezone(zone))) for zone in (first, second)]
    claimed = [(item.event_id, item.created_at) for item in outbox.claim(tenant_id=tenant, now=NOW)]
    assert (refusals, claimed) == ([None, None], [(event_id, NOW)])


def _store_sqlite(tmp_path: Path, event_id: str, tenant_id: str, payload: dict[str, object]) -> None:
    conn = sqlite3.connect(str(tmp_path / "outbox.sqlite"))
    try:
        with conn:
            conn.execute(
                "INSERT INTO recall_fact_materialization_outbox "
                "(event_id, tenant_id, event, status, created_at, updated_at) VALUES (?, ?, ?, 'pending', ?, ?)",
                (event_id, tenant_id, json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                 payload["created_at"], payload["created_at"]),
            )
    finally:
        conn.close()


def _store_postgres(_tmp_path: Path, event_id: str, tenant_id: str, payload: dict[str, object]) -> None:
    conn = connect_tenant(TEST_DSN, tenant_id, 15000)
    try:
        conn.execute(
            "INSERT INTO recall_fact_materialization_outbox (event_id, tenant_id, event, status) "
            "VALUES (%s, %s, %s, 'pending')",
            (event_id, tenant_id, Jsonb(payload)),
        )
    finally:
        conn.close()


@pytest.mark.parametrize("open_outbox,store", [
    pytest.param(_sqlite, _store_sqlite, id="sqlite"),
    pytest.param(_postgres, _store_postgres, id="postgres", marks=requires_db),
])
def test_a_row_stored_with_another_offset_is_the_same_event(
    tmp_path: Path, open_outbox: Callable[[Path, str], FactMaterializationOutbox],
    store: Callable[[Path, str, str, dict[str, object]], None],
) -> None:
    """A snapshot stored with its writer's offset matches its event, and no other event.

    See red_proofs.toml#fact-ledger-postgres-outbox-appends-a-stored-event and
    red_proofs.toml#fact-ledger-sqlite-outbox-compares-stored-text.
    """
    tenant, event_id = f"offset-{uuid4().hex}", f"evt_{uuid4().hex}"
    outbox, event = open_outbox(tmp_path, tenant), _event(tenant, event_id)
    store(tmp_path, event_id, tenant, {**_event_to_payload(event), "created_at": NOW.astimezone(ROME).isoformat()})
    refusals = [_enqueue(outbox, item) for item in (event, replace(event, writer="another"))]
    assert refusals == [None, f"materialization event collision for {event_id}"]


@every_outbox
def test_a_changed_event_under_a_stored_id_is_refused(
    tmp_path: Path, open_outbox: Callable[[Path, str], FactMaterializationOutbox],
) -> None:
    """Another value or another instant is another event, so its id cannot name it too.

    See red_proofs.toml#fact-ledger-memory-outbox-accepts-a-changed-event,
    red_proofs.toml#fact-ledger-postgres-outbox-accepts-a-changed-event and
    red_proofs.toml#sqlite-materialization-persisted-event-id-collision.
    """
    tenant, event_id = f"changed-{uuid4().hex}", f"evt_{uuid4().hex}"
    outbox, event = open_outbox(tmp_path, tenant), _event(tenant, event_id)
    changed = (replace(event, fact=fact("team:security")), replace(event, created_at=NOW + timedelta(seconds=1)))
    refusals = [_enqueue(outbox, item) for item in (event, *changed)]
    assert refusals == [None, *[f"materialization event collision for {event_id}"] * 2]


@requires_db
def test_reconcile_accepts_events_read_in_the_sessions_time_zone() -> None:
    """PostgreSQL returns `created_at` in the session's TimeZone; the events are still the queued ones.

    See red_proofs.toml#fact-ledger-outbox-payload-keeps-the-offset.
    """
    tenant, generation, claim, card = _fixture()
    dsn = make_conninfo(TEST_DSN, options="-c TimeZone=Asia/Tokyo")
    cards = PostgresEvidenceCardStore(dsn, tenant_id=tenant)
    cards.put((card,))
    ledger, outbox = PostgresFactLedger(dsn, tenant_id=tenant), PostgresMaterializationOutbox(dsn, tenant_id=tenant)
    sink = _RefusingSink()
    decision = ProvenanceController(
        tenant_id=tenant, generation_id=generation, cards=cards, ledger=ledger,
        source_digest_for=lambda _card: "digest", materializer=sink, materialization_outbox=outbox,
        now=lambda: NOW, writer="zone-test",
    ).apply_fact(FactApplicationRequest(claim, (card.card_id,), f"request-{uuid4().hex}"))
    assert decision.event is not None
    events = ledger.events
    assert [event.created_at.utcoffset() for event in events] == [timedelta(hours=9)]
    refusal = None
    try:
        MaterializationRecovery(tenant_id=tenant, outbox=outbox, materializer=sink).reconcile(events, now=NOW)
    except ValueError as error:
        refusal = str(error)
    assert (refusal, sink.offered) == (None, [decision.event.event_id])
