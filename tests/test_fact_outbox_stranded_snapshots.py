"""PostgreSQL: a queued snapshot that missed an erase no longer blocks the next one (migration 0042)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
from psycopg.types.json import Jsonb

import recall.schema as schema_module
from recall.fact_events import FactEvent
from recall.fact_ledger import PostgresFactLedger, PostgresMaterializationOutbox, connect_tenant
from recall.fact_ledger_records import _event_to_payload
from recall.fact_redaction import PostgresFactRedactor
from recall.provenance_json import encode_jsonb
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import FactApplicationRequest, ProvenanceController
from recall.schema import FACT_MATERIALIZATION_APPEND_FUNCTION, apply_migrations, load_migrations
from recall.types import AtomicFact
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.test_fact_redaction import CITY, DIM, DOOR, GEN, PET, REFUSED, _holds
from tests.test_schema_migrations import _fresh_database

ERROR = "ValueError: cannot store 4512"


def _apply(dsn: str, tenant: str, fact: AtomicFact, name: str, links: tuple[str, ...] = ()) -> FactEvent:
    """Assert `fact` from the memo `name`; its event."""
    cards, ledger = PostgresEvidenceCardStore(dsn, tenant_id=tenant), PostgresFactLedger(dsn, tenant_id=tenant)
    card = evidence_card(fact, tenant=tenant, generation=GEN, chunk=f"chunk-{name}", source=name, links=links)
    cards.put((card,))
    request = f"r-{name}-{fact.predicate}"
    decision = ProvenanceController(
        tenant_id=tenant, generation_id=GEN, cards=cards, ledger=ledger,
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="stranded-test",
    ).apply_fact(FactApplicationRequest(fact, (card.card_id,), request))
    assert str(decision.code) in ("APPLIED", "DUPLICATE"), decision
    event = ledger.request_event(tenant_id=tenant, request_id=request)
    assert event is not None
    return event


def _queue_as_before(dsn: str, event: FactEvent) -> None:
    """Queue `event` as 0.18.0 did, which did not ask the ledger whether it still holds it."""
    payload = _event_to_payload(event)
    if event.fact is not None:
        payload["fact"] = encode_jsonb(event.fact.to_payload())
    payload["evidence_cards"] = [encode_jsonb(card.to_payload()) for card in event.evidence_cards]
    with connect_tenant(dsn, event.tenant_id, 15000) as conn:
        conn.execute(
            f"SELECT {FACT_MATERIALIZATION_APPEND_FUNCTION}(%s, %s, %s)",
            (event.event_id, event.tenant_id, Jsonb(payload)),
        )
    PostgresMaterializationOutbox(dsn, tenant_id=event.tenant_id).mark_failed(
        tenant_id=event.tenant_id, event_id=event.event_id, error=ERROR,
    )


def _forget(dsn: str, tenant: str, name: str) -> None:
    PostgresFactRedactor(dsn, tenant_id=tenant).redact(erased=lambda source: source == name, names=[name])


def _queued(dsn: str, tenant: str) -> dict[str, dict[str, Any]]:
    with connect_tenant(dsn, tenant, 15000) as conn:
        rows = conn.execute(
            "SELECT event_id, event, last_error FROM recall_fact_materialization_outbox WHERE tenant_id = %s",
            (tenant,),
        ).fetchall()
    return {event_id: {"event": event, "last_error": error} for event_id, event, error in rows}


def _differing(dsn: str, tenant: str) -> list[str]:
    """The queued events that do not say what the ledger does in the fields an erase rewrites."""
    with connect_tenant(dsn, tenant, 15000) as conn:
        held = dict(conn.execute(
            "SELECT event_id, jsonb_build_object('event_id', event_id, 'request_id', request_id, 'fact', fact, "
            "'evidence_cards', evidence_cards, 'supersedes_fact_ids', supersedes_fact_ids) "
            "FROM recall_fact_ledger_events WHERE tenant_id = %s",
            (tenant,),
        ).fetchall())
    return [
        event_id for event_id, row in _queued(dsn, tenant).items()
        if event_id not in held or held[event_id] != {key: row["event"][key] for key in held[event_id]}
    ]


@requires_db
@pytest.mark.parametrize("erase", ["forget", "tenant-erase"])
@pytest.mark.parametrize("missed", ["card", "superseded-id"])
def test_an_erase_updates_a_snapshot_an_earlier_one_missed(make_store: Any, missed: str, erase: str) -> None:
    """The event kept its id in the earlier erase and lost a card, or the id of a fact it supersedes.

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    with migration 0029's trigger kept, the `card` cases fail on "the erase failed"; with 0042's trigger
    not comparing `supersedes_fact_ids`, the `superseded-id` cases do, which 0029 let through."""
    make_store(DIM)
    tenant = f"stranded-{uuid4().hex}"
    if missed == "card":
        stale = _apply(TEST_DSN, tenant, PET, "a.md")
        _apply(TEST_DSN, tenant, PET, "s.md")
    else:
        _apply(TEST_DSN, tenant, DOOR, "a.md")
        stale = _apply(TEST_DSN, tenant, REFUSED, "s.md", ("a.md",))
    _forget(TEST_DSN, tenant, "a.md")
    _queue_as_before(TEST_DSN, stale)
    assert _differing(TEST_DSN, tenant) == [stale.event_id]

    failure = None
    try:
        if erase == "forget":
            _forget(TEST_DSN, tenant, "s.md")
        else:
            PostgresFactRedactor(TEST_DSN, tenant_id=tenant).redact(everything=True, reason="tenant_erase")
    except psycopg.Error as error:
        failure = str(error).splitlines()[0]

    assert failure is None, f"the erase failed: {failure}"
    assert (len(_queued(TEST_DSN, tenant)), _differing(TEST_DSN, tenant)) == (1, [])


@pytest.fixture(scope="module")
def migrated() -> Iterator[SimpleNamespace]:
    """A database with the rows earlier erases left, taken from 0041 to 0042 by an owner that is no superuser."""
    role, password = f"owner_{uuid4().hex[:12]}", uuid4().hex
    with psycopg.connect(TEST_DSN, autocommit=True) as admin:
        admin.execute(f"CREATE ROLE {role} LOGIN PASSWORD '{password}' NOSUPERUSER NOBYPASSRLS")
    try:
        with _fresh_database(prefix="stranded_") as dsn, pytest.MonkeyPatch.context() as patch:
            before = tuple(m for m in load_migrations() if m.version < "0042")
            patch.setattr(schema_module, "load_migrations", lambda: before)
            apply_migrations(dsn, table="chunks", dim=DIM)
            patch.undo()

            stale = [
                _apply(dsn, "erased", DOOR, "a.md"),
                _apply(dsn, "erased", REFUSED, "s.md", ("a.md",)),
                _apply(dsn, "erased", PET, "a.md"),
            ]
            _apply(dsn, "erased", PET, "p.md")
            city = _apply(dsn, "erased", CITY, f"k-a{DOOR.object}b.md")
            _forget(dsn, "erased", "a.md")
            # A snapshot that differs although its tenant had no erase is not one an erase left.
            plain = replace(_apply(dsn, "plain", CITY, "k.md"), supersedes_fact_ids=("fact_elsewhere",))
            for event in (*stale, city, plain):
                _queue_as_before(dsn, event)
            [leased] = PostgresMaterializationOutbox(dsn, tenant_id="erased").claim(
                tenant_id="erased", event_id=stale[2].event_id,
            )
            # An event of a ledger elsewhere: without an erase nothing says it was left behind.
            foreign = _apply(dsn, "other-ledger", DOOR, "a.md")
            _queue_as_before(dsn, foreign)
            with psycopg.connect(dsn, autocommit=True) as admin:
                admin.execute("ALTER TABLE recall_fact_ledger_events DISABLE TRIGGER USER")
                admin.execute("DELETE FROM recall_fact_ledger_events WHERE tenant_id = 'other-ledger'")
                admin.execute("ALTER TABLE recall_fact_ledger_events ENABLE TRIGGER USER")
                admin.execute(f"GRANT USAGE, CREATE ON SCHEMA public TO {role}")
                admin.execute(
                    f"""DO $$ DECLARE item RECORD; BEGIN
                        FOR item IN SELECT oid::regclass AS name FROM pg_class
                            WHERE relnamespace = 'public'::regnamespace AND relkind = 'r' LOOP
                            EXECUTE format('ALTER TABLE %s OWNER TO {role}', item.name);
                        END LOOP;
                        FOR item IN SELECT oid::regprocedure AS name FROM pg_proc
                            WHERE pronamespace = 'public'::regnamespace AND proname LIKE 'recall%' LOOP
                            EXECUTE format('ALTER FUNCTION %s OWNER TO {role}', item.name);
                        END LOOP;
                    END $$"""
                )
            parts = urlsplit(dsn)
            owner = urlunsplit(parts._replace(netloc=f"{role}:{password}@{parts.netloc.rpartition('@')[2]}"))
            applied = [m.version for m in apply_migrations(owner, table="chunks", dim=DIM)]
            yield SimpleNamespace(dsn=dsn, applied=applied, rewritten=stale[1:], leased=leased, city=city, foreign=foreign)
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as admin:
            admin.execute(f"DROP ROLE {role}")


@requires_db
def test_the_migration_cleans_up_what_earlier_erases_left(migrated: SimpleNamespace) -> None:
    """The renamed event's snapshot goes; the others say what the ledger does, and their errors go.

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    0042 without its DELETE, and without its UPDATE, each fail on the list of rows."""
    assert migrated.applied == ["0042", "0043", "0044", "0045", "0046"]
    rows = _queued(migrated.dsn, "erased")
    kept = {migrated.city.event_id: ERROR, **{event.event_id: None for event in migrated.rewritten}}
    assert {event_id: row["last_error"] for event_id, row in rows.items()} == kept
    assert _differing(migrated.dsn, "erased") == []
    assert not _holds(str(DOOR.object), json.dumps([row["event"] for row in rows.values()]))


@requires_db
def test_a_delivery_under_way_cannot_record_its_error_after_the_migration(migrated: SimpleNamespace) -> None:
    """It holds the copy from before the clean-up, and its error may quote it.

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    0042 whose UPDATE leaves the lease fails on "the late error was recorded", and one that leaves the
    status fails on the status."""
    outbox, refused = PostgresMaterializationOutbox(migrated.dsn, tenant_id="erased"), None
    event_id = migrated.leased.event_id
    status = outbox.status(event_id)
    try:
        outbox.mark_failed(
            tenant_id="erased", event_id=event_id, error=ERROR, lease_token=migrated.leased.lease_token,
        )
    except ValueError as error:
        refused = str(error)
    assert refused == "outbox lease lost", "the late error was recorded"
    assert status == "pending"


@requires_db
def test_the_migration_leaves_a_tenant_without_an_erase_alone(migrated: SimpleNamespace) -> None:
    """Its outbox may serve a ledger kept elsewhere.

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    0042 fails here with a DELETE, and with an UPDATE, that does not select the erased tenants."""
    assert list(_queued(migrated.dsn, "other-ledger")) == [migrated.foreign.event_id]
    [plain] = _queued(migrated.dsn, "plain").values()
    assert (plain["event"]["supersedes_fact_ids"], plain["last_error"]) == (["fact_elsewhere"], ERROR)
