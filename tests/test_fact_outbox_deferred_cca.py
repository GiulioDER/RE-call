"""The SQLite outbox keeps what it queued, an erase of it is quick and says what it dropped."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from recall import fact_ledger_records
from recall.cli import main
from recall.fact_events import FactEvent
from recall.fact_ledger import SQLiteFactLedger
from recall.provenance_controller import InMemoryFactLedger, MaterializationRecovery
from tests.fact_fixtures import NOW
from tests.test_fact_outbox_erasure import (  # noqa: F401 (`lite` is a fixture, used by name)
    _erase,
    _queue,
    _queue_fact,
    _Sink,
    _sql,
    lite,
)
from tests.test_fact_outbox_hunt import _event as _outbox_event, _in_memory, every_outbox
from tests.test_fact_redaction import CITY, DOOR, PET, Backend, _fact
from tests.test_fact_sqlite_ledger_hunt import CARD, TEA, _assert_with, _refuse_with, evidence_card

OUTBOX = "recall_fact_materialization_outbox"
COLUMNS = ("rowid", "event_id", "tenant_id", "event", "status", "created_at", "updated_at")


def _replace_row(path: Path, **new: str) -> bool:
    """Run an `INSERT OR REPLACE` of the first queued row with the `new` SQL values; whether the outbox is unchanged."""
    values = {"rowid": "NULL", "event": "'{}'", **new}
    before = _sql(path)
    after = _sql(
        path,
        f"INSERT OR REPLACE INTO {OUTBOX} ({', '.join(COLUMNS)}) "
        f"SELECT {', '.join(values.get(name, name) for name in COLUMNS)} FROM {OUTBOX} ORDER BY rowid LIMIT 1",
    )
    return after == before


@pytest.mark.parametrize("new", [
    pytest.param({}, id="event_id"), pytest.param({"event_id": "'evt_x'", "rowid": "rowid"}, id="rowid"),
])
def test_a_queued_event_cannot_be_replaced(lite: Backend, new: dict[str, str]) -> None:  # noqa: F811 (the fixture)
    """Whichever key the new row shares with it (`red_proofs.toml#fact-outbox-replace-by-event-id`,
    `red_proofs.toml#fact-outbox-replace-by-rowid`)."""
    _queue_fact(lite, DOOR, "a.md")
    assert _replace_row(lite.store.path, **new)


def test_an_older_outbox_keeps_its_events_once_one_is_queued(lite: Backend) -> None:  # noqa: F811 (the fixture)
    """A file of a release without the trigger gains it with its next event
    (`red_proofs.toml#fact-outbox-replace-by-event-id`)."""
    _queue_fact(lite, DOOR, "a.md")
    _sql(lite.store.path, "DROP TRIGGER IF EXISTS recall_fact_materialization_no_replace")
    _queue_fact(lite, CITY, "k.md")
    assert _replace_row(lite.store.path)


def test_an_event_may_be_queued_again(lite: Backend) -> None:  # noqa: F811 (the fixture)
    """Each recovery queues every event (`red_proofs.toml#fact-outbox-trigger-refuses-a-repeat`)."""
    event = _queue_fact(lite, DOOR, "a.md")
    refused = None
    with _queue(lite) as outbox:
        try:
            outbox.enqueue(event)
        except Exception as error:
            refused = repr(error)
    assert (refused, len(_sql(lite.store.path))) == (None, 1)


@pytest.mark.parametrize("rowid", [-1, -2])
def test_an_event_stored_at_a_negative_rowid_does_not_stop_the_next(
    lite: Backend, rowid: int,  # noqa: F811 (the fixture)
) -> None:
    """An older file may hold one (`red_proofs.toml#fact-outbox-negative-rowid-blocks-the-queue`)."""
    _queue_fact(lite, DOOR, "a.md")
    _sql(lite.store.path, f"UPDATE {OUTBOX} SET rowid = {rowid}")
    refused = None
    for fact, name in ((CITY, "k.md"), (PET, "p.md")):
        try:
            _queue_fact(lite, fact, name)
        except ValueError as error:
            refused = str(error)
    assert (refused, len(_sql(lite.store.path))) == (None, 3)


def test_an_erase_decodes_no_event_queued_as_the_ledger_holds_it(
    lite: Backend, monkeypatch: pytest.MonkeyPatch,  # noqa: F811 (the fixture)
) -> None:
    """The erase holds the file's write lock meanwhile, and a long queue kept it for seconds.

    The events differ in what their rows hold: a name outside ASCII, a superseded fact, a refusal,
    and a `SQLiteFactLedger` event, whose `created_at` keeps its own form
    (`red_proofs.toml#fact-outbox-erase-decodes-every-event`)."""
    _queue_fact(lite, DOOR, "a.md")
    kept = [_queue_fact(lite, _fact("dish", "caffè"), "è.md")]
    kept.append(_queue_fact(lite, _fact("dish", "tè"), "t.md", ("è.md",)))
    with SQLiteFactLedger(str(lite.store.path), tenant_id="t") as ledger, _queue(lite) as outbox:
        card = evidence_card(TEA, tenant="t", generation="g1", chunk="s.md", source="s.md")
        for write, name in ((_assert_with, "r-sqlite"), (_refuse_with, "r-refused")):
            write(ledger, (card,), name)
            event = ledger.request_event(tenant_id="t", request_id=name)
            assert event is not None
            outbox.enqueue(event)
            kept.append(event)
    decoded: list[object] = []
    decode = fact_ledger_records.decode_ledger_row

    def counted(row: Any) -> FactEvent:
        decoded.append(row[0])
        return decode(row)

    monkeypatch.setattr(fact_ledger_records, "decode_ledger_row", counted)

    assert _erase(lite, "a.md") is None

    assert {row["event_id"] for row in _sql(lite.store.path)} == {event.event_id for event in kept}
    assert decoded == [], f"the erase decoded {len(decoded)} queued event(s)"


def test_an_event_whose_ledger_row_is_damaged_is_refused_as_not_held(lite: Backend) -> None:  # noqa: F811 (the fixture)
    """After an erase the queue takes only what the ledger holds
    (`red_proofs.toml#fact-ledger-sqlite-ledger-event-must-decode`)."""
    _queue_fact(lite, DOOR, "a.md")
    city = _queue_fact(lite, CITY, "k.md")
    assert _erase(lite, "a.md") is None
    _sql(
        lite.store.path, "DROP TRIGGER recall_fact_ledger_no_update",
        "UPDATE recall_fact_ledger_events SET created_at = 'damaged' WHERE request_id = 'r-k.md'",
    )
    with _queue(lite) as outbox, pytest.raises(ValueError, match="the ledger does not hold this event"):
        outbox.enqueue(city)


def _rewrite_queued(lite: Backend, event: FactEvent, change: Any) -> None:  # noqa: F811 (a parameter)
    """Change the queued payload of `event` as an edit of the file would."""
    [row] = [row for row in _sql(lite.store.path) if row["event_id"] == event.event_id]
    payload = json.loads(row["event"])
    change(payload)
    text = json.dumps(payload).replace("'", "''")
    _sql(
        lite.store.path, "DROP TRIGGER recall_fact_materialization_immutable_event",
        f"UPDATE {OUTBOX} SET event = '{text}' WHERE event_id = '{event.event_id}'",
    )


@pytest.mark.parametrize("links", [(), ("è.md",)], ids=["no-link", "link"])
def test_an_erase_keeps_an_event_queued_in_another_time_zone(
    lite: Backend, links: tuple[str, ...],  # noqa: F811 (the fixture)
) -> None:
    """0.18.0 and earlier queued `created_at` in the writer's own offset
    (`red_proofs.toml#fact-outbox-erase-compares-lists-with-tuples`)."""
    _queue_fact(lite, DOOR, "a.md")
    _queue_fact(lite, _fact("dish", "caffè"), "è.md")
    tea = _queue_fact(lite, _fact("dish", "tè"), "t.md", links) if links else _queue_fact(lite, CITY, "k.md")
    rome = tea.created_at.astimezone(timezone(timedelta(hours=2))).isoformat()
    _rewrite_queued(lite, tea, lambda payload: payload.update(created_at=rome))

    assert _erase(lite, "a.md") is None

    assert tea.event_id in {row["event_id"] for row in _sql(lite.store.path)}, "the erase dropped a live delivery"


def test_an_erase_keeps_an_event_whose_key_is_spelled_decomposed(lite: Backend) -> None:  # noqa: F811 (the fixture)
    """Decoding composes it, so it is the same event (`red_proofs.toml#fact-outbox-erase-compares-raw-keys`)."""
    _queue_fact(lite, DOOR, "a.md")
    shop = _queue_fact(lite, replace(CITY, context={"caff\u00e8": "x"}), "k.md")

    def decompose(payload: Any) -> None:
        payload["fact"]["context"] = {"caffe\u0300": "x"}

    _rewrite_queued(lite, shop, decompose)

    assert _erase(lite, "a.md") is None

    assert [row["event_id"] for row in _sql(lite.store.path)] == [shop.event_id]


@pytest.mark.parametrize("place", [
    pytest.param(lambda payload: payload, id="event"),
    pytest.param(lambda payload: payload["fact"], id="fact"),
    pytest.param(lambda payload: payload["evidence_cards"][0], id="card"),
])
def test_an_erase_drops_a_queued_event_with_a_key_the_ledger_lacks(
    lite: Backend, place: Any,  # noqa: F811 (the fixture)
) -> None:
    """Decoding ignores the key, and what it holds would stay (`red_proofs.toml#fact-outbox-erase-keeps-an-unknown-key`)."""
    _queue_fact(lite, DOOR, "a.md")
    city = _queue_fact(lite, CITY, "k.md")
    _rewrite_queued(lite, city, lambda payload: place(payload).update(note="4512"))

    assert _erase(lite, "a.md") is None

    assert _sql(lite.store.path) == []


def test_an_erase_keeps_a_queued_event_that_lacks_a_key_of_today(lite: Backend) -> None:  # noqa: F811 (the fixture)
    """A release before that key queued it so (`red_proofs.toml#fact-outbox-erase-drops-an-older-payload`)."""
    _queue_fact(lite, DOOR, "a.md")
    city = _queue_fact(lite, CITY, "k.md")
    _rewrite_queued(lite, city, lambda payload: payload["fact"].pop("valid_until"))

    assert _erase(lite, "a.md") is None

    assert [row["event_id"] for row in _sql(lite.store.path)] == [city.event_id]


def test_a_tenant_erase_reports_the_deliveries_it_dropped(
    lite: Backend, capsys: pytest.CaptureFixture[str],  # noqa: F811 (the fixture)
) -> None:
    """Also when only the outbox still held anything (`red_proofs.toml#fact-outbox-erase-hides-its-drops`,
    `red_proofs.toml#fact-outbox-empty-erase-hides-its-drops`,
    `red_proofs.toml#fact-outbox-cli-hides-the-drops`)."""
    foreign = _queue_fact(lite, DOOR, "a.md")
    _queue_fact(lite, CITY, "k.md")
    erase = ["--dsn", f"sqlite:///{lite.store.path.as_posix()}", "--tenant", "t", "provenance", "erase"]
    reports = []
    for options in ([], ["--yes"], ["--yes"]):
        main([*erase, *options])
        reports.append(json.loads(capsys.readouterr().out).get("deliveries_dropped"))
        if len(reports) == 2:
            _sql(
                lite.store.path,
                f"INSERT INTO {OUTBOX} (event_id, tenant_id, event, status, created_at, updated_at) "
                f"VALUES ('{foreign.event_id}', 't', '{{}}', 'pending', '{NOW.isoformat()}', '{NOW.isoformat()}')",
            )
    assert reports == [None, 2, 1]


def _refused(call: Callable[..., object], **arguments: object) -> str | None:
    try:
        call(**arguments)
    except Exception as error:
        return str(error)
    return None


@every_outbox
def test_a_claim_limit_is_not_a_bool(tmp_path: Path, open_outbox: Any) -> None:
    """`True` is an int and read as 1 (`red_proofs.toml#fact-outbox-claims-a-bool`)."""
    outbox = open_outbox(tmp_path, "tenant-bool")
    assert _refused(outbox.claim, tenant_id="tenant-bool", limit=True, now=NOW) == "limit must be between 1 and 1000"


def test_a_recovery_limit_is_not_a_bool(tmp_path: Path) -> None:
    """Refused before `reconcile` queues anything (`red_proofs.toml#fact-outbox-claims-a-bool`,
    `red_proofs.toml#fact-outbox-reconcile-queues-before-its-limit-check`)."""
    outbox, event = _in_memory(tmp_path, "tenant-a"), _outbox_event()
    recovery = MaterializationRecovery(tenant_id="tenant-a", outbox=outbox, materializer=_Sink())
    refusals = {_refused(recovery.run_once, limit=True), _refused(recovery.reconcile, events=[event], limit=True)}
    assert refusals == {"limit must be between 1 and 1000"}
    assert outbox.status(event.event_id) is None, "the refused call queued its event"


@pytest.mark.parametrize("write", [
    pytest.param(_assert_with, id="apply_assertion"), pytest.param(_refuse_with, id="record_decision"),
])
@pytest.mark.parametrize("whose", [
    pytest.param({"tenant": "other", "generation": "g1"}, id="tenant"),
    pytest.param({"tenant": "t", "generation": "g2"}, id="generation"),
])
def test_the_in_memory_ledger_takes_no_foreign_card(write: Any, whose: dict[str, str]) -> None:
    """As the SQL ledgers it stands in for (`red_proofs.toml#fact-ledger-sqlite-event-takes-a-foreign-card`)."""
    ledger = InMemoryFactLedger()
    refused = None
    try:
        write(ledger, (CARD, evidence_card(TEA, chunk="a.md", source="a.md", **whose)), "r")
    except ValueError as error:
        refused = str(error)
    assert (refused, ledger.events) == ("evidence card tenant or generation mismatch", ())
    write(ledger, (CARD,), "r")
    assert len(ledger.events) == 1


@pytest.mark.parametrize("made,reason", [
    pytest.param(None, "does not exist; nothing was read or created", id="missing"),
    pytest.param("CREATE TABLE notes (body)", "holds no fact ledger; none was created", id="another-file"),
])
def test_provenance_current_refuses_a_path_without_a_ledger(tmp_path: Path, made: str | None, reason: str) -> None:
    """A mistyped path listed no fact and left a new file
    (`red_proofs.toml#provenance-current-does-not-name-a-missing-file`,
    `red_proofs.toml#provenance-current-adds-a-ledger-to-another-file`)."""
    path = tmp_path / "facts.sqlite"
    if made is not None:
        with closing(sqlite3.connect(path)) as conn:
            conn.execute(made)
    before = path.read_bytes() if made is not None else None
    refused = None
    try:
        main(["--tenant", "t", "provenance", "current", "--sqlite-path", str(path)])
    except SystemExit as stopped:
        refused = str(stopped.code)
    assert refused == f"provenance current: {path} {reason}"
    assert (path.read_bytes() if path.exists() else None) == before


def test_provenance_current_names_the_error_of_a_file_it_cannot_read(tmp_path: Path) -> None:
    """A locked file is not one without a ledger (`red_proofs.toml#provenance-current-hides-a-read-error`)."""
    path = tmp_path / "facts.sqlite"
    with SQLiteFactLedger(str(path), tenant_id="t"), closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        with pytest.raises(SystemExit, match="cannot read .*: database is locked"):
            main(["--tenant", "t", "provenance", "current", "--sqlite-path", str(path)])


def test_provenance_current_reads_a_file_whose_writer_was_killed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The interrupted transaction is rolled back first (`red_proofs.toml#provenance-current-opens-read-only`)."""
    path, crashed = tmp_path / "facts.sqlite", tmp_path / "crashed.sqlite"
    with SQLiteFactLedger(str(path), tenant_id="t") as ledger:
        _assert_with(ledger, (CARD,), "r")
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("PRAGMA cache_size = 1")
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("CREATE TABLE filler (body)")
        writer.execute(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 300) "
            "INSERT INTO filler SELECT randomblob(2000) FROM n"
        )
        journal = path.with_name(path.name + "-journal").read_bytes()
        crashed.write_bytes(path.read_bytes())
        crashed.with_name(crashed.name + "-journal").write_bytes(journal)
    refused = None
    try:
        main(["--tenant", "t", "provenance", "current", "--sqlite-path", str(crashed)])
    except SystemExit as error:
        refused = str(error)
    assert refused is None
    assert len(json.loads(capsys.readouterr().out)["facts"]) == 1
