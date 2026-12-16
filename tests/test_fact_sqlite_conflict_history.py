"""A SQLite fact ledger handle judges a conflict on what its file holds, not on what it loaded."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pytest

from recall import fact_ledger_local
from recall.fact_ledger import (
    FACT_LEDGER_TABLE,
    SQLITE_FACT_LEDGER_DDL,
    SQLiteFactLedger,
    SQLiteMaterializationOutbox,
)
from recall.fact_redaction import LiteFactRedactor
from recall.lite import LiteStore
from recall.lite.facts import ensure_fact_tables
from recall.provenance_controller import (
    ControllerDecision,
    DecisionCode,
    EvidenceCardStore,
    FactApplicationRequest,
    FactEvent,
    ProvenanceController,
)
from recall.types import AtomicFact
from tests.fact_fixtures import COFFEE, NOW, TEA, evidence_card

TENANT = "t"
ELSEWHERE = AtomicFact(namespace="memory", subject="office", predicate="city", object="Turin")


def _apply(
    ledger: SQLiteFactLedger, fact: AtomicFact, source: str, request_id: str, links: tuple[str, ...] = ()
) -> ControllerDecision:
    card = evidence_card(fact, tenant=TENANT, generation="g1", chunk=source, source=source, links=links)
    cards = EvidenceCardStore()
    cards.put((card,))
    return ProvenanceController(
        tenant_id=TENANT, generation_id="g1", cards=cards, ledger=ledger,
        source_digest_for=lambda _: "digest", now=lambda: NOW, writer="w",
    ).apply_fact(FactApplicationRequest(fact, (card.card_id,), request_id))


@pytest.fixture
def handles(tmp_path: Path) -> Iterator[tuple[SQLiteFactLedger, SQLiteFactLedger]]:
    """Two handles opened on one empty file."""
    path = str(tmp_path / "ledger.sqlite")
    with SQLiteFactLedger(path, tenant_id=TENANT) as stale, SQLiteFactLedger(path, tenant_id=TENANT) as other:
        yield stale, other


@pytest.mark.parametrize("wrote_before", [False, True])
def test_a_stale_handle_supersedes_a_fact_another_handle_applied(
    handles: tuple[SQLiteFactLedger, SQLiteFactLedger], wrote_before: bool
) -> None:
    """The linked correction applies on the first request, whether or not the handle has written
    (`red_proofs.toml#fact-ledger-sqlite-conflict-check-reads-the-snapshot`)."""
    stale, other = handles
    if wrote_before:
        assert _apply(stale, ELSEWHERE, "office.md", "s0").code == DecisionCode.APPLIED
    old = _apply(other, TEA, "old.md", "o1")
    assert old.code == DecisionCode.APPLIED

    new = _apply(stale, COFFEE, "new.md", "s1", links=("old.md",))

    assert new.code == DecisionCode.APPLIED
    assert new.event is not None and new.event.supersedes_fact_ids == (old.fact_id,)


def test_the_conflict_read_leaves_the_handles_snapshot(
    handles: tuple[SQLiteFactLedger, SQLiteFactLedger]
) -> None:
    """`events` stays as loaded until the handle writes
    (`red_proofs.toml#fact-ledger-sqlite-conflict-read-reloads-the-snapshot`)."""
    stale, other = handles
    _apply(other, TEA, "old.md", "o1")

    history = stale.conflict_history(tenant_id=TENANT, fact=COFFEE)

    assert [event.request_id for event in history] == ["o1"]
    assert stale.events == ()


def test_the_conflict_read_reuses_current_events(handles: tuple[SQLiteFactLedger, SQLiteFactLedger]) -> None:
    """With no commit elsewhere the loaded events answer, not decoded again
    (`red_proofs.toml#fact-ledger-sqlite-conflict-read-always-decodes`)."""
    ledger, _ = handles
    _apply(ledger, TEA, "old.md", "r1")

    history = ledger.conflict_history(tenant_id=TENANT, fact=COFFEE)

    assert [id(event) for event in history] == [id(event) for event in ledger.events]


def test_the_conflict_read_refuses_another_tenant(handles: tuple[SQLiteFactLedger, SQLiteFactLedger]) -> None:
    """As the ledger's other reads do (`red_proofs.toml#fact-ledger-sqlite-conflict-read-any-tenant`)."""
    refusal = None
    try:
        handles[0].conflict_history(tenant_id="another", fact=TEA)
    except ValueError as error:
        refusal = str(error)
    assert refusal == "ledger tenant mismatch"


def _decide(ledger: SQLiteFactLedger, request_id: str, fact: AtomicFact = ELSEWHERE) -> FactEvent:
    source = f"{request_id}.md"
    card = evidence_card(fact, tenant=ledger.tenant_id, generation="g1", chunk=source, source=source)
    return ledger.record_decision(
        tenant_id=ledger.tenant_id, generation_id="g1", fact=fact, cards=(card,), request_id=request_id,
        writer="w", decision_code="CARD_TAMPERED", now=NOW,
    )


@pytest.fixture
def decoded(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """The ledger rows decoded so far, by any handle."""
    rows: list[object] = []
    decode = fact_ledger_local.decode_ledger_row

    def counted(row: tuple[object, ...]) -> FactEvent:
        rows.append(row)
        return decode(row)

    monkeypatch.setattr(fact_ledger_local, "decode_ledger_row", counted)
    return rows


def _append(path: str) -> None:
    with SQLiteFactLedger(path, tenant_id=TENANT) as other:
        _decide(other, "elsewhere")


def _append_for_another_tenant(path: str) -> None:
    with SQLiteFactLedger(path, tenant_id="another") as other:
        _decide(other, "elsewhere")


def _forget(path: str, source: str = "a.md") -> None:
    store = LiteStore(path, dim=8, tenant=TENANT)
    try:
        report = LiteFactRedactor(store).redact(erased=lambda name: name == source)
    finally:
        store.close()
    assert report.events_rewritten == 1


def _rebuild(path: str) -> None:
    store = LiteStore(path, dim=8, tenant=TENANT)
    try:
        ensure_fact_tables(store)
    finally:
        store.close()
    assert "'withdrawn'" in _table(path)


def _table(path: str) -> str:
    conn = sqlite3.connect(path)
    try:
        return str(conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (FACT_LEDGER_TABLE,)).fetchone()[0])
    finally:
        conn.close()


def _in_file(path: str) -> list[FactEvent]:
    with SQLiteFactLedger(path, tenant_id=TENANT) as fresh:
        return list(fresh.events)


def _by_id(events: Iterable[FactEvent]) -> list[FactEvent]:
    return sorted(events, key=lambda event: event.event_id)


def test_deliveries_in_the_ledgers_file_decode_no_history(tmp_path: Path, decoded: list[object]) -> None:
    """Neither a write nor a conflict read does after the outbox commits
    (`red_proofs.toml#fact-ledger-sqlite-any-commit-decodes-the-history`)."""
    path = str(tmp_path / "ledger.sqlite")
    with SQLiteFactLedger(path, tenant_id=TENANT) as ledger, SQLiteMaterializationOutbox(
        path, tenant_id=TENANT
    ) as outbox:
        event = _decide(ledger, "a")
        for request_id in ("b", "c"):
            outbox.enqueue(event)
            (claimed,) = outbox.claim(tenant_id=TENANT)
            outbox.mark_applied(tenant_id=TENANT, event_id=claimed.event_id)
            ledger.conflict_history(tenant_id=TENANT, fact=TEA)
            event = _decide(ledger, request_id)
        assert decoded == []
        assert _by_id(ledger.events) == _by_id(_in_file(path))


@pytest.mark.parametrize("forgot_before", [False, True])
@pytest.mark.parametrize(("change", "decodes"), [
    pytest.param(_append, True, id="append"),
    pytest.param(_forget, True, id="redaction"),
    pytest.param(_append_for_another_tenant, False, id="another-tenant"),
])
def test_a_handle_decodes_the_history_once_when_its_rows_changed(
    tmp_path: Path, decoded: list[object], change: Callable[[str], None], decodes: bool, forgot_before: bool
) -> None:
    """And then answers with the rows as they are
    (`red_proofs.toml#fact-ledger-sqlite-append-elsewhere-is-missed`,
    `red_proofs.toml#fact-ledger-sqlite-redaction-elsewhere-is-missed`,
    `red_proofs.toml#fact-ledger-sqlite-later-redaction-is-missed`,
    `red_proofs.toml#fact-ledger-sqlite-another-tenants-append-decodes`)."""
    path = str(tmp_path / "ledger.sqlite")
    with SQLiteFactLedger(path, tenant_id=TENANT) as ledger:
        _decide(ledger, "a", TEA)
        _decide(ledger, "b", COFFEE)
        if forgot_before:
            _forget(path, "b.md")
            _decide(ledger, "c")
        change(path)
        held = _in_file(path)

        decoded.clear()
        history = ledger.conflict_history(tenant_id=TENANT, fact=TEA)
        assert (_by_id(history), len(decoded)) == (_by_id(held), len(held) if decodes else 0)

        decoded.clear()
        _decide(ledger, "d")
        assert len(decoded) == (len(held) if decodes else 0)
        _decide(ledger, "e")
        assert len(decoded) == (len(held) if decodes else 0)
        assert _by_id(ledger.events) == _by_id(_in_file(path))


def test_a_rebuilt_table_is_not_decoded_again(tmp_path: Path, decoded: list[object]) -> None:
    """A lite store's rebuild keeps every row
    (`red_proofs.toml#fact-ledger-sqlite-any-commit-decodes-the-history`)."""
    path = str(tmp_path / "ledger.sqlite")
    conn = sqlite3.connect(path)
    conn.executescript(SQLITE_FACT_LEDGER_DDL.replace(", 'withdrawn'", ""))
    conn.close()
    with SQLiteFactLedger(path, tenant_id=TENANT) as ledger:
        _decide(ledger, "a", TEA)
        assert "'withdrawn'" not in _table(path)
        _rebuild(path)
        _decide(ledger, "b")
        assert decoded == []
        assert _by_id(ledger.events) == _by_id(_in_file(path))


def test_a_failed_write_does_not_hide_a_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The next write still reads the redacted rows
    (`red_proofs.toml#fact-ledger-sqlite-failed-write-hides-a-redaction`)."""
    path = str(tmp_path / "ledger.sqlite")

    def fail(_events: object) -> None:
        raise sqlite3.OperationalError("disk full")

    with SQLiteFactLedger(path, tenant_id=TENANT) as ledger:
        _decide(ledger, "a", TEA)
        loaded = ledger.events
        _forget(path)
        failure = None
        with monkeypatch.context() as patch:
            patch.setattr(ledger, "_persist_in_transaction", fail)
            try:
                _decide(ledger, "b")
            except sqlite3.OperationalError as error:
                failure = str(error)
        assert (failure, ledger.events) == ("disk full", loaded)

        _decide(ledger, "c")
        assert _by_id(ledger.events) == _by_id(_in_file(path))
