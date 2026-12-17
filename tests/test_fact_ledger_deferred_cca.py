"""The fact ledger's neighbours keep what they stored and give back what they opened."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import psycopg
import pytest

from recall import fact_ledger, provenance_cards
from recall.fact_current import SQLiteCurrentFacts
from recall.fact_ledger import SQLiteFactLedger, SQLiteMaterializationOutbox
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore
from recall.provenance_cards import EVIDENCE_CARD_TABLE, SQLiteEvidenceCardStore
from tests.fact_fixtures import COFFEE, TEA, evidence_card

TENANT = "t"
CARD = evidence_card(TEA, tenant=TENANT, generation="g1", chunk="a.md", source="a.md")
OTHER_CARD = evidence_card(COFFEE, tenant=TENANT, generation="g1", chunk="b.md", source="b.md")
THIRD_CARD = evidence_card(TEA, tenant=TENANT, generation="g1", chunk="c.md", source="c.md")


@contextmanager
def _sqlite_cards(path: Path) -> Iterator[SQLiteEvidenceCardStore]:
    with SQLiteEvidenceCardStore(str(path), tenant_id=TENANT) as cards:
        yield cards


@contextmanager
def _lite_cards(path: Path) -> Iterator[LiteEvidenceCardStore]:
    store = LiteStore(path, dim=3, tenant=TENANT)
    try:
        yield LiteEvidenceCardStore(store)
    finally:
        store.close()


every_card_file = pytest.mark.parametrize("open_cards", [
    pytest.param(_sqlite_cards, id="sqlite"), pytest.param(_lite_cards, id="lite"),
])


def _run(path: Path, *statements: str) -> None:
    with closing(sqlite3.connect(path, isolation_level=None, timeout=0.1)) as conn:
        for statement in statements:
            conn.execute(statement)


def _stored(path: Path) -> list[Any]:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(f"SELECT rowid, * FROM {EVIDENCE_CARD_TABLE} ORDER BY card_id").fetchall()


def _replace_card(path: Path, **new: str) -> bool:
    """Run an `INSERT OR REPLACE` of the file's first card with the `new` SQL values; whether the file
    still holds the rows it held."""
    values = {"rowid": "NULL", "chunk_id": "'forged'", **new}
    columns = ("rowid", "card_id", "tenant_id", "generation_id", "chunk_id", "source_digest", "card", "indexed_at")
    before = _stored(path)
    _run(
        path,
        f"INSERT OR REPLACE INTO {EVIDENCE_CARD_TABLE} ({', '.join(columns)}) "
        f"SELECT {', '.join(values.get(name, name) for name in columns)} "
        f"FROM {EVIDENCE_CARD_TABLE} ORDER BY rowid LIMIT 1",
    )
    return _stored(path) == before


@every_card_file
@pytest.mark.parametrize("new", [
    pytest.param({}, id="card_id"), pytest.param({"card_id": "'card_other'", "rowid": "rowid"}, id="rowid"),
])
def test_a_stored_card_cannot_be_replaced(
    tmp_path: Path, open_cards: Callable[[Path], Any], new: dict[str, str]
) -> None:
    """Whichever key the new row shares with it (`red_proofs.toml#evidence-card-replace-by-card-id`,
    `red_proofs.toml#evidence-card-replace-by-rowid`)."""
    path = tmp_path / "cards.sqlite"
    with open_cards(path) as cards:
        cards.put((CARD, OTHER_CARD))
    assert _replace_card(path, **new)


@every_card_file
def test_an_older_card_file_keeps_its_cards_once_written(
    tmp_path: Path, open_cards: Callable[[Path], Any]
) -> None:
    """A file of a release without the trigger gains it with its next card
    (`red_proofs.toml#evidence-card-write-adds-no-trigger`)."""
    path = tmp_path / "cards.sqlite"
    with open_cards(path) as cards:
        cards.put((CARD,))
    _run(path, f"DROP TRIGGER IF EXISTS {EVIDENCE_CARD_TABLE}_no_replace")
    with open_cards(path) as cards:
        cards.put((OTHER_CARD,))
    assert _replace_card(path)


@every_card_file
def test_a_stored_card_may_be_put_again(tmp_path: Path, open_cards: Callable[[Path], Any]) -> None:
    """Evidence read twice puts its cards twice (`red_proofs.toml#evidence-card-trigger-refuses-a-repeat`)."""
    path = tmp_path / "cards.sqlite"
    refused = None
    with open_cards(path) as cards:
        cards.put((CARD,))
        try:
            cards.put((CARD, OTHER_CARD))
        except sqlite3.IntegrityError as error:
            refused = str(error)
        assert (refused, cards.resolve(CARD.card_id), cards.resolve(OTHER_CARD.card_id)) == (None, CARD, OTHER_CARD)


@every_card_file
@pytest.mark.parametrize("rowid", [-1, -2])
def test_a_card_stored_at_a_negative_rowid_does_not_stop_the_next(
    tmp_path: Path, open_cards: Callable[[Path], Any], rowid: int
) -> None:
    """An older file may hold one (`red_proofs.toml#evidence-card-negative-rowid-blocks-puts`)."""
    path = tmp_path / "cards.sqlite"
    with open_cards(path) as cards:
        cards.put((CARD,))
    _run(
        path, f"DROP TRIGGER IF EXISTS {EVIDENCE_CARD_TABLE}_no_replace",
        f"DROP TRIGGER {EVIDENCE_CARD_TABLE}_no_update",
        f"UPDATE {EVIDENCE_CARD_TABLE} SET rowid = {rowid}",
    )
    refused = None
    with open_cards(path) as cards:
        for card in (OTHER_CARD, THIRD_CARD):
            try:
                cards.put((card,))
            except ValueError as error:
                refused = str(error)
    assert (refused, len(_stored(path))) == (None, 3)


def test_closing_the_card_store_waits_for_a_write_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The write commits, then the store closes (`red_proofs.toml#evidence-card-close-takes-no-lock`)."""
    path = tmp_path / "cards.sqlite"
    cards = SQLiteEvidenceCardStore(str(path), tenant_id=TENANT)
    put_cards = provenance_cards._sqlite_put_cards
    closed = threading.Event()

    def close() -> None:
        cards.close()
        closed.set()

    closer = threading.Thread(target=close)

    def put_while_closing(*args: Any) -> None:
        closer.start()
        closed.wait(0.5)
        put_cards(*args)

    monkeypatch.setattr(provenance_cards, "_sqlite_put_cards", put_while_closing)
    refused = None
    try:
        cards.put((CARD,))
    except sqlite3.ProgrammingError as error:
        refused = str(error)
    closer.join()
    assert (refused, len(_stored(path)), closed.is_set()) == (None, 1, True)


def test_a_current_facts_write_whose_commit_fails_is_rolled_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The connection is left outside a transaction and the next writer is not locked out
    (`red_proofs.toml#fact-current-failed-commit-leaves-the-transaction-open`)."""
    path = tmp_path / "facts.sqlite"
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.executescript(
            "PRAGMA foreign_keys = ON; CREATE TABLE parent (id PRIMARY KEY); "
            "CREATE TABLE child (id REFERENCES parent (id) DEFERRABLE INITIALLY DEFERRED);"
        )
        monkeypatch.setattr(
            "recall.fact_current.reconcile_tables", lambda _tables: conn.execute("INSERT INTO child VALUES (1)")
        )
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            SQLiteCurrentFacts(conn, tenant_id=TENANT).reconcile()
        assert not conn.in_transaction
        _run(path, "INSERT INTO parent VALUES (2)")


@pytest.mark.parametrize("opened", [SQLiteFactLedger, SQLiteMaterializationOutbox, SQLiteEvidenceCardStore])
def test_a_fact_file_waits_for_another_writer_as_long_as_the_lite_store(opened: Any, tmp_path: Path) -> None:
    """Both can be the same file, so a writer it waits out must not fail a fact write
    (`red_proofs.toml#fact-ledger-sqlite-default-busy-timeout`)."""
    path = tmp_path / "facts.sqlite"
    store = LiteStore(path, dim=3, tenant=TENANT)
    try:
        with closing(opened(str(path), tenant_id=TENANT)) as facts:
            waits = [conn.execute("PRAGMA busy_timeout").fetchone()[0] for conn in (facts._conn, store._conn)]
    finally:
        store.close()
    assert waits == [30_000, 30_000]


@pytest.mark.parametrize("failing", ["set_config", "statement_timeout"])
def test_a_tenant_connection_whose_settings_fail_is_closed(failing: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not left to garbage collection (`red_proofs.toml#fact-connection-left-open-when-settings-fail`)."""

    class Connection:
        closed = False

        def execute(self, sql: str, _params: object = None) -> None:
            if failing in sql:
                raise psycopg.OperationalError("the server went away")

        def close(self) -> None:
            self.closed = True

    conn = Connection()
    monkeypatch.setattr(psycopg, "connect", lambda *_args, **_kwargs: conn)
    with pytest.raises(psycopg.OperationalError, match="went away"):
        fact_ledger.connect_tenant("postgresql://unused", TENANT, 1000)
    assert conn.closed
