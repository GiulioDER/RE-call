"""A withdrawal re-run by the name a search hit shows completes its fact cleanup (issue 1616).

`recall withdraw rate.md --yes` resolves the root-relative name to the memo's absolute source and
deletes its chunks; its fact cleanup can then fail, and the CLI says to re-run with the same names.
The re-run finds no rows under that name, so the cleanup must reach what the first attempt erased.

Invariants and the failure each one catches:
- W1 (lite) a re-run by the relative name withdraws the fact the first attempt left current.
- W2 (lite) after a failed redaction, a re-run by the relative name erases a receipt that names
  the memo only by its absolute source, and keeps one naming another memo.
- W3 (PostgreSQL legacy table) W1 on a disposable table and tenant.
- W4 (PostgreSQL) W3 with both attempts run as a role holding only `serving_grants`, and fact
  writes through a controller role, as deployed.
- W5 (PostgreSQL) W3 with `--table` named in mixed case.
- W6 (PostgreSQL) W3 with the erased chunk id reused, between the attempts, by another memo with
  different text: the re-run withdraws the erased memo's fact and keeps the one the reused chunk
  supports.
- W7 (lite) a re-run by the relative name withdraws a fact whose card names the memo by its stored
  source, which only the first attempt's records tie to the name typed.
- W8 (lite) a bare name never revives an earlier forget of a namesake pruned since: its fact stays.

Each test's docstring cites its rows of the ledger, `red_proofs.toml#withdraw-rerun-drops-unseen-names` and others.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest

from recall.embeddings import resolve_embedder
from recall.fact_ledger import PostgresFactLedger
from recall.fact_retraction import FACT_WRITE_DSN_ENV
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import FactApplicationRequest, ProvenanceController
from recall.schema import LEDGER_TABLE, apply_migrations, controller_grants, serving_grants
from recall.store import PgVectorStore
from recall.types import AtomicFact, Chunk
from tests.conftest import TEST_DSN, require_db, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # _offline: autouse fixture
from tests.test_lite_cli import _MEMOS, _dsn, _memos

HASHING_DIM = resolve_embedder("hashing", env={}).dim
RATE = AtomicFact(namespace="memory", subject="api", predicate="rate_limit", object="100")
QUOTA = AtomicFact(namespace="memory", subject="user", predicate="storage_quota", object="5 GB")


@pytest.fixture
def lite(tmp_path: Path) -> Iterator[tuple[list[str], Path]]:
    """The CLI arguments for a lite store holding `_MEMOS`, and the folder they were indexed from."""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    run_cli([*base, "index", str(folder)])
    yield base, folder


def _lite_store(tmp_path: Path) -> LiteStore:
    return LiteStore(tmp_path / "store" / "memory.db", dim=HASHING_DIM)


def _apply(
    store: Any, cards: Any, ledger: Any, source: str, name: str, *, fact: AtomicFact = RATE, request_id: str = "r1"
) -> None:
    """Apply `fact` with one card citing `source`'s first chunk under `name`, as `recall_apply_fact` does."""
    chunk = sorted(store.chunk_ids_for_sources([source])[source])[0]
    card = evidence_card(fact, tenant=store.tenant, generation="g1", chunk=chunk, source=name)
    cards.put((card,))
    ProvenanceController(
        tenant_id=store.tenant, generation_id="g1", cards=cards, ledger=ledger,
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="withdraw-retry-test",
    ).apply_fact(FactApplicationRequest(fact, (card.card_id,), request_id))


def _current(ledger: Any, tenant: str) -> list[object]:
    return [event.fact.object for event in ledger.current(tenant_id=tenant, now=NOW) if event.fact]


def _refuse(*_args: object, **_kwargs: object) -> object:
    raise sqlite3.OperationalError("disk I/O error")


def test_w1_a_rerun_by_relative_name_finishes_the_withdrawal(
    tmp_path: Path, lite: tuple[list[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#withdraw-rerun-drops-unseen-names"""
    base, folder = lite
    rate = str((folder / "rate.md").resolve())
    with _lite_store(tmp_path) as store:
        _apply(store, LiteEvidenceCardStore(store), LiteFactLedger(store), rate, "rate.md")

    with monkeypatch.context() as patch:
        patch.setattr(LiteFactLedger, "withdraw_forgotten", _refuse)
        failed = run_cli([*base, "withdraw", "rate.md", "--yes"])
    assert "re-run this withdraw" in failed, failed
    with _lite_store(tmp_path) as store:
        assert rate not in set(store.source_content_hashes()), failed
        assert _current(LiteFactLedger(store), store.tenant) == ["100"]

    rerun = run_cli([*base, "withdraw", "rate.md", "--yes"])
    with _lite_store(tmp_path) as store:
        assert _current(LiteFactLedger(store), store.tenant) == [], f"the re-run did not finish the withdrawal: {rerun}"


def test_w2_a_rerun_by_relative_name_erases_a_receipt_naming_the_source(
    tmp_path: Path, lite: tuple[list[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#withdraw-rerun-drops-unseen-names

    The card cites `rate.md`; the receipt names `/…/rate.md`, which only the first attempt's
    records tie back to that name.
    """
    from recall import fact_redaction

    base, folder = lite
    rate = str((folder / "rate.md").resolve())
    deploy = str((folder / "deploy.md").resolve())
    with _lite_store(tmp_path) as store:
        _apply(store, LiteEvidenceCardStore(store), LiteFactLedger(store), rate, "rate.md")
        for key, used in (("k-rate", rate), ("k-deploy", deploy)):
            store.record_operation_receipt(key, json.dumps({"used": [used]}), operation="recall_report_use")

    with monkeypatch.context() as patch:
        patch.setattr(fact_redaction, "plan_redaction", _refuse)
        failed = run_cli([*base, "withdraw", "rate.md", "--yes"])
    assert "re-run this withdraw" in failed, failed

    run_cli([*base, "withdraw", "rate.md", "--yes"])
    with _lite_store(tmp_path) as store:
        kept = {key: store.get_operation_receipt(key, operation="recall_report_use") for key in ("k-rate", "k-deploy")}
    assert kept["k-rate"] is None, f"the withdrawn memo's receipt survived the re-run: {kept}"
    assert kept["k-deploy"] is not None, f"a receipt naming another memo was erased: {kept}"


def test_w7_a_rerun_by_relative_name_reaches_a_card_naming_the_stored_source(
    tmp_path: Path, lite: tuple[list[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: both the names and the aliases the first attempt recorded lead the typed name to its source.

    The card names the memo by its stored source, `/…/rate.md`, and the re-run is typed `rate.md`,
    which resolves to nothing once the chunks are gone.
    """
    base, folder = lite
    rate = str((folder / "rate.md").resolve())
    with _lite_store(tmp_path) as store:
        _apply(store, LiteEvidenceCardStore(store), LiteFactLedger(store), rate, rate)

    with monkeypatch.context() as patch:
        patch.setattr(LiteFactLedger, "withdraw_forgotten", _refuse)
        failed = run_cli([*base, "withdraw", "rate.md", "--yes"])
    assert "re-run this withdraw" in failed, failed

    rerun = run_cli([*base, "withdraw", "rate.md", "--yes"])
    with _lite_store(tmp_path) as store:
        assert _current(LiteFactLedger(store), store.tenant) == [], (
            f"the re-run missed the card naming the stored source: {rerun}"
        )


def test_w8_a_bare_name_never_revives_the_forget_of_a_pruned_namesake(tmp_path: Path) -> None:
    """red_proofs.toml#recorded-sources-keep-pruned-ones

    /A/x.md is forgotten (recorded under `x.md`), indexed again, stated GATE, then pruned from disk:
    a state, not a decision. Withdrawing `x.md`, which now names /B/x.md alone, must not read /A's
    old forget record as this erasure's evidence, so GATE stays current.
    """
    from recall.memory_lifecycle import forget_memory, withdraw_memory
    from tests.test_fact_retraction import DIM, current
    from tests.test_fact_retraction_hunt_cca import _apply as apply_door
    from tests.test_fact_retraction_hunt_cca import _prune, _two_roots

    gate = AtomicFact(namespace="memory", subject="user", predicate="gate_code", object="7731")
    store = _two_roots(tmp_path / "memory.db")
    apply_door(store, "A", "r1")
    forget_memory(store, ["/A/x.md"])
    store.upsert([Chunk("chunk-A", "/A/x.md", "text of A/x.md", {"file": "x.md"})], [[1.0] + [0.0] * (DIM - 1)])
    _apply(store, LiteEvidenceCardStore(store), LiteFactLedger(store), "/A/x.md", "x.md", fact=gate, request_id="r2")
    _prune(store, "A")
    assert current(store) == ["7731"]

    result = withdraw_memory(store, ["x.md"])

    assert result.sources_withdrawn == ["x.md"], result.message
    assert current(store) == ["7731"], f"a bare name revived the forget of a pruned namesake: {result.message}"


class _Postgres:
    """A legacy PostgreSQL table holding `_MEMOS` under a fresh tenant, indexed by the CLI as the
    test database's own role; `withdraw` runs the CLI as `run_dsn` (that role, or another)."""

    def __init__(self, tmp_path: Path, table: str, run_dsn: str = TEST_DSN) -> None:
        self.tenant = f"withdraw-retry-{uuid4().hex[:12]}"
        self.table = table
        self.rate = str((_memos(tmp_path / "mem", _MEMOS) / "rate.md").resolve())
        self.run_dsn = run_dsn
        self._args = ["--embedder", "hashing", "--table", table, "--tenant", self.tenant]
        run_cli(["--dsn", TEST_DSN, *self._args, "index", str(tmp_path / "mem")])

    def store(self) -> PgVectorStore:
        return PgVectorStore(TEST_DSN, dim=HASHING_DIM, table=self.table, tenant=self.tenant)

    def ledger(self) -> PostgresFactLedger:
        return PostgresFactLedger(TEST_DSN, tenant_id=self.tenant)

    def apply(self, fact: AtomicFact, source: str, name: str, request_id: str) -> None:
        with self.store() as store:
            cards = PostgresEvidenceCardStore(TEST_DSN, tenant_id=self.tenant)
            _apply(store, cards, self.ledger(), source, name, fact=fact, request_id=request_id)

    def withdraw(self, name: str) -> str:
        return run_cli(["--dsn", self.run_dsn, *self._args, "withdraw", name, "--yes"])

    def failed_then_rerun(self, monkeypatch: pytest.MonkeyPatch, between: Callable[[], None] = lambda: None) -> str:
        """Withdraw `rate.md` with the fact withdrawal failing, run `between`, then re-run it."""
        with monkeypatch.context() as patch:
            patch.setattr(PostgresFactLedger, "withdraw_forgotten", _refuse)
            failed = self.withdraw("rate.md")
        assert "re-run this withdraw" in failed, failed
        with self.store() as store:
            assert not store.sources_present([self.rate]), failed
        assert _current(self.ledger(), self.tenant) == ["100"], failed
        between()
        return self.withdraw("rate.md")


@requires_db
def test_w3_a_rerun_by_relative_name_finishes_the_withdrawal_on_postgres(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#withdraw-rerun-drops-unseen-names"""
    pg = _Postgres(tmp_path, cli_table)
    pg.apply(RATE, pg.rate, "rate.md", "r1")
    rerun = pg.failed_then_rerun(monkeypatch)
    assert _current(pg.ledger(), pg.tenant) == [], f"the re-run did not finish the withdrawal on PostgreSQL: {rerun}"


@requires_db
def test_w4_a_rerun_as_the_serving_role_finishes_the_withdrawal(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#withdraw-rerun-drops-unseen-names

    Both attempts run as a login role holding exactly `serving_grants` for the table, not as the
    test database's owner. A serving role cannot append a fact event (`controller_grants`), so,
    as deployed, the erasure writes the fact ledger through a controller role named by
    `RECALL_FACT_WRITE_DSN`.
    """
    from tests.test_fact_current_postgres import role

    with (
        role(lambda grantee: serving_grants(grantee, table=cli_table)) as dsn,
        role(controller_grants) as controller,
    ):
        monkeypatch.setenv(FACT_WRITE_DSN_ENV, controller)
        pg = _Postgres(tmp_path, cli_table, run_dsn=dsn)
        pg.apply(RATE, pg.rate, "rate.md", "r1")
        rerun = pg.failed_then_rerun(monkeypatch)
        assert _current(pg.ledger(), pg.tenant) == [], f"the re-run as the serving role did not finish: {rerun}"


@pytest.fixture
def mixed_case_table() -> Iterator[str]:
    """A migrated table named in mixed case, as an operator may type `--table`; dropped afterwards.
    The migrator and `PgVectorStore` interpolate it unquoted, so PostgreSQL folds it to lower case."""
    require_db()
    name = "Withdraw_Retry_" + uuid4().hex[:8]
    apply_migrations(TEST_DSN, table=name, dim=HASHING_DIM)
    yield name
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {name}")
        conn.execute(f"DELETE FROM {LEDGER_TABLE} WHERE lower(target_table) = lower(%s)", (name,))


@requires_db
def test_w5_a_rerun_with_a_mixed_case_table_finishes_the_withdrawal(
    tmp_path: Path, mixed_case_table: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#withdraw-rerun-drops-unseen-names"""
    pg = _Postgres(tmp_path, mixed_case_table)
    pg.apply(RATE, pg.rate, "rate.md", "r1")
    rerun = pg.failed_then_rerun(monkeypatch)
    assert _current(pg.ledger(), pg.tenant) == [], f"the re-run on {mixed_case_table} did not finish: {rerun}"


@requires_db
def test_w6_a_reused_chunk_id_keeps_its_new_evidence(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#withdraw-rerun-drops-unseen-names

    Between the attempts another memo is stored under the chunk id the first attempt erased, with
    different text, and a fact is applied from it. The re-run withdraws the erased memo's fact and
    keeps the one the reused chunk supports: an erased chunk id that is served again is evidence.
    """
    pg = _Postgres(tmp_path, cli_table)
    pg.apply(RATE, pg.rate, "rate.md", "r1")
    with pg.store() as store:
        erased = sorted(store.chunk_ids_for_sources([pg.rate])[pg.rate])[0]
    other = str(tmp_path / "elsewhere" / "quota.md")

    def reuse() -> None:
        with pg.store() as store:
            store.upsert(
                [Chunk(erased, other, "The storage quota is 5 GB per user.", {"file": "quota.md"})],
                [[1.0] + [0.0] * (HASHING_DIM - 1)],
            )
        pg.apply(QUOTA, other, "quota.md", "r2")

    rerun = pg.failed_then_rerun(monkeypatch, between=reuse)
    assert _current(pg.ledger(), pg.tenant) == ["5 GB"], (
        f"the re-run withdrew the reused chunk's fact, or left the erased memo's: {rerun}"
    )
