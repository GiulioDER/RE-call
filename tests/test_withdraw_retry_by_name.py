"""A withdrawal re-run by the name a search hit shows completes its fact cleanup (issue 1616).

`recall withdraw rate.md --yes` resolves the root-relative name to the memo's absolute source and
deletes its chunks; its fact cleanup can then fail, and the CLI says to re-run with the same names.
The re-run finds no rows under that name, so the cleanup must reach what the first attempt erased.

Invariants and the failure each one catches:
- W1 (lite) a re-run by the relative name withdraws the fact the first attempt left current.
- W2 (lite) after a failed redaction, a re-run by the relative name erases a receipt that names
  the memo only by its absolute source, and keeps one naming another memo.
- W3 (PostgreSQL legacy table) W1 on a disposable table and tenant.

Red proof: `tests/red_proofs.toml#withdraw-rerun-drops-unseen-names`.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from recall.embeddings import resolve_embedder
from recall.fact_ledger import PostgresFactLedger
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import FactApplicationRequest, ProvenanceController
from recall.store import PgVectorStore
from recall.types import AtomicFact
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # _offline: autouse fixture
from tests.test_lite_cli import _MEMOS, _dsn, _memos

HASHING_DIM = resolve_embedder("hashing", env={}).dim
RATE = AtomicFact(namespace="memory", subject="api", predicate="rate_limit", object="100")


@pytest.fixture
def lite(tmp_path: Path) -> Iterator[tuple[list[str], Path]]:
    """The CLI arguments for a lite store holding `_MEMOS`, and the folder they were indexed from."""
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", _dsn(tmp_path)]
    run_cli([*base, "index", str(folder)])
    yield base, folder


def _lite_store(tmp_path: Path) -> LiteStore:
    return LiteStore(tmp_path / "store" / "memory.db", dim=HASHING_DIM)


def _apply(store: Any, cards: Any, ledger: Any, source: str, name: str) -> None:
    """Apply RATE with one card citing `source`'s first chunk under `name`, as `recall_apply_fact` does."""
    chunk = sorted(store.chunk_ids_for_sources([source])[source])[0]
    card = evidence_card(RATE, tenant=store.tenant, generation="g1", chunk=chunk, source=name)
    cards.put((card,))
    ProvenanceController(
        tenant_id=store.tenant, generation_id="g1", cards=cards, ledger=ledger,
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="withdraw-retry-test",
    ).apply_fact(FactApplicationRequest(RATE, (card.card_id,), "r1"))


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


@requires_db
def test_w3_a_rerun_by_relative_name_finishes_the_withdrawal_on_postgres(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#withdraw-rerun-drops-unseen-names"""
    tenant = f"withdraw-retry-{uuid4().hex[:12]}"
    folder = _memos(tmp_path / "mem", _MEMOS)
    base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "--tenant", tenant]
    run_cli([*base, "index", str(folder)])
    rate = str((folder / "rate.md").resolve())
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=tenant)
    with PgVectorStore(TEST_DSN, dim=HASHING_DIM, table=cli_table, tenant=tenant) as store:
        _apply(store, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant), ledger, rate, "rate.md")

    with monkeypatch.context() as patch:
        patch.setattr(PostgresFactLedger, "withdraw_forgotten", _refuse)
        failed = run_cli([*base, "withdraw", "rate.md", "--yes"])
    assert "re-run this withdraw" in failed, failed
    assert _current(ledger, tenant) == ["100"]

    rerun = run_cli([*base, "withdraw", "rate.md", "--yes"])
    assert _current(PostgresFactLedger(TEST_DSN, tenant_id=tenant), tenant) == [], (
        f"the re-run did not finish the withdrawal on PostgreSQL: {rerun}"
    )
