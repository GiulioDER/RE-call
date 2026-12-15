"""Receipt reconciliation selects its ledger by database and tenant."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from recall import cli
from recall.cli_commands import idempotency_cmd


def test_reconcile_refuses_a_scratch_table_before_opening_the_receipt_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """red_proofs.toml#idempotency-reconcile-refuses-scratch-table"""
    opened_tables: list[object] = []

    def open_store(*_args: object, **kwargs: object) -> nullcontext[SimpleNamespace]:
        opened_tables.append(kwargs.get("table"))
        return nullcontext(SimpleNamespace(get_operation_receipt=lambda *_args, **_kwargs: None))

    monkeypatch.setattr(cli, "_DOTENV_ERROR", None)
    monkeypatch.setattr(idempotency_cmd, "PgVectorStore", open_store)

    refusal = None
    try:
        cli.main([
            "--dsn", "postgresql://localhost/unused", "--table", "scratch_chunks",
            "idempotency", "reconcile", "--key", "receipt-1", "--operation", "recall_index",
            "--fingerprint", "operator-fingerprint", "--result-file", str(tmp_path / "unused.json"),
        ])
    except SystemExit as exc:
        refusal = str(exc)

    assert not opened_tables
    assert refusal is not None and "--table" in refusal and "receipt" in refusal
