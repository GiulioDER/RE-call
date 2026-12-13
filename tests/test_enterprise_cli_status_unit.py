"""Unit coverage for enterprise status and command help."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from recall.control_plane import ControlPlane
from recall.enterprise_cli import _cmd_status, main


def test_retire_help_explains_global_scope_and_tenant_check(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#cli-enterprise-retire-global-help
    red_proofs.toml#cli-enterprise-retire-pending-help
    """
    monkeypatch.setattr(sys, "argv", ["recall-enterprise", "retire", "--help"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Retire a generation across the database." in help_text
    assert "check only this tenant's route and pending migration events." in help_text


def _mock_status_db(monkeypatch, rows=(), pending_count: int = 0):
    control = ControlPlane("")
    queries: list[str] = []

    def execute(query: str, params=None) -> SimpleNamespace:
        queries.append(query)
        if "FROM recall_index_generations" in query:
            return SimpleNamespace(fetchall=lambda: rows)
        if "to_regclass" in query or "FROM recall_tenant_routes" in query:
            return SimpleNamespace(fetchone=lambda: None)
        if "SELECT count(*) FROM recall_migration_events" in query:
            return SimpleNamespace(fetchone=lambda: (pending_count,))
        if query.startswith("SET TRANSACTION") or "set_config(" in query:
            return SimpleNamespace()
        raise AssertionError(f"unexpected status query: {query}")

    conn = SimpleNamespace(execute=execute, transaction=nullcontext)
    monkeypatch.setattr(control, "_connect", lambda: nullcontext(conn))
    return control, queries


def test_status_counts_pending_events_without_loading_summaries(capsys, monkeypatch) -> None:
    control, queries = _mock_status_db(monkeypatch, pending_count=3)

    assert _cmd_status(control, "acme", as_json=True) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["pending_event_count"] == 3
    assert "pending_events" not in report
    assert sum("SELECT count(*) FROM recall_migration_events" in query for query in queries) == 1


def test_status_partitions_the_generation_registry_once(capsys, monkeypatch) -> None:
    """red_proofs.toml#enterprise-status-double-registry-scan"""
    rows = [
        ("good", "recall_chunks", "hashing", 64, "ready", 5, 2, None, None),
        ("bad", "bad table", "hashing", 64, "ready", 5, 2, None, None),
    ]
    control, queries = _mock_status_db(monkeypatch, rows)

    assert _cmd_status(control, None, as_json=True) == 0
    report = json.loads(capsys.readouterr().out)
    assert [row["generation_id"] for row in report["generations"]] == ["good"]
    assert [row["generation_id"] for row in report["invalid_generations"]] == ["bad"]
    assert sum("FROM recall_index_generations" in query for query in queries) == 1
