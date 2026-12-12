"""Unit coverage for the count-only enterprise status report."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

from recall.control_plane import ControlPlane
from recall.enterprise_cli import _cmd_status


def test_status_counts_pending_events_without_loading_summaries(capsys) -> None:
    class Control:
        def generation_registry(self):
            return [], []

        def ledger_state(self):
            return SimpleNamespace(describe=lambda: "control plane ledger is current")

        def route_summary(self, tenant):
            return None

        def pending_count(self, tenant):
            return 3

        def pending_event_summaries(self, tenant):
            raise AssertionError("status must use the count-only query")

    assert _cmd_status(Control(), "acme", as_json=True) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["pending_event_count"] == 3
    assert "pending_events" not in report



def test_status_partitions_the_generation_registry_once(capsys, monkeypatch) -> None:
    """red_proofs.toml#enterprise-status-double-registry-scan"""
    control = ControlPlane("")
    rows = [
        ("good", "recall_chunks", "hashing", 64, "ready", 5, 2, None, None),
        ("bad", "bad table", "hashing", 64, "ready", 5, 2, None, None),
    ]
    queries: list[str] = []

    def execute(query: str) -> SimpleNamespace:
        queries.append(query)
        return SimpleNamespace(fetchall=lambda: rows)

    monkeypatch.setattr(control, "_connect", lambda: nullcontext(SimpleNamespace(execute=execute)))
    monkeypatch.setattr(control, "ledger_state", lambda: SimpleNamespace(describe=lambda: "current"))

    assert _cmd_status(control, None, as_json=True) == 0
    report = json.loads(capsys.readouterr().out)
    assert [row["generation_id"] for row in report["generations"]] == ["good"]
    assert [row["generation_id"] for row in report["invalid_generations"]] == ["bad"]
    assert len(queries) == 1
