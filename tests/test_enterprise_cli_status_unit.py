"""Unit coverage for the count-only enterprise status report."""

import json
from types import SimpleNamespace

from recall.enterprise_cli import _cmd_status


def test_status_counts_pending_events_without_loading_summaries(capsys) -> None:
    class Control:
        def generations(self):
            return []

        def invalid_generations(self):
            return []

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
