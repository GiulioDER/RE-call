import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from recall import memory_inspection
from recall_mcp import server_memory_admin
from recall_mcp.server_common import _ToolDeps


def test_stats_keeps_global_observability_on_local_stdio(monkeypatch):
    """Cites red_proofs.toml#mcp-stats-scopes-process-metrics."""
    store = SimpleNamespace(tenant="fixture", count=lambda: 3, newest_indexed_at=lambda: None)
    state = {"stores": object(), "embedder": object()}
    process_metrics = {"counters": {"fixture_health": 1}, "histograms": {}}
    snapshot = Mock(return_value=process_metrics)
    monkeypatch.setattr(memory_inspection.METRICS, "snapshot", snapshot)
    monkeypatch.setattr(server_memory_admin, "_to_thread", AsyncMock(side_effect=lambda task: task()))
    tools = {}

    def register(*, name, **options):
        def add(tool):
            tools[name] = tool
            return tool

        return add

    server_memory_admin._register_recall_stats(
        Mock(tool=register),
        _ToolDeps(
            require=AsyncMock(return_value=store),
            require_mutation=AsyncMock(),
            record_mutation_result=AsyncMock(),
            state=lambda _ctx: state,
            current_tenant=lambda _state: store.tenant,
            access_context=Mock(),
            answer_backend_configured=False,
        ),
    )
    stats = tools["recall_stats"]
    routed = json.loads(asyncio.run(stats(ctx=None)))
    assert routed["chunks"] == 3
    assert routed["metrics"] == {}
    snapshot.assert_not_called()

    state["stores"] = None
    local = json.loads(asyncio.run(stats(ctx=None)))
    assert local["metrics"] == process_metrics
    snapshot.assert_called_once_with()
