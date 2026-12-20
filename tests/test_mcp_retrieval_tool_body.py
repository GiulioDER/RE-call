"""`recall_search` and `recall_evidence` differ in exactly what they are meant to, and no more.

Both tools run one shared body (plan, timer, federated execution, run, trust-refusal mapping,
render). What each must keep of its own is pinned here, at the registered MCP tool itself: the
latency metric's `tool` tag, and the federation mode. Evidence forces federation `off`, because
evidence cards are persisted through the primary store's provenance controller and a rescued hit
from another tenant must not be revalidated as the primary tenant's; search serves the configured
mode.

Red proofs (2026-09-24, base ``6ad0764f``), node
``tests/test_mcp_retrieval_tool_body.py::test_each_retrieval_tool_keeps_its_metric_tag_and_federation_mode``:

* mutating ``recall_evidence`` to pass ``_federation_config_for(state)`` unchanged fails with
  ``assert ('evidence', 'active') == ('evidence', 'off')``;
* mutating ``recall_evidence``'s timer tag to ``"search"`` fails with
  ``assert ('search', 'off') == ('evidence', 'off')``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from recall.federation import FederationConfig
from recall.observability import METRICS
from recall.application.evidence_cards import EvidenceRegistrationStale, _register_postgres_cards_locked
from recall_mcp.server import build_server
from recall_mcp.settings import Settings
from tests.server_modules import setattr_on_server


class _Stop(Exception):
    """Raised from the stubbed federated execution once it has recorded its inputs."""


class _Plan:
    def as_dict(self) -> dict[str, object]:
        return {}


def _call(name: str, monkeypatch, *, register: Callable[[], None] | None = None) -> tuple[str, str]:
    seen: dict[str, str] = {}

    @contextmanager
    def timer(metric: str, **labels: str):
        if metric == "recall_tool_latency_ms":
            seen["tag"] = labels["tool"]
        yield

    def prepare(plan, *, config, **kwargs):
        seen["mode"] = config.mode
        if register is not None:
            register()
        raise _Stop

    monkeypatch.setattr(METRICS, "timer", timer)
    setattr_on_server(monkeypatch, "prepare_federated_execution", prepare)
    setattr_on_server(monkeypatch, "_retrieval_plan_for", lambda *args, **kwargs: _Plan())

    tools = {tool.name: tool for tool in build_server()._tool_manager.list_tools()}
    context = SimpleNamespace(
        request_context=SimpleNamespace(
            lifespan_context={
                "store": SimpleNamespace(tenant="default"),
                "embedder": object(),
                "calibration": None,
                "federation_config": FederationConfig(mode="active"),
                "settings": Settings.from_env({}),
            }
        )
    )
    with pytest.raises(_Stop):
        asyncio.run(tools[name].fn(ctx=context, query="how many requests per second?"))
    return seen["tag"], seen["mode"]


def test_each_retrieval_tool_keeps_its_metric_tag_and_federation_mode(monkeypatch) -> None:
    assert _call("recall_search", monkeypatch) == ("search", "active")
    assert _call("recall_evidence", monkeypatch) == ("evidence", "off")


def test_evidence_registration_busy_returns_retry_guidance(monkeypatch) -> None:
    """Red proof: red_proofs.toml#evidence-registration-busy-retry."""
    cursor = SimpleNamespace(fetchone=lambda: (False,))
    connection = SimpleNamespace(execute=lambda *args: cursor)
    store = SimpleNamespace(
        tenant="default",
        generation_id="fixture",
        _row_scope_args=lambda: ("", ()),
        _with_read_committed_transaction=lambda op: op(connection),
    )
    card = SimpleNamespace(generation_id="fixture")

    def register() -> None:
        _register_postgres_cards_locked(store, (card,))

    with pytest.raises((EvidenceRegistrationStale, ToolError)) as caught:
        _call("recall_evidence", monkeypatch, register=register)

    assert isinstance(caught.value, ToolError)
    assert str(caught.value) == "Evidence is temporarily unavailable. Retry the request."
