"""`_register_reasoning_tools` registers its tools in a fixed order, each with a fixed declaration.

Invariant: registered on a bare server, the reasoning family publishes exactly the tools in
`tests/fixtures/mcp_reasoning_tool_registration.json`, in that order, each with the same name,
title, description, input schema, output schema and annotations, both without and with the
assistant surface (which swaps the descriptions of `recall_report_stale` and `recall_report_use`).

Failure mode caught: splitting the registration into one function per tool drops, reorders or
redeclares a tool, or loses the assistant description switch. `tests/test_mcp_tool_schema_golden.py`
compares the whole server sorted by name, without the assistant surface and without the lite only
`recall_decide_supersession`, so it sees none of these.

Regenerate with `RECALL_REGENERATE_TOOL_GOLDEN=1`, as for `tests/fixtures/mcp_tool_schemas.json`.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.server.mcpserver import MCPServer

from recall_mcp.server_common import _ToolDeps
from recall_mcp.server_reasoning import _register_reasoning_tools

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "mcp_reasoning_tool_registration.json"
REGENERATE = "RECALL_REGENERATE_TOOL_GOLDEN"


def _registered(*, assistant: object | None) -> list[dict[str, Any]]:
    """The reasoning tools as `tools/list` returns them, in registration order."""
    server = MCPServer("reasoning-registration")
    _register_reasoning_tools(
        server,
        _ToolDeps(
            require=AsyncMock(),
            require_mutation=AsyncMock(),
            record_mutation_result=AsyncMock(),
            state=Mock(),
            current_tenant=Mock(),
            access_context=Mock(),
            answer_backend_configured=False,
            assistant=assistant,  # type: ignore[arg-type]  # only its presence is read at registration
        ),
    )
    published = []
    for tool in asyncio.run(server.list_tools()):
        dumped = tool.model_dump(mode="json", by_alias=True, exclude_none=True)
        if isinstance(dumped.get("description"), str):
            dumped["description"] = inspect.cleandoc(dumped["description"])
        published.append(dumped)
    return published


def test_the_reasoning_tools_register_in_order_with_their_declarations() -> None:
    """Cites red_proofs.toml#reasoning-registration-report-use-loses-assistant-description."""
    rendered = json.dumps(
        {"plain": _registered(assistant=None), "assistant": _registered(assistant=object())},
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
    ) + "\n"
    if os.environ.get(REGENERATE) == "1":
        GOLDEN.write_text(rendered, encoding="utf-8", newline="\n")
        pytest.skip(f"regenerated {GOLDEN.name}; review its diff before committing")
    published = json.loads(rendered)
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for variant in ("plain", "assistant"):
        assert [tool["name"] for tool in published[variant]] == [
            "recall_related",
            "recall_records",
            "recall_current_state",
            "recall_reasoning_query",
            "recall_query_construction_challenge",
            "recall_reasoning_projection",
            "recall_reasoning_proposals",
            "recall_rewrite_plan",
            "recall_report_stale",
            "recall_decide_supersession",
            "recall_report_use",
            "recall_reasoning_audit",
        ], f"{variant}: the registration order changed"
        for got, want in zip(published[variant], expected[variant], strict=True):
            assert got == want, f"{variant}: tool {want['name']!r} no longer matches its recorded declaration"
