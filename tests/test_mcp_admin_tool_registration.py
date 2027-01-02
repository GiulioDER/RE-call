"""The memory admin, fact and caller-model tool families register exactly what they published.

Invariant: `_register_memory_admin_tools` (without and with the assistant surface),
`_register_fact_tools` and `_register_caller_model_tools` each register their tools in the order
pinned in `tests/fixtures/mcp_admin_tool_registration.json`, with the name, title, description,
input schema, output schema, annotations and meta recorded there.

Failure mode caught: splitting a family's nested tool functions into module level functions
reorders the registrations, or changes a description, a default, an annotation or the meta. The
golden surface in `tests/test_mcp_tool_schema_golden.py` sorts tools by name, so it cannot see the
order, and it builds the server without the assistant surface, so it cannot see the withdraw
description the assistant swaps in.

The fixture was generated from the unsplit functions at `4dddad6a8`; regenerate it only for a
deliberate surface change, and review its diff:

    RECALL_REGENERATE_TOOL_GOLDEN=1 python -m pytest tests/test_mcp_admin_tool_registration.py
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from mcp.server.mcpserver import MCPServer

from recall_mcp.server_caller_model import _register_caller_model_tools
from recall_mcp.server_common import _ToolDeps
from recall_mcp.server_facts import _register_fact_tools
from recall_mcp.server_memory_admin import _register_memory_admin_tools
from recall_mcp.tool_surface import ToolRegistrar

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "mcp_admin_tool_registration.json"
REGENERATE = "RECALL_REGENERATE_TOOL_GOLDEN"


def _unused(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("registration must not call a tool dependency")


def _deps(assistant: object | None) -> _ToolDeps:
    unused = cast(Any, _unused)
    return _ToolDeps(
        require=unused,
        require_mutation=unused,
        record_mutation_result=unused,
        state=unused,
        current_tenant=unused,
        access_context=unused,
        answer_backend_configured=False,
        assistant=cast(Any, assistant),
    )


def _registered(register: Callable[[ToolRegistrar, _ToolDeps], None], assistant: object | None) -> list[dict[str, Any]]:
    """What `tools/list` returns for one family, in registration order, as plain JSON."""
    server = MCPServer("registration-probe")
    register(server, _deps(assistant))
    published = []
    for tool in asyncio.run(server.list_tools()):
        dumped = tool.model_dump(mode="json", by_alias=True, exclude_none=True)
        if isinstance(dumped.get("description"), str):
            dumped["description"] = inspect.cleandoc(dumped["description"])
        published.append(dumped)
    return published


def _families() -> dict[str, list[dict[str, Any]]]:
    return {
        "memory_admin": _registered(_register_memory_admin_tools, None),
        "memory_admin_with_assistant": _registered(_register_memory_admin_tools, object()),
        "facts": _registered(_register_fact_tools, None),
        "caller_model": _registered(_register_caller_model_tools, None),
    }


@pytest.mark.parametrize(
    ("tool_name", "erased_list", "fact_count"),
    [
        ("recall_forget", "sources_removed", "facts_retracted"),
        ("recall_withdraw", "sources_withdrawn", "facts_withdrawn"),
    ],
    ids=["forget", "withdraw"],
)
def test_assistant_erasure_descriptions_explain_rowless_cleanup(
    tool_name: str, erased_list: str, fact_count: str,
) -> None:
    """red_proofs.toml#forget-description-omits-rowless-cleanup
    red_proofs.toml#withdraw-assistant-description-omits-rowless-cleanup"""
    tools = _registered(_register_memory_admin_tools, object())
    description = next(tool["description"] for tool in tools if tool["name"] == tool_name)
    words = " ".join(description.replace("`", "").split())
    assert f"absent from both {erased_list} and sources_not_found" in words
    assert f"Check message, {fact_count}, and facts_redacted" in words


def test_each_family_registers_its_pinned_tools_in_order() -> None:
    """red_proofs.toml#admin-tool-registration-withdraw-description,
    red_proofs.toml#admin-tool-registration-apply-fact-meta,
    red_proofs.toml#admin-tool-registration-erasure-order,
    red_proofs.toml#admin-tool-registration-repair-checks-title"""
    rendered = json.dumps(_families(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if os.environ.get(REGENERATE) == "1":
        GOLDEN.write_text(rendered, encoding="utf-8", newline="\n")
        pytest.skip(f"regenerated {GOLDEN.name}; review its diff before committing")
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    published = json.loads(rendered)
    assert list(published) == list(expected)
    for family, tools in expected.items():
        got = published[family]
        assert [tool["name"] for tool in got] == [tool["name"] for tool in tools], (
            f"{family} registers different tools, or in a different order"
        )
        for got_tool, want in zip(got, tools, strict=True):
            assert got_tool == want, f"{family} tool {want['name']!r} no longer matches its pinned registration"
