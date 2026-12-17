"""The search and ingest tool families register the same tools, in the same order, as before the split.

Invariant: `build_server()` publishes the tools of `recall_mcp/server_search.py` and
`recall_mcp/server_ingest.py` in the order those modules register them, and each tool's name,
title, description, input schema, output schema and annotations are unchanged. The digests below
were taken from the unsplit `_register_search_tools` and `_register_ingest_tools` at `4dddad6a8`,
except `recall_search`'s, taken again when its hits and its description gained `rule_scope`.

Failure mode caught: splitting a family's registration into one function per tool calls them in
another order, or moves a tool body to a different indentation or signature, and every in process
test still passes because each calls the tool directly. The golden schema test sorts tools by
name, so it cannot see the order.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from typing import Any

import pytest

from recall_mcp.server import build_server
from recall_mcp.tool_surface import TOOL_SURFACE_ENV

SEARCH_TOOLS = ["recall_search", "recall_evidence"]
INGEST_TOOLS = ["recall_index", "recall_tenants", "recall_ingest", "recall_job_status"]

DIGESTS = {
    "recall_search": "7bdd3974b739035db9d700ba6188879095e1e8ebab0fe9e85c7b8cc6b74001db",
    "recall_evidence": "448f5275e5c3115285dc5a1aa633fe6863aa6671279af3260adf459137a59d6b",
    "recall_index": "5311132bdabeb837941280b2080d89b2f9a1476d1860cd0152b4c735a1e1b40d",
    "recall_tenants": "c25d9fa958c5c280a9abe10d142ed237c4306e6a2c5188f21bf275c093a06b15",
    "recall_ingest": "594e1d898f6a44f9d75e473464c787c05fa919fd3761036faf28494053b64aed",
    "recall_job_status": "f9872e62b3cdc21ed365039e8966f1b914c45516854551a5d742c167ec3ea07d",
}


def _published() -> list[dict[str, Any]]:
    tools = asyncio.run(build_server().list_tools())
    published = []
    for tool in tools:
        dumped = tool.model_dump(mode="json", by_alias=True, exclude_none=True)
        if isinstance(dumped.get("description"), str):
            dumped["description"] = inspect.cleandoc(dumped["description"])
        published.append(dumped)
    return published


def _digest(tool: dict[str, Any]) -> str:
    canonical = json.dumps(tool, indent=2, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_search_and_ingest_tools_register_in_their_original_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#ingest-tools-register-out-of-order"""
    monkeypatch.delenv(TOOL_SURFACE_ENV, raising=False)
    names = [tool["name"] for tool in _published()]
    family = [name for name in names if name in SEARCH_TOOLS + INGEST_TOOLS]
    assert family == SEARCH_TOOLS + INGEST_TOOLS, family
    assert names[: len(SEARCH_TOOLS)] == SEARCH_TOOLS, names
    start = names.index(INGEST_TOOLS[0])
    assert names[start : start + len(INGEST_TOOLS)] == INGEST_TOOLS, names


def test_search_and_ingest_tool_definitions_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#search-tool-schema-default-changed"""
    monkeypatch.delenv(TOOL_SURFACE_ENV, raising=False)
    by_name = {tool["name"]: tool for tool in _published()}
    observed = {name: _digest(by_name[name]) for name in DIGESTS}
    for name, digest in DIGESTS.items():
        assert observed[name] == digest, f"tool {name!r} changed: {observed[name]}"
