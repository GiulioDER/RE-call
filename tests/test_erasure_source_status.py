"""The status tool exposes only the exact-source result in the authorized store."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from recall.lite import LiteStore
from recall.memory_lifecycle import forget_memory
from recall.security_policy import SourceSecurityPolicy
from recall.types import Chunk
from recall_mcp.server import build_server


_SOURCE = "/notes/project.md"
_ERASED_CONTENT = "Synthetic evidence for the old project decision."


def _call(store: LiteStore, source: str, *, policy: SourceSecurityPolicy | None = None) -> str:
    server = build_server()
    tool = next(tool for tool in server._tool_manager.list_tools() if tool.name == "recall_source_status")
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context={
        "embedder": None, "store": store, "source_security_policy": policy,
    }))
    return asyncio.run(tool.fn(source=source, ctx=ctx))


@pytest.fixture
def store(tmp_path: Path):
    with LiteStore(tmp_path / "source-status.db", dim=4, tenant="source-status") as local:
        local.upsert(
            [Chunk("erasure-test-evidence", _SOURCE, _ERASED_CONTENT, {"file": "project.md"})],
            [[1.0, 0.0, 0.0, 0.0]],
        )
        yield local


def test_source_status_returns_only_the_three_exact_source_outcomes(store: LiteStore) -> None:
    """Red proof: `red_proofs.toml#source-status-hides-erasure-mark`."""
    assert json.loads(_call(store, _SOURCE)) == {"status": "remembered"}
    for different in ("project.md", "/notes/project", "/notes/*", _SOURCE + " "):
        assert json.loads(_call(store, different)) == {"status": "unknown"}

    receipt = forget_memory(store, [_SOURCE])
    assert receipt.sources_removed == [_SOURCE]
    assert json.loads(_call(store, _SOURCE)) == {"status": "erased"}
    assert json.loads(_call(store, "/notes/never-indexed.md")) == {"status": "unknown"}
    assert json.loads(_call(store, "project.md")) == {"status": "unknown"}
    assert store.scored_chunk_by_id("erasure-test-evidence", 1.0) is None


def test_source_status_does_not_disclose_identifiers_under_a_source_policy(store: LiteStore) -> None:
    """Red proof: `red_proofs.toml#source-status-ignores-source-policy`."""
    receipt = forget_memory(store, [_SOURCE])
    assert receipt.sources_removed == [_SOURCE]
    policy = SourceSecurityPolicy(())
    for source in (_SOURCE, "/notes/never-indexed.md"):
        denied = False
        try:
            _call(store, source, policy=policy)
        except PermissionError as exc:
            denied = str(exc) == "source status is unavailable with a source security policy"
        assert denied, "status lookup disclosed an identifier under source policy"
