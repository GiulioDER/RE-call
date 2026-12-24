"""`recall_index` and `recall_ingest` when another run holds the writer's lock."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from recall import index
from recall.backends import write_session
from recall.embeddings import HashingEmbedder
from recall.index_lock import ENV_ALLOW_CONCURRENT, ConcurrentIndex, single_writer
from recall.lite import LiteStore, LiteWriterBusy
from recall.store import PgVectorStore
from recall_mcp.server import build_server
from recall_mcp.settings import Settings
from tests.conftest import TEST_DSN, requires_db

DIM = 64


class _Limiter:
    def __init__(self) -> None:
        self.released: list[str] = []

    def check(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    async def release_idempotency_reservation(self, _tenant: str, key: str) -> None:
        self.released.append(key)


@pytest.fixture(params=["lite", pytest.param("postgres", marks=requires_db)])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Any]:
    if request.param == "lite":
        with LiteStore(tmp_path / "memory.db", dim=DIM) as lite:
            yield lite
        return
    with PgVectorStore(TEST_DSN, dim=DIM, table="busy_" + uuid.uuid4().hex[:8]) as pg:
        pg.ensure_schema()
        try:
            yield pg
        finally:
            pg.drop_table()


@contextmanager
def _another_run(store: Any) -> Iterator[None]:
    if isinstance(store, LiteStore):
        with write_session(store, "refresh"):
            yield
        return
    with PgVectorStore(TEST_DSN, dim=DIM, table=store._table, tenant=store.tenant) as other:
        with single_writer(other) as taken:
            assert taken
            yield


@pytest.mark.parametrize("tool", ["recall_index", "recall_ingest"])
def test_a_busy_index_is_refused_with_a_reason_and_can_be_retried(
    store: Any, tool: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#index-tool-hides-a-busy-writer
    red_proofs.toml#ingest-tool-hides-a-busy-writer
    red_proofs.toml#index-tool-keeps-the-key-of-a-busy-write
    red_proofs.toml#ingest-tool-keeps-the-key-of-a-busy-write
    red_proofs.toml#busy-refusal-names-the-other-process
    """
    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", ENV_ALLOW_CONCURRENT):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "root"
    root.mkdir()
    (root / "memo.md").write_text("The rotor is serviced by the night team.", encoding="utf-8")
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(root))
    monkeypatch.setenv("RECALL_LITE_WRITE_WAIT", "0")
    monkeypatch.setattr(index, "single_writer", partial(single_writer, wait_seconds=0.0))

    limiter, key = _Limiter(), "retry-" + uuid.uuid4().hex
    settings = Settings.from_env({"RECALL_TRANSPORT": "stdio", "RECALL_INDEX_ROOT": str(root)})
    state = {
        "embedder": HashingEmbedder(dim=DIM), "store": store, "stores": None, "limiter": limiter,
        "settings": settings,
    }
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    fn = {t.name: t for t in build_server(settings)._tool_manager.list_tools()}[tool].fn
    upload = base64.b64encode(b"The rotor is serviced by the night team.").decode()
    arguments: dict[str, Any] = (
        {"path": str(root / "memo.md")} if tool == "recall_index"
        else {"files": [{"name": "memo.md", "content_b64": upload}]}
    )

    def call() -> str:
        return str(asyncio.run(fn(ctx=ctx, idempotency_key=key, **arguments)))

    outcome: Exception | None = None
    with _another_run(store):
        try:
            call()
        except (ToolError, ConcurrentIndex, LiteWriterBusy) as exc:
            outcome = exc
    assert isinstance(outcome, ToolError), f"the busy store left the tool as {outcome!r}"
    refusal = json.loads(str(outcome))
    assert refusal["error"] == "index_busy"
    assert "indexed nothing" in refusal["message"] and "Retry" in refusal["message"]
    for identity in (socket.gethostname(), str(os.getpid()), "pid "):
        assert identity not in str(outcome), "the refusal told the client who holds the lock"
    assert limiter.released == [key], "the refused call kept its idempotency key"
    assert store.count() == 0

    assert json.loads(call())["chunks"] == 1
    assert store.count() == 1
