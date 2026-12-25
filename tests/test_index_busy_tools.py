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
from functools import partial, partialmethod
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from recall import index, index_lock
from recall.backends import write_session
from recall.embeddings import HashingEmbedder
from recall.generations import ConcurrentIngest, GenerationManager
from recall.index_lock import ENV_ALLOW_CONCURRENT, ConcurrentIndex, single_writer
from recall.lite import LiteStore, LiteWriterBusy
from recall.lite.refresh import _refresh_queue_purpose
from recall.lite.writer_lock import lanes_dir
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


@pytest.mark.parametrize(
    ("tool", "options"),
    [("recall_index", {}), ("recall_ingest", {}), ("recall_ingest", {"source_namespace": "notes"})],
    ids=["recall_index", "recall_ingest", "recall_ingest-namespace"],
)
def test_a_busy_index_is_refused_with_a_reason_and_can_be_retried(
    store: Any, tool: str, options: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """red_proofs.toml#index-tool-hides-a-busy-writer
    red_proofs.toml#ingest-tool-hides-a-busy-writer
    red_proofs.toml#index-tool-keeps-the-key-of-a-busy-write
    red_proofs.toml#ingest-tool-keeps-the-key-of-a-busy-write
    red_proofs.toml#busy-refusal-names-the-other-process
    red_proofs.toml#busy-legacy-index-is-refused-without-a-log
    red_proofs.toml#busy-lite-index-is-refused-without-a-log
    red_proofs.toml#busy-index-is-logged-by-the-indexer-too
    red_proofs.toml#busy-index-is-logged-twice
    """
    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", ENV_ALLOW_CONCURRENT):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "root"
    root.mkdir()
    (root / "memo.md").write_text("The rotor is serviced by the night team.", encoding="utf-8")
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(root))
    monkeypatch.setenv("RECALL_LITE_WRITE_WAIT", "0")
    for module in (index, index_lock):
        monkeypatch.setattr(module, "single_writer", partial(single_writer, wait_seconds=0.0))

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
        else {"files": [{"name": "memo.md", "content_b64": upload}], **options}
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
    cause = str(outcome.__cause__)
    assert str(os.getpid()) in cause
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and cause in r.getMessage()]
    assert len(warnings) == 1, f"the server log does not say once who held the lock: {warnings}"

    assert json.loads(call())["chunks"] == 1
    assert store.count() == 1


@pytest.mark.parametrize(
    ("coalesce", "recorded"), [(True, True), (False, True), (True, False)],
    ids=["coalescing", "explicit", "missing"],
)
def test_a_busy_refusal_names_the_operation_without_its_queue_key(
    coalesce: bool, recorded: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """red_proofs.toml#busy-refusal-prints-a-missing-purpose
    red_proofs.toml#busy-refusal-prints-the-queue-key
    """
    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    monkeypatch.setenv("RECALL_LITE_WRITE_WAIT", "0")
    settings = Settings.from_env({"RECALL_TRANSPORT": "stdio", "RECALL_INDEX_ROOT": str(tmp_path)})
    fn = {t.name: t for t in build_server(settings)._tool_manager.list_tools()}["recall_ingest"].fn
    files = [{"name": "memo.md", "content_b64": base64.b64encode(b"The rotor is serviced.").decode()}]
    purpose = _refresh_queue_purpose([tmp_path], HashingEmbedder(dim=DIM), coalesce, None, None)
    operation, _, queue_key = purpose.partition(":")
    assert queue_key
    with LiteStore(tmp_path / "memory.db", dim=DIM) as lite:
        state = {
            "embedder": HashingEmbedder(dim=DIM), "store": lite, "stores": None, "limiter": _Limiter(),
            "settings": settings,
        }
        ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
        with write_session(lite, purpose):
            if not recorded:
                holder = lanes_dir(lite.path) / "write.holder"
                record = json.loads(holder.read_text(encoding="utf-8"))
                del record["purpose"]
                holder.write_text(json.dumps(record), encoding="utf-8")
            with pytest.raises(ToolError) as refused:
                asyncio.run(fn(ctx=ctx, idempotency_key="retry-" + uuid.uuid4().hex, files=files))
    message = json.loads(str(refused.value))["message"]
    run = f"another run ({operation})" if recorded else "another run"
    assert message.startswith(f"{run} is writing this memory"), message
    assert queue_key not in message
    if recorded:
        assert f"held by {purpose} (pid {os.getpid()}" in caplog.text, "the server log lost the holder"


@requires_db
def test_a_busy_generation_ingest_is_refused_and_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """red_proofs.toml#ingest-tool-hides-a-busy-generation-upload
    red_proofs.toml#busy-refusal-names-the-other-process
    red_proofs.toml#busy-generation-upload-is-refused-without-a-log
    """
    for name in ("RECALL_ENV", "RECALL_SERVING_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    monkeypatch.setattr(
        GenerationManager, "tenant_ingest_lock",
        partialmethod(GenerationManager.tenant_ingest_lock, wait_seconds=0.0),
    )
    limiter, key, tenant = _Limiter(), "retry-" + uuid.uuid4().hex, "busy-" + uuid.uuid4().hex[:8]
    settings = Settings.from_env({"RECALL_TRANSPORT": "stdio", "RECALL_INDEX_ROOT": str(tmp_path)})
    fn = {t.name: t for t in build_server(settings)._tool_manager.list_tools()}["recall_ingest"].fn
    upload = base64.b64encode(b"The rotor is serviced by the night team.").decode()

    outcome: Exception | None = None
    with PgVectorStore(TEST_DSN, dim=DIM, tenant=tenant) as store:
        state = {
            "embedder": HashingEmbedder(dim=DIM), "store": store, "stores": None, "limiter": limiter,
            "settings": settings, "generation_mode": True,
        }
        ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))

        def call() -> str:
            files = [{"name": "memo.md", "content_b64": upload}]
            return str(asyncio.run(fn(ctx=ctx, idempotency_key=key, files=files)))

        with GenerationManager(TEST_DSN, tenant).tenant_ingest_lock():
            try:
                call()
            except (ToolError, ConcurrentIngest) as exc:
                outcome = exc
        refused_uploads = sorted(folder.name for folder in (tmp_path / "uploads" / tenant).iterdir())
        retried = json.loads(call())
    assert isinstance(outcome, ToolError), f"the busy tenant left the tool as {outcome!r}"
    refusal = json.loads(str(outcome))
    assert refusal["error"] == "index_busy"
    assert "indexed nothing" in refusal["message"] and "Retry" in refusal["message"]
    for identity in (tenant, socket.gethostname(), str(os.getpid()), "pid "):
        assert identity not in str(outcome), "the refusal told the client who holds the lock"
    assert limiter.released == [key], "the refused call kept its idempotency key"
    assert refused_uploads == [], "the refused upload stayed staged"
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and tenant in r.getMessage()]
    assert len(warnings) == 1, f"the server log does not say once which tenant was busy: {warnings}"
    assert "another upload" in warnings[0]
    assert retried["chunks"] == 1
