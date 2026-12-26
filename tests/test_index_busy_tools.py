"""`recall_index` and `recall_ingest` when another run holds the writer's lock."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import threading
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from functools import partial, partialmethod
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import anyio.from_thread
import anyio.lowlevel
import anyio.to_thread
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from recall.backends import write_session
from recall.desktop.uploads import discard_staging, stage_uploads
from recall.embeddings import HashingEmbedder
from recall.generations import ConcurrentIngest, GenerationManager, NoActiveGeneration
from recall.index_lock import ENV_ALLOW_CONCURRENT, ConcurrentIndex, single_writer
from recall.lite import LiteStore, LiteWriterBusy
from recall.lite.refresh import _refresh_queue_purpose
from recall.lite.writer_lock import lanes_dir
from recall.runtime_route import RuntimeRoute
from recall.store import PgVectorStore
from recall_mcp import indexing
from recall_mcp.auth import SCOPE_WRITE
from recall_mcp.limits import INDEX_BYTES_BUDGET, RateLimited
from recall_mcp.server import build_server
from recall_mcp.server_ingest import _index_bytes_debit, _MutationPreflightFailure, ingest_into_serving_store
from recall_mcp.settings import Settings
from tests.conftest import TEST_DSN, requires_db
from tests.server_modules import setattr_on_server

DIM = 64
UPLOAD = b"The rotor is serviced by the night team."


class _Limiter:
    """Records what the byte budget was charged, and refuses the charge when given a refusal.

    Both calls really await, as the Redis limiter's do, so a pending cancellation can reach them.
    With `down`, a key cannot be released, as when Redis is lost during the call.
    """

    def __init__(self, refusal: RateLimited | None = None, *, down: bool = False) -> None:
        self.released: list[str] = []
        self.charged: list[float] = []
        self._refusal = refusal
        self._down = down

    async def check(self, _tenant: str, budget: str, cost: float = 1.0, **_kwargs: Any) -> None:
        await asyncio.sleep(0)
        if budget != INDEX_BYTES_BUDGET:
            return
        if self._refusal is not None:
            raise self._refusal
        self.charged.append(cost)

    async def release_idempotency_reservation(self, _tenant: str, key: str) -> None:
        await asyncio.sleep(0)
        if self._down:
            raise ConnectionError("redis is down")
        self.released.append(key)


def _signed_in(monkeypatch: pytest.MonkeyPatch, store: Any) -> Any:
    """A registry serving `store` to a signed-in writer, since only such a caller has a byte budget."""
    token = SimpleNamespace(scopes=[SCOPE_WRITE], claims={"tenant": store.tenant}, client_id="writer")
    setattr_on_server(monkeypatch, "get_access_token", lambda: token)
    return SimpleNamespace(
        get=lambda _tenant: store, get_shadow=lambda _tenant: None, control_plane=None
    )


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


def _staged(root: Path, tenant: str) -> list[str]:
    return sorted(folder.name for folder in (root / "uploads" / tenant).iterdir())


def _refuse_a_held_lock_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shorten the wait in `single_writer` itself, whichever module calls it."""
    monkeypatch.setitem(single_writer.__wrapped__.__kwdefaults__, "wait_seconds", 0.0)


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
    red_proofs.toml#busy-index-is-charged-before-the-lock
    red_proofs.toml#legacy-ingest-is-not-charged
    red_proofs.toml#busy-lite-index-is-refused-without-a-log
    red_proofs.toml#busy-legacy-index-is-refused-without-a-log
    red_proofs.toml#busy-index-is-logged-twice
    red_proofs.toml#index-tool-release-error-replaces-the-refusal
    red_proofs.toml#index-tool-is-not-charged
    """
    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", ENV_ALLOW_CONCURRENT):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "root"
    root.mkdir()
    (root / "memo.md").write_bytes(UPLOAD)
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(root))
    monkeypatch.setenv("RECALL_LITE_WRITE_WAIT", "0")
    _refuse_a_held_lock_at_once(monkeypatch)

    limiter, key = _Limiter(), "retry-" + uuid.uuid4().hex
    settings = Settings.from_env({"RECALL_TRANSPORT": "stdio", "RECALL_INDEX_ROOT": str(root)})
    state = {
        "embedder": HashingEmbedder(dim=DIM), "store": store, "stores": _signed_in(monkeypatch, store),
        "limiter": limiter, "settings": settings,
    }
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    fn = {t.name: t for t in build_server(settings)._tool_manager.list_tools()}[tool].fn
    upload = base64.b64encode(UPLOAD).decode()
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
    assert limiter.charged == [], "the refused call was charged for bytes it never indexed"
    cause = str(outcome.__cause__)
    assert str(os.getpid()) in cause
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and cause in r.getMessage()]
    assert len(warnings) == 1, f"the server log does not say once who held the lock: {warnings}"

    assert json.loads(call())["chunks"] == 1
    assert store.count() == 1
    assert limiter.charged == [len(UPLOAD)], "the call that indexed was not charged once for its bytes"

    # The first key would replay the receipt of the call that indexed.
    limiter._down, key = True, "retry-" + uuid.uuid4().hex
    unreleased: Exception | None = None
    with _another_run(store):
        try:
            call()
        except (ToolError, ConnectionError) as exc:
            unreleased = exc
    assert isinstance(unreleased, ToolError), f"the release error replaced the refusal: {unreleased!r}"
    assert json.loads(str(unreleased))["error"] == "index_busy"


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
    purpose = _refresh_queue_purpose([tmp_path], HashingEmbedder(dim=DIM), coalesce, None, None)
    operation, _, queue_key = purpose.partition(":")
    assert queue_key
    with LiteStore(tmp_path / "memory.db", dim=DIM) as lite:
        upload = _upload_call(lite, tmp_path, _Limiter(), "retry-" + uuid.uuid4().hex, monkeypatch)
        with write_session(lite, purpose):
            if not recorded:
                holder = lanes_dir(lite.path) / "write.holder"
                record = json.loads(holder.read_text(encoding="utf-8"))
                del record["purpose"]
                holder.write_text(json.dumps(record), encoding="utf-8")
            with pytest.raises(ToolError) as refused:
                asyncio.run(upload())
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
    red_proofs.toml#busy-generation-upload-is-charged-before-the-lock
    red_proofs.toml#generation-ingest-is-not-charged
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
    upload = base64.b64encode(UPLOAD).decode()

    outcome: Exception | None = None
    with PgVectorStore(TEST_DSN, dim=DIM, tenant=tenant) as store:
        state = {
            "embedder": HashingEmbedder(dim=DIM), "store": store, "stores": _signed_in(monkeypatch, store),
            "limiter": limiter, "settings": settings, "generation_mode": True,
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
        refused_uploads, refused_charges = _staged(tmp_path, tenant), list(limiter.charged)
        retried = json.loads(call())
    assert isinstance(outcome, ToolError), f"the busy tenant left the tool as {outcome!r}"
    refusal = json.loads(str(outcome))
    assert refusal["error"] == "index_busy"
    assert "indexed nothing" in refusal["message"] and "Retry" in refusal["message"]
    for identity in (tenant, socket.gethostname(), str(os.getpid()), "pid "):
        assert identity not in str(outcome), "the refusal told the client who holds the lock"
    assert limiter.released == [key], "the refused call kept its idempotency key"
    assert refused_uploads == [], "the refused upload stayed staged"
    assert refused_charges == [], "the refused upload was charged for bytes it never indexed"
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and tenant in r.getMessage()]
    assert len(warnings) == 1, f"the server log does not say once which tenant was busy: {warnings}"
    assert "another upload" in warnings[0]
    assert retried["chunks"] == 1
    assert limiter.charged == [len(UPLOAD)], "the upload that indexed was not charged once for its bytes"


@requires_db
@pytest.mark.parametrize("route", ["legacy", "namespace", "generation"])
def test_an_upload_over_the_byte_quota_leaves_nothing_behind(
    route: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#ingest-quota-refusal-keeps-the-staged-files
    red_proofs.toml#namespaced-upload-is-published-before-its-charge
    red_proofs.toml#quota-refusal-keeps-the-writer-lock
    red_proofs.toml#quota-refusal-keeps-the-tenant-ingest-lock
    """
    for name in ("RECALL_ENV", "RECALL_SERVING_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    _refuse_a_held_lock_at_once(monkeypatch)
    monkeypatch.setattr(
        GenerationManager, "tenant_ingest_lock",
        partialmethod(GenerationManager.tenant_ingest_lock, wait_seconds=0.0),
    )
    quota = RateLimited("byte budget exhausted", retry_after_seconds=1.5)
    limiter, key, tenant = _Limiter(quota), "retry-" + uuid.uuid4().hex, "quota-" + uuid.uuid4().hex[:8]
    published = tmp_path / "uploads" / tenant / "sync-memory-notes"
    published.mkdir(parents=True)
    (published / "memo.md").write_bytes(b"The old text.")
    settings = Settings.from_env({"RECALL_TRANSPORT": "stdio", "RECALL_INDEX_ROOT": str(tmp_path)})
    fn = {t.name: t for t in build_server(settings)._tool_manager.list_tools()}["recall_ingest"].fn
    options = {"source_namespace": "notes"} if route == "namespace" else {}

    with PgVectorStore(TEST_DSN, dim=DIM, tenant=tenant) as store:
        state = {
            "embedder": HashingEmbedder(dim=DIM), "store": store,
            "stores": _signed_in(monkeypatch, store), "limiter": limiter, "settings": settings,
            "generation_mode": route == "generation",
        }
        ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))

        def call() -> str:
            files = [{"name": "memo.md", "content_b64": base64.b64encode(UPLOAD).decode()}]
            return str(asyncio.run(fn(ctx=ctx, idempotency_key=key, files=files, **options)))

        with pytest.raises(RateLimited) as refused:
            call()
        assert store.count() == 0
        assert refused.value is quota, "the client was not given the limiter's own refusal"
        with pytest.raises(NoActiveGeneration):
            GenerationManager(TEST_DSN, tenant).servable_manifest()
        assert (published / "memo.md").read_bytes() == b"The old text.", "a refused upload was published"
        assert _staged(tmp_path, tenant) == [published.name], "the refused upload stayed staged"
        assert limiter.released == [key], "the refused call kept its idempotency key"

        limiter._refusal = None
        busy: ToolError | None = None
        try:
            call()
        except ToolError as exc:
            busy = exc
        assert busy is None, f"the refused call kept the lock: {busy}"


def _upload_call(
    store: Any, root: Path, limiter: _Limiter, key: str, monkeypatch: pytest.MonkeyPatch,
    generation_mode: bool = False, index_path: Path | None = None,
) -> Callable[[], Awaitable[str]]:
    """One signed-in `recall_ingest` call of `UPLOAD`, or `recall_index` call when given a path."""
    for name in (
        "RECALL_ENV", "RECALL_SERVING_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", ENV_ALLOW_CONCURRENT,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(root))
    monkeypatch.setenv("RECALL_LITE_WRITE_WAIT", "0")
    _refuse_a_held_lock_at_once(monkeypatch)
    settings = Settings.from_env({"RECALL_TRANSPORT": "stdio", "RECALL_INDEX_ROOT": str(root)})
    state = {
        "embedder": HashingEmbedder(dim=DIM), "store": store, "stores": _signed_in(monkeypatch, store),
        "limiter": limiter, "settings": settings, "generation_mode": generation_mode,
    }
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    tools = {t.name: t.fn for t in build_server(settings)._tool_manager.list_tools()}
    if index_path is not None:
        return partial(tools["recall_index"], ctx=ctx, idempotency_key=key, path=str(index_path))
    files = [{"name": "memo.md", "content_b64": base64.b64encode(UPLOAD).decode()}]
    return partial(tools["recall_ingest"], ctx=ctx, idempotency_key=key, files=files)


def test_an_upload_cancelled_while_it_is_staged_leaves_nothing_behind(
    store: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#ingest-cancelled-before-it-starts-keeps-the-staged-files
    red_proofs.toml#ingest-cleanup-discard-is-not-shielded
    red_proofs.toml#ingest-cleanup-release-is-not-shielded
    """
    limiter, key = _Limiter(), "retry-" + uuid.uuid4().hex
    upload = _upload_call(store, tmp_path, limiter, key, monkeypatch)

    async def cancel_during_staging() -> bool:
        with anyio.CancelScope() as scope:
            def stage(*args: Any) -> Any:
                staged = stage_uploads(*args)
                anyio.from_thread.run_sync(scope.cancel)
                return staged

            setattr_on_server(monkeypatch, "stage_uploads", stage)
            await upload()
        return scope.cancelled_caught

    assert asyncio.run(cancel_during_staging()), "the tool swallowed the cancellation"
    assert _staged(tmp_path, store.tenant) == [], "the cancelled upload stayed staged"
    assert limiter.released == [key], "the cancelled call kept its idempotency key"
    assert store.count() == 0


def test_an_upload_cancelled_in_the_queue_ends_while_every_worker_is_held(
    store: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#ingest-cleanup-discards-in-the-shared-pool"""
    limiter, key = _Limiter(), "retry-" + uuid.uuid4().hex
    upload = _upload_call(store, tmp_path, limiter, key, monkeypatch)
    free_the_pool = threading.Event()

    async def cancel_in_the_queue() -> tuple[bool, bool, list[str], list[str]]:
        # The blocker holds one worker, and the other is taken away once the upload is staged.
        # The default limiter belongs to this event loop, so no other test sees the change.
        workers = anyio.to_thread.current_default_thread_limiter()
        workers.total_tokens = 2
        scope, staged, ended = anyio.CancelScope(), anyio.Event(), anyio.Event()

        def debit_after_staging(*args: Any) -> Any:
            workers.total_tokens = 1
            staged.set()
            return _index_bytes_debit(*args)

        async def call() -> None:
            with scope:
                await upload()
            ended.set()

        setattr_on_server(monkeypatch, "_index_bytes_debit", debit_after_staging)
        async with anyio.create_task_group() as group:
            try:
                group.start_soon(anyio.to_thread.run_sync, free_the_pool.wait, 30)
                group.start_soon(call)
                with anyio.move_on_after(10):
                    await staged.wait()
                    await anyio.wait_all_tasks_blocked()
                in_queue = workers.statistics().tasks_waiting == 1 and workers.borrowed_tokens == 1
                files = _staged(tmp_path, store.tenant)
                scope.cancel()
                with anyio.move_on_after(5):
                    await ended.wait()
                left = _staged(tmp_path, store.tenant)
                return in_queue and len(files) == 1, ended.is_set(), left, [*limiter.released]
            finally:
                free_the_pool.set()

    queued, ended, left, released = asyncio.run(cancel_in_the_queue())
    assert queued, "the upload was not waiting for a worker when it was cancelled"
    assert ended, "the cancelled upload waited for another call to free a worker"
    assert left == [], "the cancelled upload stayed staged"
    assert released == [key], "the cancelled call kept its idempotency key"
    assert store.count() == 0


@pytest.mark.parametrize("refusal", ["busy", "quota"])
def test_an_upload_cancelled_and_then_refused_leaves_nothing_behind(
    store: Any, refusal: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#ingest-cleanup-release-is-not-shielded"""
    quota = RateLimited("byte budget exhausted", retry_after_seconds=1.5)
    limiter, key = _Limiter(quota if refusal == "quota" else None), "retry-" + uuid.uuid4().hex
    upload = _upload_call(store, tmp_path, limiter, key, monkeypatch)

    async def cancel_during_ingest() -> bool:
        with anyio.CancelScope() as scope:
            def ingest(*args: Any, **kwargs: Any) -> Any:
                anyio.from_thread.run_sync(scope.cancel)
                return ingest_into_serving_store(*args, **kwargs)

            setattr_on_server(monkeypatch, "ingest_into_serving_store", ingest)
            with suppress(ToolError, RateLimited):
                await upload()
            await anyio.lowlevel.checkpoint()
        return scope.cancelled_caught

    with _another_run(store) if refusal == "busy" else nullcontext():
        assert asyncio.run(cancel_during_ingest()), "the cancellation did not reach the caller"
    assert _staged(tmp_path, store.tenant) == [], "the refused upload stayed staged"
    assert limiter.released == [key], "the refused call kept its idempotency key"
    assert store.count() == 0


@pytest.mark.parametrize("refusal", ["busy", "preflight", "quota"])
def test_an_index_cancelled_and_then_refused_frees_its_key(
    store: Any, refusal: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#index-tool-quota-release-error-replaces-the-refusal
    red_proofs.toml#index-tool-quota-release-is-not-shielded
    red_proofs.toml#index-tool-release-is-not-shielded
    """
    memo = tmp_path / "memo.md"
    if refusal != "preflight":
        memo.write_bytes(UPLOAD)
    quota = RateLimited("byte budget exhausted", retry_after_seconds=1.5)
    limiter, key = _Limiter(quota if refusal == "quota" else None), "retry-" + uuid.uuid4().hex
    index = _upload_call(store, tmp_path, limiter, key, monkeypatch, index_path=memo)
    refusals: list[str] = []

    async def cancel_during_index() -> bool:
        with anyio.CancelScope() as scope:
            def run(*args: Any, **kwargs: Any) -> Any:
                anyio.from_thread.run_sync(scope.cancel)
                try:
                    return indexing.index_memory(*args, **kwargs)
                except _MutationPreflightFailure as exc:
                    assert exc.cause is quota
                    refusals.append("quota")
                    raise
                except indexing.IndexPreflightError:
                    refusals.append("preflight")
                    raise
                except (ConcurrentIndex, LiteWriterBusy):
                    refusals.append("busy")
                    raise

            setattr_on_server(monkeypatch, "index_memory", run)
            with suppress(ToolError, RateLimited, indexing.IndexPreflightError):
                await index()
            await anyio.lowlevel.checkpoint()
        return scope.cancelled_caught

    with _another_run(store) if refusal == "busy" else nullcontext():
        assert asyncio.run(cancel_during_index()), "the cancellation did not reach the caller"
    assert refusals == [refusal]
    assert limiter.released == [key], "the refused call kept its idempotency key"
    assert limiter.charged == []
    assert store.count() == 0


def _cancel_a_started_upload(
    upload: Callable[[], Awaitable[str]], staged: Callable[[], list[str]], monkeypatch: pytest.MonkeyPatch,
    ingest: Callable[..., Any] = ingest_into_serving_store,
) -> tuple[list[str], Exception | None]:
    """Cancel the call's task once its worker runs `ingest`, and return when that worker has ended.

    `task.cancel()` ends the tool while its worker thread still runs; an anyio scope waits for it.
    Returns what was staged when the call ended, and what `ingest` raised after that.
    """
    started, resume, finished = threading.Event(), threading.Event(), threading.Event()
    workers: list[threading.Thread] = []
    raised: list[Exception] = []

    def run(*args: Any, **kwargs: Any) -> Any:
        workers.append(threading.current_thread())
        started.set()
        try:
            assert resume.wait(30)
            return ingest(*args, **kwargs)
        except Exception as exc:
            raised.append(exc)
            raise
        finally:
            finished.set()

    setattr_on_server(monkeypatch, "ingest_into_serving_store", run)

    async def cancel_after_the_start() -> list[str]:
        call = asyncio.ensure_future(upload())
        try:
            assert await asyncio.to_thread(started.wait, 30)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            return staged()
        finally:
            resume.set()
            assert await asyncio.to_thread(finished.wait, 30)

    left = asyncio.run(cancel_after_the_start())
    # The end of the loop stops its idle workers, so the join returns once the tool's own code ended.
    workers[0].join(30)
    assert not workers[0].is_alive()
    return left, raised[0] if raised else None


def test_a_cancellation_leaves_a_started_upload_its_files(
    store: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#ingest-cancellation-cleans-up-a-started-run"""
    limiter, key = _Limiter(), "retry-" + uuid.uuid4().hex
    upload = _upload_call(store, tmp_path, limiter, key, monkeypatch)

    left, refused = _cancel_a_started_upload(upload, lambda: _staged(tmp_path, store.tenant), monkeypatch)
    assert refused is None
    assert len(left) == 1, "the cancellation deleted the files of a run that had yet to read them"
    assert _staged(tmp_path, store.tenant) == left, "a run that indexed its files lost them"
    assert limiter.released == [], "the key of a run that may still write was freed"
    assert store.count() == 1


@pytest.mark.parametrize("refusal", ["busy", "preflight", "quota"])
def test_a_started_upload_refused_after_its_cancellation_leaves_no_files(
    store: Any, refusal: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#ingest-worker-keeps-the-files-of-a-refused-upload
    red_proofs.toml#ingest-worker-keeps-the-files-of-an-upload-over-quota
    """
    quota = RateLimited("byte budget exhausted", retry_after_seconds=1.5)
    limiter = _Limiter(quota if refusal == "quota" else None)
    upload = _upload_call(store, tmp_path, limiter, "retry-" + uuid.uuid4().hex, monkeypatch)
    expected = {
        "busy": (ConcurrentIndex, LiteWriterBusy),
        "preflight": indexing.IndexPreflightError,
        "quota": _MutationPreflightFailure,
    }[refusal]

    def ingest(state: Any, *args: Any, **kwargs: Any) -> Any:
        if refusal == "preflight":
            route = RuntimeRoute("legacy", "production", "test", "chunks", explicit=True, enterprise=True)
            state = {**state, "route": route}
        return ingest_into_serving_store(state, *args, **kwargs)

    with _another_run(store) if refusal == "busy" else nullcontext():
        left, refused = _cancel_a_started_upload(
            upload, lambda: _staged(tmp_path, store.tenant), monkeypatch, ingest
        )
    assert isinstance(refused, expected), f"the worker ended with {refused!r}"
    assert len(left) == 1, "the files were gone before the worker was refused"
    assert _staged(tmp_path, store.tenant) == [], "the refused upload stayed staged"
    assert store.count() == 0


@requires_db
def test_a_started_generation_upload_refused_after_its_cancellation_leaves_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#ingest-worker-keeps-the-files-of-a-busy-generation-upload
    red_proofs.toml#ingest-worker-keeps-the-files-of-a-refused-upload
    """
    monkeypatch.setattr(
        GenerationManager, "tenant_ingest_lock",
        partialmethod(GenerationManager.tenant_ingest_lock, wait_seconds=0.0),
    )
    tenant, key = "busy-" + uuid.uuid4().hex[:8], "retry-" + uuid.uuid4().hex
    with PgVectorStore(TEST_DSN, dim=DIM, tenant=tenant) as store:
        upload = _upload_call(store, tmp_path, _Limiter(), key, monkeypatch, generation_mode=True)
        with GenerationManager(TEST_DSN, tenant).tenant_ingest_lock():
            left, refused = _cancel_a_started_upload(upload, lambda: _staged(tmp_path, tenant), monkeypatch)
    assert isinstance(refused, ConcurrentIngest), f"the worker ended with {refused!r}"
    assert len(left) == 1, "the files were gone before the worker was refused"
    assert _staged(tmp_path, tenant) == [], "the refused upload stayed staged"


def test_a_refused_upload_is_discarded_off_the_event_loop(
    store: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#ingest-cleanup-discards-on-the-event-loop"""
    upload = _upload_call(store, tmp_path, _Limiter(), "retry-" + uuid.uuid4().hex, monkeypatch)
    threads: list[int] = []

    def discard(root: Path) -> None:
        threads.append(threading.get_ident())
        discard_staging(root)

    setattr_on_server(monkeypatch, "discard_staging", discard)
    with _another_run(store), pytest.raises(ToolError):
        asyncio.run(upload())
    assert threads, "the refused upload was never discarded"
    assert threading.get_ident() not in threads, "the staged tree was deleted on the event loop's thread"
    assert _staged(tmp_path, store.tenant) == []


@pytest.mark.parametrize(
    ("tool", "ending"),
    [("recall_ingest", "cancelled"), ("recall_ingest", "quota"), ("recall_index", "quota")],
    ids=["cancelled", "quota", "recall_index-quota"],
)
def test_a_failed_key_release_does_not_replace_how_the_upload_ended(
    store: Any, tool: str, ending: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#index-tool-quota-release-error-replaces-the-refusal
    red_proofs.toml#ingest-cleanup-release-error-replaces-the-answer
    """
    quota = RateLimited("byte budget exhausted", retry_after_seconds=1.5)
    limiter = _Limiter(quota if ending == "quota" else None, down=True)
    memo = tmp_path / "memo.md" if tool == "recall_index" else None
    if memo is not None:
        memo.write_bytes(UPLOAD)
    upload = _upload_call(
        store, tmp_path, limiter, "retry-" + uuid.uuid4().hex, monkeypatch, index_path=memo
    )
    raised: list[Exception] = []

    async def run() -> bool:
        with anyio.CancelScope() as scope:
            def stage(*args: Any) -> Any:
                staged = stage_uploads(*args)
                if ending == "cancelled":
                    anyio.from_thread.run_sync(scope.cancel)
                return staged

            setattr_on_server(monkeypatch, "stage_uploads", stage)
            try:
                await upload()
            except Exception as exc:
                raised.append(exc)
        return scope.cancelled_caught

    cancelled = asyncio.run(run())
    assert raised == ([quota] if ending == "quota" else []), "the release error replaced the outcome"
    assert cancelled == (ending == "cancelled")
    if tool == "recall_ingest":
        assert _staged(tmp_path, store.tenant) == []


@requires_db
def test_a_failed_key_release_does_not_replace_a_busy_generation_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """red_proofs.toml#ingest-cleanup-release-error-replaces-the-answer"""
    monkeypatch.setattr(
        GenerationManager, "tenant_ingest_lock",
        partialmethod(GenerationManager.tenant_ingest_lock, wait_seconds=0.0),
    )
    tenant, key = "busy-" + uuid.uuid4().hex[:8], "retry-" + uuid.uuid4().hex
    outcome: Exception | None = None
    with PgVectorStore(TEST_DSN, dim=DIM, tenant=tenant) as store:
        upload = _upload_call(store, tmp_path, _Limiter(down=True), key, monkeypatch, generation_mode=True)
        with GenerationManager(TEST_DSN, tenant).tenant_ingest_lock():
            try:
                asyncio.run(upload())
            except (ToolError, ConnectionError) as exc:
                outcome = exc
    assert isinstance(outcome, ToolError), f"the release error replaced the refusal: {outcome!r}"
    assert json.loads(str(outcome))["error"] == "index_busy"
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and tenant in r.getMessage()]
    assert len(warnings) == 1, f"the server log does not say once which tenant was busy: {warnings}"
    assert _staged(tmp_path, tenant) == []


@requires_db
def test_an_unlocked_index_run_warns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """red_proofs.toml#index-memory-takes-the-lock-twice"""
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    (tmp_path / "memo.md").write_bytes(UPLOAD)
    env = {"RECALL_INDEX_ROOT": str(tmp_path), ENV_ALLOW_CONCURRENT: "1"}
    with PgVectorStore(TEST_DSN, dim=DIM, table="busy_" + uuid.uuid4().hex[:8]) as pg:
        pg.ensure_schema()
        try:
            with caplog.at_level("WARNING"):
                indexing.index_memory(pg, HashingEmbedder(dim=DIM), str(tmp_path), env=env)
            assert pg.count() == 1
        finally:
            pg.drop_table()
    warnings = [r for r in caplog.records if "WITHOUT the single-writer lock" in r.getMessage()]
    assert len(warnings) == 1, f"one unlocked run warned {len(warnings)} times"
