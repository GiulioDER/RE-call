"""The calibration write tools and the shared erasure body keep their replay, record and refusal paths.

Invariant: `recall_calibration_run` and `recall_calibration_publish` answer a replayed request with
the stored receipt and nothing else, and otherwise run their operation with the caller's arguments
and record the JSON they return under the request's key. `_erase` releases the request's
reservation when the caller's clearance is refused, and sends a folder memo the assistant could not
erase on to the plain eraser by its file path, answering with the plain eraser's result.

Failure mode caught: splitting the calibration registration or the erasure body drops a replay
return, passes a different argument, skips the reservation release, or loses the fallback path.
These paths were reached by no test before this file (coverage of `recall_mcp` at `d12e8d545`).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import anyio
import pytest
from anyio.lowlevel import checkpoint
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from recall_mcp import server_calibration, server_memory_admin
from recall.application.models import ForgetResult
from recall.lite import LiteStore
from recall.memory_lifecycle import ErasureLockBusy
from recall_mcp.server_calibration import _register_calibration_tools
from recall_mcp.server_common import _ToolDeps
from recall_mcp.server_memory_admin import _erase
from recall_mcp.settings import Settings


def _calibration_tool(name: str, replay: str | None, state: dict[str, object]) -> tuple[Any, _ToolDeps]:
    store = SimpleNamespace(tenant="tenant-a")
    deps = _ToolDeps(
        require=AsyncMock(),
        require_mutation=AsyncMock(return_value=(store, replay)),
        record_mutation_result=AsyncMock(),
        state=Mock(return_value=state),
        current_tenant=Mock(),
        access_context=Mock(),
        answer_backend_configured=False,
    )
    server = MCPServer("calibration-bodies")
    _register_calibration_tools(server, deps)
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    return tools[name].fn, deps


def test_calibration_run_records_what_it_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#calibration-run-drops-queries"""
    calls: list[tuple[object, ...]] = []

    def run_calibration(store: object, embedder: object, generation_id: object, queries: object, *, env: object) -> dict[str, object]:
        calls.append((generation_id, queries))
        return {"calibration_id": "cal-1", "status": "draft"}

    monkeypatch.setattr(server_calibration, "run_calibration", run_calibration)
    state: dict[str, object] = {"embedder": object(), "settings": Settings.from_env({})}
    fn, deps = _calibration_tool("recall_calibration_run", None, state)
    payload = asyncio.run(fn(ctx=object(), generation_id="gen-1", queries=[{"query": "q"}], idempotency_key="k1"))
    assert calls == [("gen-1", [{"query": "q"}])]
    assert payload == '{\n  "calibration_id": "cal-1",\n  "status": "draft"\n}'
    record = cast(AsyncMock, deps.record_mutation_result)
    assert record.await_count == 1
    args, kwargs = record.await_args
    assert args == (state, "tenant-a", "k1", payload)
    assert kwargs["idempotency_operation"] == "recall_calibration_run"


def test_calibration_run_answers_a_replay_with_the_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#calibration-run-ignores-replay"""
    calls: list[object] = []
    monkeypatch.setattr(server_calibration, "run_calibration", lambda *a, **k: calls.append(a) or {"ran": True})
    fn, deps = _calibration_tool("recall_calibration_run", '{"replayed": true}', {"embedder": object(), "settings": Settings.from_env({})})
    payload = asyncio.run(fn(ctx=object(), idempotency_key="k1"))
    assert payload == '{"replayed": true}'
    assert calls == []
    assert cast(AsyncMock, deps.record_mutation_result).await_count == 0


def test_calibration_publish_records_what_it_published(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#calibration-publish-drops-calibration-id"""
    calls: list[object] = []

    def publish_calibration(store: object, calibration_id: object, *, embedder: object, env: object) -> dict[str, object]:
        calls.append(calibration_id)
        return {"published": calibration_id}

    monkeypatch.setattr(server_calibration, "publish_calibration", publish_calibration)
    state: dict[str, object] = {"embedder": object(), "settings": Settings.from_env({})}
    fn, deps = _calibration_tool("recall_calibration_publish", None, state)
    payload = asyncio.run(fn(calibration_id="cal-7", ctx=object(), idempotency_key="k2"))
    assert calls == ["cal-7"]
    assert payload == '{\n  "published": "cal-7"\n}'
    record = cast(AsyncMock, deps.record_mutation_result)
    args, kwargs = record.await_args
    assert args == (state, "tenant-a", "k2", payload)
    assert kwargs["idempotency_operation"] == "recall_calibration_publish"


def test_calibration_publish_answers_a_replay_with_the_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#calibration-publish-ignores-replay"""
    calls: list[object] = []
    monkeypatch.setattr(server_calibration, "publish_calibration", lambda *a, **k: calls.append(a) or {"ran": True})
    fn, deps = _calibration_tool("recall_calibration_publish", '{"replayed": 2}', {"embedder": object(), "settings": Settings.from_env({})})
    payload = asyncio.run(fn(calibration_id="cal-7", ctx=object(), idempotency_key="k2"))
    assert payload == '{"replayed": 2}'
    assert calls == []
    assert cast(AsyncMock, deps.record_mutation_result).await_count == 0


def _empty_store() -> SimpleNamespace:
    """A store of `tenant-a` that finds nothing under any name."""
    lookups = ("sources_for_identifiers", "pruned_sources_for_erasure", "sources_once_named", "sources_forgotten_as")
    return SimpleNamespace(tenant="tenant-a", **{lookup: lambda _names: {} for lookup in lookups})


def _erase_deps(state: dict[str, object], *, access_context: Any, assistant: object | None = None) -> _ToolDeps:
    return _ToolDeps(
        require=AsyncMock(),
        require_mutation=AsyncMock(return_value=(_empty_store(), None)),
        record_mutation_result=AsyncMock(),
        state=Mock(return_value=state),
        current_tenant=Mock(return_value=None),
        access_context=access_context,
        answer_backend_configured=False,
        assistant=cast(Any, assistant),
    )


def test_a_refused_clearance_releases_the_erasure_reservation() -> None:
    """red_proofs.toml#erasure-clearance-refusal-keeps-reservation"""
    released: list[tuple[str, str]] = []

    class Limiter:
        async def release_idempotency_reservation(self, tenant: str, key: str) -> None:
            released.append((tenant, key))

    erased: list[object] = []
    deps = _erase_deps(
        {"limiter": Limiter()},
        access_context=Mock(side_effect=PermissionError("clearance claim is not valid")),
    )
    try:
        asyncio.run(_erase(
            deps, cast(Any, object()), ["notes/a.md"], "k3",
            operation="recall_forget", tool="forget", eraser=lambda *a, **k: erased.append(a),
        ))
    except PermissionError as exc:
        refusal = str(exc)
    else:
        refusal = "not refused"
    assert refusal == "clearance claim is not valid"
    assert released == [("tenant-a", "k3")]
    assert erased == []


def test_an_unkeyed_lite_memo_erasure_holds_one_lane_for_preflight_and_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#unkeyed-lite-memo-erasure-splits-its-lane"""
    events: list[str] = []

    @contextmanager
    def write_lane(target: object, purpose: str) -> Iterator[None]:
        assert target is store and purpose == "forget"
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def forget_memo(_store: object, memo: str, **_access: object) -> ForgetResult:
        events.append("erase")
        return ForgetResult(chunks_removed=1, sources_removed=[memo], message="erased")

    assistant = SimpleNamespace(
        folder_memo=Mock(return_value="memo-1"),
        check_memo_name=Mock(side_effect=lambda *args, **kwargs: events.append("prepare")),
        forget_result=forget_memo,
    )
    deps = _erase_deps({}, access_context=Mock(return_value=None), assistant=assistant)
    monkeypatch.setattr(server_memory_admin, "write_session", write_lane)
    with LiteStore(tmp_path / "memory.db", dim=2) as store:
        cast(AsyncMock, deps.require_mutation).return_value = (store, None)
        payload = asyncio.run(_erase(
            deps, cast(Any, object()), ["memo-1"], None,
            operation="recall_forget", tool="forget", eraser=Mock(),
        ))

    assert json.loads(payload)["sources_removed"] == ["memo-1"]
    assert events == ["enter", "prepare", "erase", "exit"]


def test_an_unkeyed_lite_erasure_without_an_assistant_opens_no_memo_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#unkeyed-lite-plain-erasure-opens-a-memo-lane"""
    lane = Mock(return_value=nullcontext())
    monkeypatch.setattr(server_memory_admin, "write_session", lane)
    eraser = Mock(return_value=ForgetResult(chunks_removed=1, sources_removed=["fixture.md"], message="erased"))
    deps = _erase_deps({}, access_context=Mock(return_value=None))
    with LiteStore(tmp_path / "memory.db", dim=2) as store:
        cast(AsyncMock, deps.require_mutation).return_value = (store, None)
        payload = asyncio.run(_erase(
            deps, cast(Any, object()), ["fixture.md"], None,
            operation="recall_forget", tool="forget", eraser=eraser,
        ))

    assert json.loads(payload)["sources_removed"] == ["fixture.md"]
    lane.assert_not_called()


@pytest.mark.parametrize("phase", ["preparation", "mutation"])
def test_only_an_erasure_preparation_failure_releases_the_key(phase: str) -> None:
    """red_proofs.toml#erasure-preparation-failure-keeps-reservation"""
    failure = OSError("temporary storage read failed")
    release = AsyncMock()
    result = ForgetResult(chunks_removed=1, sources_removed=["memo-1"], message="erased")
    assistant = SimpleNamespace(
        folder=Path("notes"),
        path_of=Mock(return_value=Path("notes/memo-1.md")),
        folder_memo=Mock(side_effect=[failure, "memo-1"] if phase == "preparation" else ["memo-1"]),
        check_memo_name=Mock(),
        forget_result=Mock(return_value=result, side_effect=failure if phase == "mutation" else None),
    )
    deps = _erase_deps(
        {"limiter": SimpleNamespace(release_idempotency_reservation=release)},
        access_context=Mock(return_value=None),
        assistant=assistant,
    )
    eraser = Mock()

    def erase() -> str:
        return asyncio.run(_erase(
            deps, cast(Any, object()), ["memo-1"], "retry-key",
            operation="recall_forget", tool="forget", eraser=eraser,
        ))

    with pytest.raises(OSError) as exc:
        erase()
    assert exc.value is failure
    eraser.assert_not_called()
    cast(AsyncMock, deps.record_mutation_result).assert_not_awaited()
    if phase == "preparation":
        assistant.forget_result.assert_not_called()
        assert release.await_count == 1, "preparation failure kept the unused reservation"
        release.assert_awaited_once_with("tenant-a", "retry-key")
        assert json.loads(erase())["sources_removed"] == ["memo-1"]
    else:
        assistant.forget_result.assert_called_once()
        release.assert_not_awaited()


@pytest.mark.parametrize("completed", [False, True], ids=["unused", "partly-erased"])
@pytest.mark.parametrize("lite", [False, True], ids=["reserved", "lite"])
def test_split_erasure_releases_the_key_only_before_a_part_completes(
    completed: bool, lite: bool, tmp_path: Path,
) -> None:
    """red_proofs.toml#assistant-erasure-late-refusal-reconciliation"""
    release = AsyncMock()
    busy = ErasureLockBusy("temporary local lock contention")
    first = ForgetResult(chunks_removed=1, sources_removed=["note-0001"], message="erased")
    forget_memo = Mock(side_effect=[first, busy] if completed else [busy])
    assistant = SimpleNamespace(
        folder=Path("notes"),
        path_of=Mock(return_value=Path("notes/note-0001.md")),
        folder_memo=lambda source: source,
        check_memo_name=Mock(),
        forget_result=forget_memo,
    )
    deps = _erase_deps(
        {"limiter": SimpleNamespace(release_idempotency_reservation=release)},
        access_context=Mock(return_value=None), assistant=assistant,
    )

    def erase() -> str:
        return asyncio.run(_erase(
            deps, cast(Any, object()), ["note-0001", "note-0002"], "retry-key",
            operation="recall_forget", tool="forget", eraser=Mock(),
        ))

    with (LiteStore(tmp_path / "memory.db", dim=2) if lite else nullcontext()) as store:
        if store is not None:
            cast(AsyncMock, deps.require_mutation).return_value = (store, None)

        if lite and completed:
            try:
                response = erase()
            except ToolError as error:
                raise AssertionError("expected a stored reconciliation receipt") from error
            assert json.loads(response)["status"] == "reconciliation_required"
            assert erase() == response
        else:
            with pytest.raises(ToolError) as refused:
                erase()
            receipt = json.loads(str(refused.value))
            assert receipt["error"] == ("erasure_incomplete" if completed else "erasure_lock_busy")
            assert ("nothing was deleted" in receipt["message"]) is not completed

    assert forget_memo.call_count == (2 if completed else 1)
    assert release.await_count == (0 if completed else 1)
    cast(AsyncMock, deps.record_mutation_result).assert_not_awaited()


def test_cancelled_erasure_preparation_releases_the_key_and_keeps_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#erasure-preparation-release-is-interrupted-by-cancellation"""
    failure = OSError("temporary storage read failed")
    errors: list[OSError] = []
    released: list[tuple[str, str]] = []

    async def release(tenant: str, key: str) -> None:
        await checkpoint()
        released.append((tenant, key))

    assistant = SimpleNamespace(
        folder=Path("notes"),
        path_of=Mock(return_value=Path("notes/memo-1.md")),
        folder_memo=Mock(side_effect=failure),
    )
    deps = _erase_deps(
        {"limiter": SimpleNamespace(release_idempotency_reservation=release)},
        access_context=Mock(return_value=None),
        assistant=assistant,
    )
    eraser = Mock()

    async def erase() -> None:
        with anyio.CancelScope() as scope:
            async def fail_in_cancelled_scope(action: Callable[[], str]) -> str:
                try:
                    return action()
                finally:
                    scope.cancel()

            monkeypatch.setattr(server_memory_admin, "_to_thread", fail_in_cancelled_scope)
            try:
                await _erase(
                    deps, cast(Any, object()), ["memo-1"], "retry-key",
                    operation="recall_forget", tool="forget", eraser=eraser,
                )
            except OSError as exc:
                errors.append(exc)

    anyio.run(erase)
    eraser.assert_not_called()
    assert errors == [failure], "cancellation replaced the original preparation error"
    assert released == [("tenant-a", "retry-key")]


def test_a_folder_memo_the_assistant_cannot_erase_goes_to_the_plain_eraser_by_path() -> None:
    """red_proofs.toml#erasure-unerased-memo-keeps-its-name"""
    assistant = SimpleNamespace(
        folder=Path("/folder"),
        folder_memo=lambda source: "memo-1" if source == "memo-1" else None,
        check_memo_name=lambda *a, **k: None,
        forget_result=lambda *a, **k: None,
        _stored_sources=lambda *a: ({"/folder/memo-1.md", "file:///folder/memo-1.md"}, set(), set()),
    )
    asked: list[tuple[list[str], object]] = []

    def eraser(store: object, sources: list[str], shadow: object, control: object, **kwargs: object) -> ForgetResult:
        asked.append((list(sources), kwargs["exact"]))
        return ForgetResult(chunks_removed=0, sources_removed=[], sources_not_found=sources[:1], message="nothing")

    state: dict[str, object] = {}
    deps = _erase_deps(state, access_context=Mock(return_value=None), assistant=assistant)
    payload = asyncio.run(_erase(
        deps, cast(Any, object()), ["memo-1"], None,
        operation="recall_forget", tool="forget", eraser=eraser,
    ))
    assert asked == [(["/folder/memo-1.md", "file:///folder/memo-1.md"], True)]
    assert json.loads(payload) == {
        "chunks_removed": 0,
        "sources_removed": [],
        "sources_not_found": ["/folder/memo-1.md"],
        "message": "nothing",
        "outbox_events_scrubbed": 0,
        "staged_files_removed": 0,
        "facts_retracted": 0,
        "facts_redacted": 0,
    }
    record = cast(AsyncMock, deps.record_mutation_result)
    assert record.await_args.args == (state, "tenant-a", None, payload)
