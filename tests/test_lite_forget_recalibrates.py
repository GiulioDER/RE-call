"""A forget on a lite store leaves strict search answering, without a refresh by hand.

A forget deletes the stored test questions of every fit measured on the forgotten memo
(`LiteStore.delete_sources`), since they quote its text, so the fit's threshold can no longer be
carried forward. Every other write runs `recall.lite.upkeep.after_write`, which refits when the
carry fails; forget did not, so the next strict search refused with `CALIBRATION_STALE` until a
person ran `recall lite refresh`. The embedder below is `test_lite_calibration`'s content-word
embedder, so calibration certifies offline.

Invariants:
- F1 `forget_memory` with the store's embedder leaves a certified calibration, and strict search
  answers trusted from a memo that is left.
- F2 `withdraw_memory` does the same.
- F3 a forget that leaves too little memory to certify still refuses: the upkeep refits only when
  a refit can certify, it never serves the erased fit's threshold.
- F4 `recall forget --yes` hands the store's embedder to that upkeep, so the next `recall search`
  is served.
- F5 the MCP `recall_forget` does too, refitting in the background as its index path does.
- F6 a keyed MCP `recall_forget` stores its receipt and releases the write lane before its upkeep
  waits on the provider: the call returns, a replay of its key returns the same receipt, and
  another writer takes the lane, all while the provider is still pending (#1617).
- F7 an erasure's upkeep queued behind a running ordinary refit keeps its own environment, and is
  not folded into a waiting upkeep with the rescue off: the active rescue root it names is built
  and serves a search once all of them land (#1617).
- F8 F6 for a memo of the assistant folder, which `recall_forget` erases through
  `AssistantMemos.forget_result`: its refresh, and the upkeep in it, no longer run under the lane
  and before the receipt (#1617).
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from recall.calibration_v2 import CalibrationStatus
from recall.lite import LiteStore
from recall.lite.calibration import auto_calibrate, wait_for_refit
from recall.trust_policy import TrustFailureCode, TrustRefusal
from recall_mcp.lifecycle import forget_memory, withdraw_memory
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # _offline: autouse fixture
from tests.test_lite_calibration import ContentWordEmbedder, _store, _strict, _write_memos
from tests.test_lite_mcp import QUESTION, _serve, lite_env  # noqa: F401  # lite_env: fixture
from tests.test_assistant_surface import _serve_both, envs  # noqa: F401  # envs: fixture


def _certified(tmp_path: Path, memos: int) -> LiteStore:
    store = _store(tmp_path, memos)
    assert auto_calibrate(store, ContentWordEmbedder()).status is CalibrationStatus.CERTIFIED
    return store


def test_forget_leaves_strict_search_answering(tmp_path: Path) -> None:
    """F1. Red: red_proofs.toml#lite-forget-skips-upkeep."""
    store = _certified(tmp_path, 48)
    result = forget_memory(store, ["memo-003.md"], embedder=ContentWordEmbedder())
    assert result.chunks_removed == 1
    assert store.resolve_calibration().status is CalibrationStatus.CERTIFIED, (
        f"strict search refuses after a forget until a refresh by hand: {result.message}"
    )
    answer = _strict(store)
    assert answer.trust_state == "trusted" and answer.hits[0].provenance.file == "memo-007.md"
    assert "Calibration: certified" in result.message, result.message


def test_withdraw_leaves_strict_search_answering(tmp_path: Path) -> None:
    """F2. Red: red_proofs.toml#lite-forget-skips-upkeep."""
    store = _certified(tmp_path, 48)
    result = withdraw_memory(store, ["memo-003.md"], embedder=ContentWordEmbedder())
    assert result.chunks_removed == 1
    assert store.resolve_calibration().status is CalibrationStatus.CERTIFIED, (
        f"strict search refuses after a withdraw until a refresh by hand: {result.message}"
    )
    assert _strict(store).trust_state == "trusted"


def test_forget_below_the_floor_still_refuses(tmp_path: Path) -> None:
    """F3. Red: red_proofs.toml#lite-resolve-serves-uncarried-fit."""
    store = _certified(tmp_path, 24)
    gone = [f"memo-{i:03d}.md" for i in range(8, 13)]
    result = forget_memory(store, gone, embedder=ContentWordEmbedder())
    assert result.chunks_removed == len(gone)
    assert "Calibration: missing" in result.message, result.message
    with pytest.raises(TrustRefusal) as refused:
        _strict(store)
    assert refused.value.code is TrustFailureCode.CALIBRATION_STALE, (
        "a store too small to certify served the threshold of a fit measured on erased memos"
    )


def test_the_cli_forget_keeps_search_answering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F4. Red: red_proofs.toml#cli-forget-passes-no-embedder."""
    from recall.cli_commands import index_search

    monkeypatch.setattr(index_search, "_make_embedder", lambda *_a, **_k: ContentWordEmbedder())
    monkeypatch.setenv("RECALL_TRUST_MODE", "strict")
    _write_memos(tmp_path / "m", 48)
    base = ["--embedder", "hashing", "--dsn", "sqlite:///" + (tmp_path / "memory.db").as_posix()]
    indexed = run_cli([*base, "index", str(tmp_path / "m")])
    assert "calibration: certified" in indexed, indexed
    forgot = run_cli([*base, "forget", str((tmp_path / "m" / "memo-003.md").resolve()), "--yes"])
    assert "Calibration: certified" in forgot, f"the CLI forget left no calibration in force: {forgot}"
    found = run_cli([*base, "search", QUESTION])
    assert "CALIBRATION_STALE" not in found and "memo-007.md" in found, found


def test_the_mcp_forget_keeps_search_answering(lite_env: dict[str, str], tmp_path: Path) -> None:  # noqa: F811  # pytest fixture
    """F5. Red: red_proofs.toml#mcp-forget-passes-no-embedder."""
    _write_memos(tmp_path / "mem", 48)

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        indexed = json.loads(await call("recall_index", path=str(tmp_path / "mem")))
        assert "Calibration: certified" in indexed["message"], indexed
        forgot = json.loads(await call("recall_forget", sources=["mem/memo-003.md"]))
        assert forgot["chunks_removed"] == 1, forgot
        wait_for_refit(state["store"], timeout=60)
        assert state["store"].resolve_calibration().status is CalibrationStatus.CERTIFIED, (
            f"the MCP forget left strict search refusing: {forgot['message']}"
        )
        result = json.loads(await call("recall_search", query=QUESTION))
        assert result["calibrated"] is True and result["abstained"] is False, result

    _serve(lite_env, body)


def test_a_keyed_mcp_forget_answers_before_its_upkeep_waits_on_the_provider(
    lite_env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811  # pytest fixture
) -> None:
    """F6. Red: red_proofs.toml#mcp-erasure-upkeep-under-the-receipt-lane."""
    from recall.backends import write_session
    from recall.lite import calibration

    _write_memos(tmp_path / "mem", 48)
    entered, release = threading.Event(), threading.Event()
    real = calibration.ensure_calibrated

    def pending_provider(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(60)
        return real(*args, **kwargs)

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        indexed = json.loads(await call("recall_index", path=str(tmp_path / "mem")))
        assert "Calibration: certified" in indexed["message"], indexed
        monkeypatch.setattr(calibration, "ensure_calibrated", pending_provider)
        forget = asyncio.ensure_future(call("recall_forget", sources=["mem/memo-003.md"], idempotency_key="k-1617"))
        try:
            assert await asyncio.to_thread(entered.wait, 30), "the erasure's upkeep never started"
            done, _ = await asyncio.wait({forget}, timeout=10)
            assert forget in done, "the erasure waited for the provider before answering"
            first = json.loads(forget.result())
            assert first["chunks_removed"] == 1, first
            replay = await asyncio.wait_for(
                call("recall_forget", sources=["mem/memo-003.md"], idempotency_key="k-1617"), timeout=10
            )
            assert json.loads(replay) == first, f"a replay did not return the stored receipt: {replay}"

            def other_writer() -> bool:
                with write_session(state["store"], "probe", wait_s=0):
                    return True

            assert await asyncio.to_thread(other_writer), "the erasure held the write lane while the provider was pending"
        finally:
            release.set()
            await forget
        wait_for_refit(state["store"], timeout=60)
        assert state["store"].resolve_calibration().status is CalibrationStatus.CERTIFIED

    _serve(lite_env, body)


def test_an_erasure_queued_behind_an_ordinary_refit_builds_its_own_rescue_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F7. Red: red_proofs.toml#lite-upkeep-coalesces-other-settings."""
    from recall.lite import calibration
    from recall.lite.calibration import schedule_refit, schedule_upkeep
    from recall.trust import trusted_search
    from recall_mcp.lifecycle import defer_lite_erasure_upkeep
    from tests.test_lite_atomic_rescue import QUERY, _certified as _rescue_store, _env, _in_force

    for name in ("RECALL_ATOMIC_RESCUE_MODE", "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT", "RECALL_ATOMIC_RESCUE_MODE_BY_TENANT"):
        monkeypatch.delenv(name, raising=False)
    store, embedder = _rescue_store(tmp_path)
    root = tmp_path / "atomic"
    started, release = threading.Event(), threading.Event()
    real, real_wanted = calibration._fit_and_build, calibration._refit_wanted

    def held_fit(*args: Any, **kwargs: Any) -> Any:
        started.set()
        release.wait(60)
        return real(*args, **kwargs)

    monkeypatch.setattr(calibration, "_refit_wanted", lambda _store: True)
    monkeypatch.setattr(calibration, "_fit_and_build", held_fit)
    try:
        assert schedule_refit(store, embedder, env={}), "the ordinary refit did not start"
        assert started.wait(30), "the ordinary refit never reached its fit"
        monkeypatch.setattr(calibration, "_refit_wanted", real_wanted)
        result = forget_memory(store, ["memo-003.md"])
        assert result.chunks_removed == 1, result.message
        # Another erasure's upkeep, waiting with the rescue off, cannot stand in for this one.
        assert not schedule_upkeep(store, embedder, env={})
        # The server's environment turns the rescue on, with its own artifact root.
        for name, value in _env(root).items():
            monkeypatch.setenv(name, value)
        defer_lite_erasure_upkeep(store, embedder)
    finally:
        release.set()
    wait_for_refit(store, timeout=120)
    assert store.resolve_calibration().status is CalibrationStatus.CERTIFIED
    assert _in_force(store, root).is_file(), "the erasure's upkeep was folded into a refit with other rescue settings"
    served = trusted_search(store, embedder, QUERY, k=8, candidate_k=20, env=_env(root))
    assert served.hits, "the active rescue root did not serve a search"


def test_a_keyed_forget_of_an_assistant_memo_answers_before_its_upkeep_waits_on_the_provider(
    envs: tuple[dict[str, str], dict[str, str]], monkeypatch: pytest.MonkeyPatch  # noqa: F811  # pytest fixture
) -> None:
    """F8. Red: red_proofs.toml#assistant-erasure-refreshes-under-the-receipt-lane."""
    from recall.backends import write_session
    from recall.lite import calibration

    entered, release = threading.Event(), threading.Event()
    real = calibration.ensure_calibrated

    def pending_provider(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(60)
        return real(*args, **kwargs)

    async def body(a: Callable[..., Any], _plain: Callable[..., Any], state: dict[str, Any]) -> None:
        await a("recall_remember", text="My bike lock combination is 8153.", kind="note")
        monkeypatch.setattr(calibration, "ensure_calibrated", pending_provider)
        args = {"sources": ["note-0001"], "idempotency_key": "k-1617-memo"}
        forget = asyncio.ensure_future(a("recall_forget", **args))
        try:
            assert await asyncio.to_thread(entered.wait, 30), "the erasure's upkeep never started"
            done, _ = await asyncio.wait({forget}, timeout=10)
            assert forget in done, "the memo erasure waited for the provider before answering"
            first = json.loads(forget.result())
            assert first["sources_removed"] == ["note-0001"], first
            replay = await asyncio.wait_for(a("recall_forget", **args), timeout=10)
            assert json.loads(replay) == first, f"a replay did not return the stored receipt: {replay}"

            def other_writer() -> bool:
                with write_session(state["store"], "probe", wait_s=0):
                    return True

            assert await asyncio.to_thread(other_writer), "the memo erasure held the write lane while the provider was pending"
        finally:
            release.set()
            await forget
        wait_for_refit(state["store"], timeout=60)
        assert state["store"].resolve_calibration().status is CalibrationStatus.CERTIFIED

    _serve_both(envs, body)
