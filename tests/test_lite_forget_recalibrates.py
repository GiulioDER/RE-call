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
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from recall.calibration_v2 import CalibrationStatus
from recall.lite import LiteStore
from recall.lite.calibration import auto_calibrate, wait_for_refit
from recall.trust_policy import TrustFailureCode, TrustRefusal
from recall.memory_lifecycle import forget_memory, withdraw_memory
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
    from recall.cli_commands import erasure, index_cmd, search_cmd

    monkeypatch.setattr(index_cmd, "_make_embedder", lambda *_a, **_k: ContentWordEmbedder())
    monkeypatch.setattr(search_cmd, "_make_embedder", lambda *_a, **_k: ContentWordEmbedder())
    monkeypatch.setattr(erasure, "_make_embedder", lambda *_a, **_k: ContentWordEmbedder())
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
    from recall.lite.calibration import schedule_refit
    from recall.lite.upkeep import schedule_upkeep
    from recall.trust import trusted_search
    from recall.memory_lifecycle import defer_lite_erasure_upkeep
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


def test_overtaken_erasure_refit_keeps_current_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fit that covers the live corpus survives a delayed fit. See red_proofs.toml#lite-erasure-publishes-overtaken-fit."""
    from recall.lite import calibration

    store = _certified(tmp_path, 48)
    embedder = ContentWordEmbedder()
    measure = calibration.measure_top_cosines

    def finish_later(*args: Any, **kwargs: Any) -> Any:
        samples = measure(*args, **kwargs)
        monkeypatch.setattr(calibration, "measure_top_cosines", measure)
        second = forget_memory(store, ["memo-004.md"], embedder=embedder)
        assert "Calibration: certified" in second.message
        return samples

    monkeypatch.setattr(calibration, "measure_top_cosines", finish_later)
    first = forget_memory(store, ["memo-003.md"], embedder=embedder)
    assert first.chunks_removed == 1
    assert store.resolve_calibration().status is CalibrationStatus.CERTIFIED
    assert _strict(store).trust_state == "trusted"


@pytest.mark.parametrize("mark_forgotten", [False, True])
def test_missing_source_only_fences_a_fit_when_forgotten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mark_forgotten: bool,
) -> None:
    """See red_proofs.toml#lite-missing-source-delete-overtakes-fit."""
    from recall.lite import calibration

    store = _store(tmp_path, 48)
    measure = calibration.measure_top_cosines

    def finish_later(*args: Any, **kwargs: Any) -> Any:
        samples = measure(*args, **kwargs)
        assert store.delete_sources(["absent.md"], mark_forgotten=mark_forgotten) == 0
        return samples

    monkeypatch.setattr(calibration, "measure_top_cosines", finish_later)
    auto_calibrate(store, ContentWordEmbedder())
    assert (store.latest_calibration_json() is None) is mark_forgotten


def test_binding_read_failure_preserves_erasure_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An upkeep setup failure leaves the committed result available. See red_proofs.toml#lite-erasure-binding-read-outside-receipt."""
    store = _certified(tmp_path, 48)

    def unreadable() -> None:
        raise sqlite3.OperationalError("fixture detail")

    monkeypatch.setattr(store, "bound_embedder", unreadable)
    try:
        result = forget_memory(store, ["memo-003.md"], embedder=ContentWordEmbedder())
    except sqlite3.OperationalError:
        result = None
    assert "memo-003.md" not in store.source_manifest()
    assert result is not None, "a post-commit read failure lost the erasure receipt"
    assert result.chunks_removed == 1
    assert "OperationalError" in result.message and "fixture detail" not in result.message


def test_erasure_preserves_stored_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Erasure succeeds without recalibrating against an incompatible profile. See red_proofs.toml#lite-erasure-calibrates-other-profile."""
    store = _certified(tmp_path, 48)
    store.record_embedder_spec("voyage", profile="voyage-4-v1")
    monkeypatch.setenv("RECALL_EMBED_PROFILE", "voyage-4-retrieval-v1")
    result = forget_memory(store, ["memo-003.md"], embedder=ContentWordEmbedder())
    assert result.chunks_removed == 1
    assert store.resolve_calibration().status is CalibrationStatus.STALE
    assert "RECALL_EMBED_PROFILE" in result.message


@pytest.mark.parametrize("job", ["refit", "upkeep"])
def test_refit_failure_logs_only_exception_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, job: str,
) -> None:
    """Background refit and erasure upkeep diagnostics keep provider-supplied exception details
    out of logs. See red_proofs.toml#lite-refit-logs-provider-error and
    red_proofs.toml#lite-erasure-upkeep-logs-provider-error."""
    from recall.lite import calibration

    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("fixture detail")

    store = _store(tmp_path, 48)
    monkeypatch.setattr(calibration, "auto_calibrate", fail)
    from recall.lite.upkeep import schedule_upkeep

    schedule = calibration.schedule_refit if job == "refit" else schedule_upkeep
    schedule(store, ContentWordEmbedder(), env={})
    wait_for_refit(store, timeout=60)
    assert "RuntimeError" in caplog.text
    assert "fixture detail" not in caplog.text


def test_keyed_mcp_erasure_records_bounded_receipt(
    lite_env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811  # pytest fixture
) -> None:
    """An oversized ordinary result is stored as a bounded replay response. See red_proofs.toml#lite-erasure-skips-ordinary-receipt-limit."""
    from recall.lite import receipts
    from recall_mcp import server_memory_admin

    _write_memos(tmp_path / "mem", 4)

    def check(result: str) -> None:
        if "chunks_removed" in result:
            raise ValueError("fixture receipt limit")

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        await call("recall_index", path=str(tmp_path / "mem"))
        monkeypatch.setattr(receipts, "check_result_size", check)
        monkeypatch.setattr(server_memory_admin, "check_result_size", check)
        raw = await call("recall_forget", sources=["mem/memo-003.md"], idempotency_key="short-receipt")
        assert "mem/memo-003.md" not in state["store"].source_manifest()
        assert '"status": "reconciliation_required"' in raw, raw
        assert await call("recall_forget", sources=["mem/memo-003.md"], idempotency_key="short-receipt") == raw
        wait_for_refit(state["store"], timeout=60)

    _serve(lite_env, body)

def test_erasure_rescue_checks_binding_at_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rescue worker cannot use an embedding binding that another write replaced. See red_proofs.toml#lite-erasure-rescue-uses-overtaken-binding."""
    from recall.lite import atomic, upkeep
    from recall.rescue_build import Built

    store = _certified(tmp_path, 48)
    embedder = ContentWordEmbedder()
    reached_manifest = []

    def change_binding(target: Any, old_embedder: ContentWordEmbedder) -> Built:
        store.record_embedder_spec("other", model="other", dimension=embedder.dim)
        with target.lock(), target.bind(old_embedder):
            reached_manifest.append(target.manifest)
        return Built(None, "fixture")

    monkeypatch.setattr(atomic, "configured_root", lambda *_args: tmp_path / "rescue")
    monkeypatch.setattr(atomic, "require_atomic_dependency", lambda: None)
    monkeypatch.setattr(atomic, "build", change_binding)
    result = upkeep.after_write(store, embedder, env={}, erasure=True)
    assert result.calibration is not None
    assert reached_manifest == [], "an obsolete embedder reached the rescue manifest"

@pytest.mark.parametrize("entry_point", ["background", "manual"])
def test_calibration_report_and_refit_pin_the_rescue_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry_point: str,
) -> None:
    """See red_proofs.toml#lite-background-refit-rebuild-uses-overtaken-binding and
    red_proofs.toml#lite-manual-refit-rebuild-uses-overtaken-binding.
    """
    from recall.lite import atomic, calibration
    from recall.rescue_build import Built

    store = _certified(tmp_path, 48)
    embedder = ContentWordEmbedder()
    # A store from before vectors recorded their profile: only the fit's binding can show a model change.
    legacy = list(store.iter_chunks())
    for chunk in legacy:
        del chunk.metadata["lite_embedding_fingerprint"]
    store.upsert(legacy, embedder.embed([chunk.text for chunk in legacy]))
    fit = calibration.auto_calibrate
    attempted = []

    def next_fit(current: LiteStore, *args: Any, **kwargs: Any) -> calibration.CalibrationOutcome:
        return fit(current, ContentWordEmbedder(name="newer-fit"))

    def observe(target: Any, *args: Any) -> Built:
        attempted.append(target.manifest)
        return Built(None, "fixture")

    monkeypatch.setattr(calibration, "auto_calibrate", next_fit)
    monkeypatch.setattr(atomic, "configured_root", lambda *_args: tmp_path / "rescue")
    monkeypatch.setattr(atomic, "require_atomic_dependency", lambda: None)
    monkeypatch.setattr(atomic, "build", observe)
    if entry_point == "background":
        calibration._fit_and_build(store, embedder, env={})
    else:
        calibration.run_report(store, embedder, env={})
    assert store.bound_embedder() == ("newer-fit", embedder.dim)
    assert attempted == [], "an obsolete embedder reached the newer fit's rescue manifest"
