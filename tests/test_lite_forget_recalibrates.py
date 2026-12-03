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
"""

from __future__ import annotations

import json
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
