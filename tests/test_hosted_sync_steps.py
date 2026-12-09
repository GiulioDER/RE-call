"""The exits of `sync_memory_roots` that no other test reaches: a config with no endpoint, a
non-positive deadline, and an ingest refused after an earlier batch was confirmed.

The transport is stubbed; each case asserts the returned outcome and the manifest it recorded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from recall_hooks import credentials as cred
from recall_hooks import hosted

CFG = {"endpoint": "https://mcp.example.test/mcp", "tenant": "t", "account": "steps@example.test"}


def _root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...]) -> Path:
    root = tmp_path / "memory"
    root.mkdir(parents=True)
    for name in names:
        (root / name).write_text(f"# {name}\n\nOrdinary prose about {name}.\n", encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setattr(cred, "headers", lambda _c: {"Authorization": "Bearer x"})
    monkeypatch.setattr(hosted, "remote_inventory", lambda *_a, **_k: {})
    return root


def test_a_config_without_an_endpoint_is_refused_before_anything_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#hosted-sync-no-endpoint-not-refused."""
    root = _root(tmp_path, monkeypatch, ("a.md",))
    read: list[object] = []
    monkeypatch.setattr(hosted, "read_manifest", lambda config: read.append(config) or {})
    outcome = hosted.sync_memory_roots([("worktree", root)], {"endpoint": ""})
    assert outcome == hosted.SyncOutcome(kind="refusal", message="hosted config names no endpoint")
    assert read == []


def test_a_negative_deadline_is_read_as_zero_and_a_still_clock_sends_every_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#hosted-sync-negative-deadline-kept."""
    root = _root(tmp_path, monkeypatch, ("a.md", "b.md"))
    sent: list[list[str]] = []
    monkeypatch.setattr(
        hosted,
        "call_tool",
        lambda _e, _h, _t, params, **_k: sent.append([f["name"] for f in params["files"]]) or {},
    )
    config = {**CFG, "sync": {"timeout_s": -5}}
    outcome = hosted.sync_memory_roots(
        [("worktree", root)], config, limits=hosted.Limits(max_files=1), clock=lambda: 100.0
    )
    assert (outcome.kind, outcome.uploaded, outcome.pending) == ("ok", 2, 0)
    assert len(sent) == 2
    manifest = hosted.read_manifest(config)
    assert manifest["pending"] == {}
    assert "last_error" not in manifest


def test_an_ingest_refused_mid_sync_keeps_the_rest_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#hosted-sync-refused-batch-counted-as-sent."""
    root = _root(tmp_path, monkeypatch, ("a.md", "b.md", "c.md"))
    calls: list[list[str]] = []

    def call_tool(_e: str, _h: object, _t: str, params: dict[str, Any], **_k: object) -> dict:
        calls.append([f["name"].rsplit("/", 1)[-1] for f in params["files"]])
        if len(calls) == 2:
            raise hosted.SyncError("quota", "monthly quota reached")
        return {}

    monkeypatch.setattr(hosted, "call_tool", call_tool)
    outcome = hosted.sync_memory_roots(
        [("worktree", root)], CFG, limits=hosted.Limits(max_files=1), clock=lambda: 0.0
    )
    assert outcome == hosted.SyncOutcome(
        kind="quota", uploaded=1, unchanged=0, pending=2, message="monthly quota reached"
    )
    assert calls == [["a.md"], ["b.md"]]
    manifest = hosted.read_manifest(CFG)
    assert sorted(name.rsplit("/", 1)[-1] for name in manifest["pending"]) == ["b.md", "c.md"]
    assert manifest["last_error"] == {"kind": "quota", "message": "monthly quota reached"}
