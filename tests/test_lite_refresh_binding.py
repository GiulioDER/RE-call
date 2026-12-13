"""Refresh admission after another Lite writer changes the store binding."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import recall.lite.refresh as refresh_mod
from recall.cli import main
from recall.cli_commands import EXIT_FAILED, EXIT_OK
from recall.lite import LiteStore
from recall.lite.writer_lock import Lane, lite_lane


def test_lite_refresh_refuses_an_embedder_binding_changed_while_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#lite-refresh-rechecks-writer-binding"""
    for name in (
        "RECALL_EMBEDDER", "RECALL_EMBED_PROFILE", "RECALL_SOURCE_POLICY_FILE",
        "RECALL_ATOMIC_RESCUE_MODE_BY_TENANT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_MODE", "off")
    monkeypatch.setenv("RECALL_SUPERSESSION_PROPOSALS", "off")
    root = tmp_path / "memory"
    root.mkdir()
    (root / "memo.md").write_text("# A memo\n\nThis memo needs indexing.\n", encoding="utf-8")
    db = tmp_path / "memory.db"
    with LiteStore(db, dim=64) as store:
        store.record_embedder_spec("hashing", profile="")

    @contextmanager
    def lane_after_switch(
        path: str | Path, *, lane: Lane, purpose: str, wait_s: float | None, coalesce: bool,
    ) -> Iterator[None]:
        with lite_lane(path, lane=lane, purpose="prior embedder switch"):
            with LiteStore(db, dim=64) as other:
                other.record_embedder_spec("other", profile="", model="other-64", dimension=64)
        with lite_lane(path, lane=lane, purpose=purpose, wait_s=wait_s, coalesce=coalesce):
            yield

    monkeypatch.setattr(refresh_mod, "lite_lane", lane_after_switch)
    argv = ["lite", "refresh", "--store", str(db), "--memory", str(root), "--json"]
    try:
        main(argv)
    except SystemExit as exc:
        code = exc.code
    else:
        code = EXIT_OK

    with LiteStore(db, dim=64) as store:
        assert store.count() == 0, "the stale embedder indexed a memo after the binding changed"
    report = json.loads(capsys.readouterr().out)
    assert code == EXIT_FAILED
    assert report["outcome"] == "failed"
    assert "embedder" in report["reason"] and "retry" in report["reason"]
