"""Coalescing at the Lite refresh CLI and writer lane boundary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import recall.lite.refresh as refresh_mod
from recall.cli import main
from recall.cli_commands import EXIT_BUSY, EXIT_OK
from recall.lite import LiteStore, writer_lock


@pytest.mark.parametrize(
    "explicit_options",
    [
        pytest.param(("--force",), id="force"),
        pytest.param(("--allow-prune",), id="allow-prune"),
        pytest.param(("--embedder", "hashing-64"), id="switch-embedder"),
    ],
)
def test_lite_refresh_coalesces_only_equivalent_intent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    explicit_options: tuple[str, ...],
) -> None:
    """red_proofs.toml#lite-refresh-coalesces-only-equivalent-intent"""
    monkeypatch.delenv("RECALL_EMBEDDER", raising=False)
    monkeypatch.delenv("RECALL_EMBED_PROFILE", raising=False)
    monkeypatch.delenv("RECALL_SOURCE_POLICY_FILE", raising=False)
    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_MODE", "off")
    monkeypatch.delenv("RECALL_ATOMIC_RESCUE_MODE_BY_TENANT", raising=False)
    root = tmp_path / "memory"
    root.mkdir()
    (root / "memo.md").write_text("# A memo\n\nA changed memo is ready to index.\n", encoding="utf-8")
    db = tmp_path / "memory.db"
    with LiteStore(db, dim=64) as store:
        store.record_embedder_spec("hashing", profile="")

    queue = writer_lock.lanes_dir(db) / "write.queue"
    queue.mkdir(parents=True, exist_ok=True)
    waiter = queue / "000000000001-0.ticket"
    ticket_alive = writer_lock._ticket_alive
    monkeypatch.setattr(writer_lock, "_ticket_alive", lambda path: path == waiter or ticket_alive(path))

    def run(*options: str) -> tuple[int, str]:
        argv = ["lite", "refresh", "--store", str(db), "--memory", str(root), "--wait", "0", "--json"]
        try:
            main([*argv, *options])
        except SystemExit as exc:
            assert isinstance(exc.code, int), exc.code
            code = exc.code
        else:
            code = EXIT_OK
        return code, json.loads(capsys.readouterr().out)["outcome"]

    def enqueue(_db: Path, *, lane: str, purpose: str, **_kwargs: object) -> None:
        waiter.write_text(json.dumps({"purpose": purpose}), encoding="utf-8")
        raise writer_lock.LiteWriterBusy(lane, purpose, 0, 2, None)

    with monkeypatch.context() as queued:
        queued.setattr(refresh_mod, "lite_lane", enqueue)
        assert run() == (EXIT_BUSY, "busy")
    assert run() == (EXIT_OK, "coalesced")
    assert run(*explicit_options) == (EXIT_BUSY, "busy")

    with monkeypatch.context() as queued:
        queued.setattr(refresh_mod, "lite_lane", enqueue)
        assert run(*explicit_options) == (EXIT_BUSY, "busy")
    assert run() == (EXIT_BUSY, "busy")


def test_lite_refresh_coalesces_only_equivalent_embedder_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#lite-refresh-coalesces-only-equivalent-embedder-bindings"""
    for name in (
        "RECALL_EMBEDDER", "RECALL_EMBED_PROFILE", "RECALL_SOURCE_POLICY_FILE",
        "RECALL_ATOMIC_RESCUE_MODE_BY_TENANT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_ATOMIC_RESCUE_MODE", "off")
    root = tmp_path / "memory"
    root.mkdir()
    db = tmp_path / "memory.db"
    with LiteStore(db, dim=64) as store:
        store.record_embedder_spec("hashing", profile="")

    queue = writer_lock.lanes_dir(db) / "write.queue"
    queue.mkdir(parents=True, exist_ok=True)
    waiter = queue / "000000000001-0.ticket"
    ticket_alive = writer_lock._ticket_alive
    monkeypatch.setattr(writer_lock, "_ticket_alive", lambda path: path == waiter or ticket_alive(path))

    def run() -> tuple[int, str]:
        argv = ["lite", "refresh", "--store", str(db), "--memory", str(root), "--wait", "0", "--json"]
        try:
            main(argv)
        except SystemExit as exc:
            assert isinstance(exc.code, int), exc.code
            code = exc.code
        else:
            code = EXIT_OK
        return code, json.loads(capsys.readouterr().out)["outcome"]

    def enqueue(_db: Path, *, lane: str, purpose: str, **_kwargs: object) -> None:
        waiter.write_text(json.dumps({"purpose": purpose}), encoding="utf-8")
        raise writer_lock.LiteWriterBusy(lane, purpose, 0, 2, None)

    (root / "memo.md").write_text("# A memo\n\nWork is pending.\n", encoding="utf-8")
    with monkeypatch.context() as queued:
        queued.setattr(refresh_mod, "lite_lane", enqueue)
        assert run() == (EXIT_BUSY, "busy")
    assert run() == (EXIT_OK, "coalesced")

    with LiteStore(db, dim=64) as store:
        store.record_embedder_spec("hashing-64", profile="")
    (root / "later.md").write_text("# Later\n\nWork is pending under the new binding.\n", encoding="utf-8")

    assert run() == (EXIT_BUSY, "busy"), "the current binding must not join an obsolete waiter"
    with monkeypatch.context() as queued:
        queued.setattr(refresh_mod, "lite_lane", enqueue)
        assert run() == (EXIT_BUSY, "busy")
    assert run() == (EXIT_OK, "coalesced")
