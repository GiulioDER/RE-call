"""Lite graph compilation checks the selected store before starting a build."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from recall import cli
from recall.cli_commands import _shared
from recall.compiled_graph import service
from recall.lite import LiteStore
from tests.lite_cli_support import run_cli


def test_lite_graph_compile_refuses_an_alternate_table_before_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#lite-graph-compile-refuses-alternate-table"""
    path = tmp_path / "memory.db"
    with LiteStore(path, dim=2) as store:
        tenant = store.tenant

    monkeypatch.setattr(cli, "_DOTENV_ERROR", None)
    monkeypatch.setenv(service.MODE_ENV, "shadow")
    monkeypatch.setenv(service.ROOT_ENV, str(tmp_path / "artifacts"))
    monkeypatch.delenv(service.MODE_BY_TENANT_ENV, raising=False)

    initialized: list[str] = []

    def make_embedder(_name: str) -> SimpleNamespace:
        initialized.append("embedder")
        return SimpleNamespace(dim=2)

    def open_store(_dsn: str, **_kwargs: object) -> LiteStore:
        initialized.append("store")
        raise AssertionError("compile attempted to open a writable store")

    monkeypatch.setattr(_shared, "_make_embedder", make_embedder)
    monkeypatch.setattr(LiteStore, "from_dsn", staticmethod(open_store))

    out = run_cli([
        "--dsn", "sqlite:///" + path.as_posix(), "--tenant", tenant,
        "--table", "scratch_chunks", "graph", "compile",
    ])

    assert not initialized, out
    assert "EXIT:" in out and "--table" in out and "scratch_chunks" in out, out


@pytest.mark.parametrize("flags", [(), ("--dry-run",)], ids=["build", "dry-run"])
def test_lite_graph_compile_refuses_generation_before_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...],
) -> None:
    """red_proofs.toml#lite-graph-compile-refuses-generation"""
    from recall.cli_commands import graph_cmd

    path = tmp_path / "memory.db"
    with LiteStore(path, dim=2) as store:
        tenant = store.tenant

    monkeypatch.setattr(cli, "_DOTENV_ERROR", None)
    monkeypatch.setenv(service.MODE_ENV, "shadow")
    monkeypatch.setenv(service.ROOT_ENV, str(tmp_path / "artifacts"))
    for name in (service.MODE_BY_TENANT_ENV, "RECALL_EMBEDDER", "RECALL_EMBED_PROFILE"):
        monkeypatch.delenv(name, raising=False)

    initialized: list[str] = []

    def attempt(stage: str) -> None:
        initialized.append(stage)
        raise AssertionError(f"compile reached {stage}")

    monkeypatch.setattr(_shared, "_make_embedder", lambda *_args: attempt("embedder"))
    monkeypatch.setattr(graph_cmd, "_compile_estimate", lambda *_args: attempt("estimate"))
    monkeypatch.setattr(LiteStore, "from_dsn", staticmethod(lambda *_a, **_kw: attempt("writable store")))

    out = run_cli([
        "--dsn", "sqlite:///" + path.as_posix(), "--tenant", tenant,
        "graph", "compile", "--generation", "other-generation", *flags,
    ])

    assert not initialized, out
    assert "EXIT:" in out and "--generation" in out and "PostgreSQL" in out, out
