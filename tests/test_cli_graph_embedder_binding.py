"""Lite graph compilation uses the embedder recorded by its corpus."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from recall import cli
from recall.cli_commands import _shared
from recall.compiled_graph import service
from recall.lite import LiteStore
from tests.lite_cli_support import run_cli


def test_lite_graph_compile_refuses_a_mismatched_embedder_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#lite-graph-compile-refuses-a-mismatched-embedder-model"""
    path = tmp_path / "memory.db"
    spec, model, dimension = "hashing", "fixture-model", 2
    with LiteStore(path, dim=dimension) as store:
        tenant = store.tenant
        store.record_embedder_spec(spec, profile="")
        store.save_calibration("{}", created_at="2026-01-01T00:00:00Z", model=model, dimension=dimension)
        assert store.bound_embedder() == (model, dimension)

    monkeypatch.setattr(cli, "_DOTENV_ERROR", None)
    monkeypatch.setenv(service.MODE_ENV, "shadow")
    monkeypatch.setenv(service.ROOT_ENV, str(tmp_path / "artifacts"))
    monkeypatch.delenv(service.MODE_BY_TENANT_ENV, raising=False)
    monkeypatch.setenv("RECALL_EMBEDDER", spec)
    monkeypatch.delenv("RECALL_EMBED_PROFILE", raising=False)

    runtime = SimpleNamespace(name=model, dim=dimension)
    builds: list[str] = []

    def make_embedder(selected: str, **_kwargs: object) -> SimpleNamespace:
        assert selected == spec
        return runtime

    def build(_store: LiteStore, embedder: SimpleNamespace, _env: object, **_kwargs: object) -> str:
        builds.append(embedder.name)
        return "compiled graph build was reached"

    monkeypatch.setattr(_shared, "_make_embedder", make_embedder)
    monkeypatch.setattr(service, "ensure_for_store", build)
    argv = ["--dsn", "sqlite:///" + path.as_posix(), "--tenant", tenant, "graph", "compile"]

    out = run_cli(argv)
    assert builds == [model] and "compiled graph build was reached" in out, out
    builds.clear()

    runtime.name = "another-model"
    out = run_cli(argv)

    assert not builds, out
    assert "EXIT:" in out and model in out and runtime.name in out, out


@pytest.mark.parametrize("selection", ("typed", "shell"))
def test_lite_graph_compile_refuses_an_alternate_spec_before_provider_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selection: str,
) -> None:
    """red_proofs.toml#lite-graph-compile-refuses-alternate-embedder-before-initialization"""
    path = tmp_path / "memory.db"
    recorded, alternate, model, dimension = "hashing", "fastembed", "fixture-model", 2
    with LiteStore(path, dim=dimension) as store:
        tenant = store.tenant
        store.record_embedder_spec(recorded, profile="")
        store.save_calibration("{}", created_at="2026-01-01T00:00:00Z", model=model, dimension=dimension)

    monkeypatch.setattr(cli, "_DOTENV_ERROR", None)
    monkeypatch.setenv(service.MODE_ENV, "shadow")
    monkeypatch.setenv(service.ROOT_ENV, str(tmp_path / "artifacts"))
    monkeypatch.delenv(service.MODE_BY_TENANT_ENV, raising=False)
    monkeypatch.delenv("RECALL_EMBED_PROFILE", raising=False)
    monkeypatch.setenv("RECALL_EMBEDDER", alternate if selection == "shell" else recorded)
    selector = ["--embedder", alternate] if selection == "typed" else []

    initializations: list[str] = []
    builds: list[str] = []

    def make_embedder(spec: str, **_kwargs: object) -> SimpleNamespace:
        initializations.append(spec)
        return SimpleNamespace(name=model, dim=dimension)

    def build(_store: LiteStore, embedder: SimpleNamespace, _env: object, **_kwargs: object) -> str:
        builds.append(embedder.name)
        return "compiled graph build was reached"

    monkeypatch.setattr(_shared, "_make_embedder", make_embedder)
    monkeypatch.setattr(service, "ensure_for_store", build)
    out = run_cli([
        "--dsn", "sqlite:///" + path.as_posix(), "--tenant", tenant, *selector, "graph", "compile",
    ])

    assert not initializations and not builds, out
    assert "EXIT:" in out and "use the recorded embedder" in out and recorded in out, out
    assert "use another one anyway" not in out, out
