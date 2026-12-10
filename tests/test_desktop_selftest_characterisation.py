"""Characterisation of the installer self-test branches no other test reached.

`recall.desktop.main._selftest` was split into named steps with no change in behaviour. These
tests were written against the unsplit function and assert the literal values observed there: the
exit status and the exact failure lines it prints. Every UI and native module is replaced, so they
need neither PySide6 nor model weights, and nothing is downloaded.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_CONFIG_KEYS = ("docs_root", "code_root", "memory_root", "corpus_version")


class _Window:
    _fields: dict[str, object] = {"docs_root": object()}

    def __init__(self, **kwargs: object) -> None:
        pass

    def _answers(self) -> dict[str, object]:
        return {}

    def close(self) -> None:
        pass


def _stub_engine(
    monkeypatch: pytest.MonkeyPatch,
    *,
    plan: list[str] | None = None,
    config: dict[str, object] | None = None,
    window_error: Exception | None = None,
    dimension: int = 384,
    cache_root: Path | None = None,
) -> Any:
    """Replace every module the self-test imports, and return `recall.desktop.main`."""
    from recall.desktop import main as desktop_main
    from recall.desktop import ui

    def module(name: str, **members: object) -> None:
        replacement = ModuleType(name)
        replacement.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, replacement)

    keys = ["docs_root"] if plan is None else plan
    module("recall.desktop.install_ui", InstallerWindow=_Window)

    def application_and_window(factory: Any) -> tuple[object, object]:
        if window_error is not None:
            raise window_error
        return object(), factory()

    monkeypatch.setattr(ui, "application_and_window", application_and_window)
    built = dict.fromkeys(_CONFIG_KEYS) if config is None else config
    module(
        "recall.wizard.questions",
        question_plan=lambda **kwargs: [type("Q", (), {"key": key})() for key in keys],
        build_config=lambda answers: built,
    )
    module("recall.wizard.headless", load_config=object(), run_headless=object())
    module("recall.wizard.pipeline", run_corpus=object())
    module("recall.wizard.uninstall", plan_uninstall=object())

    class TextEmbedding:
        def __init__(self, **kwargs: object) -> None:
            pass

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.0] * dimension for _ in texts]

    module("fastembed", TextEmbedding=TextEmbedding)
    module("onnxruntime")
    module("tokenizers")
    monkeypatch.setattr(desktop_main, "_model_cache_exists", lambda: cache_root is not None)
    monkeypatch.setattr(desktop_main, "_model_cache_root", lambda: cache_root)
    return desktop_main


def test_a_form_that_does_not_render_the_question_plan_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cites red_proofs.toml#selftest-question-plan-mismatch-dropped."""
    desktop_main = _stub_engine(monkeypatch, plan=["docs_root", "code_root"])

    assert desktop_main._selftest() == 1
    err = capsys.readouterr().err
    assert "selftest: the form does not render the question plan\n" in err


def test_each_missing_config_key_is_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cites red_proofs.toml#selftest-missing-config-key-dropped."""
    desktop_main = _stub_engine(monkeypatch, config={"code_root": None, "corpus_version": None})

    assert desktop_main._selftest() == 1
    lines = [line for line in capsys.readouterr().err.splitlines() if "missing" in line]
    assert lines == [
        "selftest: the config it builds is missing docs_root",
        "selftest: the config it builds is missing memory_root",
    ]


def test_a_window_that_cannot_be_built_stops_the_selftest(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cites red_proofs.toml#selftest-window-failure-not-reported."""
    desktop_main = _stub_engine(monkeypatch, window_error=RuntimeError("no display"))

    assert desktop_main._selftest() == 1
    out = capsys.readouterr()
    assert out.err == "selftest: building the window failed: RuntimeError: no display\n"
    assert out.out == ""


def test_a_frozen_bundle_checks_the_docker_pins_and_mcp_stdio(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cites red_proofs.toml#selftest-frozen-branch-skipped."""
    desktop_main = _stub_engine(monkeypatch)
    from recall.wizard import stack

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(stack, "_FASTEMBED_RUNTIME_PACKAGES", ("fastembed", "onnxruntime"))
    monkeypatch.setattr(stack, "dockerfile_text", lambda: 'RUN pip install "fastembed==0.8.0"\n')
    started: list[Path] = []

    async def stdio_fails(root: Path) -> None:
        started.append(root)
        raise RuntimeError("server exited")

    monkeypatch.setattr(desktop_main, "_selftest_mcp", stdio_fails)

    assert desktop_main._selftest() == 1
    err = capsys.readouterr().err
    assert len(started) == 1
    assert started[0].name.startswith("recall installer ")
    assert [line for line in err.splitlines() if line.startswith("selftest: ") and "cache" not in line] == [
        "selftest: the wizard Docker recipe is missing the bundled FastEmbed runtime versions",
        "selftest: frozen MCP stdio failed: RuntimeError: server exited",
    ]


def test_a_frozen_bundle_reports_a_working_mcp_stdio(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cites red_proofs.toml#selftest-frozen-success-not-printed."""
    desktop_main = _stub_engine(monkeypatch)
    from recall.wizard import stack

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(stack, "_FASTEMBED_RUNTIME_PACKAGES", ("fastembed",))
    monkeypatch.setattr(stack, "dockerfile_text", lambda: 'RUN pip install "fastembed==0.8.0"\n')

    async def stdio_works(root: Path) -> None:
        return None

    monkeypatch.setattr(desktop_main, "_selftest_mcp", stdio_works)

    assert desktop_main._selftest() == 0
    assert capsys.readouterr().out == (
        "selftest: frozen MCP stdio started from the client configuration; recall_stats passed\n"
        "selftest: ok\n"
    )


def test_a_model_cache_that_vanishes_is_a_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cites red_proofs.toml#selftest-vanished-cache-not-refused."""
    desktop_main = _stub_engine(monkeypatch)
    monkeypatch.setattr(desktop_main, "_model_cache_exists", lambda: True)

    assert desktop_main._selftest() == 1
    assert capsys.readouterr().err == (
        "selftest: the fastembed embedder would not resolve: RuntimeError: the default model "
        "cache is no longer available\n"
    )


def test_a_non_positive_dimension_is_a_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cites red_proofs.toml#selftest-empty-vector-accepted."""
    desktop_main = _stub_engine(monkeypatch, dimension=0, cache_root=tmp_path)

    assert desktop_main._selftest() == 1
    assert capsys.readouterr().err == (
        "selftest: the fastembed embedder resolved to a non-positive dimension 0\n"
    )
