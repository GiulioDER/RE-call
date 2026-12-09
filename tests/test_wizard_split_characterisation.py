"""Characterisation of the wizard branches no other test reached, pinned before the long functions split.

`load_config`, `run_corpus`, `plan_uninstall`, `execute` and `install_client_extras` were split into
named steps with no change in behaviour. These tests were written against the unsplit functions and
assert the literal values observed there: the refusal texts and keys, the generation reclaim calls,
the uninstall plan and report item by item, and the client report lines.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall.wizard.stack import COMPOSE_NAME, DOCKERFILE_NAME, GENERATED_DOCKERFILE_HEADER

# ------------------------------------------------------------------------------------------------
# load_config
# ------------------------------------------------------------------------------------------------


def _config(tmp_path: Path, **overrides: Any) -> Path:
    values: dict[str, Any] = {
        "embedder": "hashing",
        "corpus_version": "2026-01-01",
        "docs_root": str(tmp_path / "docs"),
        "code_root": str(tmp_path / "code"),
        "memory_root": str(tmp_path / "memory"),
        "dsn": "postgresql://user@localhost/db",
    }
    values.update(overrides)
    path = tmp_path / "wizard.json"
    path.write_text(json.dumps({k: v for k, v in values.items() if v is not ...}), encoding="utf-8")
    return path


def _refusal(path: Path) -> Exception | None:
    """The refusal `load_config` raised for `path`, or None when it loaded."""
    from recall.wizard.headless_config import ConfigRefusal, load_config

    try:
        load_config(path)
    except ConfigRefusal as exc:
        return exc
    return None


def test_a_single_backslash_path_is_refused_with_the_windows_hint(tmp_path: Path) -> None:
    """Cites red_proofs.toml#wizard-config-escape-hint-dropped."""
    from recall.wizard.headless_config import ConfigRefusal

    path = tmp_path / "wizard.json"
    path.write_text('{"docs_root": "C:\\corpus"}', encoding="utf-8")
    refusal = _refusal(path)
    message = str(refusal)
    assert message.startswith(f"cannot read the wizard config {path}: Invalid \\escape"), message
    assert message.endswith(
        ". On Windows write paths with doubled backslashes (C:\\\\corpus\\\\docs) or with "
        "forward slashes (C:/corpus/docs)."
    ), message
    assert isinstance(refusal, ConfigRefusal) and refusal.keys == ()


def test_a_non_string_optional_value_is_refused_by_its_key(tmp_path: Path) -> None:
    """Cites red_proofs.toml#wizard-config-optional-type-unchecked."""
    from recall.wizard.headless_config import ConfigRefusal

    refusal = _refusal(_config(tmp_path, serving_role=7))
    assert str(refusal) == "serving_role must be a string or absent, not int"
    assert isinstance(refusal, ConfigRefusal) and refusal.keys == ("serving_role",)


def test_a_migration_dsn_beside_a_data_root_is_refused(tmp_path: Path) -> None:
    """Cites red_proofs.toml#wizard-config-migration-dsn-with-data-root."""
    from recall.wizard.headless_config import ConfigRefusal

    refusal = _refusal(
        _config(
            tmp_path, dsn=..., data_root=str(tmp_path / "data"),
            migration_dsn="postgresql://owner@localhost/db",
        )
    )
    assert str(refusal) == (
        "migration_dsn cannot be set alongside data_root: the wizard provisions the database "
        "and owns both credentials, so a DDL address supplied here would be ignored."
    )
    assert isinstance(refusal, ConfigRefusal) and refusal.keys == ("migration_dsn", "data_root")


# ------------------------------------------------------------------------------------------------
# run_corpus
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("version", ["desktop-2026-01-01", "  desktop-x"], ids=["plain", "padded"])
def test_a_reserved_corpus_version_is_refused_before_anything_is_created(
    tmp_path: Path, version: str
) -> None:
    """Cites red_proofs.toml#wizard-pipeline-reserved-prefix-admitted."""
    from recall.wizard.corpora import docs_corpus
    from recall.wizard.pipeline import PipelineRefusal, run_corpus
    from tests.test_wizard_pipeline import (
        _corpus,
        _FakeCalibrations,
        _FakeEmbedder,
        _FakeManager,
        _Recorder,
    )

    recorder = _Recorder()
    refused = None
    try:
        run_corpus(
            docs_corpus(_corpus(tmp_path, files=45)),
            manager=_FakeManager(recorder),
            calibrations=_FakeCalibrations(recorder),
            embedder=_FakeEmbedder(),
            corpus_version=version,
        )
    except PipelineRefusal as exc:
        refused = str(exc)
    assert refused == (
        "corpus_version must not begin with 'desktop-': that prefix is reserved for uploads made "
        "through the desktop app, which reclaims its own superseded builds by matching on it. Use "
        "an ISO date, which is the convention."
    )
    assert recorder.calls == []


def _failing_run(tmp_path: Path, manager_type: type, calibrate_error: Exception) -> tuple[Any, BaseException]:
    from recall.wizard.corpora import docs_corpus
    from recall.wizard.pipeline import run_corpus
    from tests.test_wizard_pipeline import _corpus, _FakeCalibrations, _FakeEmbedder, _Recorder

    recorder = _Recorder()
    manager = manager_type(recorder)

    class _Calibrations(_FakeCalibrations):
        def calibrate(self, generation_id: str, queries: Any, embedder: Any) -> Any:
            self._recorder.note("calibrate")
            raise calibrate_error

    try:
        run_corpus(
            docs_corpus(_corpus(tmp_path, files=45)),
            manager=manager,
            calibrations=_Calibrations(recorder),
            embedder=_FakeEmbedder(),
            corpus_version="2026-01-01",
        )
    except BaseException as exc:  # noqa: BLE001 (the test inspects whichever exception escaped)
        return manager, exc
    raise AssertionError("run_corpus returned although calibrate raised")


def test_a_generation_the_manager_can_fail_is_not_also_abandoned(tmp_path: Path) -> None:
    """Cites red_proofs.toml#wizard-pipeline-fail-then-abandons."""
    from tests.test_wizard_pipeline import _FakeManager

    class _StillBuilding(_FakeManager):
        def validate(self, generation_id: str) -> Any:
            self._recorder.note("validate")
            return SimpleNamespace(generation_id=generation_id, sources=1, chunks=40)

    manager, escaped = _failing_run(tmp_path, _StillBuilding, RuntimeError("boom"))
    assert str(escaped) == "boom"
    assert manager._recorder.calls == ["create", "build", "validate", "calibrate", "fail"]
    assert manager.failed == ["wizard pipeline failed at validate/calibrate: boom"]
    assert manager.abandoned == []


def test_a_fail_that_errors_otherwise_skips_the_abandon(tmp_path: Path) -> None:
    """Cites red_proofs.toml#wizard-pipeline-fail-error-abandons."""
    from tests.test_wizard_pipeline import _FakeManager

    class _FailErrors(_FakeManager):
        def fail(self, generation_id: str, reason: str) -> None:
            self._recorder.note("fail")
            raise RuntimeError("database gone")

    manager, escaped = _failing_run(tmp_path, _FailErrors, RuntimeError("boom"))
    assert str(escaped) == "boom"
    assert manager._recorder.calls == ["create", "build", "validate", "calibrate", "fail"]


def test_an_abandon_that_errors_leaves_the_original_failure(tmp_path: Path) -> None:
    """Cites red_proofs.toml#wizard-pipeline-abandon-error-escapes."""
    from tests.test_wizard_pipeline import _FakeManager

    class _AbandonErrors(_FakeManager):
        def abandon(self, generation_id: str, reason: str) -> None:
            self._recorder.note("abandon")
            raise RuntimeError("database gone")

    manager, escaped = _failing_run(tmp_path, _AbandonErrors, RuntimeError("boom"))
    assert str(escaped) == "boom"
    assert manager._recorder.calls == ["create", "build", "validate", "calibrate", "fail", "abandon"]


# ------------------------------------------------------------------------------------------------
# plan_uninstall and execute
# ------------------------------------------------------------------------------------------------

PROJECT = "recall-acme-1234abcd"


def _stack(tmp_path: Path) -> Path:
    data_root = tmp_path / "recall"
    data_root.mkdir()
    (data_root / COMPOSE_NAME).write_text(
        json.dumps(
            {
                "name": PROJECT,
                "services": {
                    "db": {"image": "pgvector/pgvector:pg18"},
                    "recall-acme-docs": {
                        "image": "recall-wizard:0.16.0",
                        "build": {"dockerfile": "Dockerfile.recall-abc"},
                    },
                    "broken": "not a mapping",
                },
                "volumes": {"pgdata": None},
            }
        ),
        encoding="utf-8",
    )
    (data_root / DOCKERFILE_NAME).write_text(GENERATED_DOCKERFILE_HEADER + "\nFROM x\n", encoding="utf-8")
    (data_root / "Dockerfile.recall-abc").write_text(
        GENERATED_DOCKERFILE_HEADER + "\nFROM y\n", encoding="utf-8"
    )
    (data_root / "wizard.json").write_text(
        json.dumps({"project": "acme", "docs_root": str(data_root / "docs")}), encoding="utf-8"
    )
    return data_root


def _runner(volume: tuple[int, str] = (0, "")) -> Any:
    calls: list[list[str]] = []

    def run(command: Any) -> tuple[int, str]:
        calls.append(list(command))
        if "ps" in command:
            return 0, "recall-acme-1234abcd-db-1\n\n  recall-acme-1234abcd-docs-1  \n"
        if "volume" in command:
            return volume
        return 0, ""

    run.calls = calls  # type: ignore[attr-defined]  (a function attribute the fake docker records into)
    return run


def _rows(items: Any) -> list[tuple[str, str, str, bool]]:
    return [(item.kind, item.name, item.detail, item.removing) for item in items]


def test_the_plan_lists_every_kind_in_its_order(tmp_path: Path) -> None:
    """Cites red_proofs.toml#wizard-uninstall-plan-blank-container-name."""
    from recall.wizard.uninstall import plan_uninstall

    data_root = _stack(tmp_path)
    plan = plan_uninstall(
        data_root=data_root, purge_data=True, profile_path=tmp_path / "absent.json",
        runner=_runner(),
    )
    assert _rows(plan.items) == [
        ("container", "recall-acme-1234abcd-db-1", f"compose project {PROJECT}", True),
        ("container", "recall-acme-1234abcd-docs-1", f"compose project {PROJECT}", True),
        ("volume", f"{PROJECT}_pgdata", "the built indexes", True),
        ("file", str(data_root / COMPOSE_NAME), "written by the installer", True),
        ("file", str(data_root / DOCKERFILE_NAME), "written by the installer", True),
        ("file", str(data_root / "wizard.json"), "written by the installer", True),
        ("file", str(data_root / "Dockerfile.recall-abc"), "written by the installer", True),
        (
            "image", "recall-wizard:0.16.0",
            "built by the installer and shared by every install of this version; remove it with "
            "`docker image rm recall-wizard:0.16.0` once no install uses it",
            False,
        ),
        ("file", str(data_root / "docs"), "docs_root: your own content, never removed", False),
    ]
    assert plan.project_name == PROJECT and plan.purge_data is True


def test_an_unreadable_stack_file_refuses_the_plan(tmp_path: Path) -> None:
    """Cites red_proofs.toml#wizard-uninstall-unreadable-stack-planned."""
    from recall.wizard.uninstall import UninstallRefusal, plan_uninstall

    data_root = tmp_path / "recall"
    (data_root / COMPOSE_NAME).mkdir(parents=True)
    refused = None
    try:
        plan_uninstall(data_root=data_root, profile_path=tmp_path / "absent.json", runner=_runner())
    except UninstallRefusal as exc:
        refused = str(exc)
    assert refused is not None
    assert refused.startswith(f"cannot read the stack file at {data_root / COMPOSE_NAME}: "), refused


def test_a_volume_that_will_not_go_keeps_the_retry_files(tmp_path: Path) -> None:
    """Cites red_proofs.toml#wizard-uninstall-volume-failure-counted-removed."""
    from recall.wizard.uninstall import execute, plan_uninstall

    data_root = _stack(tmp_path)
    run = _runner(volume=(1, "Error: volume is in use"))
    plan = plan_uninstall(
        data_root=data_root, purge_data=True, profile_path=tmp_path / "absent.json", runner=run,
    )
    report = execute(plan, purge_data=True, runner=run)
    assert [(item.name, reason) for item, reason in report.failed] == [
        (f"{PROJECT}_pgdata", "Error: volume is in use")
    ]
    assert [item.name for item in report.removed] == [
        "recall-acme-1234abcd-db-1",
        "recall-acme-1234abcd-docs-1",
        str(data_root / DOCKERFILE_NAME),
        str(data_root / "Dockerfile.recall-abc"),
    ]
    assert _rows(report.kept) == [
        (
            "file", str(data_root / "wizard.json"),
            "kept so the uninstall can be retried: something above could not be removed", False,
        ),
        (
            "file", str(data_root / COMPOSE_NAME),
            "kept so the uninstall can be retried: something above could not be removed", False,
        ),
        *_rows(plan.keeping()),
    ]
    assert [command[:3] for command in run.calls] == [
        ["docker", "ps", "-a"],
        ["docker", "compose", "-f"],
        ["docker", "volume", "rm"],
    ]
    assert run.calls[1][-1] == "-v"


def test_a_file_that_cannot_be_unlinked_is_reported_and_stops_the_retry_files(tmp_path: Path) -> None:
    """Cites red_proofs.toml#wizard-uninstall-unlink-failure-counted-removed."""
    from recall.wizard.uninstall import execute, plan_uninstall

    data_root = _stack(tmp_path)
    run = _runner()
    plan = plan_uninstall(data_root=data_root, profile_path=tmp_path / "absent.json", runner=run)
    recipe = data_root / "Dockerfile.recall-abc"
    recipe.unlink()
    recipe.mkdir()
    (recipe / "inside").write_text("x", encoding="utf-8")
    report = execute(plan, runner=run)
    assert [item.name for item, _reason in report.failed] == [str(recipe)]
    assert [item.name for item in report.removed] == [
        "recall-acme-1234abcd-db-1",
        "recall-acme-1234abcd-docs-1",
        str(data_root / DOCKERFILE_NAME),
    ]
    assert [item.name for item in report.kept[:2]] == [
        str(data_root / "wizard.json"), str(data_root / COMPOSE_NAME),
    ]
    assert (data_root / COMPOSE_NAME).exists() and (data_root / "wizard.json").exists()


def test_a_snapshot_that_cannot_be_opened_closes_and_removes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#wizard-uninstall-snapshot-descriptor-leaked."""
    from recall.wizard import uninstall

    data_root = _stack(tmp_path)
    run = _runner()
    plan = uninstall.plan_uninstall(
        data_root=data_root, profile_path=tmp_path / "absent.json", runner=run
    )
    closed: list[int] = []
    real_close = os.close

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("fdopen refused")

    def close(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)

    monkeypatch.setattr(uninstall.os, "fdopen", refuse)
    monkeypatch.setattr(uninstall.os, "close", close)
    escaped = None
    try:
        uninstall.execute(plan, runner=run)
    except OSError as exc:
        escaped = str(exc)
    monkeypatch.undo()
    assert escaped == "fdopen refused"
    assert len(closed) == 1
    assert sorted(path.name for path in data_root.glob(".recall-uninstall-*")) == []
    assert [command[:3] for command in run.calls] == [["docker", "ps", "-a"]]


# ------------------------------------------------------------------------------------------------
# install_client_extras
# ------------------------------------------------------------------------------------------------


def _clients(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    claude_plugin: bool = False,
    codex_plugin: bool = False,
    registration: Any = None,
    codex_hooks_error: Exception | None = None,
) -> dict[str, list[Any]]:
    """Both clients present, every installer replaced by a recorder."""
    seen: dict[str, list[Any]] = {"write_hook_config": [], "install_hooks": [], "codex_hooks": []}
    claude_hooks = tmp_path / "claude-hook.json"
    codex_hooks = tmp_path / "codex-hook.json"
    monkeypatch.setattr("recall.claude_code.claude_code_detected", lambda: True)
    monkeypatch.setattr("recall.codex.codex_code_detected", lambda: True)
    monkeypatch.setattr("recall.claude_code.hook_config_path", lambda: claude_hooks)
    monkeypatch.setattr("recall.claude_code.settings_path", lambda: tmp_path / "settings.json")
    monkeypatch.setattr("recall.claude_code.claude_plugin_installed", lambda _root: claude_plugin)
    monkeypatch.setattr(
        "recall.claude_code._write_hook_config", lambda **kwargs: seen["write_hook_config"].append(kwargs)
    )
    monkeypatch.setattr(
        "recall.claude_code.install_hooks", lambda **kwargs: seen["install_hooks"].append(kwargs)
    )
    monkeypatch.setattr("recall.claude_code.plugin_skill_sources", lambda: {"re-call": tmp_path / "s"})
    monkeypatch.setattr("recall.claude_code.user_skill_dir", lambda: tmp_path / "claude-skills")
    monkeypatch.setattr(
        "recall.claude_code.install_user_skills", lambda wanted, root, print_fn: list(wanted)
    )
    monkeypatch.setattr("recall.codex.codex_hook_config_path", lambda: codex_hooks)
    monkeypatch.setattr("recall.codex.codex_plugin_installed", lambda: codex_plugin)
    monkeypatch.setattr("recall.codex.codex_skill_sources", lambda: {"re-call": tmp_path / "s"})
    monkeypatch.setattr("recall.codex.codex_user_skill_dir", lambda: tmp_path / "codex-skills")
    monkeypatch.setattr(
        "recall.codex.register_project_servers", lambda servers, project_root: registration
    )

    def codex_install(**kwargs: Any) -> Path:
        if codex_hooks_error is not None:
            raise codex_hooks_error
        seen["codex_hooks"].append(kwargs)
        return tmp_path / "codex-hooks.json"

    monkeypatch.setattr("recall.codex.install_codex_hooks", codex_install)
    return seen


def _block(dsn: str = "postgresql://u@localhost/db") -> Any:
    from recall.wizard.wiring import ServerBlock

    return ServerBlock(
        "acme-memory", "acme-memory",
        {"RECALL_DSN": dsn, "RECALL_TENANT": "acme-memory", "RECALL_TRUST": "strict"}, "memory",
    )


def test_client_extras_without_a_store_install_no_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#wizard-extras-codex-report-drops-kept."""
    from recall.codex import ProjectServerRegistration
    from recall.wizard.wiring import install_client_extras

    registration = ProjectServerRegistration(
        config_path=tmp_path / ".codex" / "config.toml",
        registered=("acme-memory",),
        conflicts=("acme-docs",),
        kept=("acme-code",),
        dropped=("planted",),
        backup=tmp_path / "config.toml.bak",
        gitignore=tmp_path / ".gitignore",
        trusted=False,
        others=("manual",),
    )
    _clients(monkeypatch, tmp_path, codex_plugin=True, registration=registration)
    lines = install_client_extras(
        (_block(),), project_root=tmp_path, hook_block=None, write_time=True,
    )
    assert lines == (
        ("claude code", "hooks not installed: no store for them to read"),
        ("claude code", f"skills re-call in {tmp_path / 'claude-skills'}"),
        (
            "codex",
            f"registered acme-memory for this project in {tmp_path / '.codex' / 'config.toml'}"
            "; left acme-docs alone, already defined there"
            "; kept acme-code, registered there by an earlier run"
            "; removed planted from RE-call's block: this machine has no record of writing them as "
            "they stand"
            f"; backed up the file as it was to {tmp_path / 'config.toml.bak'}"
            f"; added `.codex/config.toml*` to {tmp_path / '.gitignore'}: it holds this machine's "
            "store settings"
            "; Codex loads them once you trust this project (open it in Codex and accept)"
            ", which also enables manual, already defined there",
        ),
        ("codex", "hooks not installed: no store for them to read"),
        ("codex", "skills: the RE-call plugin's"),
    )


def test_client_extras_through_the_plugins_report_each_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#wizard-extras-plugin-hooks-installed-anyway."""
    from recall.codex import ProjectServerRegistration
    from recall.wizard.wiring import install_client_extras

    registration = ProjectServerRegistration(
        config_path=tmp_path / "config.toml", conflicts=("acme-memory",),
        skipped_reason="every server name is already taken",
    )
    seen = _clients(
        monkeypatch, tmp_path, claude_plugin=True, registration=registration,
        codex_hooks_error=RuntimeError("hooks.json is locked"),
    )
    lines = install_client_extras(
        (_block(),), project_root=tmp_path, hook_block=_block(), write_time=False,
        memory_root=tmp_path / "notes", interpreter="python3",
    )
    scope = f"write-time search off: it reads PostgreSQL only; bound to {tmp_path}"
    assert lines == (
        (
            "claude code",
            f"hooks: the RE-call plugin's, configured in {tmp_path / 'claude-hook.json'} ({scope})",
        ),
        ("claude code", "skills: the RE-call plugin's"),
        (
            "codex",
            "servers NOT registered: every server name is already taken (acme-memory already defined)",
        ),
        ("codex", "failed: hooks.json is locked"),
        ("codex", f"skills re-call in {tmp_path / 'codex-skills'}"),
    )
    assert seen["install_hooks"] == []
    assert seen["write_hook_config"] == [
        {
            "dsn": "postgresql://u@localhost/db",
            "tenant": "acme-memory",
            "embedder": "fastembed",
            "table": "chunks",
            "write_time": False,
            "write_time_connection_mode": "relay",
            "prompt_time": True,
            "project_root": tmp_path,
            "memory_root": tmp_path / "notes",
            "server_env": {"RECALL_DSN": "postgresql://u@localhost/db", "RECALL_TRUST": "strict"},
        }
    ]


def test_a_frozen_installer_installs_no_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#wizard-extras-frozen-installs-hooks."""
    from recall.codex import ProjectServerRegistration
    from recall.wizard.wiring import install_client_extras

    registration = ProjectServerRegistration(
        config_path=tmp_path / "config.toml", registered=("acme-memory",), trusted=True,
    )
    seen = _clients(monkeypatch, tmp_path, codex_plugin=True, registration=registration)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    lines = install_client_extras(
        (_block(),), project_root=tmp_path, hook_block=_block(), write_time=True,
    )
    frozen = "hooks not installed: this installer is a frozen executable, which cannot run the hook module"
    assert lines == (
        ("claude code", frozen),
        ("claude code", f"skills re-call in {tmp_path / 'claude-skills'}"),
        ("codex", f"registered acme-memory for this project in {tmp_path / 'config.toml'}"),
        ("codex", frozen),
        ("codex", "skills: the RE-call plugin's"),
    )
    assert seen == {"write_hook_config": [], "install_hooks": [], "codex_hooks": []}
