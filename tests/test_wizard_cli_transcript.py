"""`recall wizard`'s refusals, prints and the order of its steps, pinned literally.

Invariant: `setup_wizard._cmd_wizard` refuses each ignored global flag, a `--headless` without a
config, a typed `--tenant` or `--table`, an insecure DSN in the config and a machine with install
blockers with the same messages; the interview prints the same save lines and hands the saved file
to the run; the state file is derived the same way; and a refusal, a value error and the report
end with the same message and exit code.

Failure mode caught: splitting `_cmd_wizard` into steps reorders a check, drops a branch's
message, or passes the run another state path. The tests in `tests/test_wizard_cca_hunt2_cli.py`
and `tests/test_desktop_installer.py` pin the save backup, the GUI and the published credentials,
but not these branches' literal text and order.

Nothing here builds, provisions or prompts: the config loader, the runner, the probe and the
interview are replaced.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall.cli_commands import wizard_cmd as setup_wizard
from recall.cli_commands.wizard_cmd import _cmd_wizard
from recall.store import DEFAULT_TABLE, DEFAULT_TENANT
from recall.wizard import headless, interactive, probe


def _args(**overrides: Any) -> argparse.Namespace:
    values: dict[str, Any] = {
        "gui": False,
        "config": None,
        "headless": False,
        "tenant": DEFAULT_TENANT,
        "table": DEFAULT_TABLE,
        "state": None,
        "no_state": False,
        "fresh": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _config(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "dsn": None,
        "migration_dsn": None,
        "fact_write_dsn": None,
        "data_root": Path("D"),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class _Report:
    def __init__(self, ok: bool) -> None:
        self.ok = ok

    def render(self) -> str:
        return f"REPORT ok={self.ok}"


def _run(monkeypatch: pytest.MonkeyPatch, events: list[str], *, config: SimpleNamespace,
         ok: bool = True, blockers: list[str] | None = None, error: Exception | None = None) -> None:
    def _load(path: str) -> SimpleNamespace:
        events.append(f"load:{path}")
        return config

    def _blockers(*, needs_docker: bool) -> list[str]:
        events.append(f"blockers:{needs_docker}")
        return list(blockers or [])

    def _headless(cfg, *, progress, state_path, fresh):
        events.append(f"run:{state_path}:{fresh}")
        if error is not None:
            raise error
        progress("STEP one")
        return _Report(ok)

    monkeypatch.setattr(headless, "load_config", _load)
    monkeypatch.setattr(probe, "install_blockers", _blockers)
    monkeypatch.setattr(headless, "run_headless", _headless)


def _exit(args: argparse.Namespace) -> str:
    with pytest.raises(SystemExit) as excinfo:
        _cmd_wizard(args)
    return str(excinfo.value.code)


def test_a_typed_global_flag_is_refused_first() -> None:
    """Pins the global flag refusal; red proof: red_proofs.toml#wizard-transcript-global-flag."""
    message = _exit(_args(dsn_given=True, gui=True, config="x.json"))
    assert message == (
        "`recall wizard` does not accept --serving-dsn: the embedder and the DSNs come from the "
        "config file, so --serving-dsn would be ignored rather than applied. Set it in the config "
        "instead."
    )


def test_headless_without_a_config_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pins the headless refusal; red proof: red_proofs.toml#wizard-transcript-headless-no-config."""
    monkeypatch.setattr(interactive, "stdin_prompter", lambda: pytest.fail("must not prompt"))
    message = _exit(_args(headless=True))
    assert message == (
        "`--headless` needs `--config <file>`: there is nothing to run unattended "
        "without one. Omit --headless to be asked the questions."
    )


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (KeyboardInterrupt(), "\ncancelled; nothing was installed"),
        (EOFError(), "\ncancelled; nothing was installed"),
        (interactive.InteractiveRefusal("no answer"), "no answer"),
    ],
    ids=["interrupt", "eof", "refusal"],
)
def test_an_interrupted_interview_installs_nothing(
    monkeypatch: pytest.MonkeyPatch, raised: BaseException, expected: str
) -> None:
    """Pins the interview's ends; red proof: red_proofs.toml#wizard-transcript-interview-cancelled."""

    def _ask(prompter: object, *, default_root: Path) -> dict[str, object]:
        raise raised

    monkeypatch.setattr(interactive, "stdin_prompter", lambda: object())
    monkeypatch.setattr(interactive, "ask_config", _ask)
    monkeypatch.setattr(headless, "load_config", lambda path: pytest.fail("must not load"))
    assert _exit(_args()) == expected


def test_the_interview_saves_then_runs_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pins the save transcript; red proof: red_proofs.toml#wizard-transcript-interview-runs."""
    events: list[str] = []
    data_root = tmp_path / "D"

    class _Prompter:
        def ask(self, question: str, *, default: str = "") -> str:
            events.append(f"ask:{question}")
            return default

    monkeypatch.setattr(interactive, "stdin_prompter", lambda: _Prompter())
    monkeypatch.setattr(
        interactive,
        "ask_config",
        lambda prompter, *, default_root: events.append("interview")
        or {"data_root": str(data_root)},
    )
    _run(monkeypatch, events, config=_config())
    args = _args()
    assert _exit(args) == "0"
    saved = data_root / "wizard.json"
    assert capsys.readouterr().out == (
        f"\nsaved {saved}\nrunning it now; re-run with:\n"
        f"  recall wizard --headless --config {saved}\n\n"
        "STEP one\nREPORT ok=True\n"
    )
    assert events == [
        "interview",
        "ask:\nWhere should this configuration be saved?",
        f"load:{saved}",
        "blockers:True",
        f"run:{saved.with_suffix('.state.json')}:False",
    ]
    assert (args.config, args.headless) == (str(saved), True)


def test_a_config_without_headless_is_refused() -> None:
    """Pins the unattended refusal; red proof: red_proofs.toml#wizard-transcript-needs-headless."""
    assert _exit(_args(config="w.json")) == (
        "`recall wizard --config <file>` runs unattended: it builds, calibrates and "
        "promotes. Say so with `--headless`, or run `recall wizard` with no arguments to "
        "be asked the questions instead."
    )


def test_a_typed_table_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pins the table refusal; red proof: red_proofs.toml#wizard-transcript-table."""
    monkeypatch.setattr(headless, "load_config", lambda path: pytest.fail("must not load"))
    assert _exit(_args(config="w.json", headless=True, table="probe")) == (
        "`recall wizard` does not accept --table: the tenants come from the corpus "
        "plan and the table from the migrator, so --table 'probe' would be ignored "
        "rather than applied. Remove it."
    )


def test_an_insecure_migration_dsn_is_refused_before_the_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins the DSN refusal; red proof: red_proofs.toml#wizard-transcript-insecure-dsn."""
    events: list[str] = []
    _run(monkeypatch, events, config=_config(dsn="ok", migration_dsn="bad", data_root=None))

    def _secure(value: str) -> None:
        events.append(f"secure:{value}")
        if value == "bad":
            raise PermissionError("plaintext")

    monkeypatch.setattr(setup_wizard, "require_secure_dsn", _secure)
    assert _exit(_args(config="w.json", headless=True)) == (
        "the wizard config's migration_dsn is refused: plaintext"
    )
    assert events == ["load:w.json", "secure:ok", "secure:bad"]


def test_install_blockers_are_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pins the blocker refusal; red proof: red_proofs.toml#wizard-transcript-blockers."""
    events: list[str] = []
    _run(monkeypatch, events, config=_config(dsn="ok", data_root=None), blockers=["a", "b"])
    monkeypatch.setattr(setup_wizard, "require_secure_dsn", lambda value: events.append("secure"))
    assert _exit(_args(config="w.json", headless=True)) == (
        "recall wizard cannot install on this machine yet:\n- a\n- b"
    )
    assert events == ["load:w.json", "secure", "blockers:False"]


@pytest.mark.parametrize(
    ("overrides", "state"),
    [
        ({"no_state": True, "state": "s.json"}, "None"),
        ({"state": "s.json"}, "s.json"),
        ({}, "w.state.json"),
    ],
    ids=["no_state", "state", "derived"],
)
def test_the_state_file_is_derived_from_the_flags(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    overrides: dict[str, Any], state: str,
) -> None:
    """Pins the state path and exit 1; red proof: red_proofs.toml#wizard-transcript-state-path."""
    events: list[str] = []
    _run(monkeypatch, events, config=_config(), ok=False)
    assert _exit(_args(config="w.json", headless=True, fresh=True, **overrides)) == "1"
    assert events[-1] == f"run:{state}:True"
    assert capsys.readouterr().out == "STEP one\nREPORT ok=False\n"


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (headless.PipelineRefusal("refused by plan"), "refused by plan"),
        (ValueError("bad value"), "the wizard cannot run with this config: bad value"),
    ],
    ids=["refusal", "value_error"],
)
def test_a_run_error_ends_with_its_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    error: Exception, expected: str,
) -> None:
    """Pins the run's error ends; red proof: red_proofs.toml#wizard-transcript-run-errors."""
    events: list[str] = []
    _run(monkeypatch, events, config=_config(), error=error)
    assert _exit(_args(config="w.json", headless=True)) == expected
    assert capsys.readouterr().out == ""
