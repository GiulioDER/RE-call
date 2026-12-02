"""The red proof runner mutates one row at a time, runs its nodes and restores the file.

Every test copies `tests/fixtures/red_proof_ledger/` into `tmp_path`, so the tracked fixture is
never mutated. The fixture's checks are named `check_*.py` under its own `pytest.ini`, so the main
suite never collects them. Every child run gets `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` through
`run_rows(env=...)`, because the fixture project uses no plugins and autoloading this machine's
installed ones costs about 15 s per child.

Proofs: red_proofs.toml#run-mutated-writes-the-original, red_proofs.toml#run-red-baseline-still-mutates,
red_proofs.toml#run-stale-row-is-inconclusive, red_proofs.toml#run-mutated-timeout-unreported,
red_proofs.toml#run-child-env-drops-the-caller-env, red_proofs.toml#run-caller-env-overrides-child-env,
red_proofs.toml#run-interrupt-leaves-the-child, red_proofs.toml#run-restore-digest-of-the-original,
red_proofs.toml#run-signal-skips-the-restore, red_proofs.toml#run-returning-handler-continues-the-row,
red_proofs.toml#run-db-row-needs-the-dsn, red_proofs.toml#run-sigterm-skips-the-restore,
red_proofs.toml#run-timeout-kills-only-the-direct-child, red_proofs.toml#run-restore-write-error-escapes,
red_proofs.toml#run-rows-silent-until-the-end, red_proofs.toml#run-baselines-silent-until-the-end.
The sigterm and timeout-kill rows run only on POSIX, where
their tests are not skipped; CI runs them on Linux.

Red proof left as prose, recorded 2026-11-29: `test_child_env_disables_bytecode` also failed at
`assert INCONCLUSIVE is KILLED` with `PYTHONDONTWRITEBYTECODE` dropped from `CHILD_ENV`, a module
constant outside any function, so that mutation is not a ledger row.

The sleeper that `test_a_timeout_kills_the_processes_the_test_started` relies on writes to
`/dev/null`: holding the runner's output pipe would make `communicate()` wait for it to exit, and a
surviving sleeper would never be seen alive.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.red_proof import run
from scripts.red_proof.classify import Status, baseline_green
from scripts.red_proof.rows import Row, load_ledger

FIXTURE = Path(__file__).parent / "fixtures" / "red_proof_ledger"
REPO = Path(__file__).resolve().parent.parent
CALC = "pkg/calc.py"
NO_PLUGINS = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}


def _copy(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    shutil.copytree(FIXTURE, root)
    return root


def _rows(root: Path) -> dict[str, Row]:
    return {row.id: row for row in load_ledger(root / "red_proofs.toml")}


def _pause_row(timeout_seconds: int) -> Row:
    return Row(
        id="times-out",
        label="pause grows to a minute",
        target=CALC,
        symbol="pause_seconds",
        find="return 0",
        replace="return 60",
        tests=("checks/check_calc.py::test_pauses_then_passes",),
        expect="assertion",
        db=False,
        timeout_seconds=timeout_seconds,
        recorded="2026-11-29",
    )


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_each_fixture_row_classifies_as_designed(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    before = (root / CALC).read_bytes()
    results = run.run_rows(list(_rows(root).values()), root, env=NO_PLUGINS)
    assert {r.row_id: r.status for r in results} == {
        "kills": Status.KILLED,
        "survives": Status.SURVIVED,
        "breaks-import": Status.INCONCLUSIVE,
        "fixture-error": Status.INCONCLUSIVE,
        "skips": Status.INCONCLUSIVE,
    }, [(r.row_id, r.reason) for r in results]
    assert [r.row_id for r in results] == list(_rows(root))
    assert (root / CALC).read_bytes() == before


def test_nested_pytest_project_keeps_repository_relative_node_ids(tmp_path: Path) -> None:
    """See red_proofs.toml#run-pytest-keeps-repository-relative-node-ids."""
    project = tmp_path / "standalone"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\njunit_suite_name = 'standalone'\n", encoding="utf-8"
    )
    (project / "test_nested.py").write_text(
        "def test_config(pytestconfig):\n"
        "    assert pytestconfig.getini('junit_suite_name') == 'standalone'\n",
        encoding="utf-8",
    )
    nodes = ("standalone/test_nested.py::test_config",)
    xml, output, timed_out = run.run_nodes(tmp_path, nodes, 60, env=NO_PLUGINS)
    assert xml and not timed_out, output
    passed, reason = baseline_green(xml, nodes)
    assert passed, reason


def test_a_red_baseline_mutates_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _copy(tmp_path)
    check = root / "checks" / "check_calc.py"
    check.write_bytes(check.read_bytes().replace(b"add(2, 3) == 5", b"add(2, 3) == 6"))
    before = (root / CALC).read_bytes()
    calls: list[Path] = []
    real = run.mutated

    def spy(path: Path, find: bytes, replace_with: bytes) -> AbstractContextManager[None]:
        calls.append(path)
        return real(path, find, replace_with)

    monkeypatch.setattr(run, "mutated", spy)
    [result] = run.run_rows([_rows(root)["kills"]], root, env=NO_PLUGINS)
    assert result.status is Status.INCONCLUSIVE
    assert "baseline" in result.reason
    assert calls == []
    assert (root / CALC).read_bytes() == before


def test_an_invalid_row_is_stale_and_mutates_nothing(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    row = replace(_rows(root)["kills"], find="return a * b")
    before = (root / CALC).read_bytes()
    [result] = run.run_rows([row], root, env=NO_PLUGINS)
    assert result.status is Status.STALE
    assert "anchor found 0 times" in result.reason
    assert (root / CALC).read_bytes() == before


def test_timeout_restores_the_file(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    original = _digest(root / CALC)
    [result] = run.run_rows([_pause_row(timeout_seconds=15)], root, env=NO_PLUGINS)
    assert result.status is Status.INCONCLUSIVE, result.reason
    assert result.reason.startswith("mutated run timed out"), result.reason
    assert _digest(root / CALC) == original


def test_child_env_disables_bytecode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    root = _copy(tmp_path)
    row = replace(_rows(root)["kills"], tests=("checks/check_calc.py::test_child_env_then_adds",))
    env = {**NO_PLUGINS, "RED_PROOF_EXTRA": "seen", "PYTHONUTF8": "0"}
    [result] = run.run_rows([row], root, env=env)
    assert result.status is Status.KILLED, result.reason
    assert list(root.rglob("__pycache__")) == []


def test_an_interrupt_during_a_child_run_kills_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _copy(tmp_path)
    killed: list[int] = []
    real_kill = run._kill_child

    def interrupted(self: subprocess.Popen[str], *args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    def spy(proc: subprocess.Popen[str]) -> None:
        killed.append(proc.pid)
        real_kill(proc)

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    monkeypatch.setattr(run, "_kill_child", spy)
    with pytest.raises(KeyboardInterrupt):
        run.run_nodes(root, ("checks/check_calc.py::test_adds",), 60, env=NO_PLUGINS)
    assert len(killed) == 1


def test_mutated_applies_once_and_restores(tmp_path: Path) -> None:
    target = tmp_path / "m.py"
    target.write_bytes(b"x = 1\n")
    with run.mutated(target, b"x = 1", b"x = 2"):
        assert target.read_bytes() == b"x = 2\n"
    assert target.read_bytes() == b"x = 1\n"


def test_mutated_raises_when_the_restored_digest_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "m.py"
    target.write_bytes(b"x = 1\n")
    real_write = run._write

    def lossy_write(path: Path, data: bytes) -> None:
        real_write(path, data + b"#" if data == b"x = 1\n" else data)

    monkeypatch.setattr(run, "_write", lossy_write)
    with pytest.raises(run.RestoreError):
        with run.mutated(target, b"x = 1", b"x = 2"):
            pass


def test_a_restore_write_that_fails_is_a_restore_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "m.py"
    target.write_bytes(b"x = 1\n")
    real_write = run._write

    def failing_restore(path: Path, data: bytes) -> None:
        if data == b"x = 1\n":
            raise OSError("the file is locked by another process")
        real_write(path, data)

    monkeypatch.setattr(run, "_write", failing_restore)
    handler = signal.getsignal(signal.SIGINT)
    caught: BaseException | None = None
    try:
        with run.mutated(target, b"x = 1", b"x = 2"):
            pass
    except (OSError, run.RestoreError) as error:
        caught = error
    assert isinstance(caught, run.RestoreError), repr(caught)
    assert signal.getsignal(signal.SIGINT) is handler


def test_each_baseline_and_row_is_reported_as_it_finishes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _copy(tmp_path)
    run.run_rows([_rows(root)["kills"]], root, env=NO_PLUGINS)
    err = capsys.readouterr().err.splitlines()
    assert "baseline green: checks/check_calc.py::test_adds" in err
    assert [line for line in err if line.startswith("killed kills (")], err


def test_a_previous_handler_that_returns_still_aborts_the_row(tmp_path: Path) -> None:
    target = tmp_path / "m.py"
    target.write_bytes(b"x = 1\n")
    called: list[int] = []
    body_finished: list[bool] = []

    def previous(signum: int, frame: object) -> None:
        called.append(signum)

    saved = signal.signal(signal.SIGINT, previous)
    try:
        with pytest.raises(run.Interrupted):
            with run.mutated(target, b"x = 1", b"x = 2"):
                signal.raise_signal(signal.SIGINT)
                body_finished.append(True)
    finally:
        signal.signal(signal.SIGINT, saved)
    assert called == [signal.SIGINT]
    assert body_finished == []
    assert target.read_bytes() == b"x = 1\n"


def test_sigint_inside_mutated_restores_before_the_previous_handler_runs(tmp_path: Path) -> None:
    target = tmp_path / "m.py"
    target.write_bytes(b"x = 1\n")
    seen: list[bytes] = []

    class Interrupted(Exception):
        pass

    def previous(signum: int, frame: object) -> None:
        seen.append(target.read_bytes())
        raise Interrupted

    saved = signal.signal(signal.SIGINT, previous)
    try:
        with pytest.raises(Interrupted):
            with run.mutated(target, b"x = 1", b"x = 2"):
                signal.raise_signal(signal.SIGINT)
        assert seen == [b"x = 1\n"]
        assert signal.getsignal(signal.SIGINT) is previous
    finally:
        signal.signal(signal.SIGINT, saved)
    assert target.read_bytes() == b"x = 1\n"


@pytest.mark.skipif(
    sys.platform == "win32", reason="SIGTERM cannot be delivered to a child process on Windows"
)
def test_sigterm_mid_row_restores_the_file(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    calc = root / CALC
    original = calc.read_bytes()
    program = textwrap.dedent(
        f"""
        import sys
        from pathlib import Path
        sys.path.insert(0, {str(REPO)!r})
        from scripts.red_proof.run import run_rows
        from scripts.red_proof.rows import Row
        row = Row(id="times-out", label="pause", target={CALC!r}, symbol="pause_seconds",
                  find="return 0", replace="return 5",
                  tests=("checks/check_calc.py::test_pauses_then_passes",),
                  expect="assertion", db=False, timeout_seconds=60, recorded="2026-11-29")
        run_rows([row], Path({str(root)!r}))
        """
    )
    child = subprocess.Popen([sys.executable, "-c", program], start_new_session=True)
    try:
        deadline = time.monotonic() + 60
        while b"return 5" not in calc.read_bytes():
            assert child.poll() is None, "the runner exited before mutating"
            assert time.monotonic() < deadline, "the mutation never appeared on disk"
            time.sleep(0.02)
        child.send_signal(signal.SIGTERM)
        child.wait(timeout=30)
    finally:
        if child.poll() is None:
            child.kill()
        if sys.platform != "win32":
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    assert calc.read_bytes() == original


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows kills only the direct child; a process it started keeps running",
)
def test_a_timeout_kills_the_processes_the_test_started(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    pid_file = tmp_path / "sleeper.pid"
    row = replace(
        _pause_row(timeout_seconds=10),
        tests=("checks/check_calc.py::test_spawns_a_sleeper_when_paused",),
    )
    env = {**NO_PLUGINS, "RED_PROOF_PID_FILE": str(pid_file)}
    [result] = run.run_rows([row], root, env=env)
    assert result.reason.startswith("mutated run timed out"), result.reason
    pid = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 10
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    survived = _alive(pid)
    if survived:
        os.kill(pid, signal.SIGKILL)
    assert not survived, f"the sleeper {pid} the test started is still running after the timeout"


def test_a_db_row_without_a_dsn_is_inconclusive_and_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RECALL_TEST_DSN", raising=False)
    root = _copy(tmp_path)
    rows = _rows(root)
    db_row = replace(rows["kills"], id="kills-with-db", db=True)
    calls: list[tuple[str, ...]] = []
    real_run_nodes = run.run_nodes

    def spy(
        root: Path, nodes: tuple[str, ...], timeout: int, *, env: Mapping[str, str] | None = None
    ) -> tuple[str | None, str, bool]:
        calls.append(nodes)
        return real_run_nodes(root, nodes, timeout, env=env)

    monkeypatch.setattr(run, "run_nodes", spy)
    results = run.run_rows([db_row, rows["kills"]], root, env=NO_PLUGINS)
    assert [(r.row_id, r.status, r.reason) for r in results] == [
        ("kills-with-db", Status.INCONCLUSIVE, "needs RECALL_TEST_DSN"),
        ("kills", Status.KILLED, "every node failed with assertion"),
    ]
    assert len(calls) == 2
    with_dsn = {**NO_PLUGINS, "RECALL_TEST_DSN": "postgresql://unused"}
    [result] = run.run_rows([db_row], root, env=with_dsn)
    assert result.status is Status.KILLED, result.reason
