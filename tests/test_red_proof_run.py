"""The red proof runner mutates one row at a time, runs its nodes and restores the file.

Every test copies `tests/fixtures/red_proof_ledger/` into `tmp_path`, so the tracked fixture is
never mutated. The fixture's checks are named `check_*.py` under its own `pytest.ini`, so the main
suite never collects them. Every child run gets `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` through
`run_rows(env=...)`, because the fixture project uses no plugins and autoloading this machine's
installed ones costs about 15 s per child.

Red proof, recorded 2026-11-29: each test below failed in its assertion under one mutation of
`scripts.red_proof.run`, then passed restored.
`test_each_fixture_row_classifies_as_designed` and `test_mutated_applies_once_and_restores`: `mutated`
wrote `original` instead of the replaced bytes, so every row came back SURVIVED and the file read
`x = 1`. `test_a_red_baseline_mutates_nothing`: the `if not green` check in `run_rows` became
`if False`, `assert KILLED is INCONCLUSIVE`. `test_an_invalid_row_is_stale_and_mutates_nothing`: the
stale row was appended as INCONCLUSIVE, `assert INCONCLUSIVE is STALE`.
`test_timeout_restores_the_file`: the `timed_out` check in `_mutation_verdict` became `if False`, the
reason read `mutated run wrote no JUnit XML`. `test_child_env_disables_bytecode`: three mutations,
each failing at `assert INCONCLUSIVE is KILLED` because the fixture check went red on its baseline:
`PYTHONDONTWRITEBYTECODE` dropped from `CHILD_ENV`; `env` dropped from the merge in `run_nodes`
(`RED_PROOF_EXTRA` missing); `env` merged over `CHILD_ENV` (`PYTHONUTF8` read `0`).
`test_mutated_raises_when_the_restored_digest_differs`: `mutated` hashed `original` instead of the
restored file, `DID NOT RAISE RestoreError`.
`test_sigint_inside_mutated_restores_before_the_previous_handler_runs`: `on_signal` skipped its
restore, the previous handler saw `x = 2`. `test_sigterm_mid_row_restores_the_file` is skipped on
Windows and has no red proof from this machine.

Fix round 1, recorded 2026-11-29: `test_a_previous_handler_that_returns_still_aborts_the_row`
failed with `DID NOT RAISE Interrupted` when the `raise Interrupted` after a returning previous
handler in `mutated.on_signal` was replaced by `return`, then passed restored.
`test_a_timeout_kills_the_processes_the_test_started` is POSIX only and has no red proof from this
machine (Windows); its intended mutation is dropping `start_new_session` or the `os.killpg` call in
`_kill_child`. `test_an_interrupt_during_a_child_run_kills_the_child` failed at
`assert len(killed) == 1` (0 kills) with the `except BaseException` branch of `run_nodes` removed,
then passed restored.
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
from contextlib import AbstractContextManager
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.red_proof import run
from scripts.red_proof.classify import Status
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
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"the sleeper {pid} the test started is still running after the timeout")
