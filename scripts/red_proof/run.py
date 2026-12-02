"""Mutate a target, run the row's test nodes with JUnit XML, and restore the file byte for byte.

A row's nodes first run on unmodified code (one baseline per distinct node set). Only a green
baseline lets the row's mutation be applied. The file is restored in `finally` and from SIGINT and
SIGTERM handlers, then its SHA-256 is compared with the original; a mismatch, or a restore write
that fails, raises `RestoreError`, which `run_rows` lets propagate so no further row runs. Each
baseline and each mutated row prints one line to stderr as it finishes, so a run killed by a job
timeout still shows how far it got. A signal whose previous handler returns
raises `Interrupted`, so the row gets no verdict. On a timeout or a signal the pytest child is
killed: on POSIX its whole process group, so processes a test started go too; on Windows only the
direct child, which leaves any process it started running. Standard library only.
"""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

from scripts.red_proof.classify import Status, baseline_green, classify
from scripts.red_proof.rows import Row, validate

OUTPUT_TAIL_CHARS = 4000
CHILD_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
_SIGNALS = (signal.SIGINT, signal.SIGTERM)


class RestoreError(Exception):
    """A restore that did not reproduce the original bytes; `results` holds the rows run before it."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.results: list[RowResult] = []


class Interrupted(Exception):
    pass


_child: subprocess.Popen[str] | None = None


def _kill_child(proc: subprocess.Popen[str]) -> None:
    if sys.platform == "win32":
        proc.kill()
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # the whole group has already exited


@dataclass
class RowResult:
    row_id: str
    status: Status
    reason: str
    seconds: float
    output_tail: str


def _write(path: Path, data: bytes) -> None:
    path.write_bytes(data)


@contextmanager
def mutated(path: Path, find: bytes, replace: bytes) -> Iterator[None]:
    original = path.read_bytes()
    count = original.count(find)
    if count != 1:
        raise ValueError(f"{path}: anchor found {count} times, expected exactly once")
    digest = hashlib.sha256(original).hexdigest()
    previous: dict[int, Any] = {}

    def restore_handlers() -> None:
        for signum, handler in previous.items():
            signal.signal(signum, handler)

    def on_signal(signum: int, frame: FrameType | None) -> None:
        _write(path, original)
        restore_handlers()
        if _child is not None:
            _kill_child(_child)
        handler = previous[signum]
        if callable(handler):
            handler(signum, frame)
            raise Interrupted(f"signal {signum} arrived while {path} was mutated")
        signal.raise_signal(signum)

    for signum in _SIGNALS:
        handler = signal.getsignal(signum)
        if handler == signal.SIG_IGN:
            continue
        previous[signum] = signal.SIG_DFL if handler is None else handler
        signal.signal(signum, on_signal)
    try:
        _write(path, original.replace(find, replace, 1))
        yield
    finally:
        try:
            _write(path, original)
        except OSError as error:
            raise RestoreError(f"{path} could not be restored: {error}") from error
        finally:
            restore_handlers()
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RestoreError(f"{path} does not match its original SHA-256 after restore")


def run_nodes(
    root: Path, nodes: tuple[str, ...], timeout: int, *, env: Mapping[str, str] | None = None
) -> tuple[str | None, str, bool]:
    """Run pytest on `nodes` from `root`. Returns (JUnit text or None, combined output, timed out).

    JUnit paths are relative to `root`. The child sees `os.environ`, then `env`, then `CHILD_ENV`.
    """
    child_env = {**os.environ, **(env or {}), **CHILD_ENV}
    with tempfile.TemporaryDirectory(prefix="red-proof-") as scratch:
        junit = Path(scratch) / "junit.xml"
        command = [
            sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
            f"--rootdir={root.resolve()}", f"--junitxml={junit}", *nodes,
        ]
        global _child
        with subprocess.Popen(
            command, cwd=root, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", start_new_session=sys.platform != "win32",
        ) as proc:
            _child = proc
            try:
                stdout, _ = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_child(proc)
                stdout, _ = proc.communicate()
                return None, stdout, True
            except BaseException:
                _kill_child(proc)
                raise
            finally:
                _child = None
        text = junit.read_text(encoding="utf-8") if junit.is_file() else ""
        return text or None, stdout, False


def _tail(output: str) -> str:
    return output[-OUTPUT_TAIL_CHARS:]


def _baseline(
    root: Path, nodes: tuple[str, ...], timeout: int, env: Mapping[str, str] | None
) -> tuple[bool, str, str]:
    junit, output, timed_out = run_nodes(root, nodes, timeout, env=env)
    if timed_out:
        return False, f"baseline timed out after {timeout} s", output
    if junit is None:
        return False, "baseline wrote no JUnit XML", output
    green, why = baseline_green(junit, nodes)
    return green, why if green else f"baseline not green: {why}", output


def _mutation_verdict(
    row: Row, root: Path, env: Mapping[str, str] | None
) -> tuple[Status, str, str]:
    with mutated(root / row.target, row.find.encode("utf-8"), row.replace.encode("utf-8")):
        junit, output, timed_out = run_nodes(root, row.tests, row.timeout_seconds, env=env)
    if timed_out:
        return Status.INCONCLUSIVE, f"mutated run timed out after {row.timeout_seconds} s", output
    if junit is None:
        return Status.INCONCLUSIVE, "mutated run wrote no JUnit XML", output
    status, reason = classify(junit, row.tests, row.expect)
    return status, reason, output


def run_rows(
    rows: list[Row], root: Path, *, env: Mapping[str, str] | None = None
) -> list[RowResult]:
    problems = validate(rows, root)
    stale = {
        row.id: "; ".join(p for p in problems if p.startswith(f"{row.id}: "))
        for row in rows
        if any(p.startswith(f"{row.id}: ") for p in problems)
    }
    has_dsn = bool({**os.environ, **(env or {})}.get("RECALL_TEST_DSN"))
    needs_dsn = {row.id for row in rows if row.db and not has_dsn}
    timeouts: dict[tuple[str, ...], int] = {}
    for row in rows:
        if row.id not in stale and row.id not in needs_dsn:
            timeouts[row.tests] = max(timeouts.get(row.tests, 0), row.timeout_seconds)
    baselines: dict[tuple[str, ...], tuple[bool, str, str]] = {}
    for nodes, timeout in timeouts.items():
        baselines[nodes] = _baseline(root, nodes, timeout, env)
        verdict = "green" if baselines[nodes][0] else "not green"
        print(f"baseline {verdict}: {' '.join(nodes)}", file=sys.stderr, flush=True)

    results: list[RowResult] = []
    for row in rows:
        started = time.monotonic()
        if row.id in stale:
            results.append(RowResult(row.id, Status.STALE, stale[row.id], 0.0, ""))
            continue
        if row.id in needs_dsn:
            results.append(RowResult(row.id, Status.INCONCLUSIVE, "needs RECALL_TEST_DSN", 0.0, ""))
            continue
        green, why, output = baselines[row.tests]
        if not green:
            results.append(RowResult(row.id, Status.INCONCLUSIVE, why, 0.0, _tail(output)))
            continue
        try:
            status, reason, output = _mutation_verdict(row, root, env)
        except RestoreError as error:
            error.results = results
            raise
        results.append(RowResult(row.id, status, reason, time.monotonic() - started, _tail(output)))
        print(f"{status.value} {row.id} ({results[-1].seconds:.1f} s)", file=sys.stderr, flush=True)
    return results
