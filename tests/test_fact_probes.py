"""Probes: the operator's registry, the two kinds of measurement and the four fixed parsers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from recall.fact_events import canonical_json
from recall.fact_observations import output_digest
from recall.fact_probes import (
    PATTERN_CHILD,
    PATTERN_CHILD_FLAG,
    PROBE_OUTPUT_CAP,
    SIGNED_MAX_AGE_S,
    Probe,
    ProbeError,
    capture,
    load_registry,
    measure,
    parse,
    read_key,
    sign,
    verify_signed,
)

NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)


def registry(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "probes.toml"
    path.write_text(body, encoding="utf-8")
    return path


BASE = """
[[probe]]
id = "port"
tenant = "memory"
namespace = "ops"
subject = "billing service"
predicate = "port"
"""


def test_a_file_probe_is_captured_with_its_digests(tmp_path: Path) -> None:
    (tmp_path / "port.txt").write_text("listening on 5433\n", encoding="utf-8")
    path = registry(tmp_path, BASE + f"""kind = "file"
path = {json.dumps(str(tmp_path / "port.txt"))}
parser = "number"
pattern = "on (\\\\d+)"
ttl_seconds = 3600
""")
    probe = load_registry(path)["port"]
    observation = capture(probe, now=NOW, writer="stdio", session_id="s1")
    assert observation.value == 5433 and observation.provenance == "captured-server"
    assert observation.expires_at == NOW + timedelta(hours=1)
    assert observation.output_sha256 is not None and len(observation.output_sha256) == 64
    assert observation.probe_sha256 == probe.definition_sha256
    assert observation.method == "probe port (file, number)"


def test_a_command_probe_runs_its_argv_without_a_shell(tmp_path: Path) -> None:
    argv = [sys.executable, "-c", "print('{\"db\": {\"port\": 5432}}')"]
    path = registry(tmp_path, BASE + f"""kind = "command"
argv = {json.dumps(argv)}
parser = "json_pointer"
pointer = "/db/port"
""")
    observation = capture(load_registry(path)["port"], now=NOW, writer="stdio", session_id="s1")
    assert observation.value == 5432


def test_a_failing_or_oversized_command_records_nothing(tmp_path: Path) -> None:
    failing = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="port", kind="command",
                    parser="exact", argv=(sys.executable, "-c", "import sys; sys.exit(3)"))
    with pytest.raises(ProbeError, match="exited 3"):
        capture(failing, now=NOW, writer="w", session_id="s")
    big = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="port", kind="command",
                parser="exact", argv=(sys.executable, "-c", f"print('x' * {PROBE_OUTPUT_CAP + 1})"))
    with pytest.raises(ProbeError, match="exceeds"):
        capture(big, now=NOW, writer="w", session_id="s")


def command(*argv: str) -> Probe:
    return Probe(id="p", tenant="t", namespace="n", subject="s", predicate="port", kind="command",
                 parser="exact", argv=(sys.executable, *argv))


def test_an_oversized_command_is_stopped_at_the_cap(tmp_path: Path) -> None:
    """The writer is stopped early, so this process never holds more of its output than the cap.

    Red proof: red_proofs.toml#probe-output-read-whole
    """
    finished = tmp_path / "finished"
    writer = ("import pathlib, sys\n"
              f"for _ in range(64): sys.stdout.write('x' * {PROBE_OUTPUT_CAP})\n"
              "sys.stdout.flush()\n"
              "pathlib.Path(sys.argv[1]).touch()\n")
    with pytest.raises(ProbeError, match="exceeds"):
        measure(command("-c", writer, str(finished)))
    assert not finished.exists()


def test_a_command_may_write_exactly_the_cap() -> None:
    """red_proofs.toml#probe-output-cap-excludes-itself"""
    refused = ""
    try:
        output = measure(command("-c", f"print('x' * {PROBE_OUTPUT_CAP}, end='')"))
    except ProbeError as exc:
        refused = str(exc)
    assert refused == ""
    assert output == b"x" * PROBE_OUTPUT_CAP


def test_a_command_runs_in_a_directory_its_caller_does_not_choose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red proof: red_proofs.toml#probe-command-runs-in-the-callers-directory"""
    where = command("-c", "import os; print(os.getcwd())")
    measured = []
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        measured.append(measure(where))
    assert measured[0] == measured[1]


#: Connects to the test, so the test sees it die, and ends by itself after 20 seconds.
GRANDCHILD = ("import socket, sys\n"
              "peer = socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=20)\n"
              "print('up', flush=True)\n"
              "peer.recv(1)\n")


def measure_with_grandchild(wrapper: str) -> tuple[bytes | ProbeError, float, bool]:
    """Measure `wrapper`, which starts `GRANDCHILD`: the result, the seconds it took, and whether
    the grandchild was dead afterwards."""
    with socket.create_server(("127.0.0.1", 0)) as listener, ThreadPoolExecutor(1) as pool:
        listener.settimeout(30)
        accepted = pool.submit(listener.accept)
        argv = ("-c", wrapper, GRANDCHILD, str(listener.getsockname()[1]))
        result: bytes | ProbeError
        started = time.monotonic()
        try:
            result = measure(command(*argv))
        except ProbeError as exc:
            result = exc
        elapsed = time.monotonic() - started
        peer, _ = accepted.result()
        with peer:
            peer.settimeout(5)
            try:
                gone = peer.recv(1) == b""
            except ConnectionError:
                gone = True
            except TimeoutError:
                gone = False
    return result, elapsed, gone


def test_the_deadline_holds_while_a_grandchild_holds_the_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red proof: red_proofs.toml#probe-deadline-waits-for-the-pipe and
    red_proofs.toml#probe-kill-leaves-descendants
    """
    monkeypatch.setattr("recall.fact_probes.PROBE_TIMEOUT_S", 3)
    result, elapsed, gone = measure_with_grandchild(
        "import subprocess, sys\nsubprocess.run([sys.executable, '-c', *sys.argv[1:]])\n"
    )
    assert elapsed < 13
    assert isinstance(result, ProbeError) and "timed out" in str(result)
    assert gone


def test_a_successful_command_leaves_no_descendant() -> None:
    """Red proof: red_proofs.toml#probe-kill-leaves-descendants"""
    result, _, gone = measure_with_grandchild(
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', *sys.argv[1:]],"
        " stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)\n"
        "child.stdout.readline()\n"
        "print(5432, end='', flush=True)\n"
        "import os; os._exit(0)\n"
    )
    assert result == b"5432"
    assert gone


@pytest.mark.parametrize(
    ("parser", "pattern", "pointer", "output", "value"),
    [
        ("exact", "", "", b"  v2 \n", "v2"),
        ("regex", "version=(\\S+)", "", b"version=2.4.1 ok", "2.4.1"),
        ("number", "rate (\\S+)", "", b"rate 0.25", 0.25),
        ("json_pointer", "", "/a~1b/0", b'{"a/b": [7]}', 7),
    ],
)
def test_each_parser_reads_one_value(
    parser: str, pattern: str, pointer: str, output: bytes, value: object
) -> None:
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                  path="unused", parser=parser, pattern=pattern, pointer=pointer)
    assert parse(probe, output) == value


def file_refusal(path: Path) -> str:
    """Why a file probe of `path` is refused, or what it read."""
    try:
        return repr(measure(Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x",
                                  kind="file", path=str(path), parser="exact")))
    except ProbeError as exc:
        return str(exc)


def test_a_file_probe_that_stalls_is_refused_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As on a mount that stopped answering, which no signal can interrupt.

    Red proof: red_proofs.toml#probe-file-read-without-a-deadline
    """
    reading = tmp_path / "reading"
    reading.write_bytes(b"5432")
    answers = threading.Event()

    def stalled(*args: Any) -> Any:
        answers.wait(3)
        return open(*args)

    monkeypatch.setattr("recall.fact_probes.open", stalled, raising=False)
    monkeypatch.setattr("recall.fact_probes.PROBE_TIMEOUT_S", 0.2)
    refused = file_refusal(reading)
    answers.set()
    assert "could not be read in 0.2 s" in refused


@pytest.mark.parametrize("kind", [
    "directory",
    pytest.param("fifo", marks=pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mkfifo")),
])
def test_a_file_probe_reads_a_regular_file_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Opening a FIFO waits for a writer that may never come.

    Red proof: red_proofs.toml#probe-file-opens-a-fifo
    """
    monkeypatch.setattr("recall.fact_probes.PROBE_TIMEOUT_S", 1)
    reading = tmp_path / "reading"
    if sys.platform != "win32" and kind == "fifo":
        os.mkfifo(reading)
    else:
        reading.mkdir()
    assert "is not a regular file" in file_refusal(reading)


def read_output(
    tmp_path: Path, parser: str, pattern: str, output: bytes, encoding: str = "utf-8"
) -> tuple[object, str | None]:
    """What a probe captures from a file of `output` and its digest, or the refusal and None."""
    reading = tmp_path / "reading"
    reading.write_bytes(output)
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                  path=str(reading), parser=parser, pattern=pattern, pointer="/port", encoding=encoding)
    try:
        observation = capture(probe, now=NOW, writer="w", session_id="s")
    except ProbeError as exc:
        return str(exc), None
    return observation.value, observation.output_sha256


@pytest.mark.parametrize(
    ("parser", "pattern", "output", "value"),
    [
        ("exact", "", "v2", "v2"),
        ("regex", "(\\S+)", "v2", "v2"),
        ("number", "(\\S+)", "5432", 5432),
        ("json_pointer", "", '{"port": 5432}', 5432),
        ("exact", "", "\ufeffv2", "\ufeffv2"),
    ],
    ids=["exact", "regex", "number", "json_pointer", "second-mark"],
)
def test_one_leading_byte_order_mark_is_not_part_of_the_output(
    tmp_path: Path, parser: str, pattern: str, output: str, value: object
) -> None:
    """The digest stays that of the bytes the probe read, mark included.

    Red proof: red_proofs.toml#probe-output-bom-kept and
    red_proofs.toml#probe-output-digest-drops-bom
    """
    raw = output.encode("utf-8-sig")
    assert read_output(tmp_path, parser, pattern, raw) == (value, hashlib.sha256(raw).hexdigest())


#: U+2103, the degree Celsius sign: neither byte of it is NUL in UTF-16.
CELSIUS = "10\u2103"


@pytest.mark.parametrize(
    "output",
    [CELSIUS.encode("utf-16-le"), CELSIUS.encode("utf-16-be"), CELSIUS.encode("utf-32-le"),
     "5432\n".encode("utf-16-le").replace(b"\n", b"\r\n"), b"port\0" b"5432\0"],
    ids=["utf-16-le", "utf-16-be", "utf-32-le", "windows-text-stream", "nul-separated"],
)
@pytest.mark.parametrize("parser", ["number", "exact"])
def test_output_that_holds_a_nul_is_refused_by_default(tmp_path: Path, parser: str, output: bytes) -> None:
    """Every one is valid UTF-8, and `(\\d+)` read 1 from the ten degrees. The refusal names the
    setting, which the later refusal of a value that holds a NUL does not.

    Red proof: red_proofs.toml#probe-output-nul-read-by-default
    """
    refused, digest = read_output(tmp_path, parser, r"(\d+)", output)
    assert digest is None, f"captured {refused!r}"
    assert "set the probe's encoding" in str(refused)


@pytest.mark.parametrize("mark", ["", "\ufeff"], ids=["no-mark", "mark"])
@pytest.mark.parametrize(
    ("parser", "pattern", "value"), [("number", r"(\d+)", 10), ("exact", "", CELSIUS)], ids=["number", "exact"]
)
def test_a_utf_16_probe_reads_its_output_whole(
    tmp_path: Path, parser: str, pattern: str, value: object, mark: str
) -> None:
    """Red proof: red_proofs.toml#probe-output-utf16-setting-ignored and
    red_proofs.toml#probe-output-utf16-mark-kept
    """
    output = (mark + CELSIUS).encode("utf-16-le")
    assert read_output(tmp_path, parser, pattern, output, "utf-16-le")[0] == value


@pytest.mark.parametrize(
    ("output", "message"),
    [("10".encode("utf-32-le"), "holds a NUL"), (b"10\0", "is not utf-16-le")], ids=["utf-32", "odd-length"],
)
def test_a_utf_16_probe_refuses_other_output(tmp_path: Path, output: bytes, message: str) -> None:
    """Red proof: red_proofs.toml#probe-output-utf16-nul-read"""
    assert message in str(read_output(tmp_path, "number", r"(\d+)", output, "utf-16-le")[0])


@pytest.mark.parametrize(
    "output",
    [b"/usr/bin/db\0--port\0" b"5432\0", b"a\0b\0c\0d\0port\0" b"5432\0", b"\0port\0" b"5432"],
    ids=["command-line", "one-character-fields", "empty-first-field"],
)
def test_a_nul_separated_probe_reads_a_field(tmp_path: Path, output: bytes) -> None:
    """Red proof: red_proofs.toml#probe-output-nul-separated-refused"""
    assert read_output(tmp_path, "number", "port\0(\\d+)", output, "nul-separated")[0] == 5432


def test_the_default_encoding_leaves_a_probes_digest_as_it_was(tmp_path: Path) -> None:
    """The digest is that of the entry without the setting; another encoding changes it.

    Red proof: red_proofs.toml#probe-digest-holds-the-default-encoding
    """
    entry = BASE + 'kind = "file"\npath = "/x"\nparser = "exact"\n'
    plain, named, wide = (
        next(iter(load_registry(registry(tmp_path, entry + line)).values()))
        for line in ("", 'encoding = "utf-8"\n', 'encoding = "utf-16-le"\n')
    )
    before = {name: value for name, value in asdict(plain).items() if name != "encoding"}
    assert plain.definition_sha256 == output_digest(canonical_json(before).encode("utf-8"))
    assert named.definition_sha256 == plain.definition_sha256 != wide.definition_sha256


#: `(a+)+$` tries every split of the a's before it finds no match, far past the time limit on any
#: machine (measured 2026-12-18: 4 s for 24 a's, each further a about 1.8 times as long). Only the
#: pattern's own process matches it; one in the test's process is caught by `searches_here`.
BACKTRACKS = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                   path="unused", parser="regex", pattern="(a+)+$")
BACKTRACKS_OUTPUT = b"a" * 40 + b"b"


def searches_here(monkeypatch: pytest.MonkeyPatch, pattern: str) -> list[str]:
    """Each `re.search` this process makes with `pattern`. It answers None at once, so a match made
    here shows in the list, whatever the speed of the machine, instead of taking forever."""
    calls: list[str] = []
    search = re.search

    def recording(searched: Any, *args: Any, **kwargs: Any) -> Any:
        if searched == pattern:
            calls.append(searched)
            return None
        return search(searched, *args, **kwargs)

    monkeypatch.setattr(re, "search", recording)
    return calls


def test_a_pattern_that_backtracks_is_stopped_at_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#probe-pattern-matched-in-process"""
    monkeypatch.setattr("recall.fact_probes.PROBE_PATTERN_TIMEOUT_S", 1)
    searched = searches_here(monkeypatch, BACKTRACKS.pattern or "")
    refused = ""
    started = time.monotonic()
    try:
        parse(BACKTRACKS, BACKTRACKS_OUTPUT)
    except ProbeError as exc:
        refused = str(exc)
    assert time.monotonic() - started < 1 + 3
    assert searched == []
    assert refused == "probe 'p': the pattern took longer than 1 s"


def test_a_pattern_stopped_at_the_limit_leaves_no_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process that matches connects to the test first, so the test sees it die.

    It loops before the pattern child's code runs, so it never ends by itself and sets no CPU
    bound: only the kill at the limit can stop it. On POSIX an alarm ends it a minute later in
    any case.

    Red proof: red_proofs.toml#probe-pattern-child-left-running
    """
    monkeypatch.setattr("recall.fact_probes.PROBE_PATTERN_TIMEOUT_S", 2)
    with socket.create_server(("127.0.0.1", 0)) as listener, ThreadPoolExecutor(1) as pool:
        listener.settimeout(30)
        accepted = pool.submit(listener.accept)
        connect = ("import signal, socket\n"
                   "if hasattr(signal, 'alarm'):\n"
                   "    signal.alarm(60)\n"
                   f"peer = socket.create_connection(('127.0.0.1', {listener.getsockname()[1]}))\n"
                   "while True:\n"
                   "    pass\n")
        monkeypatch.setattr("recall.fact_probes.PATTERN_CHILD", connect + PATTERN_CHILD)
        with pytest.raises(ProbeError, match="took longer"):
            parse(BACKTRACKS, BACKTRACKS_OUTPUT)
        peer, _ = accepted.result()
        with peer:
            peer.settimeout(5)
            try:
                gone = peer.recv(1) == b""
            except ConnectionError:
                gone = True
            except TimeoutError:
                gone = False
    assert gone


@pytest.mark.parametrize(
    ("parser", "pattern", "output", "value"),
    [
        ("regex", "version=(\\S+)", "version=2.4.1 ok", "2.4.1"),
        ("regex", "(x)?y", "y", None),
        ("regex", "café (\\w+)", "café ünïcødé ✓", "ünïcødé"),
        ("regex", "\U0001f600 (\\d)", "\U0001f600\U0001f600 7", "7"),
        ("regex", "(?s)a(.*)b", "a\r\nline\nb\r\n", "\r\nline\n"),
        ("number", "(?m)^port (\\d+)\r?$", "x\r\nport 5432\r\nend", 5432),
        ("regex", "x(x+)", "x" * PROBE_OUTPUT_CAP, "x" * (PROBE_OUTPUT_CAP - 1)),
    ],
    ids=["found", "optional-group", "unicode", "astral", "line-ends", "number", "whole-cap"],
)
def test_a_pattern_reads_what_it_read_in_this_process(
    parser: str, pattern: str, output: str, value: object
) -> None:
    """red_proofs.toml#probe-pattern-child-reads-the-whole-match"""
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                  path="unused", parser=parser, pattern=pattern)
    assert parse(probe, output.encode()) == value


def test_a_frozen_program_runs_the_pattern_child() -> None:
    """A frozen RE-call program has no `-c`; its entry point runs the child under a flag.

    The child lowers its own CPU limit on POSIX, so the entry point runs in a process of its own,
    with the installer it would otherwise start replaced by one that exits 2.

    Red proof: red_proofs.toml#probe-pattern-flag-unknown-to-the-frozen-program
    """
    entry = (
        "import importlib.util, sys, types\n"
        "sys.modules['recall.desktop.main'] = types.SimpleNamespace(install_main=lambda argv: 2)\n"
        "spec = importlib.util.spec_from_file_location('entry_install', 'packaging/entry_install.py')\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "raise SystemExit(module.main())\n"
    )
    ran = subprocess.run(  # noqa: S603 (this interpreter, with the test's own script)
        [sys.executable, "-c", entry, PATTERN_CHILD_FLAG], cwd=Path(__file__).parents[1],
        input=json.dumps([5, "port (\\d+)", "port 5432"]).encode(), capture_output=True, timeout=60,
    )
    assert (ran.returncode, ran.stdout) == (0, b"5 9")


def test_a_frozen_server_runs_the_pattern_child_under_its_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#probe-pattern-frozen-server-passes-c"""
    commands: list[list[str]] = []

    def output(argv: list[str], timeout: float, data: bytes | None = None) -> bytes:
        commands.append(argv)
        return b"5 9"

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr("recall.fact_probes._command_output", output)
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                  path="unused", parser="regex", pattern="port (\\d+)")
    assert parse(probe, b"port 5432") == "5432"
    assert commands == [[sys.executable, PATTERN_CHILD_FLAG]]


def test_the_pattern_child_loads_no_other_recall_module() -> None:
    """The frozen program imports it to start the child, which must not load the server.

    red_proofs.toml#probe-pattern-child-imports-the-server
    """
    loaded = subprocess.run(
        [sys.executable, "-c", "import json, sys\nimport recall.fact_probe_pattern\n"
         "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] == 'recall')))"],
        cwd=Path(__file__).parents[1], capture_output=True, text=True, check=True,
    ).stdout
    assert json.loads(loaded) == ["recall", "recall.fact_probe_pattern"]


def test_a_pattern_child_dies_with_its_server() -> None:
    """A server killed while its pattern matches runs no `finally`; the match must end with it.

    The server and the pattern's child each connect to the test and send their process id.

    Red proof on POSIX: red_proofs.toml#probe-pattern-child-outlives-its-server-on-posix

    Red proof on Windows, which no ledger row holds (CI's red proof job runs on Linux):
    `_JOB_KILL_ON_CLOSE = 0` in recall/fact_probes.py fails `assert gone`.
    """
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(30)
        report = ("import os, socket\n"
                  f"peer = socket.create_connection(('127.0.0.1', {listener.getsockname()[1]}))\n"
                  "peer.sendall(b'%d\\n' % os.getpid())\n")
        server = report + (
            "from recall import fact_probes\n"
            "fact_probes.PROBE_PATTERN_TIMEOUT_S = 3\n"
            f"fact_probes.PATTERN_CHILD = {report!r} + fact_probes.PATTERN_CHILD\n"
            "fact_probes.parse(fact_probes.Probe(id='p', tenant='t', namespace='n', subject='s',"
            " predicate='x', kind='file', path='unused', parser='regex', pattern='(a+)+$'),"
            " b'a' * 32 + b'b')\n"
        )
        kill = getattr(signal, "SIGKILL", signal.SIGTERM)
        pids: list[int] = []
        launched = subprocess.Popen(  # noqa: S603 (this interpreter, with the test's own script)
            [sys.executable, "-c", server], cwd=Path(__file__).parents[1],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            server_peer, _ = listener.accept()
            child_peer, _ = listener.accept()
            with server_peer, child_peer:
                pids = [int(peer.makefile("rb").readline()) for peer in (server_peer, child_peer)]
                os.kill(pids[0], kill)
                child_peer.settimeout(15)
                try:
                    gone = child_peer.recv(1) == b""
                except ConnectionError:
                    gone = True
                except TimeoutError:
                    gone = False
        finally:
            launched.kill()
            launched.wait(10)
            for pid in pids:
                with contextlib.suppress(OSError):
                    os.kill(pid, kill)
    assert gone


def test_a_parser_that_reads_nothing_raises() -> None:
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                  path="unused", parser="regex", pattern="port (\\d+)")
    with pytest.raises(ProbeError, match="found nothing"):
        parse(probe, b"no number here")


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ('{"caf\\u00e9": "private", "cafe\\u0301": 2}', "mapping keys collide"),
        ('["private", NaN]', "non-finite"),
        ('"private\\u0000"', "NUL"),
        ('{"private": [{"\\u0000": 1}]}', "NUL"),
    ],
    ids=["twin-keys", "nan", "nul", "nested-nul-key"],
)
def test_a_local_capture_refuses_a_value_that_cannot_be_signed(
    tmp_path: Path, value: str, problem: str
) -> None:
    """`recall observe` signs what `capture` returns and reports its `ProbeError`, which names the
    problem and not the value.

    Red proof: red_proofs.toml#observation-probe-value-requires-canonical-data and
    red_proofs.toml#probe-value-nul-accepted
    """
    reading = tmp_path / "reading.json"
    reading.write_text(f'{{"x": {value}}}', encoding="utf-8")
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                  path=str(reading), parser="json_pointer", pointer="/x")
    with pytest.raises(ProbeError, match=problem) as refused:
        capture(probe, now=NOW, writer="w", session_id="s", provenance="captured-local")
    assert "private" not in str(refused.value)


@pytest.mark.parametrize("output", ["9" * 5000, "[" * 1_000_000], ids=["long-integer", "deep"])
def test_json_that_python_refuses_to_read_is_a_probe_error(output: str) -> None:
    """An integer past Python's digit limit and a list nested past its recursion limit are refused by
    name, as text that is not JSON is.

    Red proof: red_proofs.toml#probe-json-reader-errors-escape
    """
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x",
                  kind="file", path="unused", parser="json_pointer", pointer="/0")
    refused: Exception | None = None
    try:
        parse(probe, output.encode())
    except (ValueError, RecursionError) as exc:
        refused = exc
    assert isinstance(refused, ProbeError), type(refused)
    assert "not JSON" in str(refused)


def test_a_list_index_is_a_plain_decimal() -> None:
    """A pointer token that Python calls a digit but cannot read as a number names nothing.

    Red proof: red_proofs.toml#probe-pointer-index-superscript
    """
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x",
                  kind="file", path="unused", parser="json_pointer", pointer="/\u00b2")
    refused: Exception | None = None
    try:
        parse(probe, b"[1, 2, 3]")
    except ValueError as exc:
        refused = exc
    assert isinstance(refused, ProbeError), repr(refused)
    assert "names nothing" in str(refused)


def test_number_parser_preserves_decimal_precision() -> None:
    """red_proofs.toml#observation-number-parser-preserves-decimal-precision"""
    probe = Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x",
                  kind="file", path="unused", parser="number", pattern="value=(.+)")
    assert parse(probe, b"value=0.123456789012345678901") == "0.123456789012345678901"


def number_probe(path: str = "unused") -> Probe:
    return Probe(id="p", tenant="t", namespace="n", subject="s", predicate="x", kind="file",
                 path=path, parser="number", pattern="value=(.+)")


@pytest.mark.parametrize("output", ["1e4300", "1e200000"])
def test_a_number_of_more_digits_than_python_writes_is_refused(output: str) -> None:
    """`1e4300` is the smallest number of 4301 digits; `1e200000` takes seconds to convert.

    Red proof: red_proofs.toml#probe-number-magnitude-unbounded
    """
    refused = ""
    try:
        parse(number_probe(), f"value={output}".encode())
    except ProbeError as exc:
        refused = str(exc)
    assert "more than 4300 digits" in refused


@pytest.mark.parametrize(
    ("output", "value"),
    [
        ("9" * 4300, 10**4300 - 1),
        ("-1e4299", -(10**4299)),
        ("5e3", 5000),
        ("0e999999", 0),
        ("1e-200000", "1E-200000"),
    ],
    ids=["largest", "negative", "exponent", "zero", "tiny"],
)
def test_a_number_python_can_write_is_captured_exactly(
    tmp_path: Path, output: str, value: object
) -> None:
    """Red proof: red_proofs.toml#probe-number-bound-excludes-itself and
    red_proofs.toml#probe-number-bound-refuses-zero
    """
    reading = tmp_path / "reading.txt"
    reading.write_text(f"value={output}", encoding="utf-8")
    refused = ""
    try:
        captured = capture(number_probe(str(reading)), now=NOW, writer="w", session_id="s").value
    except ProbeError as exc:
        refused = str(exc)
    assert refused == ""
    assert captured == value


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ('kind = "file"\npath = "/x"\nparser = "exact"\nshell = "rm"\n', "unknown fields"),
        ('kind = "command"\nargv = []\nparser = "exact"\n', "needs argv"),
        ('kind = "command"\nargv = ["cat", "/x"]\nparser = "exact"\n', "absolute path"),
        ('kind = "file"\npath = "/x"\nparser = "regex"\npattern = "(a)(b)"\n', "exactly one capture group"),
        ('kind = "file"\npath = "/x"\nparser = "model"\n', "parser must be one of"),
        ('kind = "file"\npath = "/x"\nparser = "exact"\nttl_seconds = 0\n', "ttl_seconds"),
        pytest.param(
            'kind = "file"\npath = "/x"\nparser = "exact"\nttl_seconds = 999999999999\n', "ttl_seconds", id="ttl-too-large"
        ),
        pytest.param('kind = "file"\npath = "/x\\u0000"\nparser = "exact"\n', "NUL", id="nul"),
    ],
)
def test_a_malformed_registry_is_refused_whole(tmp_path: Path, extra: str, message: str) -> None:
    """Red proof: red_proofs.toml#probe-ttl-unbounded and red_proofs.toml#probe-registry-nul-accepted"""
    with pytest.raises(ProbeError, match=message):
        load_registry(registry(tmp_path, BASE + extra))


@pytest.mark.parametrize(
    ("encoding", "message"),
    [('"latin-1"', "encoding must be one of"), ('""', "encoding must be one of"), ("8", "encoding must be a string")],
    ids=["unknown", "empty", "number"],
)
def test_a_registry_with_an_unknown_encoding_is_refused_whole(tmp_path: Path, encoding: str, message: str) -> None:
    """Red proof: red_proofs.toml#probe-registry-unknown-encoding-accepted"""
    entry = BASE + f'kind = "file"\npath = "/x"\nparser = "exact"\nencoding = {encoding}\n'
    refused = ""
    try:
        load_registry(registry(tmp_path, entry))
    except ProbeError as exc:
        refused = str(exc)
    assert message in refused


def test_a_file_probe_needs_an_absolute_path(tmp_path: Path) -> None:
    """Red proof: red_proofs.toml#probe-file-path-relative"""
    refused = ""
    try:
        load_registry(registry(tmp_path, BASE + 'kind = "file"\npath = "port.txt"\nparser = "exact"\n'))
    except ProbeError as exc:
        refused = str(exc)
    assert "the file's absolute path" in refused


def test_a_set_valued_predicate_cannot_be_probed(tmp_path: Path) -> None:
    body = BASE.replace('predicate = "port"', 'predicate = "email"') + 'kind = "file"\npath = "/x"\nparser = "exact"\n'
    with pytest.raises(ProbeError, match="single-valued"):
        load_registry(registry(tmp_path, body))


def test_a_probe_registered_twice_is_refused(tmp_path: Path) -> None:
    entry = BASE + 'kind = "file"\npath = "/x"\nparser = "exact"\n'
    with pytest.raises(ProbeError, match="registered twice"):
        load_registry(registry(tmp_path, entry + entry))


COMMAND = 'kind = "command"\nargv = ["/bin/cat", "/x"]\n'
FILE = 'kind = "file"\npath = "/x"\n'


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (COMMAND + 'path = "/x"\nparser = "exact"\n', "kind 'command' does not use path"),
        (COMMAND + 'path = ""\nparser = "exact"\n', "kind 'command' does not use path"),
        (FILE + 'argv = ["/bin/cat", "/x"]\nparser = "exact"\n', "kind 'file' does not use argv"),
        (FILE + 'argv = []\nparser = "exact"\n', "kind 'file' does not use argv"),
        (FILE + 'parser = "exact"\npattern = "(a)"\n', "parser 'exact' does not use pattern"),
        (FILE + 'parser = "json_pointer"\npointer = "/a"\npattern = ""\n',
         "parser 'json_pointer' does not use pattern"),
        (FILE + 'parser = "exact"\npointer = "/a"\n', "parser 'exact' does not use pointer"),
        (FILE + 'parser = "regex"\npattern = "(a)"\npointer = "/a"\n', "parser 'regex' does not use pointer"),
        (FILE + 'parser = "number"\npattern = "(a)"\npointer = ""\n', "parser 'number' does not use pointer"),
    ],
    ids=["path-command", "empty-path-command", "argv-file", "empty-argv-file", "pattern-exact",
         "empty-pattern-json-pointer", "pointer-exact", "pointer-regex", "empty-pointer-number"],
)
def test_a_setting_its_kind_or_parser_does_not_use_is_refused(
    tmp_path: Path, entry: str, message: str
) -> None:
    """The probe would measure something other than its author meant.

    Red proof: red_proofs.toml#probe-unused-setting-ignored
    """
    refused = ""
    try:
        load_registry(registry(tmp_path, BASE + entry))
    except ProbeError as exc:
        refused = str(exc)
    assert refused == f"probe 'port': {message}"


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ('kind = "socket"\npath = "/x"\nparser = "exact"\npattern = "(a)"\n', "kind must be one of"),
        (FILE + 'parser = "model"\npattern = "(a)"\npointer = "/a"\n', "parser must be one of"),
    ],
    ids=["kind", "parser"],
)
def test_an_unknown_kind_or_parser_keeps_its_own_error(tmp_path: Path, entry: str, message: str) -> None:
    with pytest.raises(ProbeError, match=message):
        load_registry(registry(tmp_path, BASE + entry))


@pytest.mark.parametrize("kind", ["command", "file"])
@pytest.mark.parametrize("parser", ["exact", "regex", "number", "json_pointer"])
def test_each_kind_and_parser_loads_with_the_settings_they_use(
    tmp_path: Path, kind: str, parser: str
) -> None:
    """A control for the refusal above: every combination with only its own settings loads."""
    settings = {"command": COMMAND, "file": FILE}[kind] + f'parser = "{parser}"\n' + {
        "exact": "", "regex": 'pattern = "(a)"\n', "number": 'pattern = "(a)"\n',
        "json_pointer": 'pointer = "/a"\n',
    }[parser]
    probe = load_registry(registry(tmp_path, BASE + settings))["port"]
    assert (probe.kind, probe.parser) == (kind, parser)


def test_the_module_docstring_example_loads(tmp_path: Path) -> None:
    """A control: the example a reader copies from the source of `recall.fact_probes` loads."""
    source = Path(sys.modules[load_registry.__module__].__file__ or "").read_text(encoding="utf-8")
    example = source.split("\n    [[probe]]\n", 1)[1].split("\n\n", 1)[0]
    body = "[[probe]]\n" + "\n".join(line.removeprefix("    ") for line in example.splitlines())
    probe = load_registry(registry(tmp_path, body))["service-port"]
    assert (probe.kind, probe.parser, probe.pattern) == ("command", "number", "(\\d+)")


KEY = b"k" * 32


def local(tmp_path: Path, value: str = "5433") -> Probe:
    (tmp_path / "port.txt").write_text(value, encoding="utf-8")
    return Probe(id="port", tenant="memory", namespace="ops", subject="billing service",
                 predicate="port", kind="file", parser="number", pattern="(\\d+)",
                 path=str(tmp_path / "port.txt"), ttl_seconds=60)


def test_a_signed_local_observation_verifies_only_unchanged_fresh_and_under_its_key(
    tmp_path: Path,
) -> None:
    """red_proofs.toml#observation-signature-unchecked"""
    observation = capture(local(tmp_path), now=NOW, writer="cli", session_id="s1",
                          provenance="captured-local")
    signed = sign(observation, KEY)
    back = verify_signed(signed, KEY, now=NOW + timedelta(seconds=SIGNED_MAX_AGE_S))
    assert (back.value, back.provenance, back.tenant_id, back.observation_id) == (
        5433, "captured-local", "memory", observation.observation_id)
    assert back.expires_at == NOW + timedelta(seconds=60)

    def refusal(text: str, key: bytes = KEY, now: datetime = NOW) -> str:
        try:
            verify_signed(text, key, now=now)
        except ProbeError as exc:
            return str(exc)
        return "accepted"

    body, mac = signed.split(".")
    forged = sign(capture(local(tmp_path, "5432"), now=NOW, writer="cli", session_id="s1",
                          provenance="captured-local"), b"x" * 32).split(".")[0]
    for text in (f"{forged}.{mac}", signed + "0", body):
        assert "does not verify" in refusal(text), text
    assert "does not verify" in refusal(signed, key=b"y" * 32)
    assert "observed within" in refusal(signed, now=NOW + timedelta(seconds=SIGNED_MAX_AGE_S + 1))
    server = sign(capture(local(tmp_path), now=NOW, writer="cli", session_id="s1"), KEY)
    assert "must be captured-local" in refusal(server)


def test_a_short_or_missing_key_is_refused(tmp_path: Path) -> None:
    (tmp_path / "short.key").write_bytes(b"k" * 31)
    with pytest.raises(ProbeError, match="fewer than 32 bytes"):
        read_key(tmp_path / "short.key")
    with pytest.raises(ProbeError, match="cannot be read"):
        read_key(tmp_path / "absent.key")
