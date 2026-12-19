"""Probes: the operator's registered ways to measure one fact key, run and parsed by the server.

A probe binds ONE tenant's fact key to a measurement and a parser. The agent names a probe; it
never supplies the command, the file, the parser or the value, so a captured observation carries
no model output (`recall.fact_observations`).

The registry is a TOML file on the serving host named by `RECALL_PROBE_REGISTRY`, read on each
observation. Nothing in RE-call writes it: no MCP tool and no `recall` command can add, change or
remove a probe, so registering one (and choosing its parser) is a decision made by whoever
controls the serving host. **A probe must be read-only**: it runs as the server's own user on the
serving host, which may run other services.

The owner's workstation keeps a second registry of the same shape, `~/.recall/probes.toml`, for
commands that run there rather than on the serving host. `recall observe <id>` runs one of its
probes, parses the output, and signs the observation with the key in `~/.recall/probe.key`
(`sign`); the agent passes the signed text to `recall_observe_fact(signed=...)`, and the server
accepts it only if it verifies against its copy of that key (`RECALL_LOCAL_PROBE_KEY_FILE`) and
was measured in the last `SIGNED_MAX_AGE_S` seconds (`verify_signed`). The agent picks the id;
the command, the parser and the value are not its to choose, and an edited text fails the
signature. Both files run and sign as the owner's own user, so a guard that refuses an agent
command touching them makes forging visible and harder; it is not a security boundary.

    [[probe]]
    id = "service-port"
    tenant = "memory"
    namespace = "ops"
    subject = "billing service"
    predicate = "port"
    context = {}                       # optional
    kind = "command"                   # or "file"
    argv = ["/usr/bin/cat", "/etc/billing/port"]  # kind = "command" only: absolute path, no shell,
                                       # run in the root directory of that path
    # path = "/etc/billing/port"       # kind = "file" only: absolute path
    parser = "number"                  # exact | regex | number | json_pointer
    pattern = "(\\d+)"                 # regex and number only: exactly one capture group
    # pointer = "/port"                # json_pointer only
    encoding = "utf-8"                 # optional: utf-8 (the default) | utf-16-le | nul-separated
    ttl_seconds = 86400                # optional, at most 1000 years: when an observation stops judging new claims

An entry that holds a setting its kind or its parser does not use is refused, also when the
setting is empty, and with it the whole registry (`_SETTING_USERS`).
"""
from __future__ import annotations

import base64
import contextlib
import ctypes
import hmac
import json
import os
import re
import signal
import stat
import subprocess  # noqa: S404 (probes are argv lists from the operator's registry, never a shell)
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import IO, Any

from recall.errors import RecallError
from recall.fact_events import canonical_json
from recall.fact_observations import (
    Observation,
    Provenance,
    new_observation_id,
    output_digest,
)
from recall.fact_probe_pattern import PATTERN_CHILD, PATTERN_CHILD_FLAG
from recall.provenance_listing import predicate_cardinality
from recall.types import AtomicFact

PROBE_REGISTRY_ENV = "RECALL_PROBE_REGISTRY"
#: The serving host's copy of the key `recall observe` signs local observations with.
LOCAL_PROBE_KEY_ENV = "RECALL_LOCAL_PROBE_KEY_FILE"
#: A signed observation older than this, or this far in the future, is refused.
SIGNED_MAX_AGE_S = 300
PROBE_TIMEOUT_S = 10
#: How long a probe's pattern may take to match, the start of the process it runs in included.
PROBE_PATTERN_TIMEOUT_S = 5
PROBE_OUTPUT_CAP = 64 * 1024
#: How long a killed probe may take to be gone before `measure` answers without it.
PROBE_KILL_GRACE_S = 2
#: Windows process creation flag that `subprocess` does not export.
_CREATE_SUSPENDED = 0x4
#: PROCESS_SUSPEND_RESUME, PROCESS_SET_QUOTA and PROCESS_TERMINATE: what `_own_tree` needs.
_OWN_PROCESS_ACCESS = 0x0901
#: JobObjectExtendedLimitInformation, and its JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE flag.
_JOB_EXTENDED_LIMITS = 9
_JOB_KILL_ON_CLOSE = 0x2000
#: One captured observation per probe per this many seconds.
PROBE_MIN_INTERVAL_S = 60
#: A thousand years. A lifetime past the year 9999 has no expiry date to store.
PROBE_MAX_TTL_S = 1000 * 365 * 86_400
#: Python's default limit for writing an int as text. Converting a number is quadratic in its
#: digits, and one past this could not be stored.
PROBE_MAX_DIGITS = 4300
PARSERS = ("exact", "regex", "number", "json_pointer")
KINDS = ("command", "file")
#: How a probe's output is read: text, or UTF-8 fields with a NUL between them.
ENCODINGS = ("utf-8", "utf-16-le", "nul-separated")
_FIELDS = {
    "id", "tenant", "namespace", "subject", "predicate", "context", "kind", "argv", "path",
    "parser", "pattern", "pointer", "encoding", "ttl_seconds",
}
#: The kinds or the parsers that use each setting; an entry that holds one otherwise is refused.
_SETTING_USERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "argv": ("kind", ("command",)),
    "path": ("kind", ("file",)),
    "pattern": ("parser", ("regex", "number")),
    "pointer": ("parser", ("json_pointer",)),
}


class ProbeError(ValueError, RecallError):
    """A probe that is not registered, is malformed, or could not be measured or parsed."""


class ProbeRegistryReadError(ProbeError):
    """The registry file could not be read as TOML."""


class ProbeKeyReadError(ProbeError):
    """The probe key file could not be read, or holds fewer than 32 bytes."""


@dataclass(frozen=True)
class Probe:
    id: str
    tenant: str
    namespace: str
    subject: str
    predicate: str
    kind: str
    parser: str
    context: dict[str, Any] = field(default_factory=dict)
    argv: tuple[str, ...] = ()
    path: str = ""
    pattern: str = ""
    pointer: str = ""
    ttl_seconds: int | None = None
    encoding: str = ENCODINGS[0]

    @property
    def definition_sha256(self) -> str:
        """The sha256 of the probe as registered: kept on each observation it makes, so an
        observation shows when the registry entry behind it changed. The default `encoding` is left
        out, so an entry from before the setting existed keeps its digest."""
        definition = asdict(self)
        if self.encoding == ENCODINGS[0]:
            del definition["encoding"]
        return output_digest(canonical_json(definition).encode("utf-8"))

    @property
    def method(self) -> str:
        return f"probe {self.id} ({self.kind}, {self.parser})"


def load_registry(path: str | Path) -> dict[str, Probe]:
    """The registry's probes by id; a malformed registry raises `ProbeError` as a whole."""
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ProbeRegistryReadError(f"probe registry {path} cannot be read: {exc}") from exc
    entries = data.get("probe", [])
    if set(data) - {"probe"} or not isinstance(entries, list):
        raise ProbeError("the probe registry holds only [[probe]] tables")
    probes: dict[str, Probe] = {}
    for entry in entries:
        probe = _probe(entry)
        if probe.id in probes:
            raise ProbeError(f"probe {probe.id!r} is registered twice")
        probes[probe.id] = probe
    return probes


def _probe(entry: object) -> Probe:
    if not isinstance(entry, dict):
        raise ProbeError("a probe must be a table")
    if unknown := set(entry) - _FIELDS:
        raise ProbeError(f"probe {entry.get('id')!r} has unknown fields {sorted(unknown)}")
    for name in ("id", "tenant", "namespace", "subject", "predicate", "kind", "parser"):
        if not isinstance(entry.get(name), str) or not entry[name].strip():
            raise ProbeError(f"probe {entry.get('id')!r} needs a non-empty {name}")
    if _holds_nul(entry):
        raise ProbeError(f"probe {entry['id']!r} holds a NUL character")
    context = entry.get("context", {})
    if not isinstance(context, dict):
        raise ProbeError(f"probe {entry['id']!r}: context must be a table")
    try:
        context = json.loads(canonical_json(context))
    except (TypeError, ValueError) as exc:
        raise ProbeError(
            f"probe {entry['id']!r}: context must contain canonical provenance data"
        ) from exc
    argv = entry.get("argv", [])
    if not isinstance(argv, list) or not all(isinstance(part, str) for part in argv):
        raise ProbeError(f"probe {entry['id']!r}: argv must be a list of strings")
    for name in ("path", "pattern", "pointer", "encoding"):
        if not isinstance(entry.get(name, ""), str):
            raise ProbeError(f"probe {entry['id']!r}: {name} must be a string")
    probe = Probe(
        id=entry["id"], tenant=entry["tenant"], namespace=entry["namespace"],
        subject=entry["subject"], predicate=entry["predicate"], kind=entry["kind"],
        parser=entry["parser"], context=context, argv=tuple(argv), path=entry.get("path", ""),
        pattern=entry.get("pattern", ""), pointer=entry.get("pointer", ""),
        ttl_seconds=entry.get("ttl_seconds"), encoding=entry.get("encoding", ENCODINGS[0]),
    )
    _check(probe, entry.keys())
    return probe


def _check(probe: Probe, held: Collection[str]) -> None:
    """Refuse `probe`, whose registry entry holds the settings `held`, unless it can be run."""
    name = probe.id
    if probe.kind not in KINDS:
        raise ProbeError(f"probe {name!r}: kind must be one of {KINDS}")
    if probe.parser not in PARSERS:
        raise ProbeError(f"probe {name!r}: parser must be one of {PARSERS}")
    if probe.encoding not in ENCODINGS:
        raise ProbeError(f"probe {name!r}: encoding must be one of {ENCODINGS}")
    for setting, (chooser, users) in _SETTING_USERS.items():
        choice = getattr(probe, chooser)
        if setting in held and choice not in users:
            raise ProbeError(f"probe {name!r}: {chooser} {choice!r} does not use {setting}")
    if probe.kind == "command" and (not probe.argv or not all(probe.argv)):
        raise ProbeError(f"probe {name!r}: a command probe needs argv, a list of strings")
    if probe.kind == "command" and not _absolute(probe.argv[0]):
        raise ProbeError(f"probe {name!r}: argv must start with the executable's absolute path")
    if probe.kind == "file" and not _absolute(probe.path):
        raise ProbeError(f"probe {name!r}: path must be the file's absolute path")
    if probe.parser in _SETTING_USERS["pattern"][1]:
        try:
            groups = re.compile(probe.pattern).groups if probe.pattern else 0
        except re.error as exc:
            raise ProbeError(f"probe {name!r}: pattern does not compile: {exc}") from exc
        if groups != 1:
            raise ProbeError(f"probe {name!r}: pattern needs exactly one capture group")
    if probe.parser == "json_pointer" and not probe.pointer.startswith("/"):
        raise ProbeError(f"probe {name!r}: pointer must start with /")
    ttl = probe.ttl_seconds
    if ttl is not None and (isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 1):
        raise ProbeError(f"probe {name!r}: ttl_seconds must be a positive integer")
    if ttl is not None and ttl > PROBE_MAX_TTL_S:
        raise ProbeError(f"probe {name!r}: ttl_seconds must be at most {PROBE_MAX_TTL_S}")
    fact = AtomicFact(probe.namespace, probe.subject, probe.predicate, None, probe.context)
    if predicate_cardinality(fact) != "single":
        raise ProbeError(f"probe {name!r}: only a single-valued predicate can be checked")


def _holds_nul(value: object) -> bool:
    """Whether any text in `value` holds a NUL, which neither PostgreSQL text nor jsonb can store."""
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, dict):
        return any(_holds_nul(item) for pair in value.items() for item in pair)
    return isinstance(value, list) and any(_holds_nul(item) for item in value)


def _absolute(path: str) -> bool:
    """Absolute on this platform, or POSIX-absolute (a server registry read on Windows)."""
    return Path(path).is_absolute() or path.startswith("/")


def local_registry() -> Path:
    """The owner's workstation registry; fixed, so a command line cannot name another."""
    return Path.home() / ".recall" / "probes.toml"


def local_key() -> Path:
    """The key `recall observe` signs with; fixed for the same reason as `local_registry`."""
    return Path.home() / ".recall" / "probe.key"


def read_key(path: str | Path) -> bytes:
    try:
        key = Path(path).read_bytes().strip()
    except OSError as exc:
        raise ProbeKeyReadError(f"probe key {path} cannot be read: {exc}") from exc
    if len(key) < 32:
        raise ProbeKeyReadError(f"probe key {path} holds fewer than 32 bytes")
    return key


def measure(probe: Probe) -> bytes:
    """The probe's raw output: the command's stdout, or the file's bytes, at most the cap."""
    if probe.kind == "file":
        try:
            output = _file_output(probe.path, PROBE_TIMEOUT_S)
        except OSError as exc:
            raise ProbeError(f"probe {probe.id!r}: {exc}") from exc
    else:
        try:
            output = _command_output(list(probe.argv), PROBE_TIMEOUT_S)
        except subprocess.CalledProcessError as exc:
            raise ProbeError(f"probe {probe.id!r} exited {exc.returncode}") from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ProbeError(f"probe {probe.id!r}: {exc}") from exc
    if len(output) > PROBE_OUTPUT_CAP:
        raise ProbeError(f"probe {probe.id!r}: output exceeds {PROBE_OUTPUT_CAP} bytes")
    return output


def _file_output(path: str, timeout: float) -> bytes:
    """The file's bytes, read to one byte past the cap at most, within `timeout` seconds.

    Nothing can interrupt a read of a stalled mount, so it runs on a thread of its own, which is left
    behind at the deadline and ends when the mount answers. Only a regular file is opened: a FIFO
    with no writer would keep its thread for good."""
    outcome: list[bytes | Exception] = []

    def read() -> None:
        try:
            if not stat.S_ISREG(os.stat(path).st_mode):
                raise OSError(f"{path} is not a regular file")
            with open(path, "rb") as handle:
                outcome.append(handle.read(PROBE_OUTPUT_CAP + 1))
        except (OSError, ValueError) as exc:
            outcome.append(exc)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(timeout)
    if not outcome:
        raise TimeoutError(f"{path} could not be read in {timeout} s")
    if isinstance(outcome[0], Exception):
        raise outcome[0]
    return outcome[0]


def _command_output(argv: list[str], timeout: float, data: bytes | None = None) -> bytes:
    """The command's stdout, read to one byte past the cap at most, with one deadline for reading
    it and for the command's exit. `data`, if given, is its stdin. Everything the command started
    is killed on the way out.

    It runs in the root directory of its executable's path, so the caller's working directory does
    not choose what a relative name in `argv` measures."""
    deadline = time.monotonic() + timeout
    process = subprocess.Popen(  # noqa: S603 (argv from the operator's registry or RE-call, no shell)
        argv, cwd=Path(argv[0]).anchor,
        stdin=subprocess.DEVNULL if data is None else subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, start_new_session=sys.platform != "win32",
        creationflags=_CREATE_SUSPENDED if sys.platform == "win32" else 0,
    )
    kill_tree: Callable[[], None] = process.kill
    try:
        if data is not None:
            threading.Thread(target=_write_all, args=(process.stdin, data), daemon=True).start()
        kill_tree = _own_tree(process)
        chunks: list[bytes] = []
        reader = threading.Thread(target=_read_capped, args=(process.stdout, chunks), daemon=True)
        reader.start()
        reader.join(timeout)
        if reader.is_alive():
            raise subprocess.TimeoutExpired(process.args, timeout)
        output = b"".join(chunks)
        if len(output) <= PROBE_OUTPUT_CAP and process.wait(max(0, deadline - time.monotonic())):
            raise subprocess.CalledProcessError(process.returncode, process.args)
        return output
    finally:
        kill_tree()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(PROBE_KILL_GRACE_S)


def _write_all(pipe: IO[bytes], data: bytes) -> None:
    """Write `data` to `pipe` and close it, on a thread of its own so that the deadline holds while
    the command does not read. A command killed first breaks the pipe, and nothing is left to do."""
    with contextlib.suppress(OSError), pipe:
        pipe.write(data)


def _read_capped(pipe: IO[bytes], chunks: list[bytes]) -> None:
    """Read `pipe` and close it, on a thread of its own: closing it from another thread would wait
    for the read."""
    with pipe:
        chunks.append(pipe.read(PROBE_OUTPUT_CAP + 1))


class _JobLimits(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION, as Windows lays it out."""

    _fields_ = [
        ("per_process_user_time", ctypes.c_int64), ("per_job_user_time", ctypes.c_int64),
        ("limit_flags", ctypes.c_uint32), ("minimum_working_set", ctypes.c_size_t),
        ("maximum_working_set", ctypes.c_size_t), ("active_process_limit", ctypes.c_uint32),
        ("affinity", ctypes.c_size_t), ("priority_class", ctypes.c_uint32),
        ("scheduling_class", ctypes.c_uint32), ("io_counters", ctypes.c_uint64 * 6),
        ("memory_limits", ctypes.c_size_t * 4),
    ]


def _own_tree(process: subprocess.Popen[bytes]) -> Callable[[], None]:
    """What kills `process` and every process it started, also after `process` itself has exited.

    On POSIX that is the group the process leads. On Windows it is a job object, because `taskkill
    /T` finds no descendant of a process that has exited; the process starts suspended and runs only
    once it is in the job, so it can start nothing outside it. Windows also kills the job when its
    last handle closes, so a server that dies takes the tree with it.
    """
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.CreateJobObjectW.restype = kernel32.OpenProcess.restype = ctypes.c_void_p
        job = ctypes.c_void_p(kernel32.CreateJobObjectW(None, None))
        handle = ctypes.c_void_p(kernel32.OpenProcess(_OWN_PROCESS_ACCESS, False, process.pid))

        def kill_job() -> None:
            kernel32.TerminateJobObject(job, 1)
            kernel32.CloseHandle(job)

        limits = _JobLimits(limit_flags=_JOB_KILL_ON_CLOSE)
        owned = kernel32.SetInformationJobObject(
            job, _JOB_EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)
        ) and kernel32.AssignProcessToJobObject(job, handle)
        resumed = owned and ctypes.WinDLL("ntdll").NtResumeProcess(handle) == 0
        kernel32.CloseHandle(handle)
        if not resumed:
            kill_job()
            raise OSError("the command could not be started in a job object")
        return kill_job
    else:

        def kill_group() -> None:
            # macOS answers EPERM, not ESRCH, for a group that holds only an unreaped process.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)

        return kill_group


def parse(probe: Probe, output: bytes) -> Any:
    """The value the probe's parser reads from `output`; a probe that reads none raises.

    `output` is read in the probe's `encoding`, less one leading byte order mark. Any NUL is refused
    but between the fields a `nul-separated` probe says it has: UTF-16 and UTF-32 text decodes as
    UTF-8 with a NUL beside each ASCII character, so a pattern would take one digit for the number.
    """
    try:
        text = output.decode("utf-16-le" if probe.encoding == "utf-16-le" else "utf-8").removeprefix("\ufeff")
    except UnicodeDecodeError as exc:
        raise ProbeError(f"probe {probe.id!r}: output is not {probe.encoding}") from exc
    if "\0" in text and probe.encoding != "nul-separated":
        raise ProbeError(
            f"probe {probe.id!r}: output holds a NUL, so it is not {probe.encoding} text;"
            f" set the probe's encoding, one of {ENCODINGS}"
        )
    if probe.parser == "exact":
        return text.strip()
    if probe.parser == "json_pointer":
        return _pointer(probe, text)
    group = _first_group(probe, text)
    if probe.parser == "regex":
        return group
    try:
        number = Decimal((group or "").strip())
    except InvalidOperation as exc:
        raise ProbeError(f"probe {probe.id!r}: {group!r} is not a number") from exc
    if not number.is_finite():
        raise ProbeError(f"probe {probe.id!r}: {group!r} is not a finite number")
    if number and number.adjusted() >= PROBE_MAX_DIGITS:
        raise ProbeError(
            f"probe {probe.id!r}: the number has more than {PROBE_MAX_DIGITS} digits"
            " before the decimal point"
        )
    if number == number.to_integral_value():
        return int(number)
    as_float = float(number)
    return as_float if Decimal(str(as_float)) == number else str(number)


def _first_group(probe: Probe, text: str) -> str | None:
    """Group 1 of the pattern's first match in `text`, None when it took no part.

    The pattern is the operator's, and `re` holds the interpreter lock while it matches, so one that
    backtracks would stop this whole process. It runs in a child killed at the time limit."""
    argv = [sys.executable, "-I", "-c", PATTERN_CHILD]
    if getattr(sys, "frozen", False):
        argv = [sys.executable, PATTERN_CHILD_FLAG]
    try:
        reply = _command_output(
            argv, PROBE_PATTERN_TIMEOUT_S, json.dumps([PROBE_PATTERN_TIMEOUT_S, probe.pattern, text]).encode()
        )
    except subprocess.TimeoutExpired as exc:
        raise ProbeError(
            f"probe {probe.id!r}: the pattern took longer than {PROBE_PATTERN_TIMEOUT_S} s"
        ) from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ProbeError(f"probe {probe.id!r}: the pattern could not be run") from exc
    if reply == b"-":
        raise ProbeError(f"probe {probe.id!r}: pattern found nothing")
    if not re.fullmatch(rb"-1 -1|\d+ \d+", reply):
        raise ProbeError(f"probe {probe.id!r}: the pattern could not be run")
    start, end = map(int, reply.split())
    return None if start < 0 else text[start:end]


def _pointer(probe: Probe, text: str) -> Any:
    try:
        value: Any = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ProbeError(f"probe {probe.id!r}: output is not JSON this server can read") from exc
    for raw in probe.pointer.split("/")[1:]:
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and token in value:
            value = value[token]
        elif isinstance(value, list) and token.isdecimal() and int(token) < len(value):
            value = value[int(token)]
        else:
            raise ProbeError(f"probe {probe.id!r}: pointer {probe.pointer} names nothing")
    return value


def capture(
    probe: Probe, *, now: datetime, writer: str, session_id: str,
    provenance: Provenance = "captured-server",
) -> Observation:
    """Run `probe` and return the captured observation it makes, stamped `now`.

    A parsed value the observation table cannot hold (a non-finite number, two keys with one
    canonical spelling, text that is not valid Unicode or holds a NUL) raises `ProbeError`.
    """
    output = measure(probe)
    value = parse(probe, output)
    try:
        canonical_json(value).encode("utf-8")
        if _holds_nul(value):
            raise ValueError("it holds a NUL character")
    except (ValueError, RecursionError) as exc:
        raise ProbeError(f"probe {probe.id!r}: the parsed value cannot be stored: {exc}") from exc
    return Observation(
        observation_id=new_observation_id(), tenant_id=probe.tenant, row_kind="observed",
        namespace=probe.namespace, subject=probe.subject, predicate=probe.predicate,
        context=probe.context, value=value, observed_at=now,
        expires_at=None if probe.ttl_seconds is None else now + timedelta(seconds=probe.ttl_seconds),
        provenance=provenance, probe=probe.id, probe_sha256=probe.definition_sha256,
        output_sha256=output_digest(output), method=probe.method, writer=writer,
        session_id=session_id, recorded_at=now,
    )


def sign(observation: Observation, key: bytes) -> str:
    """`observation` as the text `recall_observe_fact(signed=...)` accepts: its payload, then an
    HMAC-SHA256 of the payload under `key`."""
    payload = {**observation.to_payload(), "tenant_id": observation.tenant_id}
    body = base64.urlsafe_b64encode(canonical_json(payload).encode("utf-8")).decode("ascii")
    return f"{body}.{_mac(key, body)}"


def _mac(key: bytes, body: str) -> str:
    return hmac.new(key, body.encode("ascii"), "sha256").hexdigest()


def verify_signed(signed: str, key: bytes, *, now: datetime) -> Observation:
    """The `captured-local` observation `signed` carries, if its HMAC verifies under `key` and it
    was observed within `SIGNED_MAX_AGE_S` of `now`; `recorded_at`, `writer` and `session_id` are
    left for the server to set."""
    body, _, mac = signed.strip().rpartition(".")
    if not body or not (body + mac).isascii() or not hmac.compare_digest(mac, _mac(key, body)):
        raise ProbeError("the signed observation does not verify under this server's probe key")
    data = json.loads(base64.urlsafe_b64decode(body.encode("ascii")))
    observed = datetime.fromisoformat(data["observed_at"])
    if data["provenance"] != "captured-local" or abs((now - observed).total_seconds()) > SIGNED_MAX_AGE_S:
        raise ProbeError(
            f"a signed observation must be captured-local and observed within {SIGNED_MAX_AGE_S} s"
        )
    expires = data["expires_at"]
    return Observation(
        observation_id=data["observation_id"], tenant_id=data["tenant_id"], row_kind="observed",
        namespace=data["namespace"], subject=data["subject"], predicate=data["predicate"],
        context=data["context"], value=data["value"], observed_at=observed,
        expires_at=None if expires is None else datetime.fromisoformat(expires),
        provenance="captured-local", probe=data["probe"], probe_sha256=data["probe_sha256"],
        output_sha256=data["output_sha256"], method=data["method"], writer="",
        recorded_at=now,
    )
