"""A small, per-session loopback relay for the write-time hook.

The hook process is intentionally short-lived.  This module keeps the expensive PostgreSQL
connection in a helper owned by the Claude session instead.  The transport is loopback TCP rather
than a Unix-only socket so the same implementation works on Windows.  Every request carries a
random token stored in a user-private state file; a random local port alone is not authentication.

This is best-effort infrastructure.  A relay failure raises ``RelayUnavailable`` to the hook
boundary, where the write-time hook records cooldown and fails open. It can never deny a client
tool call.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from select import select
from collections.abc import Iterator
from typing import Any, Callable, Mapping, Protocol, TypedDict, cast

from .config import claude_config_home, config_path, config_write_lock, load_config

STATE_DIR_NAME = "recall-hook-relays"
STATE_PREFIX = "relay-"
_STARTUP_STATE_VERSION = 2
_UNRESOLVED_STARTUP_PID = -1
# The client hook is configured with a five-second timeout.  Keep both relay waits below that
# ceiling so a failed helper cannot outlive the hook invocation that owns it.
REQUEST_TIMEOUT_SECONDS = 4.0
HANDSHAKE_TIMEOUT_SECONDS = 1.0
MAX_PENDING_HANDSHAKES = 16
MAX_REQUEST_BYTES = 256 * 1024
#: The helper's own query bound, below REQUEST_TIMEOUT_SECONDS by design.
RELAY_STATEMENT_TIMEOUT_SECONDS = 3.0
START_TIMEOUT_SECONDS = 4.0
STOP_WAIT_SECONDS = 6.0
SEARCH_BUDGET_SECONDS = 4.5
#: The whole hook's budget, counted from `invocation.HOOK_STARTED` (owner decision, 2026-11-04):
#: the client's 5 s timeout counts from process start, and interpreter start (about 0.3 s) comes
#: before `main` stamps it, so a search must end by this mark however late it began.
HOOK_BUDGET_SECONDS = 4.2
IDLE_TIMEOUT_SECONDS = 15 * 60.0
RETRY_BACKOFF_SECONDS = 5.0
LOCK_TIMEOUT_SECONDS = START_TIMEOUT_SECONDS
LOCK_STALE_SECONDS = START_TIMEOUT_SECONDS * 3.0
LOCK_REFUSED_SECONDS = 0.5
STATE_REFUSED_SECONDS = 0.5
EXIT_REAP_SECONDS = 0.05
EXIT_REAP_LIMIT = 8


class RelayState(TypedDict, total=False):
    """Persisted fields used to find and authenticate one session's helper."""

    version: int
    host: str
    port: int
    pid: int
    token: str
    fingerprint: str
    created_at: float
    last_used: float
    options: dict[str, Any]


class RelayResponse(TypedDict, total=False):
    """Response envelope exchanged over the local relay protocol."""

    status: str
    error: str
    hits: list[Any]


class ConnectionLike(Protocol):
    """Small structural surface needed from psycopg without importing it in the hook."""

    def execute(self, *args: Any, **kwargs: Any) -> Any: ...

    def close(self) -> Any: ...


class RelayUnavailable(RuntimeError):
    """The helper could not serve a request."""


class RelayServiceUnavailable(RelayUnavailable):
    """The helper answered, but its database is currently unavailable."""


class RelayStateUnreadable(RelayUnavailable):
    """The state file is there, but the system refused to read it."""


def _session_key(session_id: str) -> str:
    return hashlib.sha256(session_id.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def state_path(session_id: str) -> Path:
    """Return the state path without putting an untrusted session id in a filename."""

    return claude_config_home() / STATE_DIR_NAME / f"{STATE_PREFIX}{_session_key(session_id)}.json"


def _lock_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.lock")


def _stop_marker_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.stop")


@contextmanager
def _state_lock(path: Path, deadline: float | None = None, *, blocking: bool = True) -> Iterator[None]:
    """Serialize state inspection and helper startup across concurrent hook processes."""

    lock = _lock_path(path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    wait_deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    if deadline is not None:
        wait_deadline = min(wait_deadline, deadline)
    acquired = False
    refused_since = float("inf")
    while time.monotonic() < wait_deadline:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError) as exc:
            if not blocking:
                raise RelayUnavailable("relay state lock busy") from exc
            # Windows refuses the name while the last holder's file is still being deleted.
            if isinstance(exc, PermissionError) and sys.platform != "win32":
                raise
            run_start, refused_since = refused_since, float("inf")
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE_SECONDS:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                if isinstance(exc, PermissionError):
                    refused_since = min(run_start, time.monotonic())
            except OSError:
                pass
            if time.monotonic() - refused_since >= LOCK_REFUSED_SECONDS:
                raise RelayUnavailable("relay state lock cannot be created") from exc
            time.sleep(max(0, min(0.02, wait_deadline - time.monotonic())))
            continue
        else:
            try:
                os.write(fd, str(os.getpid()).encode("ascii"))
            finally:
                os.close(fd)
            acquired = True
            break
    if not acquired:
        raise RelayUnavailable("relay state lock timeout")
    try:
        yield
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


def _atomic_write(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    fd, name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(document, sort_keys=True) + "\n")
        try:
            temporary.chmod(0o600)
        except OSError:
            pass
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_claim(path: Path, *, strict: bool = False) -> RelayState | None:
    """Read the claim, raising when access is refused or strict validation fails."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (UnicodeDecodeError, json.JSONDecodeError):
        if strict:
            raise RelayUnavailable("invalid relay state") from None
        return None
    except OSError as exc:
        raise RelayStateUnreadable("relay state cannot be read") from exc
    if strict and not isinstance(document, dict):
        raise RelayUnavailable("invalid relay state")
    return cast(RelayState, document) if isinstance(document, dict) else None


@contextmanager
def _locked_claim(path: Path, deadline: float | None) -> Iterator[RelayState | None]:
    """The claim at `path`, read under the state lock, which stays held for the body.

    A refused read is tried again for STATE_REFUSED_SECONDS of pauses, with the lock released.

    Raises:
        RelayStateUnreadable: every read was refused, or `deadline` leaves no time for another.
        RelayUnavailable: the lock was not acquired.
    """
    waited = 0.0
    while True:
        with _state_lock(path, deadline):
            try:
                state = _read_claim(path)
            except RelayStateUnreadable:
                if waited >= STATE_REFUSED_SECONDS or (deadline is not None and time.monotonic() + 0.02 >= deadline):
                    raise
            else:
                yield state
                return
        time.sleep(0.02)
        waited += 0.02


def _read(path: Path, *, strict: bool = False) -> RelayState | None:
    if strict:
        return _read_claim(path, strict=True)
    try:
        return _read_claim(path)
    except RelayUnavailable:
        return None


def _poll_state(path: Path, deadline: float) -> RelayState | None:
    """Read the state under its lock: on Windows an open reader makes a replacement fail."""
    try:
        with _state_lock(path, deadline):
            return _read(path)
    except RelayUnavailable:
        return None


def _fingerprint(config: dict[str, Any], options: dict[str, Any]) -> str:
    stable = {
        "dsn": str(config.get("dsn", "")),
        "tenant": str(config.get("tenant", "default")),
        "project_root": str(config.get("project_root", "")),
        "k": int(options["k"]),
        "connect_timeout": float(options["connect_timeout"]),
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def _pid_alive(pid: Any) -> bool:
    try:
        numeric = int(pid)
        if numeric <= 0:
            return False
        if sys.platform == "win32":
            # Signal zero is a console-control event on Windows, not a status probe.
            import ctypes
            from ctypes import wintypes

            if numeric > 0xFFFFFFFF:
                return False
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel.WaitForSingleObject.restype = wintypes.DWORD
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel.CloseHandle.restype = wintypes.BOOL
            handle = kernel.OpenProcess(0x00100000, False, numeric)  # SYNCHRONIZE only
            if not handle:
                # An inaccessible process is not a confirmed exit. ERROR_INVALID_PARAMETER
                # is Windows' missing-PID result; keep all other failures conservative.
                return ctypes.get_last_error() != 87
            try:
                return bool(kernel.WaitForSingleObject(handle, 0) != 0)  # WAIT_OBJECT_0
            finally:
                kernel.CloseHandle(handle)
        os.kill(numeric, 0)
        return True
    except (ProcessLookupError, TypeError, ValueError):
        return False
    except OSError:
        return True


def _endpoint_request(
    state: RelayState, message: dict[str, Any], timeout: float = REQUEST_TIMEOUT_SECONDS
) -> RelayResponse:
    host = str(state["host"])
    port = int(state["port"])
    if host != "127.0.0.1" or not 1 <= port <= 65535:
        raise RelayUnavailable("relay endpoint is not a valid loopback address")
    timeout = max(0.01, min(float(timeout), REQUEST_TIMEOUT_SECONDS))
    end = time.monotonic() + timeout
    with socket.create_connection((host, port), timeout=timeout) as connection:
        connection.settimeout(timeout)
        # The helper proves it holds the session token BEFORE the token or the draft is sent: a
        # listener that took the port of a helper that died uncleanly (another local user, on a
        # shared host) cannot answer the challenge, and so learns nothing (owner decision,
        # 2026-11-04). The nonce makes an old answer useless.
        nonce = secrets.token_urlsafe(16)
        connection.sendall((json.dumps({"op": "hello", "nonce": nonce}) + "\n").encode())
        hello = _read_line(connection)
        expected = _server_proof(str(state.get("token", "")), nonce)
        if not isinstance(hello, dict) or not _same_secret(hello.get("proof", ""), expected):
            raise RelayUnavailable("the relay helper did not prove it holds the session token")
        connection.sendall((json.dumps(message, separators=(",", ":")) + "\n").encode())
        # One budget for the whole exchange: a hello answered late must not buy the query a
        # second full timeout.
        connection.settimeout(max(0.01, end - time.monotonic()))
        response = _read_line(connection)
    if not isinstance(response, dict):
        raise RelayUnavailable("relay returned a malformed response")
    return cast(RelayResponse, response)


def _read_line(connection: socket.socket) -> Any:
    """One newline-framed JSON document from `connection`."""
    buffer = b""
    while b"\n" not in buffer:
        chunk = connection.recv(65536)
        if not chunk:
            raise RelayUnavailable("relay closed the connection")
        buffer += chunk
    return json.loads(buffer.split(b"\n", 1)[0].decode("utf-8"))


def _same_secret(given: object, held: str) -> bool:
    """Whether what a peer sent is `held`, in constant time. Compared as bytes, because
    `hmac.compare_digest` raises for text that is not ASCII, and JSON can carry a lone surrogate."""
    return hmac.compare_digest(
        str(given).encode("utf-8", "surrogatepass"), held.encode("utf-8", "surrogatepass")
    )


def _server_proof(token: str, nonce: str) -> str:
    """What only a holder of `token` can answer to `nonce`; labelled so it is no client token."""
    return hmac.new(token.encode("utf-8"), b"recall-relay-server\0" + nonce.encode("utf-8"), hashlib.sha256).hexdigest()


def _wait_for_exit(pid: Any, *, deadline: float | None = None) -> bool:
    """Wait briefly for a helper to exit without ever killing a possibly-reused PID."""

    if not _pid_alive(pid):
        return True
    if deadline is None:
        deadline = time.monotonic() + STOP_WAIT_SECONDS
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(max(0.0, min(0.05, deadline - time.monotonic())))
    return not _pid_alive(pid)


def _exit_receipt_path(path: Path, token: str) -> Path:
    return path.with_name(f"{path.name}.{_token_digest(token)}.exit")


def _exit_pid(pid: object) -> int | None:
    limit = 0xFFFFFFFF if sys.platform == "win32" else 0x7FFFFFFF
    return pid if type(pid) is int and 0 < pid <= limit else None


def _wait_for_stop_receipt(
    path: Path, marker: Path, receipt: RelayState | None, deadline: float, *, blocking: bool = True,
) -> bool:
    if receipt is None:
        return True
    token = receipt.get("token")
    pid = _exit_pid(receipt.get("pid"))
    if not isinstance(token, str) or not token or pid is None:
        return False
    if marker != _stop_marker_path(path) and (
        not token.isascii() or marker != _exit_receipt_path(path, token)
    ):
        return False
    if blocking:
        if not _wait_for_exit(pid, deadline=deadline):
            return False
    elif _pid_alive(pid):
        return False
    lock = _state_lock(path) if blocking else _state_lock(path, blocking=False)
    with lock:
        present = _read(marker, strict=True)
        if present is not None and (_exit_pid(present.get("pid")) != pid or present != receipt):
            return False
        legacy = _stop_marker_path(path)
        if marker != legacy and _read(legacy, strict=True) == receipt:
            legacy.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
    return True


def _write_retirement_marker(path: Path, receipt: RelayState) -> bool:
    """Preserve the exit record independently of the stop signal old helpers remove."""

    token = receipt["token"]
    pid = _exit_pid(receipt.get("pid"))
    if "pid" in receipt and pid is None:
        return False
    marker = _stop_marker_path(path)
    pending = _read(marker, strict=True)
    if pending is not None:
        pending_token = pending.get("token")
        pending_pid = _exit_pid(pending.get("pid"))
        if pending_token == token:
            if pending_pid is not None:
                if pid is not None and pid != pending_pid:
                    return False
                receipt, pid = pending, pending_pid
        elif (
            not isinstance(pending_token, str) or not pending_token
            or pending_pid is None or _pid_alive(pending_pid)
        ):
            return False
    try:
        if pid is not None:
            if not token.isascii():
                return False
            saved = _exit_receipt_path(path, token)
            present = _read(saved, strict=True)
            if present is not None and present != receipt:
                return False
            if present is None:
                _atomic_write(saved, receipt)
        if pending != receipt:
            _atomic_write(marker, receipt)
    except OSError:
        return False
    return True


def _retire_state_locked(path: Path, state: RelayState | None = None) -> bool:
    """Signal a helper under the per-state lock and report whether its claim can be replaced."""

    state = state or _read(path)
    if not state:
        return True
    token = state.get("token")
    pid = _exit_pid(state.get("pid"))
    starting = state.get("version") == _STARTUP_STATE_VERSION and not state.get("port")
    if pid is not None and _pid_alive(pid):
        if not isinstance(token, str) or not token:
            return False
        if not _write_retirement_marker(path, {"token": token, "pid": pid}):
            return False
        if starting:
            return False
    elif starting and state.get("pid") == _UNRESOLVED_STARTUP_PID:
        if isinstance(token, str) and token:
            _write_retirement_marker(path, {"token": token})
        return False
    path.unlink(missing_ok=True)
    return True

def _retire_state(
    path: Path, state: RelayState | None = None, deadline: float | None = None
) -> None:
    """Retire one owned helper without racing a replacement state."""

    try:
        with _state_lock(path, deadline):
            current = _read(path)
            expected_token = str((state or {}).get("token", ""))
            if current is None or (expected_token and current.get("token") != expected_token):
                return
            _retire_state_locked(path, current)
    except RelayUnavailable:
        # Cleanup is best effort and must not consume the query's remaining budget.
        return


def _stop_state(
    path: Path, state: RelayState | None = None, *, retry_deadline: float | None = None,
) -> bool:
    """Request shutdown and keep the helper's PID until its exit is confirmed."""

    legacy_marker = marker = _stop_marker_path(path)
    older = None
    with _state_lock(path):
        current = _read(path, strict=True)
        if state and current and current.get("token") != state.get("token"):
            return True
        state = current if current is not None else state
        pending = _read(marker, strict=True)
        wait_deadline = None
        if state is None:
            if pending is None:
                return True
            state = pending
            wait_deadline = retry_deadline
        pid = state.get("pid")
        token = state.get("token")
        if not isinstance(token, str) or not token or type(pid) is not int:
            return False
        if pending is not None and pending.get("token") != token:
            if not token.isascii():
                return False
            older = pending
            marker = _exit_receipt_path(path, token)
            wait_deadline = retry_deadline
            if wait_deadline is None:
                wait_deadline = time.monotonic() + STOP_WAIT_SECONDS
        if pid == _UNRESOLVED_STARTUP_PID and state.get("version") == _STARTUP_STATE_VERSION:
            _write_retirement_marker(path, {"token": token})
            return False
        receipt: RelayState = state if state is pending else {"token": token, "pid": pid}
        if pid == 0:
            if state is not current or state.get("version") != _STARTUP_STATE_VERSION or state.get("port"):
                return False
            path.unlink(missing_ok=True)
            if older is None:
                return True
        elif _exit_pid(pid) is None:
            return False
        elif state is not pending:
            try:
                _atomic_write(marker, receipt)
                path.unlink(missing_ok=True)
            except OSError:
                return False
    if pid == 0:
        assert older is not None and wait_deadline is not None
        return _wait_for_stop_receipt(path, legacy_marker, older, wait_deadline)
    if state.get("port"):
        try:
            _endpoint_request(state, {"op": "shutdown", "token": token})
        except Exception:  # BROAD-CATCH: cleanup-only
            pass
    stopped = _wait_for_exit(pid) if wait_deadline is None else _wait_for_exit(pid, deadline=wait_deadline)
    if stopped:
        try:
            with _state_lock(path):
                current = _read(path, strict=True)
                if current and current.get("token") == token and _exit_pid(current.get("pid")) == pid:
                    path.unlink(missing_ok=True)
                current_marker = _read(marker)
                if (
                    current_marker is not None
                    and _exit_pid(current_marker.get("pid")) == pid
                    and current_marker == receipt
                ):
                    marker.unlink(missing_ok=True)
        except RelayUnavailable:
            pass
    if older is None:
        return stopped
    assert wait_deadline is not None
    older_stopped = _wait_for_stop_receipt(path, legacy_marker, older, wait_deadline)
    return stopped and older_stopped


def _initial_state(
    token: str, fingerprint: str, options: dict[str, Any] | None = None
) -> RelayState:
    state: RelayState = {
        "version": _STARTUP_STATE_VERSION,
        "host": "127.0.0.1",
        "port": 0,
        "pid": 0,
        "token": token,
        "fingerprint": fingerprint,
        "created_at": time.time(),
    }
    if options is not None:
        state["options"] = {"k": int(options["k"]),
                            "connect_timeout": float(options["connect_timeout"])}
    return state


def _launch_process(path: Path, token: str) -> subprocess.Popen[bytes]:
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
    else:
        # A session hook must not retain a pipe or process-group dependency on the short-lived
        # client invocation that started it.
        creationflags = 0
    return subprocess.Popen(
        [
            sys.executable,
            "-P",
            "-m",
            "recall_hooks",
            "write-time-relay",
            "--state",
            str(path),
            "--token-digest",
            _token_digest(token),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        # On Windows too: with close_fds=False the helper inherits the hook's own stdout and
        # stderr pipe handles despite DEVNULL, and holds the client's pipe open for its whole
        # life. Supported with redirected standard handles since Python 3.7.
        close_fds=True,
        start_new_session=os.name != "nt",
        creationflags=creationflags,
    )


def _start_owned_process(
    path: Path, token: str, fingerprint: str, deadline: float | None, initialize: bool,
) -> subprocess.Popen[bytes] | None:
    """Start the reserved child while the caller owns the session lock."""
    current = _read(path, strict=True)
    if initialize and current is None:
        current = _initial_state(token, fingerprint)
    if current is None or current.get("token") != token or current.get("fingerprint") != fingerprint:
        raise RelayUnavailable("relay startup claim changed")
    if current.get("port"):
        return None
    if current.get("version") != _STARTUP_STATE_VERSION or current.get("pid") != 0:
        raise RelayUnavailable("relay startup is already in progress")
    if deadline is not None and time.monotonic() >= deadline:
        path.unlink(missing_ok=True)
        raise RelayUnavailable("relay startup budget exhausted")
    _atomic_write(path, {**current, "pid": _UNRESOLVED_STARTUP_PID})
    try:
        child = _launch_process(path, token)
    except OSError as exc:
        # CPython Popen reads a blocking exec report after fork and closes handles
        # after CreateProcess on Windows. The resource errors below come from
        # setting up the launch or from a failed exec whose child was reaped.
        if isinstance(exc, (FileNotFoundError, PermissionError)) or exc.errno in (
            errno.EMFILE, errno.ENFILE, errno.EAGAIN, errno.ENOMEM,
        ):
            path.unlink(missing_ok=True)
        raise
    active = _read(path, strict=True)
    if active is None or active.get("token") != token or active.get("fingerprint") != fingerprint:
        raise RelayUnavailable("relay startup claim changed")
    if active.get("port"):
        return child
    try:
        _atomic_write(path, {**active, "pid": child.pid})
    except OSError:
        if child.poll() is not None:
            path.unlink(missing_ok=True)
        raise
    return child


def _spawn(
    path: Path,
    token: str,
    fingerprint: str,
    deadline: float | None = None,
    initialize: bool = True,
    *,
    child: subprocess.Popen[bytes] | None = None,
) -> RelayState:
    if child is None:
        with _state_lock(path, deadline):
            child = _start_owned_process(path, token, fingerprint, deadline, initialize)
    start_deadline = time.monotonic() + START_TIMEOUT_SECONDS
    if deadline is not None:
        start_deadline = min(start_deadline, deadline)
    while time.monotonic() < start_deadline:
        state = _poll_state(path, start_deadline)
        if state and (state.get("token") != token or state.get("fingerprint") != fingerprint):
            # Another startup owns this path now. Do not contact or retire its endpoint.
            raise RelayUnavailable("relay startup claim changed")
        if state and int(state.get("port", 0) or 0) > 0:
            try:
                response = _endpoint_request(
                    state,
                    {"op": "ping", "token": str(state.get("token", ""))},
                    timeout=max(0.01, start_deadline - time.monotonic()),
                )
                if response.get("status") == "ok":
                    return state
            except Exception:  # BROAD-CATCH: fail-open
                pass
        time.sleep(min(0.05, max(0.01, start_deadline - time.monotonic())))
    # The child is detached and may have read the initial state just before the deadline. Leave a
    # tokenized stop marker for that child, rather than only removing the state it can recreate.
    try:
        with _state_lock(path):
            current = _read(path)
            if current and current.get("token") == token:
                marker_path = _stop_marker_path(path)
                if child is not None and child.poll() is not None:
                    marker = _read(marker_path)
                    if marker and marker.get("token") == token:
                        marker_path.unlink(missing_ok=True)
                else:
                    stopping: RelayState = {"token": token}
                    if child is not None:
                        stopping["pid"] = child.pid
                    elif (pid := _exit_pid(current.get("pid"))) is not None:
                        stopping["pid"] = pid
                    if not _write_retirement_marker(path, stopping):
                        raise RelayUnavailable("previous relay shutdown is unconfirmed")
                path.unlink(missing_ok=True)
    except (OSError, RelayUnavailable):
        pass
    raise RelayUnavailable("relay did not become ready")


def _reserve_relay(
    path: Path, state: RelayState | None, fingerprint: str, options: dict[str, Any], deadline: float | None,
) -> str:
    """Place a launch reservation while holding the session lock and admission is open."""

    with config_write_lock(config_path(), timeout_s=LOCK_TIMEOUT_SECONDS, deadline=deadline) as acquired:
        if deadline is not None and time.monotonic() >= deadline:
            raise RelayUnavailable("relay startup budget exhausted")
        if not acquired or not load_config().get("dsn"):
            raise RelayUnavailable("relay launch configuration is unavailable")
        if deadline is not None and time.monotonic() >= deadline:
            raise RelayUnavailable("relay startup budget exhausted")
        if state and not _retire_state_locked(path, state):
            raise RelayUnavailable("previous relay shutdown is unconfirmed")
        token = secrets.token_urlsafe(32)
        _atomic_write(path, _initial_state(token, fingerprint, options))
        return token


def _ensure(
    session_id: str,
    config: dict[str, Any],
    options: dict[str, Any],
    deadline: float | None = None,
) -> tuple[Path, RelayState]:
    path = state_path(session_id)
    fingerprint = _fingerprint(config, options)
    token: str | None = None
    start = False
    child = None
    with _locked_claim(path, deadline) as state:
        if state and state.get("fingerprint") == fingerprint:
            ready = int(state.get("port", 0) or 0) > 0
            pid = state.get("pid", 0)
            started = state.get("version") == _STARTUP_STATE_VERSION and type(pid) is int and pid > 0
            if not (ready or started) or _pid_alive(pid):
                if ready:
                    return path, state
                if type(pid) is int:
                    token = str(state.get("token", ""))
        if token is None:
            token = _reserve_relay(path, state, fingerprint, options, deadline)
            child = _start_owned_process(path, token, fingerprint, deadline, False)
            start = True

    if start:
        return path, _spawn(path, token, fingerprint, deadline, False, child=child)

    # Another hook process owns startup. Wait for its claimed token instead of launching a second
    # detached child, and retry the state claim only after that owner has disappeared.
    wait_deadline = deadline if deadline is not None else time.monotonic() + START_TIMEOUT_SECONDS
    while time.monotonic() < wait_deadline:
        state = _poll_state(path, wait_deadline)
        if state and state.get("token") == token and int(state.get("port", 0) or 0) > 0:
            return path, state
        if not state or state.get("token") != token:
            return _ensure(session_id, config, options, deadline)
        time.sleep(0.02)
    raise RelayUnavailable("relay startup budget exhausted")


def search(
    session_id: str,
    query: str,
    config: dict[str, Any],
    options: dict[str, Any],
) -> list[tuple[str, str, float, str | None]]:
    """Search through the session relay, restarting one crashed helper at most once.

    Raises:
        RelayUnavailable: the local helper could not be reached or returned malformed data.
        RelayServiceUnavailable: the helper is alive but its database is unavailable. Both are
            caught by the outer write-time hook, which fails open and starts its cooldown.
    """

    if not session_id:
        raise RelayUnavailable("client supplied no session id")
    last_error: Exception | None = None
    from . import invocation

    from .legacy_search import stated_scope

    deadline = time.monotonic() + SEARCH_BUDGET_SECONDS
    if invocation.HOOK_STARTED is not None:
        deadline = min(deadline, invocation.HOOK_STARTED + HOOK_BUDGET_SECONDS)
    for _ in range(2):
        if time.monotonic() >= deadline:
            break
        path, state = _ensure(session_id, config, options, deadline)
        try:
            response = _endpoint_request(
                state,
                {
                    "op": "query",
                    "token": str(state.get("token", "")),
                    "query": query[: _max_query_chars()],
                },
                timeout=max(0.01, deadline - time.monotonic()),
            )
            status = response.get("status")
            if status == "ok":
                rows = response.get("hits", [])
                # A helper started before the scope was added sends three items a row.
                return [
                    (str(row[0]), str(row[1]), float(row[2]), stated_scope(row[3] if len(row) > 3 else None))
                    for row in rows
                ]
            raise RelayServiceUnavailable(str(response.get("error", "relay query failed")))
        except RelayServiceUnavailable:
            raise
        except (RelayUnavailable, OSError, ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            last_error = exc
            _retire_state(path, state, deadline=deadline)
    raise RelayUnavailable(str(last_error or "relay query failed"))


def _max_query_chars() -> int:
    """Read the protocol limit without importing the hook module at relay import time."""

    from .legacy_search import MAX_QUERY_CHARS

    return MAX_QUERY_CHARS


def stop(session_id: str, *, deadline: float | None = None) -> None:
    """Ask one session's helper to exit and remove its state, best effort."""

    if not session_id:
        return
    path = state_path(session_id)
    try:
        if deadline is None:
            _stop_state(path)
        else:
            # The helper checks its tokenized stop marker in its event loop. Signal it under
            # the state lock without waiting for a socket exchange or process exit.
            with _state_lock(path, deadline):
                if state := _read(path):
                    _retire_state_locked(path, state)
    except Exception:  # BROAD-CATCH: cleanup-only
        # SessionEnd is best effort.  If another hook owns the lock, its own lifecycle call will
        # reconcile the state; never race it by deleting a newly-created relay state.
        return


def close_launch_admission(path: Path) -> bool:
    """Remove the hook config before taking the relay shutdown snapshot."""

    with config_write_lock(path, timeout_s=LOCK_TIMEOUT_SECONDS) as acquired:
        if acquired:
            path.unlink(missing_ok=True)
        return acquired


def stop_all() -> bool:
    """Attempt every relay shutdown and report whether each exit was confirmed."""

    directory = claude_config_home() / STATE_DIR_NAME
    try:
        entries = list(directory.iterdir())
    except FileNotFoundError:
        return True
    except OSError:
        return False
    paths = {path for path in entries if path.match(f"{STATE_PREFIX}*.json")}
    paths.update(path.with_suffix("") for path in entries if path.match(f"{STATE_PREFIX}*.json.stop"))
    retry_deadline = time.monotonic() + STOP_WAIT_SECONDS
    confirmed = True
    for path in sorted(paths):
        try:
            if not _stop_state(path, retry_deadline=retry_deadline):
                confirmed = False
        except Exception:  # BROAD-CATCH: error-translation
            confirmed = False
    try:
        receipts = sorted(path for path in directory.iterdir() if path.match(f"{STATE_PREFIX}*.json.*.exit"))
    except FileNotFoundError:
        return confirmed
    except OSError:
        return False
    for marker in receipts:
        path = marker.with_name(marker.name.rsplit(".", 2)[0])
        try:
            receipt = _read(marker, strict=True)
            if not _wait_for_stop_receipt(path, marker, receipt, retry_deadline):
                confirmed = False
        except (OSError, RelayUnavailable):
            confirmed = False
    return confirmed


@dataclass
class _Handshake:
    deadline: float
    data: bytearray = field(default_factory=bytearray)
    greeted: bool = False


def _read_request(client: socket.socket, handshake: _Handshake) -> dict[str, Any] | None:
    """Consume one available fragment without blocking other clients."""
    chunk = client.recv(65536)
    if not chunk:
        raise ValueError("incomplete relay request")
    data = handshake.data
    data.extend(chunk)
    end = data.find(b"\n")
    if (len(data) if end < 0 else end) > MAX_REQUEST_BYTES:
        raise ValueError("relay request is too large")
    if end < 0:
        return None
    request = json.loads(data[:end].decode("utf-8"))
    data.clear()
    if not isinstance(request, dict):
        raise ValueError("relay request is not an object")
    return request


def _handle_request(
    request: dict[str, Any],
    token: str,
    connection: ConnectionLike | None,
    next_connect: float,
    config: dict[str, Any],
    options: dict[str, Any],
    connect: Callable[[], ConnectionLike],
) -> tuple[RelayResponse, ConnectionLike | None, float, bool, bool]:
    """Authenticate and dispatch one request, returning updated connection state."""

    authenticated = _same_secret(request.get("token", ""), token)
    if not authenticated:
        return {"status": "error", "error": "unauthorized"}, connection, next_connect, False, False
    operation = request.get("op")
    if operation == "ping":
        return {"status": "ok"}, connection, next_connect, False, True
    if operation == "shutdown":
        return {"status": "ok"}, connection, next_connect, True, True
    if operation != "query":
        return {"status": "error", "error": "unknown operation"}, connection, next_connect, False, True

    now = time.monotonic()
    if connection is None and now >= next_connect:
        try:
            connection = connect()
        except Exception as exc:  # noqa: BLE001, fail-open relay boundary  # BROAD-CATCH: fail-open
            return (
                {"status": "unavailable", "error": type(exc).__name__},
                None,
                now + RETRY_BACKOFF_SECONDS,
                False,
                True,
            )
    if connection is None:
        return (
            {"status": "unavailable", "error": "connection backoff"},
            None,
            next_connect,
            False,
            True,
        )
    try:
        # The client bounds this too. Keeping the child bound makes direct protocol callers safe.
        from .legacy_search import MAX_QUERY_CHARS, _search_connection

        hits = _search_connection(connection, str(request.get("query", ""))[:MAX_QUERY_CHARS], config, options)
        return {"status": "ok", "hits": hits}, connection, next_connect, False, True
    except Exception as exc:  # noqa: BLE001, fail-open relay boundary  # BROAD-CATCH: fail-open
        try:
            connection.close()
        except Exception:  # BROAD-CATCH: cleanup-only
            pass
        return (
            {"status": "unavailable", "error": type(exc).__name__},
            None,
            time.monotonic() + RETRY_BACKOFF_SECONDS,
            False,
            True,
        )


def _write_state_if_owned(path: Path, state: RelayState, token: str) -> None:
    """Persist heartbeat state only while this helper still owns the tokenized state path."""

    try:
        with _state_lock(path):
            current = _read(path)
            if (
                current
                and current.get("token") == token
                and int(current.get("pid", 0) or 0) == os.getpid()
            ):
                _atomic_write(path, state)
    except RelayUnavailable:
        pass


def _cleanup_owned_state(path: Path, token: str) -> None:
    """Remove owned state and leave PID-bearing markers for the caller confirming exit."""

    try:
        with _state_lock(path):
            current = _read(path)
            if (
                current
                and current.get("token") == token
                and int(current.get("pid", 0) or 0) == os.getpid()
            ):
                path.unlink(missing_ok=True)
            marker = _read(_stop_marker_path(path))
            if marker and marker.get("token") == token and "pid" not in marker:
                _stop_marker_path(path).unlink(missing_ok=True)
    except RelayUnavailable:
        pass


def _publish_startup_state(path: Path, state: RelayState, token: str) -> bool:
    """Publish the listening endpoint only while the claimed token still owns the path."""

    try:
        with _state_lock(path):
            current = _read(path)
            stopping = _read(_stop_marker_path(path))
            if (
                not current
                or current.get("token") != token
                or (isinstance(stopping, dict) and stopping.get("token") == token)
            ):
                return False
            _atomic_write(path, state)
            return True
    except RelayUnavailable:
        return False


def _token_digest(token: str) -> str:
    """Name a relay token without revealing it.

    The spawning hook passes this on the child's command line, which other local users can read
    (``/proc/<pid>/cmdline`` on Linux), so the token itself must never appear there.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _record_startup_pid(path: Path, claim: RelayState) -> RelayState | None:
    """Record the child before config can block endpoint publication."""

    try:
        with _state_lock(path):
            current = _read(path)
            if (
                not current
                or current.get("version") != _STARTUP_STATE_VERSION
                or current.get("token") != claim.get("token")
                or current.get("fingerprint") != claim.get("fingerprint")
            ):
                return None
            pid = os.getpid()
            if current.get("pid") == pid:
                return current
            if current.get("pid") != _UNRESOLVED_STARTUP_PID or current.get("port"):
                return None
            published: RelayState = {**current, "pid": pid}
            _atomic_write(path, published)
            return published
    except (OSError, RelayUnavailable):
        return None


def _startup_state(
    state_path_value: Path, expected_token_digest: str | None
) -> tuple[RelayState, dict[str, Any], dict[str, Any]] | None:
    """The claimed state, hook config and query options, or None when this child must not serve."""
    state = _read(state_path_value)
    if not state or not state.get("token"):
        return None
    if expected_token_digest is not None and not hmac.compare_digest(
        _token_digest(str(state["token"])), expected_token_digest
    ):
        return None
    if state.get("version") == _STARTUP_STATE_VERSION and state.get("pid") == _UNRESOLVED_STARTUP_PID:
        if expected_token_digest is None:
            return None
        state = _record_startup_pid(state_path_value, state)
        if state is None:
            return None
    config = load_config()
    if not config.get("dsn"):
        return None
    from .legacy_search import settings

    options = settings(config)
    # These non-secret query settings were approved by the parent. Callers may supply
    # explicit options without writing them into the machine's global hook config.
    startup_options = state.get("options")
    if isinstance(startup_options, dict):
        options = {**options, "k": startup_options["k"],
                   "connect_timeout": startup_options["connect_timeout"]}
    if state.get("fingerprint") != _fingerprint(config, options):
        return None
    return state, config, options


def _accept_client(listener: socket.socket, pending: dict[socket.socket, _Handshake]) -> None:
    """Accept one waiting client into the handshake table, or close it when the table is full."""
    try:
        incoming, _ = listener.accept()
    except (BlockingIOError, ConnectionAbortedError):
        return
    if len(pending) >= MAX_PENDING_HANDSHAKES:
        incoming.close()
    else:
        incoming.setblocking(False)
        pending[incoming] = _Handshake(time.monotonic() + HANDSHAKE_TIMEOUT_SECONDS)


def _should_stop(state_path_value: Path, state: RelayState, token: str) -> bool:
    """Whether the state is gone, this token was told to stop, or the helper sat idle too long."""
    if not state_path_value.exists():
        return True
    stopping = _read(_stop_marker_path(state_path_value))
    if isinstance(stopping, dict) and stopping.get("token") == token:
        return True
    if time.time() - float(state.get("last_used", state.get("created_at", time.time()))) > IDLE_TIMEOUT_SECONDS:
        return True
    return False


def _expire_handshakes(pending: dict[socket.socket, _Handshake], now: float) -> None:
    """Close every client whose handshake deadline has passed."""
    for client, handshake in list(pending.items()):
        if handshake.deadline <= now:
            del pending[client]
            client.close()


def _serve(state_path_value: Path, expected_token_digest: str | None = None) -> int:
    """Run the child process.  It owns the socket and one PostgreSQL connection.

    ``expected_token_digest`` names the token this child was spawned for. A child that starts
    late, after its spawner timed out and another hook wrote a replacement state, must exit rather
    than adopt the replacement's token and serve under it.
    """

    started = _startup_state(state_path_value, expected_token_digest)
    if started is None:
        return 0
    state, config, options = started
    token = str(state["token"])
    connection: ConnectionLike | None = None
    next_connect = 0.0

    def connect() -> ConnectionLike:
        import psycopg

        from .legacy_search import tenant_option

        return psycopg.connect(
            str(config["dsn"]),
            autocommit=True,
            connect_timeout=options["connect_timeout"],
            # Below the client's REQUEST_TIMEOUT_SECONDS, so a slow query ends here as an error
            # the helper answers, instead of timing the client out and retiring a healthy helper.
            options=f"-c statement_timeout={int(RELAY_STATEMENT_TIMEOUT_SECONDS * 1000)}ms "
            f"{tenant_option(str(config.get('tenant', 'default')))}",
        )

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    listener.settimeout(1.0)
    state = {**state, "host": "127.0.0.1", "port": listener.getsockname()[1], "pid": os.getpid()}
    if not _publish_startup_state(state_path_value, state, token):
        listener.close()
        return 0
    stop_requested = False
    listener.setblocking(False)
    pending: dict[socket.socket, _Handshake] = {}

    try:
        while not stop_requested:
            if _should_stop(state_path_value, state, token):
                break
            now = time.monotonic()
            _expire_handshakes(pending, now)
            wait = min((handshake.deadline - now for handshake in pending.values()), default=1.0)
            ready, _, _ = select([listener, *pending], [], [], min(wait, 1.0))
            for client in ready:
                if client is listener:
                    _accept_client(listener, pending)
                    continue
                handshake = pending[client]
                try:
                    if time.monotonic() >= handshake.deadline:
                        raise ValueError("relay handshake expired")
                    request = _read_request(client, handshake)
                    if request is None:
                        continue
                    if not handshake.greeted and request.get("op") == "hello":
                        # The proof exchange does not reset the absolute handshake deadline.
                        nonce = str(request.get("nonce", ""))[:256]
                        client.sendall((json.dumps({"proof": _server_proof(token, nonce)}) + "\n").encode())
                        handshake.greeted = True
                        continue
                except (OSError, ValueError, RecursionError):
                    del pending[client]
                    client.close()
                    continue
                del pending[client]
                with client:
                    dispatch_started = time.monotonic()
                    authenticated = False
                    try:
                        response, connection, next_connect, stop_requested, authenticated = _handle_request(
                            request, token, connection, next_connect, config, options, connect
                        )
                    except Exception as exc:  # BROAD-CATCH: error-translation
                        response = {"status": "error", "error": type(exc).__name__}
                    stopping = _read(_stop_marker_path(state_path_value))
                    if isinstance(stopping, dict) and stopping.get("token") == token:
                        stop_requested = True
                    if authenticated and not stop_requested:
                        state["last_used"] = time.time()
                        if request.get("op") == "query":
                            _write_state_if_owned(state_path_value, state, token)
                    try:
                        client.settimeout(REQUEST_TIMEOUT_SECONDS)
                        client.sendall((json.dumps(response, separators=(",", ":")) + "\n").encode())
                    except OSError:
                        pass
                    if authenticated:
                        # Clients cannot progress while an authenticated query owns the connection.
                        elapsed = time.monotonic() - dispatch_started
                        for waiting in pending.values():
                            waiting.deadline += elapsed
                if stop_requested:
                    break
    finally:
        for client in pending:
            client.close()
        if connection is not None:
            try:
                connection.close()
            except Exception:  # BROAD-CATCH: cleanup-only
                pass
        listener.close()
        _cleanup_owned_state(state_path_value, token)
    return 0


def _reap_exit_receipts(path: Path) -> None:
    if path.parent != claude_config_home() / STATE_DIR_NAME:
        return
    deadline = time.monotonic() + EXIT_REAP_SECONDS
    removed = 0
    try:
        with os.scandir(path.parent) as entries:
            for entry in entries:
                if removed >= EXIT_REAP_LIMIT or time.monotonic() >= deadline:
                    break
                marker = Path(entry.path)
                if not marker.match(f"{STATE_PREFIX}*.json.*.exit"):
                    continue
                owner = marker.with_name(marker.name.rsplit(".", 2)[0])
                try:
                    receipt = _read(marker, strict=True)
                    if receipt is not None and _wait_for_stop_receipt(
                        owner, marker, receipt, deadline, blocking=False,
                    ):
                        removed += 1
                except (OSError, RelayUnavailable):
                    continue
    except OSError:
        return


def main(argv: list[str] | None = None) -> int:
    """Run the detached relay child for the state file supplied by ``--state``.

    The process is intentionally silent and returns zero even when startup fails, because the
    caller is a best-effort hook and must never turn relay infrastructure into a client failure.
    """

    args = list(sys.argv[1:] if argv is None else argv)
    if "--state" not in args:
        return 0
    try:
        path = Path(args[args.index("--state") + 1])
        digest = (
            args[args.index("--token-digest") + 1] if "--token-digest" in args else None
        )
        try:
            return _serve(path, digest)
        finally:
            _reap_exit_receipts(path)
    except Exception:  # BROAD-CATCH: fail-open
        return 0


__all__ = [
    "RelayServiceUnavailable",
    "RelayUnavailable",
    "main",
    "search",
    "state_path",
    "stop",
    "stop_all",
]
