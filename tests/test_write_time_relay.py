"""Unit tests for the session relay boundary.

These tests do not open PostgreSQL.  The live transport benchmark and the hook tests cover the
database query and fail-open paths separately; this file pins token use, state isolation, and
restart behavior of the local process boundary.
"""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from recall_hooks import relay


def test_state_names_are_stable_and_do_not_include_the_session_id(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    first = relay.state_path("session/with secrets")
    second = relay.state_path("session/with secrets")
    assert first == second
    assert "session" not in first.name
    assert first.parent == tmp_path / relay.STATE_DIR_NAME


def test_endpoint_must_be_loopback_before_any_socket_is_opened(monkeypatch):
    def unexpected_socket(*args, **kwargs):
        raise AssertionError("a non-loopback endpoint must be rejected before connect")

    monkeypatch.setattr(relay.socket, "create_connection", unexpected_socket)
    with pytest.raises(relay.RelayUnavailable, match="loopback"):
        relay._endpoint_request({"host": "192.0.2.1", "port": 1234}, {"op": "ping"})
    with pytest.raises(relay.RelayUnavailable, match="loopback"):
        relay._endpoint_request({"host": "127.0.0.1", "port": 65536}, {"op": "ping"})


def test_stop_state_waits_for_the_owned_helper_before_removing_state(monkeypatch, tmp_path):
    path = tmp_path / "relay.json"
    state = {"host": "127.0.0.1", "port": 1234, "pid": 42, "token": "token"}
    path.write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args: (_ for _ in ()).throw(OSError()))
    alive = iter([True, True, False])
    monkeypatch.setattr(relay, "_pid_alive", lambda _pid: next(alive))
    assert relay._stop_state(path, state) is True
    assert not path.exists()
    assert not relay._stop_marker_path(path).exists()



@pytest.mark.parametrize("port", [0, 1234], ids=["starting", "ready"])
def test_deadline_stop_preserves_known_relay_exit(monkeypatch, tmp_path, port):
    """red_proofs.toml#relay-retirement-loses-known-pid"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    path = relay.state_path("session")
    state = {**relay._initial_state("token", "fingerprint"), "pid": 42, "port": port}
    relay._atomic_write(path, state)
    live = {42}
    monkeypatch.setattr(relay, "_pid_alive", live.__contains__)
    monkeypatch.setattr(relay, "_wait_for_exit", lambda pid, **_kwargs: pid not in live)

    relay.stop("session", deadline=time.monotonic() + 1)

    marker = relay._stop_marker_path(path)
    assert relay._read(marker) == {"token": "token", "pid": 42}
    assert relay._should_stop(path, state, "token")
    relay._cleanup_owned_state(path, "token")
    if port:
        assert relay.stop_all() is False
        live.clear()
        assert relay.stop_all() is True
        assert not marker.exists()


def test_deadline_stop_keeps_claim_if_retirement_marker_write_fails(monkeypatch, tmp_path):
    """red_proofs.toml#relay-retirement-drops-claim-on-marker-write-error"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    path = relay.state_path("session")
    state = {"token": "token", "pid": 42, "port": 1234}
    relay._atomic_write(path, state)

    def deny_write(_path, _state):
        raise OSError("cannot write exit record")

    monkeypatch.setattr(relay, "_pid_alive", lambda pid: pid == 42)
    monkeypatch.setattr(relay, "_atomic_write", deny_write)
    relay.stop("session", deadline=time.monotonic() + 1)

    assert relay._read(path) == state


@pytest.mark.parametrize("older_pid", [101, None], ids=["live", "unknown"])
def test_deadline_stop_preserves_other_generation_marker(monkeypatch, tmp_path, older_pid):
    """red_proofs.toml#relay-retirement-overwrites-other-generation"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    path = relay.state_path("session")
    marker = relay._stop_marker_path(path)
    older = {"token": "older", "pid": older_pid} if older_pid is not None else {"token": "older"}
    current = {"token": "current", "pid": 102, "port": 1234}
    relay._atomic_write(path, current)
    relay._atomic_write(marker, older)
    live = {101, 102}
    monkeypatch.setattr(relay, "_pid_alive", live.__contains__)

    relay.stop("session", deadline=time.monotonic() + 1)

    assert relay._read(marker) == older
    assert relay._read(path) == current
    if older_pid is not None:
        live.remove(older_pid)
        relay.stop("session", deadline=time.monotonic() + 1)
        assert not path.exists()
        assert relay._read(marker) == {"token": "current", "pid": 102}


def test_start_timeout_preserves_other_generation_marker(monkeypatch, tmp_path):
    """red_proofs.toml#relay-timeout-overwrites-other-generation"""
    path = tmp_path / "relay.json"
    marker = relay._stop_marker_path(path)
    older = {"pid": 101, "token": "older"}
    current = {**relay._initial_state("current", "fingerprint"), "pid": 102}
    relay._atomic_write(marker, older)
    relay._atomic_write(path, current)
    monkeypatch.setattr(relay, "_pid_alive", lambda pid: pid in {101, 102})
    child = SimpleNamespace(pid=102, poll=lambda: None)

    with pytest.raises(relay.RelayUnavailable, match="did not become ready"):
        relay._spawn(path, "current", "fingerprint", deadline=time.monotonic(), child=child)

    assert relay._read(marker) == older
    assert relay._read(path) == current



def test_uninstall_rechecks_retired_receipts_after_legacy_helper_removes_signal(monkeypatch, tmp_path):
    """red_proofs.toml#relay-retirement-legacy-cleanup-loses-exit-receipt"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    path = relay.state_path("retiring")
    marker = relay._stop_marker_path(path)
    relay._atomic_write(path, {"token": "token", "pid": 42, "port": 1234})
    live = {42}
    monkeypatch.setattr(relay, "_pid_alive", live.__contains__)
    monkeypatch.setattr(relay, "_wait_for_exit", lambda pid, **_kwargs: pid not in live)
    stop_state = relay._stop_state

    def retire_before_read(target, **kwargs):
        relay.stop("retiring", deadline=time.monotonic() + 1)
        marker.unlink(missing_ok=True)
        return stop_state(target, **kwargs)

    def unexpected_endpoint(*_args, **_kwargs):
        pytest.fail("the synthetic stop must not open a socket")

    monkeypatch.setattr(relay, "_stop_state", retire_before_read)
    monkeypatch.setattr(relay, "_endpoint_request", unexpected_endpoint)

    assert relay.stop_all() is False

    live.clear()
    assert relay.stop_all() is True
    assert not list(path.parent.iterdir())


def test_detached_relay_reaps_exited_receipts_only(monkeypatch, tmp_path):
    """red_proofs.toml#relay-finalization-skips-exited-receipts"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    current = relay.state_path("finalizing")

    def saved_exit(session, pid):
        path = relay.state_path(session)
        marker = relay._exit_receipt_path(path, session)
        relay._atomic_write(marker, {"token": session, "pid": pid})
        return path, marker

    busy_path, busy = saved_exit("busy", 101)
    _, live = saved_exit("live", 102)
    _, unknown = saved_exit("unknown", None)
    discarded_path, discarded = saved_exit("discarded", 103)
    legacy = relay._stop_marker_path(discarded_path)
    relay._atomic_write(legacy, {"token": "discarded", "pid": 103})
    relay._lock_path(busy_path).write_text("101", encoding="ascii")

    def serve(_path, _digest):
        assert discarded.exists()
        assert legacy.exists()
        return 0

    def unexpected_wait(_seconds):
        pytest.fail("receipt housekeeping must never wait for another session")

    monkeypatch.setattr(relay, "_serve", serve)
    monkeypatch.setattr(relay, "_pid_alive", lambda pid: pid == 102)
    monkeypatch.setattr(relay.time, "sleep", unexpected_wait)

    assert relay.main(["--state", str(current)]) == 0
    assert not discarded.exists()
    assert not legacy.exists()
    assert all(marker.exists() for marker in (busy, live, unknown))


def test_uninstall_retry_shares_relay_exit_polling_window(monkeypatch, tmp_path):
    """red_proofs.toml#uninstaller-restarts-polling-for-each-retained-relay"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    directory = tmp_path / relay.STATE_DIR_NAME
    markers = tuple(relay._stop_marker_path(directory / f"relay-{pid}.json") for pid in (101, 102, 103))
    for pid, marker in zip((101, 102, 103), markers, strict=True):
        relay._atomic_write(marker, {"pid": pid, "token": f"pending-{pid}"})
    fresh = directory / "relay-104.json"
    relay._atomic_write(fresh, {"pid": 104, "token": "fresh"})

    now = 0.0
    first_probes: dict[int, float] = {}

    def sleep(seconds):
        nonlocal now
        now += seconds

    def pid_alive(pid):
        first_probes.setdefault(pid, now)
        if pid == 104:
            return now < 1.5 * relay.STOP_WAIT_SECONDS
        return pid in {101, 102}

    monkeypatch.setattr(relay, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(relay, "_pid_alive", pid_alive)

    assert relay.stop_all() is False

    assert first_probes.keys() == {101, 102, 103, 104}
    assert [first_probes[pid] for pid in (102, 103, 104)] == pytest.approx([relay.STOP_WAIT_SECONDS] * 3)
    assert all(marker.exists() for marker in markers[:2])
    assert not markers[2].exists()
    assert not fresh.exists()
    assert not relay._stop_marker_path(fresh).exists()


def test_uninstall_signals_the_current_relay_and_keeps_both_exit_records(monkeypatch, tmp_path):
    """red_proofs.toml#relay-uninstall-stops-overlapping-generations"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    path = relay.state_path("overlapping")
    marker = relay._stop_marker_path(path)
    older = {"pid": 101, "token": "older"}
    current = {"host": "127.0.0.1", "port": 1234, "pid": 102, "token": "current"}
    relay._atomic_write(marker, older)
    relay._atomic_write(path, current)
    live = {101, 102}
    stopped = []
    checked = []

    def request_shutdown(state, request):
        assert json.loads(marker.read_text(encoding="utf-8")) == older
        stopped.append((state["pid"], request))

    def wait_for_exit(pid, *, deadline=None):
        checked.append((pid, deadline))
        return pid not in live

    monkeypatch.setattr(relay, "_pid_alive", live.__contains__)
    monkeypatch.setattr(relay, "_endpoint_request", request_shutdown)
    monkeypatch.setattr(relay, "_wait_for_exit", wait_for_exit)

    assert relay._should_stop(path, older, "older")
    assert relay.stop_all() is False
    assert stopped == [(102, {"op": "shutdown", "token": "current"})]
    assert {pid for pid, _ in checked} == {101, 102}
    assert {deadline for _, deadline in checked} == {checked[0][1]}
    assert checked[0][1] is not None
    assert not path.exists()
    assert json.loads(marker.read_text(encoding="utf-8")) == older

    live.remove(101)
    assert relay.stop_all() is False
    assert not marker.exists()
    assert not path.exists()
    assert len(stopped) == 1

    live.remove(102)
    assert relay.stop_all() is True
    assert not list(path.parent.iterdir())


def test_uninstall_keeps_the_current_claim_when_its_exit_record_cannot_be_written(
    monkeypatch, tmp_path,
):
    """red_proofs.toml#relay-uninstall-stops-overlapping-generations"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    path = relay.state_path("overlapping")
    marker = relay._stop_marker_path(path)
    older = {"pid": 101, "token": "older"}
    current = {"host": "127.0.0.1", "port": 1234, "pid": 102, "token": "current"}
    relay._atomic_write(marker, older)
    relay._atomic_write(path, current)
    attempts = []
    requests = []

    def deny_write(_path, state):
        attempts.append(state["pid"])
        raise OSError("cannot write exit record")

    monkeypatch.setattr(relay, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(relay, "_wait_for_exit", lambda _pid, **_kwargs: False)
    monkeypatch.setattr(relay, "_endpoint_request", lambda *args: requests.append(args))
    monkeypatch.setattr(relay, "_atomic_write", deny_write)

    assert relay.stop_all() is False
    assert attempts == [102]
    assert requests == []
    assert json.loads(path.read_text(encoding="utf-8")) == current
    assert json.loads(marker.read_text(encoding="utf-8")) == older


def test_uninstall_cancels_an_unlaunched_relay_claim(monkeypatch, tmp_path):
    """red_proofs.toml#relay-spawn-ignores-cancelled-reservation"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 0.0)
    launches = []

    def launch(*args, **_kwargs):
        launches.append(args)
        return SimpleNamespace(pid=42, poll=lambda: None)

    monkeypatch.setattr(relay.subprocess, "Popen", launch)
    path = relay.state_path("session")
    relay._atomic_write(path, relay._initial_state("token", "fingerprint"))

    assert relay.stop_all() is True
    with pytest.raises(relay.RelayUnavailable):
        relay._spawn(path, "token", "fingerprint", initialize=False)

    assert launches == []


def test_uninstall_confirms_an_older_exit_after_canceling_a_reservation(monkeypatch, tmp_path):
    """red_proofs.toml#relay-uninstall-skips-older-exit-after-reservation-cancel"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    path = relay.state_path("overlapping")
    marker = relay._stop_marker_path(path)
    relay._atomic_write(marker, {"pid": 101, "token": "older"})
    relay._atomic_write(path, relay._initial_state("unlaunched", "fingerprint"))
    checked = []

    def wait_for_exit(pid, *, deadline=None):
        assert not relay._lock_path(path).exists()
        checked.append(pid)
        return pid == 101

    monkeypatch.setattr(relay, "_pid_alive", lambda _pid: False)
    monkeypatch.setattr(relay, "_wait_for_exit", wait_for_exit)

    assert relay.stop_all() is True
    assert checked == [101]
    assert not path.exists()
    assert not marker.exists()


def test_uninstall_waits_for_a_relay_before_endpoint_publication(monkeypatch, tmp_path):
    """red_proofs.toml#relay-spawn-discards-the-child-pid"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(relay.subprocess, "Popen", lambda *_args, **_kwargs: SimpleNamespace(pid=42, poll=lambda: None))
    now = 10.0
    live = {42}
    stops = []
    waited = []

    def wait_for_exit(pid, *, deadline=None):
        waited.append(pid)
        return pid not in live

    def between_launch_and_endpoint(_seconds):
        nonlocal now
        stops.append(relay.stop_all())
        now += 1.0

    monkeypatch.setattr(relay.time, "monotonic", lambda: now)
    monkeypatch.setattr(relay.time, "sleep", between_launch_and_endpoint)
    monkeypatch.setattr(relay, "_wait_for_exit", wait_for_exit)
    path = relay.state_path("session")

    with pytest.raises(relay.RelayUnavailable):
        relay._spawn(path, "token", "fingerprint")

    assert stops == [False]
    assert waited == [42]
    live.clear()
    assert relay.stop_all() is True
    assert waited == [42, 42]


def test_failed_process_creation_releases_its_relay_reservation(monkeypatch, tmp_path):
    """red_proofs.toml#relay-spawn-error-keeps-an-unstarted-reservation"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 0.0)
    launches = 0

    def launch(*_args, **_kwargs):
        nonlocal launches
        launches += 1
        if launches == 1:
            raise OSError(errno.EMFILE, "synthetic descriptor exhaustion")
        return SimpleNamespace(pid=42, poll=lambda: 0)

    monkeypatch.setattr(relay.subprocess, "Popen", launch)
    path = relay.state_path("session")
    with pytest.raises(OSError, match="synthetic descriptor exhaustion"):
        relay._spawn(path, "token", "fingerprint")

    assert not path.exists()
    assert relay.stop_all() is True
    with pytest.raises(relay.RelayUnavailable, match="did not become ready"):
        relay._spawn(path, "retry", "fingerprint")
    assert launches == 2
    assert not path.exists()


@pytest.mark.parametrize(
    "error_number",
    [pytest.param(errno.EAGAIN, id="EAGAIN"), pytest.param(errno.ENOMEM, id="ENOMEM")],
)
def test_refused_process_creation_allows_same_session_to_launch_again(monkeypatch, tmp_path, error_number):
    """red_proofs.toml#relay-spawn-resource-refusal-keeps-reservation"""
    monkeypatch.setenv("RECALL_HOOK_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 0.0)
    config = {"dsn": "postgresql://127.0.0.1:1/db"}
    options = {"k": 5, "connect_timeout": 2.0}
    relay._atomic_write(relay.config_path(), config)
    launches = 0

    def launch(*_args, **_kwargs):
        nonlocal launches
        launches += 1
        if launches == 1:
            raise OSError(error_number, "synthetic process creation refusal")
        return SimpleNamespace(pid=42, poll=lambda: 0)

    monkeypatch.setattr(relay.subprocess, "Popen", launch)
    with pytest.raises(OSError, match="synthetic process creation refusal"):
        relay._ensure("session", config, options)

    with pytest.raises(relay.RelayUnavailable):
        relay._ensure("session", config, options)

    assert launches == 2
    assert not relay.state_path("session").exists()


def test_ambiguous_process_creation_error_keeps_relay_shutdown_unconfirmed(monkeypatch, tmp_path):
    """red_proofs.toml#relay-spawn-ambiguous-error-confirms-unlaunched"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)

    def launch(*_args, **_kwargs):
        raise OSError(errno.EIO, "synthetic exec-reporting I/O error")

    monkeypatch.setattr(relay.subprocess, "Popen", launch)
    path = relay.state_path("session")
    with pytest.raises(OSError, match="synthetic exec-reporting I/O error"):
        relay._spawn(path, "token", "fingerprint")

    assert relay.stop_all() is False
    assert path.exists()


def test_uninstall_refuses_a_relay_whose_started_pid_could_not_be_saved(monkeypatch, tmp_path):
    """red_proofs.toml#relay-unresolved-startup-is-treated-as-unlaunched"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(relay.subprocess, "Popen", lambda *_args, **_kwargs: SimpleNamespace(pid=42, poll=lambda: None))
    original_write = relay._atomic_write

    def write(path, document):
        if document.get("pid") == 42:
            raise PermissionError("synthetic PID publication failure")
        original_write(path, document)

    monkeypatch.setattr(relay, "_atomic_write", write)
    path = relay.state_path("session")
    with pytest.raises((OSError, relay.RelayUnavailable)):
        relay._spawn(path, "token", "fingerprint")

    assert relay.stop_all() is False
    assert path.exists()


def test_started_child_records_pid_before_its_removed_config_is_loaded(monkeypatch, tmp_path):
    """red_proofs.toml#relay-child-exits-before-confirming-started-pid"""
    monkeypatch.setattr(relay, "claude_config_home", lambda: tmp_path)
    monkeypatch.setattr(relay, "os", SimpleNamespace(**(vars(relay.os) | {"getpid": lambda: 42})))
    monkeypatch.setattr(relay.subprocess, "Popen", lambda *_args, **_kwargs: SimpleNamespace(pid=42, poll=lambda: None))
    original_write = relay._atomic_write
    parent_write_failed = False
    waited = []

    def write(path, document):
        nonlocal parent_write_failed
        if document.get("pid") == 42 and not parent_write_failed:
            parent_write_failed = True
            raise PermissionError("transient launcher PID write failure")
        original_write(path, document)

    def wait_for_exit(pid):
        waited.append(pid)
        return pid == 42

    monkeypatch.setattr(relay, "_atomic_write", write)
    monkeypatch.setattr(relay, "_wait_for_exit", wait_for_exit)
    path = relay.state_path("session")
    with pytest.raises(PermissionError, match="transient launcher PID write failure"):
        relay._spawn(path, "token", "fingerprint")

    assert relay.stop_all() is False
    assert waited == []
    monkeypatch.setattr(relay, "load_config", lambda: {})
    assert relay._serve(path, relay._token_digest("other-token")) == 0
    assert relay._read(path)["pid"] != 42
    assert relay._serve(path, relay._token_digest("token")) == 0

    assert relay.stop_all() is True
    assert waited == [42]
    assert not path.exists()
    assert not relay._stop_marker_path(path).exists()


def test_start_timeout_discards_an_already_exited_child(monkeypatch, tmp_path):
    """red_proofs.toml#relay-timeout-keeps-an-already-exited-child"""
    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(relay.subprocess, "Popen", lambda *_args, **_kwargs: SimpleNamespace(pid=42, poll=lambda: 0))
    path = tmp_path / "relay.json"

    with pytest.raises(relay.RelayUnavailable, match="did not become ready"):
        relay._spawn(path, "token", "fingerprint")

    assert not path.exists()
    assert not relay._stop_marker_path(path).exists()


def test_start_timeout_leaves_abort_marker_for_a_detached_child(monkeypatch, tmp_path):
    """red_proofs.toml#relay-timeout-loses-a-started-child"""
    path = tmp_path / "relay.json"
    popen_args = {}
    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 0.01)

    def fake_popen(*args, **_kwargs):
        popen_args["args"] = args
        return SimpleNamespace(pid=42, poll=lambda: None)

    monkeypatch.setattr(relay.subprocess, "Popen", fake_popen)
    with pytest.raises(relay.RelayUnavailable, match="did not become ready"):
        relay._spawn(path, "token", "fingerprint")
    assert popen_args["args"][0][-2:] == ["--token-digest", relay._token_digest("token")]
    assert "token" not in popen_args["args"][0][:-1]
    assert not path.exists()
    marker = relay._read(relay._stop_marker_path(path))
    assert marker == {"token": "token", "pid": 42}


def test_start_timeout_does_not_remove_replacement_state(monkeypatch, tmp_path):
    path = tmp_path / "relay.json"
    replacement = {"token": "replacement", "fingerprint": "new", "port": 1234}
    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(relay.subprocess, "Popen", lambda *_args, **_kwargs: SimpleNamespace(pid=42, poll=lambda: None))

    class TakeoverLock:
        def __enter__(self):
            if path.exists():
                relay._atomic_write(path, replacement)
            return None

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(relay, "_state_lock", lambda *_args, **_kwargs: TakeoverLock())
    with pytest.raises(relay.RelayUnavailable, match="did not become ready"):
        relay._spawn(path, "token", "fingerprint")
    assert relay._read(path) == replacement


def test_delayed_child_cannot_adopt_a_replacement_token(monkeypatch, tmp_path):
    """A child spawned for one token must exit if the state now names another.

    Failure mode: the spawner times out, a second hook writes a replacement state, and the late
    child adopts the replacement's token and serves under it.

    The guard sits on ``load_config``, the first step past the token check. An earlier version
    guarded only ``socket.socket`` and passed with the fix removed, because without a DSN in the
    config ``_serve`` returns before it opens a socket. Proof record: mutating the digest
    comparison in ``relay._serve`` to always match makes this node fail with this
    ``AssertionError``; it passes with the comparison restored.
    """
    path = tmp_path / "relay.json"
    path.write_text(json.dumps({"token": "replacement"}), encoding="utf-8")

    def unexpected(*args, **kwargs):
        raise AssertionError("a stale child must exit before loading config or opening a socket")

    monkeypatch.setattr(relay, "load_config", unexpected)
    monkeypatch.setattr(relay.socket, "socket", unexpected)
    assert relay._serve(path, relay._token_digest("original")) == 0


def test_child_spawned_for_the_current_token_proceeds_to_serve(monkeypatch, tmp_path):
    """The digest check must not refuse the child the state was written for.

    Proof record: mutating the digest comparison in ``relay._serve`` to never match makes this
    node fail, because ``_serve`` returns 0 before reaching ``load_config``.
    """
    path = tmp_path / "relay.json"
    path.write_text(json.dumps({"token": "current"}), encoding="utf-8")

    class Reached(Exception):
        pass

    def reached():
        raise Reached

    monkeypatch.setattr(relay, "load_config", reached)
    with pytest.raises(Reached):
        relay._serve(path, relay._token_digest("current"))


def test_stop_does_not_remove_replacement_stop_marker(monkeypatch, tmp_path):
    path = tmp_path / "relay.json"
    state = {"host": "127.0.0.1", "port": 0, "pid": 42, "token": "old"}
    replacement = {"host": "127.0.0.1", "port": 1234, "pid": 43, "token": "new"}
    path.write_text(json.dumps(state), encoding="utf-8")

    def wait_for_exit(_pid):
        relay._atomic_write(path, replacement)
        relay._atomic_write(relay._stop_marker_path(path), {"token": "new"})
        return True

    monkeypatch.setattr(relay, "_wait_for_exit", wait_for_exit)
    assert relay._stop_state(path, state) is True
    assert relay._read(path) == replacement
    assert relay._read(relay._stop_marker_path(path)) == {"token": "new"}


def test_search_uses_authenticated_query_and_returns_typed_hits(monkeypatch, tmp_path):
    state_path = tmp_path / "relay.json"
    state = {"host": "127.0.0.1", "port": 1234, "token": "secret"}
    calls: list[dict] = []
    monkeypatch.setattr(relay, "_ensure", lambda *args: (state_path, state))
    monkeypatch.setattr(
        relay,
        "_endpoint_request",
        lambda _state, message, **_kwargs: calls.append(message) or {
            "status": "ok",
            "hits": [["memo.md", "text", "0.75"]],
        },
    )
    rows = relay.search("session-1", "draft", {"dsn": "dsn"}, {"k": 5, "connect_timeout": 2})
    assert rows == [("memo.md", "text", 0.75, None)]
    assert calls == [{"op": "query", "token": "secret", "query": "draft"}]


def test_a_relay_from_before_the_upgrade_still_answers(monkeypatch, tmp_path):
    """Invariant: a three item row, which a helper started before the upgrade sends, is a hit
    without a scope; a fourth item is the scope when it is text, and no scope when it is not.

    Red proof: `red_proofs.toml#rule-scope-write-hook-lost-by-the-relay`,
    `red_proofs.toml#rule-scope-write-hook-non-string-served` and
    `red_proofs.toml#rule-scope-write-hook-old-relay-hits-dropped`.
    """
    state = {"host": "127.0.0.1", "port": 1234, "token": "secret"}
    fourth = [[], ["This repo only."], [None], [""], [7], [["This repo only."]], [{"a": "b"}]]
    monkeypatch.setattr(relay, "_ensure", lambda *args: (tmp_path / "relay.json", state))
    monkeypatch.setattr(
        relay,
        "_endpoint_request",
        lambda *_args, **_kwargs: {"status": "ok", "hits": [["memo.md", "text", 0.75, *item] for item in fourth]},
    )

    rows = relay.search("session-1", "draft", {"dsn": "dsn"}, {"k": 5, "connect_timeout": 2})

    assert [row[:3] for row in rows] == [("memo.md", "text", 0.75)] * len(fourth)
    assert [row[3:] for row in rows] == [(None,), ("This repo only.",)] + [(None,)] * 5


def test_search_bounds_query_payload_before_serializing(monkeypatch, tmp_path):
    state = {"host": "127.0.0.1", "port": 1234, "token": "secret"}
    seen: list[dict] = []
    monkeypatch.setattr(relay, "_ensure", lambda *args: (tmp_path / "relay.json", state))
    monkeypatch.setattr(
        relay,
        "_endpoint_request",
        lambda _state, message, **_kwargs: seen.append(message) or {"status": "ok", "hits": []},
    )
    relay.search("session-1", "x" * 5000, {"dsn": "dsn"}, {"k": 5, "connect_timeout": 2})
    assert len(seen[0]["query"]) == 4096


def test_crashed_relay_is_restarted_once(monkeypatch, tmp_path):
    first = {"host": "127.0.0.1", "port": 1234, "token": "old"}
    second = {"host": "127.0.0.1", "port": 5678, "token": "new"}
    states = iter([(tmp_path / "relay.json", first), (tmp_path / "relay.json", second)])
    calls: list[dict] = []
    stopped: list[Path] = []
    monkeypatch.setattr(relay, "_ensure", lambda *args: next(states))
    monkeypatch.setattr(relay, "_retire_state", lambda path, state=None, **_kwargs: stopped.append(path))

    def request(state, message, **_kwargs):
        calls.append({"port": state["port"], **message})
        if state["token"] == "old":
            raise OSError("broken pipe")
        return {"status": "ok", "hits": []}

    monkeypatch.setattr(relay, "_endpoint_request", request)
    assert relay.search("session-1", "draft", {"dsn": "dsn"}, {"k": 5, "connect_timeout": 2}) == []
    assert [call["port"] for call in calls] == [1234, 5678]
    assert stopped == [tmp_path / "relay.json"]


def test_transport_eof_during_query_restarts_the_relay(monkeypatch, tmp_path):
    first = {"host": "127.0.0.1", "port": 1234, "token": "old"}
    second = {"host": "127.0.0.1", "port": 5678, "token": "new"}
    states = iter([(tmp_path / "relay.json", first), (tmp_path / "relay.json", second)])
    stopped: list[Path] = []
    monkeypatch.setattr(relay, "_ensure", lambda *args: next(states))
    monkeypatch.setattr(relay, "_retire_state", lambda path, state=None, **_kwargs: stopped.append(path))

    def request(state, message, **_kwargs):
        if state["token"] == "old":
            raise relay.RelayUnavailable("relay closed the connection")
        return {"status": "ok", "hits": []}

    monkeypatch.setattr(relay, "_endpoint_request", request)
    assert relay.search("session-1", "draft", {"dsn": "dsn"}, {"k": 5, "connect_timeout": 2}) == []
    assert stopped == [tmp_path / "relay.json"]


def _publish_test_endpoint(path, token):
    state = relay._read(path)
    assert state is not None and state["token"] == token
    relay._atomic_write(path, {**state, "port": 1234, "pid": 42})
    return SimpleNamespace(pid=42, poll=lambda: None)


@pytest.mark.parametrize("contention", ["held", "released", "first-probe", "handoff"])
def test_cold_relay_config_lock_obeys_the_original_deadline(monkeypatch, tmp_path, contention):
    """red_proofs.toml#relay-config-lock-restarts-the-startup-deadline"""
    from contextlib import contextmanager

    from recall import file_lock

    monkeypatch.setenv("RECALL_HOOK_CONFIG_HOME", str(tmp_path))
    config = {"dsn": "postgresql://127.0.0.1:1/db"}
    options = {"k": 5, "connect_timeout": 2.0}
    path = relay.config_path()
    lock_path = path.with_name(f".{path.name}.relay-launch.lock")
    relay._atomic_write(path, config)
    now = 10.0
    deadline = 11.0
    reads = []
    original_try_lock = file_lock.try_lock
    original_config_lock = relay.config_write_lock

    def config_path_after_setup():
        nonlocal now
        now = 10.6
        return path

    def load_config():
        reads.append(now)
        return config

    @contextmanager
    def config_lock_after_handoff(*args, **kwargs):
        nonlocal now
        with original_config_lock(*args, **kwargs) as acquired:
            assert acquired
            now = deadline
            yield acquired

    with lock_path.open("a+b") as owner:
        busy = contention in {"held", "released"}
        if busy:
            assert original_try_lock(owner)

        def sleep(seconds):
            nonlocal now, busy
            now += seconds
            if contention == "released" and busy:
                file_lock.unlock(owner)
                busy = False

        def try_lock(fh):
            nonlocal now
            acquired = original_try_lock(fh)
            if acquired and contention != "handoff":
                now = deadline
            return acquired

        clock = SimpleNamespace(monotonic=lambda: now, sleep=sleep, time=time.time)
        monkeypatch.setattr(file_lock, "time", clock)
        monkeypatch.setattr(file_lock, "try_lock", try_lock)
        monkeypatch.setattr(relay, "time", clock)
        monkeypatch.setattr(relay, "config_path", config_path_after_setup)
        monkeypatch.setattr(relay, "load_config", load_config)
        if contention == "handoff":
            monkeypatch.setattr(relay, "config_write_lock", config_lock_after_handoff)
        with pytest.raises(relay.RelayUnavailable):
            relay._ensure("session", config, options, deadline=deadline)

    assert now == pytest.approx(deadline), "lock setup must count against the original hook deadline"
    assert reads == [], "an expired relay startup must not read its configuration"
    assert not relay.state_path("session").exists()


def test_expired_relay_start_releases_its_unlaunched_reservation(monkeypatch, tmp_path):
    """red_proofs.toml#relay-expired-start-leaves-unlaunched-reservation"""
    monkeypatch.setenv("RECALL_HOOK_CONFIG_HOME", str(tmp_path))
    config = {"dsn": "postgresql://127.0.0.1:1/db"}
    options = {"k": 5, "connect_timeout": 2.0}
    path = relay.state_path("session")
    relay._atomic_write(relay.config_path(), config)
    now = 10.0
    original_write = relay._atomic_write
    launched = []

    def write(target, state):
        nonlocal now
        original_write(target, state)
        if target == path and state.get("pid") == 0:
            now = 11.0

    def launch(target, token):
        launched.append(target)
        return _publish_test_endpoint(target, token)

    monkeypatch.setattr(relay.time, "monotonic", lambda: now)
    monkeypatch.setattr(relay, "_atomic_write", write)
    monkeypatch.setattr(relay, "_launch_process", launch)
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args, **_kwargs: {"status": "ok"})
    with pytest.raises(relay.RelayUnavailable):
        relay._ensure("session", config, options, deadline=11.0)
    assert not path.exists(), "an expired launch must release its unlaunched reservation"
    assert launched == []

    assert relay._ensure("session", config, options, deadline=12.0)[1]["pid"] == 42
    assert launched == [path]


def test_ensure_replaces_a_ready_relay_with_a_null_pid(monkeypatch, tmp_path):
    """red_proofs.toml#relay-null-pid-breaks-ready-relay-recovery"""
    monkeypatch.setenv("RECALL_HOOK_CONFIG_HOME", str(tmp_path))
    config = {"dsn": "postgresql://127.0.0.1:1/db"}
    options = {"k": 5, "connect_timeout": 2.0}
    path = relay.state_path("session")
    relay._atomic_write(relay.config_path(), config)
    state = relay._initial_state("old", relay._fingerprint(config, options), options)
    relay._atomic_write(path, {**state, "port": 1234, "pid": None})
    monkeypatch.setattr(relay, "_launch_process", _publish_test_endpoint)
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args, **_kwargs: {"status": "ok"})

    result = None
    try:
        result = relay._ensure("session", config, options)[1]
    except TypeError:
        pass

    assert result is not None, "a ready relay with a null PID must be replaced"
    assert result["token"] != "old"
    assert result["pid"] == 42


def test_ensure_serializes_concurrent_first_start(monkeypatch, tmp_path):
    monkeypatch.setenv("RECALL_HOOK_CONFIG_HOME", str(tmp_path))
    relay._atomic_write(tmp_path / "recall-hook.json", {"dsn": "dsn"})
    path = tmp_path / "relay.json"
    monkeypatch.setattr(relay, "state_path", lambda _session_id: path)
    state = {
        "host": "127.0.0.1",
        "port": 1234,
        # A live pid: `_ensure` retires a state whose helper is gone (SEC-005, 2026-11-04), and
        # pid 1 is not this user's process.
        "pid": os.getpid(),
        "token": "token",
        "fingerprint": relay._fingerprint({"dsn": "dsn"}, {"k": 5, "connect_timeout": 2}),
    }
    starts = 0

    def launch(path_value, token):
        nonlocal starts
        starts += 1
        relay._atomic_write(path_value, {**state, "token": token})
        time.sleep(0.05)
        return SimpleNamespace(pid=state["pid"], poll=lambda: None)

    monkeypatch.setattr(relay, "_launch_process", launch)
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args, **_kwargs: {"status": "ok"})
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(
            lambda _: relay._ensure("session-1", {"dsn": "dsn"}, {"k": 5, "connect_timeout": 2}),
            range(2),
        ))
    assert starts == 1
    assert results[0][1]["fingerprint"] == results[1][1]["fingerprint"]


_RELAY_CONFIG = {"dsn": "dsn"}
_RELAY_OPTIONS = {"k": 5, "connect_timeout": 2}


def _published_state(token):
    return {
        "host": "127.0.0.1",
        "port": 1234,
        "pid": os.getpid(),
        "token": token,
        "fingerprint": relay._fingerprint(_RELAY_CONFIG, _RELAY_OPTIONS),
    }


def _record_lock_at_each_read(monkeypatch, path):
    """Whether the state lock was held at each read of `path`."""
    held = []
    read_text = Path.read_text

    def recording(self, *args, **kwargs):
        if self == path:
            held.append(relay._lock_path(path).exists())
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", recording)
    return held


def test_an_unreadable_state_never_starts_a_second_helper(monkeypatch, tmp_path):
    """Windows refuses a read while another program holds the file: that is not an absent helper.

    Red proof: red_proofs.toml#relay-unreadable-state-read-as-absent
    """
    path = tmp_path / "relay.json"
    monkeypatch.setattr(relay, "state_path", lambda _session_id: path)
    relay._atomic_write(path, _published_state("live"))
    starts = []
    monkeypatch.setattr(relay, "_reserve_relay", lambda *args: starts.append(args) or "second")

    def refused(self, *_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    unavailable = False
    with monkeypatch.context() as unreadable:
        unreadable.setattr(Path, "read_text", refused)
        try:
            relay._ensure("session-1", _RELAY_CONFIG, _RELAY_OPTIONS)
        except relay.RelayUnavailable:
            unavailable = True
    assert starts == []
    assert unavailable
    assert relay._read(path) == _published_state("live")


def _refuse_state_reads(monkeypatch, path, refusals):
    """Refuse the first `refusals` reads of `path`, as a program holding the file does on Windows."""
    refused = []
    read_text = Path.read_text

    def refusing(self, *args, **kwargs):
        if self == path and len(refused) < refusals:
            refused.append(self)
            raise PermissionError(13, "Permission denied")
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refusing)
    return refused


def _live_relay(monkeypatch, path):
    """Publish a live state at `path` whose helper answers no hits, and record any helper start."""
    starts = []
    monkeypatch.setattr("recall_hooks.invocation.HOOK_STARTED", None)
    monkeypatch.setattr(relay, "state_path", lambda _session_id: path)
    relay._atomic_write(path, _published_state("live"))
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args, **_kwargs: {"status": "ok", "hits": []})
    monkeypatch.setattr(relay, "_reserve_relay", lambda *args: starts.append(args) or "second")
    return starts


def test_a_state_refused_once_is_read_again_without_the_lock_held(monkeypatch, tmp_path):
    """A backup or an antivirus scanner holds the file for a moment, not for the whole search.

    Red proof: red_proofs.toml#relay-refused-state-not-read-again
    """
    path = tmp_path / "relay.json"
    starts = _live_relay(monkeypatch, path)
    refused = _refuse_state_reads(monkeypatch, path, 1)
    locked_at_sleep = []
    monkeypatch.setattr(
        relay.time, "sleep", lambda _seconds: locked_at_sleep.append(relay._lock_path(path).exists())
    )
    rows = None
    try:
        rows = relay.search("session-1", "draft", _RELAY_CONFIG, _RELAY_OPTIONS)
    except relay.RelayUnavailable:
        pass
    assert refused == [path]
    assert rows == []
    assert starts == []
    assert locked_at_sleep == [False]


def test_a_state_that_stays_refused_is_given_up_before_the_deadline(monkeypatch, tmp_path):
    """Red proof: red_proofs.toml#relay-refused-state-read-until-the-deadline"""
    path = tmp_path / "relay.json"
    starts = _live_relay(monkeypatch, path)
    _refuse_state_reads(monkeypatch, path, float("inf"))
    now = _fake_clock(monkeypatch)
    with pytest.raises(relay.RelayUnavailable, match="relay state cannot be read"):
        relay.search("session-1", "draft", _RELAY_CONFIG, _RELAY_OPTIONS)
    assert 0.4 < now[0] - 1000.0 < 0.6
    assert starts == []


def test_a_refused_state_is_not_waited_on_past_the_callers_deadline(monkeypatch, tmp_path):
    """Red proof: red_proofs.toml#relay-refused-state-deadline-ignored"""
    path = tmp_path / "relay.json"
    starts = _live_relay(monkeypatch, path)
    _refuse_state_reads(monkeypatch, path, float("inf"))
    now = _fake_clock(monkeypatch)
    error = None
    try:
        relay._ensure("session-1", _RELAY_CONFIG, _RELAY_OPTIONS, 1000.1)
    except relay.RelayUnavailable as exc:
        error = exc
    assert isinstance(error, relay.RelayStateUnreadable)
    assert 1000.0 < now[0] <= 1000.1
    assert starts == []


def test_refusals_with_a_successful_read_between_them_are_not_one_run(monkeypatch, tmp_path):
    """Two brief refusals far apart in one search each get their own retry.

    Red proof: red_proofs.toml#relay-refused-state-retry-counted-from-the-search-start
    """
    path = tmp_path / "relay.json"
    starts = _live_relay(monkeypatch, path)
    fingerprint = relay._fingerprint(_RELAY_CONFIG, _RELAY_OPTIONS)
    relay._atomic_write(path, relay._initial_state("claimed", fingerprint))
    now = _fake_clock(monkeypatch)
    read_text = Path.read_text
    refused = []
    claims_read = []

    def refusing(self, *args, **kwargs):
        if self == path and len(refused) < 3 and (not refused or now[0] >= 1000.6):
            refused.append(now[0])
            if len(refused) == 3:
                relay._atomic_write(path, _published_state("live"))
            raise PermissionError(13, "Permission denied")
        text = read_text(self, *args, **kwargs)
        if self == path and json.loads(text)["port"] == 0:
            claims_read.append(now[0])
        return text

    monkeypatch.setattr(Path, "read_text", refusing)
    rows = None
    try:
        rows = relay.search("session-1", "draft", _RELAY_CONFIG, _RELAY_OPTIONS)
    except relay.RelayUnavailable:
        pass
    assert rows == []
    assert len(refused) == 3
    assert refused[0] < claims_read[0] < refused[1]
    assert starts == []


def test_a_wait_for_the_lock_does_not_use_up_the_retry_of_a_refused_state(monkeypatch, tmp_path):
    """Red proof: red_proofs.toml#relay-refused-state-lock-wait-counted"""
    path = tmp_path / "relay.json"
    lock = relay._lock_path(path)
    starts = _live_relay(monkeypatch, path)
    refused = _refuse_state_reads(monkeypatch, path, 2)
    now = _fake_clock(monkeypatch)

    def sleep(seconds):
        now[0] += seconds
        if now[0] < 1001.0:
            lock.touch()
        else:
            lock.unlink(missing_ok=True)

    monkeypatch.setattr(relay.time, "sleep", sleep)
    rows = None
    try:
        rows = relay.search("session-1", "draft", _RELAY_CONFIG, _RELAY_OPTIONS)
    except relay.RelayUnavailable:
        pass
    assert refused == [path, path]
    assert now[0] >= 1001.0
    assert rows == []
    assert starts == []


def test_a_hook_waiting_for_startup_reads_the_state_under_its_lock(monkeypatch, tmp_path):
    """An unlocked read can make the helper's replacement of the file fail on Windows.

    Red proof: red_proofs.toml#relay-waiter-polls-without-the-lock
    """
    path = tmp_path / "relay.json"
    monkeypatch.setattr(relay, "state_path", lambda _session_id: path)
    fingerprint = relay._fingerprint(_RELAY_CONFIG, _RELAY_OPTIONS)
    relay._atomic_write(path, relay._initial_state("claimed", fingerprint))
    monkeypatch.setattr(
        relay.time, "sleep", lambda _seconds: relay._atomic_write(path, _published_state("claimed"))
    )
    held = _record_lock_at_each_read(monkeypatch, path)
    _, state = relay._ensure("session-1", _RELAY_CONFIG, _RELAY_OPTIONS)
    assert state["port"] == 1234
    assert held == [True] * 3


def test_a_hook_starting_the_helper_reads_the_state_under_its_lock(monkeypatch, tmp_path):
    """Red proof: red_proofs.toml#relay-starter-polls-without-the-lock"""
    path = tmp_path / "relay.json"
    fingerprint = relay._fingerprint(_RELAY_CONFIG, _RELAY_OPTIONS)
    held = _record_lock_at_each_read(monkeypatch, path)

    def launch(*_args, **_kwargs):
        relay._atomic_write(path, _published_state("claimed"))
        held.clear()
        return SimpleNamespace(pid=os.getpid(), poll=lambda: None)

    monkeypatch.setattr(relay.subprocess, "Popen", launch)
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args, **_kwargs: {"status": "ok"})
    assert relay._spawn(path, "claimed", fingerprint)["port"] == 1234
    assert held == [True, True]


def test_a_lock_timeout_while_polling_still_stops_the_detached_child(monkeypatch, tmp_path):
    """Red proof: red_proofs.toml#relay-starter-lock-timeout-escapes"""
    path = tmp_path / "relay.json"
    real_lock = relay._state_lock
    timed_out = []

    def lock(path, deadline=None):
        if deadline is not None:
            timed_out.append(deadline)
            raise relay.RelayUnavailable("relay state lock timeout")
        return real_lock(path)

    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(relay.subprocess, "Popen", lambda *_args, **_kwargs: SimpleNamespace(pid=42, poll=lambda: None))
    monkeypatch.setattr(relay, "_state_lock", lock)
    try:
        relay._spawn(path, "token", "fingerprint")
    except relay.RelayUnavailable:
        pass
    assert relay._read(relay._stop_marker_path(path)) == {"token": "token", "pid": 42}
    assert timed_out


def _refuse_the_first_lock(monkeypatch):
    create = os.open
    refused = []

    def refusing(path, *args, **kwargs):
        if not refused:
            refused.append(path)
            raise PermissionError(13, "Permission denied")
        return create(path, *args, **kwargs)

    monkeypatch.setattr(relay.os, "open", refusing)
    return refused


def test_a_lock_being_deleted_on_windows_is_a_held_lock(monkeypatch, tmp_path):
    """Windows answers "permission denied" while the last holder's lock file is being deleted.

    Red proof: red_proofs.toml#relay-lock-being-deleted-escapes
    """
    path = tmp_path / "relay.json"
    monkeypatch.setattr(relay.sys, "platform", "win32")
    refused = _refuse_the_first_lock(monkeypatch)
    entered = False
    try:
        with relay._state_lock(path):
            entered = True
    except PermissionError:
        pass
    assert entered
    assert refused == [str(relay._lock_path(path))]


def _fake_clock(monkeypatch):
    now = [1000.0]

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(relay.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(relay.time, "sleep", sleep)
    return now


def test_a_directory_windows_never_lets_us_write_is_given_up_early(monkeypatch, tmp_path):
    """A denied directory raises the error of a lock being deleted, but no lock is ever there.

    Red proof: red_proofs.toml#relay-lock-denied-directory-waits-out-the-deadline
    """

    def refuse(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(relay.sys, "platform", "win32")
    monkeypatch.setattr(relay.os, "open", refuse)
    now = _fake_clock(monkeypatch)
    with pytest.raises(relay.RelayUnavailable):
        with relay._state_lock(tmp_path / "relay.json"):
            pass
    assert now[0] - 1000.0 < relay.LOCK_TIMEOUT_SECONDS / 4


def test_a_lock_seen_between_refusals_on_windows_is_still_waited_for(monkeypatch, tmp_path):
    """Control: a contended lock is refused for longer than a denied directory is waited on.

    Red proof: red_proofs.toml#relay-lock-refusal-run-never-resets
    """
    path = tmp_path / "relay.json"
    lock = relay._lock_path(path)
    create = os.open
    now = _fake_clock(monkeypatch)
    attempts = []

    def contended(name, *args, **kwargs):
        attempts.append(name)
        lock.unlink(missing_ok=True)
        if now[0] >= 1002.0:
            return create(name, *args, **kwargs)
        if len(attempts) % 10 == 0:
            os.close(create(name, *args, **kwargs))
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(relay.sys, "platform", "win32")
    monkeypatch.setattr(relay.os, "open", contended)
    entered = False
    try:
        with relay._state_lock(path):
            entered = True
    except relay.RelayUnavailable:
        pass
    assert entered


def test_a_lock_refused_on_posix_is_an_error_at_once(monkeypatch, tmp_path):
    """Red proof: red_proofs.toml#relay-lock-refusal-waits-on-posix"""
    monkeypatch.setattr(relay.sys, "platform", "linux")
    _refuse_the_first_lock(monkeypatch)
    with pytest.raises(PermissionError):
        with relay._state_lock(tmp_path / "relay.json"):
            pass


def test_failure_is_not_hidden_as_an_empty_result(monkeypatch, tmp_path):
    state = {"host": "127.0.0.1", "port": 1234, "token": "secret"}
    monkeypatch.setattr(relay, "_ensure", lambda *args: (tmp_path / "relay.json", state))
    monkeypatch.setattr(
        relay,
        "_endpoint_request",
        lambda *args, **kwargs: {"status": "unavailable", "error": "OperationalError"},
    )
    with pytest.raises(relay.RelayUnavailable, match="OperationalError"):
        relay.search("session-1", "draft", {"dsn": "dsn"}, {"k": 5, "connect_timeout": 2})


def test_unreachable_database_keeps_followup_calls_fast_and_stops_cleanly(monkeypatch, tmp_path):
    """The production process boundary, not just a mocked socket, remains fail-open.

    Red proof (Windows, with this checkout on PYTHONPATH so the spawned helper runs it): set
    `relay.RETRY_BACKOFF_SECONDS` to 0; this failed at `assert elapsed_ms < 500` (2095 ms).
    """

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    config = {"dsn": "postgresql://u:p@127.0.0.1:1/db", "tenant": "default"}
    (tmp_path / "recall-hook.json").write_text(json.dumps(config), encoding="utf-8")
    # The smallest value `write_time.settings` passes on. Below 1 s psycopg truncates the timeout
    # to 0, its 130 s default; Linux refuses port 1 at once, so that never showed there, but
    # Windows takes about 2 s to refuse a loopback port and the helper then never answered.
    options = {"k": 5, "connect_timeout": 1.0}

    with pytest.raises(relay.RelayUnavailable):
        relay.search("session-check", "a sufficiently long draft", config, options)
    started = time.perf_counter()
    with pytest.raises(relay.RelayUnavailable):
        relay.search("session-check", "a sufficiently long draft", config, options)
    elapsed_ms = (time.perf_counter() - started) * 1000
    relay.stop("session-check")
    assert elapsed_ms < 500
    assert not relay.state_path("session-check").exists()
