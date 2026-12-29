"""Unit tests for the session relay boundary.

These tests do not open PostgreSQL.  The live transport benchmark and the hook tests cover the
database query and fail-open paths separately; this file pins token use, state isolation, and
restart behavior of the local process boundary.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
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


def test_start_timeout_leaves_abort_marker_for_a_detached_child(monkeypatch, tmp_path):
    path = tmp_path / "relay.json"
    popen_args = {}
    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 0.01)

    def fake_popen(*args, **_kwargs):
        popen_args["args"] = args
        return object()

    monkeypatch.setattr(relay.subprocess, "Popen", fake_popen)
    with pytest.raises(relay.RelayUnavailable, match="did not become ready"):
        relay._spawn(path, "token", "fingerprint")
    assert popen_args["args"][0][-2:] == ["--token-digest", relay._token_digest("token")]
    assert "token" not in popen_args["args"][0][:-1]
    assert not path.exists()
    marker = relay._read(relay._stop_marker_path(path))
    assert marker == {"token": "token"}


def test_start_timeout_does_not_remove_replacement_state(monkeypatch, tmp_path):
    path = tmp_path / "relay.json"
    replacement = {"token": "replacement", "fingerprint": "new", "port": 1234}
    monkeypatch.setattr(relay, "START_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(relay.subprocess, "Popen", lambda *_args, **_kwargs: object())

    class TakeoverLock:
        def __enter__(self):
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


def test_ensure_serializes_concurrent_first_start(monkeypatch, tmp_path):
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

    def spawn(path_value, token, fingerprint, *_args):
        nonlocal starts
        starts += 1
        # The helper publishes its endpoint under the state lock (`_publish_startup_state`).
        with relay._state_lock(path_value):
            relay._atomic_write(path_value, {**state, "token": token, "fingerprint": fingerprint})
        time.sleep(0.05)
        return _state_with_token(path_value, token, fingerprint)

    def _state_with_token(_path, token, fingerprint):
        return {**state, "token": token, "fingerprint": fingerprint}

    monkeypatch.setattr(relay, "_spawn", spawn)
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args: {"status": "ok"})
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
    monkeypatch.setattr(relay, "_spawn", lambda *args: starts.append(args) or _published_state("second"))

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
    monkeypatch.setattr(relay, "_spawn", lambda *args: starts.append(args) or _published_state("second"))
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
    monkeypatch.setattr(
        relay.subprocess, "Popen", lambda *_args, **_kwargs: relay._atomic_write(path, _published_state("claimed"))
    )
    monkeypatch.setattr(relay, "_endpoint_request", lambda *_args, **_kwargs: {"status": "ok"})
    held = _record_lock_at_each_read(monkeypatch, path)
    assert relay._spawn(path, "claimed", fingerprint)["port"] == 1234
    assert held == [True]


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
    monkeypatch.setattr(relay.subprocess, "Popen", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(relay, "_state_lock", lock)
    try:
        relay._spawn(path, "token", "fingerprint")
    except relay.RelayUnavailable:
        pass
    assert relay._read(relay._stop_marker_path(path)) == {"token": "token"}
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
