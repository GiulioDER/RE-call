"""Characterisation of the relay child's `_serve` branches no other test reached.

`recall_hooks.relay._serve` was split into named steps with no change in behaviour. These tests
were written against the unsplit function and assert what it observably did: whether it opened a
listener, the response each client received, which clients it closed, what it left in its state
file, and that it exited. The database is never reached: the dispatch step is replaced where a
query would otherwise connect.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from recall_hooks import relay, write_time

_TOKEN = "synthetic-relay-token"


def _config(tmp_path: Path) -> dict[str, Any]:
    return {"dsn": "postgresql://example/a", "tenant": "a", "project_root": str(tmp_path)}


def _claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **state: Any) -> Path:
    config = _config(tmp_path)
    monkeypatch.setattr(relay, "load_config", lambda: config)
    path = tmp_path / "relay.json"
    initial = relay._initial_state(_TOKEN, relay._fingerprint(config, write_time.settings(config)))
    relay._atomic_write(path, {**initial, **state})
    return path


def _start(path: Path) -> tuple[threading.Thread, dict[str, Any]]:
    """Run `_serve` in a thread and return it with the endpoint it published."""
    thread = threading.Thread(target=relay._serve, args=(path,), daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        current = relay._read(path)
        if current and int(current.get("port", 0) or 0) > 0:
            return thread, dict(current)
        time.sleep(0.02)
    raise AssertionError("the relay did not publish its endpoint")


def _stop(path: Path, thread: threading.Thread) -> None:
    relay._atomic_write(relay._stop_marker_path(path), {"token": _TOKEN})
    thread.join(5)
    assert not thread.is_alive(), "the relay did not exit after its stop marker"


def _closed_by_server(client: socket.socket, timeout: float = 5.0) -> bool:
    client.settimeout(timeout)
    try:
        return client.recv(1) == b""
    except (ConnectionResetError, ConnectionAbortedError):
        return True
    except TimeoutError:
        return False


def _connect(published: dict[str, Any]) -> socket.socket:
    return socket.create_connection(("127.0.0.1", int(published["port"])), timeout=5)


class _Opened(Exception):
    """Raised by the stand-in socket factory: the child reached its listener."""


@pytest.mark.parametrize("missing", [pytest.param("token", id="no-token"), pytest.param("dsn", id="no-dsn")])
def test_a_child_with_no_token_or_no_dsn_opens_no_listener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """Cites red_proofs.toml#relay-serve-starts-without-token and
    red_proofs.toml#relay-serve-starts-without-dsn."""
    config = {**_config(tmp_path), "dsn": "" if missing == "dsn" else "postgresql://example/a"}
    monkeypatch.setattr(relay, "load_config", lambda: config)
    path = tmp_path / "relay.json"
    claim = relay._initial_state(
        "" if missing == "token" else _TOKEN,
        relay._fingerprint(config, write_time.settings(config)),
    )
    relay._atomic_write(path, claim)

    def opened(*args: Any) -> Any:
        raise _Opened()

    monkeypatch.setattr(relay.socket, "socket", opened)
    try:
        result: object = relay._serve(path)
    except _Opened:
        result = "opened a listener"
    assert result == 0


def test_a_removed_state_file_ends_the_child_and_closes_waiting_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#relay-serve-ignores-removed-state."""
    path = _claim(tmp_path, monkeypatch)
    thread, published = _start(path)
    with _connect(published) as silent:
        time.sleep(0.3)
        path.unlink()
        thread.join(5)
        assert not thread.is_alive(), "the relay kept serving after its state file was removed"
        assert _closed_by_server(silent), "a client still in its handshake was left open"
    assert not path.exists()


def test_an_idle_child_exits_on_its_first_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#relay-serve-idle-timeout-ignored."""
    path = _claim(tmp_path, monkeypatch, created_at=time.time() - relay.IDLE_TIMEOUT_SECONDS - 60)
    thread = threading.Thread(target=relay._serve, args=(path,), daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive(), "an idle relay kept running"
    assert not path.exists(), "the idle relay left its own state behind"


def test_a_handshake_past_its_deadline_is_closed_while_the_child_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#relay-serve-handshake-never-expires."""
    monkeypatch.setattr(relay, "HANDSHAKE_TIMEOUT_SECONDS", 0.2)
    path = _claim(tmp_path, monkeypatch)
    thread, published = _start(path)
    try:
        with _connect(published) as silent:
            assert _closed_by_server(silent, timeout=4.0)
        try:
            answer: object = relay._endpoint_request(published, {"op": "ping", "token": _TOKEN})
        except (OSError, relay.RelayUnavailable) as exc:
            answer = f"unreachable: {type(exc).__name__}"
        assert answer == {"status": "ok"}, "expiring one handshake must not stop the relay"
    finally:
        _stop(path, thread)


def test_a_client_beyond_the_pending_limit_is_closed_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#relay-accept-ignores-pending-limit."""
    monkeypatch.setattr(relay, "MAX_PENDING_HANDSHAKES", 0)
    path = _claim(tmp_path, monkeypatch)
    thread, published = _start(path)
    try:
        with _connect(published) as refused:
            assert _closed_by_server(refused, timeout=0.5)
    finally:
        _stop(path, thread)


def test_a_dispatch_that_raises_answers_with_the_error_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#relay-serve-dispatch-error-not-answered."""

    def broken(*args: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(relay, "_handle_request", broken)
    path = _claim(tmp_path, monkeypatch)
    thread, published = _start(path)
    try:
        response = relay._endpoint_request(published, {"op": "query", "token": _TOKEN})
        assert response == {"status": "error", "error": "RuntimeError"}
        assert "last_used" not in json.loads(path.read_text(encoding="utf-8"))
    finally:
        _stop(path, thread)


def test_an_unauthenticated_request_is_refused_and_not_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#relay-serve-unauthorised-request-recorded."""
    path = _claim(tmp_path, monkeypatch)
    thread, published = _start(path)
    try:
        response = relay._endpoint_request(published, {"op": "query", "token": "wrong"})
        assert response == {"status": "error", "error": "unauthorized"}
        assert "last_used" not in json.loads(path.read_text(encoding="utf-8"))
    finally:
        _stop(path, thread)


#: Text `hmac.compare_digest` refuses, and text UTF-8 cannot encode; a peer can send both as JSON.
_not_ascii = pytest.mark.parametrize("sent", ["wr\u00f6ng", "\ud800"], ids=["accent", "surrogate"])


@_not_ascii
def test_a_token_that_is_not_ascii_is_refused_as_any_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sent: str
) -> None:
    """Red proof: red_proofs.toml#relay-secret-compared-as-text and
    red_proofs.toml#relay-secret-refuses-a-surrogate"""
    path = _claim(tmp_path, monkeypatch)
    thread, published = _start(path)
    try:
        response = relay._endpoint_request(published, {"op": "query", "token": sent})
        assert response == {"status": "error", "error": "unauthorized"}
    finally:
        _stop(path, thread)


@_not_ascii
def test_a_proof_that_is_not_ascii_makes_the_relay_unavailable(sent: str) -> None:
    """Red proof: red_proofs.toml#relay-secret-compared-as-text and
    red_proofs.toml#relay-secret-refuses-a-surrogate"""
    with socket.create_server(("127.0.0.1", 0)) as listener:

        def impostor() -> None:
            client, _ = listener.accept()
            with client:
                relay._read_line(client)
                client.sendall((json.dumps({"proof": sent}) + "\n").encode())

        thread = threading.Thread(target=impostor, daemon=True)
        thread.start()
        state: Any = {"host": "127.0.0.1", "port": listener.getsockname()[1], "token": _TOKEN}
        raised = ""
        try:
            relay._endpoint_request(state, {"op": "ping", "token": _TOKEN})
        except Exception as exc:  # noqa: BLE001 (the type raised is what this test checks)
            raised = type(exc).__name__
        thread.join(5)
    assert raised == "RelayUnavailable"


class _Connection:
    def __init__(self, closes: list[str]) -> None:
        self._closes = closes

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the dispatch step is replaced; nothing executes")

    def close(self) -> Any:
        self._closes.append("close")
        raise RuntimeError("close failed")


def test_a_query_records_its_use_and_the_connection_is_closed_at_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#relay-serve-query-use-not-recorded and
    red_proofs.toml#relay-serve-connection-left-open."""
    closes: list[str] = []
    connection = _Connection(closes)
    calls: list[str] = []

    def dispatch(request: dict[str, Any], *args: Any) -> Any:
        calls.append(str(request.get("op")))
        return {"status": "ok", "hits": []}, connection, 0.0, False, True

    monkeypatch.setattr(relay, "_handle_request", dispatch)
    path = _claim(tmp_path, monkeypatch)
    thread, published = _start(path)
    assert "last_used" not in json.loads(path.read_text(encoding="utf-8"))
    before = time.time()
    response = relay._endpoint_request(published, {"op": "query", "token": _TOKEN})
    assert response == {"status": "ok", "hits": []}
    recorded = json.loads(path.read_text(encoding="utf-8"))
    assert recorded.get("last_used", 0) >= before
    assert recorded["port"] == published["port"]
    _stop(path, thread)
    assert calls == ["query"]
    assert closes == ["close"], "the relay's connection must be closed once at exit"
    assert not path.exists()


def test_a_stop_marker_written_during_dispatch_ends_the_child_after_answering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cites red_proofs.toml#relay-serve-stop-during-dispatch-ignored."""
    path = _claim(tmp_path, monkeypatch)

    def dispatch(request: dict[str, Any], *args: Any) -> Any:
        relay._atomic_write(relay._stop_marker_path(path), {"token": _TOKEN})
        return {"status": "ok"}, None, 0.0, False, True

    monkeypatch.setattr(relay, "_handle_request", dispatch)
    writes: list[str] = []
    monkeypatch.setattr(relay, "_write_state_if_owned", lambda *args: writes.append("write"))
    thread, published = _start(path)
    response = relay._endpoint_request(published, {"op": "query", "token": _TOKEN})
    assert response == {"status": "ok"}
    thread.join(5)
    assert writes == [], "a helper told to stop must not record the request as use"
    assert not thread.is_alive()
    assert not path.exists()
    assert not relay._stop_marker_path(path).exists()
