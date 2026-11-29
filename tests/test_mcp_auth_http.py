"""End-to-end: does an unauthenticated HTTP request actually get rejected?

Why this exists when `test_mcp_auth_wiring.py` already passes
-------------------------------------------------------------
Those tests prove `RecallTokenVerifier.verify_token` returns None for a bad token. They do NOT
prove the SDK ever calls it. Every one of them would stay green if `token_verifier` were dropped
from the `MCPServer(...)` call, if the auth middleware were never mounted, or if the transport
served tool requests before reaching it — and in each of those cases the server would be wide
open while the suite reported success.

So this file starts a real server in a subprocess and makes real HTTP requests. It exercises the
REJECTION path, not just the green one: a run where only the authenticated request were checked
could not distinguish "auth works" from "auth is disabled and everything succeeds".
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import time

import pytest

from tests.conftest import requires_db

httpx = pytest.importorskip("httpx")

#: A real `initialize` handshake, used for EVERY request below so the credential is the only
#: variable between the rejection cases and the control. `tools/list` would not do: without a
#: prior handshake the transport answers 400 "Missing session ID", so an authenticated call would
#: fail for a protocol reason and tell us nothing about whether the token was accepted.
BODY = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "auth-test", "version": "1.0"},
    },
}
HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_server(tmp_path_factory, unprivileged_dsn):
    """A real `streamable-http` server with one read-only principal."""
    token = secrets.token_urlsafe(32)
    tmp = tmp_path_factory.mktemp("auth")
    tokens = tmp / "tokens.json"
    tokens.write_text(
        json.dumps(
            {"principals": [
                {"name": "agent", "token": token, "tenant": "team-a", "scopes": ["recall:read"]}
            ]}
        ),
        encoding="utf-8",
    )
    tokens.chmod(0o600)
    port = _free_port()
    env = {
        **os.environ,
        "RECALL_TRANSPORT": "streamable-http",
        # These assertions exercise the session based auth flow. Stateless HTTP is the production
        # default, so opt into the SDK session contract this fixture is written to verify.
        "RECALL_MCP_STATELESS": "0",
        "RECALL_EMBEDDER": "hashing",  # no model download; this test is about auth, not retrieval
        # `unprivileged_dsn`, not `TEST_DSN`. This fixture starts an AUTHENTICATED
        # multi-tenant HTTP server, and `require_effective_rls` refuses that on a role
        # which bypasses row-level security. `docker-compose.yml` ships POSTGRES_USER=recall
        # as the cluster SUPERUSER, so the default developer and CI database is exactly the
        # refused case. Taking the unprivileged role is also the faithful configuration:
        # SECURITY.md tells operators to run application traffic on one.
        "RECALL_DSN": unprivileged_dsn,
        "RECALL_AUTH_TOKENS_FILE": str(tokens),
        "RECALL_AUTH_ISSUER_URL": f"http://127.0.0.1:{port}",
        "RECALL_AUTH_RESOURCE_URL": f"http://127.0.0.1:{port}",
        "RECALL_HOST": "127.0.0.1",
        "RECALL_PORT": str(port),
    }
    log = open(tmp / "server.log", "w+", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "recall_mcp.server"], env=env, stdout=log, stderr=subprocess.STDOUT
    )
    url = f"http://127.0.0.1:{port}/mcp/"
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            if proc.poll() is not None:
                log.seek(0)
                pytest.fail(f"server exited early:\n{log.read()}")
            try:
                httpx.post(url, json=BODY, headers=HEADERS, timeout=2)
                break  # any HTTP response means it is listening
            except httpx.RequestError:
                time.sleep(0.5)
        else:
            pytest.fail("server did not start within 60s")
        yield url, token, tmp / "server.log"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:  # pragma: no cover
            proc.kill()
        log.close()


def post(url, token=None):
    headers = dict(HEADERS)
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    # follow_redirects: the transport 307s between /mcp and /mcp/, and a redirect counted as
    # "not 401" would make an unauthenticated request look accepted.
    return httpx.post(url, json=BODY, headers=headers, timeout=30, follow_redirects=True)


@requires_db
def test_a_request_with_no_credentials_is_rejected(live_server):
    """The single most important assertion in the suite.

    401 specifically, not merely "an error": the 400 the transport returns for a missing session
    id would also be a non-2xx, and treating that as proof of authentication would be exactly the
    kind of green-looking nothing this file exists to rule out.
    """
    url, _, _ = live_server
    assert post(url).status_code == 401


@requires_db
def test_a_request_with_an_unknown_token_is_rejected(live_server):
    url, _, _ = live_server
    assert post(url, secrets.token_urlsafe(32)).status_code == 401


@requires_db
def test_a_request_with_a_malformed_authorization_header_is_rejected(live_server):
    url, _, _ = live_server
    resp = httpx.post(
        url, json=BODY, headers={**HEADERS, "Authorization": "Bearer"}, timeout=30,
        follow_redirects=True,
    )
    assert resp.status_code == 401


@requires_db
def test_the_valid_token_completes_a_handshake(live_server):
    """The control. Without it, a server rejecting EVERYTHING would pass the tests above.

    Asserting on the session header rather than just the status code: a 200 carrying a JSON-RPC
    error body would still read as success to `status_code < 400`, and an issued session id is
    positive evidence the request reached the protocol layer as an authenticated caller.
    """
    url, token, _ = live_server
    resp = post(url, token)
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("mcp-session-id"), resp.text
    assert "error" not in resp.text


@requires_db
def test_the_server_never_writes_a_token_to_its_log(live_server):
    """Logs travel further than anyone expects; even a prefix shrinks a brute-force space."""
    _, token, log_path = live_server
    contents = log_path.read_text(encoding="utf-8", errors="replace")
    assert token not in contents
    assert token[:8] not in contents


def test_build_server_hands_the_sdk_the_verifier_build_auth_made(tmp_path, monkeypatch):
    """The verifier `build_auth` resolved is the one `build_server` passes to `MCPServer`.

    The subprocess tests above cannot say this in an assertion: given `auth` with no verifier, the
    SDK refuses to construct the server, so they error in setup with "server exited early". That
    refusal lives in the dependency, and this test pins recall's own half of the contract. The SDK
    double records what it was handed and builds an unauthenticated server, so only the recorded
    arguments are under test. Red proof: `red_proofs.toml#http-server-is-built-without-a-token-verifier`.
    """
    import recall_mcp.server as srv
    from recall_mcp.settings import bootstrap_settings

    token = secrets.token_urlsafe(32)
    tokens = tmp_path / "tokens.json"
    tokens.write_text(
        json.dumps(
            {"principals": [
                {"name": "agent", "token": token, "tenant": "team-a", "scopes": ["recall:read"]}
            ]}
        ),
        encoding="utf-8",
    )
    tokens.chmod(0o600)
    env = {
        "RECALL_TRANSPORT": "streamable-http",
        "RECALL_EMBEDDER": "hashing",
        "RECALL_AUTH_TOKENS_FILE": str(tokens),
        "RECALL_AUTH_ISSUER_URL": "http://127.0.0.1:8765",
        "RECALL_AUTH_RESOURCE_URL": "http://127.0.0.1:8765",
    }
    resolved: list[object] = []
    real_build_auth = srv.build_auth

    def recording_build_auth(*args, **kwargs):
        result = real_build_auth(*args, **kwargs)
        resolved.append(result[0])
        return result

    handed: dict[str, object] = {}
    real_server = srv.MCPServer

    def recording_server(*args, **kwargs):
        handed.update(kwargs)
        return real_server(*args, **{**kwargs, "token_verifier": None, "auth": None})

    monkeypatch.setattr(srv, "build_auth", recording_build_auth)
    monkeypatch.setattr(srv, "MCPServer", recording_server)
    srv.build_server(bootstrap_settings(env))

    assert len(resolved) == 1 and resolved[0] is not None
    assert handed["token_verifier"] is resolved[0]
    assert handed["auth"] is not None
