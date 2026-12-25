"""Regressions from the 2026-11-03 whole-file CCA hunt over the MCP server, auth and OIDC.

Each test names the finding it pins. The registered tool coroutines are awaited with a minimal
request context, as `tests/test_mcp_tool_authorization.py` does, so the code under test is the
real tool body; only the service function past it and the access token are replaced.

Red proofs (each run against the pre-fix code or the named mutation of the fix, failing in its
assertion, then green on the fix) are recorded in the pull request that adds this file.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import anyio
import httpx2
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import Context
from mcp.server.mcpserver import server as sdk_server
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.memory import create_client_server_memory_streams
from mcp.types import ElicitResult, Implementation

import recall_mcp.server as server
from recall.profiles import RetrievalOverloaded
from recall.retrieval_plan import RetrievalPlan, RetrievalPlanResolver
from recall.security_policy import SourceRule, SourceSecurityPolicy
from recall.supersession_hold import HeldSupersession
from recall.types import Chunk
from recall_mcp.auth import SCOPE_FORGET, SCOPE_READ, SCOPE_WRITE, AuthConfigError
from recall_mcp.indexing import IndexPreflightError
from recall_mcp.oidc import IdentityProviderUnavailable, OidcConfig, OidcValidator, oidc_env_present
from recall_mcp.server import build_server
from recall_mcp.settings import Settings
from tests.server_modules import setattr_on_server

ISSUER = "https://idp.example.com"
AUDIENCE = "recall-api"


class _Stop(Exception):
    """Raised by a stubbed service once it has recorded what it was handed."""


class _Token:
    def __init__(self, scopes: list[str], tenant: str = "acme") -> None:
        self.scopes = scopes
        self.claims = {"tenant": tenant, "principal": "agent-1"}
        self.client_id = "agent-1"


class _Registry:
    """Stands in for `StoreRegistry`; records the thread each lookup ran on."""

    def __init__(self) -> None:
        self.get_threads: list[int] = []
        self.shadow_threads: list[int] = []

    def get(self, tenant: str):
        self.get_threads.append(threading.get_ident())
        return SimpleNamespace(tenant=tenant)

    def get_shadow(self, tenant: str):
        self.shadow_threads.append(threading.get_ident())
        return None

    control_plane = None


def _tools():
    return {t.name: t for t in build_server()._tool_manager.list_tools()}


def _authenticated(registry: _Registry, limiter: object | None = None) -> dict:
    return {
        "store": None,
        "stores": registry,
        "limiter": limiter,
        "embedder": None,
        "calibration": None,
        "settings": Settings.from_env({}),
    }


def _run(name: str, state: dict, monkeypatch, token: _Token | None, **kwargs):
    setattr_on_server(monkeypatch, "get_access_token", lambda: token)
    tool = _tools()[name]
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
    return asyncio.run(tool.fn(ctx=ctx, **kwargs))


@pytest.mark.parametrize(("tool", "service", "scope", "purpose", "arguments"), [
    ("recall_forget", "forget_memory", SCOPE_FORGET, "erasure", {"sources": ["memo.md"]}),
    ("recall_withdraw", "withdraw_memory", SCOPE_FORGET, "erasure", {"sources": ["memo.md"]}),
    ("recall_index", "index_memory", SCOPE_WRITE, "indexing", {"path": "memo.md"}),
    (
        "recall_ingest", "ingest_into_serving_store", SCOPE_WRITE, "indexing",
        {"files": [{"name": "memo.md", "content_b64": "bWVtb3J5"}]},
    ),
])
def test_mutation_uses_its_own_source_policy_purpose(tmp_path, monkeypatch, tool, service, scope, purpose, arguments):
    """At 65b7a791c all four tool routes inverted the two expected policy decisions."""
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    state = _authenticated(_Registry())
    decisions = []

    def check(*args, **kwargs):
        context = kwargs.get("security_context") or kwargs["access_context"]
        decisions.append(state["source_security_policy"].decide("memo.md", context).allowed)
        raise _Stop

    setattr_on_server(monkeypatch, service, check)
    for allowed_purpose in ("retrieval", purpose):
        state["source_security_policy"] = SourceSecurityPolicy(
            (SourceRule("memo.md", purposes=frozenset({allowed_purpose})),)
        )
        with pytest.raises(_Stop):
            _run(tool, state, monkeypatch, _Token([scope]), **arguments)
    assert decisions == [False, True]


@pytest.mark.parametrize("tool", ["recall_report_use", "recall_report_stale"])
def test_reports_cannot_resolve_a_source_denied_by_policy(monkeypatch, tool):
    """At 65b7a791c both report tools accepted the denied source and wrote an event."""
    state = _authenticated(_Registry())
    policy = SourceSecurityPolicy((SourceRule("public"),))
    state["source_security_policy"] = policy
    quote = "The release is planned for next month."
    rows = [
        Chunk(name, f"/corpus/{path}", quote, {"file": path, "security_policy_digest": policy.digest})
        for name, path in [
            ("private", "private/private.md"), ("old", "public/old.md"), ("new", "public/new.md")
        ]
    ]
    events = []
    store = SimpleNamespace(
        tenant="acme", iter_chunks=lambda: iter(rows),
        source_content_hashes=lambda: {row.source: "hash" for row in rows},
        source_chunk_texts=lambda source: [row.text for row in rows if row.source == source],
        append_audit_event=lambda *args, **kwargs: events.append(args) or "recorded",
    )
    monkeypatch.setattr(state["stores"], "get", lambda _tenant: store)
    token = _Token([SCOPE_READ, SCOPE_WRITE])

    def report(source):
        if tool == "recall_report_use":
            return _run(tool, state, monkeypatch, token, task="read", effect="helped", used=[source])
        return _run(
            tool, state, monkeypatch, token, stale_source=source, replacing_source="new.md",
            stale_quote=quote, current_quote=quote,
        )

    with pytest.raises(ToolError):
        report("private.md")
    assert not events, "the denied source must not be written to the ledger"
    with pytest.raises(ToolError):
        report("absent.md")
    report("old.md")
    assert len(events) == 1


def test_search_serializes_only_authorized_route_tenants(monkeypatch):
    """At 65b7a791c the single-tenant response named the dormant hidden tenant."""
    state = _authenticated(_Registry())
    plan = RetrievalPlan(
        route_id="acme-route", primary_tenant="acme", allowed_tenants=frozenset({"acme", "hidden"}),
    )
    setattr_on_server(monkeypatch, "_retrieval_plan_for", lambda *args, **kwargs: plan)
    setattr_on_server(
        monkeypatch, "prepare_federated_execution",
        lambda *args, **kwargs: SimpleNamespace(
            store=kwargs["current_store"], embedder=None, retrieve_trusted=None, tenants=frozenset(),
        ),
    )
    setattr_on_server(monkeypatch, "federation_diagnostics", lambda _: None)
    setattr_on_server(
        monkeypatch, "search_memory",
        lambda **kwargs: SimpleNamespace(
            model_copy=lambda update: SimpleNamespace(model_dump_json=lambda **opts: json.dumps(update)),
        ),
    )
    result = json.loads(_run("recall_search", state, monkeypatch, _Token([SCOPE_READ]), query="memo"))
    assert result["retrieval_plan"]["allowed_tenants"] == ["acme"]
    assert plan.allowed_tenants == frozenset({"acme", "hidden"})


def test_retrieval_plan_refuses_a_store_that_names_no_tenant():
    """A store without a tenant must not be planned as the tenant ``"default"``.

    Invariant: `_retrieval_plan_for` plans for the tenant the store is bound to, and a store
    that names none is an error, never a substitute tenant whose data the plan would then read.
    Red proof: against ad30b1587 (`server_search._retrieval_plan_for` read
    `getattr(store, "tenant", None)` and replaced a non-str with ``"default"``) the call returned
    a plan for ``"default"`` and the test failed with ``Failed: DID NOT RAISE AttributeError``.
    """
    import recall_mcp.server_search as server_search

    state = {"retrieval_plan_resolver": RetrievalPlanResolver.from_env({})}
    with pytest.raises(AttributeError, match="tenant"):
        server_search._retrieval_plan_for(
            state, SimpleNamespace(), "memo", scope=None, source=None, modality=None, route_id=None,
        )


def test_search_serializes_no_substitute_tenant_for_a_store_that_names_none(monkeypatch):
    """The plan's reported route tenants come from the store's own tenant, never ``"default"``.

    Invariant: without `recall:federate`, `allowed_tenants` in the reply is cut to the store's
    tenant, and a store that names none is an error. Failure mode caught: the cut used
    ``getattr(store, "tenant", "default")``, so a route holding a tenant literally named
    ``"default"`` was reported as the caller's. Red proof: against ad30b1587
    (`server_search._run_retrieval_tool`, the `allowed_tenants` cut) the tool returned a reply
    and the test failed with ``Failed: DID NOT RAISE AttributeError``.
    """
    state = _authenticated(_Registry())
    monkeypatch.setattr(state["stores"], "get", lambda _tenant: SimpleNamespace())
    plan = RetrievalPlan(
        route_id="acme-route", primary_tenant="acme", allowed_tenants=frozenset({"acme", "default"}),
    )
    setattr_on_server(monkeypatch, "_retrieval_plan_for", lambda *args, **kwargs: plan)
    setattr_on_server(
        monkeypatch, "prepare_federated_execution",
        lambda *args, **kwargs: SimpleNamespace(
            store=kwargs["current_store"], embedder=None, retrieve_trusted=None, tenants=frozenset(),
        ),
    )
    setattr_on_server(monkeypatch, "federation_diagnostics", lambda _: None)
    setattr_on_server(
        monkeypatch, "search_memory",
        lambda **kwargs: SimpleNamespace(
            model_copy=lambda update: SimpleNamespace(model_dump_json=lambda **opts: json.dumps(update)),
        ),
    )
    with pytest.raises(AttributeError, match="tenant"):
        _run("recall_search", state, monkeypatch, _Token([SCOPE_READ]), query="memo")


# --- SEC-001 ---------------------------------------------------------------------------------


def test_report_stale_on_an_authenticated_server_reads_no_file_under_the_shared_root(
    tmp_path: Path, monkeypatch
) -> None:
    """SEC-001: the stale-report sidecar must not be a quote oracle over the process root.

    Invariant: on an authenticated (multi-tenant) server the reply cannot depend on the content
    of a file under RECALL_INDEX_ROOT, and nothing is created there. Failure mode caught: a
    principal names `.env`, sends a wrong `current_quote`, and reads which quote was refused,
    which tells it whether its guess is a verbatim substring of the secret.
    """
    root = tmp_path / "root"
    root.mkdir()
    secret = "OPENROUTER_API_KEY=sk-or-v1-a1b2c3d4e5f6\n"
    (root / ".env").write_text(secret, encoding="utf-8")
    (root / "README.md").write_text("A public readme that anyone can read in the repository.\n", encoding="utf-8")
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(root))
    state = _authenticated(_Registry())
    token = _Token([SCOPE_WRITE])

    replies = []
    for guess in ("OPENROUTER_API_KEY=sk-or-v1-a", "OPENROUTER_API_KEY=sk-or-v1-z"):
        with pytest.raises(ToolError) as excinfo:
            _run(
                "recall_report_stale",
                state,
                monkeypatch,
                token,
                stale_source=".env",
                replacing_source="README.md",
                stale_quote=guess,
                current_quote="x" * 24,
            )
        replies.append(str(excinfo.value))

    assert replies[0] == replies[1], "the reply depends on the content of .env"
    assert not (root / ".recall").exists()


# --- STAKES-001 ------------------------------------------------------------------------------


class _IdempotentLimiter:
    """The shape of `RedisRateLimiter` that `_require` uses: keys are mandatory for writes."""

    requires_idempotency = True

    def __init__(self) -> None:
        self.checked: list[dict] = []
        self.stored: list[tuple[str, str]] = []

    async def check(self, tenant, key, cost=1.0, **kwargs) -> None:
        self.checked.append(kwargs)

    async def store_idempotency_result(self, tenant, idempotency_key, result, **kwargs) -> None:
        self.stored.append((tenant, idempotency_key))

    async def release_idempotency_reservation(self, tenant, idempotency_key) -> None:
        pass


def test_report_use_accepts_an_idempotency_key_where_the_limiter_requires_one(monkeypatch) -> None:
    """STAKES-001: a limiter that requires keys (production's Redis one) must not lock the tool out.

    Invariant: a key given to recall_report_use reaches the limiter, and the result is recorded
    under it. Failure mode caught: the tool calls `_require` without the key, so every call under
    the production limiter raises IdempotencyKeyRequired.
    """
    limiter = _IdempotentLimiter()
    recorded = {"recorded": True, "used": [], "wrong": []}
    setattr_on_server(monkeypatch, "report_use", lambda store, **kwargs: recorded)
    out = _run(
        "recall_report_use",
        _authenticated(_Registry(), limiter),
        monkeypatch,
        _Token([SCOPE_WRITE]),
        task="answer a question",
        effect="helped",
        idempotency_key="key-1",
    )
    assert json.loads(out) == recorded
    assert [c.get("idempotency_key") for c in limiter.checked] == ["key-1"]
    assert limiter.stored == [("acme", "key-1")]


# --- DAT-002 ---------------------------------------------------------------------------------


def test_a_single_tenant_server_refuses_a_tenant_it_does_not_serve(monkeypatch) -> None:
    """DAT-002: stdio must refuse, not silently ignore, an explicit foreign tenant argument.

    Invariant: a request naming tenant B on a server bound to tenant A fails. Failure mode caught:
    the call runs against A and reports success, so an upload or a calibration meant for B lands
    in A.
    """
    calls: list[str] = []
    setattr_on_server(monkeypatch, "calibration_status", lambda store: calls.append(store.tenant) or {})
    state = {"store": SimpleNamespace(tenant="acme"), "stores": None, "embedder": None, "calibration": None}
    with pytest.raises(PermissionError, match="globex"):
        _run("recall_calibration_status", state, monkeypatch, None, tenant="globex")
    assert calls == []
    # Control: the tenant it does serve is still accepted.
    _run("recall_calibration_status", state, monkeypatch, None, tenant="acme")
    assert calls == ["acme"]


# --- BUG-001 ---------------------------------------------------------------------------------


def test_a_retrieval_overload_reaches_the_client_with_its_retry_hint(monkeypatch) -> None:
    """BUG-001: RetrievalOverloaded must cross MCP as a structured ToolError.

    Invariant: the client sees `retrieval_overloaded`, the reason and the retry hint. Failure
    mode caught: a non-ToolError exception, which the SDK replaces with a bare "Error executing
    tool", dropping the fields the tool documents.
    """

    def overloaded(*args, **kwargs):
        raise RetrievalOverloaded("busy", reason="queue_full", retry_after_seconds=1.5)

    class _Plan:
        def as_dict(self) -> dict:
            return {}

    setattr_on_server(monkeypatch, "prepare_federated_execution", overloaded)
    setattr_on_server(monkeypatch, "_retrieval_plan_for", lambda *args, **kwargs: _Plan())
    state = {
        "store": SimpleNamespace(tenant="default"),
        "embedder": object(),
        "calibration": None,
        "settings": Settings.from_env({}),
    }
    with pytest.raises(ToolError) as excinfo:
        _run("recall_search", state, monkeypatch, None, query="anything")
    payload = json.loads(str(excinfo.value))
    assert payload == {"error": "retrieval_overloaded", "reason": "queue_full", "retry_after_seconds": 1.5}


# --- BUG-002 and PERF-003 --------------------------------------------------------------------


class _ReleasingLimiter:
    def __init__(self) -> None:
        self.released: list[tuple[str, str]] = []

    def check(self, tenant, key, cost=1.0) -> None:
        pass

    async def release_idempotency_reservation(self, tenant, idempotency_key) -> None:
        self.released.append((tenant, idempotency_key))


def test_an_ingest_refused_before_any_write_releases_its_reservation(tmp_path: Path, monkeypatch) -> None:
    """BUG-002: a preflight refusal in recall_ingest must free the idempotency key.

    Invariant: when ingest is refused before writing (IndexPreflightError), the reservation is
    released. Failure mode caught: the key stays reserved, so the retry is told the mutation may
    have committed although nothing ran.
    """
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path / "index-root"))

    def refused(*args, **kwargs):
        raise IndexPreflightError("refused before any write")

    setattr_on_server(monkeypatch, "ingest_into_serving_store", refused)
    limiter = _ReleasingLimiter()
    with pytest.raises(IndexPreflightError):
        _run(
            "recall_ingest",
            _authenticated(_Registry(), limiter),
            monkeypatch,
            _Token([SCOPE_WRITE]),
            files=[{"name": "memo.md", "content_b64": "bWVtb3J5"}],
            idempotency_key="key-1",
        )
    assert limiter.released == [("acme", "key-1")]


def test_ingest_stages_uploads_off_the_event_loop(tmp_path: Path, monkeypatch) -> None:
    """PERF-003: decoding and writing up to 50 MiB of uploads must not run on the event loop.

    Invariant: `stage_uploads` runs on a worker thread. Failure mode caught: it runs on the loop
    thread and stalls every other request for the duration.
    """
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path / "index-root"))
    seen: list[int] = []

    def staged(tenant, files):
        seen.append(threading.get_ident())
        raise _Stop

    setattr_on_server(monkeypatch, "stage_uploads", staged)
    with pytest.raises(_Stop):
        _run(
            "recall_ingest",
            _authenticated(_Registry()),
            monkeypatch,
            _Token([SCOPE_WRITE]),
            files=[{"name": "memo.md", "content_b64": "bWVtb3J5"}],
        )
    assert seen and seen[0] != threading.get_ident()


# --- PERF-001 and PERF-002 -------------------------------------------------------------------


def test_the_store_registry_is_consulted_off_the_event_loop(monkeypatch) -> None:
    """PERF-001: `_require` must not run StoreRegistry.get on the event loop.

    Invariant: the registry lookup, which can do PostgreSQL work under a process-wide lock, runs
    on a worker thread. Failure mode caught: it runs on the loop thread.
    """
    registry = _Registry()
    setattr_on_server(monkeypatch, "calibration_status", lambda store: {})
    _run("recall_calibration_status", _authenticated(registry), monkeypatch, _Token([SCOPE_READ]))
    assert registry.get_threads and threading.get_ident() not in registry.get_threads


def test_forget_resolves_the_shadow_store_off_the_event_loop(monkeypatch) -> None:
    """PERF-002: the shadow-store lookup in recall_forget must not run on the event loop.

    Invariant: `get_shadow` runs on a worker thread. Failure mode caught: it runs on the loop
    thread, where it holds the registry lock across a control-plane read.
    """
    registry = _Registry()

    def stop(*args, **kwargs):
        raise _Stop

    setattr_on_server(monkeypatch, "forget_memory", stop)
    with pytest.raises(_Stop):
        _run("recall_forget", _authenticated(registry), monkeypatch, _Token([SCOPE_FORGET]), sources=["memo.md"])
    assert registry.shadow_threads and threading.get_ident() not in registry.shadow_threads


# --- OIDC: STAKES-002, BUG-003, PERF-005, CODE-003 -------------------------------------------


@pytest.fixture(scope="module")
def keypair():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key, key.public_key()


def _jwks(public_key) -> dict:
    from jwt.algorithms import RSAAlgorithm

    data = json.loads(RSAAlgorithm.to_jwk(public_key))
    data.update({"kid": "key-1", "use": "sig", "alg": "RS256"})
    return {"keys": [data]}


def _token(private_key, *, iss: str = ISSUER) -> str:
    now = int(time.time())
    claims = {
        "iss": iss,
        "aud": AUDIENCE,
        "iat": now,
        "nbf": now,
        "exp": now + 300,
        "sub": "user-1",
        "tenant": "acme",
        "scope": f"{SCOPE_READ} {SCOPE_WRITE}",
    }
    return jwt.encode(claims, private_key, algorithm="RS256", headers={"kid": "key-1"})


def test_an_issuer_whose_iss_ends_in_a_slash_is_accepted(keypair) -> None:
    """STAKES-002: an IdP that puts a trailing slash in `iss` (Auth0) must still authenticate.

    Invariant: a genuine token with `iss` = the configured issuer plus "/" validates. Failure
    mode caught: the config strips the slash and PyJWT compares exactly, so every token is
    refused as bad_issuer while discovery looks healthy.
    """
    private, public = keypair
    jwks = _jwks(public)
    validator = OidcValidator(OidcConfig(issuer=ISSUER + "/", audience=AUDIENCE), _jwks_fetcher=lambda: jwks)
    principal = validator.validate(_token(private, iss=ISSUER + "/"))
    assert principal.tenant == "acme"


def test_cold_waiters_share_a_failed_fetch_instead_of_repeating_it(keypair) -> None:
    """BUG-003: during an IdP outage with no cached keys, N callers cost one fetch, not N.

    Invariant: callers queued behind a failing cold fetch fail with it. Failure mode caught: each
    waiter repeats the fetch in turn, so caller N waits N timeouts and holds a worker thread.
    """
    private, _public = keypair
    fetches: list[int] = []
    gate = threading.Barrier(5)

    def failing() -> dict:
        fetches.append(1)
        time.sleep(0.3)
        raise OSError("identity provider unreachable")

    validator = OidcValidator(OidcConfig(issuer=ISSUER, audience=AUDIENCE), _jwks_fetcher=failing)
    token = _token(private)
    outcomes: list[str] = []

    def call() -> None:
        gate.wait()
        try:
            validator.validate(token)
            outcomes.append("ok")
        except IdentityProviderUnavailable:
            outcomes.append("unavailable")

    threads = [threading.Thread(target=call) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert outcomes == ["unavailable"] * 5
    assert len(fetches) == 1


def test_a_failed_refresh_backs_off_while_stale_keys_are_served(keypair) -> None:
    """PERF-005: after a failed scheduled refresh, the next request must not refetch at once.

    Invariant: inside the stale window, a failed refresh is retried no sooner than the backoff.
    Failure mode caught: every request during an outage starts a new fetch against the IdP.
    """
    private, public = keypair
    jwks = _jwks(public)
    now = [1_000_000.0]
    fetches: list[int] = []

    def fetcher() -> dict:
        fetches.append(1)
        if len(fetches) == 1:
            return jwks
        raise OSError("identity provider unreachable")

    config = OidcConfig(issuer=ISSUER, audience=AUDIENCE)
    validator = OidcValidator(config, _jwks_fetcher=fetcher, _clock=lambda: now[0])
    token = _token(private)
    validator.validate(token)
    now[0] += config.jwks_refresh_s + 1
    validator.validate(token)  # due: the refresh fails and the stale keys are served
    now[0] += 1
    validator.validate(token)  # inside the backoff: no new fetch
    assert len(fetches) == 2


def test_a_lone_oidc_tuning_key_is_a_partial_block(monkeypatch) -> None:
    """CODE-003: setting only an OIDC tuning key, with no issuer, must be refused.

    Invariant: every RECALL_OIDC_* key counts toward the partial-block guard. Failure mode
    caught: the two tuning keys were string literals the derived key list could not see, so a
    misspelt issuer next to them booted static tokens with an OIDC policy applying to nothing.
    """
    for key in ("RECALL_OIDC_JWKS_REFRESH_SECONDS", "RECALL_OIDC_MAX_TOKEN_LIFETIME_SECONDS"):
        with pytest.raises(AuthConfigError):
            oidc_env_present({key: "60"})


# --- ENV-002 ---------------------------------------------------------------------------------


def test_main_configures_logging_before_building_the_server(monkeypatch) -> None:
    """ENV-002: build_server's auth and trust warnings must reach the configured handler.

    Invariant: `configure_logging` runs before `build_server`. Failure mode caught: the order is
    reversed, so startup warnings bypass RECALL_LOG_FORMAT=json and INFO lines are dropped.
    """
    order: list[str] = []
    setattr_on_server(monkeypatch, "bootstrap_settings", lambda: Settings.from_env({}))
    monkeypatch.setattr(server, "configure_logging", lambda **kwargs: order.append("logging"))

    def built(settings):
        order.append("build")
        raise _Stop

    monkeypatch.setattr(server, "build_server", built)
    with pytest.raises(_Stop):
        server.main()
    assert order == ["logging", "build"]


# --- ENV-001 ---------------------------------------------------------------------------------


def test_the_documented_jwks_refresh_default_is_the_one_the_code_applies() -> None:
    """ENV-001: the schema behind .env.example and the generated docs must state the real default.

    Invariant: the documented RECALL_OIDC_JWKS_REFRESH_SECONDS default equals the value the
    validator uses when the variable is unset. Failure mode caught: the docs said 300 s while the
    code applied 900 s, so a withdrawn signing key kept verifying three times longer than an
    operator planned for. `settings.py` cannot import the constant (it would load PyJWT), so this
    test is what keeps the two from drifting.
    """
    from recall_mcp.oidc import DEFAULT_JWKS_REFRESH_S
    from recall_mcp.settings import ENVIRONMENT_SCHEMA

    (spec,) = [s for s in ENVIRONMENT_SCHEMA if s.name == "RECALL_OIDC_JWKS_REFRESH_SECONDS"]
    assert spec.default == str(DEFAULT_JWKS_REFRESH_S)

@pytest.mark.parametrize("tool", ["recall_report_use", "recall_report_stale"])
def test_policy_report_preserves_unrecoverable_receipt_status(monkeypatch, tool):
    """FIX-006. Both policy report retries raised KeyError before returning reconciliation."""
    from recall_mcp.limits import IdempotencyResultMissing

    class MissingReceipt:
        requires_idempotency = True

        async def check(self, tenant, key, **kwargs):
            if not kwargs["read_only"]:
                raise IdempotencyResultMissing(kwargs["idempotency_key"])

    state = _authenticated(_Registry(), MissingReceipt())
    state["source_security_policy"] = SourceSecurityPolicy((SourceRule("public"),))
    arguments = {"task": "test", "effect": "no_difference"} if tool.endswith("use") else {
        "stale_source": "old.md", "replacing_source": "new.md",
        "stale_quote": "an obsolete passage in a memo", "current_quote": "the corrected passage in a memo",
    }
    try:
        out = _run(tool, state, monkeypatch, _Token([SCOPE_READ, SCOPE_WRITE]), idempotency_key="pending", **arguments)
    except KeyError as exc:
        pytest.fail(f"report retry parsed reconciliation as a source receipt: {exc}")
    assert json.loads(out)["status"] == "reconciliation_required"


def _scoped_prior_http_fixture(tmp_path, monkeypatch):
    """Build an authenticated Streamable HTTP app around a real LiteStore and retriever."""
    import secrets
    from contextlib import asynccontextmanager

    from recall.lite import LiteStore
    from recall.retrieval_plan import RetrievalPlanResolver
    from recall.scope_prior import MAX_WEIGHT, ScopePrior
    import recall.trust as trust
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp.server.transport_security import TransportSecuritySettings
    import httpx2

    policy = SourceSecurityPolicy((
        SourceRule("alpha", principals=frozenset({"intruder", "owner"})),
        SourceRule("beta", principals=frozenset({"intruder", "owner"})),
        SourceRule("private", principals=frozenset({"owner"})),
    ))
    store = LiteStore(tmp_path / "scope-prior.db", dim=2, tenant="acme")
    chunks = [
        Chunk(
            "beta-1", "/corpus/beta/1.md", "release memo one",
            {"file": "beta/1.md", "security_policy_digest": policy.digest},
        ),
        Chunk(
            "beta-2", "/corpus/beta/2.md", "release memo two",
            {"file": "beta/2.md", "security_policy_digest": policy.digest},
        ),
        Chunk(
            "alpha-3", "/corpus/alpha/3.md", "release memo three",
            {"file": "alpha/3.md", "security_policy_digest": policy.digest},
        ),
        Chunk(
            "private-4", "/corpus/private/4.md", "private release memo",
            {"file": "private/4.md", "security_policy_digest": policy.digest},
        ),
    ]
    store.upsert(chunks, [
        [0.95, 0.3122499], [0.85, 0.5267827], [0.75, 0.6614378], [0.99, 0.14106736],
    ])
    excluded_centroid = {"vector": [0.7, 0.714142842854285]}
    centroid_scopes = []

    def scope_centroids(dimension="folder", min_chunks=1, scope=None):
        centroid_scopes.append(scope)
        rows = [
            ("alpha", 9, [0.8, 0.6]),
            ("beta", 9, [0.6, 0.8]),
            ("private", 9, list(excluded_centroid["vector"])),
        ]
        if scope is not None:
            rows = [
                row for row in rows
                if scope.matches_source_policy(f"{row[0]}/entry.md", policy.digest)
            ]
        return rows

    store.scope_centroids = scope_centroids

    class Registry:
        control_plane = None

        def get(self, tenant):
            assert tenant == "acme"
            return store

    class FixedEmbedder:
        name = "scope-prior-test"
        dim = 2

        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    intruder_token, owner_token = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    token_file = tmp_path / "tokens.json"
    token_file.write_text(json.dumps({
        "principals": [
            {"name": "intruder", "token": intruder_token, "tenant": "acme", "scopes": ["recall:read"]},
            {"name": "owner", "token": owner_token, "tenant": "acme", "scopes": ["recall:read"]},
        ]
    }), encoding="utf-8")
    token_file.chmod(0o600)
    settings = Settings.from_env({
        "RECALL_ENV": "development",
        "RECALL_TRUST_MODE": "development",
        "RECALL_SEARCH_EVIDENCE": "off",
        "RECALL_TRANSPORT": "streamable-http",
        "RECALL_MCP_STATELESS": "0",
        "RECALL_DSN": f"sqlite:///{store.path.as_posix()}",
        "RECALL_AUTH_MODE": "static",
        "RECALL_AUTH_TOKENS_FILE": str(token_file),
        "RECALL_AUTH_ISSUER_URL": "http://127.0.0.1",
        "RECALL_AUTH_RESOURCE_URL": "http://127.0.0.1",
    })
    embedder = FixedEmbedder()
    runtime_state = {
        "store": None,
        "stores": Registry(),
        "embedder": embedder,
        "calibration": None,
        "settings": settings,
        "source_security_policy": policy,
        "retrieval_plan_resolver": RetrievalPlanResolver.from_env(settings.env),
    }

    @asynccontextmanager
    async def lifespan(_server):
        yield runtime_state

    monkeypatch.setattr(server, "_make_lifespan", lambda *_args, **_kwargs: lifespan)
    real_build_retriever = trust._build_retriever

    def build_retriever_with_enabled_prior(*args, **kwargs):
        retriever, skipped, graph = real_build_retriever(*args, **kwargs)
        retriever._scope_prior = ScopePrior(weight=MAX_WEIGHT, min_chunks=1)
        return retriever, skipped, graph

    # Keep the production trust path, retriever builder, HybridRetriever.search, and prior call.
    monkeypatch.setattr(trust, "_build_retriever", build_retriever_with_enabled_prior)
    mcp_server = build_server(settings)
    app = mcp_server.streamable_http_app(
        stateless_http=False,
        transport_security=TransportSecuritySettings(allowed_hosts=["127.0.0.1"]),
    )
    url = "http://127.0.0.1/mcp"

    async def call_search(token, *, query, k):
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1",
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            async with streamable_http_client(url, http_client=client) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(
                        "recall_search", {"query": query, "k": k}
                    )
                    body = "\n".join(
                        item.text for item in result.content if isinstance(getattr(item, "text", None), str)
                    )
                    assert not result.is_error, body
                    return json.loads(body)

    return app, call_search, settings, store, policy, excluded_centroid, centroid_scopes, intruder_token, owner_token


def test_mcp_client_intruder_search_ignores_excluded_centroid_changes(tmp_path, monkeypatch):
    """Authenticated MCP client searches cannot order allowed hits by excluded data.

    Red proof: red_proofs.toml#scope-prior-request-scope-filters-centroids.
    """
    app, call_search, _settings, store, policy, excluded, scopes, intruder, _owner = (
        _scoped_prior_http_fixture(tmp_path, monkeypatch)
    )

    async def scenario():
        async with app.router.lifespan_context(app):
            first = await call_search(intruder, query="unshared phrase", k=3)
            excluded["vector"] = [1.0, 0.0]
            second = await call_search(intruder, query="unshared phrase", k=3)
            return first, second

    try:
        first, second = asyncio.run(scenario())
        first_order = [hit["chunk_id"] for hit in first["hits"]]
        second_order = [hit["chunk_id"] for hit in second["hits"]]
        assert first_order == second_order == ["beta-1", "alpha-3", "beta-2"]
        assert "private-4" not in first_order
        assert len(scopes) == 2
        assert all(
            scope is not None
            and scope.source_prefixes == ("alpha", "beta")
            and scope.security_policy_digest == policy.digest
            for scope in scopes
        )
    finally:
        store.close()


def test_mcp_client_owner_control_reads_the_same_query_scope(tmp_path, monkeypatch):
    """The owner can read the denied-to-intruder source through the same MCP request."""
    app, call_search, _settings, store, _policy, excluded, _scopes, _intruder, owner = (
        _scoped_prior_http_fixture(tmp_path, monkeypatch)
    )
    excluded["vector"] = [1.0, 0.0]

    async def scenario():
        async with app.router.lifespan_context(app):
            return await call_search(owner, query="unshared phrase", k=3)

    try:
        result = asyncio.run(scenario())
        ids = [hit["chunk_id"] for hit in result["hits"]]
        assert "private-4" in ids
    finally:
        store.close()


@pytest.fixture
def _approval_server(monkeypatch):
    excerpt = "Sample note."
    content_hash = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()
    claim = HeldSupersession("mem/new.md", "new.md", ("mem/old.md",), revision=content_hash)
    store = SimpleNamespace(
        tenant="approval-fixture",
        held_supersessions=lambda: [claim],
        texts_for_sources=Mock(return_value=[(excerpt, {"content_hash": content_hash})]),
        approve_supersession=Mock(),
    )

    def build(settings):
        registry = SimpleNamespace(get=Mock(return_value=store)) if settings.transport != "stdio" else None
        state = {"embedder": None, "store": store, "stores": registry, "settings": settings}

        @asynccontextmanager
        async def lifespan(_server):
            yield state

        monkeypatch.setattr(server, "_make_lifespan", lambda *_args: lifespan)
        return build_server(settings), registry

    return build, claim, store


def test_http_supersession_approval_requires_operator_cli(tmp_path, monkeypatch, _approval_server):
    """See `red_proofs.toml#supersession-approval-dialog-allows-http`."""
    build, claim, store = _approval_server
    token = secrets.token_urlsafe(24)
    token_file = tmp_path / "approval-principals.json"
    token_file.write_text(json.dumps({"principals": [{
        "name": "fixture-http-delegate", "token": token, "tenant": store.tenant,
        "scopes": [SCOPE_READ, SCOPE_WRITE],
    }]}), encoding="utf-8")
    token_file.chmod(0o600)
    mcp_server, registry = build(Settings.from_env({
        "RECALL_ENV": "development",
        "RECALL_TRANSPORT": "streamable-http",
        "RECALL_AUTH_MODE": "static",
        "RECALL_AUTH_TOKENS_FILE": str(token_file),
        "RECALL_AUTH_ISSUER_URL": "http://127.0.0.1",
        "RECALL_AUTH_RESOURCE_URL": "http://127.0.0.1",
    }))
    decline = AsyncMock(return_value=ElicitResult(action="decline"))
    monkeypatch.setattr(Context, "elicit", decline)
    app = mcp_server.streamable_http_app(
        stateless_http=False,
        transport_security=TransportSecuritySettings(allowed_hosts=["127.0.0.1"]),
    )

    async def call():
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                headers={"Authorization": f"Bearer {token}"},
            ) as client,
            streamable_http_client("http://127.0.0.1/mcp", http_client=client) as (read, write),
            ClientSession(read, write, read_timeout_seconds=10, elicitation_callback=decline) as session,
        ):
            await session.initialize()
            return await session.call_tool("recall_approve_supersession", {"source": claim.source})

    result = asyncio.run(call())
    assert not result.is_error, result.content
    registry.get.assert_called_once_with(store.tenant)
    decline.assert_not_awaited()
    receipt = json.loads(result.content[0].text)
    assert receipt["decision"] == "not_asked"
    assert receipt["person_runs"].split()[:2] == ["recall", "supersession"]
    store.texts_for_sources.assert_not_called()
    store.approve_supersession.assert_not_called()


def test_stdio_owner_is_shown_supersession_approval_dialog(monkeypatch, _approval_server):
    """See `red_proofs.toml#supersession-approval-dialog-refuses-stdio`."""
    build, claim, store = _approval_server
    mcp_server, _registry = build(Settings.from_env({"RECALL_TRANSPORT": "stdio"}))
    decline = AsyncMock(return_value=ElicitResult(action="decline"))

    async def call():
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            @asynccontextmanager
            async def stdio():
                yield server_streams

            monkeypatch.setattr(sdk_server, "stdio_server", stdio)
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(mcp_server.run_stdio_async)
                async with ClientSession(
                    *client_streams, read_timeout_seconds=10, elicitation_callback=decline,
                    client_info=Implementation(name="fixture-local-owner", version="1"),
                ) as session:
                    await session.initialize()
                    result = await session.call_tool("recall_approve_supersession", {"source": claim.source})
                tasks.cancel_scope.cancel()
                return result

    result = asyncio.run(call())
    assert not result.is_error, result.content
    decline.assert_awaited_once()
    assert "Sample note." in decline.await_args.args[1].message
    assert json.loads(result.content[0].text)["decision"] == "not_approved"
    store.approve_supersession.assert_not_called()


def test_operator_cli_handoff_includes_the_legacy_store(monkeypatch, _approval_server):
    """See `red_proofs.toml#supersession-approval-operator-context-omitted`."""
    build, claim, store = _approval_server
    store.table = "approval_fixture_chunks"
    mcp_server, _registry = build(Settings.from_env({"RECALL_TRANSPORT": "stdio"}))

    async def call():
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            @asynccontextmanager
            async def stdio():
                yield server_streams

            monkeypatch.setattr(sdk_server, "stdio_server", stdio)
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(mcp_server.run_stdio_async)
                async with ClientSession(*client_streams, read_timeout_seconds=10) as session:
                    await session.initialize()
                    result = await session.call_tool("recall_approve_supersession", {"source": claim.source})
                tasks.cancel_scope.cancel()
                return result

    result = asyncio.run(call())
    assert not result.is_error, result.content
    receipt = json.loads(result.content[0].text)
    assert receipt["decision"] == "not_asked"
    assert receipt["person_runs"] == "recall supersession list"
    store.texts_for_sources.assert_not_called()
    store.approve_supersession.assert_not_called()
    assert receipt.get("operator_context") == {"tenant": "approval-fixture", "table": "approval_fixture_chunks"}


def test_policy_stale_report_uses_only_named_lite_rows(tmp_path, monkeypatch):
    """FIX-006. The pre-fix Lite report attempted a full body scan before resolving names."""
    from recall.lite import LiteStore
    from recall.security_policy import AccessContext
    from recall_mcp.stale_reports_api import report_stale

    with LiteStore(tmp_path / "memory.db", dim=4) as store:
        policy = SourceSecurityPolicy((SourceRule("public"),))
        old = "The old memo names the earlier deadline."
        new = "The replacement names the approved deadline."
        store.upsert([
            Chunk("old", "/one/old.md", old, {"file": "public/old.md", "security_policy_digest": policy.digest}),
            Chunk("new", "/two/new.md", new, {"file": "public/new.md", "security_policy_digest": policy.digest}),
            Chunk("hidden", "/three/old.md", "unrelated", {"file": "private/old.md", "security_policy_digest": policy.digest}),
        ], [[0.1] * 4] * 3)

        def whole_corpus():
            pytest.fail("the report attempted to read the whole Lite corpus")

        monkeypatch.setattr(store, "iter_chunks", whole_corpus)
        result = report_stale(
            store, stale_source="old.md", replacing_source="new.md", stale_quote=old,
            current_quote=new, task=None, sidecar=False, security_policy=policy,
            access_context=AccessContext("reader", store.tenant),
        )
        assert result["queued"]
        assert result["stale_source"] == "/one/old.md"
