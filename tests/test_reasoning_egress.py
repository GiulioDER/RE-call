"""With a source policy, reasoning sends evidence to a hosted model only for a caller with egress.

The answer and expansion tests run `_execute_reasoning_query` with the real providers; the proof
tests run the registered MCP tool. Only retrieval and the network are replaced.
"""

from __future__ import annotations

import io
import json
import runpy
import ssl
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from urllib import request

import pytest

from recall import answer_provider, model_http
from recall.application import reasoning_engine
from recall.application import retrieval as retrieval_module
from recall.proof_provider import resolve_proof_provider
from recall.reasoning import ReasoningPolicy
from recall.reasoning_expansion import OpenAIExpansionProvider, resolve_expansion_provider
from recall.reasoning_planner import ReasoningBudget
from recall.security_policy import SOURCE_POLICY_ENV, AccessContext, SourceRule, SourceSecurityPolicy
from recall.trust_policy import TrustPolicy
from tests import test_mcp_evidence_proof as proof_tool
from tests.server_modules import setattr_on_server
from tests.test_reasoning_api import _chunk, _hit, _result

POLICY = SourceSecurityPolicy((SourceRule("notes"),))
NO_EGRESS = AccessContext("alice", "acme")
EGRESS = AccessContext("alice", "acme", egress_allowed=True)
HOSTED = "https://openrouter.ai/api/v1"
REPLY = json.dumps({"answer": "Ada.", "citations": ["c1"], "insufficient_evidence": False})

without_egress = pytest.mark.parametrize("caller", [None, NO_EGRESS], ids=["unidentified", "no-egress"])
policy_not_passed = pytest.mark.parametrize("caller", [None, EGRESS], ids=["unidentified", "egress"])
allowed = pytest.mark.parametrize(
    ("policy", "caller"), [(None, None), (POLICY, EGRESS)], ids=["no-policy", "egress"]
)


@pytest.fixture(autouse=True)
def _no_configured_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SOURCE_POLICY_ENV, raising=False)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The address of every request the answer and proof providers make."""
    urls: list[str] = []

    def respond(req: Any, timeout: float) -> io.BytesIO:
        urls.append(req.full_url)
        message = {"content": REPLY}
        return io.BytesIO(json.dumps({"message": message, "choices": [{"message": message}]}).encode())

    monkeypatch.setattr(answer_provider, "NO_REDIRECT_OPENER", SimpleNamespace(open=respond))
    monkeypatch.setattr(answer_provider, "DIRECT_OPENER", SimpleNamespace(open=respond))
    monkeypatch.setattr(answer_provider.request, "urlopen", respond)
    return urls


def _provider(name: str, base_url: str, **settings: str) -> Any:
    return answer_provider.resolve_answer_provider({
        "RECALL_REASONING_ANSWER_ENABLED": "1",
        "RECALL_REASONING_ANSWER_PROVIDER": name,
        "RECALL_REASONING_ANSWER_MODEL": "m",
        "RECALL_REASONING_ANSWER_BASE_URL": base_url,
        "RECALL_REASONING_ANSWER_API_KEY": "test-key",
        **settings,
    })


def _ask(
    monkeypatch: pytest.MonkeyPatch, policy: SourceSecurityPolicy | None,
    caller: AccessContext | None, *, answer: Any = None, expand: bool = False,
) -> Any:
    found = _result(_hit(_chunk("c1", "notes/owner.md", "The owner is Ada.")))
    executed = SimpleNamespace(
        result=found, profile=SimpleNamespace(name="quality"), candidate_trace=None, query_vector=None,
    )
    monkeypatch.setattr(retrieval_module, "_retrieve_trusted", lambda *_a, **_k: executed)
    return reasoning_engine._execute_reasoning_query(
        SimpleNamespace(tenant="acme", generation_id="gen_1"), object(), "who owns it",
        source=None, k=5, calibration=None, policy=TrustPolicy.development(),
        security_policy=policy, access_context=caller, graph_expansion="off",
        expand_retrieval=expand, answer_provider=answer,
        reasoning_policy=ReasoningPolicy(name="evidence_assembly", allow_retrieval_expansion=expand),
        budget=ReasoningBudget(max_model_calls=1), as_of=None,
    )


@without_egress
@pytest.mark.parametrize(
    ("name", "base_url"),
    [("openrouter", HOSTED), ("openai", "https://models.example/v1"), ("ollama", "http://192.0.2.7:11434")],
    ids=["openrouter", "openai", "remote-ollama"],
)
def test_a_policy_keeps_evidence_from_a_hosted_answer_model(monkeypatch, sent, name, base_url, caller) -> None:
    """red_proofs.toml#reasoning-answer-ignores-caller-egress"""
    response = _ask(monkeypatch, POLICY, caller, answer=_provider(name, base_url))
    assert sent == [], f"evidence left the host for {sent}"
    assert (response.outcome, response.answer, response.refusal_reason) == (
        "abstained", None, "egress_not_allowed",
    )
    assert [item.chunk_id for item in response.trusted_evidence.items] == ["c1"]


@policy_not_passed
def test_a_configured_policy_not_passed_keeps_evidence_from_a_hosted_answer_model(
    monkeypatch, sent, caller
) -> None:
    """red_proofs.toml#reasoning-ignores-unapplied-policy"""
    monkeypatch.setenv(SOURCE_POLICY_ENV, "policy.json")
    response = _ask(monkeypatch, None, caller, answer=_provider("openrouter", HOSTED))
    assert sent == [], f"evidence left the host for {sent}"
    assert (response.outcome, response.answer, response.refusal_reason) == (
        "abstained", None, "egress_not_allowed",
    )
    assert [item.chunk_id for item in response.trusted_evidence.items] == ["c1"]


@allowed
def test_a_permitted_caller_reaches_the_hosted_answer_model(monkeypatch, sent, policy, caller) -> None:
    """red_proofs.toml#reasoning-answer-refuses-every-hosted-model"""
    response = _ask(monkeypatch, policy, caller, answer=_provider("openrouter", HOSTED))
    assert (len(sent), response.outcome, response.answer) == (1, "answered", "Ada.")


@pytest.mark.parametrize(
    ("name", "base_url"),
    [("ollama", "http://127.0.0.1:11434"), ("ollama", "http://localhost:11434"), ("openai", "http://[::1]:8000/v1")],
    ids=["ollama-ipv4", "ollama-localhost", "openai-ipv6"],
)
def test_a_model_on_this_host_needs_no_egress(monkeypatch, sent, name, base_url) -> None:
    """red_proofs.toml#reasoning-answer-refuses-a-local-model"""
    response = _ask(monkeypatch, POLICY, NO_EGRESS, answer=_provider(name, base_url))
    assert (len(sent), response.outcome, response.answer) == (1, "answered", "Ada.")


def _expansion(monkeypatch: pytest.MonkeyPatch, base_url: str) -> list[str]:
    prompts: list[str] = []

    def create(**call: Any) -> Any:
        prompts.append(call["messages"][1]["content"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"proposals": []}'))], usage=None,
        )

    client = SimpleNamespace(
        base_url=base_url, chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    monkeypatch.setattr(
        reasoning_engine, "resolve_expansion_provider",
        lambda: OpenAIExpansionProvider(client, model_id="m"),
    )
    return prompts


@without_egress
def test_a_policy_keeps_evidence_from_a_hosted_expansion_model(monkeypatch, caller) -> None:
    """red_proofs.toml#reasoning-expansion-ignores-caller-egress"""
    prompts = _expansion(monkeypatch, HOSTED)
    _ask(monkeypatch, POLICY, caller, expand=True)
    assert prompts == [], f"{len(prompts)} expansion calls carried evidence off the host"


@policy_not_passed
def test_a_configured_policy_not_passed_keeps_evidence_from_a_hosted_expansion_model(
    monkeypatch, caller
) -> None:
    """red_proofs.toml#reasoning-ignores-unapplied-policy"""
    monkeypatch.setenv(SOURCE_POLICY_ENV, "policy.json")
    prompts = _expansion(monkeypatch, HOSTED)
    _ask(monkeypatch, None, caller, expand=True)
    assert prompts == [], f"{len(prompts)} expansion calls carried evidence off the host"


def test_a_configured_policy_not_passed_still_allows_models_on_this_host(monkeypatch, sent) -> None:
    """red_proofs.toml#reasoning-unapplied-policy-refuses-a-local-model"""
    monkeypatch.setenv(SOURCE_POLICY_ENV, "policy.json")
    response = _ask(monkeypatch, None, None, answer=_provider("ollama", "http://127.0.0.1:11434"))
    assert (len(sent), response.outcome, response.answer) == (1, "answered", "Ada.")
    prompts = _expansion(monkeypatch, "http://127.0.0.1:8000/v1")
    _ask(monkeypatch, None, None, expand=True)
    assert len(prompts) == 1 and "The owner is Ada." in prompts[0]


@pytest.mark.parametrize(
    ("policy", "caller", "base_url"),
    [(None, None, HOSTED), (POLICY, EGRESS, HOSTED), (POLICY, NO_EGRESS, "http://127.0.0.1:8000/v1")],
    ids=["no-policy", "egress", "local-model"],
)
def test_expansion_runs_when_evidence_may_go_there(monkeypatch, policy, caller, base_url) -> None:
    """red_proofs.toml#reasoning-expansion-refuses-every-model"""
    prompts = _expansion(monkeypatch, base_url)
    _ask(monkeypatch, policy, caller, expand=True)
    assert len(prompts) == 1 and "The owner is Ada." in prompts[0]


@contextmanager
def _listener(delay: float = 0) -> Iterator[SimpleNamespace]:
    """A loopback server that records the address each chat request asks for, and answers it after
    `delay` seconds unless the block has ended by then."""
    received: list[str] = []
    arrived = threading.Event()
    ended = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
            self.rfile.read(int(self.headers["Content-Length"]))
            received.append(self.path)
            arrived.set()
            if ended.wait(delay):
                return
            message = {"role": "assistant", "content": REPLY}
            body = json.dumps({"message": message, "choices": [{"message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            """Keep the access log out of the test output."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False  # so that server_close joins the request threads
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(
            url=f"http://127.0.0.1:{server.server_port}", received=received, arrived=arrived,
        )
    finally:
        ended.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def proxied(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[SimpleNamespace, SimpleNamespace]]:
    """The proxy the environment names, and a model on this host.

    An opener reads the proxy variables when it is built, so the openers are built again here, as
    a process started with these variables builds them.
    """
    with _listener() as proxy, _listener() as model:
        for name in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.delenv(name, raising=False)
        for name in ("HTTP_PROXY", "http_proxy"):
            monkeypatch.setenv(name, proxy.url)
        monkeypatch.setattr(request, "_opener", None)
        for name, value in runpy.run_path(model_http.__file__).items():
            if isinstance(value, request.OpenerDirector):
                monkeypatch.setattr(answer_provider, name, value)
        yield proxy, model


def _reach(monkeypatch: pytest.MonkeyPatch, name: str, base_url: str, caller: AccessContext) -> None:
    if name != "expansion":
        _ask(monkeypatch, POLICY, caller, answer=_provider(name, base_url))
        return
    pytest.importorskip("openai")
    monkeypatch.setenv("RECALL_REASONING_EXPANSION", "1")
    monkeypatch.setenv("RECALL_REASONING_EXPANSION_MODEL", "m")
    monkeypatch.setenv("RECALL_REASONING_EXPANSION_API_KEY", "test-key")
    monkeypatch.setenv("RECALL_REASONING_EXPANSION_BASE_URL", base_url)
    _ask(monkeypatch, POLICY, caller, expand=True)


every_client = pytest.mark.parametrize(
    ("name", "path"),
    [("ollama", "/api/chat"), ("openai", "/v1/chat/completions"), ("expansion", "/v1/chat/completions")],
    ids=["ollama", "openai", "expansion"],
)


@every_client
def test_a_model_on_this_host_is_reached_without_the_proxy(monkeypatch, proxied, name, path) -> None:
    """red_proofs.toml#reasoning-local-ollama-uses-the-proxy,
    red_proofs.toml#reasoning-local-openai-uses-the-proxy and
    red_proofs.toml#reasoning-local-opener-reads-the-proxy"""
    proxy, model = proxied
    _reach(monkeypatch, name, f"{model.url}/v1", NO_EGRESS)
    assert proxy.received == [], f"the proxy received {proxy.received}"
    assert model.received == [path]


@every_client
def test_a_model_on_another_host_is_reached_through_the_proxy(monkeypatch, proxied, name, path) -> None:
    """red_proofs.toml#reasoning-remote-ollama-skips-the-proxy and
    red_proofs.toml#reasoning-remote-openai-skips-the-proxy"""
    proxy, model = proxied
    _reach(monkeypatch, name, "http://models.invalid/v1", EGRESS)
    assert (proxy.received, model.received) == ([f"http://models.invalid{path}"], [])


@pytest.mark.parametrize("name", ["ollama", "openai"])
def test_a_silent_model_on_this_host_times_out(name) -> None:
    """red_proofs.toml#reasoning-local-ollama-drops-its-timeout and
    red_proofs.toml#reasoning-local-openai-drops-its-timeout"""
    with _listener(delay=2) as model:
        provider = _provider(name, f"{model.url}/v1", RECALL_REASONING_ANSWER_TIMEOUT="0.3")
        with pytest.raises(TimeoutError):
            provider("system", "user")
        assert model.arrived.wait(5), "the listener received no request"
        assert len(model.received) == 1


@pytest.mark.parametrize(
    ("base_url", "local"),
    [("http://127.0.0.1:8000/v1", True), ("http://192.0.2.7:8000/v1", False), (HOSTED, False)],
    ids=["local", "remote", "hosted"],
)
def test_only_a_local_expansion_client_ignores_the_proxy(monkeypatch, base_url, local) -> None:
    """red_proofs.toml#reasoning-local-expansion-uses-the-proxy,
    red_proofs.toml#reasoning-local-expansion-reads-the-environment,
    red_proofs.toml#reasoning-local-expansion-drops-the-certificate-settings and
    red_proofs.toml#reasoning-remote-expansion-skips-the-proxy"""
    built: list[SimpleNamespace] = []

    class Client(SimpleNamespace):
        def __init__(self, **options: Any) -> None:
            super().__init__(**options)
            built.append(self)

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=Client, DefaultHttpxClient=dict))
    resolve_expansion_provider({
        "RECALL_REASONING_EXPANSION": "1",
        "RECALL_REASONING_EXPANSION_MODEL": "m",
        "RECALL_REASONING_EXPANSION_API_KEY": "test-key",
        "RECALL_REASONING_EXPANSION_BASE_URL": base_url,
    })
    assert len(built) == 1, f"{len(built)} clients were built"
    transport = getattr(built[0], "http_client", None) or {}
    assert (transport.get("trust_env"), type(transport.get("verify"))) == (
        (False, ssl.SSLContext) if local else (None, type(None))
    )
    assert built[0].timeout == 30


def test_an_unusable_proxy_does_not_stop_a_local_expansion_model(monkeypatch) -> None:
    """red_proofs.toml#reasoning-local-expansion-reads-the-environment"""
    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, "ftp://bad")
    refused = None
    with _listener() as model:
        try:
            _reach(monkeypatch, "expansion", f"{model.url}/v1", NO_EGRESS)
        except ValueError as exc:
            refused = str(exc)
    assert (refused, model.received) == (None, ["/v1/chat/completions"])


@pytest.mark.parametrize(
    ("policy", "caller", "calls"),
    [(POLICY, None, 0), (POLICY, NO_EGRESS, 0), (POLICY, EGRESS, 1), (None, None, 1)],
    ids=["unidentified", "no-egress", "egress", "no-policy"],
)
def test_evidence_proof_asks_the_caller_before_a_hosted_model(monkeypatch, sent, policy, caller, calls) -> None:
    """red_proofs.toml#reasoning-proof-ignores-caller-egress and
    red_proofs.toml#reasoning-proof-refuses-every-caller"""
    setattr_on_server(monkeypatch, "_access_context", lambda *_a: caller)
    provider = resolve_proof_provider({
        "RECALL_REASONING_PROOF_ENABLED": "1",
        "RECALL_REASONING_PROOF_MODEL": "m",
        "RECALL_REASONING_PROOF_REVISION": "pinned",
        "RECALL_REASONING_PROOF_API_KEY": "test-key",
    })
    reply = proof_tool._invoke(
        monkeypatch, proof_tool._Retriever(), provider, state={"source_security_policy": policy},
    )
    assert len(sent) == calls, f"{len(sent)} proof calls, expected {calls}"
    expected = "proof_provider_invalid" if calls else "egress_not_allowed"
    assert reply["proof_obligations"]["reason_code"] == expected
