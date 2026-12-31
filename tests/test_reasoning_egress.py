"""With a source policy, reasoning sends evidence to a hosted model only for a caller with egress.

Most answer and expansion tests run `_execute_reasoning_query`; the others call the provider or its
resolver directly. The proof tests run the registered MCP tool with an injected caller, so they do
not cover the server's `_access_context`. Retrieval is a stand-in, and a test may also replace the
provider, its client or the network.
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
from recall.setup import probe_reasoning_model
from recall.trust_policy import TrustPolicy
from tests import test_mcp_evidence_proof as proof_tool
from tests.server_modules import setattr_on_server
from tests.test_reasoning_api import _chunk, _hit, _result

POLICY = SourceSecurityPolicy((SourceRule("notes"),))
NO_EGRESS = AccessContext("alice", "acme")
EGRESS = AccessContext("alice", "acme", egress_allowed=True)
HOSTED = "https://openrouter.ai/api/v1"
LOOPBACK = "http://127.0.0.1:11434"
REPLY = json.dumps({"answer": "Ada.", "citations": ["c1"], "insufficient_evidence": False})

without_egress = pytest.mark.parametrize("caller", [None, NO_EGRESS], ids=["unidentified", "no-egress"])
policy_not_passed = pytest.mark.parametrize("caller", [None, EGRESS], ids=["unidentified", "egress"])
allowed = pytest.mark.parametrize(
    ("policy", "caller"), [(None, None), (POLICY, EGRESS)], ids=["no-policy", "egress"]
)
cloud_names = pytest.mark.parametrize(
    "model", ["gpt-oss:120b-cloud", "x:cloud", "x:Cloud", "x: cloud"],
    ids=["suffix", "tag", "capital", "space"],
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
        "RECALL_REASONING_ANSWER_API_KEY": model_http.LOCAL_API_KEY,
        "RECALL_REASONING_ANSWER_MAX_CALLS_PER_MIN": model_http.ANSWER_RATE_OFF,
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
    [("openrouter", HOSTED), ("openai", "https://models.example/v1"), ("ollama", "http://192.168.1.20:11434")],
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


@allowed
def test_a_permitted_caller_reaches_a_cloud_model_through_this_host(monkeypatch, sent, policy, caller) -> None:
    """red_proofs.toml#reasoning-answer-refuses-every-hosted-model"""
    answer = _provider("ollama", LOOPBACK, RECALL_REASONING_ANSWER_MODEL="x:cloud")
    response = _ask(monkeypatch, policy, caller, answer=answer)
    assert (len(sent), response.outcome, response.answer) == (1, "answered", "Ada.")


@cloud_names
def test_a_policy_keeps_evidence_from_a_cloud_answer_model_behind_this_host(monkeypatch, sent, model) -> None:
    """red_proofs.toml#reasoning-answer-ignores-the-cloud-name and
    red_proofs.toml#reasoning-cloud-name-read-literally"""
    answer = _provider("ollama", LOOPBACK, RECALL_REASONING_ANSWER_MODEL=model)
    response = _ask(monkeypatch, POLICY, NO_EGRESS, answer=answer)
    assert sent == [], f"evidence for {model} went to {sent}"
    assert (response.outcome, response.answer, response.refusal_reason) == (
        "abstained", None, "egress_not_allowed",
    )


@pytest.mark.parametrize(
    ("name", "base_url", "model"),
    [
        ("ollama", LOOPBACK, "m"), ("ollama", "http://localhost:11434", "m"),
        ("openai", "http://[::1]:8000/v1", "m"), ("ollama", LOOPBACK, "qwen3:8b"),
        ("ollama", LOOPBACK, "foo-cloud"), ("ollama", LOOPBACK, "localhost:5000/foo-cloud"),
    ],
    ids=["ollama-ipv4", "ollama-localhost", "openai-ipv6", "tagged", "no-colon", "registry-port"],
)
def test_a_model_on_this_host_needs_no_egress(monkeypatch, sent, name, base_url, model) -> None:
    """red_proofs.toml#reasoning-answer-refuses-a-local-model,
    red_proofs.toml#reasoning-cloud-name-without-a-colon and
    red_proofs.toml#reasoning-cloud-name-after-a-registry-port"""
    answer = _provider(name, base_url, RECALL_REASONING_ANSWER_MODEL=model)
    response = _ask(monkeypatch, POLICY, NO_EGRESS, answer=answer)
    assert (len(sent), response.outcome, response.answer) == (1, "answered", "Ada.")


@pytest.mark.parametrize(
    ("declared", "calls"),
    [({}, 0), ({"is_local": lambda: False}, 0), ({"is_local": True}, 1)],
    ids=["undeclared", "method", "local"],
)
def test_only_a_provider_that_declares_itself_local_needs_no_egress(monkeypatch, declared, calls) -> None:
    """red_proofs.toml#reasoning-undeclared-provider-read-as-local and
    red_proofs.toml#reasoning-truthy-is-local-read-as-local"""
    prompts: list[str] = []

    def answer(system: str, user: str) -> str:
        prompts.append(user)
        return REPLY

    vars(answer).update(declared)
    response = _ask(monkeypatch, POLICY, NO_EGRESS, answer=answer)
    assert len(prompts) == calls, f"{len(prompts)} answer calls, expected {calls}"
    expected = ("answered", "Ada.", None) if calls else ("abstained", None, "egress_not_allowed")
    assert (response.outcome, response.answer, response.refusal_reason) == expected


def _expansion(monkeypatch: pytest.MonkeyPatch, base_url: str, model: str = "m") -> list[str]:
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
        reasoning_engine, "select_expansion_provider",
        lambda **_options: (OpenAIExpansionProvider(client, model_id=model), False),
    )
    return prompts


@without_egress
def test_a_policy_keeps_evidence_from_a_hosted_expansion_model(monkeypatch, caller) -> None:
    """red_proofs.toml#reasoning-expansion-ignores-caller-egress"""
    prompts = _expansion(monkeypatch, HOSTED)
    _ask(monkeypatch, POLICY, caller, expand=True)
    assert prompts == [], f"{len(prompts)} expansion calls carried evidence off the host"


@cloud_names
def test_a_policy_keeps_evidence_from_a_cloud_expansion_model_behind_this_host(monkeypatch, model) -> None:
    """red_proofs.toml#reasoning-expansion-ignores-the-cloud-name and
    red_proofs.toml#reasoning-cloud-name-read-literally"""
    prompts = _expansion(monkeypatch, LOOPBACK, model)
    _ask(monkeypatch, POLICY, NO_EGRESS, expand=True)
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
    ("policy", "caller", "base_url", "model"),
    [
        (None, None, HOSTED, "m"), (POLICY, EGRESS, HOSTED, "m"),
        (POLICY, NO_EGRESS, "http://127.0.0.1:8000/v1", "m"), (POLICY, EGRESS, LOOPBACK, "x:cloud"),
        (POLICY, NO_EGRESS, LOOPBACK, "qwen3:8b"), (POLICY, NO_EGRESS, LOOPBACK, "foo-cloud"),
    ],
    ids=["no-policy", "egress", "local-model", "egress-cloud-name", "tagged", "no-colon"],
)
def test_expansion_runs_when_evidence_may_go_there(monkeypatch, policy, caller, base_url, model) -> None:
    """red_proofs.toml#reasoning-expansion-refuses-every-model and
    red_proofs.toml#reasoning-cloud-name-without-a-colon"""
    prompts = _expansion(monkeypatch, base_url, model)
    _ask(monkeypatch, policy, caller, expand=True)
    assert len(prompts) == 1 and "The owner is Ada." in prompts[0]


@contextmanager
def _listener(delay: float = 0, redirect: str = "") -> Iterator[SimpleNamespace]:
    """A loopback server that records the address each chat request asks for, and answers it after
    `delay` seconds unless the block has ended by then, with a 307 to `redirect` if one is given."""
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
            if redirect:
                self.send_response(307)
                self.send_header("Location", redirect + self.path)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            message = {"role": "assistant", "content": REPLY}
            body = json.dumps({"message": message, "choices": [{"message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_CONNECT(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
            received.append(self.path)
            self.send_error(502)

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
        for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
            monkeypatch.setenv(name, proxy.url)
        monkeypatch.setattr(request, "_opener", None)
        for name, value in runpy.run_path(model_http.__file__).items():
            if isinstance(value, request.OpenerDirector):
                monkeypatch.setattr(answer_provider, name, value)
        yield proxy, model


def _configure_expansion(monkeypatch: pytest.MonkeyPatch, base_url: str, model: str = "m") -> None:
    monkeypatch.setenv("RECALL_REASONING_EXPANSION", "1")
    monkeypatch.setenv("RECALL_REASONING_EXPANSION_MODEL", model)
    monkeypatch.setenv("RECALL_REASONING_EXPANSION_API_KEY", model_http.LOCAL_API_KEY)
    monkeypatch.setenv("RECALL_REASONING_EXPANSION_BASE_URL", base_url)


def _reach(monkeypatch: pytest.MonkeyPatch, name: str, base_url: str, caller: AccessContext) -> None:
    if name != "expansion":
        _ask(monkeypatch, POLICY, caller, answer=_provider(name, base_url))
        return
    pytest.importorskip("openai")
    _configure_expansion(monkeypatch, base_url)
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


@pytest.mark.parametrize("name", ["ollama", "openai", "expansion"])
def test_an_https_model_on_another_host_is_reached_through_the_proxy(monkeypatch, proxied, name) -> None:
    """red_proofs.toml#reasoning-remote-ollama-skips-the-proxy and
    red_proofs.toml#reasoning-remote-openai-skips-the-proxy"""
    proxy, model = proxied
    _reach(monkeypatch, name, "https://models.invalid/v1", EGRESS)
    assert (proxy.received, model.received) == (["models.invalid:443"], [])


@pytest.mark.parametrize("name", ["ollama", "openai"])
def test_a_plain_http_model_on_the_local_network_is_reached_without_the_proxy(monkeypatch, name) -> None:
    """red_proofs.toml#reasoning-plain-http-uses-the-proxy"""
    used: list[str] = []

    def opener(label: str) -> SimpleNamespace:
        def respond(req: Any, timeout: float) -> io.BytesIO:
            used.append(label)
            message = {"content": REPLY}
            return io.BytesIO(json.dumps({"message": message, "choices": [{"message": message}]}).encode())

        return SimpleNamespace(open=respond)

    monkeypatch.setattr(answer_provider, "DIRECT_OPENER", opener("direct"))
    monkeypatch.setattr(answer_provider, "NO_REDIRECT_OPENER", opener("proxied"))
    monkeypatch.setattr(answer_provider.request, "urlopen", opener("proxied").open)
    _provider(name, "http://192.168.1.20:8000/v1")("system", "user")
    assert used == ["direct"]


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


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> list[SimpleNamespace]:
    """The options of every client built with a stand-in for the SDK."""
    clients: list[SimpleNamespace] = []

    class Client(SimpleNamespace):
        def __init__(self, **options: Any) -> None:
            super().__init__(**options)
            clients.append(self)

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=Client, DefaultHttpxClient=dict))
    return clients


def _build_expansion(monkeypatch: pytest.MonkeyPatch, base_url: str) -> None:
    resolve_expansion_provider({
        "RECALL_REASONING_EXPANSION": "1",
        "RECALL_REASONING_EXPANSION_MODEL": "m",
        "RECALL_REASONING_EXPANSION_API_KEY": model_http.LOCAL_API_KEY,
        "RECALL_REASONING_EXPANSION_BASE_URL": base_url,
    })


def _build_setup_check(monkeypatch: pytest.MonkeyPatch, base_url: str) -> None:
    monkeypatch.setattr("recall.setup_choices.module_available", lambda name: True)
    probe_reasoning_model(base_url=base_url, api_key=model_http.LOCAL_API_KEY, model="m", timeout=30)


@pytest.mark.parametrize("build", [_build_expansion, _build_setup_check], ids=["expansion", "setup"])
@pytest.mark.parametrize(
    ("base_url", "direct"),
    [
        ("http://127.0.0.1:8000/v1", True), ("https://127.0.0.1:8000/v1", True),
        ("http://192.168.1.20:8000/v1", True), (HOSTED, False),
    ],
    ids=["local", "local-https", "network", "hosted"],
)
def test_only_a_local_or_plain_http_client_ignores_the_proxy(monkeypatch, built, build, base_url, direct) -> None:
    """red_proofs.toml#reasoning-local-expansion-uses-the-proxy,
    red_proofs.toml#reasoning-local-expansion-reads-the-environment,
    red_proofs.toml#reasoning-local-expansion-drops-the-certificate-settings,
    red_proofs.toml#reasoning-local-expansion-follows-redirects,
    red_proofs.toml#reasoning-local-https-uses-the-proxy,
    red_proofs.toml#reasoning-plain-http-uses-the-proxy,
    red_proofs.toml#reasoning-remote-expansion-skips-the-proxy and
    red_proofs.toml#setup-model-check-uses-the-proxy"""
    build(monkeypatch, base_url)
    assert len(built) == 1, f"{len(built)} clients were built"
    transport = getattr(built[0], "http_client", None) or {}
    assert (transport.get("trust_env"), type(transport.get("verify"))) == (
        (False, ssl.SSLContext) if direct else (None, type(None))
    )
    assert transport.get("follow_redirects") is (False if direct else None)
    assert built[0].timeout == 30


@pytest.mark.parametrize(
    ("policy", "caller", "base_url", "model", "clients"),
    [
        (POLICY, None, HOSTED, "m", 0), (POLICY, NO_EGRESS, HOSTED, "m", 0),
        (POLICY, NO_EGRESS, LOOPBACK, "x:cloud", 0), (POLICY, EGRESS, HOSTED, "m", 1),
        (None, None, HOSTED, "m", 1), (POLICY, NO_EGRESS, LOOPBACK, "m", 1),
    ],
    ids=["unidentified", "no-egress", "cloud-name", "egress", "no-policy", "local-model"],
)
def test_an_expansion_client_is_built_only_for_a_caller_that_may_use_it(
    monkeypatch, policy, caller, base_url, model, clients
) -> None:
    """red_proofs.toml#reasoning-expansion-builds-a-withheld-client,
    red_proofs.toml#reasoning-expansion-withholds-a-local-model and
    red_proofs.toml#reasoning-expansion-withholds-from-every-caller"""
    built: list[str] = []

    def client(**options: Any) -> SimpleNamespace:
        built.append(options["base_url"])
        return SimpleNamespace(base_url=options["base_url"])

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client, DefaultHttpxClient=dict))
    _configure_expansion(monkeypatch, base_url, model)
    _ask(monkeypatch, policy, caller, expand=True)
    assert built == [base_url] * clients, f"{len(built)} clients were built, expected {clients}"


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


def test_a_local_expansion_model_that_redirects_is_not_followed(monkeypatch) -> None:
    """red_proofs.toml#reasoning-local-expansion-follows-redirects"""
    with _listener() as other, _listener(redirect=other.url) as model:
        _reach(monkeypatch, "expansion", f"{model.url}/v1", NO_EGRESS)
        assert (model.received, other.received) == (["/v1/chat/completions"], [])


@pytest.mark.parametrize(
    ("policy", "caller", "base_url", "model", "calls"),
    [
        (POLICY, None, HOSTED, "m", 0), (POLICY, NO_EGRESS, HOSTED, "m", 0), (POLICY, EGRESS, HOSTED, "m", 1),
        (None, None, HOSTED, "m", 1), (POLICY, NO_EGRESS, LOOPBACK, "x:cloud", 0),
        (POLICY, NO_EGRESS, LOOPBACK, "qwen3:8b", 1),
    ],
    ids=["unidentified", "no-egress", "egress", "no-policy", "cloud-name", "local-model"],
)
def test_evidence_proof_asks_the_caller_before_a_hosted_model(
    monkeypatch, sent, policy, caller, base_url, model, calls
) -> None:
    """red_proofs.toml#reasoning-proof-ignores-caller-egress,
    red_proofs.toml#reasoning-proof-refuses-every-caller,
    red_proofs.toml#reasoning-answer-ignores-the-cloud-name and
    red_proofs.toml#reasoning-answer-refuses-a-local-model"""
    setattr_on_server(monkeypatch, "_access_context", lambda *_a: caller)
    provider = resolve_proof_provider({
        "RECALL_REASONING_PROOF_ENABLED": "1",
        "RECALL_REASONING_PROOF_MODEL": model,
        "RECALL_REASONING_PROOF_BASE_URL": base_url,
        "RECALL_REASONING_PROOF_REVISION": "pinned",
        "RECALL_REASONING_PROOF_API_KEY": "test-key",
    })
    reply = proof_tool._invoke(
        monkeypatch, proof_tool._Retriever(), provider, state={"source_security_policy": policy},
    )
    assert len(sent) == calls, f"{len(sent)} proof calls, expected {calls}"
    expected = "proof_provider_invalid" if calls else "egress_not_allowed"
    assert reply["proof_obligations"]["reason_code"] == expected
