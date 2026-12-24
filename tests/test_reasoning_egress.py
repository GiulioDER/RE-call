"""With a source policy, reasoning sends evidence to a hosted model only for a caller with egress.

The answer and expansion tests run `_execute_reasoning_query` with the real providers; the proof
tests run the registered MCP tool. Only retrieval and the network are replaced.
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from typing import Any

import pytest

from recall import answer_provider
from recall.application import reasoning_engine
from recall.application import retrieval as retrieval_module
from recall.proof_provider import resolve_proof_provider
from recall.reasoning import ReasoningPolicy
from recall.reasoning_expansion import OpenAIExpansionProvider
from recall.reasoning_planner import ReasoningBudget
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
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
allowed = pytest.mark.parametrize(
    ("policy", "caller"), [(None, None), (POLICY, EGRESS)], ids=["no-policy", "egress"]
)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The address of every request the answer and proof providers make."""
    urls: list[str] = []

    def respond(req: Any, timeout: float) -> io.BytesIO:
        urls.append(req.full_url)
        message = {"content": REPLY}
        return io.BytesIO(json.dumps({"message": message, "choices": [{"message": message}]}).encode())

    monkeypatch.setattr(answer_provider, "NO_REDIRECT_OPENER", SimpleNamespace(open=respond))
    monkeypatch.setattr(answer_provider.request, "urlopen", respond)
    return urls


def _provider(name: str, base_url: str) -> Any:
    return answer_provider.resolve_answer_provider({
        "RECALL_REASONING_ANSWER_ENABLED": "1",
        "RECALL_REASONING_ANSWER_PROVIDER": name,
        "RECALL_REASONING_ANSWER_MODEL": "m",
        "RECALL_REASONING_ANSWER_BASE_URL": base_url,
        "RECALL_REASONING_ANSWER_API_KEY": "test-key",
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
