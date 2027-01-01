"""Expansion diagnostics through the application with an offline model client."""

import sys
from types import SimpleNamespace

import pytest

from recall import reasoning_expansion
from recall.model_http import CallRateGate
from recall.security_policy import SOURCE_POLICY_ENV
from tests.test_reasoning_egress import EGRESS, NO_EGRESS, POLICY, _ask, _configure_expansion


def test_expansion_reports_when_policy_withholds_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#reasoning-expansion-reports-a-withheld-model"""
    monkeypatch.delenv(SOURCE_POLICY_ENV, raising=False)
    clients = []
    calls = []

    def create(**options):
        calls.append(options)
        message = SimpleNamespace(content='{"proposals": []}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def client(**options):
        clients.append(options)
        return SimpleNamespace(
            base_url=options["base_url"],
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        )

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client, DefaultHttpxClient=dict))
    _configure_expansion(monkeypatch, "https://expansion.example/v1")
    monkeypatch.setenv("RECALL_REASONING_EXPANSION_TIMEOUT", "30")
    rate_gate = CallRateGate(
        reasoning_expansion._EXPANSION_RATE_GATE.variable,
        "reasoning expansion",
        reasoning_expansion.ExpansionRateLimited,
    )
    monkeypatch.setattr(reasoning_expansion, "_EXPANSION_RATE_GATE", rate_gate)
    monkeypatch.setenv(rate_gate.variable, "1")

    unused = _ask(monkeypatch, POLICY, NO_EGRESS)
    assert unused.diagnostics.retrieval_expansion is None
    with monkeypatch.context() as settings:
        settings.setenv("RECALL_REASONING_EXPANSION", "0")
        missing = _ask(monkeypatch, POLICY, NO_EGRESS, expand=True)
        assert missing.diagnostics.retrieval_expansion.fallback_reason == "expansion_provider_unavailable"
    with monkeypatch.context() as settings:
        settings.setenv("RECALL_REASONING_EXPANSION_TIMEOUT", "wrong")
        with pytest.raises(ValueError, match="RECALL_REASONING_EXPANSION_TIMEOUT must be a number"):
            _ask(monkeypatch, POLICY, NO_EGRESS, expand=True)
    withheld = _ask(monkeypatch, POLICY, NO_EGRESS, expand=True)
    assert clients == calls == []

    allowed = _ask(monkeypatch, POLICY, EGRESS, expand=True)
    assert len(clients) == len(calls) == 1
    assert allowed.diagnostics.retrieval_expansion.fallback_reason == "no_expansion_proposal"
    assert withheld.refusal_reason == missing.refusal_reason == allowed.refusal_reason
    assert withheld.trusted_evidence == missing.trusted_evidence == allowed.trusted_evidence
    assert withheld.diagnostics.retrieval_expansion.fallback_reason == "egress_not_allowed"
