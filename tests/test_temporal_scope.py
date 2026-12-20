"""Temporal questions are set aside from the image tenant before anything is embedded.

The stores here are fakes that raise on any use past their tenant, so a test that expects the gate
to run sees `_Reached`, and a test that expects it not to run sees an out of scope result.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from recall import eval_clock
from recall.cli_commands import EXIT_ABSTAINED, EXIT_OUT_OF_SCOPE
from recall.cli_commands._shared import _print_result
from recall.cli_commands.search_cmd import _exit_for
from recall.decision_ledger import DecisionLedger
from recall.evidence import build_evidence_bundle
from recall.multimodal import MULTIMODAL_TENANT
from recall.temporal_scope import (
    TEMPORAL_RULE_DIGEST,
    is_temporal_question,
    out_of_scope_result,
)
from recall.timing import TimedEmbedder
from recall.trust import trusted_search
from recall.application.retrieval import OUT_OF_SCOPE_ADVICE, _evidence_advice, _search_advice

#: SHA256 of the rule measured in recall-lab M5h to M5h4; a changed rule needs a new measurement.
FROZEN_RULE_DIGEST = "1b415e25f8e592e5c19cb761d682cc9ff8d71509839e228d18f6344958298cdf"


class _Reached(Exception):
    pass


class _Store:
    def __init__(self, tenant: str) -> None:
        self.tenant = tenant

    def __getattr__(self, name: str) -> object:
        raise _Reached(name)


class _Embedder:
    dim = 8
    name = "spy"

    def __init__(self, *, asks_with_image: bool = False) -> None:
        self.calls = 0
        if asks_with_image:
            self.asks_with_image = True

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        raise _Reached("embed")


def test_the_shipped_rule_is_the_measured_rule() -> None:
    """The rule served is byte for byte the rule that was measured.

    Red proof, in prose because the rule is a module constant and a ledger row names a function:
    changing `|how long ago` to `|how long since` in `recall/temporal_scope.py::TEMPORAL_RULE`
    fails this equality (seen 2026-12-06).
    """
    assert TEMPORAL_RULE_DIGEST == FROZEN_RULE_DIGEST


@pytest.mark.parametrize("question", [
    "When did I take this photo?",
    "when was the whiteboard cleaned",
    "WHAT DATE was the concert?",
    "How long did the trip last?",
    "How many days passed between the two dinners?",
    "Which did I visit first, the museum or the park?",
    "Which of the two durations is longer?",
    "Sort these events in chronological order.",
    "How long ago did I buy the camera?",
])
def test_a_question_that_asks_when_is_temporal(question: str) -> None:
    """Red proof: red_proofs.toml#temporal-rule-case-sensitive."""
    assert is_temporal_question(question)


@pytest.mark.parametrize("question", [
    "What was on the whiteboard after the review?",
    "Which camera did I use?",
    "How many cards did I play?",
    "What did I buy last week?",
])
def test_a_question_that_asks_something_else_is_not(question: str) -> None:
    assert not is_temporal_question(question)


def test_a_temporal_question_to_the_image_tenant_is_out_of_scope_without_embedding() -> None:
    """Red proof: red_proofs.toml#trust-guard-removed."""
    embedder = _Embedder()
    reached = None
    try:
        result = trusted_search(_Store(MULTIMODAL_TENANT), embedder, "When did I take this photo?")
    except _Reached as exc:
        reached = str(exc)
    assert reached is None, f"the search ran past the scope check and reached {reached}"
    assert result.decision_state == "out_of_scope"
    assert result.abstained and result.hits == []
    assert result.calibration_status == "not_consulted"
    assert embedder.calls == 0


def test_out_of_scope_still_requires_positive_k() -> None:
    """Red proof: red_proofs.toml#temporal-scope-validates-k."""
    with pytest.raises(ValueError, match="k must be >= 1"):
        trusted_search(_Store(MULTIMODAL_TENANT), _Embedder(), "When did I take this photo?", k=0)


def test_out_of_scope_records_the_effective_evaluation_times(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#temporal-scope-ledger-times."""
    when = datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(eval_clock, "now", lambda: when)
    ledger = Mock(spec=DecisionLedger)

    result = trusted_search(
        _Store(MULTIMODAL_TENANT), _Embedder(), "When did I take this photo?", ledger=ledger,
    )

    ledger.record_decision.assert_called_once_with(result, k=5, valid_time=when, known_as_of=when)


def test_a_temporal_question_to_a_text_tenant_is_searched() -> None:
    """Red proof: red_proofs.toml#trust-guard-every-tenant."""
    with pytest.raises(_Reached):
        trusted_search(_Store("memory"), _Embedder(), "When did I take this photo?")


def test_a_temporal_question_with_an_image_is_searched() -> None:
    """The image flag survives the timing wrapper every MCP retrieval adds.

    Red proof: red_proofs.toml#timed-embedder-drops-image-flag.
    """
    embedder = TimedEmbedder(_Embedder(asks_with_image=True))
    with pytest.raises(_Reached):
        trusted_search(_Store(MULTIMODAL_TENANT), embedder, "When did I take this photo?")


def test_an_out_of_scope_search_prints_its_own_label(capsys: pytest.CaptureFixture[str]) -> None:
    """Red proof: red_proofs.toml#cli-out-of-scope-label."""
    result = out_of_scope_result("When did I take this photo?", MULTIMODAL_TENANT)

    _print_result(result)

    assert capsys.readouterr().out.startswith("[OUT OF SCOPE]")


def test_an_out_of_scope_search_exits_with_its_own_status() -> None:
    """Red proof: red_proofs.toml#out-of-scope-exits-as-abstention."""
    with pytest.raises(SystemExit) as exited:
        _exit_for(True, "out_of_scope")
    assert exited.value.code == EXIT_OUT_OF_SCOPE
    with pytest.raises(SystemExit) as exited:
        _exit_for(True, "corpus_gap")
    assert exited.value.code == EXIT_ABSTAINED


def test_an_out_of_scope_result_is_advised_as_such() -> None:
    """Red proof: red_proofs.toml#out-of-scope-advised-as-abstention."""
    result = out_of_scope_result("When did I take this photo?", MULTIMODAL_TENANT)
    assert _search_advice(result, [], reasoning_available=False) == OUT_OF_SCOPE_ADVICE


def test_an_out_of_scope_bundle_is_advised_as_such() -> None:
    """Red proof: red_proofs.toml#out-of-scope-bundle-advised-as-abstention."""
    bundle = build_evidence_bundle(out_of_scope_result("When did I take this photo?", MULTIMODAL_TENANT))
    assert bundle.decision_state == "out_of_scope"
    assert _evidence_advice(bundle) == OUT_OF_SCOPE_ADVICE
