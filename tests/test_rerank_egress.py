"""Which passages the hosted text re-ranker may read under a source policy.

Driven through the served retrieval on a real Lite store, with the real re-ranker factory. Only the
Voyage HTTP client and the local cross-encoder's model are replaced, so nothing leaves the test.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import recall.embeddings as embeddings
import recall.rerank as rerank
from recall.application.trusted_retrieval import _retrieve_trusted
from recall.embeddings import HashingEmbedder
from recall.lite import LiteStore
from recall.model_factories import _reset_reranker_cache
from recall.rerank import FallbackReranker, Reranker, VoyageReranker
from recall.security_policy import SOURCE_POLICY_ENV, AccessContext, SourceRule, SourceSecurityPolicy
from recall.trust import trusted_search
from recall.trust_policy import TrustPolicy
from recall.types import Chunk, ScoredChunk
from tests.conftest import dev_search

DIM = 64
QUERY = "rotor bearing pressure"
POLICY = SourceSecurityPolicy((SourceRule("shared"), SourceRule("payroll", principals=frozenset({"hr"}))))
HOSTED = {"RECALL_RERANK": "1", "RECALL_RERANK_MODEL": "voyage", "VOYAGE_API_KEY": "test-key"}
CONFIGURED = {**HOSTED, SOURCE_POLICY_ENV: "policy.json"}
SHARED = {f"{QUERY} one", f"{QUERY} two"}
PAYROLL = {f"{QUERY} salaries"}


@pytest.fixture
def store(tmp_path: Path) -> Iterator[LiteStore]:
    names = {"shared/one.md": "one", "shared/two.md": "two", "payroll/pay.md": "salaries"}
    chunks = [
        Chunk(name, name, f"{QUERY} {word}", {"file": name, "security_policy_digest": POLICY.digest})
        for name, word in names.items()
    ]
    with LiteStore(tmp_path / "m.db", dim=DIM) as opened:
        opened.upsert(chunks, HashingEmbedder(dim=DIM).embed([chunk.text for chunk in chunks]))
        yield opened


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, list[set[str]]]]:
    """The passages of each re-rank call: `hosted` left the host, `local` stayed on it."""
    calls: dict[str, list[set[str]]] = {"hosted": [], "local": []}

    class Client:
        def __init__(self, **_settings: Any) -> None:
            """Accepts the key and timeout the real client takes."""

        def rerank(self, _query: str, documents: list[str], **_options: Any) -> SimpleNamespace:
            calls["hosted"].append(set(documents))
            return SimpleNamespace(results=[SimpleNamespace(index=i) for i in range(len(documents))])

    class Local:
        def __init__(self, **_settings: Any) -> None:
            """Accepts the model and revision the real cross-encoder takes."""

        def rerank(self, _query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
            calls["local"].append({hit.chunk.text for hit in hits})
            return hits

    monkeypatch.setattr(embeddings, "_voyage_client_class", lambda _name: Client)
    monkeypatch.setattr(rerank, "CrossEncoderReranker", Local)
    _reset_reranker_cache()
    yield calls
    _reset_reranker_cache()


def _search(
    store: LiteStore, env: dict[str, str], policy: SourceSecurityPolicy | None, caller: AccessContext | None
) -> set[str]:
    result = _retrieve_trusted(
        store, HashingEmbedder(dim=DIM), QUERY, None, 5, None, TrustPolicy.development(),
        security_policy=policy, access_context=caller, env=env,
    ).result
    return {hit.chunk.text for hit in result.hits}


@pytest.mark.parametrize(
    ("policy", "caller", "read"),
    [
        (POLICY, AccessContext("alice", "default"), SHARED),
        (None, None, SHARED | PAYROLL),
        (None, AccessContext("alice", "default", egress_allowed=True), SHARED | PAYROLL),
    ],
    ids=["no-egress", "policy-not-passed", "policy-not-passed-egress"],
)
def test_a_policy_keeps_passages_from_the_hosted_reranker(store, sent, policy, caller, read) -> None:
    """red_proofs.toml#rerank-hosted-ignores-caller-egress, red_proofs.toml#rerank-local-fallback-dropped
    and red_proofs.toml#rerank-hosted-ignores-unapplied-policy"""
    served = _search(store, CONFIGURED, policy, caller)
    assert sent["hosted"] == [], "a source policy was configured and passages left the host"
    assert (sent["local"], served) == ([read], read)


@pytest.mark.parametrize(
    ("env", "policy", "caller", "read"),
    [
        (HOSTED, None, None, SHARED | PAYROLL),
        (CONFIGURED, POLICY, AccessContext("alice", "default", egress_allowed=True), SHARED),
    ],
    ids=["no-policy", "egress-allowed"],
)
def test_the_hosted_reranker_reads_only_what_the_caller_may(store, sent, env, policy, caller, read) -> None:
    """red_proofs.toml#rerank-hosted-refuses-every-caller"""
    served = _search(store, env, policy, caller)
    assert (sent["hosted"], sent["local"], served) == ([read], [], read)


class LocalModelFailed(RuntimeError):
    """The local model's own error, so no other failure can stand in for it."""


class FailingLocal:
    def rerank(self, _query: str, _hits: list[ScoredChunk]) -> list[ScoredChunk]:
        raise LocalModelFailed


def test_a_failing_local_reranker_sends_nothing_to_a_hosted_fallback(store, sent) -> None:
    """red_proofs.toml#rerank-hosted-fallback-kept"""
    pair = FallbackReranker(FailingLocal(), VoyageReranker(api_key="test-key"))
    failure = None
    try:
        trusted_search(
            store, HashingEmbedder(dim=DIM), QUERY, reranker=pair, policy=TrustPolicy.development(),
            security_policy=POLICY, access_context=AccessContext("alice", "default"),
        )
    except LocalModelFailed as exc:
        failure = exc
    assert sent["hosted"] == [], "the local re-ranker failed and passages left the host"
    assert failure is not None, "the local failure was hidden"


def test_a_failing_local_reranker_uses_the_hosted_fallback_with_egress(store, sent) -> None:
    """Control: the request above, for a caller allowed egress."""
    pair = FallbackReranker(FailingLocal(), VoyageReranker(api_key="test-key"))
    result = trusted_search(
        store, HashingEmbedder(dim=DIM), QUERY, reranker=pair, policy=TrustPolicy.development(),
        security_policy=POLICY, access_context=AccessContext("bob", "default", egress_allowed=True),
    )
    assert sent["hosted"] == [SHARED]
    assert {hit.chunk.text for hit in result.hits} == SHARED


def test_a_nested_hosted_fallback_is_skipped_for_the_next_local_one(store, sent) -> None:
    """red_proofs.toml#rerank-hosted-fallback-kept"""
    inner = FallbackReranker(FailingLocal(), VoyageReranker(api_key="test-key"))
    result = trusted_search(
        store, HashingEmbedder(dim=DIM), QUERY, policy=TrustPolicy.development(),
        reranker=FallbackReranker(inner, rerank.CrossEncoderReranker()),
        security_policy=POLICY, access_context=AccessContext("alice", "default"),
    )
    assert sent["hosted"] == [], "the local re-ranker failed and passages left the host"
    assert (sent["local"], {hit.chunk.text for hit in result.hits}) == ([SHARED], SHARED)


def test_a_hosted_reranker_without_a_local_one_leaves_the_order_alone(store, sent) -> None:
    """red_proofs.toml#rerank-hosted-ignores-caller-egress"""
    hosted: Reranker = VoyageReranker(api_key="test-key")
    caller = AccessContext("alice", "default")
    result = dev_search(
        store, HashingEmbedder(dim=DIM), QUERY, reranker=hosted, security_policy=POLICY, access_context=caller,
    )
    assert sent["hosted"] == [], "a source policy was configured and passages left the host"
    assert {hit.chunk.text for hit in result.hits} == SHARED
    assert not result.diagnostics.reranking_ran
