"""Which passages the hosted text re-ranker may read under a source policy.

Driven through the served retrieval on a real Lite store, with the real re-ranker factory. Only the
Voyage HTTP client and the local cross-encoder's model are replaced, so nothing leaves the test.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import recall.embeddings as embeddings
import recall.rerank as rerank
import recall.rerank_cross_encoder as rerank_cross_encoder
import recall.vision_rerank as vision
from recall.application.trusted_retrieval import _retrieve_trusted
from recall.embeddings import HashingEmbedder
from recall.lite import LiteStore
from recall.model_factories import _build_reranker, _reset_reranker_cache
from recall.observability import METRICS
from recall.rerank import FallbackReranker, Reranker, VoyageReranker, caller_reranker
from recall.security_policy import SOURCE_POLICY_ENV, AccessContext, SourceRule, SourceSecurityPolicy
from recall.timing import TimedReranker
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


class LocalModel:
    """The model inside the real cross-encoder. `most` is how many predicts were in it at once: a
    predict waits at `meet` for a second one, and goes on alone when none comes."""

    def __init__(self) -> None:
        self.meet = threading.Barrier(2, timeout=3)
        self.error: Exception | None = None
        self.hosted_calls = self.inside = self.most = 0
        self._count = threading.Lock()

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        with self._count:
            self.inside += 1
            self.most = max(self.most, self.inside)
        try:
            self.meet.wait()
        except threading.BrokenBarrierError:
            pass
        finally:
            with self._count:
                self.inside -= 1
        if self.error is not None:
            raise self.error
        return [float(text == RANKED[0]) for _query, text in pairs]


#: The order `LocalModel` gives the passages of `SHARED`, the reverse of their fused order.
RANKED = [f"{QUERY} two", f"{QUERY} one"]


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Iterator[LocalModel]:
    """The real factory and cross-encoder over a stub model, with Voyage down. The process's turn is
    a new lock for each test, so a turn one test never gives back cannot stop the next."""
    stub = LocalModel()

    class Client:
        def __init__(self, **_settings: Any) -> None:
            """Accepts the key and timeout the real client takes."""

        def rerank(self, *_args: Any, **_options: Any) -> SimpleNamespace:
            stub.hosted_calls += 1
            raise RuntimeError("voyage is down")

    loader = SimpleNamespace(CrossEncoder=lambda *_args, **_settings: stub)
    monkeypatch.setitem(sys.modules, "sentence_transformers", loader)
    monkeypatch.setattr(rerank_cross_encoder, "_TURN", threading.Lock(), raising=False)
    monkeypatch.setattr(embeddings, "_voyage_client_class", lambda _name: Client)
    _reset_reranker_cache()
    yield stub
    _reset_reranker_cache()


def _at_once(*searches: Callable[[], object]) -> list[object]:
    """What each search returned or raised, each run on a thread of its own."""
    outcomes: list[object] = ["never finished"] * len(searches)

    def run(index: int) -> None:
        try:
            outcomes[index] = searches[index]()
        except Exception as exc:  # BROAD-CATCH: the caller's assertion shows it
            outcomes[index] = exc

    threads = [threading.Thread(target=run, args=(index,), daemon=True) for index in range(len(searches))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    return outcomes


def _texts(reranker: Reranker) -> list[str]:
    """The passages of `SHARED`, handed over in the reverse of `RANKED`, as `reranker` orders them."""
    hits = [ScoredChunk(Chunk(text, "shared/a.md", text, {}), 0.5) for text in reversed(RANKED)]
    return [hit.chunk.text for hit in reranker.rerank(QUERY, hits)]


@pytest.mark.parametrize(
    ("egress", "hosted_calls"), [(False, 0), (True, 2)], ids=["no-egress", "voyage-outage"]
)
def test_the_local_stand_in_for_voyage_scores_one_search_at_a_time(model, egress, hosted_calls) -> None:
    """red_proofs.toml#rerank-local-stand-in-overlaps, red_proofs.toml#rerank-one-at-a-time-ignored
    and red_proofs.toml#rerank-one-at-a-time-never-released"""
    caller = AccessContext("alice", "default", egress_allowed=egress)
    pair = caller_reranker(_build_reranker(env=CONFIGURED), CONFIGURED, POLICY, caller)
    outcomes = _at_once(lambda: _texts(pair), lambda: _texts(pair))
    assert model.most == 1, "two searches were inside the local model at once"
    assert outcomes == [RANKED, RANKED]
    assert model.hosted_calls == hosted_calls


def test_stand_ins_built_for_different_environments_share_one_turn(model) -> None:
    """red_proofs.toml#rerank-one-at-a-time-per-instance, red_proofs.toml#rerank-local-stand-in-overlaps,
    red_proofs.toml#rerank-one-at-a-time-ignored and red_proofs.toml#rerank-one-at-a-time-never-released"""
    one = _build_reranker(env={**CONFIGURED, "RECALL_ATOMIC_RESCUE_MODE": "off"})
    other = _build_reranker(env={**CONFIGURED, "RECALL_ATOMIC_RESCUE_MODE": "shadow"})
    assert one is not other
    outcomes = _at_once(lambda: _texts(one), lambda: _texts(other))
    assert model.most == 1, "two searches were inside the local model at once"
    assert outcomes == [RANKED, RANKED]


def test_a_failed_local_score_lets_the_next_search_in(model) -> None:
    """red_proofs.toml#rerank-one-at-a-time-never-released"""
    model.meet = threading.Barrier(1)
    local = caller_reranker(_build_reranker(env=CONFIGURED), CONFIGURED, POLICY, AccessContext("alice", "default"))
    model.error = LocalModelFailed()
    assert _at_once(lambda: _texts(local)) == [model.error]
    model.error = None
    assert _at_once(lambda: _texts(local)) == [RANKED], "a failed score kept the next search out"


def test_a_cross_encoder_built_alone_still_scores_searches_together(model) -> None:
    """Control: only the stand-in for Voyage is held to one search at a time."""
    model.meet = threading.Barrier(2, timeout=20)
    alone = rerank.CrossEncoderReranker()
    outcomes = _at_once(lambda: _texts(alone), lambda: _texts(alone))
    assert model.most == 2
    assert outcomes == [RANKED, RANKED]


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


def _pair(hosted: Reranker) -> Reranker:
    return FallbackReranker(hosted, rerank.CrossEncoderReranker())


def _vision(inner: Reranker | None, transport: Callable[[dict[str, object]], str] = lambda _body: "") -> Reranker:
    return vision.VisionReranker(model="m", transport=transport, object_root=Path.cwd().as_uri(), inner=inner)


#: RE-call's own wrappers around a hosted re-ranker, and whether a local one is inside too.
WRAPPED = pytest.mark.parametrize(
    ("wrap", "has_local"),
    [
        (TimedReranker, False),
        (lambda hosted: TimedReranker(_pair(hosted)), True),
        (lambda hosted: _pair(TimedReranker(hosted)), True),
        (_vision, False),
        (lambda hosted: _vision(_pair(hosted)), True),
    ],
    ids=["timed", "timed-pair", "pair-of-timed", "vision", "vision-over-pair"],
)


@WRAPPED
def test_a_wrapped_hosted_reranker_reads_nothing_without_egress(store, sent, wrap, has_local) -> None:
    """red_proofs.toml#rerank-timed-wrapper-kept, red_proofs.toml#rerank-vision-wrapper-kept
    and red_proofs.toml#rerank-vision-wrapper-drops-its-inner"""
    result = trusted_search(
        store, HashingEmbedder(dim=DIM), QUERY, reranker=wrap(VoyageReranker(api_key="test-key")),
        policy=TrustPolicy.development(), security_policy=POLICY, access_context=AccessContext("alice", "default"),
    )
    assert sent["hosted"] == [], "a wrapper hid the hosted re-ranker and passages left the host"
    assert sent["local"] == ([SHARED] if has_local else [])
    assert {hit.chunk.text for hit in result.hits} == SHARED


@WRAPPED
def test_a_wrapped_hosted_reranker_reads_the_passages_with_egress(store, sent, wrap, has_local) -> None:
    """Control: the request above, for a caller allowed egress."""
    result = trusted_search(
        store, HashingEmbedder(dim=DIM), QUERY, reranker=wrap(VoyageReranker(api_key="test-key")),
        policy=TrustPolicy.development(), security_policy=POLICY,
        access_context=AccessContext("bob", "default", egress_allowed=True),
    )
    assert (sent["hosted"], sent["local"]) == ([SHARED], [])
    assert {hit.chunk.text for hit in result.hits} == SHARED


def test_a_timed_reranker_still_counts_the_local_call_without_egress(store, sent) -> None:
    """red_proofs.toml#rerank-timed-wrapper-loses-its-stats"""
    timed = TimedReranker(_pair(VoyageReranker(api_key="test-key")))
    trusted_search(
        store, HashingEmbedder(dim=DIM), QUERY, reranker=timed, policy=TrustPolicy.development(),
        security_policy=POLICY, access_context=AccessContext("alice", "default"),
    )
    assert (sent["hosted"], sent["local"]) == ([], [SHARED])
    assert timed.stats.calls == 1, "the caller's timing lost the local call"


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """The requests the vision model received, with every hit an image it may be shown."""
    gate = vision.CallRateGate(vision.RATE_VARIABLE, "vision", vision.VisionRerankRateLimited)
    monkeypatch.setattr(vision, "_RATE_GATE", gate)
    monkeypatch.setattr(vision, "_jpeg_data_url", lambda *_args: "data:image/jpeg;base64,AA==")
    return []


def test_the_vision_model_is_not_asked_without_egress(store, asked) -> None:
    """red_proofs.toml#rerank-vision-wrapper-kept"""
    result = trusted_search(
        store, HashingEmbedder(dim=DIM), QUERY, reranker=_vision(None, lambda body: asked.append(body) or ""),
        policy=TrustPolicy.development(), security_policy=POLICY, access_context=AccessContext("alice", "default"),
    )
    assert asked == [], "a source policy was configured and images left the host"
    assert {hit.chunk.text for hit in result.hits} == SHARED


def test_the_vision_model_is_asked_with_egress(store, asked) -> None:
    """Control: the request above, for a caller allowed egress."""
    result = trusted_search(
        store, HashingEmbedder(dim=DIM), QUERY, reranker=_vision(None, lambda body: asked.append(body) or ""),
        policy=TrustPolicy.development(), security_policy=POLICY,
        access_context=AccessContext("bob", "default", egress_allowed=True),
    )
    assert len(asked) == 1
    assert {hit.chunk.text for hit in result.hits} == SHARED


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


def _withheld_by_one_search(store: LiteStore, reranker: Reranker | None, *, egress: bool = False) -> int:
    """How many hosted re-rankers the process counted as withheld during one search."""

    def count() -> int:
        return METRICS.snapshot()["counters"].get("recall_rerank_withheld_total", 0)

    before = count()
    trusted_search(
        store, HashingEmbedder(dim=DIM), QUERY, reranker=reranker, policy=TrustPolicy.development(),
        security_policy=POLICY, access_context=AccessContext("alice", "default", egress_allowed=egress),
    )
    return count() - before


@pytest.mark.parametrize("wrap", [_pair, lambda hosted: hosted], ids=["voyage-and-local", "voyage-alone"])
def test_a_withheld_hosted_reranker_is_counted_once(store, sent, wrap) -> None:
    """red_proofs.toml#rerank-withheld-uncounted"""
    counted = _withheld_by_one_search(store, wrap(VoyageReranker(api_key="test-key")))
    assert sent["hosted"] == []
    assert counted == 1, "a search lost its hosted re-ranker and the process did not count one"


@pytest.mark.parametrize(
    ("build", "egress"),
    [
        (lambda: _pair(VoyageReranker(api_key="test-key")), True),
        (lambda: None, False),
        (lambda: _pair(rerank.CrossEncoderReranker()), False),
    ],
    ids=["egress-allowed", "no-reranker", "all-local"],
)
def test_a_search_that_keeps_its_reranker_counts_nothing_withheld(store, sent, build, egress) -> None:
    """Control: nothing was withheld. red_proofs.toml#rerank-withheld-counts-every-search"""
    assert _withheld_by_one_search(store, build(), egress=egress) == 0
