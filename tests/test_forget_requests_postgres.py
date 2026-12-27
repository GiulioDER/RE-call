"""A forget request from the scan to the decision on PostgreSQL, for both kinds of store.

No calibration is fitted here: search is given a cutoff, so these cover what the database records,
hides, shows a person and erases. What a certified cutoff lets through is in `tests/test_forget_requests.py`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest

from recall import forget_requests as requests_mod
from recall.control_plane import ControlPlane
from recall.forget_requests import (
    ENABLE_VARIABLE,
    Message,
    confirm_request,
    dismiss_request,
    open_requests,
    review_request,
    scan_conversation,
)
from recall.generation_store import GenerationStore
from recall.trust import trusted_search
from recall.trust_policy import TrustPolicy
from recall.types import Chunk
from tests.conftest import TEST_DSN, requires_db
from tests.test_absent_memo_facts import manager as manager  # noqa: F401  # a fixture
from tests.test_forget_requests import ASK, DETAIL
from tests.test_gc_retraction import _promote
from tests.test_generations import _Embedder

EMBEDDER = _Embedder(1)
TEXTS = {"a.md": DETAIL, "b.md": "The parcel arrives on Tuesday.", "c.md": ASK}

pytestmark = requires_db


@pytest.fixture(params=["legacy", "generation"])
def talk(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, ControlPlane | None, list[Message]]]:
    """A store holding one conversation, its control plane, and the messages."""

    def with_a_cutoff(store: Any, embedder: Any, target: str, *, k: int, candidate_k: int, env: object) -> Any:
        found = trusted_search(store, embedder, target, k=k, candidate_k=candidate_k, policy=TrustPolicy.development())
        return replace(found, score_threshold=0.0)

    monkeypatch.setattr(requests_mod, "trusted_search", with_a_cutoff)
    if request.param == "legacy":
        store: Any = request.getfixturevalue("make_store")(EMBEDDER.dim)
        chunks = [Chunk(name, name, text, {"file": name, "ord": 0}) for name, text in TEXTS.items()]
        store.upsert(chunks, EMBEDDER.embed(list(TEXTS.values())))
        control = None
    else:
        build = request.getfixturevalue("manager")
        _promote(build, {name: text.encode() for name, text in TEXTS.items()}, "v1")
        store = GenerationStore(TEST_DSN, EMBEDDER.dim, tenant=build.tenant_id)
        control = ControlPlane(TEST_DSN)
    with store:
        named = {chunk.text.strip(): chunk.source for chunk in store.iter_chunks()}
        yield store, control, [Message("user", text, named[text], "s1") for text in TEXTS.values()]


def _served(store: Any) -> set[str]:
    return {chunk.text.strip() for chunk in store.iter_chunks()}


def test_a_request_hides_then_a_person_erases(talk: tuple[Any, ControlPlane | None, list[Message]]) -> None:
    store, control, messages = talk
    (outcome,) = scan_conversation(store, EMBEDDER, messages, env={ENABLE_VARIABLE: "1"}).outcomes
    assert outcome.id is not None
    assert (outcome.state, set(outcome.hidden)) == ("hidden", {messages[0].source, messages[2].source})
    assert _served(store) == {TEXTS["b.md"]}

    review = review_request(store, outcome.id, EMBEDDER)
    assert review.message == ASK and DETAIL in {memory.excerpt for memory in review.memories}

    confirm_request(store, outcome.id, control_plane=control, embedder=EMBEDDER)
    assert store.texts_for_sources(list(outcome.hidden)) == []
    assert open_requests(store) == [] and store.hidden_sources() == frozenset()
    assert _served(store) == {TEXTS["b.md"]}


def test_a_dismissed_request_shows_the_memories_and_stays_dismissed(
    talk: tuple[Any, ControlPlane | None, list[Message]],
) -> None:
    store, _control, messages = talk
    (outcome,) = scan_conversation(store, EMBEDDER, messages, env={ENABLE_VARIABLE: "1"}).outcomes
    assert outcome.id is not None
    dismiss_request(store, outcome.id)
    assert _served(store) == set(TEXTS.values())
    (again,) = scan_conversation(store, EMBEDDER, messages, env={ENABLE_VARIABLE: "1"}).outcomes
    assert again.state == "decided"
    assert _served(store) == set(TEXTS.values())


def test_a_review_shows_the_served_version_and_counts_the_older_ones(
    manager: Any,  # noqa: F811  # the imported fixture
) -> None:
    """An erasure takes every generation's text. `red_proofs.toml#forget-request-review-shows-an-old-version`,
    `red_proofs.toml#forget-request-review-skips-an-old-version`."""
    old, new = "An older and rather longer account of the allergy.", "The new account."
    _promote(manager, {"a.md": old.encode()}, "v1")
    _promote(manager, {"a.md": new.encode()}, "v2")
    with GenerationStore(TEST_DSN, EMBEDDER.dim, tenant=manager.tenant_id) as store:
        (source,) = {chunk.source for chunk in store.iter_chunks()}
        assert {text.strip() for text, _ in store.texts_for_sources([source])} == {old, new}
        for text in (None, new):
            shown = requests_mod._reviewed(store, source, hidden=False, matched=text)
            assert shown is not None and shown.excerpt.strip() == new
            assert shown.unshown_chars >= len(old)
