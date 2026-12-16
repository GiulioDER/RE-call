"""Which memos a current facts listing cites for a fact that was asserted more than once.

The backlog of the A07.2 hunt. The tests run on every ledger that has the operation they need, and on
PostgreSQL where a test database is configured.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import pytest

from recall.provenance_controller import current_fact_listing, project_current
from recall.provenance_listing import listing_from_current_view
from recall.types import AtomicFact
from tests.conftest import requires_db
from tests.fact_fixtures import NOW
from tests.test_fact_current import PARIS, apply, city
from tests.test_fact_request_ids import Env, env as env

#: The ledgers a forget or a withdrawal writes; the other two have no `withdraw_forgotten`.
withdrawing = pytest.mark.parametrize(
    "env", ["lite", pytest.param("postgres", marks=requires_db)], indirect=True
)


def _state(env: Env, fact: AtomicFact, memo: str, *, supersedes: tuple[AtomicFact, ...] = ()) -> str:
    """`memo` states `fact`, as the stated reconcile records it: a disagreement is not refused."""
    event = apply(
        env.ledger, fact, f"r-{memo}", supersedes=supersedes, source=memo, stated=True, tenant=env.tenant
    )
    return event.decision_code


def _sources(env: Env, served: Collection[str] | None, value: str = "paris") -> dict[str, list[Any]]:
    """The memos the fact `value` is listed with, from the ledger's own read and from a replay."""
    lookup = None if served is None else lambda names: names & set(served)
    history = env.ledger.events
    reads = {
        "ledger": current_fact_listing(env.ledger, env.tenant, NOW, lookup),
        "replay": listing_from_current_view(project_current(history, NOW, lookup), history, NOW, lookup),
    }
    return {
        name: [evidence[event.fact_id] and sorted(card.source for card in evidence[event.fact_id])
               for event in events if event.fact is not None and event.fact.object == value]
        for name, (events, evidence) in reads.items()
    }


def _withdraw(env: Env, memo: str) -> None:
    withdrawn = env.ledger.withdraw_forgotten(
        tenant_id=env.tenant, touched=lambda card: card.source == memo, gone=lambda _card: True
    )
    assert len(withdrawn) == 1, f"control: {memo} was not withdrawn"


def test_a_fact_in_force_under_two_assertions_is_listed_from_either_memo(env: Env) -> None:
    """a.md states Paris and b.md Rome, with no link between them; then c.md states Paris in place of
    Rome. Nothing retired a.md's assertion, so Paris is in force under two and either memo lists it.

    Red proof: red_proofs.toml#fact-listing-later-episode-dropped.
    """
    rome = city("rome")
    assert [_state(env, PARIS, "a.md"), _state(env, rome, "b.md"),
            _state(env, PARIS, "c.md", supersedes=(rome,))] == ["APPLIED"] * 3

    assert _sources(env, ["a.md"]) == {"ledger": [["a.md"]], "replay": [["a.md"]]}
    assert _sources(env, ["c.md"]) == {"ledger": [["c.md"]], "replay": [["c.md"]]}
    assert _sources(env, None) == {"ledger": [["a.md", "c.md"]], "replay": [["a.md", "c.md"]]}


@withdrawing
def test_a_listing_does_not_cite_the_memo_of_a_withdrawn_assertion(env: Env) -> None:
    """Two memos state Paris and the second is withdrawn as a mistake.

    Red proof: red_proofs.toml#fact-listing-cites-withdrawn-support.
    """
    assert [_state(env, PARIS, "a.md"), _state(env, PARIS, "d.md")] == ["APPLIED", "DUPLICATE"]
    assert _sources(env, None) == {"ledger": [["a.md", "d.md"]], "replay": [["a.md", "d.md"]]}

    _withdraw(env, "d.md")
    assert _sources(env, None) == {"ledger": [["a.md"]], "replay": [["a.md"]]}
