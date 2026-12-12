from __future__ import annotations

from recall.provenance_controller import current_fact_listing, listing_payload
from recall.provenance_listing import absent_fact_ids
from tests.test_fact_request_ids import Env, NOW, PARIS, ROME, env as env


def test_replay_listing_uses_only_the_current_assertion_episode(env: Env) -> None:
    """See red_proofs.toml#fact-absent-facts-ignore-retired-episodes and
    red_proofs.toml#fact-listing-filters-materialized-support-episodes."""
    first = env.apply(PARIS, "a.md", "r-a")
    middle = env.apply(ROME, "b.md", "r-b", links=("a.md",))
    current = env.apply(PARIS, "c.md", "r-c", links=("b.md",))
    assert [first.code, middle.code, current.code] == ["APPLIED"] * 3

    assert absent_fact_ids(env.ledger.events, lambda names: names & {"a.md"}) == frozenset(
        {current.fact_id}
    )

    events, evidence = current_fact_listing(
        env.ledger, env.tenant, NOW, lambda names: names & {"a.md", "c.md"}
    )
    listing = listing_payload(events, evidence)
    assert [item["sources"] for item in listing["facts"]] == [["c.md"]]
    assert listing["facts"][0]["evidence_card_ids"] == [current.cards[0].card_id]

    events, _evidence = current_fact_listing(
        env.ledger, env.tenant, NOW, lambda names: names & {"a.md"}
    )
    assert events == ()
