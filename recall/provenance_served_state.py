"""Resolve which served memos still supply a fact's evidence."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime

from recall.fact_events import FactEvent
from recall.fact_projection import FactSupersession, applications, retracted_keys, retraction_key
from recall.provenance_ledger import ServedSources
from recall.types import EvidenceCard, RedactedEvidenceCard


#: The trust state of a card the server builds from a memo that states its own facts
#: (`recall.stated_facts`). No search produced it, so `trusted_for_application` refuses it and it
#: authorizes `ProvenanceController.apply_stated` only.
STATED_TRUST_STATE = "stated"


class ServedState:
    """What a store serves now, per memo name, as the projections ask for it.

    Called like a `ServedSources` (names in, the served ones out). A store that can say more
    answers three further questions: the content hashes it serves each name with
    (`content_hashes`; None only when the store has no such lookup, and then no stated card is
    checked against content; a lookup that FAILED answers an empty mapping, so no stated card
    lives), the names its supersession graph retires (`superseded`), and the names whose memos
    the operator's rule lets state facts now (`stated_admitted`; None means it was not asked, and
    then no stated card is checked against the rule). A fourth hook, `superseded_at`, answers
    the retired names at an instant (the claimant's own validity window, the window rule); when
    given it takes precedence over `superseded`, which then retires at every instant.
    """

    def __init__(
        self,
        served: Callable[[frozenset[str]], Collection[str]],
        *,
        content_hashes: Callable[[frozenset[str]], Mapping[str, frozenset[str]] | None] | None = None,
        superseded: Callable[[frozenset[str]], frozenset[str]] | None = None,
        stated_admitted: Callable[[frozenset[str]], frozenset[str]] | None = None,
        superseded_at: Callable[[frozenset[str], datetime | None], frozenset[str]] | None = None,
    ) -> None:
        self._served = served
        self._content_hashes = content_hashes
        self._superseded = superseded
        self._superseded_at = superseded_at
        self._stated_admitted = stated_admitted

    def __call__(self, names: frozenset[str]) -> Collection[str]:
        return self._served(names)

    def content_hashes(self, names: frozenset[str]) -> Mapping[str, frozenset[str]] | None:
        return None if self._content_hashes is None else self._content_hashes(names)

    def superseded(self, names: frozenset[str], now: datetime | None = None) -> frozenset[str]:
        """The names a claimant memo retires at valid time `now`: `superseded_at` reads each
        claimant's own window (the window rule); a plain `superseded` holds at every instant."""
        if self._superseded_at is not None:
            return self._superseded_at(names, now)
        return frozenset() if self._superseded is None else self._superseded(names)

    def stated_admitted(self, names: frozenset[str]) -> frozenset[str] | None:
        return None if self._stated_admitted is None else self._stated_admitted(names)


def card_liveness(
    served: ServedSources, names: frozenset[str], now: datetime | None = None
) -> Callable[[EvidenceCard], bool]:
    """Whether the memo behind a card still stands behind it, asked once for `names`.

    An applied card lives while its memo's name is served (#932). A stated card lives while its
    memo is served with the content hash the card recorded, so an edit retires what the old text
    stated and a revert restores it, and while the operator's rule still lets that memo state
    facts, so narrowing the rule or turning it off retires what it recorded. Neither lives while
    the store's supersession graph retires its memo: memo-level, the graph search's `superseded`
    verdict comes from, counting only memos the operator lets state facts (`ServedState`).
    """
    present = set(served(names)) if names else set()
    retired: frozenset[str] = frozenset()
    if isinstance(served, ServedState) and names:
        retired = served.superseded(names, now)
    # Asked only once a stated card needs them: on a PostgreSQL tenant holding applied facts
    # alone, the content lookup is a scan of the served generation that nothing would use.
    stated: list[tuple[Mapping[str, frozenset[str]] | None, frozenset[str] | None]] = []

    def stated_view() -> tuple[Mapping[str, frozenset[str]] | None, frozenset[str] | None]:
        if not stated:
            if isinstance(served, ServedState) and names:
                stated.append((served.content_hashes(names), served.stated_admitted(names)))
            else:
                stated.append((None, None))
        return stated[0]

    def live(card: EvidenceCard) -> bool:
        if isinstance(card, RedactedEvidenceCard):
            return False  # its memo was forgotten and its content erased; a namesake is another memo
        if card.source not in present or card.source in retired:
            return False
        if card.trust_state == STATED_TRUST_STATE:
            hashes, admitted = stated_view()
            if admitted is not None and card.source not in admitted:
                return False
            if hashes is not None:
                return card.source_digest in hashes.get(card.source, frozenset())
        return True

    return live


def absent_fact_ids(
    events: Sequence[FactEvent], served: ServedSources | None, now: datetime | None = None
) -> frozenset[str]:
    """Facts none of whose evidence the store serves now: every card names a memo it lacks.

    A memo deleted from disk, pruned, or left out of the promoted generation is a STATE, not a
    decision: a rollback, a restored file or a repaired sync brings it back. So a fact whose every
    card, across all its live applications (DUPLICATE ones included), names a memo the store does
    not serve is hidden at read time and reappears when the memo does, with nothing written.
    A stated card also needs its memo served with the content it recorded, and no card counts
    while the store's supersession graph retires its memo (`card_liveness`).
    `recall_forget` is the decision, and writes a `retracted` event instead. `served` None checks
    nothing (every fact counts as present), which is how a caller without a store reads the
    ledger.
    """
    if served is None:
        return frozenset()
    cards = assertion_cards(events)
    names = frozenset(card.source for group in cards.values() for card in group)
    live = card_liveness(served, names, now)
    return frozenset(
        fact_id for fact_id, group in cards.items()
        if group and not any(live(card) for card in group)
    )


def assertion_cards(
    events: Sequence[FactEvent], *, index: FactSupersession | None = None,
) -> dict[str, tuple[EvidenceCard, ...]]:
    """Per fact id, the cards of every application of it not retracted, DUPLICATE ones included.

    In ledger order, each card once. A fact applied from a second memo is recorded DUPLICATE with
    that memo's card, so the APPLIED event's cards alone name only the first memo: a successor
    linking the second was refused as a contradiction, and the listing cited the first memo after
    the store stopped serving it (2026-10-21 supersession audit). With an index, only applications
    still in force contribute support. DUPLICATE cards belong to the latest unretracted APPLIED
    episode of their fact, rather than creating an independently surviving assertion.
    """
    retracted = retracted_keys(events)
    counted = applications(events) if index is not None else {}
    cards: dict[str, dict[str, EvidenceCard]] = {}
    episode_in_force: dict[str, bool] = {}
    for event in events:
        if event.event_type == "asserted" and event.fact_id is not None and retraction_key(event) not in retracted:
            if index is not None:
                if event.event_id in counted:
                    episode_in_force[event.fact_id] = bool(index.in_force(event))
                if not episode_in_force.get(event.fact_id, False):
                    continue
            group = cards.setdefault(event.fact_id, {})
            for card in event.evidence_cards:
                group.setdefault(card.card_id, card)
    return {fact_id: tuple(group.values()) for fact_id, group in cards.items()}


def live_cards(
    events: Sequence[FactEvent], served: ServedSources | None, now: datetime | None = None
) -> dict[str, tuple[EvidenceCard, ...]]:
    """Per fact id, its live cards across its live applications (`assertion_cards`, `card_liveness`).

    What `recall_current_facts` cites as a fact's evidence. `served` None counts every card.
    """
    cards = assertion_cards(events)
    if served is None:
        return cards
    live = card_liveness(served, frozenset(card.source for group in cards.values() for card in group), now)
    return {fact_id: tuple(card for card in group if live(card)) for fact_id, group in cards.items()}


def live_sources(
    events: Sequence[FactEvent], served: ServedSources | None, now: datetime | None = None
) -> dict[str, tuple[str, ...]]:
    """Per fact id, the sorted memo names of its live cards, across its live applications.

    What `recall_current_facts` shows as a fact's `sources`, so an answer can cite the memo. A
    DUPLICATE application counts, since a second memo stating a fact is a second source. `served`
    None counts every card.
    """
    return {
        fact_id: tuple(sorted({card.source for card in group}))
        for fact_id, group in live_cards(events, served, now).items()
    }
