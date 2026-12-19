"""Project the current facts and the evidence their listings can cite.

The CLI and MCP share this projection, including the conflict rules used by fact application.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from recall.fact_events import FactEvent, _as_utc, canonical_json
from recall.fact_projection import (
    FactSupersession,
    _holds,
    _span,
    applications,
    fact_conflict_key,
    fact_supersession,
    fact_window,
    retracted_keys,
    retraction_key,
)
from recall.provenance_ledger import ServedSources
from recall.types import AtomicFact, EvidenceCard, FactCardinality, RedactedEvidenceCard

if TYPE_CHECKING:
    from recall.fact_observations import Observation

#: How many of a key's latest live observations a listed fact carries, and a refuted one cites.
OBSERVATIONS_SHOWN = 3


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
    cards = assertion_cards(events, index=fact_supersession(events))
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


def current_fact_listing(
    ledger: Any, tenant_id: str, now: datetime, served: ServedSources | None,
    latest: dict[str, datetime] | None = None,
) -> tuple[tuple[FactEvent, ...], dict[str, tuple[EvidenceCard, ...]]]:
    """The facts in force at `now` and, per fact id, the live cards that cite them.

    The one listing rule `recall_current_facts` and `recall provenance current` share, so the two
    surfaces cannot disagree about one ledger; the CLI printed the APPLIED event's own cards and
    left out every memo that restated a fact (2026-10-21 supersession audit). One snapshot serves
    both halves: the materialized current facts and the listed facts' live assertions where the
    ledger has them (`recall.fact_current`), else the history replayed, else what `current`
    returns. `served` None reads the ledger alone (`listing_from_current_view`). `latest`, when given, is
    filled from the same snapshot with when each listed fact was last asserted (`latest_assertions`).
    """
    view = getattr(ledger, "current_view", None)
    if callable(view):
        events, history = view(tenant_id=tenant_id, now=now, served=served)
    elif (recorded := getattr(ledger, "events", None)) is not None:
        history = tuple(event for event in recorded if event.tenant_id == tenant_id)
        events = project_current(history, now, served)
    else:
        events = (
            ledger.current(tenant_id=tenant_id, now=now)
            if served is None
            else ledger.current(tenant_id=tenant_id, now=now, served=served)
        )
        history = events
    events, evidence = listing_from_current_view(events, history, now, served)
    if latest is not None:
        latest.update(latest_assertions(events, history, evidence))
    return events, evidence


def latest_assertions(
    events: Sequence[FactEvent],
    history: Sequence[FactEvent],
    evidence: Mapping[str, tuple[EvidenceCard, ...]],
) -> dict[str, datetime]:
    """Per fact id of `events`, when a memo that still stands behind it last asserted it.

    Of its current episode (`_current_episode_support`), DUPLICATE ones included. `evidence` is the
    live cards of each fact (`live_cards`): an assertion none of whose cards is live does not count.
    """
    cited = {fact_id: {card.card_id for card in cards} for fact_id, cards in evidence.items()}
    latest: dict[str, datetime] = {}
    for event in _current_episode_support(events, history):
        fact_id = event.fact_id or ""
        cards = {card.card_id for card in event.evidence_cards}
        if cards and cards.isdisjoint(cited.get(fact_id, ())):
            continue
        moment = _as_utc(event.created_at)
        latest[fact_id] = max(moment, latest.get(fact_id, moment))
    return latest


def _every_memo(names: frozenset[str]) -> frozenset[str]:
    return names


def listing_from_current_view(
    events: Sequence[FactEvent],
    history: Sequence[FactEvent],
    now: datetime,
    served: ServedSources | None,
) -> tuple[tuple[FactEvent, ...], dict[str, tuple[EvidenceCard, ...]]]:
    """The listed events and their live cards. `served` None counts every memo as served, so a card a
    redaction erased is the only one that neither keeps its fact listed nor is cited."""
    if served is None:
        served = _every_memo
    history = _current_episode_support(events, history)
    absent = absent_fact_ids(history, served, now)
    events = tuple(event for event in events if event.fact_id not in absent)
    return tuple(events), live_cards(history, served, now)


def _current_episode_support(
    events: Sequence[FactEvent], support: Sequence[FactEvent]
) -> tuple[FactEvent, ...]:
    """The assertions each listed fact is in force under, DUPLICATE ones included.

    `events` holds a fact's first assertion in force, alone (a listing) or beside its later ones (the
    write gate's candidates). What hides an assertion hides every earlier one of its fact, so those
    after the first are in force too. `support` may be a whole history, so one a retraction or
    withdrawal takes back is left out.
    """
    retracted = retracted_keys(support)
    listed = {event.event_id for event in events}
    started: set[str] = set()
    selected: set[str] = set()
    for event in sorted(support, key=lambda row: (_as_utc(row.created_at), row.event_id)):
        if event.event_type != "asserted" or event.fact_id is None:
            continue
        if event.event_id in listed:
            started.add(event.fact_id)
        if event.fact_id in started and retraction_key(event) not in retracted:
            selected.add(event.event_id)
    return tuple(event for event in support if event.event_id in selected)


def listing_payload(
    events: Sequence[FactEvent],
    evidence: Mapping[str, tuple[EvidenceCard, ...]],
    permitted: Callable[[str], bool] | None = None,
    observations: Sequence[Observation] | None = None,
    latest: Mapping[str, datetime] = MappingProxyType({}),
) -> dict[str, list[dict[str, object]]]:
    """The `facts` and `contested` halves of a current-facts listing, as both surfaces print them.

    With `observations` (the tenant's observation rows, `recall.fact_observations`), a fact that
    misfits a live one is listed under `refuted`, with the observations that refuted it, and
    takes no part in `facts` or `contested`; every listed fact carries its key's latest live
    observations under `observations`. `latest` says when each fact was last asserted
    (`latest_assertions`), which decides what an expired observation still refutes.

    A fact lists its memos in `sources` and their cards in `evidence_card_ids`. With `permitted`,
    a memo it refuses is left out of both, and a fact left with no permitted memo is not listed.
    Facts that conflict with no supersession between their memos go under `contested`
    (`split_contested`).
    """
    sources = {
        fact_id: tuple(sorted({card.source for card in group})) for fact_id, group in evidence.items()
    }
    if permitted is not None:
        sources = {fact_id: tuple(name for name in names if permitted(name))
                   for fact_id, names in sources.items()}
        events = tuple(event for event in events if sources.get(event.fact_id or ""))

    def card_ids(event: FactEvent) -> list[str]:
        allowed = sources.get(event.fact_id or "", ())
        return [card.card_id for card in evidence.get(event.fact_id or "", ())
                if permitted is None or card.source in allowed]

    def names(event: FactEvent) -> list[str]:
        return list(sources.get(event.fact_id or "", ()))

    refuted: Mapping[str, tuple[Observation, ...]] = {}
    shown: Mapping[str, list[Observation]] = {}
    refuted_events: dict[str, FactEvent] = {}
    if observations is not None:
        from recall.fact_observations import live, refutations

        refuted = refutations(events, observations, latest)
        refuted_events = {event.event_id: event for event in events if event.event_id in refuted}
        events = tuple(event for event in events if event.event_id not in refuted)
        by_key: dict[str, list[Observation]] = {}
        for row in sorted(live(observations), key=lambda row: _as_utc(row.recorded_at)):
            by_key.setdefault(row.key, []).append(row)
        shown = by_key

    def observed(event: FactEvent) -> dict[str, object]:
        if observations is None or event.fact is None:
            return {}
        rows = shown.get(fact_conflict_key(event.fact), [])[-OBSERVATIONS_SHOWN:]
        return {"observations": [row.to_payload() for row in rows]}

    standing, contested = split_contested(events)
    payload: dict[str, list[dict[str, object]]] = {
        "facts": [
            {
                "event_id": event.event_id,
                "fact_id": event.fact_id,
                "fact": event.fact.to_payload() if event.fact else None,
                "evidence_card_ids": card_ids(event),
                "generation_id": event.generation_id,
                "writer": event.writer,
                "asserted_at": event.created_at.isoformat(),
                "sources": names(event),
                **observed(event),
            }
            for event in standing
        ],
        "contested": [
            {
                "namespace": group[0].fact.namespace if group[0].fact else None,
                "subject": group[0].fact.subject if group[0].fact else None,
                "predicate": group[0].fact.predicate if group[0].fact else None,
                "context": group[0].fact.context if group[0].fact else {},
                "values": [
                    {
                        "fact": event.fact.to_payload() if event.fact else None,
                        "fact_id": event.fact_id,
                        "sources": names(event),
                        "evidence_card_ids": card_ids(event),
                        **observed(event),
                    }
                    for event in group
                ],
            }
            for group in contested
        ],
    }
    if observations is not None:
        payload["refuted"] = [
            {
                "event_id": event_id,
                "fact_id": event.fact_id,
                "fact": event.fact.to_payload() if event.fact else None,
                "sources": names(event),
                "evidence_card_ids": card_ids(event),
                "refuted_by": [row.to_payload() for row in rows[-OBSERVATIONS_SHOWN:]],
            }
            for event_id, rows in refuted.items()
            for event in (refuted_events[event_id],)
        ]
    return payload


def split_contested(
    current: Sequence[FactEvent],
) -> tuple[tuple[FactEvent, ...], tuple[tuple[FactEvent, ...], ...]]:
    """`current` split into the facts that stand alone and the groups that disagree.

    Two current facts that conflict (`facts_conflict`: same key, another value, overlapping
    windows) are both contested: memos that state different values with no supersession between
    them leave the question open, and neither is listed as the answer. Values in separate windows
    are history, not a dispute. A group is the contested facts of one conflict key, in order.
    """
    by_key: dict[str, list[FactEvent]] = {}
    for event in current:
        if event.fact is not None:
            by_key.setdefault(fact_conflict_key(event.fact), []).append(event)
    contested: set[str] = set()
    for group in by_key.values():
        kinds = [predicate_cardinality(event.fact) for event in group if event.fact is not None]
        if "single" not in kinds and len(set(kinds)) == 1:
            continue
        value_groups: dict[str, list[int]] = {}
        for index, event in enumerate(group):
            if event.fact is not None:
                value_groups.setdefault(canonical_json(event.fact.object), []).append(index)
        distinct_values = list(value_groups.values())
        for left_offset, left_indices in enumerate(distinct_values):
            for right_indices in distinct_values[left_offset + 1:]:
                for left_index in left_indices:
                    left = group[left_index]
                    for right_index in right_indices:
                        if kinds[left_index] == kinds[right_index] != "single":
                            continue
                        right = group[right_index]
                        if left.fact and right.fact and facts_conflict(left.fact, right.fact):
                            contested.update((left.event_id, right.event_id))
    standing = tuple(event for event in current if event.event_id not in contested)
    groups = tuple(
        tuple(event for event in group if event.event_id in contested)
        for group in by_key.values()
        if any(event.event_id in contested for event in group)
    )
    return standing, groups


def intervals_overlap(left: AtomicFact, right: AtomicFact) -> bool:
    """Whether two fact validity intervals overlap, treating missing ends as open.

    On the same bounds as the supersession index (`_span`), so a refusal and a projection agree
    on what an open end means."""
    left_start, left_end = _span(fact_window(left))
    right_start, right_end = _span(fact_window(right))
    return max(left_start, right_start) < min(left_end, right_end)


PredicateCardinality = FactCardinality

#: The cardinality of a predicate a fact does not declare its own for (matched case-insensitively).
#: Every predicate not named here is single-valued, which is the conservative reading: a second
#: value of a single-valued predicate is refused or contested, never silently added.
DEFAULT_PREDICATE_CARDINALITY: Mapping[str, PredicateCardinality] = MappingProxyType(
    {
        **dict.fromkeys(
            (
                "email", "emails", "email_address", "phone", "phones", "phone_number", "alias",
                "aliases", "nickname", "nicknames", "tag", "tags", "language", "languages",
                "skill", "skills", "member_of", "child", "children", "pet", "pets",
                "citizenship", "nationality", "country_of_citizenship", "educated_at", "author",
                "authors", "genre", "genres", "founder", "founders", "founded_by", "notable_work",
                "notable_works", "award", "awards", "hobby", "hobbies", "sibling", "siblings",
                "friend", "friends", "allergy", "allergies",
                # Wikidata property ids, lower-cased as the lookup is, for the properties whose
                # values one subject commonly holds at once (citizenship P27, author P50, country
                # of origin P495, founder P112, position played P413, performer P175, creator
                # P170, developer P178, educated at P69, genre P136, languages spoken P1412,
                # official language P37, notable work P800, occupation P106, work location P937,
                # language of work P407, child P40, original broadcaster P449). Wikidata's own
                # constraints cannot decide this: they also call properties held one at a time
                # (chief executive officer, head coach, spouse) multi-valued, because Wikidata
                # keeps their history as separate statements.
                "p27", "p50", "p495", "p112", "p413", "p175", "p170", "p178", "p69", "p136",
                "p1412", "p37", "p800", "p106", "p937", "p407", "p40", "p449",
            ),
            "set",
        ),
        **dict.fromkeys(("event", "visited", "attended", "met", "occurred"), "event"),
    }
)


def predicate_cardinality(fact: AtomicFact) -> PredicateCardinality:
    """The fact's own declared cardinality, else its predicate's, else ``single``."""
    if fact.cardinality is not None:
        return fact.cardinality
    return DEFAULT_PREDICATE_CARDINALITY.get(fact.predicate.casefold(), "single")


def facts_conflict(left: AtomicFact, right: AtomicFact) -> bool:
    """Whether two facts disagree: they compete (`facts_compete`) and their values differ as an
    observation compares them (`values_equal`), so `5432` and `"5432"` agree."""
    from recall.fact_observations import values_equal  # local: that module imports this one

    return facts_compete(left, right) and not values_equal(left.object, right.object)


def facts_compete(left: AtomicFact, right: AtomicFact) -> bool:
    """Whether one fact may supersede the other: one subject, predicate and context, a value that is
    not the same JSON, overlapping windows, and not both of one multi-valued cardinality. Two
    set-valued values (a second email)
    or two events (a second visit) hold at once, so they never contradict each other
    (`predicate_cardinality`). Two that disagree on cardinality do conflict: a fact declaring
    `set` slipped a second value past a single-valued one, both standing and neither contested
    (2026-10-21 audit, STAKES-002). Compared on the canonical (NFC) forms, as the conflict key is."""
    kind = predicate_cardinality(left)
    return (
        left.namespace == right.namespace
        and left.subject == right.subject
        and left.predicate == right.predicate
        and canonical_json(left.context) == canonical_json(right.context)
        and canonical_json(left.object) != canonical_json(right.object)
        and (kind == "single" or kind != predicate_cardinality(right))
        and intervals_overlap(left, right)
    )


def project_current(
    events: Sequence[FactEvent], now: datetime, served: ServedSources | None = None
) -> tuple[FactEvent, ...]:
    """The facts in force at `now`: asserted, inside their validity, not retracted, and not hidden
    by a successor valid at `now` (`fact_supersession`).

    With `served`, a fact none of whose memos the store serves now is left out (`absent_fact_ids`).
    A fact in force under two assertions (a re-assertion that adds a supersession is recorded
    anew, `repeats_assertion`) is listed once, under the first.
    """
    index = fact_supersession(events)
    retracted = retracted_keys(events)
    absent = absent_fact_ids(events, served, now)
    counted = applications(events)
    instant = _as_utc(now)
    listed: set[str | None] = set()
    current: list[FactEvent] = []
    for event in events:
        if (
            event.event_id in counted
            and event.fact is not None
            and event.fact_id not in listed
            and retraction_key(event) not in retracted
            and event.fact_id not in absent
            and _holds(fact_window(event.fact), instant)
            and not index.hidden_at(event, instant)
        ):
            listed.add(event.fact_id)
            current.append(event)
    return tuple(current)
