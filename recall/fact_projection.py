"""What a fact ledger's history says, computed without the ledger or the controller.

It holds the request-id forms the ledger mints for its own events (`reserved_request_id`),
retraction and withdrawal planning, validity
windows and the interval helpers (`fact_window`), the supersession index (`fact_supersession`),
the write-ordering helper `ordered_after` and the conflict-key hash `fact_conflict_key`.

`recall.provenance_controller` re-exports the projection names it held before this module existed,
so both import paths give the same objects. Import the planners from here; `recall.fact_ledger`
re-exports `plan_retractions` and `plan_withdrawals`. This module imports the event vocabulary
(`recall.fact_events`) and never the controller.
"""
from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from types import MappingProxyType

from recall.fact_events import DecisionCode, FactEvent, _as_utc, canonical_json, fact_identity
from recall.fact_events import FactWindow as FactWindow
from recall.types import AtomicFact, EvidenceCard, FactCardinality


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


def asserts_fact(event: FactEvent) -> bool:
    """Whether an event is an application of its fact by its own record: `asserted`, and not a
    DUPLICATE. Projections decide over the whole history instead (`applications`)."""
    return event.event_type == "asserted" and event.decision_code != DecisionCode.DUPLICATE


def applications(events: Iterable[FactEvent]) -> dict[str, FactEvent]:
    """The assertions projections count as applications of their fact, by event id, in ledger
    order, each as it is counted.

    A fact applied again under a new request records a second `asserted` event coded DUPLICATE,
    written while an application of the same fact is a candidate: it repeats the latest earlier
    application of its fact, and the two are one episode. It is skipped, so the fact is listed
    once, unless that application was withdrawn. Then the DUPLICATE is counted in its place AS
    it: with its supersession (a DUPLICATE is stored with none) and at its point in the ledger,
    so it hides exactly what the withdrawn application hid, and a value another memo still states
    keeps its supersession and all, which is what `plan_withdrawals` promises. A retracted
    application needs no stand-in: none is retracted while a DUPLICATE that repeats it has a memo left
    (`plan_retractions`), and a retracted successor still hides (`FactSupersession`). Before this,
    withdrawing the APPLIED memo of a fact whose DUPLICATE's memo had been forgotten made the value
    the fact superseded current again, while the other order kept it retired (2026-10-27 audit of
    #921, STAKES-001).
    """
    history = tuple(events)
    withdrawn = withdrawn_event_ids(history)
    counted: dict[str, FactEvent] = {}
    latest: dict[str, FactEvent] = {}
    for event in history:
        fact_id = event.fact_id
        if event.event_type != "asserted" or fact_id is None:
            continue
        if not asserts_fact(event):  # a DUPLICATE
            repeated = latest.get(fact_id)
            if repeated is None or repeated.event_id not in withdrawn:
                continue
            event = replace(
                event, supersedes_fact_ids=repeated.supersedes_fact_ids, created_at=repeated.created_at
            )
        counted[event.event_id] = event
        latest[fact_id] = event
    return counted


RetractionKey = tuple[str | None, str, frozenset[str]]


def retraction_key(event: FactEvent) -> RetractionKey:
    """What an `asserted` event and the `retracted` event that retracts it share.

    The fact, the generation and the exact set of evidence cards: a retraction hides the
    applications it was written for and no other, so the same fact applied again later from a new
    memo (new cards) is listed, and nothing depends on how two events with one timestamp sort.
    """
    return event.fact_id, event.generation_id, frozenset(card.card_id for card in event.evidence_cards)


def retracted_keys(events: Iterable[FactEvent]) -> frozenset[RetractionKey]:
    """The `retraction_key` of every assertion that a `retracted` or `withdrawn` event in `events`
    takes away.

    A withdrawal names its assertion by event id (`withdrawn_event_ids`) and carries no cards, so
    no copy of a value is written to withdraw it; its key is read from the assertion itself, which
    the same history holds. Every projection hides a withdrawn assertion as it hides a retracted
    one; `fact_supersession` is where the two differ.
    """
    history = tuple(events)
    withdrawn = withdrawn_event_ids(history)
    keys: set[RetractionKey] = {
        (fact_id, event.generation_id, frozenset(card.card_id for card in event.evidence_cards))
        for event in history
        if event.event_type == "retracted"
        for fact_id in event.supersedes_fact_ids
    }
    if withdrawn:
        keys.update(retraction_key(event) for event in history if event.event_id in withdrawn)
    return frozenset(keys)


def withdrawn_event_ids(events: Iterable[FactEvent]) -> frozenset[str]:
    """The ids of the assertions a `withdrawn` event in `events` names (`WITHDRAWAL_REQUEST_PREFIX`)."""
    width = len(WITHDRAWAL_REQUEST_PREFIX)
    return frozenset(
        event.request_id[width:]
        for event in events
        if event.event_type == "withdrawn" and event.request_id.startswith(WITHDRAWAL_REQUEST_PREFIX)
    )


_EARLIEST = datetime.min.replace(tzinfo=UTC)


_LATEST = datetime.max.replace(tzinfo=UTC)


#: The request-id suffix of the `superseded` event that follows an applied assertion.
SUPERSESSION_REQUEST_SUFFIX = ":supersession"


#: The suffix of that event's id after its assertion's (`recall.provenance_controller.supersession_ids`).
SUPERSESSION_EVENT_SUFFIX = "_sup"


#: The request-id prefix of a `retracted` event (`recall.fact_ledger.retraction_ids`).
RETRACTION_REQUEST_PREFIX = "retraction:"


#: The request-id prefix of a `withdrawn` event: the rest is the withdrawn assertion's event id.
WITHDRAWAL_REQUEST_PREFIX = "withdrawal:"


#: The request-id prefix of a memo's own statement (`recall.stated_facts.stated_request_id`).
STATED_REQUEST_PREFIX = "stated:"


def reserved_request_id(request_id: str) -> bool:
    """Whether `request_id` has a form the ledger mints for its own events, so no client may send it.

    A request id is unique per tenant, so a client request under `<id>:supersession` or
    `retraction:<event id>` took the server's slot: PostgreSQL, SQLite and lite answered it
    DUPLICATE and recorded nothing, while the in-memory ledger, which never registered the
    supersession id, appended a second row under it (2026-10-21 supersession audit). A `stated:`
    id is a memo's own statement (`recall.stated_facts`), which a client request would pre-empt.
    """
    return request_id.endswith(SUPERSESSION_REQUEST_SUFFIX) or request_id.startswith(
        (RETRACTION_REQUEST_PREFIX, WITHDRAWAL_REQUEST_PREFIX, STATED_REQUEST_PREFIX)
    )


def fact_window(fact: AtomicFact) -> FactWindow:
    return (
        _as_utc(fact.valid_from) if fact.valid_from else None,
        _as_utc(fact.valid_until) if fact.valid_until else None,
    )


def event_window(event: FactEvent) -> FactWindow | None:
    """The window `event`'s fact holds in: its fact's, else the one its redaction marker kept, else
    unknown (None), which every marker without a window gives (`recall.fact_events.marker_window`)."""
    return fact_window(event.fact) if event.fact is not None else event.redacted_window


def _holds(window: FactWindow | None, instant: datetime) -> bool:
    """Whether `instant` lies in `window`; an unknown window (None) holds at every instant."""
    if window is None:
        return True
    start, end = window
    return (start is None or instant >= start) and (end is None or instant < end)


def _without(
    intervals: list[tuple[datetime, datetime]], window: FactWindow | None
) -> list[tuple[datetime, datetime]]:
    """`intervals` less `window` (None, unknown, removes everything)."""
    if window is None:
        return []
    start, end = window[0] or _EARLIEST, window[1] or _LATEST
    out: list[tuple[datetime, datetime]] = []
    for low, high in intervals:
        if end <= low or high <= start:
            out.append((low, high))
            continue
        if low < start:
            out.append((low, start))
        if end < high:
            out.append((end, high))
    return out


#: A closed-open interval on the whole time line, ``[low, high)``.
Interval = tuple[datetime, datetime]


def _span(window: FactWindow | None) -> Interval:
    """`window` as an interval; an unknown window (None) is the whole line."""
    if window is None:
        return (_EARLIEST, _LATEST)
    return (window[0] or _EARLIEST, window[1] or _LATEST)


def _merge(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """The union of `intervals` as sorted disjoint intervals; an empty one (inverted) adds nothing."""
    merged: list[Interval] = []
    for low, high in sorted(intervals):
        if low >= high:
            continue
        if merged and low <= merged[-1][1]:
            if high > merged[-1][1]:
                merged[-1] = (merged[-1][0], high)
        else:
            merged.append((low, high))
    return tuple(merged)


@dataclass(frozen=True)
class FactSupersession:
    """Which assertion events a ledger's successors hide, and inside which windows.

    **Assertion events, not fact ids.** A successor hides the assertions of the facts it names
    that were recorded BEFORE it, never a later one: Paris, then Rome superseding it, then Paris
    asserted again leaves the third assertion current, where hiding the fact id hid Paris for
    good. **The window rule.** A successor hides only while its own fact holds (half-open
    `valid_from` to `valid_until`), so a successor dated from next quarter leaves today's value
    current, an expired bounded successor gives the old value back, and a 2020 to 2022
    correction leaves the open-ended present alone. **Chains**: what hides a successor hides what
    it hid, each inside its own window, so a value superseded by a temporary one and then by its
    replacement stays hidden while either holds. Whether a successor is still live does not
    matter: forgetting a successor removes its value and gives nothing back. **Withdrawal** is
    the one way back (owner decision, 2026-10-22): a withdrawn successor (`withdrawn_event_ids`)
    hides nothing in its own window but still passes on what hides IT, so in A, then B superseding
    A, then C superseding B, withdrawing B leaves A hidden by C alone (the chain is spliced), and
    withdrawing the head B of A, B makes A current again.

    `hidden` holds, per assertion event, the union of every such window as sorted disjoint
    intervals. A union, not a list: a value asserted again keeps its fact id, so each later
    successor hides every earlier assertion of it, and listing the windows grew by a factor of
    about 1.6 per flip (2026-10-21 supersession audit, SEC-002).
    """

    hidden: Mapping[str, tuple[Interval, ...]]

    def hidden_at(self, event: FactEvent, instant: datetime) -> bool:
        moment = _as_utc(instant)
        return any(low <= moment < high for low, high in self.hidden.get(event.event_id, ()))

    def in_force(self, event: FactEvent) -> list[tuple[datetime, datetime]]:
        """The intervals in which `event`'s fact holds and no successor hides it."""
        if event.fact is None:
            return []
        start, end = fact_window(event.fact)
        intervals = [(start or _EARLIEST, end or _LATEST)]
        for window in self.hidden.get(event.event_id, ()):
            intervals = _without(intervals, window)
            if not intervals:
                break
        return intervals

    def overlaps(self, event: FactEvent, fact: AtomicFact) -> bool:
        """Whether `event` is in force at some instant inside `fact`'s window."""
        start, end = fact_window(fact)
        low, high = start or _EARLIEST, end or _LATEST
        return any(max(a, low) < min(b, high) for a, b in self.in_force(event))


class _WindowTree:
    """The union of the windows in any run of positions.

    A change only marks the unions above it as unknown, and a query merges those it needs.
    """

    def __init__(self, windows: Sequence[tuple[Interval, ...]]) -> None:
        self.size = 1 << max(len(windows) - 1, 0).bit_length()
        self.unions: list[tuple[Interval, ...] | None] = [None] * self.size + [()] * self.size
        self.unions[self.size : self.size + len(windows)] = windows

    def put(self, position: int, windows: tuple[Interval, ...]) -> None:
        node = self.size + position
        self.unions[node] = windows
        while (node := node // 2) and self.unions[node] is not None:
            self.unions[node] = None

    def _union(self, node: int) -> tuple[Interval, ...]:
        known = self.unions[node]
        if known is None:
            known = self.unions[node] = _merge((*self._union(2 * node), *self._union(2 * node + 1)))
        return known

    def over(self, low: int, high: int) -> tuple[Interval, ...]:
        low, high = low + self.size, high + self.size
        spans: list[Interval] = []
        while low < high:
            if low & 1:
                spans.extend(self._union(low))
                low += 1
            if high & 1:
                high -= 1
                spans.extend(self._union(high))
            low, high = low // 2, high // 2
        return _merge(spans)


class _FactSuccessorIndex:
    """One fact identity's successors, without assertion/successor pairs.

    Navigation follows original successor order and skips assertions already entered by the
    DFS. The second tree is in timestamp order: it aggregates each successor's own window,
    plus inherited windows only AFTER that successor resolves. A visiting cycle member still
    contributes its own window, as in the original walk, but not unfinished inheritance.
    Timestamp suffix queries exclude the assertion's own unique ledger event.
    """

    def __init__(
        self,
        claims: Sequence[int],
        successors: Sequence[tuple[FactEvent, FactWindow | None]],
        children: Sequence[FactEvent | None],
        own_windows: Sequence[tuple[Interval, ...]],
    ) -> None:
        self.claims = tuple(claims)
        self.position = {claim: position for position, claim in enumerate(claims)}
        ordered = sorted(claims, key=lambda claim: (_as_utc(successors[claim][0].created_at), claim))
        self.times = [_as_utc(successors[claim][0].created_at) for claim in ordered]
        self.time_position = {claim: position for position, claim in enumerate(ordered)}
        # Two original-order claims per timestamp suffix suffice to exclude the assertion itself
        # when establishing the old root order, including legacy receipts.
        self.first: list[tuple[int, ...]] = [()] * (len(ordered) + 1)
        for position in range(len(ordered) - 1, -1, -1):
            self.first[position] = tuple(sorted((*self.first[position + 1], ordered[position]))[:2])
        self.size = 1 << (len(claims) - 1).bit_length()
        self.active: list[datetime | None] = [None] * (2 * self.size)
        self.unions = _WindowTree([own_windows[claim] for claim in ordered])
        for position, claim in enumerate(claims):
            event = successors[claim][0]
            if children[claim] is not None:
                self.active[self.size + position] = _as_utc(event.created_at)
        for node in range(self.size - 1, 0, -1):
            self._refresh_active(node)

    def _refresh_active(self, node: int) -> None:
        left, right = self.active[2 * node], self.active[2 * node + 1]
        self.active[node] = right if left is None else left if right is None else max(left, right)

    def first_claim(self, written: datetime, own: int | None) -> int | None:
        return next(
            (claim for claim in self.first[bisect_left(self.times, written)] if claim != own),
            None,
        )

    def next_assertion(self, written: datetime) -> int | None:
        latest = self.active[1]
        if latest is None or latest < written:
            return None
        node = 1
        while node < self.size:
            left = self.active[2 * node]
            node = 2 * node if left is not None and left >= written else 2 * node + 1
        return self.claims[node - self.size]

    def enter(self, claim: int) -> None:
        node = self.size + self.position[claim]
        self.active[node] = None
        while node > 1:
            node //= 2
            self._refresh_active(node)

    def publish(self, claim: int, impact: tuple[Interval, ...]) -> None:
        self.unions.put(self.time_position[claim], impact)

    def hidden(self, written: datetime, own: int | None) -> tuple[Interval, ...]:
        low = bisect_left(self.times, written)
        own_position = self.time_position.get(own) if own is not None else None
        if own_position is not None and own_position >= low:
            return _merge((
                *self.unions.over(low, own_position),
                *self.unions.over(own_position + 1, len(self.times)),
            ))
        return self.unions.over(low, len(self.times))


def _withdrawn_for(successor: FactEvent, withdrawn: frozenset[str]) -> str | None:
    """The withdrawn assertion `successor` is, or speaks for, else None.

    A `superseded` event speaks for its assertion (`<assertion id>_sup`). It is only ever a
    successor of its own when that assertion carries no fact, which is what erasing a value
    leaves (PR 950's redaction); withdrawn, it must then be withdrawn with it.
    """
    if successor.event_id in withdrawn:
        return successor.event_id
    if successor.event_type == "superseded" and successor.event_id.endswith(SUPERSESSION_EVENT_SUFFIX):
        holder = successor.event_id.removesuffix(SUPERSESSION_EVENT_SUFFIX)
        if holder in withdrawn:
            return holder
    return None


def _assertions_and_successors(
    events: Sequence[FactEvent],
) -> tuple[dict[str, list[FactEvent]], list[tuple[FactEvent, FactWindow | None]]]:
    """Each fact's applied assertions, and every successor with its window, in ledger order."""

    by_fact: dict[str, list[FactEvent]] = {}
    successors: list[tuple[FactEvent, FactWindow | None]] = []
    paired: set[str] = set()
    for event in applications(events).values():
        if event.fact_id is not None:
            by_fact.setdefault(event.fact_id, []).append(event)
            window = event_window(event)
            if event.supersedes_fact_ids and window is not None:
                successors.append((event, window))
                paired.add(event.request_id + SUPERSESSION_REQUEST_SUFFIX)
            elif event.supersedes_fact_ids and not asserts_fact(event):
                # A DUPLICATE standing in for a withdrawn application whose value a forget or
                # withdraw erased with no window kept: it has no `superseded` event of its own, so it
                # hides what that application superseded, from its point in the ledger and with an
                # unknown window, as the erased application's own `superseded` event did.
                successors.append((event, None))
    for event in events:
        if event.event_type == "superseded" and event.request_id not in paired:
            successors.append((event, event_window(event)))
    return by_fact, successors


def windowed_successors(events: Sequence[FactEvent]) -> frozenset[str]:
    """The ids of the events whose own window `fact_supersession` reads, or may come to read.

    It reads the window of every successor `_assertions_and_successors` lists that is not withdrawn,
    does not speak for a withdrawn assertion, and names a fact that was applied. It may come to read
    the window of a DUPLICATE whose latest earlier application is one of these: withdrawing that
    application makes the DUPLICATE the successor in its place (`applications`). A forget keeps the
    window on the markers of these events alone (`recall.fact_redaction`).
    """
    withdrawn = withdrawn_event_ids(events)
    by_fact, successors = _assertions_and_successors(events)
    read = {
        event.event_id
        for event, _window in successors
        if _withdrawn_for(event, withdrawn) is None and not by_fact.keys().isdisjoint(event.supersedes_fact_ids)
    }
    counted = applications(events)
    latest: dict[str, str] = {}
    stand_ins: set[str] = set()
    for event in events:
        if event.event_type != "asserted" or event.fact_id is None:
            continue
        if event.event_id in counted:
            latest[event.fact_id] = event.event_id
        elif latest.get(event.fact_id) in read:
            stand_ins.add(event.event_id)
    return frozenset(read | stand_ins)


@dataclass(frozen=True)
class _SuccessorClaims:
    """Every successor of a history as a claim, its place in `_assertions_and_successors`' order.

    A withdrawn assertion contributes no window of its own, but passes on the windows
    hiding it. An unpaired receipt for an erased assertion inherits through its holder too.
    Claims are indexed by that logical child so all aliases enter and publish together; no dense
    assertion/successor fallback is needed when a history contains withdrawals.
    """

    by_fact: Mapping[str, Sequence[FactEvent]]  # each fact's applied assertions
    children: Sequence[FactEvent | None]  # the assertion each claim inherits through
    own_windows: Sequence[tuple[Interval, ...]]
    by_child: Mapping[str, Sequence[int]]
    by_event: Mapping[str, int]
    targets: Sequence[Mapping[str, int]]  # the facts each claim names, with their place in it
    indexes: Mapping[str, _FactSuccessorIndex]

    @classmethod
    def of(cls, events: Sequence[FactEvent]) -> _SuccessorClaims:
        withdrawn = withdrawn_event_ids(events)
        by_fact, successors = _assertions_and_successors(events)
        events_by_id = {event.event_id: event for event in events}
        children: list[FactEvent | None] = []
        own_windows: list[tuple[Interval, ...]] = []
        by_child: dict[str, list[int]] = {}
        claims: dict[str, list[int]] = {}
        targets: list[dict[str, int]] = []
        for claim, (successor, window) in enumerate(successors):
            holder = _withdrawn_for(successor, withdrawn)
            child = successor if successor.event_type == "asserted" else events_by_id.get(holder or "")
            children.append(child)
            own_windows.append((_span(window),) if holder is None else ())
            if child is not None:
                by_child.setdefault(child.event_id, []).append(claim)
            positions: dict[str, int] = {}
            for position, fact_id in enumerate(successor.supersedes_fact_ids):
                if fact_id not in positions:
                    positions[fact_id] = position
                    claims.setdefault(fact_id, []).append(claim)
            targets.append(positions)
        indexes = {
            fact_id: _FactSuccessorIndex(group, successors, children, own_windows)
            for fact_id, group in claims.items()
            if fact_id in by_fact
        }
        by_event = {event.event_id: claim for claim, (event, _window) in enumerate(successors)}
        return cls(by_fact, children, own_windows, by_child, by_event, targets, indexes)

    def roots(self) -> list[FactEvent]:
        """The assertions with a successor, by the first pair each is eligible in: the successor's
        position, the target's position within it, then the assertion's within its fact's."""
        roots: list[tuple[int, int, int, FactEvent]] = []
        for fact_id, assertions in self.by_fact.items():
            index = self.indexes.get(fact_id)
            if index is None:
                continue
            for position, assertion in enumerate(assertions):
                first_eligible = index.first_claim(
                    _as_utc(assertion.created_at), self.by_event.get(assertion.event_id)
                )
                if first_eligible is not None:
                    roots.append((first_eligible, self.targets[first_eligible][fact_id], position, assertion))
        return [root for *_order, root in sorted(roots, key=lambda item: item[:3])]

    def enter(self, event: FactEvent) -> None:
        for claim in self.by_child.get(event.event_id, ()):
            for fact_id in self.targets[claim]:
                if fact_id in self.indexes:
                    self.indexes[fact_id].enter(claim)

    def publish(self, event: FactEvent, hidden: tuple[Interval, ...]) -> None:
        """Pass what hides `event` on to the facts it supersedes, with its own window."""
        for claim in self.by_child.get(event.event_id, ()):
            impact = _merge((*self.own_windows[claim], *hidden))
            for fact_id in self.targets[claim]:
                if fact_id in self.indexes:
                    self.indexes[fact_id].publish(claim, impact)


def fact_supersession(events: Sequence[FactEvent]) -> FactSupersession:
    """The successors of every assertion in events, in original ledger traversal order.

    Applied assertions name the facts they supersede; an unpaired legacy superseded receipt
    contributes its own window (unknown when it has no fact and its marker kept none). Equal recorded
    times count as before, while self-reference never hides the assertion itself.

    The original iterative DFS order, including equal-time legacy cycles, is retained using
    per-identity indexes rather than expanding assertion/successor pairs. With compact interval
    unions, navigation, updates and queries take logarithmic work per recorded claim; disjoint
    interval output can itself grow. A legacy tie never selects a dense fallback.
    """
    claims = _SuccessorClaims.of(events)
    resolved: dict[str, tuple[Interval, ...]] = {}
    for root in claims.roots():
        if root.event_id in resolved:
            continue
        stack = [root]
        claims.enter(root)
        while stack:
            event = stack[-1]
            index = claims.indexes.get(event.fact_id) if event.fact_id is not None else None
            written = _as_utc(event.created_at)
            next_claim = index.next_assertion(written) if index is not None else None
            if next_claim is not None:
                next_event = claims.children[next_claim]
                assert next_event is not None  # only claims with a child are navigable
                claims.enter(next_event)
                stack.append(next_event)
                continue
            own = claims.by_event.get(event.event_id)
            hidden = index.hidden(written, own) if index is not None else ()
            resolved[event.event_id] = hidden
            stack.pop()
            claims.publish(event, hidden)
    return FactSupersession(resolved)


def _episodes(
    events: Sequence[FactEvent], index: FactSupersession, counted: Mapping[str, FactEvent]
) -> dict[str, list[tuple[bool, list[FactEvent]]]]:
    """Per fact, its episodes in ledger order: whether one is in force at some instant, and its
    assertions, retracted or not. `index` is `fact_supersession(events)` and `counted` is
    `applications(events)`.

    A DUPLICATE is of the episode of the application it repeats (`applications`), so once successors
    hide that one over its whole window, the DUPLICATE is replaced with it. An erased assertion, which
    has no fact, is left out.
    """
    episodes: dict[str, list[tuple[bool, list[FactEvent]]]] = {}
    for event in events:
        if event.event_type != "asserted" or event.fact is None or event.fact_id is None:
            continue
        told = episodes.setdefault(event.fact_id, [])
        if event.event_id in counted or not told:
            told.append((bool(index.in_force(event)), []))
        told[-1][1].append(event)
    return episodes


def statements_in_force(events: Sequence[FactEvent]) -> frozenset[str]:
    """The event ids of the assertions no successor hides over their whole window, retracted or not,
    a DUPLICATE judged by the application it repeats (`_episodes`)."""
    episodes = _episodes(events, fact_supersession(events), applications(events))
    return frozenset(event.event_id for told in episodes.values() for live, stated in told if live for event in stated)


@dataclass(frozen=True)
class RetractionPlan:
    """What `plan_retractions` selects, and what it read the history with: its supersession index, its
    applications and the retraction keys already taken, which `retracted_facts` counts with."""

    assertions: tuple[FactEvent, ...]
    index: FactSupersession
    applications: Mapping[str, FactEvent]
    retracted: frozenset[RetractionKey]


def plan_retractions(
    events: Sequence[FactEvent],
    *,
    touched: Callable[[EvidenceCard], bool],
    gone: Callable[[EvidenceCard], bool],
) -> RetractionPlan:
    """The assertions a forget retracts of each fact it leaves without evidence: every one in force,
    and every replaced one whose own cards are all gone (`RetractionPlan.assertions`).

    A fact is retracted when at least one of its cards names a source this forget erased
    (`touched`) and every card on every statement of it still in force names a source that is gone.
    One such card left keeps the fact, so a fact two memos support survives forgetting one of them.
    A statement successors hide over its whole window is replaced, and so is a DUPLICATE that repeats it
    (`_episodes`): neither is support. A replaced statement is planned because a withdrawal of the
    successor would otherwise bring it back, and so its cards count for `touched`. One hidden only part
    of the time (a successor that starts next month) is still in force.

    A retraction is stored by `retraction_key`, so it takes back every assertion of the fact on the
    same cards. None is planned for cards on which a later surviving statement of a hidden episode
    relies, since a DUPLICATE stands only while what it repeats does. Forgetting that statement's
    memo plans the fact again.
    """
    index, counted, retracted = fact_supersession(events), applications(events), retracted_keys(events)
    planned: list[FactEvent] = []
    for episodes in _episodes(events, index, counted).values():
        told = [
            (live, [event for event in stated if retraction_key(event) not in retracted]) for live, stated in episodes
        ]
        in_force = [event for live, stated in told if live for event in stated]
        replaced = [event for live, stated in told if not live for event in stated]
        if not any(touched(card) for event in (*in_force, *replaced) for card in event.evidence_cards):
            continue
        if not all(gone(card) for event in in_force for card in event.evidence_cards):
            continue
        relied_on: set[RetractionKey] = set()
        for live, stated in told:
            waiting: list[RetractionKey] = []
            for event in () if live else stated:
                if all(gone(card) for card in event.evidence_cards):
                    waiting.append(retraction_key(event))
                else:
                    relied_on.update(waiting)
                    waiting.clear()
        planned.extend(
            event
            for event in (*in_force, *replaced)
            if retraction_key(event) not in relied_on and all(gone(card) for card in event.evidence_cards)
        )
    return RetractionPlan(tuple(planned), index, counted, retracted)


def retracted_facts(plan: RetractionPlan, written: Sequence[FactEvent]) -> frozenset[str]:
    """The facts the `written` retractions take off the ledger's listing; `plan` is the one they were
    written from, whose index and applications this reuses rather than replaying the history.

    A fact counts when a retraction takes back an application of it (`applications`) that was in force
    at some instant, and no application left is in force at any. A DUPLICATE is not listed for itself,
    and a retraction undoes no supersession, so one index answers for before and after.
    """
    if not written:
        return frozenset()
    taken, before, index = retracted_keys(written), plan.retracted, plan.index
    lost: set[str] = set()
    listed: set[str] = set()
    for event in plan.applications.values():
        key = retraction_key(event)
        if key not in before and index.in_force(event):
            (lost if key in taken else listed).add(str(event.fact_id))
    return frozenset(lost - listed)


def _surviving(events: Sequence[FactEvent], gone: Callable[[EvidenceCard], bool]) -> list[int]:
    """The places of the assertions nothing takes back that have a card left."""
    retracted = retracted_keys(events)
    return [
        place
        for place, event in enumerate(events)
        if event.event_type == "asserted"
        and retraction_key(event) not in retracted
        and not all(gone(card) for card in event.evidence_cards)
    ]


#: The questions a walk over the history answers, by the later place of each: the earlier place, and
#: the statement (a fact and a place) that is kept when the earlier was still in force there.
_Questions = dict[int, list[tuple[int, tuple[str, int]]]]


@dataclass(frozen=True)
class _StatementHistory:
    """The application each statement stands on, and where facts are replaced and assertions withdrawn."""

    events: Sequence[FactEvent]
    owner: Mapping[str, int]  # each assertion's application: itself, or the one a DUPLICATE repeats
    replaced: Mapping[str, Sequence[int]]  # where a fact is superseded by name
    ended: Mapping[str, int]  # where an assertion is withdrawn

    @classmethod
    def of(cls, events: Sequence[FactEvent]) -> _StatementHistory:
        owner: dict[str, int] = {}
        latest: dict[str, int] = {}
        replaced: dict[str, list[int]] = {}
        ended: dict[str, int] = {}
        for at, event in enumerate(events):
            if event.event_type == "asserted":
                if asserts_fact(event):
                    latest[str(event.fact_id)] = at
                owner[event.event_id] = latest.get(str(event.fact_id), at)
            elif event.event_type == "withdrawn":
                ended[event.request_id.removeprefix(WITHDRAWAL_REQUEST_PREFIX)] = at
            if event.event_type in ("asserted", "superseded"):
                for name in event.supersedes_fact_ids:
                    replaced.setdefault(name, []).append(at)
        return cls(events, owner, replaced, ended)

    def settled(self, fact_id: str, first: int, last: int) -> bool | None:
        """Whether the statement at `first` was in force as `last` was recorded, when nothing had
        replaced it or the next value had, at every instant and still; None when it takes the walk."""
        events, ended = self.events, self.ended
        event, later = events[first], self.replaced.get(fact_id, ())
        begun = self.owner[event.event_id]
        following = bisect_right(later, begun)
        hidden: tuple[Interval, ...] = ()
        if following < len(later) and later[following] < last:
            successor = events[later[following]]
            if successor.event_type != "asserted" or ended.get(successor.event_id, last) < last:
                return None if event.fact else False
            hidden = (_span(fact_window(successor.fact) if successor.fact else None),)
        if not asserts_fact(events[begun]) or not FactSupersession({event.event_id: hidden}).in_force(event):
            return False
        return None if hidden else True


def _settled_statements(
    history: _StatementHistory, statements: Collection[tuple[str, int]], surviving: Sequence[int]
) -> tuple[set[tuple[str, int]], _Questions]:
    """The `statements` that a nearest `surviving` one keeps without a walk, and the questions left."""
    remaining: dict[str, list[int]] = {}
    for place in surviving:
        remaining.setdefault(str(history.events[place].fact_id), []).append(place)
    asked: _Questions = {}
    kept: set[tuple[str, int]] = set()
    for fact_id, place in statements:
        others = remaining.get(fact_id, [])
        at = bisect_left(others, place)
        pairs = [(min(place, other), max(place, other)) for other in others[max(at - 1, 0) : at + 1]]
        answers = [history.settled(fact_id, first, last) for first, last in pairs]
        if True in answers:
            kept.add((fact_id, place))
            continue
        for (first, last), answer in zip(pairs, answers, strict=True):
            if answer is None:
                asked.setdefault(last, []).append((first, (fact_id, place)))
    return kept, asked


def _hiding_successors(
    events: Sequence[FactEvent], facts: Iterable[str], held: Mapping[str, Interval]
) -> tuple[dict[str, list[tuple[int, int, Interval]]], dict[int, int]]:
    """The successors of each of `facts`, and how many applications of its fact each assertion follows.

    A successor is (how many of the fact's applications it hides, its place, its window clipped to
    the fact's own, which is in `held`), and each fact's are sorted. The count is by the assertion's
    place and includes the assertion's own application.
    """
    successors: dict[str, list[tuple[int, int, Interval]]] = {fact_id: [] for fact_id in facts}
    reach: defaultdict[str, Counter[str]] = defaultdict(Counter)
    rank: dict[int, int] = {}
    paired: set[str] = set()
    for at, event in enumerate(events):
        fact_id = str(event.fact_id)
        reached: Counter[str] = Counter()
        for name in event.supersedes_fact_ids:
            reached |= reach[name]
        if event.event_type == "asserted":
            if asserts_fact(event):
                reach[fact_id] |= reached
                if fact_id in successors:
                    reach[fact_id][fact_id] += 1
            rank[at] = reach[fact_id][fact_id]
        elif event.event_type != "superseded" or event.request_id in paired:
            continue
        low, high = _span(fact_window(event.fact) if event.fact else None)
        for hidden_fact, applied in reached.items():
            clipped = max(low, held[hidden_fact][0]), min(high, held[hidden_fact][1])
            if clipped[0] < clipped[1]:
                successors[hidden_fact].append((applied, at, clipped))
            paired.add(event.request_id + SUPERSESSION_REQUEST_SUFFIX)
    for found in successors.values():
        found.sort()
    return successors, rank


def _walked_statements(history: _StatementHistory, asked: _Questions) -> set[tuple[str, int]]:
    """The statements in `asked` whose earlier place was still in force as the later was recorded."""
    events, owner, ended = history.events, history.owner, history.ended
    questions = [question for at_place in asked.values() for question in at_place]
    held = {
        fact_id: _span(fact_window(fact))
        for first, (fact_id, _place) in questions
        if (fact := events[first].fact) is not None
    }
    successors, rank = _hiding_successors(events, (fact_id for _first, (fact_id, _place) in questions), held)
    trees: dict[str, _WindowTree] = {}
    leaves: dict[int, list[tuple[_WindowTree, int, Interval]]] = {}
    for fact_id, found in successors.items():
        trees[fact_id] = _WindowTree([()] * len(found))
        for position, (_applied, at, clipped) in enumerate(found):
            leaves.setdefault(at, []).append((trees[fact_id], position, clipped))
    kept: set[tuple[str, int]] = set()
    live: defaultdict[int, set[str]] = defaultdict(set)  # each application's statements not withdrawn
    for at, event in enumerate(events):
        for first, (fact_id, place) in asked.get(at, ()):
            since = bisect_left(successors[fact_id], rank[first], key=lambda successor: successor[0])
            if rank[first] and trees[fact_id].over(since, len(successors[fact_id])) != (held[fact_id],):
                kept.add((fact_id, place))
        withdrawal = event.event_type == "withdrawn"
        named = event.request_id.removeprefix(WITHDRAWAL_REQUEST_PREFIX) if withdrawal else event.event_id
        source = owner.get(named, at)
        if withdrawal:
            live[source].discard(named)
        elif ended.get(named, at) >= at:
            live[source].add(named)
        for tree, position, clipped in leaves.get(source, ()):
            tree.put(position, (clipped,) if live[source] else ())
    return kept


def _episode_survives(
    events: Sequence[FactEvent], statements: Collection[tuple[str, int]], surviving: Sequence[int]
) -> set[tuple[str, int]]:
    """The ones of `statements`, each a fact and the place of an assertion of it, that share an
    episode with one of the `surviving` places.

    Two statements share one when the earlier was still in force as the later was recorded, read
    from the history before the later, so withdrawals plan the same in any order. An episode is an
    unbroken run, so the nearest surviving statement on each side decides, and mostly the next
    successor of the earlier one answers alone (`_StatementHistory.settled`). For the rest, a
    successor hides a fact's first n applications, withdrawn or not: one walk finds each n
    (`_hiding_successors`), and a second answers while it adds and removes the successors' windows,
    clipped to the fact's own (`_walked_statements`). An answer merges only the unions it needs that
    no earlier one left up to date, each as long as its disjoint windows.
    """
    history = _StatementHistory.of(events)
    kept, asked = _settled_statements(history, statements, surviving)
    return kept | _walked_statements(history, asked) if asked else kept


def plan_withdrawals(
    events: Sequence[FactEvent],
    *,
    touched: Callable[[EvidenceCard], bool],
    gone: Callable[[EvidenceCard], bool],
) -> tuple[FactEvent, ...]:
    """The assertions a withdrawal of memos takes back (owner decision, 2026-10-22).

    An assertion is withdrawn when one of its cards names a memo this withdrawal names or erases
    (`touched`) and every one of its cards is gone, even while another memo states the fact. The
    fact stays with the other memo, and so does its supersession: a later DUPLICATE takes the
    withdrawn application's place (`applications`), and an application nothing would replace is left
    as it is while its episode has another statement. In Paris, Rome, Paris again, the first memo is
    of a replaced episode and does not keep the last one's.

    Unlike `plan_retractions`, an application its successors hide, or one an earlier forget
    retracted, is withdrawn too, since withdrawing is what undoes the supersession it made
    (`fact_supersession`): withdrawing the middle of a chain, or a memo forgotten earlier, must
    reach it. An application of another memo that was forgotten, not withdrawn, keeps its
    supersession. One already withdrawn is never planned again.
    """
    withdrawn = withdrawn_event_ids(events)
    counted = applications(events)
    surviving = _surviving(events, gone)
    survivors = set(surviving)
    planned: dict[tuple[str, int], FactEvent] = {}
    replacing: list[tuple[str, int]] = []
    taken_over: set[str] = set()  # the facts a surviving DUPLICATE repeats, walking back from the end
    for place in range(len(events) - 1, -1, -1):
        event = events[place]
        if event.event_type != "asserted" or event.fact_id is None or event.event_id in withdrawn:
            continue
        statement = (event.fact_id, place)
        if any(touched(card) for card in event.evidence_cards) and all(gone(card) for card in event.evidence_cards):
            planned[statement] = event
        if (application := counted.get(event.event_id)) is not None:
            if statement in planned and application.supersedes_fact_ids and event.fact_id not in taken_over:
                replacing.append(statement)
            taken_over.discard(event.fact_id)
        elif place in survivors:
            taken_over.add(event.fact_id)
    lost = _episode_survives(events, replacing, surviving)
    return tuple(event for statement, event in reversed(planned.items()) if statement not in lost)


def withdrawn_facts(
    events: Sequence[FactEvent],
    written: Sequence[FactEvent],
    *,
    gone: Callable[[EvidenceCard], bool],
) -> frozenset[str]:
    """The facts the `written` withdrawals, already in `events`, take a statement of back and no
    remaining memo lists for any date.

    A fact they name is counted unless a remaining statement of it, one nothing takes back that has
    a card left, is in force at some instant. A statement another value replaced keeps no fact.
    """
    if not written:
        return frozenset()
    counted, index, left = applications(events), fact_supersession(events), set(_surviving(events, gone))
    live: dict[str | None, bool] = {}
    listed: set[str] = set()
    for place, event in enumerate(events):
        if event.event_id in counted:
            live[event.fact_id] = bool(index.in_force(event))
        if place in left and live.get(event.fact_id):
            listed.add(str(event.fact_id))
    return frozenset(fact_id for event in written for fact_id in event.supersedes_fact_ids) - listed


def ordered_after(moment: datetime, history: Sequence[FactEvent], fact: AtomicFact) -> datetime:
    """`moment`, or one microsecond after the latest recorded event of `fact`'s conflict key.

    Which assertion a successor hides is decided by ledger order (`fact_supersession`), and
    every ledger orders by `created_at` first. Two applications of one key at the same clock
    reading (an evaluation clock, a fixed test clock, a clock stepped back) would otherwise be
    ordered by event id, a hash, so a value asserted again after its successor could sort before
    it and stay hidden. Every writer of a key holds that key's lock while it reads `history`, so
    this keeps one key's events in the order they were written.
    """
    instant = _as_utc(moment)
    key = fact_conflict_key(fact)
    # The key is a hash of subject, predicate, namespace and context, so only an event that
    # shares the first three is hashed: hashing the whole history on every write, under the
    # key's lock, made writes six times slower at a thousand events (2026-10-21 audit, PERF-002).
    members = [
        event
        for event in history
        if event.fact is not None
        and event.fact.subject == fact.subject
        and event.fact.predicate == fact.predicate
        and event.fact.namespace == fact.namespace
        and fact_conflict_key(event.fact) == key
    ]
    # A `superseded` receipt carries no fact on the durable ledgers, and one whose successor was
    # erased with no window kept pairs with nothing: it hides what it names over the whole line. It
    # belongs to the key of the facts it names, so it orders a new assertion of them too; without it a
    # value asserted again after its successor was forgotten took the receipt's own time under a
    # fixed clock and stayed hidden while the ledger answered APPLIED (2026-11-04 hunt, NUM-001).
    key_ids = {event.fact_id for event in members} | {fact_identity(fact)}
    members += [
        event
        for event in history
        if event.fact is None and key_ids.intersection(event.supersedes_fact_ids)
    ]
    latest = max((_as_utc(event.created_at) for event in members), default=None)
    if latest is not None and instant <= latest:
        return latest + timedelta(microseconds=1)
    return instant


def fact_conflict_key(fact: AtomicFact) -> str:
    """Identity used to serialize all competing values of one predicate context."""
    payload = {
        "namespace": fact.namespace,
        "subject": fact.subject,
        "predicate": fact.predicate,
        "context": fact.context,
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return f"conflict_{digest[:32]}"
