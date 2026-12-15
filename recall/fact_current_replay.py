"""Derive current-fact rows by replaying the immutable fact ledger."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from recall.fact_projection import _EARLIEST, _LATEST, fact_window
from recall.provenance_controller import (
    FactEvent,
    applications,
    fact_conflict_key,
    fact_supersession,
    retracted_keys,
    retraction_key,
)
from recall.types import AtomicFact


#: One effective interval: the assertion, its fact, and ``[low, high)``.
IntervalRow = tuple[str, str, datetime, datetime]


@dataclass(frozen=True)
class KeyProjection:
    """What one conflict key's history puts in the tables."""

    #: `FactSupersession.in_force` of every applied, unretracted assertion, one row per interval,
    #: cut as `project_key` says.
    intervals: tuple[IntervalRow, ...]
    #: The assertions no retraction names, DUPLICATE ones included: what `absent_fact_ids` and
    #: `live_sources` read a fact's cards from.
    live: frozenset[str]


def leaves_utc_range(fact: AtomicFact) -> bool:
    """Whether `fact` starts before `_EARLIEST` or ends after `_LATEST`, where `project_key` stores
    no interval. An absent bound counts as neither."""
    start, end = fact_window(fact)
    return (start is not None and start < _EARLIEST) or (end is not None and end > _LATEST)


def project_key(events: Sequence[FactEvent]) -> KeyProjection:
    """The rows of one conflict key, from its events in ledger order, by `project_current`'s rule.

    `project_current` lists an assertion at `now` when it asserts its fact, is not retracted and
    `now` lies in its window and outside every window that hides it; the last two are
    `FactSupersession.in_force`, so the intervals here hold exactly the instants it is listed at,
    before the per-fact dedupe and the served check a read applies (`current_view`). Each is cut
    to the range from `_EARLIEST` up to, not including, `_LATEST`, and one wholly outside it is left
    out.
    """
    index = fact_supersession(events)
    retracted = retracted_keys(events)
    counted = applications(events)
    rows: list[IntervalRow] = []
    live: set[str] = set()
    for event in events:
        if event.event_type != "asserted" or event.fact_id is None or retraction_key(event) in retracted:
            continue
        live.add(event.event_id)
        if event.event_id in counted and event.fact is not None:
            rows.extend(
                (event.event_id, event.fact_id, low, high)
                for start, end in index.in_force(event)
                if (low := max(start, _EARLIEST)) < (high := min(end, _LATEST))
            )
    return KeyProjection(tuple(rows), frozenset(live))


#: Given a fact id an event names: whether the ledger holds it, and its conflict key. A fact whose
#: value `recall_forget`'s redaction erased has none of its own; it answers the key of the facts it
#: superseded (`resolve_key`), or None when it bears on no key.
NamedKey = Callable[[str], tuple[bool, str | None]]
#: What the ledger holds of a fact id: None when nothing, else its value's conflict key (None when
#: the value is redacted) and the fact ids its redacted assertions supersede.
FactHolder = Callable[[str], tuple[str | None, Collection[str]] | None]


def resolve_key(fact_id: str, holder: FactHolder) -> tuple[bool, str | None]:
    """Whether the ledger holds `fact_id`, and its conflict key (`NamedKey`), in any event order.

    Its value's key, or for a redacted fact the least key reached through the facts its
    assertions supersede, transitively through other redacted ones. Two facts may supersede each
    other (a value restated after its successor), so each is visited once.
    """
    held = holder(fact_id)
    if held is None:
        return False, None
    keys: set[str] = set()
    seen = {fact_id}
    pending = [held]
    while pending:
        key, superseded = pending.pop()
        if key is not None:
            keys.add(key)
            continue
        for named in superseded:
            if named not in seen:
                seen.add(named)
                below = holder(named)
                if below is not None:
                    pending.append(below)
    return True, min(keys, default=None)


def event_keys(event: FactEvent, named_key: NamedKey) -> tuple[frozenset[str], str | None]:
    """The conflict keys `event` bears on, and why the tables cannot file it exactly, if they cannot.

    Its own fact's key, and the keys of the facts it names (a successor's predecessors, a
    retraction's fact). The controller only names facts its claim conflicts with, which share
    the claim's key, and a retraction names the fact it retracts, so one key is the rule; two,
    or a named fact the ledger never recorded, is reported, and the tenant replays.
    """
    keys: set[str] = set()
    if event.fact is not None:
        keys.add(fact_conflict_key(event.fact))
    elif event.event_type == "asserted" and event.fact_id is not None and not event.supersedes_fact_ids:
        # An erased DUPLICATE names nothing and has no value: it is filed with the assertion
        # whose fact id the redaction gave it, so a key's history holds it when it stands in for
        # that application (`applications`).
        known, key = named_key(event.fact_id)
        if known and key is not None:
            keys.add(key)
    for fact_id in event.supersedes_fact_ids:
        known, key = named_key(fact_id)
        if not known:
            return frozenset(keys), f"event {event.event_id} names fact {fact_id}, which the ledger does not hold"
        if key is not None:
            keys.add(key)
    if len(keys) > 1:
        return frozenset(keys), f"event {event.event_id} bears on {len(keys)} conflict keys"
    return frozenset(keys), None


#: An event to file: `(event_id, conflict_key, fact_id, event_type)`.
EventRow = tuple[str, str | None, str | None, str]


def file_events(events: Sequence[FactEvent], named_key: NamedKey) -> tuple[list[EventRow], list[str]]:
    """Each event's row, under the least key it bears on, and why the tenant must replay, if it must."""
    rows: list[EventRow] = []
    reasons: list[str] = []
    for event in events:
        keys, reason = event_keys(event, named_key)
        if reason is not None:
            reasons.append(reason)
        rows.append((event.event_id, min(keys, default=None), event.fact_id, event.event_type))
    return rows, reasons


#: A filed event as the tables hold it: `(event_id, conflict_key, fact_id, event_type, live)`.
FiledRow = tuple[str, str | None, str | None, str, bool]
#: An interval as the tables hold it: `(event_id, fact_id, conflict_key, valid_from, valid_until)`;
#: a bound that cannot be read back is None.
StoredInterval = tuple[str, str, str, datetime | None, datetime | None]


#: The event types that hold a fact value, and so may hold a redaction marker instead.
_VALUE_HOLDERS = frozenset({"asserted", "rejected", "abstained"})


@dataclass(frozen=True)
class DerivedTables:
    """What a tenant's whole ledger puts in the tables: what `rebuild_tables` writes."""

    rows: tuple[EventRow, ...]
    projections: Mapping[str, KeyProjection]
    #: Why the tenant may not be answered from the tables, if it may not (`event_keys`).
    reasons: tuple[str, ...]

    def filed(self) -> dict[str, FiledRow]:
        live = {event_id for projection in self.projections.values() for event_id in projection.live}
        return {
            event_id: (event_id, key, fact_id, event_type, event_id in live)
            for event_id, key, fact_id, event_type in self.rows
        }

    def intervals(self) -> set[StoredInterval]:
        return {
            (event_id, fact_id, key, low, high)
            for key, projection in self.projections.items()
            for event_id, fact_id, low, high in projection.intervals
        }


def derive_tables(events: Sequence[FactEvent]) -> DerivedTables:
    """The rows of every conflict key of a tenant, from its events in ledger order. Writes nothing."""
    named: dict[str, str] = {}
    redacted: dict[str, set[str]] = {}
    for event in events:
        if event.fact_id is None:
            continue
        if event.fact is not None:
            named.setdefault(event.fact_id, fact_conflict_key(event.fact))
        elif event.event_type in _VALUE_HOLDERS:
            superseded = redacted.setdefault(event.fact_id, set())
            if event.event_type == "asserted":
                superseded.update(event.supersedes_fact_ids)
    resolved: dict[str, str | None] = {}

    def holder(fact_id: str) -> tuple[str | None, Collection[str]] | None:
        if fact_id in named:
            return named[fact_id], ()
        if fact_id in resolved:
            return resolved[fact_id], ()
        return (None, redacted[fact_id]) if fact_id in redacted else None

    def lookup(fact_id: str) -> tuple[bool, str | None]:
        known, key = resolve_key(fact_id, holder)
        if known:
            resolved[fact_id] = key
        return known, key

    rows, reasons = file_events(events, lookup)
    groups: dict[str, list[FactEvent]] = {}
    for event, (_event_id, key, _fact_id, _event_type) in zip(events, rows, strict=True):
        if key is not None:
            groups.setdefault(key, []).append(event)
    return DerivedTables(
        tuple(rows), {key: project_key(history) for key, history in groups.items()}, tuple(reasons)
    )


@dataclass(frozen=True)
class Verification:
    """The tables against what the ledger derives now (`verify_tables`); ids, never values.

    A count can say the tables lag; only this can say they were edited. It proves nothing about
    the ledger itself, which its triggers and grants keep append-only.
    """

    tenant_id: str
    #: Events the ledger derives and the tables do not file, filed with other values, or filed
    #: but derived by nothing.
    events_missing: tuple[str, ...]
    events_changed: tuple[str, ...]
    events_extra: tuple[str, ...]
    #: Intervals derived and absent, or stored and not derived (event ids of each, one per interval).
    intervals_missing: tuple[str, ...]
    intervals_extra: tuple[str, ...]
    mode_stored: str
    mode_derived: str

    @property
    def matches(self) -> bool:
        return not (
            self.events_missing or self.events_changed or self.events_extra
            or self.intervals_missing or self.intervals_extra
        ) and self.mode_stored == self.mode_derived

    def to_payload(self, *, examples: int = 20) -> dict[str, object]:
        def part(ids: tuple[str, ...]) -> dict[str, object]:
            return {"count": len(ids), "examples": sorted(ids)[:examples]}

        return {
            "matches": self.matches,
            "events": {
                "missing": part(self.events_missing), "changed": part(self.events_changed),
                "extra": part(self.events_extra),
            },
            "intervals": {"missing": part(self.intervals_missing), "extra": part(self.intervals_extra)},
            "mode": {"stored": self.mode_stored, "derived": self.mode_derived},
        }
