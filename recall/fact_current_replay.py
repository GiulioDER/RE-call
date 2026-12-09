"""Derive current-fact rows by replaying the immutable fact ledger."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from recall.provenance_controller import (
    FactEvent,
    applications,
    fact_conflict_key,
    fact_supersession,
    retracted_keys,
    retraction_key,
)


#: One effective interval: the assertion, its fact, and ``[low, high)``.
IntervalRow = tuple[str, str, datetime, datetime]


@dataclass(frozen=True)
class KeyProjection:
    """What one conflict key's history puts in the tables."""

    #: `FactSupersession.in_force` of every applied, unretracted assertion, one row per interval.
    intervals: tuple[IntervalRow, ...]
    #: The assertions no retraction names, DUPLICATE ones included: what `absent_fact_ids` and
    #: `live_sources` read a fact's cards from.
    live: frozenset[str]


def project_key(events: Sequence[FactEvent]) -> KeyProjection:
    """The rows of one conflict key, from its events in ledger order, by `project_current`'s rule.

    `project_current` lists an assertion at `now` when it asserts its fact, is not retracted and
    `now` lies in its window and outside every window that hides it; the last two are
    `FactSupersession.in_force`, so the intervals here hold exactly the instants it is listed at,
    before the per-fact dedupe and the served check a read applies (`current_view`).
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
                for low, high in index.in_force(event)
                if low < high
            )
    return KeyProjection(tuple(rows), frozenset(live))


#: Given a fact id an event names: whether the ledger holds it, and its conflict key. A fact whose
#: value `recall_forget`'s redaction erased has none of its own; it answers the key its assertion
#: was filed under (that of the facts it superseded), or None when it bears on no key.
NamedKey = Callable[[str], tuple[bool, str | None]]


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

    rows: tuple[tuple[str, str | None, str | None, str], ...]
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
    named: dict[str, str | None] = {}
    redacted: set[str] = set()
    for event in events:
        if event.fact is not None and event.fact_id is not None:
            named.setdefault(event.fact_id, fact_conflict_key(event.fact))
        elif event.event_type in _VALUE_HOLDERS and event.fact_id is not None:
            named.setdefault(event.fact_id, None)  # a redacted value: no key of its own
            redacted.add(event.fact_id)

    def lookup(fact_id: str) -> tuple[bool, str | None]:
        return fact_id in named, named.get(fact_id)

    rows: list[tuple[str, str | None, str | None, str]] = []
    groups: dict[str, list[FactEvent]] = {}
    reasons: list[str] = []
    for event in events:
        keys, reason = event_keys(event, lookup)
        if reason is not None:
            reasons.append(reason)
        key = min(keys) if keys else None
        rows.append((event.event_id, key, event.fact_id, event.event_type))
        if key is not None:
            groups.setdefault(key, []).append(event)
            if event.fact_id in redacted and event.event_type == "asserted" and named[event.fact_id] is None:
                # A redacted successor is filed under its predecessors' key, so the retraction or
                # withdrawal naming it must be too, or that key's history keeps it as a successor.
                named[event.fact_id] = key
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
