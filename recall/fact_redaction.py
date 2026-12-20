"""Erase what a forgotten memo told the fact ledger: its fact values, its evidence cards, and the
replay receipts that echo them.

`recall_forget` retracts a fact whose only evidence was the forgotten memo (`recall.fact_ledger.
plan_retractions`), which hides it; this module then removes the values themselves, in place, from
the append-only tables. Migrations 0029 and 0046 (PostgreSQL) and the lite file's triggers admit
exactly these rewrites and nothing else:

- A CARD is erased when its memo is one this forget erased (or, for `recall provenance erase`,
  always). Every copy of it, in the card table and inside every ledger event, becomes a marker
  that keeps its tenant, generation and memo name (`recall.types.RedactedEvidenceCard`) under a
  fresh random id: the old id is a hash of the content, so keeping it would keep a low-entropy
  value (a four-digit code) recoverable by enumeration.
- A FACT VALUE is erased when it has cards and every card on every event holding the value
  (asserted, DUPLICATE, rejected, abstained, and a `superseded` event an old SQLite ledger wrote
  with it) is erased now or was before.
  A fact with evidence in a memo that survives is not touched, nor is one a memo this forget did
  not name still holds (a memo gc removed: name it in the forget too). Each holding event's
  payload becomes `{fact_id, redacted, redaction_id}` with a fresh fact id, plus, on an event a
  forget erases whose window `recall.fact_projection` reads or may come to read
  (`windowed_successors`), the fact's own `valid_from` and `valid_until` when it had them
  (`recall.fact_events.kept_window`), and its event and request ids, which hash the value, are
  replaced too; the `retracted`, `withdrawn` and `superseded` events derived from them, and every
  `supersedes_fact_ids` naming the fact, follow, so a retraction or withdrawal still pairs with its
  assertion and every projection lists what it listed before.
- RECEIPTS (`recall_idempotency_receipts`) whose result names an erased id or memo are deleted:
  an id anywhere in the result, a memo's name only as a whole JSON string value, so erasing `x.md`
  keeps a receipt that names only `notes/x.md` or `box.md` (owner decision 2026-11-07). A name
  counts only when the name itself is erased: a card erased by its chunk while another root still
  serves its name leaves that name's receipts to the surviving namesake (CCA BUG-002 of run
  20261106T121445Z). Applying a tenant erase (`recall provenance erase --yes`) deletes every
  receipt of the tenant on both backends, even when there are no ledger or card rewrites.
- The MATERIALIZED CURRENT FACTS (`recall.fact_current`, migration 0030) are rebuilt from the
  rewritten ledger in the same transaction. A read would replay rather than trust rows naming
  ids that no longer resolve, so this is not about answers: those old ids hash the erased values,
  and an erasure that left them would leave what it exists to remove. A PostgreSQL tenant erase
  with no ledger or card rewrites may keep the tables if they already match the erased ledger.

- QUEUED DELIVERIES (the materialization outbox) hold a snapshot of their event. Migration 0029's
  function rebuilds it on PostgreSQL. In a lite file, a queued event the rewritten ledger does not
  hold as queued is deleted (`LiteFactRedactor._drop_erased_deliveries` states the one exception).
  The error of every delivery of the tenant is cleared, whichever event it belongs to: one event's
  error can quote another's value, and nothing can tell which does (owner decision 2026-12-17).
- OBSERVATIONS (`recall.fact_observations`) that measured a value a tenant erase erases lose that
  value and the hash of the output it was read from, whatever key they measured and whether or not
  they were removed (owner decision 2026-12-16; on PostgreSQL, migration 0046's
  `recall_erase_tenant_facts`). Every other observation of the tenant that holds the same output
  hash loses that hash and keeps its value. A forget and a withdrawal touch none. What an erased
  row refuted stays refused (`Observation.erased`).

What stays is the shape of the history: event types, writers, decision codes, times, the memo
names, the validity window of each successor a forget erased, and one `recall_fact_redactions` row
per redaction. That window stays because it bounds what the fact, as a successor, hides: without it
an erased successor dated from next quarter hid its predecessor at every instant, so a forget
changed what was current today (owner decision 2026-12-18). A DUPLICATE of such a successor keeps it
too, because it takes the successor's place if that is withdrawn later, when no value is left to
read the window from. A forget writes no window for a fact that supersedes nothing, a refusal, an
abstention or a successor already withdrawn. A successor withdrawn after a forget erased it keeps
the window on its marker, which nothing reads any more, until a tenant erase. A tenant erase keeps
none anywhere: it erases every value, so no fact is left for a window to bound, and it rewrites each
marker an earlier forget left with a window to the bare marker, keeping its fact id. A marker
written before migration 0043 (lite: before the version that ships it) has no window, which cannot
be recovered: that erased fact still hides what it superseded at every instant. What this
cannot reach, and what removes PostgreSQL's dead row versions, is stated in the "Data erasure" row
of `docs/PRODUCTION.md`.

Ids come from `secrets.token_hex`; `plan_redaction` takes the generator so a test can fix it.
"""
# The SQL identifiers in this module are fixed module constants; values are bound parameters.
# ruff: noqa: S608
from __future__ import annotations

import json
import re
import secrets
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

from recall.fact_current import (
    REBUILD_STATEMENT_TIMEOUT_MS,
    PostgresTables,
    SQLiteTables,
    rebuild_tables,
)
from recall.fact_events import FACT_VALUE_EVENT_TYPES, FactEvent, kept_window
from recall.fact_ledger import (
    FACT_LEDGER_TABLE,
    PostgresMaterializationOutbox,
    connect_tenant,
    decision_event_id,
    lock_fact_keys,
)
from recall.fact_ledger_records import (
    FACT_REDACTIONS_TABLE,
    REDACTION_SESSION_TABLE,
    SQLITE_OUTBOX_TRIGGERS,
    _decode_fact,
    _decode_live_fact,
    _stored_marker_window,
    sqlite_holds_queued,
)
from recall.fact_observations import (
    OBSERVATION_TABLE,
    Observation,
    erase_sqlite_observations,
    measured_ids,
    postgres_observation_rows,
    sqlite_observation_rows,
)
from recall.fact_projection import windowed_successors
from recall.lite.facts import _json
from recall.observability import get_logger
from recall.provenance_controller import (
    RETRACTION_REQUEST_PREFIX,
    SUPERSESSION_EVENT_SUFFIX,
    SUPERSESSION_REQUEST_SUFFIX,
    WITHDRAWAL_REQUEST_PREFIX,
    fact_conflict_key,
    supersession_ids,
)
from recall.schema import FACT_REDACTION_FUNCTION, TENANT_ERASE_FUNCTION
from recall.types import AtomicFact, fact_redaction_marker, is_redaction_marker, redacted_card_marker

if TYPE_CHECKING:
    import sqlite3

    import psycopg

    from recall.lite import LiteStore

_log = get_logger("fact_redaction")

#: The protected function migration 0029 adds; the controller role is granted EXECUTE on it.
REDACTION_FUNCTION = FACT_REDACTION_FUNCTION
EVIDENCE_CARD_TABLE = "recall_evidence_cards"
RECEIPTS_TABLE = "recall_idempotency_receipts"
#: The writer a forget's redaction records; `recall provenance erase` records its own.
REDACTION_WRITER = "recall_forget"
TENANT_ERASE_WRITER = "recall_provenance_erase"
REASONS = frozenset({"forget", "tenant_erase"})
#: The events whose request id names the assertion they take back, by its event id; their own
#: event id is `decision_event_id` of that request id (`recall.fact_ledger.retraction_ids`,
#: `withdrawal_ids`), so both follow a renamed assertion.
_NAMING_PREFIXES = {"retracted": RETRACTION_REQUEST_PREFIX, "withdrawn": WITHDRAWAL_REQUEST_PREFIX}

_NO_TIME = datetime.min.replace(tzinfo=UTC)


def _validate_redaction(reason: str, *, everything: bool) -> None:
    if reason not in REASONS:
        raise ValueError(f"{reason!r} is not a redaction reason")
    if everything != (reason == "tenant_erase"):
        raise ValueError("everything must be true exactly when reason is 'tenant_erase'")


def _token() -> str:
    return secrets.token_hex(16)


@dataclass(frozen=True)
class LedgerRow:
    """One ledger event as stored: JSON columns decoded, nothing else interpreted."""

    event_id: str
    event_type: str
    generation_id: str
    fact_id: str | None
    fact: dict[str, Any] | None
    evidence_cards: list[dict[str, Any]]
    supersedes_fact_ids: list[str]
    request_id: str
    decision_code: str


@dataclass(frozen=True)
class EventRewrite:
    """The new values of one ledger event, keyed by the id it has now."""

    event_id: str
    new_event_id: str
    request_id: str
    fact_id: str | None
    fact: dict[str, Any] | None
    evidence_cards: list[dict[str, Any]]
    supersedes_fact_ids: list[str]

    def payload(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id, "new_event_id": self.new_event_id,
            "request_id": self.request_id, "fact_id": self.fact_id, "fact": self.fact,
            "evidence_cards": self.evidence_cards, "supersedes_fact_ids": self.supersedes_fact_ids,
        }


@dataclass(frozen=True)
class CardRewrite:
    card_id: str
    new_card_id: str
    card: dict[str, Any]

    def payload(self) -> dict[str, Any]:
        return {"card_id": self.card_id, "new_card_id": self.new_card_id, "card": self.card}


@dataclass(frozen=True)
class RedactionPlan:
    """Every rewrite one redaction makes, and what it erases."""

    redaction_id: str
    events: tuple[EventRewrite, ...]
    cards: tuple[CardRewrite, ...]
    #: The distinct fact values erased.
    facts: int
    #: Receipt selectors in the PostgreSQL function's existing format: bare replaced ids and quoted
    #: JSON strings for erased memo names and sources (`_name_needles`).
    needles: tuple[str, ...]
    #: The ids of the observations that measured an erased value; a forget plans none.
    observations: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.events and not self.cards


@dataclass(frozen=True)
class RedactionReport:
    """What one redaction did. `facts_redacted` is what `recall_forget` reports."""

    facts_redacted: int = 0
    events_rewritten: int = 0
    cards_redacted: int = 0
    receipts_deleted: int = 0
    deliveries_dropped: int = 0
    observations_redacted: int = 0
    redaction_id: str | None = None


def redacted_fact(fact_id: str, redaction_id: str) -> dict[str, Any]:
    return fact_redaction_marker(fact_id, redaction_id)


def redacted_card(card: Mapping[str, Any], card_id: str, redaction_id: str) -> dict[str, Any]:
    return redacted_card_marker(
        card_id,
        redaction_id,
        generation_id=card.get("generation_id"),
        source=card.get("source"),
        tenant_id=card.get("tenant_id"),
    )


def _value(row: LedgerRow) -> tuple[AtomicFact, str] | None:
    """A stored fact and the id readers give it (`recall.fact_ledger_records._decode_fact`), recomputed."""
    if row.fact is None or is_redaction_marker(row.fact):
        return None
    return _decode_live_fact(row.fact)


def _name_needles(names: Iterable[str]) -> set[str]:
    """Quoted name selectors, in both spellings understood by earlier PostgreSQL migrations."""
    needles: set[str] = set()
    for name in names:
        if name:
            needles.add(json.dumps(name))  # `\u00e9`: report_use, report_stale, ingest
            needles.add(json.dumps(name, ensure_ascii=False))  # `é`: apply_fact, index, forget
    return needles


_RECEIPT_STRING_TOKEN = re.compile(r'("(?:[^"\\]|\\.)*")([ \t\r\n]*:)?')


def _receipt_has_name(result: str, names: Collection[str], *, valid_json: bool) -> bool:
    """Match decoded string values in JSON accepted by idempotency reconcile's Python decoder."""
    if not valid_json:
        try:
            json.loads(result, parse_int=lambda _: None)
        except (json.JSONDecodeError, RecursionError):
            return False
    return any(
        json.loads(token[1]) in names
        for token in _RECEIPT_STRING_TOKEN.finditer(result)
        if token[2] is None
    )


def plan_redaction(
    tenant_id: str,
    rows: Sequence[LedgerRow],
    stored_cards: Iterable[tuple[str, Mapping[str, Any]]],
    *,
    erased: Callable[[str], bool] | None,
    everything: bool = False,
    token: Callable[[], str] | None = None,
    erased_chunk: Callable[[str], bool] | None = None,
    kept_chunk: Callable[[str], bool] | None = None,
    name_gone: Callable[[str], bool] | None = None,
    sources: Iterable[str] = (),
    observations: Iterable[Observation] = (),
    stored_card_ids_are_unique: bool = False,
) -> RedactionPlan:
    """The rewrites that erase what `erased` memos supplied (every value, with `everything`).

    `erased(name)` says whether a card naming memo `name` is erased now, and `erased_chunk(chunk_id)`
    whether the chunk a card cites is: a memo another root holds under the same name does not keep a
    card of the erased root's chunk (owner decision 2026-11-06, CCA SEC-001). `kept_chunk(chunk_id)`
    says a card's chunk is only pruned, so its card is evidence whatever its name says: a memo
    pruned from disk is a state, and its namesake in another root being forgotten erases nothing
    of it (CCA BUG-001 of run 20261106T212835Z). `name_gone(name)` says a name serves nothing now:
    the name of a card erased by its chunk is then a receipt needle too, as the name of a memo
    forgotten under it, though a pruned memo of another root carries it (CCA BUG-001 of run
    20261107T124651Z; owner decision 2026-11-07, "erase"). `sources` are the absolute sources the
    erasure removed, receipt needles under their own name, since a tool's receipt names a memo so
    rather than by its card's root-relative name (CCA BUG-001 of run 20261107T140808Z). `stored_cards` are the
    card table's rows of this tenant that may need it, as `(card_id, card)`. A reader of a table with
    a primary key on card id can pass `stored_card_ids_are_unique` to discard unmatched rows as it
    reads them. `observations` are the tenant's, which only a tenant erase passes. The module docstring
    states the rule. Deterministic for a fixed `token`: maps are built in sorted order.
    """
    token = token or _token  # looked up per call, so a test can fix it
    redaction_id = "red_" + token()
    rule = _CardRule(
        erased=erased, everything=everything, erased_chunk=erased_chunk, kept_chunk=kept_chunk,
        name_gone=name_gone,
    )
    cards_now, names, table = rule.erased_cards(
        rows, stored_cards, stored_card_ids_are_unique=stored_card_ids_are_unique,
    )
    holders, erased_facts, values = _erased_values(rows, cards_now, everything=everything)
    ids = _IdMap.mint(
        tenant_id, token, erased_facts=erased_facts, cards_now=cards_now, holders=holders,
        windowed=_successor_events(tenant_id, rows, values) if erased_facts and not everything else frozenset(),
        bare_markers=everything,
    )
    events = ids.rewrites(rows, redaction_id)
    cards_out = tuple(
        CardRewrite(card_id, ids.card_map[card_id], redacted_card(card, ids.card_map[card_id], redaction_id))
        for card_id, card in sorted(table, key=lambda item: item[0])
        if card_id in ids.card_map and not is_redaction_marker(card)
    )
    replaced = {item.event_id for item in events if item.new_event_id != item.event_id}
    needles = sorted({*ids.fact_map, *ids.card_map, *replaced} | _name_needles(names) | _name_needles(sources))
    return RedactionPlan(
        redaction_id=redaction_id,
        events=tuple(events),
        cards=cards_out,
        facts=len(ids.fact_map),
        needles=tuple(needles),
        observations=measured_ids(observations, (fact.object for fact, _ in values.values())),
    )


@dataclass(frozen=True)
class _CardRule:
    """Which cards a redaction erases, and which of their names become receipt needles
    (`plan_redaction` states the predicates)."""

    erased: Callable[[str], bool] | None
    everything: bool
    erased_chunk: Callable[[str], bool] | None
    kept_chunk: Callable[[str], bool] | None
    name_gone: Callable[[str], bool] | None

    def erasable(self, card: Mapping[str, Any]) -> bool:
        if is_redaction_marker(card):
            return False
        if not self.everything and self.kept_chunk is not None and self.kept_chunk(str(card.get("chunk_id", ""))):
            return False
        return (
            self.everything
            or (self.erased is not None and self.erased(str(card.get("source", ""))))
            or (self.erased_chunk is not None and self.erased_chunk(str(card.get("chunk_id", ""))))
        )

    def name_erased(self, card: Mapping[str, Any]) -> bool:
        # A name is a receipt needle only when the name itself is erased: a card erased by its
        # chunk while another root still serves its name would otherwise delete the surviving
        # namesake's receipts (owner decision 2026-11-07, CCA BUG-002 of run 20261106T121445Z).
        name = str(card.get("source", ""))
        if self.everything or (self.erased is not None and self.erased(name)):
            return True
        by_chunk = self.erased_chunk is not None and self.erased_chunk(str(card.get("chunk_id", "")))
        return by_chunk and self.name_gone is not None and self.name_gone(name)

    def erased_cards(
        self,
        rows: Sequence[LedgerRow],
        stored_cards: Iterable[tuple[str, Mapping[str, Any]]],
        *,
        stored_card_ids_are_unique: bool,
    ) -> tuple[set[str], set[str], list[tuple[str, Mapping[str, Any]]]]:
        """The card ids erased now, their receipt needles, and the standalone rewrite candidates."""
        cards_now: set[str] = set()
        names: set[str] = set()
        for row in rows:
            for card in row.evidence_cards:
                if self.erasable(card):
                    cards_now.add(str(card["card_id"]))
                    if self.name_erased(card):
                        names.add(str(card.get("source", "")))
        normalized = ((str(card_id), stored) for card_id, stored in stored_cards)
        table = [] if stored_card_ids_are_unique else list(normalized)
        candidates = normalized if stored_card_ids_are_unique else table
        for card_id, stored in candidates:
            if self.erasable(stored):
                cards_now.add(card_id)
                if self.name_erased(stored):
                    names.add(str(stored.get("source", "")))
            if stored_card_ids_are_unique and card_id in cards_now:
                table.append((card_id, stored))
        return cards_now, names, table


def _erased_values(
    rows: Sequence[LedgerRow], cards_now: set[str], *, everything: bool,
) -> tuple[dict[str, list[LedgerRow]], list[str], dict[str, tuple[AtomicFact, str]]]:
    """The events holding each value, the values erased (every value with `everything`, else one
    with cards, each erased now or before), and each holding event's decoded fact and its id."""
    holders: dict[str, list[LedgerRow]] = {}
    values: dict[str, tuple[AtomicFact, str]] = {}
    for row in rows:
        held = _value(row) if row.event_type in FACT_VALUE_EVENT_TYPES else None
        if held is not None:
            values[row.event_id] = held
            holders.setdefault(held[1], []).append(row)
    erased_facts: list[str] = []
    for value, group in holders.items():
        cards = [card for row in group for card in row.evidence_cards]
        if everything or (
            bool(cards)
            and all(is_redaction_marker(card) or str(card.get("card_id")) in cards_now for card in cards)
        ):
            erased_facts.append(value)
    return holders, erased_facts, values


def _successor_events(
    tenant_id: str, rows: Sequence[LedgerRow], values: Mapping[str, tuple[AtomicFact, str]],
) -> frozenset[str]:
    """The events whose window a projection reads, or may come to read (`windowed_successors`), over
    the rows in ledger order, each decoded as the ledger's readers decode it, or taken from `values`
    (`_erased_values`). The cards, the writer's fields and the time are left empty: none decides which
    event is read as a successor, and an erase passes a row whose time does not decode
    (`recall.fact_ledger_records.sqlite_holds_queued`)."""
    events = []
    for row in rows:
        held = values.get(row.event_id)
        fact, fact_id, redaction_id = (*held, None) if held else _decode_fact(row.fact)
        events.append(FactEvent(
            event_id=row.event_id, event_type=row.event_type, tenant_id=tenant_id,
            generation_id=row.generation_id, fact=fact, fact_id=fact_id, evidence_cards=(),
            supersedes_fact_ids=tuple(row.supersedes_fact_ids), request_id=row.request_id, writer="",
            decision_code=row.decision_code, policy_version="", controller_version=0,
            created_at=_NO_TIME, redaction_id=redaction_id, redacted_window=_stored_marker_window(row.fact),
        ))
    return windowed_successors(events)


@dataclass(frozen=True)
class _IdMap:
    """The fresh ids one redaction gives each erased value, card and holding event."""

    tenant_id: str
    fact_map: dict[str, str]
    card_map: dict[str, str]
    event_map: dict[str, str]
    request_map: dict[str, str]
    holder_value: dict[str, str]
    #: The holding event each `superseded` event's request id names.
    superseded_by: dict[str, str]
    #: The holding events whose markers keep their fact's window: a forget's successors and their
    #: DUPLICATEs (owner decision 2026-12-18); none of a tenant erase's.
    windowed: frozenset[str]
    #: A tenant erase's: every marker an earlier forget left with a window is rewritten to the bare one.
    bare_markers: bool

    @classmethod
    def mint(
        cls, tenant_id: str, token: Callable[[], str], *, erased_facts: list[str], cards_now: set[str],
        holders: Mapping[str, list[LedgerRow]], windowed: frozenset[str], bare_markers: bool,
    ) -> _IdMap:
        """Ids drawn in a fixed order (values, cards, then each holding event by id), so a fixed
        `token` gives a fixed plan."""
        fact_map = {value: "fact_" + token() for value in sorted(erased_facts)}
        card_map = {card_id: "card_" + token() for card_id in sorted(cards_now)}
        holder_rows = sorted(
            (row for value in fact_map for row in holders[value]), key=lambda row: row.event_id
        )
        event_map: dict[str, str] = {}
        request_map: dict[str, str] = {}
        holder_value = {row.event_id: value for value in fact_map for row in holders[value]}
        for row in holder_rows:
            event_map[row.event_id] = "evt_" + token()
            request_map[row.event_id] = "redacted:" + token()
        superseded_by = {row.request_id + SUPERSESSION_REQUEST_SUFFIX: row.event_id for row in holder_rows}
        return cls(
            tenant_id, fact_map, card_map, event_map, request_map, holder_value, superseded_by, windowed, bare_markers,
        )

    def new_ids(self, event_id: str, event_type: str, request_id: str) -> tuple[str, str]:
        if event_type == "superseded":
            # An event written with the value has an id of its own: its request id names the holder.
            holder = (
                event_id.removesuffix(SUPERSESSION_EVENT_SUFFIX)
                if event_id.endswith(SUPERSESSION_EVENT_SUFFIX)
                else self.superseded_by.get(request_id, "")
            )
            if holder in self.event_map:
                # Minted as the ledger mints them, so the pair migration 0029 checks always holds.
                return supersession_ids(self.event_map[holder], self.request_map[holder])
        if event_id in self.event_map:
            return self.event_map[event_id], self.request_map[event_id]
        prefix = _NAMING_PREFIXES.get(event_type)
        if prefix is not None and request_id.startswith(prefix):
            named = request_id[len(prefix):]
            if named in self.event_map:
                new_request = prefix + self.event_map[named]
                return decision_event_id(self.tenant_id, new_request, event_type), new_request
        return event_id, request_id

    def new_cards(self, cards: Sequence[Mapping[str, Any]], redaction_id: str) -> list[dict[str, Any]]:
        return [
            redacted_card(card, self.card_map[str(card["card_id"])], redaction_id)
            if not is_redaction_marker(card) and str(card.get("card_id")) in self.card_map
            else dict(card)
            for card in cards
        ]

    def new_fact(self, event_id: str, fact: Mapping[str, Any] | None, redaction_id: str) -> dict[str, Any] | None:
        if event_id in self.holder_value:
            window = kept_window(fact or {}) if event_id in self.windowed else {}
            return redacted_fact(self.fact_map[self.holder_value[event_id]], redaction_id) | window
        if fact is not None and self.bare_markers and is_redaction_marker(fact) and kept_window(fact):
            # Its own fact id stays, so its events still pair; the redaction id is this erase's,
            # the only one the ledger's triggers admit on a marker it writes.
            return redacted_fact(str(fact["fact_id"]), redaction_id)
        return None if fact is None else dict(fact)

    def rewrites(self, rows: Sequence[LedgerRow], redaction_id: str) -> list[EventRewrite]:
        """The events whose ids, value, cards or superseded ids change, in ledger order."""
        events: list[EventRewrite] = []
        for row in rows:
            event_id, request_id = self.new_ids(row.event_id, row.event_type, row.request_id)
            fact = self.new_fact(row.event_id, row.fact, redaction_id)
            fact_id = (
                self.fact_map[self.holder_value[row.event_id]] if row.event_id in self.holder_value else row.fact_id
            )
            cards = self.new_cards(row.evidence_cards, redaction_id)
            supersedes = [self.fact_map.get(value, value) for value in row.supersedes_fact_ids]
            if (event_id, request_id, fact_id, fact, cards, supersedes) != (
                row.event_id, row.request_id, row.fact_id, row.fact, row.evidence_cards,
                row.supersedes_fact_ids,
            ):
                events.append(EventRewrite(
                    event_id=row.event_id, new_event_id=event_id, request_id=request_id,
                    fact_id=fact_id, fact=fact, evidence_cards=cards, supersedes_fact_ids=supersedes,
                ))
        return events


def conflict_keys(rows: Sequence[LedgerRow], plan: RedactionPlan) -> list[str]:
    """The conflict-key advisory locks of every event with a value that `plan` rewrites.

    Not only the values it erases: an assertion whose cards it rewrites while its value survives
    (another memo still supports it) is locked too, because forget's retraction (`retract_forgotten`,
    which holds the key's lock) copies an assertion's cards. Unlocked, a retraction read before this
    rewrite commits keeps the forgotten memo's raw card, value and all, where no redaction reaches it.
    """
    rewritten = {item.event_id for item in plan.events}
    keys = {
        fact_conflict_key(AtomicFact.from_payload(row.fact))
        for row in rows
        if row.event_id in rewritten and row.fact is not None and not is_redaction_marker(row.fact)
    }
    return sorted(keys)


class FactRedactor(Protocol):
    """The methods both backends' redactors declare. `fact_redactor_for` returns this type, so a
    class whose methods drift from it fails the type check at that function's returns; every
    forget calls the redactor through it. `recall provenance erase` builds the two classes
    directly, so its calls are checked against each class's own signatures."""

    def card_sources(self) -> set[str]: ...

    def card_references(self) -> set[tuple[str, str]]: ...

    def preview(self, *, everything: bool = True) -> RedactionReport: ...

    def redact(
        self,
        *,
        erased: Callable[[str], bool] | None = None,
        names: Collection[str] | None = None,
        everything: bool = False,
        reason: str = "forget",
        writer: str = REDACTION_WRITER,
        token: Callable[[], str] | None = None,
        erased_chunk: Callable[[str], bool] | None = None,
        chunk_ids: Collection[str] = (),
        kept_chunk: Callable[[str], bool] | None = None,
        name_gone: Callable[[str], bool] | None = None,
        sources: Collection[str] = (),
    ) -> RedactionReport: ...


# --------------------------------------------------------------------------------------- PostgreSQL

def _ledger_row_sql(mark: str) -> str:
    """The read `plan_redaction` takes its rows from, in the order it plans them; `mark` is the
    driver's placeholder. One text for both backends, so `_ledger_row` decodes the same columns."""
    return (
        "SELECT event_id, event_type, generation_id, fact_id, fact, evidence_cards, "
        f"supersedes_fact_ids, request_id, decision_code FROM {FACT_LEDGER_TABLE} WHERE tenant_id = {mark} "
        "ORDER BY created_at, event_id"
    )


_LEDGER_ROW_SQL = _ledger_row_sql("%s")


def _ledger_row(row: Sequence[Any], decode: Callable[[Any], Any]) -> LedgerRow:
    """A row of `_ledger_row_sql`; `decode` turns a JSON column into its value (PostgreSQL's driver
    has already done it, a lite file stores text)."""
    event_id, event_type, generation_id, fact_id, fact, cards, supersedes, request_id, code = row
    return LedgerRow(
        event_id=str(event_id), event_type=str(event_type), generation_id=str(generation_id),
        fact_id=None if fact_id is None else str(fact_id), fact=decode(fact),
        evidence_cards=list(decode(cards) or []), supersedes_fact_ids=[str(v) for v in decode(supersedes) or []],
        request_id=str(request_id), decision_code=str(code),
    )


def _pg_row(row: Sequence[Any]) -> LedgerRow:
    return _ledger_row(row, lambda value: value)


def _clear_delivery_errors(conn: Any, tenant_id: str, mark: str) -> None:
    """Clear the materializer error of each of the tenant's deliveries; `mark` is the driver's
    placeholder. An event in delivery gets a note, so that the error it may still raise is not recorded.

    PostgreSQL locks the waiting events too: until the erase commits, a delivery could still read the
    erased value, so no claim may start. The lock is a statement of its own because the update then
    reads a new snapshot, which holds a claim the lock waited for, and rewrites no waiting event
    without an error. SQLite's write transaction already excludes every claim."""
    if mark == "%s":
        conn.execute(
            f"SELECT count(*) FROM (SELECT 1 FROM {PostgresMaterializationOutbox.TABLE} "
            "WHERE tenant_id = %s AND status <> 'applied' FOR NO KEY UPDATE) AS locked",
            (tenant_id,),
        )
    conn.execute(
        f"UPDATE {PostgresMaterializationOutbox.TABLE} "
        f"SET last_error = CASE WHEN status = 'processing' THEN {mark} END "
        f"WHERE tenant_id = {mark} AND (last_error IS NOT NULL OR status = 'processing')",
        (PostgresMaterializationOutbox.ERASED_IN_DELIVERY, tenant_id),
    )


class PostgresFactRedactor:
    """Redaction on PostgreSQL, through migration 0029's protected function, which a tenant erase
    reaches through migration 0046's `recall_erase_tenant_facts`.

    The ledger and outbox are read, locked and rewritten on `ledger_dsn`, the controller role's
    (`RECALL_FACT_WRITE_DSN`), which `recall_forget`'s retraction already uses; the card table is
    read on `card_dsn`, the serving store's, since the controller role is granted no card reads.
    """

    def __init__(
        self, ledger_dsn: str, *, tenant_id: str, card_dsn: str | None = None,
        # A forget whose redaction times out has retracted the fact and erased no value.
        statement_timeout_ms: int = REBUILD_STATEMENT_TIMEOUT_MS,
    ) -> None:
        if not ledger_dsn or not tenant_id:
            raise ValueError("dsn and tenant_id must be non-empty")
        if statement_timeout_ms < 1:
            raise ValueError("statement_timeout_ms must be positive")
        self.dsn = ledger_dsn
        self.card_dsn = card_dsn or ledger_dsn
        self.tenant_id = tenant_id
        self.statement_timeout_ms = statement_timeout_ms

    def _connect(self, dsn: str) -> psycopg.Connection:
        return connect_tenant(dsn, self.tenant_id, self.statement_timeout_ms)

    def card_sources(self) -> set[str]:
        return {name for name, _ in self.card_references()}

    def card_references(self) -> set[tuple[str, str]]:
        """The memo names and chunk IDs of this tenant's unredacted standalone cards."""
        with self._connect(self.card_dsn) as conn:
            rows = conn.execute(
                f"SELECT DISTINCT card->>'source', card->>'chunk_id' FROM {EVIDENCE_CARD_TABLE} "
                "WHERE tenant_id = %s AND card->'redacted' IS DISTINCT FROM 'true'::jsonb",
                (self.tenant_id,),
            ).fetchall()
        return {(str(name), str(chunk_id or "")) for name, chunk_id in rows if name}

    def _stored_cards(
        self, names: Collection[str] | None, chunk_ids: Collection[str] = ()
    ) -> list[tuple[str, Mapping[str, Any]]]:
        sql = (
            f"SELECT card_id, card FROM {EVIDENCE_CARD_TABLE} "
            "WHERE tenant_id = %s AND card->'redacted' IS DISTINCT FROM 'true'::jsonb"
        )
        params: list[Any] = [self.tenant_id]
        if names is not None:
            sql += " AND (card->>'source' = ANY(%s) OR card->>'chunk_id' = ANY(%s))"
            params.extend([sorted(names), sorted(chunk_ids)])
        with self._connect(self.card_dsn) as conn:
            return [(str(card_id), card) for card_id, card in conn.execute(sql, params).fetchall()]

    def preview(self, *, everything: bool = True) -> RedactionReport:
        """What `redact(everything=...)` would rewrite, writing nothing (`recall provenance erase`).

        The preview leaves `receipts_deleted` at 0 because it skips receipt reads. Applying a
        tenant erase deletes every receipt of the tenant, even when the rewrite plan is empty.
        """
        stored = self._stored_cards(None)
        with self._connect(self.dsn) as conn:
            rows = [_pg_row(row) for row in conn.execute(_LEDGER_ROW_SQL, (self.tenant_id,)).fetchall()]
            observations = postgres_observation_rows(conn, self.tenant_id) if everything else ()
        return _preview(plan_redaction(
            self.tenant_id, rows, stored, erased=None, everything=everything, observations=observations,
        ))

    def redact(
        self,
        *,
        erased: Callable[[str], bool] | None = None,
        names: Collection[str] | None = None,
        everything: bool = False,
        reason: str = "forget",
        writer: str = REDACTION_WRITER,
        token: Callable[[], str] | None = None,
        erased_chunk: Callable[[str], bool] | None = None,
        chunk_ids: Collection[str] = (),
        kept_chunk: Callable[[str], bool] | None = None,
        name_gone: Callable[[str], bool] | None = None,
        sources: Collection[str] = (),
    ) -> RedactionReport:
        """Plan and apply one redaction in one transaction. `names` bounds the card-table read to
        the memos `erased` may answer for, and `chunk_ids` adds the cards citing a chunk
        `erased_chunk` may answer for, whatever name they carry (all of them with `everything`).
        A forget must pass `names`: without `everything`, None reads as no names, so only the
        cards `chunk_ids` matches are read, and a card citing an erased memo by name is neither
        planned nor redacted. `LiteFactRedactor.redact` ignores both and reads every card.
        `kept_chunk` exempts a card whose chunk is only pruned (`plan_redaction`)."""
        from psycopg.types.json import Jsonb

        _validate_redaction(reason, everything=everything)
        stored = self._stored_cards(None if everything else (names or ()), chunk_ids)
        with self._connect(self.dsn) as conn, conn.transaction():
            rows = [_pg_row(row) for row in conn.execute(_LEDGER_ROW_SQL, (self.tenant_id,)).fetchall()]
            # Only to learn which facts to lock: its ids are thrown away, so it draws none.
            first = plan_redaction(
                self.tenant_id, rows, stored, erased=erased, everything=everything, token=lambda: "0" * 32,
                erased_chunk=erased_chunk, kept_chunk=kept_chunk, name_gone=name_gone, sources=sources,
            )
            # A tenant erase goes on with an empty plan: the function deletes the receipts, and an
            # erase before 2026-12-15 left the delivery errors beside the markers.
            if first.empty and not everything and not first.needles:
                return RedactionReport()
            if everything or not first.empty:
                lock_fact_keys(conn, self.tenant_id, conflict_keys(rows, first))
                rows = [_pg_row(row) for row in conn.execute(_LEDGER_ROW_SQL, (self.tenant_id,)).fetchall()]
                plan = plan_redaction(
                    self.tenant_id, rows, stored, erased=erased, everything=everything, token=token,
                    erased_chunk=erased_chunk, kept_chunk=kept_chunk, name_gone=name_gone, sources=sources,
                    observations=postgres_observation_rows(conn, self.tenant_id) if everything else (),
                )
            else:
                plan = replace(first, redaction_id="red_" + (token or _token)())
            if plan.empty and not everything and not plan.needles:
                return RedactionReport()
            # The function checks that this plan is a redaction and nothing else, and rebuilds the
            # outbox snapshots from the rows it rewrites (migration 0029).
            events = Jsonb([item.payload() for item in plan.events])
            cards = Jsonb([item.payload() for item in plan.cards])
            if reason == "tenant_erase":
                row = conn.execute(
                    f"SELECT public.{TENANT_ERASE_FUNCTION}(%s::text, %s::text, %s::text, %s::integer, "
                    "%s::jsonb, %s::jsonb, %s::jsonb)",
                    (
                        self.tenant_id, plan.redaction_id, writer, plan.facts, events, cards,
                        Jsonb(list(plan.observations)),
                    ),
                ).fetchone()
            else:
                row = conn.execute(
                    f"SELECT public.{REDACTION_FUNCTION}(%s::text, %s::text, %s::text, %s::text, %s::integer, "
                    "%s::jsonb, %s::jsonb, %s::jsonb, %s::boolean)",
                    (
                        self.tenant_id, plan.redaction_id, reason, writer, plan.facts, events, cards,
                        Jsonb(list(plan.needles)), everything,
                    ),
                ).fetchone()
            counts = dict(row[0]) if row and isinstance(row[0], Mapping) else {}
            if plan.empty and not everything:
                return RedactionReport(receipts_deleted=int(counts.get("receipts_deleted", 0)))
            if everything and plan.empty:
                _rebuild_pg_current_facts(conn, self.tenant_id, check_freshness=True)
            else:
                _rebuild_pg_current_facts(conn, self.tenant_id)
            # Migration 0029's function does not touch them. Last: it locks every delivery until the commit.
            _clear_delivery_errors(conn, self.tenant_id, "%s")
        return RedactionReport(
            facts_redacted=plan.facts,
            events_rewritten=int(counts.get("events_rewritten", len(plan.events))),
            cards_redacted=int(counts.get("cards_redacted", len(plan.cards))),
            receipts_deleted=int(counts.get("receipts_deleted", 0)),
            observations_redacted=len(plan.observations),
            redaction_id=plan.redaction_id,
        )


def _rebuild_pg_current_facts(
    conn: psycopg.Connection, tenant_id: str, *, check_freshness: bool = False,
) -> None:
    """Rebuild the tenant's current-facts tables inside the redaction's transaction.

    A database migrated before 0030 has none, so there is nothing naming an old id; any other
    failure (a role not granted the tables) fails the redaction, which `recall_forget` reports and
    a re-run completes, rather than leave the old ids behind.
    """
    import psycopg

    try:
        with conn.transaction():  # a savepoint: a missing table must not abort the redaction
            rebuild_tables(PostgresTables(conn, tenant_id), check_freshness=check_freshness)
    except psycopg.errors.UndefinedTable:
        _log.info("no current-facts tables to rebuild for tenant %r (migration 0030 not applied)", tenant_id)


# --------------------------------------------------------------------------------------- lite file

#: The lite file's redaction record, PostgreSQL's `recall_fact_redactions` (migration 0029).
SQLITE_FACT_REDACTIONS_DDL = f"""
CREATE TABLE IF NOT EXISTS {FACT_REDACTIONS_TABLE} (
    redaction_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    reason TEXT NOT NULL CHECK (reason IN ({', '.join(f"'{reason}'" for reason in sorted(REASONS))})),
    writer TEXT NOT NULL,
    facts_redacted INTEGER NOT NULL,
    events_rewritten INTEGER NOT NULL,
    cards_redacted INTEGER NOT NULL,
    receipts_deleted INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS {FACT_REDACTIONS_TABLE}_no_update BEFORE UPDATE ON {FACT_REDACTIONS_TABLE}
BEGIN SELECT RAISE(ABORT, 'recall fact redactions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS {FACT_REDACTIONS_TABLE}_no_delete BEFORE DELETE ON {FACT_REDACTIONS_TABLE}
BEGIN SELECT RAISE(ABORT, 'recall fact redactions are append-only'); END;
"""
#: Run by each insert, as the ledger's is (`recall.fact_ledger_local.SQLITE_FACT_LEDGER_NO_REPLACE_DDL`).
SQLITE_FACT_REDACTIONS_NO_REPLACE_DDL = f"""
CREATE TRIGGER IF NOT EXISTS {FACT_REDACTIONS_TABLE}_no_replace BEFORE INSERT ON {FACT_REDACTIONS_TABLE}
WHEN EXISTS (SELECT 1 FROM {FACT_REDACTIONS_TABLE} WHERE redaction_id = NEW.redaction_id)
    OR (NEW.rowid <> -1 AND EXISTS (SELECT 1 FROM {FACT_REDACTIONS_TABLE} WHERE rowid = NEW.rowid))
BEGIN SELECT RAISE(ABORT, 'recall fact redactions are append-only'); END;
"""


def _lite_row(row: Sequence[Any]) -> LedgerRow:
    return _ledger_row(row, lambda value: json.loads(value) if value else None)


def _lite_ledger_rows(
    read: Callable[[str, tuple[str]], Iterable[Sequence[Any]]], tenant_id: str,
) -> list[LedgerRow]:
    return [_lite_row(row) for row in read(_ledger_row_sql("?"), (tenant_id,))]


def _lite_stored_cards(
    read: Callable[[str, tuple[str]], Iterable[Sequence[Any]]], tenant_id: str,
) -> Iterator[tuple[str, Mapping[str, Any]]]:
    for card_id, card in read(
        f"SELECT card_id, card FROM {EVIDENCE_CARD_TABLE} WHERE tenant_id = ?", (tenant_id,)
    ):
        yield str(card_id), json.loads(card)


def _lite_plan_inputs(
    read: Callable[[str, tuple[str]], Iterable[Sequence[Any]]],
    tenant_id: str,
    *,
    has_cards: bool = True,
) -> tuple[list[LedgerRow], list[tuple[str, Mapping[str, Any]]]]:
    rows = _lite_ledger_rows(read, tenant_id)
    cards = list(_lite_stored_cards(read, tenant_id)) if has_cards else []
    return rows, cards


def preview_lite_redaction(
    conn: sqlite3.Connection, tenant_id: str, tables: Collection[str],
) -> RedactionReport:
    """Preview a full tenant erase from the caller's Lite read snapshot."""
    if FACT_LEDGER_TABLE not in tables:
        return RedactionReport()
    rows, cards = _lite_plan_inputs(conn.execute, tenant_id, has_cards=EVIDENCE_CARD_TABLE in tables)
    observations = sqlite_observation_rows(conn.execute, tenant_id) if OBSERVATION_TABLE in tables else ()
    return _preview(plan_redaction(
        tenant_id, rows, cards, erased=None, everything=True, observations=observations,
    ))


class LiteFactRedactor:
    """Redaction on a lite file, under its write lane and its triggers' redaction session.

    The caller wraps it in `LiteStore.erasing()` (as `recall_forget` does), which zeroes the bytes
    the rewrite frees and checkpoints the write-ahead log, so the old values leave the file too.
    """

    def __init__(self, store: LiteStore) -> None:
        from recall.lite.facts import ensure_fact_tables

        self._store = store
        self.tenant_id = str(store.tenant)
        ensure_fact_tables(store)

    def card_sources(self) -> set[str]:
        return {name for name, _ in self.card_references()}

    def card_references(self) -> set[tuple[str, str]]:
        rows = self._store._metadata_values(
            "SELECT DISTINCT json_extract(card, '$.source'), json_extract(card, '$.chunk_id') "
            f"FROM {EVIDENCE_CARD_TABLE} "
            "WHERE tenant_id = ? AND json_type(card, '$.redacted') IS NOT 'true'",
            (self.tenant_id,),
        )
        return {(str(name), str(chunk_id or "")) for name, chunk_id in rows if name}

    def preview(self, *, everything: bool = True) -> RedactionReport:
        """What `redact(everything=...)` would rewrite, writing nothing.

        The preview leaves `receipts_deleted` at 0 because it skips receipt reads. Applying a
        tenant erase deletes every receipt of the tenant, even when the rewrite plan is empty.
        """
        rows, cards = _lite_plan_inputs(self._store._metadata_values, self.tenant_id)
        return _preview(plan_redaction(
            self.tenant_id, rows, cards, erased=None, everything=everything,
            observations=self._observations() if everything else (),
        ))

    def _observations(self) -> tuple[Observation, ...]:
        if not self._has_table(OBSERVATION_TABLE):
            return ()
        return sqlite_observation_rows(self._store._metadata_values, self.tenant_id)

    def _has_table(self, name: str) -> bool:
        return bool(self._store._metadata_values(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
        ))

    def _had_redaction(self, conn: sqlite3.Connection) -> bool:
        return conn.execute(
            f"SELECT 1 FROM {FACT_REDACTIONS_TABLE} WHERE tenant_id = ? LIMIT 1", (self.tenant_id,)
        ).fetchone() is not None

    def _delete_receipts(self, conn: sqlite3.Connection, plan: RedactionPlan, *, everything: bool) -> int:
        """Delete the tenant's receipts, all of them or those naming what `plan` erases; count them."""
        if not self._has_table(RECEIPTS_TABLE):
            return 0
        if everything:
            return conn.execute(
                f"DELETE FROM {RECEIPTS_TABLE} WHERE tenant_id = ?", (self.tenant_id,)
            ).rowcount
        if not plan.needles:
            return 0
        names = {json.loads(needle) for needle in plan.needles if needle.startswith('"')}
        identifiers = [needle for needle in plan.needles if needle and not needle.startswith('"')]
        receipts = conn.execute(
            f"SELECT rowid, result, json_valid(result) FROM {RECEIPTS_TABLE} WHERE tenant_id = ?",
            (self.tenant_id,),
        )
        matching = [
            row_id for row_id, result, valid_json in receipts
            if any(identifier in result for identifier in identifiers)
            or (names and "\x00" not in result and _receipt_has_name(result, names, valid_json=bool(valid_json)))
        ]
        return conn.execute(
            f"DELETE FROM {RECEIPTS_TABLE} WHERE tenant_id = ? AND rowid IN (SELECT value FROM json_each(?))",
            (self.tenant_id, json.dumps(matching)),
        ).rowcount

    def _drop_erased_deliveries(
        self, conn: sqlite3.Connection, known: Collection[str] | None, *, clear_errors: bool,
    ) -> int:
        """Delete the tenant's queued events that the ledger, as it is now, does not hold as queued; count them.

        An id outside `known`, the ledger's ids before the rewrite, is another ledger's event and
        stays; None spares no id. An id that is not a text is no ledger's, and is deleted. Runs inside
        the redaction session, which the outbox's trigger asks for. With `clear_errors`, or when
        an event is deleted, the delivery errors of the events that stay are cleared too."""
        outbox = PostgresMaterializationOutbox.TABLE
        if not self._has_table(outbox):
            return 0
        dropped = 0
        for statement in SQLITE_OUTBOX_TRIGGERS:
            conn.execute(statement)
        queued = conn.execute(
            f"SELECT rowid, CAST(event_id AS BLOB), CAST(event AS BLOB) FROM {outbox} WHERE tenant_id = ?",
            (self.tenant_id,),
        ).fetchall()
        for rowid, raw_id, payload in queued:
            try:
                event_id = str(raw_id, "utf-8")
            except (TypeError, UnicodeDecodeError):  # TypeError: a NULL id, which the column admits
                stays = False
            else:
                stays = (known is not None and event_id not in known) or sqlite_holds_queued(
                    conn, self.tenant_id, event_id, payload
                )
            if not stays:
                dropped += conn.execute(f"DELETE FROM {outbox} WHERE rowid = ?", (rowid,)).rowcount
        if clear_errors or dropped:
            _clear_delivery_errors(conn, self.tenant_id, "?")
        return dropped

    def redact(
        self,
        *,
        erased: Callable[[str], bool] | None = None,
        names: Collection[str] | None = None,
        everything: bool = False,
        reason: str = "forget",
        writer: str = REDACTION_WRITER,
        token: Callable[[], str] | None = None,
        erased_chunk: Callable[[str], bool] | None = None,
        chunk_ids: Collection[str] = (),
        kept_chunk: Callable[[str], bool] | None = None,
        name_gone: Callable[[str], bool] | None = None,
        sources: Collection[str] = (),
    ) -> RedactionReport:
        """`PostgresFactRedactor.redact` on the file, in one write transaction, except that
        `names` and `chunk_ids` are ignored. The card table is streamed, so a card citing a memo
        `erased` answers for is redacted whether or not its name was passed."""
        del names, chunk_ids
        _validate_redaction(reason, everything=everything)
        conn = self._store._conn
        with self._store._write():
            rows = _lite_ledger_rows(conn.execute, self.tenant_id)
            cards = _lite_stored_cards(conn.execute, self.tenant_id)
            plan = plan_redaction(
                self.tenant_id, rows, cards, erased=erased, everything=everything, token=token,
                erased_chunk=erased_chunk, kept_chunk=kept_chunk, name_gone=name_gone, sources=sources,
                stored_card_ids_are_unique=True,
                observations=self._observations() if everything else (),
            )
            # After a redaction an event of another ledger looks like one an earlier erase left queued.
            known = None if everything or self._had_redaction(conn) else {row.event_id for row in rows}
            if plan.empty and known is not None:
                receipts = self._delete_receipts(conn, plan, everything=False) if plan.needles else 0
                return RedactionReport(receipts_deleted=receipts)
            conn.execute(f"INSERT INTO {REDACTION_SESSION_TABLE} (redaction_id) VALUES (?)", (plan.redaction_id,))
            if plan.empty:  # an erase by 0.18.0 or earlier left the queued events
                dropped = self._drop_erased_deliveries(conn, known, clear_errors=everything)
                conn.execute(f"DELETE FROM {REDACTION_SESSION_TABLE}")
                receipts = self._delete_receipts(conn, plan, everything=everything)
                return RedactionReport(deliveries_dropped=dropped, receipts_deleted=receipts)
            for item in plan.events:
                changed = conn.execute(
                    f"UPDATE {FACT_LEDGER_TABLE} SET event_id = ?, request_id = ?, fact_id = ?, fact = ?, "
                    "evidence_cards = ?, supersedes_fact_ids = ? WHERE tenant_id = ? AND event_id = ?",
                    (
                        item.new_event_id, item.request_id, item.fact_id,
                        None if item.fact is None else _json(item.fact), _json(item.evidence_cards),
                        _json(item.supersedes_fact_ids), self.tenant_id, item.event_id,
                    ),
                ).rowcount
                if changed != 1:
                    raise RuntimeError(f"fact redaction target event {item.event_id} is not in this tenant")
            for card in plan.cards:
                changed = conn.execute(
                    f"UPDATE {EVIDENCE_CARD_TABLE} SET card_id = ?, chunk_id = 'redacted', "
                    "source_digest = 'redacted', card = ? WHERE tenant_id = ? AND card_id = ?",
                    (card.new_card_id, _json(card.card), self.tenant_id, card.card_id),
                ).rowcount
                if changed != 1:
                    raise RuntimeError(f"fact redaction target card {card.card_id} is not in this tenant")
            if plan.observations:
                erase_sqlite_observations(conn, plan.observations, plan.redaction_id)
            receipts = self._delete_receipts(conn, plan, everything=everything)
            conn.execute(SQLITE_FACT_REDACTIONS_NO_REPLACE_DDL)
            conn.execute(
                f"INSERT INTO {FACT_REDACTIONS_TABLE} (redaction_id, tenant_id, reason, writer, "
                "facts_redacted, events_rewritten, cards_redacted, receipts_deleted, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    plan.redaction_id, self.tenant_id, reason, writer, plan.facts, len(plan.events),
                    len(plan.cards), receipts, datetime.now(UTC).isoformat(timespec="microseconds"),
                ),
            )
            dropped = self._drop_erased_deliveries(conn, known, clear_errors=True)
            conn.execute(f"DELETE FROM {REDACTION_SESSION_TABLE}")
            # `ensure_fact_tables` (in __init__) made the file's current-facts tables.
            rebuild_tables(SQLiteTables(conn, self.tenant_id))
        return RedactionReport(
            facts_redacted=plan.facts, events_rewritten=len(plan.events),
            cards_redacted=len(plan.cards), receipts_deleted=receipts,
            observations_redacted=len(plan.observations),
            deliveries_dropped=dropped, redaction_id=plan.redaction_id,
        )


def _preview(plan: RedactionPlan) -> RedactionReport:
    return RedactionReport(
        facts_redacted=plan.facts, events_rewritten=len(plan.events), cards_redacted=len(plan.cards),
        observations_redacted=len(plan.observations),
    )


def fact_redactor_for(store: object, env: Mapping[str, str] | None = None) -> FactRedactor | None:
    """The redactor for `store`'s fact ledger (`recall.fact_retraction.fact_ledger_for`'s), or None
    for a store that has no ledger."""
    from recall.fact_retraction import fact_write_targets
    from recall.lite import LiteStore
    from recall.store import PgVectorStore

    if isinstance(store, LiteStore):
        return LiteFactRedactor(store)
    if isinstance(store, PgVectorStore):
        ledger_dsn, card_dsn = fact_write_targets(store.dsn, env, operation="redaction")
        return PostgresFactRedactor(ledger_dsn, tenant_id=store.tenant, card_dsn=card_dsn)
    return None


__all__ = [
    "FACT_REDACTIONS_TABLE",
    "FactRedactor",
    "LedgerRow",
    "LiteFactRedactor",
    "PostgresFactRedactor",
    "REDACTION_FUNCTION",
    "RedactionPlan",
    "RedactionReport",
    "SQLITE_FACT_REDACTIONS_DDL",
    "fact_redactor_for",
    "plan_redaction",
    "preview_lite_redaction",
]
