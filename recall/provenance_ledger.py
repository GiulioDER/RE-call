"""The ledger side of the provenance controller: the evidence-card store, an application's
request and its one-use permit, the fact-ledger protocols, and the materialization outbox with
its recovery pass.

Moved verbatim out of `recall.provenance_controller`, which re-exports every moved name;
`ApplicationLockLedger` and `application_lock_for` were added here. This module does not import the
controller.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Protocol, cast

from recall.fact_events import FactEvent, _as_utc, canonical_json, fact_identity
from recall.jsonb_values import json_storage_value, storage_json
from recall.types import AtomicFact, EvidenceCard

CONTROLLER_SCHEMA_VERSION = 1
CONTROLLER_POLICY_VERSION = "provenance-controller-v1"
_PERMIT_SENTINEL = object()
MAX_PROVENANCE_CARD_IDS = 64
MAX_PROVENANCE_IDENTIFIER_CHARS = 256
MAX_PROVENANCE_REQUEST_BYTES = 64 * 1024
#: The most outbox events one `MaterializationRecovery` pass claims.
MAX_OUTBOX_CLAIM_LIMIT = 1000


def check_claim_limit(limit: object) -> None:
    """Refuse a claim size outside 1 to `MAX_OUTBOX_CLAIM_LIMIT`, and a bool, which is an int and reads as 1."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_OUTBOX_CLAIM_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_OUTBOX_CLAIM_LIMIT}")


#: The longest delivery error an outbox row keeps.
MAX_OUTBOX_ERROR_CHARS = 2000


#: Given memo names (an evidence card's `source`), the ones the store serves now.
ServedSources = Callable[[frozenset[str]], Collection[str]]


class EvidenceCardResolver(Protocol):
    def resolve(self, card_id: str) -> EvidenceCard | None: ...


class EvidenceCardStore:
    """Small server-owned immutable card registry.

    The model receives only identifiers. Cards are inserted by the RE-call evidence path and are
    never accepted from an application request. Production deployments may replace this registry
    with a durable projection, but the controller contract remains the same.
    """

    def __init__(self) -> None:
        self._cards: dict[str, EvidenceCard] = {}
        self._lock = threading.RLock()

    def put(self, cards: Iterable[EvidenceCard]) -> None:
        with self._lock:
            updates: dict[str, EvidenceCard] = {}
            for card in cards:
                encoded = storage_json(card.to_payload())
                existing = updates.get(card.card_id, self._cards.get(card.card_id))
                if existing is not None:
                    if storage_json(existing.to_payload()) != encoded:
                        raise ValueError(f"evidence card identity collision for {card.card_id}")
                    continue
                fact_payloads = json.loads(encoded).get("structured_facts", ())
                # Keep the original datetimes so their ISO spelling is preserved.
                updates[card.card_id] = replace(
                    card,
                    structured_facts=tuple(
                        replace(fact, object=payload["object"], context=payload["context"])
                        for fact, payload in zip(card.structured_facts, fact_payloads, strict=True)
                    ),
                )
            self._cards.update(updates)

    def resolve(self, card_id: str) -> EvidenceCard | None:
        with self._lock:
            return self._cards.get(card_id)


@dataclass(frozen=True)
class FactApplicationRequest:
    claim: AtomicFact
    evidence_card_ids: tuple[str, ...]
    request_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must not be empty")
        if len(self.request_id) > MAX_PROVENANCE_IDENTIFIER_CHARS:
            raise ValueError("request_id is too long")
        if not self.evidence_card_ids or len(self.evidence_card_ids) > MAX_PROVENANCE_CARD_IDS:
            raise ValueError("evidence card count is outside the supported bound")
        if any(
            not isinstance(item, str)
            or not item.strip()
            or len(item) > MAX_PROVENANCE_IDENTIFIER_CHARS
            for item in self.evidence_card_ids
        ):
            raise ValueError(
                "evidence card ids must be non-empty strings of at most "
                f"{MAX_PROVENANCE_IDENTIFIER_CHARS} characters"
            )
        if len(set(self.evidence_card_ids)) != len(self.evidence_card_ids):
            raise ValueError("evidence card ids must be unique")
        encoded = canonical_json(json_storage_value(self.claim.to_payload())).encode("utf-8")
        if len(encoded) > MAX_PROVENANCE_REQUEST_BYTES:
            raise ValueError("structured fact payload is too large")


@dataclass(frozen=True)
class LedgerApplyResult:
    event: FactEvent
    duplicate: bool = False


class FactApplicationPermit:
    """Single-use capability minted only after controller validation.

    A guard against accidental direct appends by in-process code, not a security boundary: the
    sentinel it carries is a module global, so code that imports this module can mint one. The
    boundary against such code is the controller's database role and the protected append
    functions (docs/PROVENANCE_CONTROLLER.md).
    """

    def __init__(
        self,
        *,
        tenant_id: str,
        generation_id: str,
        request_id: str,
        fact_id: str,
        card_ids: tuple[str, ...],
        _token: object,
    ) -> None:
        self.tenant_id = tenant_id
        self.generation_id = generation_id
        self.request_id = request_id
        self.fact_id = fact_id
        self.card_ids = card_ids
        self._token = _token
        self._used = False


def _consume_permit(
    permit: FactApplicationPermit | None,
    *,
    tenant_id: str,
    generation_id: str,
    request_id: str,
    fact: AtomicFact,
    cards: tuple[EvidenceCard, ...],
) -> None:
    if (
        permit is None
        or permit._token is not _PERMIT_SENTINEL
        or permit._used
        or permit.tenant_id != tenant_id
        or permit.generation_id != generation_id
        or permit.request_id != request_id
        or permit.fact_id != fact_identity(fact)
        or permit.card_ids != tuple(card.card_id for card in cards)
    ):
        raise PermissionError("ledger assertion requires an unused controller permit")
    permit._used = True


def replays_request(prior: FactEvent, fact: AtomicFact, cards: Sequence[EvidenceCard]) -> bool:
    """Whether applying `fact` on `cards` under `prior`'s request id is that request sent again.

    A request id names one application: one fact on one set of cards. Sent again it is answered
    with the event it recorded (a DUPLICATE). Every ledger answered so whatever the request held,
    so a reused id with another fact returned allowed DUPLICATE with the old event, recorded
    nothing, and named the new fact in the decision (2026-10-21 supersession audit, P1 #7). Every
    ledger refuses that instead (`DecisionCode.REQUEST_ID_REUSED`). Only an assertion replays:
    an id the ledger minted for a `superseded` or `retracted` event is never a client's request.
    """
    return (
        prior.event_type == "asserted"
        and prior.fact_id == fact_identity(fact)
        and {card.card_id for card in prior.evidence_cards} == {card.card_id for card in cards}
    )


class FactLedger(Protocol):
    """An append-only fact ledger, as `ProvenanceController` relies on one.

    - `apply_assertion` consumes the permit (`_consume_permit`) inside its write, and refuses by
      raising ``ValueError(str(DecisionCode))``; the controller reads the code from the message.
    - A request id it already holds is answered with that event (`LedgerApplyResult(prior,
      duplicate=True)`) when `replays_request` holds, else refused REQUEST_ID_REUSED.
    - `record_decision` under a request id it already holds returns that event and writes
      nothing, which is why a REQUEST_ID_REUSED refusal is never recorded.
    - `stated` appends a disagreement with a current fact rather than refusing it; `served`
      names the memos served now, for the absent set of the conflict and duplicate rules.
    - Ids of the forms `reserved_request_id` names are the ledger's own.
    """

    @property
    def events(self) -> tuple[FactEvent, ...]: ...

    def current(
        self, *, tenant_id: str, now: datetime, served: ServedSources | None = None
    ) -> tuple[FactEvent, ...]: ...

    def request_event(self, *, tenant_id: str, request_id: str) -> FactEvent | None: ...

    def apply_assertion(
        self,
        *,
        tenant_id: str,
        generation_id: str,
        fact: AtomicFact,
        cards: tuple[EvidenceCard, ...],
        request_id: str,
        writer: str,
        permit: FactApplicationPermit | None = None,
        supersedes_fact_ids: tuple[str, ...] = (),
        policy_version: str = CONTROLLER_POLICY_VERSION,
        controller_version: int = CONTROLLER_SCHEMA_VERSION,
        now: datetime | None = None,
        served: ServedSources | None = None,
        stated: bool = False,
        refuted: frozenset[str] = frozenset(),
    ) -> LedgerApplyResult: ...

    def record_decision(
        self,
        *,
        tenant_id: str,
        generation_id: str,
        request_id: str,
        writer: str,
        decision_code: str,
        fact: AtomicFact | None,
        cards: tuple[EvidenceCard, ...] = (),
        now: datetime | None = None,
    ) -> FactEvent: ...


class ConflictHistoryLedger(Protocol):
    """A ledger that answers one conflict key's history (`recall.fact_current`); the controller
    reads it when present (`ProvenanceController._in_force`), else every event."""

    def conflict_history(self, *, tenant_id: str, fact: AtomicFact) -> Sequence[FactEvent]: ...


class ErasureLockLedger(Protocol):
    """A ledger that orders applications against erasures (`PostgresFactLedger.erasure_lock`).

    `apply_fact` holds it shared for each of its passes (the fresh search between them runs
    without it), the stated reconcile holds it shared for each chunk of its statements
    (`recall.stated_facts._STATED_LOCK_CHUNK`), from that chunk's served-memo check to its last
    write, so a forget can run between two chunks, and a forget or withdraw holds it exclusively. `apply_stated` takes none: its caller holds it, and a nested
    PostgreSQL shared hold would queue behind a waiting forget and deadlock (DOC-005)."""

    def erasure_lock(self, *, shared: bool) -> AbstractContextManager[Any]: ...


class ApplicationLockLedger(Protocol):
    """A ledger whose applications wait for a rebuild before they take its erasure lock."""

    def application_lock(self) -> AbstractContextManager[Any]: ...


def erasure_lock_for(ledger: object, *, shared: bool) -> AbstractContextManager[Any]:
    """`ledger`'s erasure lock (`ErasureLockLedger`), or nothing for a ledger without one.

    A forget, a withdrawal, a generation gc and an index prune take it here; an application asks
    `application_lock_for` (CODE-002).
    """
    if callable(getattr(ledger, "erasure_lock", None)):
        return cast(ErasureLockLedger, ledger).erasure_lock(shared=shared)
    return nullcontext()


def application_lock_for(ledger: object) -> AbstractContextManager[Any]:
    """The shared erasure lock of `apply_fact` and the stated reconcile: `ledger`'s
    `application_lock` when it has one (`ApplicationLockLedger`), else `erasure_lock_for`."""
    if callable(getattr(ledger, "application_lock", None)):
        return cast(ApplicationLockLedger, ledger).application_lock()
    return erasure_lock_for(ledger, shared=True)


class OutboxAssertionLedger(Protocol):
    """A ledger that appends an assertion and enqueues it for delivery in one transaction; used
    when present and the controller has an outbox, else the two happen in turn."""

    def apply_assertion_with_outbox(
        self, *, materialization_outbox: FactMaterializationOutbox, **kwargs: Any
    ) -> LedgerApplyResult: ...


class FactMaterializer(Protocol):
    """Synchronous downstream writer for an already authorized ledger event.

    Implementations must be idempotent by ``event.event_id``. The controller may invoke the
    same event again after a materialization failure so recovery never needs a second fact claim.
    One may name the event types it takes in a ``materializes`` attribute (`reconcile` reads it);
    without one it takes ``asserted`` events only.
    """

    def materialize(self, event: FactEvent) -> None: ...


#: The event types `MaterializationRecovery.reconcile` enqueues for a materializer that names none.
DEFAULT_MATERIALIZED_TYPES = frozenset({"asserted"})


class FactMaterializationOutbox(Protocol):
    """Durable delivery state for an already appended fact event.

    The event snapshot is enqueued before a downstream materializer is called.  Claiming uses a
    short lease, so a process that dies after claiming can be recovered without creating a second
    fact event.  Implementations must scope every operation to the configured tenant.
    """

    def enqueue(self, event: FactEvent) -> None:
        """Record `event` for delivery, idempotently by `event_id`.

        An event already enqueued keeps its row and status (`reconcile` and every replay enqueue
        again); a different payload under the same id raises.
        """
        ...

    def status(self, event_id: str) -> str | None: ...

    def claim(
        self,
        *,
        tenant_id: str,
        event_id: str | None = None,
        limit: int = 100,
        now: datetime | None = None,
    ) -> tuple[FactEvent, ...]: ...

    def leased_event(self, event_id: str, lease_token: str) -> FactEvent | None:
        """The event as stored now, carrying `lease_token`, or None when that token holds no lease on it.

        A claim returns a copy, and an erase may rewrite or delete the row afterwards. So `claim` must
        give every event a `lease_token` of its own."""
        ...

    def mark_applied(self, *, tenant_id: str, event_id: str, lease_token: str | None = None) -> None: ...

    def mark_failed(self, *, tenant_id: str, event_id: str, error: str, lease_token: str | None = None) -> None: ...


class MaterializationRecovery:
    """Replay pending materialization work without re-evaluating or re-asserting facts."""

    def __init__(
        self,
        *,
        tenant_id: str,
        outbox: FactMaterializationOutbox,
        materializer: FactMaterializer,
    ) -> None:
        if not callable(getattr(outbox, "leased_event", None)):
            raise TypeError("outbox must implement leased_event")
        self.tenant_id = tenant_id
        self.outbox = outbox
        self.materializer = materializer

    def run_once(self, *, limit: int = 100, now: datetime | None = None) -> int:
        """Deliver at most ``limit`` events and return the number marked applied."""
        check_claim_limit(limit)
        delivered = 0
        for claimed in self.outbox.claim(tenant_id=self.tenant_id, limit=limit, now=now):
            if claimed.lease_token is None:
                raise ValueError("outbox claimed an event without a lease token")
            # Not the claimed copy: it still holds what an erase since the claim took from the row.
            event = self.outbox.leased_event(claimed.event_id, claimed.lease_token)
            if event is None:
                continue
            try:
                try:
                    self.materializer.materialize(event)
                except Exception as exc:  # BROAD-CATCH: error-translation
                    self.outbox.mark_failed(
                        tenant_id=self.tenant_id,
                        event_id=event.event_id,
                        error=f"{type(exc).__name__}: {exc}"[:MAX_OUTBOX_ERROR_CHARS],
                        lease_token=event.lease_token,
                    )
                    continue
                self.outbox.mark_applied(
                    tenant_id=self.tenant_id,
                    event_id=event.event_id,
                    lease_token=event.lease_token,
                )
                delivered += 1
            except ValueError:
                # An erase during the delivery took this event away; the rest of the batch still goes out.
                if self.outbox.status(event.event_id) is not None:
                    raise
        return delivered

    def reconcile(
        self,
        events: Iterable[FactEvent],
        *,
        limit: int = 100,
        now: datetime | None = None,
    ) -> int:
        """Rebuild missing outbox rows from immutable ledger events, then deliver them.

        This is the recovery path for a crash after the ledger transaction committed but before
        the outbox transaction completed. It never calls the controller and never appends a new
        fact event. Event order is canonicalized so two recovery workers converge on the same
        enqueue order; the outbox claim lease still serializes actual delivery.
        """
        check_claim_limit(limit)
        wanted = getattr(self.materializer, "materializes", DEFAULT_MATERIALIZED_TYPES)
        ordered = sorted(events, key=lambda event: (_as_utc(event.created_at), event.event_id))
        for event in ordered:
            if event.tenant_id != self.tenant_id:
                raise ValueError("ledger event tenant mismatch")
            if event.event_type in wanted:
                self.outbox.enqueue(event)
        return self.run_once(limit=limit, now=now)
