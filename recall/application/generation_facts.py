"""Fact reconciliation after PostgreSQL generation lifecycle changes."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import datetime
from typing import TYPE_CHECKING

import psycopg

from recall.fact_lock import fact_erasure_lock
from recall.fact_pg import wait_for_xact_lock
from recall.generation_lifecycle import DEFAULT_RETAIN_PREVIOUS, DEFAULT_RETENTION_DAYS
from recall.generation_repository import GenerationRepository
from recall.generation_source_build import lock_generation_publication
from recall.generation_types import InvalidGenerationTransition
from recall.observability import get_logger
from recall.types import EvidenceCard

if TYPE_CHECKING:
    from recall.fact_ledger import PostgresFactLedger
    from recall.fact_projection import RetractionPlan


_log = get_logger("generations")


class GenerationFactReconciliation(GenerationRepository):
    """Reconcile the fact ledger after the generation transaction commits."""

    _fact_write_env: Mapping[str, str] | None
    last_gc_facts_retracted: int

    def gc(
        self,
        *,
        now: datetime | None = None,
        retention_days: int = DEFAULT_RETENTION_DAYS,
        retain_previous: int = DEFAULT_RETAIN_PREVIOUS,
    ) -> tuple[str, ...]:
        """Collect old generations and reconcile their facts after commit."""
        delete = self._collect_generations(
            now=now, retention_days=retention_days, retain_previous=retain_previous,
        )
        # After the commit: the deletion is what makes a memo unrecoverable, and the retraction is
        # best effort. Every gc runs it, deleting or not, so one that failed is completed by the
        # next (it reads the collected generations from the audit trail, not from this call).
        try:
            self.last_gc_facts_retracted = self.retract_collected_facts()
        except Exception:  # BROAD-CATCH: error-translation  # counted, retried by the next gc
            _log.exception("retracting the facts of collected generations failed for %r", self.tenant_id)
            self.last_gc_facts_retracted = -1
        return delete

    def _wait_for_erasures(self, conn: psycopg.Connection) -> None:
        """Hold the tenant's erasure lock in this transaction, shared, once no erasure holds it."""
        try:
            wait_for_xact_lock(conn, fact_erasure_lock(self.tenant_id), shared=True)
        except psycopg.errors.LockNotAvailable as exc:
            raise InvalidGenerationTransition(
                "an erasure of this tenant did not end in time, so nothing was collected"
            ) from exc

    def record_stated_facts(
        self,
        generation_id: str,
        *,
        env: Mapping[str, str] | None = None,
        write_env: Mapping[str, str] | None = None,
    ) -> int:
        """Record the facts the memos of `generation_id` state (`recall.stated_facts`).

        Reads that generation's chunks through a `GenerationStore` fixed to it, opened with the
        metadata-only sentinel dimension `recall scopes` uses: no vector is read. Returns the facts
        newly recorded; 0 when stating is off for this tenant; -1 when recording failed.
        """
        from recall.generation_store import GenerationStore
        from recall.stated_facts import reconcile_stated_facts

        # Kept in its own name rather than `with ... as`: the inherited `__enter__` answers a plain
        # PgVectorStore, which has no `set_fixed_generation`.
        store = GenerationStore(self._dsn, 1, tenant=self.tenant_id)
        with store:
            store.set_fixed_generation(generation_id)
            report = reconcile_stated_facts(store, env=env, write_env=write_env)
        return report.facts_stated if report.enabled else 0

    def _record_stated_facts_after_activation(self, generation_id: str) -> int:
        try:
            return self.record_stated_facts(generation_id, write_env=self._fact_write_env)
        except Exception:  # BROAD-CATCH: error-translation  # counted, retried by the next activation
            _log.exception("recording the stated facts of %r failed for %r", generation_id, self.tenant_id)
            return -1

    def retract_collected_facts(
        self, *, env: Mapping[str, str] | None = None, collected: Collection[str] | None = None
    ) -> int:
        """Retract, for good, the facts whose memos gc has removed from every generation.

        A memo a promoted generation left out stays recoverable while any generation holds it (a
        rollback re-activates it), so until then its facts are only hidden at read time
        (`recall.provenance_controller.absent_fact_ids`). Once gc deletes the last generation
        holding it, nothing can bring it back, and this appends a permanent `retracted` event
        (SOURCE_REMOVED, writer `recall_generation_gc`) for every assertion `plan_retractions`
        selects (`recall.fact_projection`): a card from a collected generation counts as touched, and
        as gone when it names a memo no remaining generation holds. A card whose name was not known
        when this started (applied meanwhile) counts as held. Returns how many facts that took off
        the ledger's listing (`retracted_facts`).

        `collected` defaults to every generation any gc of this tenant deleted, read from the
        audit trail, which is what lets a later gc finish a retraction an earlier one failed.
        """
        from recall.fact_ledger import PostgresFactLedger
        from recall.fact_retraction import fact_write_dsn_for
        from recall.provenance_controller import erasure_lock_for

        dsn = fact_write_dsn_for(self._dsn, env)
        ledger = PostgresFactLedger(dsn, tenant_id=self.tenant_id)
        known = {
            card.source
            for event in ledger.events
            if event.event_type == "asserted"
            for card in event.evidence_cards
        }
        if not known:
            return 0
        with self._connect() as conn:
            if collected is None:
                collected = self._collected_ids(conn)
            if not collected:
                return 0
            # GC already committed its deletion. Take the ledger lock before inventory and keep
            # the publication lock through retraction. Publishers only hold the shared lock for
            # their chunk write transaction, and do not acquire a ledger lock under it.
            with erasure_lock_for(ledger, shared=False):
                lock_generation_publication(conn, self.tenant_id, shared=False)
                rows = self._surviving_source_rows(conn)
                return self._retract_unheld_facts(ledger, known, set(collected), rows)

    def _retract_unheld_facts(
        self, ledger: PostgresFactLedger, known: set[str], removed: set[str],
        rows: list[tuple[str | None, str | None, str | None]],
    ) -> int:
        from recall.fact_ledger import GC_RETRACTION_WRITER
        from recall.fact_projection import retracted_facts
        from recall.provenance_controller import DecisionCode

        held = {str(value) for row in rows for value in row[:2] if value is not None}
        held_digests = {str(row[2]) for row in rows if row[2] is not None}
        held_paths = tuple(sorted(held))

        def still_held(card: EvidenceCard) -> bool:
            # Conservative on purpose, because a retraction cannot be undone: the same bytes
            # anywhere, or a remaining name that is the card's name under a longer or a shorter
            # common directory (one path a suffix of the other), counts as held.
            if card.source in held or card.source_digest in held_digests:
                return True
            suffix = "/" + card.source
            return any(
                path.endswith(suffix) or card.source.endswith("/" + path) for path in held_paths
            )

        def gone(card: EvidenceCard) -> bool:
            # GC cannot establish the absence of evidence outside the generations it collected
            # (legacy tables can still hold it), so that evidence conservatively survives.
            return card.generation_id in removed and card.source in known and not still_held(card)

        def touched(card: EvidenceCard) -> bool:
            return card.generation_id in removed

        # The exclusive erasure lock keeps the ledger's two reads from seeing different sets of
        # applications, so retract_forgotten takes the right conflict-key locks (CCA DAT-004).
        plans: list[RetractionPlan] = []
        written = ledger.retract_forgotten(
            tenant_id=self.tenant_id, touched=touched, gone=gone,
            writer=GC_RETRACTION_WRITER, decision_code=DecisionCode.SOURCE_REMOVED, plans=plans,
        )
        return len(retracted_facts(plans[0], written)) if plans else 0
