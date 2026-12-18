"""`GenerationManager`'s retention and erasure: `forget`, `gc`, operator holds, the build roots
recorded for later erasure, and the fact retraction that follows a collection.

A mixin of `recall.generations.GenerationManager`, split out as a pure move. The retention RULES
are pure functions in `recall.generation_lifecycle`; this module applies them to the database.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from contextlib import AbstractContextManager
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import psycopg

from recall.generation_lifecycle import (
    DEFAULT_RETAIN_PREVIOUS,
    DEFAULT_RETENTION_DAYS,
    GenerationState,
    collectable,
)
from recall.generation_source_build import lock_generation_publication
from recall.generation_types import (
    ErasureResult,
    GenerationRecord,
    InvalidGenerationTransition,
    _effective_corpus_fingerprint,
    _new_id,
)
from recall.lineage import IndexManifestV1
from recall.observability import get_logger
from recall.store_sparse import _lock_sparse_writes
from recall.supersession_records import pg_delete_removals, pg_record_removals
from recall.types import EvidenceCard

if TYPE_CHECKING:
    from recall.fact_projection import RetractionPlan
    from recall.fact_ledger import PostgresFactLedger

_log = get_logger("generations")  # the manager's own logger name, which tests filter on

#: The audit event a rescue build records its root under, read back by `rescue_roots` (CCA CODE-016).
RESCUE_BUILT_EVENT = "atomic_rescue_built"
#: The same for a compiled graph build (`recall.compiled_graph.service`), read by `compiled_graph_roots`.
COMPILED_GRAPH_BUILT_EVENT = "compiled_graph_built"
#: An operator's hold on one generation, and its release; the latest of the two per generation
#: decides, so `gc` and `holds` read the same audit rows (`_holds`).
GENERATION_HOLD_EVENT = "generation_hold"
GENERATION_HOLD_RELEASED_EVENT = "generation_hold_released"


class GenerationRetentionMixin:
    if TYPE_CHECKING:  # what this mixin uses of the manager it is mixed into
        _dsn: str
        tenant_id: str
        last_gc_facts_retracted: int

        def _connect(self) -> AbstractContextManager[psycopg.Connection]: ...

        def _audit(
            self,
            conn: psycopg.Connection,
            event_type: str,
            *,
            generation_id: str | None = None,
            source_uri: str | None = None,
            payload: Mapping[str, Any] | None = None,
            event_id: str | None = None,
        ) -> str: ...

        def _lock_tenant_state(self, conn: psycopg.Connection) -> tuple[Any, ...] | None: ...

        def _require_generation(
            self, conn: psycopg.Connection, generation_id: str, *, lock: bool = False
        ) -> GenerationRecord: ...

        @staticmethod
        def _source_lock(conn: psycopg.Connection, tenant_id: str, source_uri: str) -> None: ...

        def _scrub_sparse_rows(
            self, conn: psycopg.Connection, chunk_ids: list[str], chunk_table: str = ...
        ) -> None: ...

    def forget(
        self, source_uri: str, *, legacy_table: str | None = None, withdraw: bool = False,
        erased_texts: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> ErasureResult:
        """Erase a source from every generation, and tombstone it against future builds.

        `legacy_table` additionally erases the adopted v0.8 rows, which migration 0008 leaves
        in place and which remain readable through the legacy API. Pass it whenever the caller
        knows the migration target, or the erasure is only partial.

        A memo that declared `supersedes:` leaves a `SupersessionRecord` in the same transaction
        (`recall.supersession_records`), read from the active generation's copy of it, else the
        newest generation's: a forget keeps retired what it retired, `withdraw` gives that back
        and splices its chain, and also covers a source a record already stands in for.
        `erased_texts` collects exact deleted text and metadata after commit, for the caller's
        cache and rescue cleanup when a build committed while the source lock was awaited.
        """
        if not source_uri:
            raise ValueError("source_uri must be non-empty")
        deleted_texts: list[tuple[str, dict[str, Any]]] = []
        collect = deleted_texts if erased_texts is not None else None
        event_id = _new_id("evt")
        with self._connect() as conn, conn.transaction():
            # `_lock_sparse_writes` needs it: the scrub must see what committed while it waited.
            conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            self._source_lock(conn, self.tenant_id, source_uri)
            state, selected, manifests = self._forget_scope(conn)
            tombstones = self._tombstone_source(conn, source_uri, event_id, selected)
            self._refingerprint_after_forget(conn, manifests, tombstones)
            self._record_forget_removals(conn, source_uri, selected, state, withdraw)
            removed = 0
            if selected:
                removed = self._delete_forgotten_chunks(conn, source_uri, selected, collect)
            if legacy_table is not None:
                removed += self._delete_forgotten_legacy_rows(
                    conn, source_uri, legacy_table, withdraw, collect
                )
            result = ErasureResult(source_uri, tuple(sorted(selected)), removed, event_id)
        if erased_texts is not None:
            erased_texts.extend(deleted_texts)
        return result

    def _forget_scope(
        self, conn: psycopg.Connection
    ) -> tuple[tuple[Any, ...] | None, set[str], dict[str, tuple[IndexManifestV1, str]]]:
        """Lock the tenant state and every mutable generation; return what a forget reaches."""
        state = self._lock_tenant_state(conn)
        selected = {str(item) for item in (state or ()) if item}
        mutable = conn.execute(
            "SELECT generation_id, manifest, corpus_fingerprint FROM recall_generations "
            "WHERE tenant_id = %s AND state != 'legacy_unverified' "
            "FOR UPDATE",
            (self.tenant_id,),
        ).fetchall()
        selected.update(str(row[0]) for row in mutable)
        manifests = {
            str(row[0]): (IndexManifestV1.from_dict(row[1]), str(row[2]))
            for row in mutable
            if isinstance(row[1], Mapping)
        }
        return state, selected, manifests

    def _tombstone_source(
        self, conn: psycopg.Connection, source_uri: str, event_id: str, selected: set[str]
    ) -> set[str]:
        """Audit the forget, tombstone `source_uri`, and return every tombstone of the tenant."""
        self._audit(
            conn,
            "source_forgotten",
            source_uri=source_uri,
            payload={"generation_ids": sorted(selected)},
            event_id=event_id,
        )
        conn.execute(
            # DO NOTHING, not DO UPDATE: `erased_at` records WHEN an irreversible erasure
            # happened, and re-issuing the request does not move that moment. Updating it
            # let the recorded time of a right-to-erasure action drift forward every time
            # anyone repeated the call. The repeat is still recorded, as its own
            # `source_forgotten` audit event above, so nothing is lost by keeping the first.
            "INSERT INTO recall_source_tombstones "
            "(tenant_id, source_uri, event_id, erased_at) "
            "VALUES (%s, %s, %s, clock_timestamp()) "
            "ON CONFLICT (tenant_id, source_uri) DO NOTHING",
            (self.tenant_id, source_uri, event_id),
        )
        return {
            str(row[0])
            for row in conn.execute(
                "SELECT source_uri FROM recall_source_tombstones WHERE tenant_id = %s",
                (self.tenant_id,),
            ).fetchall()
        }

    def _refingerprint_after_forget(
        self,
        conn: psycopg.Connection,
        manifests: dict[str, tuple[IndexManifestV1, str]],
        tombstones: set[str],
    ) -> None:
        """Store each generation's effective fingerprint; supersede calibrations it invalidates."""
        for generation_id, (manifest, previous_fingerprint) in manifests.items():
            effective_fingerprint = _effective_corpus_fingerprint(manifest, tombstones)
            conn.execute(
                "UPDATE recall_generations SET corpus_fingerprint = %s "
                "WHERE tenant_id = %s AND generation_id = %s",
                (
                    effective_fingerprint,
                    self.tenant_id,
                    generation_id,
                ),
            )
            if effective_fingerprint == previous_fingerprint:
                continue
            invalidated = conn.execute(
                "UPDATE recall_calibrations SET lifecycle_state = 'superseded', "
                "superseded_at = clock_timestamp() WHERE tenant_id = %s "
                "AND generation_id = %s AND lifecycle_state = 'published' "
                "RETURNING calibration_id",
                (self.tenant_id, generation_id),
            ).fetchall()
            for row in invalidated:
                self._audit(
                    conn,
                    "calibration_invalidated",
                    generation_id=generation_id,
                    payload={
                        "calibration_id": str(row[0]),
                        "reason": "source forgotten; corpus fingerprint changed",
                        "previous_corpus_fingerprint": previous_fingerprint,
                        "corpus_fingerprint": effective_fingerprint,
                    },
                )

    def _record_forget_removals(
        self,
        conn: psycopg.Connection,
        source_uri: str,
        selected: set[str],
        state: tuple[Any, ...] | None,
        withdraw: bool,
    ) -> None:
        """Record the supersession removals from the active generation's copy, else the newest."""
        holder = conn.execute(
            "SELECT c.generation_id FROM recall_chunks_v1 AS c "
            "JOIN recall_generations AS g "
            "  ON g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id "
            "WHERE c.tenant_id = %s AND c.source_uri = %s AND c.generation_id = ANY(%s) "
            "ORDER BY (c.generation_id = %s) DESC, g.created_at DESC LIMIT 1",
            (self.tenant_id, source_uri, list(selected), state[0] if state else None),
        ).fetchone()
        pg_record_removals(
            conn,
            tenant=self.tenant_id,
            table="recall_chunks_v1",
            source_column="source_uri",
            scope="c.tenant_id = %s AND c.generation_id = %s AND c.source_uri = ANY(%s)",
            params=(self.tenant_id, holder[0] if holder else None, [source_uri]),
            sources=[source_uri],
            withdraw=withdraw,
        )

    def _delete_forgotten_chunks(
        self,
        conn: psycopg.Connection,
        source_uri: str,
        selected: set[str],
        collect: list[tuple[str, dict[str, Any]]] | None,
    ) -> int:
        """Delete the source's chunks and the graph rows they alone supported; return the count."""
        returning = "chunk_id, text, metadata" if collect is not None else "chunk_id"
        rows = conn.execute(
            "DELETE FROM recall_chunks_v1 WHERE tenant_id = %s "
            f"AND generation_id = ANY(%s) AND source_uri = %s RETURNING {returning}",  # noqa: S608  # fixed columns
            (self.tenant_id, list(selected), source_uri),
        ).fetchall()
        if collect is not None:
            collect.extend((str(row[1]), row[2] or {}) for row in rows)
        self._scrub_sparse_rows(conn, [str(row[0]) for row in rows])
        # Chunk foreign keys remove mentions and relation evidence. Relations and
        # entities are derived rows, so remove any that no longer have surviving support
        # and leave the generation marker mismatched until an explicit graph rebuild.
        # Deleting EVERY evidence-less relation in these generations, not only those that
        # cited the rows just removed, is safe (DEF-11): `SemanticRelation` refuses a
        # relation with no evidence (`recall/semantic_graph/_model.py`), and
        # `write_semantic_graph` writes each relation's evidence in the same transaction,
        # so the only orphans are ones a deleted chunk left behind.
        conn.execute(
            "DELETE FROM recall_graph_relations_v1 r "
            "WHERE r.tenant_id = %s AND r.generation_id = ANY(%s) "
            "AND NOT EXISTS (SELECT 1 FROM recall_graph_relation_evidence_v1 e "
            "WHERE e.tenant_id = r.tenant_id AND e.generation_id = r.generation_id "
            "AND e.relation_id = r.relation_id)",
            (self.tenant_id, list(selected)),
        )
        conn.execute(
            "DELETE FROM recall_graph_entities_v1 e "
            "WHERE e.tenant_id = %s AND e.generation_id = ANY(%s) "
            "AND NOT EXISTS (SELECT 1 FROM recall_graph_mentions_v1 m "
            "WHERE m.tenant_id = e.tenant_id AND m.generation_id = e.generation_id "
            "AND m.entity_id = e.entity_id) "
            "AND NOT EXISTS (SELECT 1 FROM recall_graph_relations_v1 r "
            "WHERE r.tenant_id = e.tenant_id AND r.generation_id = e.generation_id "
            "AND (r.subject_id = e.entity_id OR r.object_id = e.entity_id))",
            (self.tenant_id, list(selected)),
        )
        return len(rows)

    def _delete_forgotten_legacy_rows(
        self,
        conn: psycopg.Connection,
        source_uri: str,
        legacy_table: str,
        withdraw: bool,
        collect: list[tuple[str, dict[str, Any]]] | None,
    ) -> int:
        """Erase the source's adopted v0.8 rows from `legacy_table`; return how many went."""
        # Migration 0008 adopts a v0.8 install's rows in place: they stay in the legacy
        # table and remain readable through the legacy API. Erasing only
        # recall_chunks_v1 would write the tombstone and leave the actual data on disk,
        # which on a right-to-erasure path is worse than refusing outright. Same
        # transaction, so the tombstone and the deletion cannot diverge.
        if not legacy_table.isidentifier():
            raise ValueError("legacy_table must be a valid SQL identifier")
        exists = conn.execute(
            "SELECT to_regclass(%s) IS NOT NULL", (legacy_table,)
        ).fetchone()
        if exists and exists[0]:
            _lock_sparse_writes(conn, legacy_table, self.tenant_id, exclusive=True)
            legacy_ids = pg_delete_removals(
                conn,
                tenant=self.tenant_id,
                table=legacy_table,
                sources=[source_uri],
                withdraw=withdraw,
                quote_table=True,
                erased_texts=collect,
            )
            self._scrub_sparse_rows(conn, legacy_ids, legacy_table)
            return len(legacy_ids)
        return 0

    def gc(
        self,
        *,
        now: datetime | None = None,
        retention_days: int = DEFAULT_RETENTION_DAYS,
        retain_previous: int = DEFAULT_RETAIN_PREVIOUS,
    ) -> tuple[str, ...]:
        """Delete, irreversibly, this tenant's retired and failed generations past retention.

        The active and previous generations are never deleted, nor is one under an operator's
        hold (`hold`), and a held one takes no `retain_previous` place. Retired generations are
        kept, newest first, until `retain_previous` are held, and the previous generation counts
        toward that number; failed generations get no such protection. Age is `retired_at`, else
        `created_at`, against `retention_days`. After the commit it retracts, for good, the facts
        whose memos no remaining generation holds (`retract_collected_facts`); a failed retraction
        sets `last_gc_facts_retracted` to -1 and the next gc completes it. Returns the deleted
        generation ids.
        """
        if retention_days < 0 or retain_previous < 0:
            raise ValueError("retention_days and retain_previous cannot be negative")
        now = now or datetime.now(timezone.utc)
        cutoff = now - timedelta(days=retention_days)
        with self._connect() as conn, conn.transaction():
            state = self._lock_tenant_state(conn)
            protected = {str(item) for item in (state or ()) if item} | set(self._holds(conn))
            rows = conn.execute(
                "SELECT generation_id, state, COALESCE(retired_at, created_at) AS age "
                "FROM recall_generations WHERE tenant_id = %s "
                "AND state IN ('retired', 'failed') "
                "ORDER BY COALESCE(retired_at, created_at) DESC",
                (self.tenant_id,),
            ).fetchall()
            delete = collectable(
                ((str(row[0]), GenerationState(row[1]), row[2]) for row in rows),
                protected=protected,
                previous=str(state[1]) if state and state[1] else None,
                retain_previous=retain_previous,
                cutoff=cutoff,
            )
            if delete:
                chunk_rows = conn.execute(
                    "SELECT chunk_id FROM recall_chunks_v1 "
                    "WHERE tenant_id = %s AND generation_id = ANY(%s)",
                    (self.tenant_id, delete),
                ).fetchall()
                conn.execute(
                    "DELETE FROM recall_generations WHERE tenant_id = %s "
                    "AND generation_id = ANY(%s)",
                    (self.tenant_id, delete),
                )
                conn.execute(
                    "DELETE FROM recall_calibration_query_sets AS query_set "
                    "WHERE query_set.tenant_id = %s "
                    "AND NOT EXISTS (SELECT 1 FROM recall_calibrations AS calibration "
                    "WHERE calibration.tenant_id = query_set.tenant_id "
                    "AND calibration.query_set_digest = query_set.query_set_digest)",
                    (self.tenant_id,),
                )
                self._scrub_sparse_rows(conn, [str(row[0]) for row in chunk_rows])
                self._audit(conn, "generation_gc", payload={"generation_ids": delete})
        # After the commit: the deletion is what makes a memo unrecoverable, and the retraction is
        # best effort. Every gc runs it, deleting or not, so one that failed is completed by the
        # next (it reads the collected generations from the audit trail, not from this call).
        try:
            self.last_gc_facts_retracted = self.retract_collected_facts()
        except Exception:  # BROAD-CATCH: error-translation  # counted, retried by the next gc
            _log.exception("retracting the facts of collected generations failed for %r", self.tenant_id)
            self.last_gc_facts_retracted = -1
        return tuple(delete)

    def hold(self, generation_id: str, reason: str) -> None:
        """Keep `generation_id` from every `gc`, whatever its age or rank, until `release_hold`.

        Recorded in the audit trail under the tenant lock `gc` takes, so a hold outlives the
        process, names its actor and reason, and cannot land between a gc's read and its delete.
        Holding a held generation replaces its reason.
        """
        if not reason.strip():
            raise ValueError("a hold must name its reason")
        with self._connect() as conn, conn.transaction():
            self._lock_tenant_state(conn)
            self._require_generation(conn, generation_id)
            self._audit(
                conn, GENERATION_HOLD_EVENT, generation_id=generation_id, payload={"reason": reason}
            )

    def release_hold(self, generation_id: str) -> None:
        """End the hold on `generation_id`; the next `gc` may collect it."""
        with self._connect() as conn, conn.transaction():
            self._lock_tenant_state(conn)
            if generation_id not in self._holds(conn):
                raise InvalidGenerationTransition(f"generation {generation_id!r} is not held")
            self._audit(conn, GENERATION_HOLD_RELEASED_EVENT, generation_id=generation_id)

    def holds(self) -> dict[str, str]:
        """Every generation of this tenant under a hold, with the reason it was placed for."""
        with self._connect() as conn:
            return self._holds(conn)

    def _holds(self, conn: psycopg.Connection) -> dict[str, str]:
        rows = conn.execute(
            "SELECT DISTINCT ON (generation_id) generation_id, event_type, payload->>'reason' "
            "FROM recall_audit_events WHERE tenant_id = %s AND event_type IN (%s, %s) "
            "ORDER BY generation_id, created_at DESC",
            (self.tenant_id, GENERATION_HOLD_EVENT, GENERATION_HOLD_RELEASED_EVENT),
        ).fetchall()
        return {
            str(generation_id): str(reason)
            for generation_id, event_type, reason in rows
            if event_type == GENERATION_HOLD_EVENT
        }

    def collected_generation_ids(self) -> set[str]:
        """Every generation any gc of this tenant deleted, read from the audit trail.

        What a gc cannot finish (a fact retraction, an atomic rescue artifact Windows would not
        delete) is retried from this, since the generation rows are gone by then.
        """
        with self._connect() as conn:
            return self._collected_ids(conn)

    def record_rescue_root(self, generation_id: str, root: str) -> None:
        """Record that an atomic rescue artifact of `generation_id` is built under `root`.

        So a forget run where RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT is not set still finds what the
        rescue keeps (`recall.generation_rescue.forget_roots`).
        """
        with self._connect() as conn:
            self._audit(conn, RESCUE_BUILT_EVENT, generation_id=generation_id, payload={"root": root})

    def rescue_roots(self) -> set[str]:
        """Every root an atomic rescue of this tenant was built under, read from the audit trail."""
        return self._recorded_roots(RESCUE_BUILT_EVENT)

    def record_compiled_graph_root(self, root: str) -> None:
        """`record_rescue_root` for the compiled graph, whose artifacts are not per generation."""
        with self._connect() as conn:
            self._audit(conn, COMPILED_GRAPH_BUILT_EVENT, payload={"root": root})

    def compiled_graph_roots(self) -> set[str]:
        """Every root a compiled graph of this tenant was built under, read from the audit trail."""
        return self._recorded_roots(COMPILED_GRAPH_BUILT_EVENT)

    def _recorded_roots(self, event_type: str) -> set[str]:
        with self._connect() as conn:
            return {
                str(root)
                for (root,) in conn.execute(
                    "SELECT DISTINCT payload->>'root' FROM recall_audit_events "
                    "WHERE tenant_id = %s AND event_type = %s",
                    (self.tenant_id, event_type),
                ).fetchall()
                if root
            }

    def _collected_ids(self, conn: psycopg.Connection) -> set[str]:
        return {
            str(generation_id)
            for (payload,) in conn.execute(
                "SELECT payload FROM recall_audit_events "
                "WHERE tenant_id = %s AND event_type = 'generation_gc'",
                (self.tenant_id,),
            ).fetchall()
            for generation_id in (payload or {}).get("generation_ids", ())
        }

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

    def _surviving_source_rows(self, conn: psycopg.Connection) -> list[tuple[str | None, str | None, str | None]]:
        # A memo's manifest-relative file name can change between generations. Keep its absolute
        # source, file name and bytes so such a move cannot look like absence (CCA STAKES-002).
        rows = conn.execute(
            "SELECT DISTINCT source_uri, metadata->>'file', metadata->>'content_hash' "
            "FROM recall_chunks_v1 WHERE tenant_id = %s",
            (self.tenant_id,),
        ).fetchall()
        return [(uri, file, digest) for uri, file, digest in rows]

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
