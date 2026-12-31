"""Generation collection, source erasure, holds, and recorded artifact roots in PostgreSQL."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import psycopg
from psycopg.types.json import Jsonb

from recall.chunk_records import PRUNE_SOURCE_CHUNKS, RENAME_SOURCE
from recall.generation_lifecycle import (
    DEFAULT_RETAIN_PREVIOUS,
    DEFAULT_RETENTION_DAYS,
    GenerationState,
    collectable,
)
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
from recall.supersession_records import (
    erasure_subjects,
    names_to_record,
    pg_clear_pruned_holds,
    pg_delete_removals,
    pg_record_removals,
)

if TYPE_CHECKING:
    pass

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
        actor: str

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

        def _wait_for_erasures(self, conn: psycopg.Connection) -> None: ...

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
        # relation with no evidence (`recall/index_graph/_model.py`), and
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
                erase=True,
            )
            self._scrub_sparse_rows(conn, legacy_ids, legacy_table)
            return len(legacy_ids)
        pg_clear_pruned_holds(conn, self.tenant_id, legacy_table, [source_uri], quote_table=True)
        return 0

    def _collect_generations(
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
        `created_at`, against `retention_days`. Returns the deleted generation ids.
        """
        if retention_days < 0 or retain_previous < 0:
            raise ValueError("retention_days and retain_previous cannot be negative")
        now = now or datetime.now(timezone.utc)
        cutoff = now - timedelta(days=retention_days)
        with self._connect() as conn, conn.transaction():
            # Each statement sees what committed before it: a hold placed while this waited keeps its generation.
            conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            # Before the tenant state, the order a forget takes the two in, and held until this ends: no
            # removal is recorded here after a running forget recorded the same chunk.
            self._wait_for_erasures(conn)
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
                self._record_collected_chunks(conn, delete)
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
        return tuple(delete)

    def _record_collected_chunks(self, conn: psycopg.Connection, delete: list[str]) -> None:
        """Record the chunk ids and file names each source loses with the generations in `delete`, as the
        indexer records a prune (`recall.application.index_pruning`): a chunk id also hashes the text and
        the pipeline, so once no generation holds one, only this says which memo a card citing it is of.
        Ids and file names only, never text."""
        lost: dict[str, list[str]] = {}
        for source, chunk_id in conn.execute(
            "SELECT source_uri, chunk_id FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = ANY(%s) "
            "EXCEPT SELECT source_uri, chunk_id FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id <> ALL(%s) ORDER BY 1, 2",
            (self.tenant_id, delete, self.tenant_id, delete),
        ).fetchall():
            lost.setdefault(str(source), []).append(str(chunk_id))
        rows = conn.execute(
            "SELECT DISTINCT source_uri, metadata->>'file', metadata->>'security_policy_digest', "
            "generation_id = ANY(%s) FROM recall_chunks_v1 WHERE tenant_id = %s",
            (delete, self.tenant_id),
        ).fetchall()
        # Every generation's rows, so that one a policy's index wrote vouches for the names of all.
        names = names_to_record([row[:3] for row in rows])
        had = erasure_subjects([row[:2] for row in rows if row[3]])
        kept = erasure_subjects([row[:2] for row in rows if not row[3]])
        records: list[tuple[str, str, dict[str, list[str]]]] = []
        for source in sorted(had):
            if source in lost:
                payload = {"chunk_ids": lost[source], "names": sorted(names[source])}
                records.append((PRUNE_SOURCE_CHUNKS, source, payload))
            elif had[source] - kept.get(source, set()):
                payload = {"names": sorted(names[source] - kept.get(source, set()))}
                records.append((RENAME_SOURCE, source, payload))
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO recall_audit_events (tenant_id, event_id, event_type, actor, source_uri, payload) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (self.tenant_id, _new_id("evt"), kind, self.actor, source, Jsonb(payload))
                    for kind, source, payload in records
                ],
            )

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

    def _surviving_source_rows(self, conn: psycopg.Connection) -> list[tuple[str | None, str | None, str | None]]:
        # A memo's manifest-relative file name can change between generations. Keep its absolute
        # source, file name and bytes so such a move cannot look like absence (CCA STAKES-002).
        rows = conn.execute(
            "SELECT DISTINCT source_uri, metadata->>'file', metadata->>'content_hash' "
            "FROM recall_chunks_v1 WHERE tenant_id = %s",
            (self.tenant_id,),
        ).fetchall()
        return [(uri, file, digest) for uri, file, digest in rows]
