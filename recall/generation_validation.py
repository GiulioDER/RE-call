"""Validate PostgreSQL generation rows and maintain their graph projections."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import datetime
from typing import TYPE_CHECKING, Any

import psycopg
from psycopg.types.json import Jsonb

from recall.dependency_invalidation import build_dependency_projection, write_dependency_projection, dependency_key
from recall.frontmatter import SUPERSEDES, SUPERSEDES_HELD_KEY
from recall.generation_lifecycle import (
    REBUILD_GRAPH,
    VALIDATE,
    GenerationState,
)
from recall.generation_repository import GenerationRepository
from recall.generation_types import (
    GenerationError,
    GenerationRecord,
    InvalidGenerationTransition,
    ValidationResult,
)
from recall.lineage import (
    IndexManifestV1,
    PipelineIdentity,
)
from recall.observability import METRICS
from recall.index_graph import (
    GraphReadiness,
    SemanticGraphProjection,
    build_semantic_graph,
    marker_schema_version,
    semantic_graph_marker as _semantic_graph_marker,
    write_semantic_graph,
)
from recall.supersession_hold import (
    APPROVED_EVENT,
    HeldSupersession,
    SupersessionNotHeld,
    SupersessionStanding,
    approve_in,
    held_claims,
    held_targets,
    hold_unapproved,
    pg_approve,
)
from recall.supersession_records import pg_record_revision, pg_records
from recall.supersession import (
    chunk_supersedes_targets,
    reference_path_key,
    resolve_supersession_graph,
    supersession_rows_sql,
)
from recall.supersession_model import SUPERSEDES_APPROVED_AT_KEY, supersession_approval_time
from recall.types import Chunk
from recall.uploads import in_upload_staging
from recall.generation_types import _StepPrecondition, _failure


SUPERSESSION_HOLD_REVISION = "supersession_hold_revision"

_REVIEWABLE_HELD_SUPERSESSIONS_SQL = (
    "SELECT c.source_uri, c.metadata FROM recall_chunks_v1 AS c "
    "JOIN recall_generations AS g "
    "  ON g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id "
    "WHERE c.tenant_id = %s AND g.state IN ('active', 'ready') "
    f"AND c.metadata ? '{SUPERSEDES_HELD_KEY}'"
)


class GenerationValidationMixin:
    if TYPE_CHECKING:
        tenant_id: str
        actor: str

        def _connect(self) -> AbstractContextManager[psycopg.Connection]: ...

        def _lock_tenant_state(self, conn: psycopg.Connection) -> tuple[Any, ...] | None: ...

        @staticmethod
        def _source_lock(conn: psycopg.Connection, tenant_id: str, source_uri: str) -> None: ...

        def _require_generation(
            self, conn: psycopg.Connection, generation_id: str, *, lock: bool = False
        ) -> GenerationRecord: ...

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

        def fail(self, generation_id: str, reason: str) -> None: ...

    def _generation_chunks(self, conn: psycopg.Connection, generation_id: str) -> list[Chunk]:
        """Every chunk of one generation, in chunk-id order, as the graph builders read them.

        One read for the build's graph step, validation and a graph rebuild: validation compares
        its graph's fingerprint with the build's, so two copies of this read that decoded rows
        differently would fail validation for nothing (CCA CODE-016).
        """
        rows = conn.execute(
            "SELECT chunk_id, source_uri, text, metadata FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s ORDER BY chunk_id",
            (self.tenant_id, generation_id),
        ).fetchall()
        return [
            Chunk(str(row[0]), str(row[1]), str(row[2]), row[3] if isinstance(row[3], dict) else {})
            for row in rows
        ]

    def _persist_dependency_projection(
        self, conn: psycopg.Connection, generation_id: str,
        corpus_fingerprint: str, chunks: Sequence[Chunk],
    ) -> dict[str, Any]:
        """Persist dependency rows and return their marker in the caller's transaction."""
        rows = conn.execute(
            supersession_rows_sql(
                "recall_chunks_v1", source_column="source_uri",
                scope="c.tenant_id = %s AND c.generation_id = %s",
            ), (self.tenant_id, generation_id),
        ).fetchall()
        supersession = resolve_supersession_graph(
            rows, pg_records(conn, self.tenant_id, "recall_chunks_v1"), self.tenant_id,
        )
        timed_rows = conn.execute(
            "SELECT chunk_id, COALESCE(first_indexed_at, indexed_at) FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s", (self.tenant_id, generation_id),
        ).fetchall()
        times = {str(row[0]): row[1] for row in timed_rows}
        asserted_at: dict[str, datetime | None] = {}
        for chunk in chunks:
            key = dependency_key(chunk, supersession.collided)
            moment = times.get(chunk.id)
            previous = asserted_at.get(key)
            if key not in asserted_at or (moment is not None and (previous is None or moment < previous)):
                asserted_at[key] = moment
        projection = build_dependency_projection(
            chunks, tenant_id=self.tenant_id, generation_id=generation_id,
            asserted_at_by_source=asserted_at, corpus_fingerprint=corpus_fingerprint,
            collided=supersession.collided,
        )
        write_dependency_projection(conn, projection)
        return {
            "projection_id": projection.projection_id, "edge_count": len(projection.edges),
            "diagnostic_count": len(projection.diagnostics), "ready": True,
        }

    def _build_semantic_graph(
        self, generation_id: str, pipeline: PipelineIdentity
    ) -> tuple[SemanticGraphProjection, dict[str, Any]]:
        """Build and store both graphs over the chunks this build wrote."""
        with self._connect() as conn, conn.transaction():
            graph_started = time.perf_counter()
            current = self._require_generation(conn, generation_id)
            graph_chunks = self._generation_chunks(conn, generation_id)
            try:
                semantic_graph = build_semantic_graph(
                    graph_chunks,
                    tenant_id=self.tenant_id,
                    generation_id=generation_id,
                    pipeline_fingerprint=pipeline.fingerprint,
                    corpus_fingerprint=current.corpus_fingerprint,
                )
                write_semantic_graph(conn, semantic_graph)
                dependency_marker = self._persist_dependency_projection(
                    conn, generation_id, current.corpus_fingerprint, graph_chunks,
                )
            except BaseException:
                METRICS.increment("recall_graph_build_failure_total")
                METRICS.observe(
                    "recall_graph_latency_ms",
                    (time.perf_counter() - graph_started) * 1000.0,
                )
                raise
            METRICS.increment("recall_graph_build_total")
            METRICS.observe(
                "recall_graph_latency_ms", (time.perf_counter() - graph_started) * 1000.0
            )
        return semantic_graph, dependency_marker

    def _validate(self, generation_id: str) -> ValidationResult:
        with self._connect() as conn, conn.transaction():
            self._lock_tenant_state(conn)
            current = self._require_generation(conn, generation_id, lock=True)
            if (refusal := VALIDATE.refused(current.state)) is not None:
                raise _StepPrecondition(refusal)
            row = conn.execute(
                "SELECT manifest, validation_summary FROM recall_generations "
                "WHERE tenant_id = %s AND generation_id = %s",
                (self.tenant_id, generation_id),
            ).fetchone()
            if row is None or not isinstance(row[0], Mapping) or not isinstance(row[1], Mapping):
                raise GenerationError("generation has no build summary")
            manifest = IndexManifestV1.from_dict(row[0])
            expected = set(str(item) for item in row[1].get("indexed_sources", []))
            actual_rows = conn.execute(
                "SELECT source_uri, min(source_sha256), min(object_version_id), count(*) "
                "FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s "
                "GROUP BY source_uri",
                (self.tenant_id, generation_id),
            ).fetchall()
            actual = {str(item[0]) for item in actual_rows}
            if actual != expected:
                # A forget that landed after the build wrote a source erases its rows here too,
                # so the build's own record no longer matches. Still a failure, but one that a
                # re-run fixes, and the operator should be told so rather than handed a diff.
                forgotten = sorted(
                    str(item[0]) for item in conn.execute(
                        "SELECT source_uri FROM recall_source_tombstones "
                        "WHERE tenant_id = %s AND source_uri = ANY(%s)",
                        (self.tenant_id, sorted(expected - actual)),
                    ).fetchall()
                )
                # Only when the forget explains the WHOLE mismatch: an extra row or another
                # missing source is a different fault, and the plain diff below names it.
                if forgotten and actual <= expected and set(forgotten) == expected - actual:
                    raise GenerationError(
                        f"source(s) {forgotten} were forgotten while this generation was being "
                        "built, so its build record no longer matches its rows; re-run the build "
                        "(a new generation from the same manifest) to produce one without them"
                    )
                raise GenerationError(
                    f"generation source mismatch: expected={sorted(expected)}, "
                    f"actual={sorted(actual)}"
                )
            by_uri = {item.uri: item for item in manifest.objects}
            for source_uri, source_hash, version_id, _count in actual_rows:
                entry = by_uri.get(str(source_uri))
                if entry is None or str(source_hash) != entry.sha256 or str(version_id) != entry.version_id:
                    raise GenerationError(f"generation lineage mismatch for {source_uri}")
            chunks = sum(int(item[3]) for item in actual_rows)
            summary = dict(row[1])
            graph_chunks = self._generation_chunks(conn, generation_id)
            self._validate_semantic_graph(conn, current, graph_chunks, summary)
            # Not a repeat of the build's write. A forget between build and validate can change
            # this generation's corpus fingerprint (a manifest source with no rows passes the
            # source check) and the tenant's supersession records, and both feed the projection.
            summary["dependency_projection"] = self._persist_dependency_projection(
                conn, generation_id, current.corpus_fingerprint, graph_chunks,
            )
            summary.update({"validated_sources": len(actual), "validated_chunks": chunks})
            conn.execute(
                "UPDATE recall_generations SET state = 'ready', ready_at = clock_timestamp(), "
                "validation_summary = %s WHERE tenant_id = %s AND generation_id = %s",
                (Jsonb(summary), self.tenant_id, generation_id),
            )
            self._audit(
                conn,
                "generation_validated",
                generation_id=generation_id,
                payload={"sources": len(actual), "chunks": chunks},
            )
            return ValidationResult(generation_id, len(actual), chunks, GenerationState.READY)

    def _validate_semantic_graph(
        self, conn: psycopg.Connection, current: GenerationRecord,
        chunks: Sequence[Chunk], summary: dict[str, Any],
    ) -> None:
        marker = summary.get("semantic_graph")
        if not isinstance(marker, Mapping) or marker.get("ready") is not True:
            raise GenerationError("generation semantic graph is not ready")

        def project() -> SemanticGraphProjection:
            return build_semantic_graph(
                chunks,
                tenant_id=self.tenant_id,
                generation_id=current.generation_id,
                pipeline_fingerprint=current.pipeline_fingerprint,
                corpus_fingerprint=current.corpus_fingerprint,
            )

        graph = project()
        built_version = marker_schema_version(marker)
        if built_version > graph.schema_version:
            raise GenerationError(
                "generation semantic graph was built by a newer builder "
                f"(schema {built_version}, this code {graph.schema_version})"
            )
        upgrade = built_version < graph.schema_version
        if not upgrade and (
            marker.get("graph_id") != graph.graph_id or marker.get("graph_fingerprint") != graph.fingerprint
        ):
            raise GenerationError("generation semantic graph fingerprint mismatch")
        # A newer builder cannot reproduce the old fingerprint. Replace its graph and marker
        # here, together with any approval committed while this generation was in progress.
        reconciled = self._reconcile_supersession_approvals(
            conn, current.generation_id, chunks, hold_revision=summary.get(SUPERSESSION_HOLD_REVISION),
        )
        if reconciled:
            graph = project()
        if upgrade or reconciled:
            write_semantic_graph(conn, graph)
            summary["semantic_graph"] = _semantic_graph_marker(graph)
        if upgrade:
            self._audit(
                conn,
                "generation_graph_upgraded",
                generation_id=current.generation_id,
                payload={"from_schema_version": built_version, "to_schema_version": graph.schema_version},
            )

    def _reconcile_supersession_approvals(
        self, conn: psycopg.Connection, generation_id: str, chunks: Sequence[Chunk], *, hold_revision: object,
    ) -> bool:
        """Apply approvals of the same revision that arrived during validation."""
        pending = [chunk for chunk in chunks if held_targets(chunk.metadata)]
        if not pending:
            return False
        approved = self._supersession_approvals_since_hold(
            conn, sorted({chunk.source for chunk in pending}), hold_revision,
        )
        updates = []
        for chunk in pending:
            revision = chunk.metadata.get("content_hash")
            if revision is not None and not isinstance(revision, str):
                continue
            approvals = approved.get((chunk.source, revision))
            if not approvals:
                continue
            before = dict(chunk.metadata)
            allow_partial = bool(revision) and in_upload_staging(chunk.source, self.tenant_id)
            for claim, approved_at in approvals:
                approve_in(chunk.metadata, claim, approved_at, allow_partial=allow_partial)
            if chunk.metadata != before:
                updates.append((Jsonb(chunk.metadata), self.tenant_id, generation_id, chunk.id))
        if updates:
            with conn.cursor() as cursor:
                cursor.executemany(
                    "UPDATE recall_chunks_v1 SET metadata = %s "
                    "WHERE tenant_id = %s AND generation_id = %s AND chunk_id = %s",
                    updates,
                )
        return bool(updates)

    def _supersession_approvals_since_hold(
        self, conn: psycopg.Connection, sources: Sequence[str], hold_revision: object,
    ) -> dict[tuple[str, str | None], list[tuple[HeldSupersession, datetime]]]:
        """Group approvals by exact revision, in newest-first ledger order."""
        grouped: defaultdict[tuple[str, str | None], list[tuple[HeldSupersession, datetime]]] = defaultdict(list)
        for claim, approved_at in reversed(self._supersession_approval_events(conn, sources, hold_revision)):
            grouped[claim.source, claim.revision].append((claim, approved_at))
        return dict(grouped)

    def _supersession_approval_events(
        self, conn: psycopg.Connection, sources: Sequence[str], hold_revision: object,
    ) -> list[tuple[HeldSupersession, datetime]]:
        """Read approval events after a valid build watermark, in ledger order."""
        if type(hold_revision) is not int or hold_revision < 0:
            return []
        approved: list[tuple[HeldSupersession, datetime]] = []
        for source, file, revision, targets, approved_at in conn.execute(
            "SELECT source_uri, payload->>'file', payload->>'revision', payload->'targets', created_at "
            "FROM recall_audit_events WHERE tenant_id = %s AND event_type = %s "
            "AND payload->>'scope' = 'recall_chunks_v1' AND source_uri = ANY(%s) "
            "AND jsonb_typeof(payload->'revision') IN ('string', 'null') "
            "AND jsonb_typeof(payload->'record_revision') = 'number' "
            "AND payload->'record_revision' > to_jsonb(%s::bigint) "
            "ORDER BY payload->'record_revision'",
            (self.tenant_id, APPROVED_EVENT, list(sources), hold_revision),
        ).fetchall():
            if isinstance(targets, list) and all(isinstance(target, str) for target in targets):
                approved.append((HeldSupersession(source, file, tuple(targets), revision), approved_at))
        return approved

    def validate(self, generation_id: str) -> ValidationResult:
        try:
            return self._validate(generation_id)
        except _StepPrecondition:
            raise
        except BaseException as exc:
            try:
                self.fail(generation_id, _failure(exc))
            except InvalidGenerationTransition:
                pass
            raise

    def _reviewable_supersession_rows(
        self, conn: psycopg.Connection, sources: Sequence[str],
    ) -> list[tuple[str, Mapping[str, Any]]]:
        """Read standing from the active generation and its current ready candidates."""
        if not sources:
            return []
        return conn.execute(
            "SELECT c.source_uri, c.metadata FROM recall_chunks_v1 AS c "
            "JOIN recall_generations AS g "
            "  ON g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id "
            "LEFT JOIN recall_generations AS served ON served.tenant_id = g.tenant_id AND served.state = 'active' "
            "WHERE c.tenant_id = %s AND c.source_uri = ANY(%s) "
            "AND (g.state = 'active' OR (g.state = 'ready' "
            "AND g.parent_generation_id IS NOT DISTINCT FROM served.generation_id "
            "AND (served.activated_at IS NULL OR g.created_at >= served.activated_at)))",
            (self.tenant_id, list(sources)),
        ).fetchall()

    def _staged_approval_stamps(
        self, conn: psycopg.Connection, sources: Sequence[str],
    ) -> dict[tuple[str, str], dict[str, datetime | None]]:
        # A live stamp ends with its holding cycle. Its audit event ties it to the reviewed bytes,
        # including when a previous release copied the stamp to edited text. A declaration in effect
        # with no stamp was indexed before the hold and stays in effect for the same bytes.
        audited = {
            (claim.source, claim.revision, reference_path_key(target), timestamp)
            for claim, timestamp in self._supersession_approval_events(conn, sources, 0)
            for target in claim.targets
        }
        stamps: defaultdict[tuple[str, str], dict[str, datetime | None]] = defaultdict(dict)
        for source, metadata in self._reviewable_supersession_rows(conn, sources):
            revision = metadata.get("content_hash")
            if not isinstance(revision, str) or not revision:
                continue
            found = stamps[source, revision]
            stored_stamps = metadata.get(SUPERSEDES_APPROVED_AT_KEY, {})
            for target in chunk_supersedes_targets(metadata):
                timestamp = supersession_approval_time(metadata, target)
                unstamped = isinstance(stored_stamps, Mapping) and target not in stored_stamps
                if unstamped or (source, revision, reference_path_key(target), timestamp) in audited:
                    prior = found.get(target, timestamp)
                    found[target] = min(prior, timestamp) if prior is not None and timestamp is not None else None
        return dict(stamps)

    def _hold_staged_supersession(self, generation_id: str) -> int:
        """Hold what the uploads of this build declare and no person approved
        (`recall.supersession_hold`), for rows built from text and rows reused alike.

        A build has no write channel, so the upload path decides. Only approval that still applies
        to this revision is inherited. The tenant lock orders this with an approval:
        validation reconciles approvals newer than the returned revision after checking the graph.
        """
        with self._connect() as conn, conn.transaction():
            self._lock_tenant_state(conn)
            hold_revision = pg_record_revision(conn, self.tenant_id)
            staged = [
                (str(chunk_id), str(source), metadata)
                for chunk_id, source, metadata in conn.execute(
                    "SELECT chunk_id, source_uri, metadata FROM recall_chunks_v1 "
                    "WHERE tenant_id = %s AND generation_id = %s "
                    f"AND (metadata ? '{SUPERSEDES}' OR metadata ? '{SUPERSEDES_HELD_KEY}')",
                    (self.tenant_id, generation_id),
                ).fetchall()
                if in_upload_staging(str(source), self.tenant_id)
            ]
            if not staged:
                return hold_revision
            sources = sorted({source for _chunk_id, source, _metadata in staged})
            approvals = self._staged_approval_stamps(conn, sources)
            for chunk_id, source, metadata in staged:
                before = dict(metadata)
                stamps = approvals.get((source, str(metadata.get("content_hash") or "")), {})
                standing = SupersessionStanding(effective=tuple(stamps), approved_at=tuple(
                    (target, when) for target, when in stamps.items() if when is not None
                ))
                hold_unapproved(metadata, standing, hold_new=True)
                if metadata != before:
                    conn.execute(
                        "UPDATE recall_chunks_v1 SET metadata = %s "
                        "WHERE tenant_id = %s AND generation_id = %s AND chunk_id = %s",
                        (Jsonb(metadata), self.tenant_id, generation_id, chunk_id),
                    )
            return hold_revision

    def held_supersessions(self) -> list[HeldSupersession]:
        """The declarations held in the active generation, and in a READY one an upload has built
        and nobody has promoted yet. The active hold represents a shared revision when present."""
        with self._connect() as conn:
            return held_claims(conn.execute(
                _REVIEWABLE_HELD_SUPERSESSIONS_SQL
                + " ORDER BY (g.state = 'active') DESC, g.created_at DESC, g.generation_id, c.chunk_id",
                (self.tenant_id,),
            ).fetchall())

    def approve_supersession(self, claim: HeldSupersession) -> None:
        """Approve a declaration held as shown in an active or READY generation.

        Update its matching stable rows and graphs in one transaction. Validation handles
        approvals that arrive during a build.
        """
        with self._connect() as conn, conn.transaction():
            self._source_lock(conn, self.tenant_id, claim.source)
            self._lock_tenant_state(conn)
            reviewable = conn.execute(
                _REVIEWABLE_HELD_SUPERSESSIONS_SQL + " AND c.source_uri = %s",
                (self.tenant_id, claim.source),
            ).fetchall()
            if not any(
                metadata.get("content_hash") == claim.revision and held_targets(metadata) == claim.targets
                for _source, metadata in reviewable
            ):
                raise SupersessionNotHeld(claim)
            # Retired generations can still be pinned or restored by rollback.
            generations: dict[str, str] = dict(conn.execute(
                "SELECT g.generation_id, g.state FROM recall_generations AS g WHERE g.tenant_id = %s "
                "AND g.state IN ('active', 'ready', 'retired') "
                "AND EXISTS (SELECT 1 FROM recall_chunks_v1 AS c "
                "WHERE c.tenant_id = g.tenant_id AND c.generation_id = g.generation_id "
                f"AND c.source_uri = %s AND c.metadata ? '{SUPERSEDES_HELD_KEY}') "
                "ORDER BY g.generation_id FOR UPDATE OF g",
                (self.tenant_id, claim.source),
            ).fetchall())
            timestamp = conn.execute("SELECT clock_timestamp()").fetchone()
            assert timestamp is not None
            approved_at = timestamp[0]
            changed = pg_approve(
                conn, claim, tenant=self.tenant_id, table="recall_chunks_v1",
                id_columns=("generation_id", "chunk_id"), source_column="source_uri", approved_by=self.actor,
                allow_partial=bool(claim.revision) and in_upload_staging(claim.source, self.tenant_id),
                generation_ids=list(generations), approved_at=approved_at,
            )
            changed_generations = {str(generation_id) for generation_id, _chunk_id in changed}
            for generation_id in sorted(changed_generations):
                self._rebuild_graph(conn, generation_id)

    def rebuild_graph(self, generation_id: str) -> GraphReadiness:
        """Build only the deterministic semantic graph for an existing v1 generation."""
        with self._connect() as conn, conn.transaction():
            return self._rebuild_graph(conn, generation_id)

    def _rebuild_graph(self, conn: psycopg.Connection, generation_id: str) -> GraphReadiness:
        current = self._require_generation(conn, generation_id, lock=True)
        if current.state == GenerationState.LEGACY_UNVERIFIED:
            raise GenerationError(
                "legacy_unverified generations have no v1 chunk projection; rebuild the "
                "generation before building its semantic graph"
            )
        if (refusal := REBUILD_GRAPH.refused(current.state)) is not None:
            raise InvalidGenerationTransition(refusal)
        graph_chunks = self._generation_chunks(conn, generation_id)
        graph_started = time.perf_counter()
        try:
            graph = build_semantic_graph(
                graph_chunks,
                tenant_id=self.tenant_id,
                generation_id=generation_id,
                pipeline_fingerprint=current.pipeline_fingerprint,
                corpus_fingerprint=current.corpus_fingerprint,
            )
            write_semantic_graph(conn, graph)
        except BaseException:
            METRICS.increment("recall_graph_build_failure_total")
            METRICS.observe(
                "recall_graph_latency_ms",
                (time.perf_counter() - graph_started) * 1000.0,
            )
            raise
        METRICS.increment("recall_graph_build_total")
        METRICS.observe(
            "recall_graph_latency_ms", (time.perf_counter() - graph_started) * 1000.0
        )
        summary_row = conn.execute(
            "SELECT validation_summary FROM recall_generations "
            "WHERE tenant_id = %s AND generation_id = %s",
            (self.tenant_id, generation_id),
        ).fetchone()
        summary = dict(summary_row[0]) if summary_row and isinstance(summary_row[0], Mapping) else {}
        summary["semantic_graph"] = _semantic_graph_marker(graph)
        summary["dependency_projection"] = self._persist_dependency_projection(
            conn, generation_id, current.corpus_fingerprint, graph_chunks,
        )
        conn.execute(
            "UPDATE recall_generations SET validation_summary = %s "
            "WHERE tenant_id = %s AND generation_id = %s",
            (Jsonb(summary), self.tenant_id, generation_id),
        )
        self._audit(
            conn,
            "generation_graph_rebuilt",
            generation_id=generation_id,
            payload=summary["semantic_graph"],
        )
        return graph.readiness()


class GenerationApprovals(GenerationRepository, GenerationValidationMixin):
    """What `GenerationStore` needs to list and approve held supersession, without the build and
    promotion engines of `GenerationManager`, which import the store."""
