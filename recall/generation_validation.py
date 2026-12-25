"""Validate PostgreSQL generation rows and maintain their graph projections."""

from __future__ import annotations

import time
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
    standing_of,
)
from recall.supersession_records import pg_record_revision, pg_records
from recall.supersession import reference_path_key, resolve_supersession_graph, supersession_rows_sql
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


def _carry_effective_targets(source: str, metadata: dict[str, Any], standing: SupersessionStanding) -> None:
    """Keep already effective targets and their original approval dates across staged revisions."""
    local = standing_of([(source, metadata)])[source]
    effective = {reference_path_key(target) for target in local.effective}
    carried = tuple(
        (target, when) for target, when in standing.approved_at if reference_path_key(target) not in effective
    )
    hold_unapproved(metadata, SupersessionStanding(
        effective=(*local.effective, *standing.effective), approved_at=(*local.approved_at, *carried),
    ), hold_new=True)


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
        """Refresh exact approvals and staged supersession standing under the tenant lock."""
        pending = [chunk for chunk in chunks if held_targets(chunk.metadata)]
        if not pending:
            return False
        staged_sources = sorted({chunk.source for chunk in pending if in_upload_staging(chunk.source, self.tenant_id)})
        standing = standing_of(self._reviewable_supersession_rows(conn, staged_sources))
        approved = self._supersession_approvals_since_hold(
            conn, sorted({chunk.source for chunk in pending}), hold_revision,
        )
        updates = []
        for chunk in pending:
            revision = chunk.metadata.get("content_hash")
            if revision is not None and not isinstance(revision, str):
                continue
            before = dict(chunk.metadata)
            approval = approved.get((chunk.source, revision, held_targets(chunk.metadata)))
            if approval is not None:
                approve_in(chunk.metadata, *approval)
            current = standing.get(chunk.source)
            if current is not None and current.effective:
                _carry_effective_targets(chunk.source, chunk.metadata, current)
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
    ) -> dict[tuple[str, str | None, tuple[str, ...]], tuple[HeldSupersession, datetime]]:
        # A build produced before the watermark was added can still use current standing.
        if type(hold_revision) is not int or hold_revision < 0:
            return {}
        approved: dict[tuple[str, str | None, tuple[str, ...]], tuple[HeldSupersession, datetime]] = {}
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
                claim = HeldSupersession(source, file, tuple(targets), revision)
                approved[(claim.source, claim.revision, claim.targets)] = (claim, approved_at)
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
        if not sources:
            return []
        return conn.execute(
            "SELECT c.source_uri, c.metadata FROM recall_chunks_v1 AS c "
            "JOIN recall_generations AS g "
            "  ON g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id "
            "WHERE c.tenant_id = %s AND g.state IN ('active', 'ready') AND c.source_uri = ANY(%s)",
            (self.tenant_id, list(sources)),
        ).fetchall()

    def _hold_staged_supersession(self, generation_id: str) -> int:
        """Hold what the uploads of this build declare and no person approved
        (`recall.supersession_hold`), for rows built from text and rows reused alike.

        A build has no write channel, so the upload path decides, and what is in effect already is
        read from the active and READY generations. The tenant lock orders this with an approval:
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
            rows = self._reviewable_supersession_rows(conn, sources)
            absent = sorted(set(sources) - {str(source) for source, _metadata in rows})
            standing = standing_of(rows, pg_records(conn, self.tenant_id, "recall_chunks_v1", absent))
            for chunk_id, source, metadata in staged:
                before = dict(metadata)
                hold_unapproved(metadata, standing.get(source, SupersessionStanding()), hold_new=True)
                if metadata != before:
                    conn.execute(
                        "UPDATE recall_chunks_v1 SET metadata = %s "
                        "WHERE tenant_id = %s AND generation_id = %s AND chunk_id = %s",
                        (Jsonb(metadata), self.tenant_id, generation_id, chunk_id),
                    )
            return hold_revision

    def held_supersessions(self) -> list[HeldSupersession]:
        """The declarations held in the active generation, and in a READY one an upload has built
        and nobody has promoted yet, which is where a new upload's declaration waits first."""
        with self._connect() as conn:
            return held_claims(conn.execute(
                _REVIEWABLE_HELD_SUPERSESSIONS_SQL, (self.tenant_id,),
            ).fetchall())

    def approve_supersession(self, claim: HeldSupersession) -> None:
        """Approve a declaration held as shown in an active or READY generation.

        Update its matching stable rows and graphs in one transaction. Validation handles
        approvals that arrive during a build.
        """
        with self._connect() as conn, conn.transaction():
            self._source_lock(conn, self.tenant_id, claim.source)
            self._lock_tenant_state(conn)
            reviewable = held_claims(conn.execute(
                _REVIEWABLE_HELD_SUPERSESSIONS_SQL + " AND c.source_uri = %s",
                (self.tenant_id, claim.source),
            ).fetchall())
            if not any(
                held.revision == claim.revision and held.targets == claim.targets for held in reviewable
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
                generation_ids=list(generations), approved_at=approved_at,
            )
            changed_generations = {str(generation_id) for generation_id, _chunk_id in changed}
            ready_ids = [generation_id for generation_id, state in generations.items() if state == "ready"]
            changed_generations.update(self._carry_approval_to_ready(conn, ready_ids, claim, approved_at))
            for generation_id in sorted(changed_generations):
                self._rebuild_graph(conn, generation_id)

    def _carry_approval_to_ready(
        self, conn: psycopg.Connection, ready_ids: Sequence[str], claim: HeldSupersession, approved_at: datetime,
    ) -> set[str]:
        """Carry newly effective targets into locked READY rows for the staged source."""
        if not ready_ids or not in_upload_staging(claim.source, self.tenant_id):
            return set()
        standing = SupersessionStanding(
            effective=claim.targets, approved_at=tuple((target, approved_at) for target in claim.targets),
        )
        changed = set()
        for generation_id, chunk_id, metadata in conn.execute(
            "SELECT generation_id, chunk_id, metadata FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND source_uri = %s AND generation_id = ANY(%s) "
            f"AND metadata ? '{SUPERSEDES_HELD_KEY}' FOR UPDATE",
            (self.tenant_id, claim.source, list(ready_ids)),
        ).fetchall():
            before = dict(metadata)
            _carry_effective_targets(claim.source, metadata, standing)
            if metadata != before:
                conn.execute(
                    "UPDATE recall_chunks_v1 SET metadata = %s "
                    "WHERE tenant_id = %s AND generation_id = %s AND chunk_id = %s",
                    (Jsonb(metadata), self.tenant_id, generation_id, chunk_id),
                )
                changed.add(str(generation_id))
        return changed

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
