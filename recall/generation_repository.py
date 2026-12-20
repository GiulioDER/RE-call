"""PostgreSQL generation records, locks and source operations."""

from __future__ import annotations

import os
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from recall.generation_lifecycle import GenerationState
from recall.generation_retention import GenerationRetentionMixin
from recall.generation_types import (
    GenerationNotFound, GenerationRecord, NoActiveGeneration, _new_id,
)
from recall.store_sparse import _sparse_scrub_statement, _sparse_sidecar_exists

if TYPE_CHECKING:
    from recall.calibration_v2 import CalibrationArtifactV2


def _record(row: tuple[Any, ...]) -> GenerationRecord:
    return GenerationRecord(
        tenant_id=str(row[0]),
        generation_id=str(row[1]),
        state=GenerationState(str(row[2])),
        pipeline_fingerprint=str(row[3]),
        corpus_fingerprint=str(row[4]),
        manifest_digest=str(row[5]),
        corpus_version=str(row[6]),
        parent_generation_id=str(row[7]) if row[7] else None,
        failure_reason=str(row[8]) if row[8] else None,
        created_at=row[9],
        activated_at=row[10],
        retired_at=row[11],
    )


_GENERATION_COLUMNS = (
    "tenant_id, generation_id, state, pipeline_fingerprint, corpus_fingerprint, "
    "manifest_digest, corpus_version, parent_generation_id, failure_reason, created_at, "
    "activated_at, retired_at"
)


class GenerationRepository(GenerationRetentionMixin):
    """Read and maintain a tenant's generation data."""


    def __init__(
        self,
        dsn: str,
        tenant_id: str,
        *,
        actor: str = "recall-cli",
        environment: str | None = None,
        serving_environment: str | None = None,
    ) -> None:
        if not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        self._dsn = dsn
        self.tenant_id = tenant_id
        self.actor = actor
        # Stripped, as `recall.runtime_route` strips it: a padded "production " was production to
        # the serving route and an unnamed error here (CCA ENV-006). An empty value stays refused,
        # as the route refuses it: reading it as development would switch off certification on
        # promote.
        raw_environment = environment or os.environ.get("RECALL_ENV", "development")
        self.environment = raw_environment.strip().lower()
        if self.environment not in {"development", "test", "production"}:
            raise ValueError(
                f"environment (RECALL_ENV) must be development, test, or production, "
                f"got {raw_environment!r}"
            )
        self.serving_environment = (serving_environment or self.environment).strip().lower()
        if self.serving_environment not in {"development", "test", "production"}:
            raise ValueError(
                f"serving_environment must be development, test, or production, "
                f"got {serving_environment!r}"
            )

    @property
    def certification_required(self) -> bool:
        return self.serving_environment == "production"

    @property
    def dsn(self) -> str:
        return self._dsn

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self._dsn, autocommit=True, connect_timeout=10) as conn:
            register_vector(conn)
            conn.execute(
                "SELECT set_config('recall.tenant_id', %s, false)", (self.tenant_id,)
            )
            yield conn

    def _audit(
        self,
        conn: psycopg.Connection,
        event_type: str,
        *,
        generation_id: str | None = None,
        source_uri: str | None = None,
        payload: Mapping[str, Any] | None = None,
        event_id: str | None = None,
    ) -> str:
        event_id = event_id or _new_id("evt")
        conn.execute(
            "INSERT INTO recall_audit_events "
            "(tenant_id, event_id, event_type, actor, generation_id, source_uri, payload) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (
                self.tenant_id,
                event_id,
                event_type,
                self.actor,
                generation_id,
                source_uri,
                Jsonb(dict(payload or {})),
            ),
        )
        return event_id

    def _lock_tenant_state(self, conn: psycopg.Connection) -> tuple[Any, ...] | None:
        """Lock and read this tenant's (active, previous) generation pointers.

        One statement for abandon, promote, rollback, forget and gc, because the row lock is what
        keeps the active and previous generations from being abandoned or collected while a
        promotion or rollback moves them; a copy that lost FOR UPDATE would reopen that race
        (CCA CODE-020).
        """
        return conn.execute(
            "SELECT active_generation_id, previous_generation_id "
            "FROM recall_tenant_state WHERE tenant_id = %s FOR UPDATE",
            (self.tenant_id,),
        ).fetchone()

    def _require_generation(
        self, conn: psycopg.Connection, generation_id: str, *, lock: bool = False
    ) -> GenerationRecord:
        suffix = " FOR UPDATE" if lock else ""
        row = conn.execute(
            f"SELECT {_GENERATION_COLUMNS} FROM recall_generations "
            f"WHERE tenant_id = %s AND generation_id = %s{suffix}",
            (self.tenant_id, generation_id),
        ).fetchone()
        if row is None:
            raise GenerationNotFound(
                f"generation {generation_id!r} does not exist for tenant {self.tenant_id!r}"
            )
        return _record(row)

    def get(self, generation_id: str) -> GenerationRecord:
        with self._connect() as conn:
            return self._require_generation(conn, generation_id)

    def list_generations(self) -> tuple[GenerationRecord, ...]:
        with self._connect() as conn:
            return self._list_generations(conn)

    def _list_generations(self, conn: psycopg.Connection) -> tuple[GenerationRecord, ...]:
        rows = conn.execute(
            f"SELECT {_GENERATION_COLUMNS} FROM recall_generations "
            "WHERE tenant_id = %s ORDER BY created_at DESC, generation_id",
            (self.tenant_id,),
        ).fetchall()
        return tuple(_record(row) for row in rows)

    def rescue_prune_snapshot(self) -> tuple[tuple[GenerationRecord, ...], set[str], set[str]]:
        """Read the generation records, protected pointers and collected IDs from one snapshot."""
        with self._connect() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            state = conn.execute(
                "SELECT active_generation_id, previous_generation_id "
                "FROM recall_tenant_state WHERE tenant_id = %s",
                (self.tenant_id,),
            ).fetchone()
            protected = {str(generation_id) for generation_id in (state or ()) if generation_id}
            return self._list_generations(conn), protected, self._collected_ids(conn)

    @staticmethod
    def _source_lock(conn: psycopg.Connection, tenant_id: str, source_uri: str) -> None:
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (f"{tenant_id}\x1f{source_uri}",),
        )

    def tombstoned_sources(self, sources: Collection[str]) -> set[str]:
        """Which of these source URIs have a committed erasure for this tenant."""
        if not sources:
            return set()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source_uri FROM recall_source_tombstones WHERE tenant_id = %s AND source_uri = ANY(%s)",
                (self.tenant_id, sorted(sources)),
            ).fetchall()
        return {str(row[0]) for row in rows}

    def _scrub_sparse_rows(
        self, conn: psycopg.Connection, chunk_ids: list[str], chunk_table: str = "recall_chunks_v1"
    ) -> None:
        """Remove the learned sparse sidecars of `chunk_table`'s chunks in this transaction."""
        if not chunk_ids or not _sparse_sidecar_exists(conn):
            return
        conn.execute(
            _sparse_scrub_statement(psycopg.sql.SQL("= ANY(%s)")),
            (self.tenant_id, chunk_table, chunk_ids),
        )

    def calibration_status_for(
        self, generation_id: str, *, conn: psycopg.Connection | None = None
    ) -> str:
        status, _ = self._advisory_calibration_for(generation_id, conn=conn)
        return status

    def _advisory_calibration_for(
        self, generation_id: str, *, conn: psycopg.Connection | None = None
    ) -> tuple[str, CalibrationArtifactV2 | None]:
        from recall.calibration_v2 import CalibrationRepository

        repository = CalibrationRepository(self._dsn, self.tenant_id, actor=self.actor)
        try:
            if conn is None:
                resolution = repository.resolve(generation_id)
            else:
                # A failed SELECT aborts PostgreSQL's whole transaction. The status is
                # advisory during rollback, so isolate the read in a savepoint and keep the
                # recovery update usable when a partially migrated install makes it fail.
                with conn.transaction():
                    resolution = repository.resolve_within(conn, generation_id)
            return str(resolution.status.value), resolution.artifact
        except Exception:  # noqa: BLE001  # BROAD-CATCH: fail-open
            return "unknown", None

    def active_generation_id(self) -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT active_generation_id FROM recall_tenant_state WHERE tenant_id = %s",
                (self.tenant_id,),
            ).fetchone()
        if not row or not row[0]:
            raise NoActiveGeneration(f"tenant {self.tenant_id!r} has no active generation")
        return str(row[0])

    def previous_generation_id(self) -> str | None:
        """The generation `rollback` would restore, or None when there is none."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT previous_generation_id FROM recall_tenant_state WHERE tenant_id = %s",
                (self.tenant_id,),
            ).fetchone()
        return str(row[0]) if row and row[0] else None
