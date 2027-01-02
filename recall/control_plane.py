"""Versioned generation routing and durable shadow migration coordination."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from typing import Literal
from typing import TYPE_CHECKING
import threading

import psycopg
from recall.db_constants import libpq_connect_timeout
from recall.errors import RecallError
from recall.index_lock import ConcurrentIndex, single_writer
from recall.observability import get_logger
from recall.sql_identifiers import _TABLE_NAME, validate_table_name  # noqa: F401  # re-exported

if TYPE_CHECKING:
    from recall.store import PgVectorStore

_log = get_logger(__name__)

GenerationState = Literal["building", "ready", "active", "retired", "failed"]
EventKind = Literal["index", "forget"]
_PendingSourceCheck = Callable[[str, Mapping[str, object]], bool]


def _authorized_pending_sources(
    payload: Mapping[str, object], candidates: set[str], allows: _PendingSourceCheck,
) -> set[str]:
    """Require authorization evidence from every copy of a pending-only identity in this event."""
    approved: set[str] = set()
    refused: set[str] = set()
    for key in ("active_chunks", "chunks"):
        records = payload.get(key)
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            source, metadata = record.get("source"), record.get("metadata")
            if not isinstance(source, str) or source not in candidates:
                continue
            if isinstance(metadata, dict) and allows(source, metadata):
                approved.add(source)
            else:
                refused.add(source)
    return approved - refused

def _scrub_pending_payload(payload: dict[str, object], erased: set[str]) -> dict[str, object] | None:
    declared = payload.get("sources")
    declared_list = [str(s) for s in declared] if isinstance(declared, list) else []
    present = set(declared_list)
    scrubbed = dict(payload)
    for key in ("active_chunks", "chunks"):
        records = payload.get(key)
        if not isinstance(records, list):
            continue
        kept = []
        for record in records:
            if isinstance(record, dict) and "source" in record:
                source = str(record["source"])
                present.add(source)
                if source in erased:
                    continue
            kept.append(record)
        scrubbed[key] = kept
    if not present & erased:
        return None
    remaining = [s for s in declared_list if s not in erased]
    remaining.extend(sorted(present - erased - set(remaining)))
    scrubbed["sources"] = remaining
    return scrubbed


#: States a generation may be in and still back a served request. `retired` and `failed` are
#: excluded deliberately: `docs/ENTERPRISE_RETRIEVAL.md` requires that no request ever name a
#: retired table, and a `failed` generation is one whose DDL did not finish.
SERVABLE_STATES: frozenset[str] = frozenset({"building", "ready", "active"})

#: The ACTIVE slot is narrower, and it is derived from `set_route`'s own gate rather than
#: restated: a route may only be pointed at a `ready` or `active` generation, so serving one
#: that is still `building` would be wider than the write path that created the route.
#: `building` remains servable for the SHADOW slot, where a dual write opens a generation that
#: is by definition still being built.
SERVABLE_ACTIVE_STATES: frozenset[str] = frozenset({"ready", "active"})

#: Advisory lock name for the control-plane ledger. Deliberately NOT `recall/schema.py`'s
#: `MIGRATION_LOCK_NAME`: the two ledgers are separate on purpose (see `docs/MIGRATIONS.md`), and
#: sharing one lock would make a chunk-table migration and a control-plane bootstrap block each
#: other for no reason. Separate ledger, separate lock, both locked.
CONTROL_PLANE_LOCK_NAME = "recall-control-plane-migrations-v1"

#: Tenant outbox operations share this PostgreSQL advisory lock across connections.
OUTBOX_LOCK_PREFIX = "recall-outbox-v1"

@dataclass(frozen=True)
class IndexGeneration:
    generation_id: str
    physical_table: str
    embedding_profile: str
    dimension: int
    state: GenerationState
    chunk_count: int
    source_count: int
    created_at: datetime
    ready_at: datetime | None


@dataclass(frozen=True)
class TenantRoute:
    tenant_id: str
    active: IndexGeneration
    shadow: IndexGeneration | None
    updated_at: datetime


@dataclass(frozen=True)
class MigrationEvent:
    sequence_id: int
    tenant_id: str
    operation_id: str
    operation_kind: EventKind
    status: str
    payload: dict[str, object] | None
    active_count: int
    shadow_count: int


class ConcurrentControlPlaneMigrator(RuntimeError, RecallError):
    """Another process holds the control-plane migration advisory lock."""


class ConcurrentOutboxDrain(RuntimeError, RecallError):
    """Another process is replaying or scrubbing this tenant's migration outbox."""


@dataclass(frozen=True)
class ControlPlaneLedgerState:
    """What `recall_schema_versions` says, against what this package ships."""

    ledger_present: bool
    missing: tuple[int, ...]
    unknown: tuple[int, ...]
    checksum_mismatches: tuple[int, ...]

    @property
    def current(self) -> bool:
        """Whether this database's control plane is safe to serve against.

        `unknown` is deliberately NOT a failure. A database carrying migrations this package does
        not ship means the DATABASE IS AHEAD, which is the normal and intended state during a
        staged rollout and after an application rollback: migrate first, then roll the code.
        Treating it as fatal would mean a forward migration bricks every replica still running the
        previous release, turning a routine rollback into an outage. `missing` and
        `checksum_mismatches` stay fatal, because those mean the code expects schema the database
        does not have, or that committed bytes changed under it.
        """
        return self.ledger_present and not self.missing and not self.checksum_mismatches

    @property
    def ahead(self) -> bool:
        """The database has migrations this package does not ship. Degraded, not fatal."""
        return bool(self.unknown)

    def describe(self) -> str:
        if not self.ledger_present:
            return "control plane ledger recall_schema_versions is absent"
        parts = []
        if self.missing:
            parts.append(f"missing migrations {list(self.missing)}")
        if self.unknown:
            parts.append(f"unknown migrations {list(self.unknown)}")
        if self.checksum_mismatches:
            parts.append(f"checksum mismatch on {list(self.checksum_mismatches)}")
        return "control plane ledger is current" if not parts else "; ".join(parts)


@dataclass(frozen=True)
class ControlPlaneStatus:
    generations: list[IndexGeneration]
    invalid_generations: list[tuple[str, str, str]]
    ledger: ControlPlaneLedgerState
    route: dict[str, str | None] | None
    pending_event_count: int | None


class ControlPlane:
    """Small PostgreSQL control plane. Runtime calls are always tenant scoped."""

    def __init__(
        self, dsn: str, *, connect_timeout_s: float = 10, statement_timeout_ms: int | None = None
    ) -> None:
        if statement_timeout_ms is not None and statement_timeout_ms < 1:
            raise ValueError("statement_timeout_ms must be positive")
        self._dsn = dsn
        self._connect_timeout_s = libpq_connect_timeout(connect_timeout_s)
        self._statement_timeout_ms = statement_timeout_ms

    def _connect(self) -> "psycopg.Connection":
        conn = psycopg.connect(
            self._dsn, autocommit=True, connect_timeout=self._connect_timeout_s
        )
        if self._statement_timeout_ms is None:
            return conn
        try:
            conn.execute(f"SET statement_timeout = {int(self._statement_timeout_ms)}")
        except BaseException:  # BROAD-CATCH: cleanup-only
            conn.close()
            raise
        return conn

    def watch_routes(
        self, callback: Callable[[str], None], stop: threading.Event
    ) -> None:
        """Deliver route invalidations through LISTEN, reconnecting after transient failures."""
        while not stop.is_set():
            try:
                with self._connect() as conn:
                    conn.execute("LISTEN recall_route_changed")
                    while not stop.is_set():
                        for notification in conn.notifies(timeout=5.0, stop_after=1):
                            callback(notification.payload)
            except psycopg.Error:
                stop.wait(1.0)

    @staticmethod
    def _set_tenant(conn: "psycopg.Connection", tenant: str) -> None:
        if not tenant or not tenant.strip():
            raise ValueError("tenant must be non-empty")
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))

    @staticmethod
    def _outbox_lock_key(tenant: str) -> str:
        return f"{OUTBOX_LOCK_PREFIX}:{tenant}"

    @staticmethod
    @lru_cache(maxsize=1)
    def bundled_migrations() -> tuple[tuple[int, str, str], ...]:
        """`(version, sql, sha256)` for every control-plane migration shipped in this package."""
        directory = Path(__file__).with_name("sql")
        bundled: list[tuple[int, str, str]] = []
        for path in sorted(directory.glob("[0-9][0-9][0-9]_*.sql")):
            sql = path.read_text(encoding="utf-8")
            bundled.append(
                (int(path.name.split("_", 1)[0]), sql, hashlib.sha256(sql.encode("utf-8")).hexdigest())
            )
        return tuple(bundled)

    def apply_migrations(self) -> None:
        """Apply checked, immutable SQL migrations using the caller's migration role.

        Serialised by a PostgreSQL advisory lock, for the same reason `recall schema apply` takes
        one: two `recall-enterprise migrate` jobs against one database otherwise interleave, and
        `CREATE TABLE IF NOT EXISTS` plus a ledger `INSERT` is not atomic across sessions. The
        loser raises rather than waiting, because the winner is doing the identical work and the
        caller wants to know a second migrator existed.
        """
        with self._connect() as conn:
            lock = conn.execute(
                "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (CONTROL_PLANE_LOCK_NAME,)
            ).fetchone()
            if not lock or not lock[0]:
                raise ConcurrentControlPlaneMigrator(
                    "another recall-enterprise migrate is already running against this database"
                )
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS recall_schema_versions ("
                    "version integer PRIMARY KEY, checksum text NOT NULL, "
                    "applied_at timestamptz NOT NULL DEFAULT now())"
                )
                for version, sql, checksum in self.bundled_migrations():
                    row = conn.execute(
                        "SELECT checksum FROM recall_schema_versions WHERE version = %s",
                        (version,),
                    ).fetchone()
                    if row is not None:
                        if row[0] != checksum:
                            raise RuntimeError(f"migration {version} checksum does not match")
                        continue
                    with conn.transaction():
                        conn.execute(sql)
                        conn.execute(
                            "INSERT INTO recall_schema_versions(version, checksum) "
                            "VALUES (%s, %s)",
                            (version, checksum),
                        )
            finally:
                conn.execute(
                    "SELECT pg_advisory_unlock(hashtextextended(%s, 0))",
                    (CONTROL_PLANE_LOCK_NAME,),
                )

    def ledger_state(self) -> "ControlPlaneLedgerState":
        """Compare the shipped control-plane migrations against what this database recorded.

        Read-only, and deliberately separate from `recall.schema.check_schema`: that one covers
        `recall_schema_migrations` (per chunk table), this one covers `recall_schema_versions`
        (database-global). Enterprise readiness checks BOTH, because a process whose control plane
        is behind routes requests using a schema it has not verified.
        """
        with self._connect() as conn:
            return self._ledger_state(conn)

    def _ledger_state(self, conn: "psycopg.Connection") -> ControlPlaneLedgerState:
        bundled = {version: checksum for version, _sql, checksum in self.bundled_migrations()}
        present = conn.execute("SELECT to_regclass('recall_schema_versions')").fetchone()
        if not present or present[0] is None:
            return ControlPlaneLedgerState(
                ledger_present=False,
                missing=tuple(sorted(bundled)),
                unknown=(),
                checksum_mismatches=(),
            )
        recorded = {
            int(version): str(checksum)
            for version, checksum in conn.execute(
                "SELECT version, checksum FROM recall_schema_versions"
            ).fetchall()
        }
        return ControlPlaneLedgerState(
            ledger_present=True,
            missing=tuple(sorted(set(bundled) - set(recorded))),
            unknown=tuple(sorted(set(recorded) - set(bundled))),
            checksum_mismatches=tuple(
                sorted(v for v in set(bundled) & set(recorded) if bundled[v] != recorded[v])
            ),
        )

    def status_snapshot(self, tenant: str | None) -> ControlPlaneStatus:
        """Read the status report from one database snapshot."""
        with self._connect() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            generations, invalid = self._generation_registry(conn)
            ledger = self._ledger_state(conn)
            route = None
            pending_event_count = None
            if tenant:
                self._set_tenant(conn, tenant)
                route = self._route_summary(conn, tenant)
                pending_event_count = self._pending_count(conn, tenant)
        return ControlPlaneStatus(generations, invalid, ledger, route, pending_event_count)

    def check_readiness(self) -> None:
        """Verify the shared control plane once, without opening a tenant store."""
        ledger = self.ledger_state()
        if not ledger.current:
            raise RuntimeError(f"control plane schema is not current: {ledger.describe()}")

    def register_generation(
        self,
        generation_id: str,
        physical_table: str,
        embedding_profile: str,
        dimension: int,
        state: GenerationState = "building",
    ) -> None:
        validate_table_name(physical_table)
        if not generation_id or not embedding_profile or dimension < 1:
            raise ValueError("generation identity, profile, and dimension are required")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO recall_index_generations "
                "(generation_id, physical_table, embedding_profile, dimension, state) "
                "VALUES (%s, %s, %s, %s, %s)",
                (generation_id, physical_table, embedding_profile, dimension, state),
            )

    def set_generation_state(
        self,
        generation_id: str,
        state: GenerationState,
        *,
        chunk_count: int | None = None,
        source_count: int | None = None,
    ) -> None:
        if ((chunk_count is not None and chunk_count < 0)
                or (source_count is not None and source_count < 0)):
            raise ValueError("generation counts cannot be negative")
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE recall_index_generations SET state = %s, "
                "chunk_count = COALESCE(%s, chunk_count), source_count = COALESCE(%s, source_count), "
                "ready_at = CASE WHEN %s = 'ready' THEN now() ELSE ready_at END, "
                "retired_at = CASE WHEN %s = 'retired' THEN now() ELSE retired_at END "
                "WHERE generation_id = %s RETURNING generation_id",
                (state, chunk_count, source_count, state, state, generation_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown generation: {generation_id}")

    @staticmethod
    def _generation(row: tuple) -> IndexGeneration:
        return IndexGeneration(
            generation_id=row[0], physical_table=validate_table_name(row[1]),
            embedding_profile=row[2], dimension=row[3], state=row[4],
            chunk_count=row[5], source_count=row[6], created_at=row[7], ready_at=row[8],
        )

    _GENERATION_COLUMNS = (
        "generation_id, physical_table, embedding_profile, dimension, state, "
        "chunk_count, source_count, created_at, ready_at"
    )

    def generation(self, generation_id: str) -> IndexGeneration | None:
        """One validated registry row, or None. The ONLY sanctioned source of a physical table."""
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {self._GENERATION_COLUMNS} FROM recall_index_generations "
                "WHERE generation_id = %s",
                (generation_id,),
            ).fetchone()
        return None if row is None else self._generation(tuple(row))

    def generations(self) -> list[IndexGeneration]:
        """Every VALID registry row, oldest first. `recall_index_generations` is not tenant scoped.

        Invalid rows are skipped here and reported by `invalid_generations`, deliberately. The
        identifier allowlist validates on the way OUT, so a row written under the older, weaker
        `str.isidentifier()` rule raises when it is read. Letting that escape from here made the
        one command an operator would reach for to FIND the bad row (`recall-enterprise status`)
        the command that crashes on it. A diagnostic that dies on the thing it diagnoses is not a
        diagnostic. Serving still refuses: `route()` validates the routed rows and is unchanged.
        """
        valid, _invalid = self.generation_registry()
        return valid

    def invalid_generations(self) -> list[tuple[str, str, str]]:
        """`(generation_id, physical_table, reason)` for rows the allowlist would reject.

        The upgrade preflight. A deployment carrying such a row will fail to serve that tenant
        after this change, and the operator needs to see WHICH row before that happens.
        """
        _valid, invalid = self.generation_registry()
        return invalid

    def generation_registry(self) -> tuple[list[IndexGeneration], list[tuple[str, str, str]]]:
        """Read valid generations and invalid rows from one registry scan."""
        with self._connect() as conn:
            return self._generation_registry(conn)

    def _generation_registry(
        self, conn: "psycopg.Connection"
    ) -> tuple[list[IndexGeneration], list[tuple[str, str, str]]]:
        rows = conn.execute(
            f"SELECT {self._GENERATION_COLUMNS} FROM recall_index_generations "
            "ORDER BY created_at, generation_id"
        ).fetchall()
        valid: list[IndexGeneration] = []
        invalid: list[tuple[str, str, str]] = []
        for row in rows:
            try:
                valid.append(self._generation(tuple(row)))
            except ValueError as exc:
                invalid.append((str(row[0]), str(row[1]), str(exc)))
        return valid, invalid

    def retire_generation(self, generation_id: str, tenant: str) -> None:
        """Refuse retirement while `tenant` routes to the generation or has pending events for it.

        Scoped to ONE tenant on purpose. `recall_tenant_routes` carries FORCE row level security
        and the migration role is neither superuser nor `BYPASSRLS`, so no caller can enumerate
        every tenant's routes to prove a generation is globally unrouted. Rather than weaken the
        isolation model to make a convenient check possible, the operator names the tenant they
        are retiring for, and the *serving* path refuses a retired generation independently
        (`SERVABLE_STATES`, enforced in `recall_mcp.stores.StoreRegistry`). That second guard is
        the one that actually protects a request; this one is here to stop the obvious mistake.
        """
        with self._outbox_session(tenant) as conn, conn.transaction():
            row = conn.execute(
                "SELECT active_generation, shadow_generation FROM recall_tenant_routes "
                "WHERE tenant_id = %s FOR UPDATE",
                (tenant,),
            ).fetchone()
            if row is None:
                # The refusal is the whole point of naming a tenant, so an absent route must not
                # be the quiet path through it. A mistyped `--tenant` otherwise retired the
                # generation unconditionally and still printed success.
                raise KeyError(
                    f"tenant {tenant!r} has no route in this control plane; refusing to confirm "
                    f"retirement of {generation_id!r} against a tenant it cannot check"
                )
            if generation_id in {row[0], row[1]}:
                role = "active" if generation_id == row[0] else "shadow"
                raise RuntimeError(
                    f"refusing to retire {generation_id!r}: it is tenant {tenant!r}'s {role} "
                    f"generation. Route the tenant elsewhere first."
                )
            if generation_id in self._pending_event_generations(conn, tenant):
                raise RuntimeError(
                    f"refusing to retire {generation_id!r}: tenant {tenant!r} has pending migration "
                    "events for it. Replay those events before retiring the generation."
                )
            updated = conn.execute(
                "UPDATE recall_index_generations SET state = 'retired', retired_at = now() "
                "WHERE generation_id = %s RETURNING generation_id",
                (generation_id,),
            ).fetchone()
            if updated is None:
                raise KeyError(f"unknown generation: {generation_id}")
            # Generation state is global, so invalidate every tenant's cached route. An empty
            # payload carries no tenant data and cannot name a provisioned tenant.
            conn.execute("SELECT pg_notify('recall_route_changed', '')")

    def erase_sources_from_pending(self, tenant: str, sources: list[str]) -> int:
        """Scrub erased sources out of pending outbox payloads. Returns events changed.

        Erasure previously stopped at the chunk tables, and a pending migration event's payload
        holds the full text and the vectors of every chunk in the batch
        (`recall/index.py::Indexer._flush`). A tenant who invoked their right to erasure while an
        index event was pending kept their text in `recall_migration_events.payload` until an
        unrelated replay happened to complete it, and a replay that DID run would have written the
        erased text back into both generations.

        Scrubbing rather than discarding, because one event covers a batch of sources and only
        some of them are being erased. When nothing is left to replay the event is completed with
        a zero shadow count: its work is genuinely void, and leaving it pending would block
        `cutover` forever for an operation that must never be replayed.
        """
        if not sources:
            return 0
        with self.erasure_session(tenant) as scrub:
            return scrub(sources)

    @contextmanager
    def _outbox_session(
        self, tenant: str, *, wait: bool = True
    ) -> Iterator["psycopg.Connection"]:
        """Hold the tenant outbox lock until this session closes."""
        params = (self._outbox_lock_key(tenant),)
        with self._connect() as conn:
            self._set_tenant(conn, tenant)
            if wait:
                conn.execute("SET lock_timeout = '30s'")
                conn.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", params)
            else:
                got = conn.execute(
                    "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", params
                ).fetchone()
                if not got or not got[0]:
                    raise ConcurrentOutboxDrain(
                        f"another operation is working tenant {tenant!r}'s outbox"
                    )
            yield conn

    @contextmanager
    def erasure_session(
        self,
        tenant: str,
        *,
        counted_operations: set[str] | None = None,
        pending_addresses: Collection[str] = (),
        allows_pending: _PendingSourceCheck | None = None,
    ) -> Iterator[Callable[[list[str]], int]]:
        """Hold outbox exclusion across erasure and count new scrubs against the optional request set."""
        with self._outbox_session(tenant) as conn:
            def scrub(sources: list[str]) -> int:
                erased = set(sources)
                pending = set(pending_addresses) - erased if allows_pending is not None else set()
                if pending:
                    changed_operations = self._scrub_locked(
                        conn, tenant, erased, pending=pending, allows_pending=allows_pending,
                    )
                elif erased:
                    changed_operations = self._scrub_locked(conn, tenant, erased)
                else:
                    return 0
                if counted_operations is None:
                    return len(changed_operations)
                newly_counted = len(changed_operations - counted_operations)
                counted_operations.update(changed_operations)
                return newly_counted

            yield scrub

    def _scrub_locked(
        self,
        conn: "psycopg.Connection",
        tenant: str,
        erased: set[str],
        *,
        pending: set[str] | None = None,
        allows_pending: _PendingSourceCheck | None = None,
    ) -> set[str]:
        """Return the operation IDs changed by the committed scrub."""
        changed_operations: set[str] = set()
        candidates = sorted(erased | (pending or set()))
        # Generation-tenant forget also runs on installations without an enterprise outbox.
        outbox = conn.execute("SELECT to_regclass('recall_migration_events')").fetchone()
        if outbox is None or outbox[0] is None:
            return changed_operations
        with conn.transaction():
            self._set_tenant(conn, tenant)
            # Filtered SERVER SIDE. The payload of one event carries every chunk's text AND its
            # embedding for a batch of up to DEFAULT_BATCH_CHUNKS, which is megabytes; pulling
            # every pending payload back to filter in Python put that on the forget request path
            # even when nothing matched. `jsonb_exists_any` is the function spelling of `?|`,
            # used to keep the `?` out of a psycopg query string.
            rows = conn.execute(
                "SELECT operation_id, payload FROM recall_migration_events "
                "WHERE tenant_id = %s AND status = 'pending' "
                "AND (jsonb_exists_any(payload -> 'sources', %s) "
                # `payload -> 'sources' IS NULL` is NOT enough: jsonb null is not SQL
                # NULL, so `{"sources": null}` and a non-array `sources` were filtered out
                # server side and never reached the chunk-derived fallback below. Selecting
                # on the TYPE keeps the optimisation for well-formed arrays while letting
                # every malformed shape through to be scrubbed.
                "     OR jsonb_typeof(payload -> 'sources') IS DISTINCT FROM 'array' "
                # PostgreSQL JSON text can differ from replay's str() for non-string values.
                "     OR EXISTS (SELECT 1 FROM jsonb_array_elements("
                "         CASE WHEN jsonb_typeof(payload -> 'sources') = 'array' "
                "              THEN payload -> 'sources' ELSE '[]'::jsonb END) AS declared(value) "
                "         WHERE jsonb_typeof(declared.value) <> 'string') "
                "     OR EXISTS (SELECT 1 FROM jsonb_array_elements("
                "         CASE WHEN jsonb_typeof(payload -> 'active_chunks') = 'array' "
                "              THEN payload -> 'active_chunks' ELSE '[]'::jsonb END || "
                "         CASE WHEN jsonb_typeof(payload -> 'chunks') = 'array' "
                "              THEN payload -> 'chunks' ELSE '[]'::jsonb END) AS record "
                "         WHERE record ->> 'source' = ANY(%s) "
                "            OR jsonb_typeof(record -> 'source') <> 'string')) "
                "ORDER BY sequence_id FOR UPDATE",
                (tenant, candidates, candidates),
            ).fetchall()
            for operation_id, payload in rows:
                if not isinstance(payload, dict):
                    continue
                event_erased = (
                    erased | _authorized_pending_sources(payload, pending, allows_pending)
                    if pending and allows_pending is not None else erased
                )
                scrubbed = _scrub_pending_payload(payload, event_erased)
                if scrubbed is None:
                    continue
                if not scrubbed["sources"]:
                    # active_count goes to 0 with the payload. Leaving it at N would make a
                    # voided event byte-identical, in the retained audit record, to a shadow
                    # write that lost all N chunks.
                    conn.execute(
                        "UPDATE recall_migration_events SET status = 'complete', payload = NULL, "
                        "active_count = 0, shadow_count = 0, completed_at = NULL "
                        "WHERE tenant_id = %s AND operation_id = %s",
                        (tenant, operation_id),
                    )
                    changed_operations.add(operation_id)
                    continue
                surviving = scrubbed.get("active_chunks")
                if isinstance(surviving, list):
                    # Only when the payload HAS active chunks. Zeroing the count for a
                    # payload that never described any would be a value change dressed as
                    # a consistency fix.
                    conn.execute(
                        "UPDATE recall_migration_events SET payload = %s::jsonb, "
                        "active_count = %s "
                        "WHERE tenant_id = %s AND operation_id = %s",
                        (json.dumps(scrubbed), len(surviving), tenant, operation_id),
                    )
                else:
                    conn.execute(
                        "UPDATE recall_migration_events SET payload = %s::jsonb "
                        "WHERE tenant_id = %s AND operation_id = %s",
                        (json.dumps(scrubbed), tenant, operation_id),
                    )
                changed_operations.add(operation_id)
        return changed_operations

    def route(self, tenant: str) -> TenantRoute | None:
        with self._connect() as conn:
            self._set_tenant(conn, tenant)
            row = conn.execute(
                "SELECT r.tenant_id, r.updated_at, "
                "a.generation_id, a.physical_table, a.embedding_profile, a.dimension, a.state, "
                "a.chunk_count, a.source_count, a.created_at, a.ready_at, "
                "s.generation_id, s.physical_table, s.embedding_profile, s.dimension, s.state, "
                "s.chunk_count, s.source_count, s.created_at, s.ready_at "
                "FROM recall_tenant_routes r "
                "JOIN recall_index_generations a ON a.generation_id = r.active_generation "
                "LEFT JOIN recall_index_generations s ON s.generation_id = r.shadow_generation "
                "WHERE r.tenant_id = %s",
                (tenant,),
            ).fetchone()
        if row is None:
            return None
        active = self._generation(tuple(row[2:11]))
        shadow = self._generation(tuple(row[11:20])) if row[11] is not None else None
        return TenantRoute(row[0], active, shadow, row[1])

    def route_summary(self, tenant: str) -> dict[str, str | None] | None:
        """Read route metadata for diagnostics without resolving physical tables."""
        with self._connect() as conn:
            self._set_tenant(conn, tenant)
            return self._route_summary(conn, tenant)

    @staticmethod
    def _route_summary(conn: "psycopg.Connection", tenant: str) -> dict[str, str | None] | None:
        row = conn.execute(
            "SELECT active_generation, shadow_generation, updated_at "
            "FROM recall_tenant_routes WHERE tenant_id = %s",
            (tenant,),
        ).fetchone()
        if row is None:
            return None
        return {"active": row[0], "shadow": row[1], "updated_at": row[2].isoformat()}

    def set_route(
        self, tenant: str, active_generation: str, shadow_generation: str | None = None
    ) -> None:
        """Migration-role route update followed by a content-free notification."""
        if active_generation == shadow_generation:
            raise ValueError("the active and shadow generations must be distinct")
        before = self.route_summary(tenant)
        outgoing = before["active"] if before else None
        with (
            self._index_locks(tenant, outgoing, active_generation),
            self._outbox_session(tenant) as conn,
            conn.transaction(),
        ):
            state_rows = conn.execute(
                    "SELECT generation_id, state FROM recall_index_generations "
                    "WHERE generation_id = ANY(%s)",
                    ([value for value in (active_generation, shadow_generation) if value],),
                ).fetchall()
            states: dict[str, str] = {str(row[0]): str(row[1]) for row in state_rows}
            if states.get(active_generation) not in SERVABLE_ACTIVE_STATES:
                raise ValueError("active generation must be ready or active")
            if shadow_generation and states.get(shadow_generation) not in {"building", "ready"}:
                raise ValueError("shadow generation must be building or ready")
            routed = conn.execute(
                "SELECT active_generation FROM recall_tenant_routes WHERE tenant_id = %s", (tenant,)
            ).fetchone()
            if (routed[0] if routed else None) != outgoing:
                raise RuntimeError(
                    "set-route refused: the tenant route changed while this command waited; re-run"
                )
            if outgoing is not None and outgoing != active_generation:
                self._carry_supersession(conn, tenant, outgoing, active_generation)
            conn.execute(
                "INSERT INTO recall_tenant_routes "
                "(tenant_id, active_generation, shadow_generation) VALUES (%s, %s, %s) "
                "ON CONFLICT (tenant_id) DO UPDATE SET active_generation = EXCLUDED.active_generation, "
                "shadow_generation = EXCLUDED.shadow_generation, updated_at = now()",
                (tenant, active_generation, shadow_generation),
            )
            conn.execute("SELECT pg_notify('recall_route_changed', %s)", (tenant,))

    @contextmanager
    def _index_locks(self, tenant: str, outgoing: str | None, incoming: str) -> Iterator[None]:
        """Keep index runs off both tables of the carry, so none writes back standing it read before.

        Enter this before the outbox lock. A dual write run holds its table's index lock while it
        waits for the outbox lock, so the other order would leave each waiting for the other.
        """
        tables: tuple[str, ...] = ()
        if outgoing is not None and outgoing != incoming:
            with self._connect() as conn:
                tables = self._carry_tables(conn, outgoing, incoming)
        with ExitStack() as locks:
            for table in sorted(tables):
                corpus = SimpleNamespace(_dsn=self._dsn, _table=table, _tenant=tenant)
                try:
                    taken = locks.enter_context(single_writer(corpus, purpose="route change", env={}))
                except ConcurrentIndex as busy:
                    raise ConcurrentIndex(
                        f"the route of tenant {tenant!r} did not change: another process holds the "
                        f"index lock of {table}: {busy.holder}. Try again when it finishes.",
                        holder=busy.holder,
                    ) from None
                if not taken:
                    raise RuntimeError(
                        f"the route of tenant {tenant!r} did not change: the index lock of {table} "
                        "could not be taken without a DSN"
                    )
            yield

    @staticmethod
    def _carry_tables(
        conn: "psycopg.Connection", outgoing: str, incoming: str
    ) -> tuple[str, ...]:
        """The tables of both generations, in that order, or none unless both exist."""
        tables: dict[str, str] = dict(conn.execute(
            "SELECT generation_id, physical_table FROM recall_index_generations "
            "WHERE generation_id = ANY(%s) AND to_regclass(quote_ident(physical_table)) IS NOT NULL",
            ([outgoing, incoming],),
        ).fetchall())
        if outgoing not in tables or incoming not in tables:
            return ()
        return tables[outgoing], tables[incoming]

    @classmethod
    def _carry_supersession(
        cls, conn: "psycopg.Connection", tenant: str, outgoing: str, incoming: str
    ) -> None:
        """Keep the tenant's supersession standing when its active generation changes.

        A generation whose table is gone has nothing to carry, and losing one is a reason to
        re-route, so that does not refuse the route.
        """
        from recall.supersession_carry import carry_supersession_state

        if tables := cls._carry_tables(conn, outgoing, incoming):
            carry_supersession_state(conn, tenant, *tables)
        else:
            _log.warning(
                "the route change of tenant %r carried no supersession holds, approvals or removal "
                "records: the table of %r or of %r does not exist", tenant, outgoing, incoming,
            )

    def append_event(
        self,
        tenant: str,
        operation_id: str,
        operation_kind: EventKind,
        payload: dict[str, object],
        *,
        active_count: int = 0,
    ) -> int:
        """Append once by operation ID. Retries return the original ordered sequence."""
        with self._outbox_session(tenant) as conn:
            return self._append_event(conn, tenant, operation_id, operation_kind, payload, active_count)

    @staticmethod
    def _append_event(
        conn: "psycopg.Connection",
        tenant: str,
        operation_id: str,
        operation_kind: EventKind,
        payload: dict[str, object],
        active_count: int,
    ) -> int:
        row = conn.execute(
            "INSERT INTO recall_migration_events "
            "(tenant_id, operation_id, operation_kind, payload, active_count) "
            "VALUES (%s, %s, %s, %s::jsonb, %s) "
            "ON CONFLICT (tenant_id, operation_id) DO UPDATE SET operation_id = EXCLUDED.operation_id "
            "RETURNING sequence_id",
            (tenant, operation_id, operation_kind, json.dumps(payload), active_count),
        ).fetchone()
        assert row is not None
        return int(row[0])

    @contextmanager
    def index_event(
        self,
        tenant: str,
        operation_id: str,
        payload: dict[str, object],
        *,
        active_count: int,
        shadow_count: int,
    ) -> Iterator[None]:
        """Record a dual write and hold the tenant outbox lock through publication."""
        with self._outbox_session(tenant) as conn:
            self._require_no_pending_events(conn, tenant, operation="indexing")
            configured = conn.execute(
                "SELECT active_generation, shadow_generation FROM recall_tenant_routes "
                "WHERE tenant_id = %s",
                (tenant,),
            ).fetchone()
            expected = (payload["active_generation"], payload["shadow_generation"])
            if configured is not None and tuple(configured) != expected:
                raise RuntimeError("indexing refused because the configured generation route changed")
            self._append_event(conn, tenant, operation_id, "index", payload, active_count)
            yield
            self._complete_event(conn, tenant, operation_id, shadow_count)

    @staticmethod
    def _select_pending_events(
        conn: "psycopg.Connection",
        tenant: str,
        *,
        limit: int | None = None,
        after_sequence: int | None = None,
    ) -> "psycopg.Cursor":
        query = (
            "SELECT sequence_id, tenant_id, operation_id, operation_kind, status, payload, "
            "active_count, shadow_count FROM recall_migration_events "
            "WHERE tenant_id = %s AND status = 'pending'"
        )
        params: list[str | int | None] = [tenant]
        if after_sequence is not None:
            query += " AND sequence_id > %s"
            params.append(after_sequence)
        params.append(limit)
        return conn.execute(query + " ORDER BY sequence_id LIMIT %s", params)

    def pending_events(self, tenant: str) -> list[MigrationEvent]:
        with self._connect() as conn:
            self._set_tenant(conn, tenant)
            rows = self._select_pending_events(conn, tenant).fetchall()
        return [MigrationEvent(*row) for row in rows]

    def pending_event_summaries(self, tenant: str) -> list[dict[str, object]]:
        """Pending events WITHOUT their payloads, for operator surfaces and for counting.

        `pending_events` selects `payload`, which carries every chunk's text and embedding for a
        batch. An operator status command that only prints ids and counts must not move that over
        the wire, and it must not be a retrieval path by accident.
        """
        with self._connect() as conn:
            self._set_tenant(conn, tenant)
            rows = conn.execute(
                "SELECT sequence_id, operation_id, operation_kind, active_count, shadow_count, "
                "payload ->> 'active_generation', payload ->> 'shadow_generation' "
                "FROM recall_migration_events "
                "WHERE tenant_id = %s AND status = 'pending' ORDER BY sequence_id",
                (tenant,),
            ).fetchall()
        return [
            {
                "sequence_id": row[0], "operation_id": row[1], "operation_kind": row[2],
                "active_count": row[3], "shadow_count": row[4],
                "active_generation": row[5], "shadow_generation": row[6],
            }
            for row in rows
        ]

    def pending_event_generations(self, tenant: str) -> list[str]:
        """Return distinct generation ids referenced by pending events.

        Replay needs these ids to open stores, not one row per outbox event. Keep this query's
        result proportional to the number of generations while leaving event payloads for the
        bounded replay path.
        """
        with self._connect() as conn:
            self._set_tenant(conn, tenant)
            return self._pending_event_generations(conn, tenant)

    @staticmethod
    def _pending_event_generations(conn: "psycopg.Connection", tenant: str) -> list[str]:
        rows = conn.execute(
            "SELECT generation_id FROM ("
            "SELECT payload ->> 'active_generation' AS generation_id "
            "FROM recall_migration_events WHERE tenant_id = %s AND status = 'pending' "
            "UNION "
            "SELECT payload ->> 'shadow_generation' AS generation_id "
            "FROM recall_migration_events WHERE tenant_id = %s AND status = 'pending'"
            ") AS pending_generations "
            "WHERE generation_id IS NOT NULL AND generation_id <> '' "
            "ORDER BY generation_id",
            (tenant, tenant),
        ).fetchall()
        return [str(row[0]) for row in rows]

    def pending_count(self, tenant: str) -> int:
        with self._connect() as conn:
            self._set_tenant(conn, tenant)
            return self._pending_count(conn, tenant)

    @staticmethod
    def _pending_count(conn: "psycopg.Connection", tenant: str) -> int:
        row = conn.execute(
            "SELECT count(*) FROM recall_migration_events "
            "WHERE tenant_id = %s AND status = 'pending'",
            (tenant,),
        ).fetchone()
        return int(row[0]) if row else 0

    def complete_event(self, tenant: str, operation_id: str, shadow_count: int) -> None:
        """Mark replay complete and erase the potentially sensitive replay payload."""
        with self._outbox_session(tenant) as conn:
            self._complete_event(conn, tenant, operation_id, shadow_count)

    @staticmethod
    def _complete_event(
        conn: "psycopg.Connection", tenant: str, operation_id: str, shadow_count: int
    ) -> None:
        row = conn.execute(
            "UPDATE recall_migration_events SET status = 'complete', payload = NULL, "
            "shadow_count = %s, completed_at = now() "
            "WHERE tenant_id = %s AND operation_id = %s AND status = 'pending' "
            "RETURNING sequence_id",
            (shadow_count, tenant, operation_id),
        ).fetchone()
        if row is None:
            raise KeyError(f"pending migration event not found: {operation_id}")

    @contextmanager
    def _generation_stores(
        self, conn: psycopg.Connection, tenant: str, active: str, shadow: str
    ) -> Iterator[tuple["PgVectorStore", "PgVectorStore"]]:
        """Open both registered generations after validating their physical table names."""
        from recall.store import PgVectorStore

        rows = {
            str(r[0]): (str(r[1]), int(r[2]), str(r[3]), int(r[4]))
            for r in conn.execute(
                "SELECT generation_id, physical_table, dimension, embedding_profile, "
                "chunk_count FROM recall_index_generations WHERE generation_id = ANY(%s)",
                ([active, shadow],),
            ).fetchall()
        }
        if active not in rows or shadow not in rows:
            raise RuntimeError("cutover requires both generations to be registered")
        active_table, active_dim, _active_profile, _active_chunks = rows[active]
        shadow_table, shadow_dim, _shadow_profile, _declared = rows[shadow]
        # Deliberately NOT comparing embedding_profile or dimension. Re-indexing onto a new
        # embedder is the main reason to build a shadow generation at all, and
        # `validate_generation_parity` is built for exactly that: it compares source sets, raw
        # content hashes and chunk counts, and lets embeddings and chunk metadata other than
        # `content_hash` differ. Requiring equality here would refuse the workflow this
        # machinery exists to serve.
        validate_table_name(active_table)
        validate_table_name(shadow_table)
        with (
            PgVectorStore(self._dsn, dim=active_dim, table=active_table, tenant=tenant) as before,
            PgVectorStore(self._dsn, dim=shadow_dim, table=shadow_table, tenant=tenant) as after,
        ):
            yield before, after

    def _require_parity(
        self, conn: psycopg.Connection, tenant: str, active: str, shadow: str
    ) -> None:
        """Refuse a cutover whose shadow does not match the generation it replaces.

        `validate_generation_parity` has two callers in this package: this method, which turns a
        failed verdict into a refusal, and the `parity` subcommand of `recall-enterprise`
        (`recall/enterprise_cli.py`), which prints the same verdict for an operator to read. The
        function ran unreachable from the package until this method was written; the subcommand
        came after it.
        """
        from recall.migration import generation_host_failures, validate_generation_parity

        with self._generation_stores(conn, tenant, active, shadow) as (before, after):
            host_failures = generation_host_failures(before, after)
            parity = validate_generation_parity(before, after, host_failures=host_failures)
        if not parity.valid:
            message = "cutover refused: " + "; ".join(parity.failures)
            if not host_failures:
                # The flag waives the corpus comparison only. Offering it for an invalid index
                # or unforced RLS sends the operator to a command that cannot help.
                message += (
                    " (re-run with --allow-divergent-corpus only if the corpus change is intended)"
                )
            raise RuntimeError(message)

    def _require_host_facts(
        self, conn: psycopg.Connection, tenant: str, active: str, shadow: str
    ) -> None:
        """Refuse a cutover whose index is invalid or whose RLS is not forced.

        These are catalog facts about the generation, not corpus divergence: no change to the
        corpus makes an invalid index valid or forces row level security, so
        `--allow-divergent-corpus` cannot excuse them. They sit outside `_require_parity`, like
        `_require_non_empty_shadow`, because the flag skips that method entirely.
        """
        from recall.migration import generation_host_failures

        with self._generation_stores(conn, tenant, active, shadow) as (before, after):
            failures = generation_host_failures(before, after)
        if failures:
            raise RuntimeError(
                "cutover refused: " + "; ".join(failures)
                + ". --allow-divergent-corpus waives corpus divergence only; it cannot make an "
                "invalid index valid or force row level security."
            )

    @staticmethod
    def _require_no_pending_events(
        conn: psycopg.Connection, tenant: str, *, operation: str = "cutover"
    ) -> None:
        pending = conn.execute(
            "SELECT count(*) FROM recall_migration_events "
            "WHERE tenant_id = %s AND status = 'pending'",
            (tenant,),
        ).fetchone()
        if pending and pending[0]:
            raise RuntimeError(f"{operation} refused while migration events remain pending")

    @staticmethod
    def _require_ready_shadow(conn: psycopg.Connection, shadow: str) -> None:
        state = conn.execute(
            "SELECT state FROM recall_index_generations WHERE generation_id = %s", (shadow,)
        ).fetchone()
        if state is None or state[0] != "ready":
            raise RuntimeError("cutover requires a ready shadow generation")

    def _require_non_empty_shadow(
        self, conn: psycopg.Connection, tenant: str, shadow: str
    ) -> None:
        """Refuse to promote a generation that holds nothing, whatever the active holds.

        This deliberately sits OUTSIDE `_require_parity`. Emptiness is not a divergence
        question, and `allow_divergent_corpus` is documented as an escape hatch for a corpus
        that legitimately CHANGED, not for one that is absent. Leaving the check inside parity
        meant the flag skipped it and promoted an empty shadow with a fabricated
        `mark-ready` count straight from the command line.
        """
        from recall.store import PgVectorStore

        row = conn.execute(
            "SELECT physical_table, dimension, chunk_count FROM recall_index_generations "
            "WHERE generation_id = %s",
            (shadow,),
        ).fetchone()
        if row is None:
            raise RuntimeError("cutover requires the shadow generation to be registered")
        table, dim, declared = validate_table_name(str(row[0])), int(row[1]), int(row[2])
        with PgVectorStore(self._dsn, dim=dim, table=table, tenant=tenant) as store:
            held = store.count()
        if held == 0:
            raise RuntimeError(
                "cutover refused: the shadow generation holds no rows for this tenant "
                f"(recall_index_generations declares chunk_count={declared}). "
                "--allow-divergent-corpus does not override this."
            )

    def cutover(self, tenant: str, *, allow_divergent_corpus: bool = False) -> None:
        """Promote the ready shadow only when its ordered outbox has no lag.

        `state = 'ready'` is an operator ASSERTION, not a measurement: `mark-ready` stores its
        `--chunks`/`--sources` argparse ints verbatim and compares them to nothing. On its own
        it says nothing about what the shadow table holds, so an empty generation could be
        marked ready and cut over, sending every read for the tenant to an empty index. This
        therefore compares the two generations before swapping.

        The comparison runs BEFORE the route transaction opens, and the swap then re-reads the
        route under `FOR UPDATE` and refuses if it moved (compare-and-swap). Running parity
        inside the locked region instead held the tenant's route row across two unbounded
        full-table reads with no `lock_timeout`, so anything holding ACCESS EXCLUSIVE on either
        physical table pinned the row for as long as it liked. The locked region is back to
        indexed statements only.

        What this guarantees is ROUTE IDENTITY, not generation CONTENT. The shadow's rows are
        counted on a different connection in the pre-phase and are not re-counted at swap time,
        so a generation emptied in that window is still promoted. Closing that would mean
        putting a full-table aggregate back under the route lock, which is the problem this
        shape exists to avoid, so the window is accepted and the refusal message says only what
        is actually checked.

        The swap carries the tenant's supersession standing (`recall.supersession_carry`) in the
        same transaction. That reads the tenant's rows for declarations, so it runs before the
        route row is locked, under the outbox lock every other route change takes and the index
        locks of both tables.
        """
        with self._connect() as conn:
            self._set_tenant(conn, tenant)
            row = conn.execute(
                "SELECT active_generation, shadow_generation FROM recall_tenant_routes "
                "WHERE tenant_id = %s",
                (tenant,),
            ).fetchone()
            if row is None or row[1] is None:
                raise RuntimeError("cutover requires a configured shadow generation")
            expected = (str(row[0]), str(row[1]))
            if expected[0] == expected[1]:
                raise RuntimeError("cutover requires distinct active and shadow generations")
            # Cheap, authoritative disqualifiers FIRST. They are re-checked inside the
            # transaction below, which remains the authoritative copy; this is a fast-fail so
            # that a shadow which is merely still building, or a tenant with outbox lag, is not
            # made to pay two full-table scans and then told the wrong cause.
            self._require_no_pending_events(conn, tenant)
            self._require_ready_shadow(conn, expected[1])
            self._require_non_empty_shadow(conn, tenant, expected[1])
            if allow_divergent_corpus:
                self._require_host_facts(conn, tenant, expected[0], expected[1])
            else:
                self._require_parity(conn, tenant, expected[0], expected[1])
        with (
            self._index_locks(tenant, *expected),
            self._outbox_session(tenant) as conn,
            conn.transaction(),
        ):
            self._require_no_pending_events(conn, tenant)
            self._carry_supersession(conn, tenant, *expected)
            row = conn.execute(
                "SELECT active_generation, shadow_generation FROM recall_tenant_routes "
                "WHERE tenant_id = %s FOR UPDATE",
                (tenant,),
            ).fetchone()
            if row is None or row[1] is None:
                raise RuntimeError("cutover requires a configured shadow generation")
            self._require_ready_shadow(conn, str(row[1]))
            if (str(row[0]), str(row[1])) != expected:
                # Someone re-routed this tenant while parity was running, so what was verified
                # is not what would be swapped. Refuse rather than promote against a stale
                # comparison; the operator re-runs and the parity check runs against the route
                # as it now stands.
                raise RuntimeError(
                    "cutover refused: the tenant route changed between verification and the "
                    f"swap (was {expected}, now {(str(row[0]), str(row[1]))}); re-run"
                )
            conn.execute(
                "UPDATE recall_tenant_routes SET active_generation = shadow_generation, "
                "shadow_generation = active_generation, updated_at = now() WHERE tenant_id = %s",
                (tenant,),
            )
            conn.execute("SELECT pg_notify('recall_route_changed', %s)", (tenant,))

    def replay_pending(
        self, tenant: str, stores: dict[str, "PgVectorStore"]
    ) -> int:
        """Replay pending writes in sequence, excluding live writes and erasure."""
        with self._outbox_session(tenant, wait=False) as conn:
            return self._replay_locked(conn, tenant, stores)

    @staticmethod
    def _require_replayable_order(
        conn: "psycopg.Connection", tenant: str, first_pending: int
    ) -> None:
        later = conn.execute(
            "SELECT sequence_id FROM recall_migration_events "
            "WHERE tenant_id = %s AND status = 'complete' AND completed_at IS NOT NULL "
            "AND sequence_id > %s ORDER BY sequence_id LIMIT 1",
            (tenant, first_pending),
        ).fetchone()
        if later is not None:
            raise RuntimeError(
                f"replay refused for event {first_pending}: later migration event is already complete "
                f"({later[0]}). Reconcile both generations against the source corpus and resolve the pending event."
            )

    def _replay_locked(
        self, conn: "psycopg.Connection", tenant: str, stores: dict[str, "PgVectorStore"]
    ) -> int:
        from recall.types import Chunk

        completed = 0
        after_sequence = None
        # Seek past completed rows even when older snapshots keep their index entries alive.
        # Bound each query to one payload on the client.
        while (row := self._select_pending_events(
            conn, tenant, limit=1, after_sequence=after_sequence
        ).fetchone()) is not None:
            event = MigrationEvent(*row)
            if completed == 0:
                self._require_replayable_order(conn, tenant, event.sequence_id)
            payload = event.payload or {}
            raw_sources = payload.get("sources", [])
            if not isinstance(raw_sources, list):
                raise ValueError("migration event sources must be a list")
            sources = [str(value) for value in raw_sources]
            if event.operation_kind == "index":
                active_generation = str(payload.get("active_generation", ""))
                shadow_generation = str(payload.get("shadow_generation", ""))
                active_store = stores.get(active_generation)
                shadow_store = stores.get(shadow_generation)
                if active_store is None or shadow_store is None:
                    raise KeyError("replay stores for active and shadow generations are required")
                if active_store.tenant != tenant or shadow_store.tenant != tenant:
                    raise ValueError("replay stores must belong to the outbox tenant")

                def _decode(
                    event_payload: dict[str, object], key: str
                ) -> tuple[list[Chunk], list[list[float]]]:
                    records = event_payload.get(key, [])
                    if not isinstance(records, list):
                        raise ValueError(f"migration event {key} must be a list")
                    decoded_chunks: list[Chunk] = []
                    decoded_vectors: list[list[float]] = []
                    for record in records:
                        if not isinstance(record, dict):
                            raise ValueError("migration event chunk must be an object")
                        metadata = record.get("metadata")
                        embedding = record.get("embedding")
                        if not isinstance(metadata, dict) or not isinstance(embedding, list):
                            raise ValueError(
                                "migration event chunk metadata or embedding is invalid"
                            )
                        decoded_chunks.append(
                            Chunk(
                                id=str(record["id"]), source=str(record["source"]),
                                text=str(record["text"]), metadata=dict(metadata),
                            )
                        )
                        decoded_vectors.append([float(value) for value in embedding])
                    return decoded_chunks, decoded_vectors

                active_chunks, active_vectors = _decode(payload, "active_chunks")
                chunks, vectors = _decode(payload, "chunks")
                active_store.replace_sources(sources, active_chunks, active_vectors)
                count = shadow_store.replace_sources(sources, chunks, vectors)
            else:
                generation = str(payload.get("active_generation", ""))
                store = stores.get(generation)
                if store is None:
                    raise KeyError(f"no replay store for active generation {generation!r}")
                if store.tenant != tenant:
                    raise ValueError("replay store must belong to the outbox tenant")
                count = store.delete_sources(sources, erase=True)
            self._complete_event(conn, tenant, event.operation_id, count)
            after_sequence = event.sequence_id
            completed += 1
        return completed
