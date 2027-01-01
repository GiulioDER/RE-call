"""Versioned, checksum-verified PostgreSQL schema management.

Serving code calls :func:`check_schema` only.  DDL is reachable solely through the
explicit migrator API and ``recall schema apply``.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import psycopg

if TYPE_CHECKING:
    from psycopg import Connection

from recall.db_constants import (
    DEFAULT_TABLE, DEFAULT_TENANT as DEFAULT_TENANT, SPARSE_TABLE, TENANT_GUC, _schema_lock_timeout_ms,
)
from recall.schema_migration_files import (
    Migration,
    MigrationChecksumMismatch as MigrationChecksumMismatch,
    SchemaError as SchemaError,
    _render,
    load_migrations as load_migrations,
)

LEDGER_TABLE = "recall_schema_migrations"
MIGRATION_LOCK_NAME = "recall-schema-migrations-v1"
#: How long to keep trying for the migration lock before calling it contention. A session
#: advisory lock is released when the server reaps the backend holding it, not when that process
#: exits, so a migrator restarted immediately after a kill or a Ctrl-C can meet its predecessor's
#: lock for a few milliseconds. That is not the condition `ConcurrentMigrator` exists to report.
#: A migrator that really is running holds the lock for seconds to minutes, so waiting this long
#: separates the two while delaying a true report by at most this much.
MIGRATION_LOCK_WAIT_SECONDS = 2.0
_MIGRATION_LOCK_POLL_SECONDS = 0.05
GENERATION_TABLES = (
    "recall_generations",
    "recall_tenant_state",
    "recall_chunks_v1",
    "recall_ingest_jobs",
    "recall_audit_events",
    "recall_source_tombstones",
    "recall_calibration_query_sets",
    "recall_calibrations",
    "recall_graph_entities_v1",
    "recall_graph_mentions_v1",
    "recall_graph_relations_v1",
    "recall_graph_relation_evidence_v1",
    "recall_dependency_edges_v1",
    "recall_dependency_diagnostics_v1",
    "recall_fact_ledger_events",
    "recall_evidence_cards",
    "recall_fact_materialization_outbox",
)
# Replay receipts are operational state. They share the tenant boundary, but they are not part
# of a generation's lifecycle and must not inherit the broader generation-table DML grant.
IDEMPOTENCY_RECEIPT_TABLES = ("recall_idempotency_receipts",)
FACT_LEDGER_TABLES = ("recall_fact_ledger_events",)
EVIDENCE_CARD_TABLES = ("recall_evidence_cards",)
FACT_MATERIALIZATION_TABLES = ("recall_fact_materialization_outbox",)
#: The materialized current facts (migration 0030, `recall.fact_current`): derived state, written
#: by whichever role appends the ledger and read by every one. Not in `GENERATION_TABLES`, whose
#: validation would then demand them of a database checked at an earlier migration.
FACT_CURRENT_TABLES = (
    "recall_fact_current", "recall_fact_current_events", "recall_fact_current_state",
)
#: One row per redaction, whether a forget, a withdrawal or `recall provenance erase` made it
#: (migration 0029). Read-only to every runtime role:
#: only `FACT_REDACTION_FUNCTION`, running as the owner, appends to it. Not in `GENERATION_TABLES`,
#: whose validation would then demand it of a database checked at an earlier migration.
FACT_REDACTION_TABLES = ("recall_fact_redactions",)
#: The lite table a redaction opens its session in (`recall.fact_ledger_local.SQLITE_REDACTION_SESSION_DDL`).
#: Here, not beside the ledger's tables, because the ledger and the observations both name it in a trigger.
REDACTION_SESSION_TABLE = "recall_redaction_session"
SUPERSESSION_REVISION_TABLES = ("recall_supersession_revisions",)
PRUNED_HOLD_TABLES = ("recall_pruned_supersession_holds",)
TEAM_DECISION_TABLES = ("recall_team_projects", "recall_team_decisions", "recall_team_generations")
#: Observations of a fact key (migration 0037, `recall.fact_observations`): read by every role,
#: appended only through `FACT_OBSERVATION_APPEND_FUNCTION` and rewritten only by
#: `TENANT_ERASE_FUNCTION`, both of which the controller role executes.
FACT_OBSERVATION_TABLES = ("recall_fact_observations",)
FACT_PROBE_RESERVATION_TABLES = ("recall_fact_probe_reservations",)
#: What `compact_tables` rewrites besides the legacy table: the tables `recall forget` deletes
#: from or rewrites (migration 0029's `recall_redact_fact_values`, and the generation erase path),
#: and the observations `recall provenance erase` rewrites (migration 0046).
COMPACT_TABLES = (
    "recall_chunks_v1",
    *PRUNED_HOLD_TABLES,
    *FACT_LEDGER_TABLES,
    *EVIDENCE_CARD_TABLES,
    *FACT_MATERIALIZATION_TABLES,
    *IDEMPOTENCY_RECEIPT_TABLES,
    *FACT_CURRENT_TABLES,
    *FACT_OBSERVATION_TABLES,
)
#: `REPACK` arrived in PostgreSQL 19, as `SHOW server_version_num` reports it.
REPACK_MIN_SERVER_VERSION_NUM = 190000
FACT_LEDGER_APPEND_FUNCTION = "recall_append_fact_ledger_event"
FACT_MATERIALIZATION_APPEND_FUNCTION = "recall_append_fact_materialization"
FACT_REDACTION_FUNCTION = "recall_redact_fact_values"
TENANT_ERASE_FUNCTION = "recall_erase_tenant_facts"
FACT_OBSERVATION_APPEND_FUNCTION = "recall_append_fact_observation"
FACT_PROBE_RESERVE_FUNCTION = "recall_reserve_fact_probe"
#: Enterprise control-plane objects, created by `recall/sql/001_enterprise_control_plane.sql`
#: through `ControlPlane.apply_migrations()` rather than by the versioned migrator. The serving
#: process reads `recall_tenant_routes` joined to `recall_index_generations` when it routes a
#: request, reads `recall_schema_versions` in its readiness check, and appends to
#: `recall_migration_events` on every shadow flush, so they belong in the serving role's grants
#: even though a different framework creates them.
#: `recall_tenant_routes` is READ-only for the serving role. Only `set_route` and `cutover`
#: write it, and both are reached solely from `recall/enterprise_cli.py` on the migration-role
#: path, so granting the serving role INSERT/UPDATE here would let it repoint its own tenant's
#: active generation.
CONTROL_PLANE_READ_TABLES = (
    "recall_index_generations",
    "recall_schema_versions",
    "recall_tenant_routes",
)
CONTROL_PLANE_WRITE_TABLES = ("recall_migration_events",)
#: PostgreSQL accepts these in a grantee position and they are all valid Python identifiers, so
#: `.isidentifier()` alone would let `--role public` silently grant every managed table to every
#: role in the database from a command documented as least-privilege.
_RESERVED_GRANTEES = frozenset(
    {"public", "current_user", "session_user", "current_role", "user", "none"}
)
#: `recall_migration_events.sequence_id` is `bigserial`, so INSERT additionally needs USAGE on
#: its sequence. It is the only sequence in the shipped schema, and the omission of this one line
#: is why table-level grants alone still failed.
CONTROL_PLANE_SEQUENCES = ("recall_migration_events_sequence_id_seq",)
#: Every relation RE-call creates under a fixed name, which a chunk table may therefore not take.
#: The sequence is here because PostgreSQL accepts one where a GRANT names a table.
MANAGED_RELATIONS = frozenset(
    {
        LEDGER_TABLE,
        SPARSE_TABLE,
        *GENERATION_TABLES,
        *IDEMPOTENCY_RECEIPT_TABLES,
        *FACT_CURRENT_TABLES,
        *FACT_REDACTION_TABLES,
        *SUPERSESSION_REVISION_TABLES,
        *PRUNED_HOLD_TABLES,
        *TEAM_DECISION_TABLES,
        *FACT_OBSERVATION_TABLES,
        *FACT_PROBE_RESERVATION_TABLES,
        *CONTROL_PLANE_READ_TABLES,
        *CONTROL_PLANE_WRITE_TABLES,
        *CONTROL_PLANE_SEQUENCES,
    }
)
GLOBAL_MIGRATION_TARGET = "__global__"
GLOBAL_MIGRATION_START = "0008"


class SchemaTooOld(SchemaError):
    """The database is missing one or more migrations."""


class SchemaTooNew(SchemaError):
    """The database contains migrations unknown to this package."""


class ConcurrentMigrator(SchemaError):
    """Another process currently owns the schema migration lock."""


class InterruptedConcurrentIndex(SchemaError):
    """A concurrent index phase could not be validated or resumed."""


class CompactionUnsupported(SchemaError):
    """The server predates `REPACK`; its only rewrite, `VACUUM FULL`, blocks reads and writes."""


class SchemaIncompatible(SchemaError, ValueError):
    """The selected table is not a compatible RE-call v0.8 table."""


class ManagedTableName(SchemaIncompatible):
    """The chunk table name belongs to a relation RE-call manages itself."""


@dataclass(frozen=True)
class MigrationState:
    version: str
    filename: str
    checksum: str
    state: Literal["pending", "running", "failed", "applied"]
    applied_at: str | None = None
    error: str | None = None


_LEDGER_STATES: dict[str, Literal["running", "failed", "applied"]] = {
    "running": "running",
    "failed": "failed",
    "applied": "applied",
}


@dataclass(frozen=True)
class SchemaStatus:
    table: str
    current_version: str | None
    required_version: str
    compatible: bool
    migrations: tuple[MigrationState, ...]

    @property
    def pending(self) -> tuple[MigrationState, ...]:
        return tuple(m for m in self.migrations if m.state != "applied")


def _table_identifier(table: str) -> str:
    if not table.isidentifier():
        raise ValueError("table must be a valid SQL identifier")
    # DDL uses unquoted identifiers; PostgreSQL folds ASCII capitals, not Unicode capitals.
    return table.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"))


def _chunk_table(table: str) -> str:
    """`table` as PostgreSQL folds it, refused when it names a relation RE-call manages itself.

    The one check for a caller's chunk table: the grants, the migrator, the serving check and
    compaction all treat it as theirs to write. `_table_identifier` alone is for a diagnosis, which
    must be able to look at any table.
    """
    table = _table_identifier(table)
    if table in MANAGED_RELATIONS:
        raise ManagedTableName(
            f"{table!r} is managed by RE-call and cannot be used as a chunk table; "
            "choose another table name"
        )
    return table


def _validate_target(table: str, dim: int) -> str:
    table = _chunk_table(table)
    if not isinstance(dim, int) or dim <= 0:
        raise ValueError("dim must be a positive int")
    return table


def _quoted_grantee(role: str) -> str:
    if not role.isidentifier():
        raise ValueError("role must be a valid SQL identifier")
    if role.casefold() in _RESERVED_GRANTEES:
        raise ValueError(f"{role!r} is a PostgreSQL grantee keyword, not a role name")
    # Quoted so PostgreSQL cannot case-fold it onto a different role than the one the operator
    # created; this makes `--role` case-sensitive.
    return f'"{role}"'


def serving_grants(
    role: str, *, table: str = DEFAULT_TABLE, enterprise: bool = False, strict: bool = False
) -> tuple[str, ...]:
    """The GRANT statements a serving role needs, derived from the table constants.

    No migration emits a GRANT to a serving role, because the role name is a deployment decision the packaged
    SQL cannot know. That left the privilege list as prose in `docs/MIGRATIONS.md`, and prose
    drifted: it named ten objects and missed the four enterprise control-plane tables the
    serving process reads on every routed request, plus the one sequence in the schema. An
    operator who followed it got `permission denied` at startup readiness.

    Generating the list from `GENERATION_TABLES` / `CONTROL_PLANE_*` instead means a table
    added to those tuples cannot be forgotten here.

    `strict=True` emits read-only ledger, outbox and current-facts privileges for a serving process. The default
    remains the legacy single-role grant so existing wizard installations keep working; strict
    deployments pair it with :func:`controller_grants` and ``RECALL_FACT_WRITE_DSN``.

    `role` is emitted QUOTED and is therefore case-sensitive: it must match the role as
    stored. `CREATE ROLE recall_server` (unquoted) stores `recall_server`, so passing
    `RECALL_SERVER` raises `UndefinedObject` rather than silently granting elsewhere.
    `table` is emitted UNQUOTED, matching the migrator's own DDL. It is granted full DML, so a name
    in `MANAGED_RELATIONS` raises `ManagedTableName`.
    """
    role, table = _quoted_grantee(role), _chunk_table(table)
    # Do NOT quote the TABLE. The migrator creates it with unquoted DDL (`__RECALL_TABLE__`
    # substitution in `_render`) and `PgVectorStore` interpolates it unquoted everywhere else,
    # so PostgreSQL folds every table this project creates to lower case. A quoted GRANT would
    # name an object no code path here can produce: `--table Probe_Chunks` would emit
    # `ON "Probe_Chunks"` against a table actually called `probe_chunks`, and fail with
    # UndefinedTable. Quoting is only correct if it is introduced everywhere at once.
    statements = [
        f"GRANT SELECT ON {LEDGER_TABLE} TO {role};",
        f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO {role};",
        f"GRANT SELECT, INSERT, UPDATE, DELETE ON {SPARSE_TABLE} TO {role};",
        "GRANT SELECT, INSERT, UPDATE, DELETE ON "
        + ", ".join(
            name for name in GENERATION_TABLES
            if name not in (*FACT_LEDGER_TABLES, *EVIDENCE_CARD_TABLES, *FACT_MATERIALIZATION_TABLES)
        )
        + f" TO {role};",
        "GRANT SELECT, INSERT, DELETE ON "
        + ", ".join(IDEMPOTENCY_RECEIPT_TABLES)
        + f" TO {role};",
        (
            "REVOKE INSERT, UPDATE, DELETE ON " + ", ".join(FACT_LEDGER_TABLES) + f" FROM {role};"
            if strict
            else "GRANT SELECT, INSERT ON " + ", ".join(FACT_LEDGER_TABLES) + f" TO {role};"
        ),
        "GRANT SELECT ON " + ", ".join(FACT_LEDGER_TABLES) + f" TO {role};",
        "GRANT SELECT, INSERT ON " + ", ".join(EVIDENCE_CARD_TABLES) + f" TO {role};",
        (
            "REVOKE INSERT, UPDATE, DELETE ON " + ", ".join(FACT_MATERIALIZATION_TABLES) + f" FROM {role};"
            if strict
            else "GRANT SELECT, INSERT, UPDATE ON " + ", ".join(FACT_MATERIALIZATION_TABLES) + f" TO {role};"
        ),
        "GRANT SELECT ON " + ", ".join(FACT_MATERIALIZATION_TABLES) + f" TO {role};",
        (
            "REVOKE INSERT, UPDATE, DELETE ON " + ", ".join(FACT_CURRENT_TABLES) + f" FROM {role};"
            if strict
            else "GRANT SELECT, INSERT, UPDATE, DELETE ON " + ", ".join(FACT_CURRENT_TABLES) + f" TO {role};"
        ),
        "GRANT SELECT ON " + ", ".join(FACT_CURRENT_TABLES) + f" TO {role};",
        "GRANT SELECT ON " + ", ".join(FACT_REDACTION_TABLES) + f" TO {role};",
        "GRANT SELECT, INSERT, UPDATE ON " + ", ".join(SUPERSESSION_REVISION_TABLES) + f" TO {role};",
        "GRANT SELECT, INSERT, DELETE ON " + ", ".join(PRUNED_HOLD_TABLES) + f" TO {role};",
        "GRANT SELECT ON " + ", ".join(FACT_OBSERVATION_TABLES) + f" TO {role};",
    ]
    if enterprise:
        statements += [
            "GRANT SELECT ON "
            + ", ".join(CONTROL_PLANE_READ_TABLES)
            + f" TO {role};",
            "GRANT SELECT, INSERT, UPDATE ON "
            + ", ".join(CONTROL_PLANE_WRITE_TABLES)
            + f" TO {role};",
            "GRANT USAGE ON SEQUENCE "
            + ", ".join(CONTROL_PLANE_SEQUENCES)
            + f" TO {role};",
        ]
    return tuple(statements)


def team_decision_grants(role: str) -> tuple[str, ...]:
    """Additional grants for the dedicated reviewed decision MCP serving role."""
    grantee = _quoted_grantee(role)
    return (
        f"GRANT SELECT, UPDATE (approval_version, withdrawal_version) "
        f"ON recall_team_projects TO {grantee};",
        f"GRANT SELECT, INSERT ON recall_team_decisions TO {grantee};",
        f"GRANT UPDATE (status, reviewed_by, approval_version, review_reason) "
        f"ON recall_team_decisions TO {grantee};",
    )


def controller_grants(role: str) -> tuple[str, ...]:
    """Privileges for the isolated controller database role.

    The serving role can read cards and ledger state, but it cannot append a fact event. The
    controller role is used only by the external authorization process and receives the minimum
    read, protected-append, and delivery privileges needed by :class:`ProvenanceController` and
    its outbox, the materialized current facts its appends maintain (`recall.fact_current`), and
    the redaction `recall_forget` and, through migration 0046's `recall_erase_tenant_facts`,
    `recall provenance erase` run through the same role (`recall.fact_redaction`). The migration
    that creates each protected function revokes PUBLIC execution on it.
    """
    quoted = _quoted_grantee(role)
    return (
        f"GRANT SELECT ON {', '.join(FACT_LEDGER_TABLES)} TO {quoted};",
        f"REVOKE INSERT, UPDATE, DELETE ON {', '.join(FACT_LEDGER_TABLES)} FROM {quoted};",
        f"GRANT SELECT, UPDATE ON {', '.join(FACT_MATERIALIZATION_TABLES)} TO {quoted};",
        f"REVOKE INSERT, DELETE ON {', '.join(FACT_MATERIALIZATION_TABLES)} FROM {quoted};",
        f"GRANT EXECUTE ON FUNCTION {FACT_LEDGER_APPEND_FUNCTION}(text, text, text, text, text, jsonb, jsonb, jsonb, text, text, text, text, integer, timestamptz) TO {quoted};",
        f"GRANT EXECUTE ON FUNCTION {FACT_MATERIALIZATION_APPEND_FUNCTION}(text, text, jsonb) TO {quoted};",
        f"GRANT SELECT, INSERT, UPDATE, DELETE ON {', '.join(FACT_CURRENT_TABLES)} TO {quoted};",
        f"GRANT EXECUTE ON FUNCTION {FACT_REDACTION_FUNCTION}(text, text, text, text, integer, jsonb, jsonb, jsonb, boolean) TO {quoted};",
        f"GRANT EXECUTE ON FUNCTION {TENANT_ERASE_FUNCTION}(text, text, text, integer, jsonb, jsonb, jsonb) TO {quoted};",
        f"GRANT SELECT ON {', '.join(FACT_REDACTION_TABLES)} TO {quoted};",
        f"GRANT SELECT ON {', '.join(FACT_OBSERVATION_TABLES)} TO {quoted};",
        f"REVOKE INSERT, UPDATE, DELETE ON {', '.join(FACT_OBSERVATION_TABLES)} FROM {quoted};",
        f"GRANT EXECUTE ON FUNCTION {FACT_OBSERVATION_APPEND_FUNCTION}(text, text, text, text, text, text, text, jsonb, text, jsonb, timestamptz, timestamptz, text, text, text, text, text, text, text, timestamptz) TO {quoted};",
        f"GRANT EXECUTE ON FUNCTION {FACT_PROBE_RESERVE_FUNCTION}(text, text, text, interval, timestamptz) TO {quoted};",
    )


def _connect(dsn: str) -> Connection:
    return psycopg.connect(dsn, autocommit=True, connect_timeout=10)


def _take_migration_lock(conn: Connection) -> bool:
    """Hold out for the migration advisory lock until `MIGRATION_LOCK_WAIT_SECONDS` has passed.

    Polls rather than blocking in `pg_advisory_lock`, so the wait stays bounded without having to
    set and restore `lock_timeout` before the caller has read the values it means to restore.
    """
    deadline = time.monotonic() + MIGRATION_LOCK_WAIT_SECONDS
    while True:
        row = conn.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (MIGRATION_LOCK_NAME,)
        ).fetchone()
        if row and row[0]:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_MIGRATION_LOCK_POLL_SECONDS)


@contextmanager
def _holding_migration_lock(conn: Connection) -> Iterator[None]:
    """Run the body under the migration lock, its statements unbounded and its lock waits bounded.

    The one protocol `apply_migrations` and `compact_tables` share. Both timeouts are restored, then
    the lock released, whatever the body raises, so the connection leaves as it came.
    """
    if not _take_migration_lock(conn):
        raise ConcurrentMigrator(
            "a RE-call schema migrator or compaction is already running (the lock stayed held "
            f"for {MIGRATION_LOCK_WAIT_SECONDS:g}s)"
        )
    lock_row = conn.execute("SHOW lock_timeout").fetchone()
    statement_row = conn.execute("SHOW statement_timeout").fetchone()
    prior_lock_timeout = str(lock_row[0]) if lock_row else "0"
    prior_statement_timeout = str(statement_row[0]) if statement_row else "0"
    try:
        # Migration work, HNSW construction and a repack of the chunk table above all, is
        # deliberately unbounded. Waiting for a table lock is not progress and stays bounded.
        conn.execute("SET statement_timeout = 0")
        conn.execute(f"SET lock_timeout = {_schema_lock_timeout_ms()}")
        yield
    finally:
        # Use set_config because SHOW returns formatted values such as '5s' and '1min'.
        try:
            conn.execute(
                "SELECT set_config('statement_timeout', %s, false)", (prior_statement_timeout,)
            )
            conn.execute("SELECT set_config('lock_timeout', %s, false)", (prior_lock_timeout,))
        finally:
            conn.execute(
                "SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (MIGRATION_LOCK_NAME,)
            )


def _ledger_exists(conn: Connection) -> bool:
    row = conn.execute("SELECT to_regclass(%s)", (LEDGER_TABLE,)).fetchone()
    return bool(row and row[0])


def _read_applied(
    conn: Connection, table: str
) -> dict[str, tuple[str, str, str | None, str | None, str | None]]:
    """Each applied version's (checksum, state, applied_at, error, filename) from the ledger."""
    if not _ledger_exists(conn):
        return {}
    rows = conn.execute(
        f"SELECT version, checksum, state, applied_at::text, error, filename "
        f"FROM {LEDGER_TABLE} WHERE translate(target_table, "
        "'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz') = %s ORDER BY version",
        (table,),
    ).fetchall()
    applied: dict[str, tuple[str, str, str | None, str | None, str | None]] = {}
    for row in rows:
        version = str(row[0])
        value = (str(row[1]), str(row[2]), row[3], row[4], None if row[5] is None else str(row[5]))
        previous = applied.get(version)
        if previous and (previous[:2], previous[4]) != (value[:2], value[4]):
            raise SchemaIncompatible(f"table {table!r} has conflicting migration aliases at {version}")
        applied[version] = value
    return applied


def _checksum_mismatch(
    migration: Migration, applied_filename: str | None, drift: str
) -> MigrationChecksumMismatch:
    """The refusal for an applied version whose checksum differs from the package's.

    When the ledger recorded another FILE under the same version, two branches each shipped a
    migration with that number and the database ran the other one. Reporting that as checksum
    drift named only the package's file and invited re-stamping the checksum over a schema that
    really is different (CCA DEPLOY-003).
    """
    if applied_filename is not None and applied_filename != migration.filename:
        return MigrationChecksumMismatch(
            f"migration number collision at {migration.version}: the database applied "
            f"{applied_filename}, this package ships {migration.filename}"
        )
    return MigrationChecksumMismatch(drift)


def schema_status(
    dsn: str, *, table: str = DEFAULT_TABLE, dim: int, conn: Connection | None = None
) -> SchemaStatus:
    """Inspect migration state using only SELECTs, optionally reusing the caller's connection."""
    table = _validate_target(table, dim)
    migrations = load_migrations()
    with (nullcontext(conn) if conn is not None else _connect(dsn)) as connection:
        table_applied = _read_applied(connection, table)
        global_applied = _read_applied(connection, GLOBAL_MIGRATION_TARGET)
    known = {m.version for m in migrations}
    unknown = sorted((set(table_applied) | set(global_applied)) - known)
    if unknown:
        raise SchemaTooNew(
            f"table {table!r} has unknown schema migration(s) {unknown}; upgrade RE-call"
        )
    states: list[MigrationState] = []
    for migration in migrations:
        applied = global_applied if migration.version >= GLOBAL_MIGRATION_START else table_applied
        row = applied.get(migration.version)
        if row is None:
            states.append(
                MigrationState(migration.version, migration.filename, migration.checksum, "pending")
            )
            continue
        checksum, state, applied_at, error, applied_filename = row
        if checksum != migration.checksum:
            raise _checksum_mismatch(
                migration, applied_filename,
                f"applied migration {migration.filename} has checksum {checksum}, "
                f"package has {migration.checksum}",
            )
        ledger_state = _LEDGER_STATES.get(state)
        if ledger_state is None:
            raise SchemaError(f"migration {migration.version} has invalid ledger state {state!r}")
        states.append(
            MigrationState(
                migration.version,
                migration.filename,
                migration.checksum,
                ledger_state,
                str(applied_at) if applied_at else None,
                str(error) if error else None,
            )
        )
    current = next((m.version for m in reversed(states) if m.state == "applied"), None)
    compatible = all(m.state == "applied" for m in states)
    if compatible:
        # The checks `check_schema` runs once the ledger is current, so `compatible` cannot say
        # yes for a database the serving gate refuses for drift (CCA DAT-004). SELECTs only.
        with (nullcontext(conn) if conn is not None else _connect(dsn)) as connection:
            _validate_current_schema(connection, table, dim, known)
    return SchemaStatus(
        table=table,
        current_version=current,
        required_version=migrations[-1].version,
        compatible=compatible,
        migrations=tuple(states),
    )


def schema_plan(dsn: str, *, table: str = DEFAULT_TABLE, dim: int) -> tuple[MigrationState, ...]:
    """Return unapplied phases. This operation is deliberately read-only."""
    return schema_status(dsn, table=table, dim=dim).pending


def _validate_existing_table(conn: Connection, table: str, dim: int) -> None:
    exists = conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()
    if not exists or exists[0] is None:
        return
    columns_row = conn.execute(
        "SELECT array_agg(attname), max(atttypmod) FILTER (WHERE attname = 'embedding') "
        "FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0 AND NOT attisdropped",
        (table,),
    ).fetchone()
    columns = set(columns_row[0] or ()) if columns_row else set()
    required = {"id", "source", "text", "metadata", "embedding", "indexed_at", "tsv"}
    if missing := sorted(required - columns):
        raise SchemaIncompatible(
            f"table {table!r} is not a recall table compatible with v0.8; missing columns {missing}"
        )
    actual_dim = columns_row[1] if columns_row else None
    if actual_dim is None:
        raise SchemaIncompatible(f"table {table!r} has no embedding type modifier")
    if actual_dim > 0 and actual_dim != dim:
        raise SchemaIncompatible(
            f"table {table!r} uses vector({actual_dim}), requested dimension is {dim}"
        )


def _validate_current_schema(
    conn: Connection, table: str, dim: int, packaged: set[str]
) -> None:
    """Validate security and index invariants after the migration ledger is current."""
    _validate_existing_table(conn, table, dim)
    columns = conn.execute(
        "SELECT array_agg(attname) FROM pg_attribute WHERE attrelid = %s::regclass "
        "AND attnum > 0 AND NOT attisdropped",
        (table,),
    ).fetchone()
    present = set(columns[0] or ()) if columns else set()
    if missing := sorted({"tenant_id", "first_indexed_at"} - present):
        raise SchemaIncompatible(f"table {table!r} schema drift: missing columns {missing}")

    arbiter = conn.execute(
        "SELECT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = %s::regclass "
        "AND i.indisunique AND i.indisvalid AND i.indimmediate AND NOT i.indisexclusion "
        "AND i.indpred IS NULL AND i.indexprs IS NULL AND i.indnkeyatts = 2 "
        "AND ARRAY(SELECT a.attname FROM unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord) "
        "JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum "
        "WHERE k.ord <= i.indnkeyatts ORDER BY a.attname) = ARRAY['id', 'tenant_id']::name[])",
        (table,),
    ).fetchone()
    if not arbiter or not arbiter[0]:
        raise SchemaIncompatible(f"table {table!r} schema drift: missing upsert uniqueness key")

    _require_tenant_isolation(
        conn, table, f"table {table!r} row-level-security policy drift; run a new reviewed migration"
    )

    expected_indexes = {
        f"{table}_tsv_idx",
        f"{table}_emb_idx",
        f"{table}_indexed_at_idx",
        f"{table}_source_idx",
        f"{table}_file_idx",
        f"{table}_tenant_idx",
    }
    rows = conn.execute(
        "SELECT c.relname, i.indisvalid FROM pg_index i "
        "JOIN pg_class c ON c.oid = i.indexrelid WHERE i.indrelid = %s::regclass",
        (table,),
    ).fetchall()
    valid = {str(name) for name, is_valid in rows if is_valid}
    if missing_indexes := sorted(expected_indexes - valid):
        raise SchemaIncompatible(
            f"table {table!r} schema drift: missing/invalid indexes {missing_indexes}"
        )
    _validate_generation_schema(conn, dim, packaged, enforce_dimension=table == DEFAULT_TABLE)
    _validate_idempotency_receipt_schema(conn)
    _validate_fact_state_schema(conn, packaged)
    if _LEARNED_SPARSE_MIGRATION in packaged:
        row = conn.execute("SELECT to_regclass(%s)", (SPARSE_TABLE,)).fetchone()
        if not row or not row[0]:
            raise SchemaIncompatible(f"learned sparse schema drift: missing table {SPARSE_TABLE}")
        _require_tenant_isolation(
            conn, SPARSE_TABLE, f"learned sparse table {SPARSE_TABLE!r} row-level-security policy drift"
        )


def _tenant_isolation_drift(conn: Connection, tables: tuple[str, ...]) -> list[str]:
    """The `tables`, in order, that do not enforce the one tenant-isolation policy every table
    here uses, read in one catalog query however many tables are named (CCA PERF-001).

    One copy of the catalog query and of the expected shape (CCA CODE-003): it was written out
    three times, so a reviewed change to the policy had three places to land and a missed one
    would check one class of tables against a different invariant than the rest.
    """
    rows = conn.execute(
        "SELECT t.name, c.relrowsecurity, c.relforcerowsecurity, p.polname IS NOT NULL, "
        "pg_get_expr(p.polqual, p.polrelid), pg_get_expr(p.polwithcheck, p.polrelid), "
        "p.polroles = '{0}'::oid[], p.polcmd, p.polpermissive, NOT EXISTS ("
        "SELECT 1 FROM pg_policy other WHERE other.polrelid = c.oid "
        "AND other.polname <> t.name || '_tenant_isolation' "
        "AND other.polpermissive) "
        "FROM unnest(%s::text[]) AS t(name) JOIN pg_class c ON c.oid = t.name::regclass "
        "LEFT JOIN pg_policy p ON p.polrelid = c.oid AND p.polname = t.name || '_tenant_isolation'",
        (list(tables),),
    ).fetchall()
    states = {str(row[0]): tuple(row[1:]) for row in rows}
    want = f"(tenant_id = current_setting('{TENANT_GUC}'::text, true))"
    return [
        table
        for table in tables
        if (state := states.get(table)) is None
        or state != (True, True, True, want, want, True, "*", True, True)
    ]


def _absent_tables(conn: Connection, tables: tuple[str, ...]) -> list[str]:
    """The `tables`, in order, that do not exist, read in one catalog query (CCA PERF-001)."""
    absent = {
        str(name)
        for (name,) in conn.execute(
            "SELECT t.name FROM unnest(%s::text[]) AS t(name) WHERE to_regclass(t.name) IS NULL",
            (list(tables),),
        ).fetchall()
    }
    return [table for table in tables if table in absent]


def _require_tenant_isolation(conn: Connection, table: str, message: str) -> None:
    """Refuse `table` unless it enforces the one tenant-isolation policy every table here uses."""
    if _tenant_isolation_drift(conn, (table,)):
        raise SchemaIncompatible(message)


def _validate_idempotency_receipt_schema(conn: Connection) -> None:
    """Validate the operational replay table and its tenant-isolation policy."""
    for table in IDEMPOTENCY_RECEIPT_TABLES:
        if not (row := conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()) or not row[0]:
            raise SchemaIncompatible(f"idempotency receipt schema drift: missing table {table}")
        _require_tenant_isolation(
            conn, table, f"idempotency receipt table {table!r} row-level-security policy drift"
        )


def _require_enabled_triggers(
    conn: Connection, triggers: tuple[tuple[str, str], ...], family: str
) -> None:
    """Refuse unless every `(trigger, table)` exists and fires for an ordinary session, read in
    one catalog query however many triggers are named.
    """
    rows = conn.execute(
        "SELECT w.trigger_name, w.table_name, t.tgenabled "
        "FROM unnest(%s::text[], %s::text[]) WITH ORDINALITY AS w(trigger_name, table_name, ord) "
        "LEFT JOIN pg_trigger t ON t.tgrelid = w.table_name::regclass "
        "AND t.tgname = w.trigger_name AND NOT t.tgisinternal ORDER BY w.ord",
        ([trigger for trigger, _ in triggers], [table for _, table in triggers]),
    ).fetchall()
    for trigger, table, enabled in rows:
        if enabled not in {"O", "A"}:
            raise SchemaIncompatible(
                f"{family} schema drift: trigger {trigger} on {table} is missing or not enabled for ordinary sessions"
            )


#: The schema that fact and supersession state depends on: tenant-isolated
#: tables, and triggers with the table each fires on. The revision trigger is what moves
#: `GenerationStore.supersession_graph`'s cache key on a withdrawal; without it a stale supersession
#: graph keeps being served.
_FACT_STATE_OBJECTS: dict[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] = {
    "0018": ((), (("recall_fact_ledger_no_update", "recall_fact_ledger_events"),)),
    "0019": ((), (("recall_evidence_cards_no_update", "recall_evidence_cards"),)),
    "0021": (
        (),
        (("recall_fact_materialization_immutable_event", "recall_fact_materialization_outbox"),),
    ),
    "0029": (
        FACT_REDACTION_TABLES,
        (
            ("recall_fact_redactions_no_update", "recall_fact_redactions"),
            ("recall_fact_materialization_no_delete", "recall_fact_materialization_outbox"),
        ),
    ),
    "0030": (FACT_CURRENT_TABLES, ()),
    "0034": (
        SUPERSESSION_REVISION_TABLES,
        (("recall_supersession_revision_insert", "recall_audit_events"),),
    ),
    "0037": (
        FACT_OBSERVATION_TABLES,
        (("recall_fact_observations_no_update", "recall_fact_observations"),),
    ),
    "0039": (FACT_PROBE_RESERVATION_TABLES, ()),
    "0048": (PRUNED_HOLD_TABLES, ()),
    "0049": (TEAM_DECISION_TABLES, ()),
}


def _validate_fact_state_schema(conn: Connection, packaged: set[str]) -> None:
    """Validate the tenant-isolated fact and supersession tables and triggers.

    These stay out of `GENERATION_TABLES` so that list's grants are not demanded of a database
    at an earlier migration. This runs only once every PACKAGED migration is applied
    (`check_schema` raises `SchemaTooOld` first), so each object is required exactly when the
    package ships the migration that creates it. Until this existed, a dropped table, a dropped
    policy, NO FORCE ROW LEVEL SECURITY or a dropped trigger on them reported compatible and
    served (CCA DAT-003).
    """
    shipped = [objects for version, objects in _FACT_STATE_OBJECTS.items() if version in packaged]
    tables = tuple(table for version_tables, _ in shipped for table in version_tables)
    if missing := _absent_tables(conn, tables):
        raise SchemaIncompatible(f"fact state schema drift: missing table {missing[0]}")
    if drifted := _tenant_isolation_drift(conn, tables):
        raise SchemaIncompatible(f"fact state table {drifted[0]!r} row-level-security policy drift")
    triggers = tuple(trigger for _, version_triggers in shipped for trigger in version_triggers)
    _require_enabled_triggers(conn, triggers, "fact state")


#: The uniqueness keys recall_chunks_v1 writes rely on, by the migration that creates each: the
#: primary key of 0008 and the one-chunk-per-position index of 0036. The chunk writers use plain
#: INSERTs, so without these a duplicate is stored instead of refused.
_CHUNK_UNIQUE_KEYS: dict[str, tuple[str, ...]] = {
    "0008": ("tenant_id", "generation_id", "chunk_id"),
    "0036": ("tenant_id", "generation_id", "source_uri", "chunk_ordinal"),
}

#: The triggers of migration 0011 that keep a published calibration and its query set immutable.
_CALIBRATION_TRIGGERS: tuple[tuple[str, str], ...] = (
    ("recall_calibrations_payload_immutable", "recall_calibrations"),
    ("recall_calibration_query_sets_immutable", "recall_calibration_query_sets"),
)

#: The migration that creates the tenant-isolated learned sparse table `SPARSE_TABLE`.
_LEARNED_SPARSE_MIGRATION = "0012"


def _validate_generation_schema(
    conn: Connection, dim: int, packaged: set[str], *, enforce_dimension: bool
) -> None:
    """Validate the global v1 generation boundary after migration 0008."""
    if missing_tables := _absent_tables(conn, GENERATION_TABLES):
        raise SchemaIncompatible(f"generation schema drift: missing tables {missing_tables}")

    if drifted := _tenant_isolation_drift(conn, GENERATION_TABLES):
        raise SchemaIncompatible(
            f"generation table {drifted[0]!r} row-level-security policy drift"
        )
    if "0011" in packaged:
        _require_enabled_triggers(conn, _CALIBRATION_TRIGGERS, "calibration")

    rows = conn.execute(
        "SELECT c.relname, i.indisvalid FROM pg_index i "
        "JOIN pg_class c ON c.oid = i.indexrelid "
        "WHERE i.indrelid = 'recall_chunks_v1'::regclass"
    ).fetchall()
    valid = {str(name) for name, is_valid in rows if is_valid}
    expected = {"recall_chunks_v1_tsv_idx", "recall_chunks_v1_embedding_idx"}
    if missing := sorted(expected - valid):
        raise SchemaIncompatible(f"generation schema drift: missing/invalid indexes {missing}")

    for version, key in _CHUNK_UNIQUE_KEYS.items():
        if version not in packaged:
            continue
        unique = conn.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_index i "
            "WHERE i.indrelid = 'recall_chunks_v1'::regclass "
            "AND i.indisunique AND i.indisvalid AND i.indimmediate AND NOT i.indisexclusion "
            "AND i.indpred IS NULL AND i.indexprs IS NULL AND i.indnkeyatts = %s "
            "AND ARRAY(SELECT a.attname FROM unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord) "
            "JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum "
            "WHERE k.ord <= i.indnkeyatts ORDER BY a.attname) = %s::name[])",
            (len(key), sorted(key)),
        ).fetchone()
        if not unique or not unique[0]:
            raise SchemaIncompatible(
                f"generation schema drift: recall_chunks_v1 lacks a valid unique key on {list(key)}"
            )

    if enforce_dimension:
        row = conn.execute(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = 'recall_chunks_v1'::regclass AND attname = 'embedding'"
        ).fetchone()
        actual_dim = row[0] if row else None
        if actual_dim != dim:
            raise SchemaIncompatible(
                f"recall_chunks_v1 uses vector({actual_dim}), requested dimension is {dim}"
            )


def _create_ledger(conn: Connection) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {LEDGER_TABLE} (
            target_table TEXT NOT NULL,
            version TEXT NOT NULL,
            filename TEXT NOT NULL,
            checksum CHAR(64) NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('running', 'failed', 'applied')),
            started_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
            applied_at TIMESTAMPTZ,
            error TEXT,
            applied_by TEXT NOT NULL DEFAULT current_user,
            PRIMARY KEY (target_table, version)
        )
        """
    )


#: The oldest pgvector this package serves. Filtered dense search sets `hnsw.iterative_scan`
#: (`recall/store_dense.py`, `_HNSW_FILTERED_TUNING_SQL`), which pgvector added in 0.8.0.
PGVECTOR_MIN_VERSION = (0, 8, 0)


def pgvector_version_problem(version: str) -> str | None:
    """Why `version` of the `vector` extension cannot serve this package, or None if it can."""
    parts = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", version)
    floor = ".".join(str(part) for part in PGVECTOR_MIN_VERSION)
    if parts is None:
        return f"pgvector version {version!r} cannot be read; this install needs {floor} or newer"
    found = tuple(int(part or 0) for part in parts.groups())
    if found < PGVECTOR_MIN_VERSION:
        return (
            f"pgvector {version} is older than {floor}, which this install needs; run "
            "`ALTER EXTENSION vector UPDATE;` after installing a newer pgvector package"
        )
    return None


def _require_pgvector_floor(conn: Connection) -> None:
    """Refuse before any migration runs when the installed, or about to be installed, pgvector
    is too old. 0001 creates the extension at the server's default version when it is absent."""
    row = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    if row is None:
        row = conn.execute(
            "SELECT default_version FROM pg_available_extensions WHERE name = 'vector'"
        ).fetchone()
    if row is None:
        return
    if problem := pgvector_version_problem(str(row[0])):
        raise SchemaError(problem)


def _require_migration_privileges(conn: Connection) -> None:
    row = conn.execute(
        "SELECT has_schema_privilege(current_user, current_schema(), 'CREATE')"
    ).fetchone()
    if not row or not row[0]:
        raise PermissionError(
            "schema apply requires the migration role (CREATE on the target schema); "
            "use the migration DSN, not the serving DSN"
        )


def _mark_running(conn: Connection, ledger_target: str, migration: Migration) -> None:
    # Older migrators recorded accepted unquoted targets with their original case. Keep
    # every validated alias in the same retry state rather than stranding its old row.
    conn.execute(
        f"UPDATE {LEDGER_TABLE} SET filename = %s, checksum = %s, state = 'running', "
        "started_at = clock_timestamp(), applied_at = NULL, error = NULL "
        "WHERE translate(target_table, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', "
        "'abcdefghijklmnopqrstuvwxyz') = %s AND version = %s",
        (migration.filename, migration.checksum, ledger_target, migration.version),
    )
    conn.execute(
        f"""
        INSERT INTO {LEDGER_TABLE}
            (target_table, version, filename, checksum, state, started_at, applied_at, error)
        VALUES (%s, %s, %s, %s, 'running', clock_timestamp(), NULL, NULL)
        ON CONFLICT (target_table, version) DO UPDATE SET
            filename = EXCLUDED.filename,
            checksum = EXCLUDED.checksum,
            state = 'running',
            started_at = clock_timestamp(),
            applied_at = NULL,
            error = NULL
        """,
        (ledger_target, migration.version, migration.filename, migration.checksum),
    )


def _mark_failed(
    conn: Connection, ledger_target: str, migration: Migration, exc: BaseException
) -> None:
    conn.execute(
        f"UPDATE {LEDGER_TABLE} SET state = 'failed', error = %s "
        "WHERE translate(target_table, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', "
        "'abcdefghijklmnopqrstuvwxyz') = %s AND version = %s",
        (f"{type(exc).__name__}: {exc}"[:2000], ledger_target, migration.version),
    )


def _mark_applied(conn: Connection, ledger_target: str, migration: Migration) -> None:
    conn.execute(
        f"UPDATE {LEDGER_TABLE} SET state = 'applied', applied_at = clock_timestamp(), error = NULL "
        "WHERE translate(target_table, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', "
        "'abcdefghijklmnopqrstuvwxyz') = %s AND version = %s",
        (ledger_target, migration.version),
    )


def _run_transactional(
    conn: Connection,
    table: str,
    dim: int,
    migration: Migration,
    ledger_target: str,
) -> None:
    sql, _ = _render(migration, table, dim)
    with conn.transaction():
        _mark_running(conn, ledger_target, migration)
        conn.execute(sql)
        _mark_applied(conn, ledger_target, migration)


def _run_concurrent_index(
    conn: Connection,
    table: str,
    dim: int,
    migration: Migration,
    ledger_target: str,
) -> None:
    sql, index = _render(migration, table, dim)
    if index is None:  # pragma: no cover - load_migrations enforces this shape
        raise AssertionError("concurrent migration has no index marker")
    _mark_running(conn, ledger_target, migration)
    try:
        row = conn.execute(
            "SELECT i.indisvalid FROM pg_class c JOIN pg_index i ON i.indexrelid = c.oid "
            "WHERE c.oid = to_regclass(%s)",
            (index,),
        ).fetchone()
        if row and not row[0]:
            conn.execute(f"DROP INDEX CONCURRENTLY {index}")
        conn.execute(sql)
        valid = conn.execute(
            "SELECT i.indisvalid FROM pg_class c JOIN pg_index i ON i.indexrelid = c.oid "
            "WHERE c.oid = to_regclass(%s)",
            (index,),
        ).fetchone()
        if not valid or not valid[0]:
            raise InterruptedConcurrentIndex(
                f"migration {migration.filename} did not leave valid index {index!r}"
            )
    except BaseException as exc:
        _mark_failed(conn, ledger_target, migration, exc)
        raise
    _mark_applied(conn, ledger_target, migration)


def apply_migrations(
    migration_dsn: str, *, table: str = DEFAULT_TABLE, dim: int
) -> tuple[MigrationState, ...]:
    """Apply pending migrations under a database-wide session advisory lock shared with `compact_tables`."""
    table = _validate_target(table, dim)
    migrations = load_migrations()
    applied_now: list[MigrationState] = []
    with _connect(migration_dsn) as conn:
        _require_migration_privileges(conn)
        _require_pgvector_floor(conn)
        with _holding_migration_lock(conn):
            _create_ledger(conn)
            _validate_existing_table(conn, table, dim)
            table_existing = _read_applied(conn, table)
            global_existing = _read_applied(conn, GLOBAL_MIGRATION_TARGET)
            known = {m.version for m in migrations}
            if unknown := sorted((set(table_existing) | set(global_existing)) - known):
                raise SchemaTooNew(
                    f"table {table!r} has unknown schema migration(s) {unknown}; upgrade RE-call"
                )
            global_migrations = tuple(
                migration for migration in migrations if migration.version >= GLOBAL_MIGRATION_START
            )
            if table != DEFAULT_TABLE and any(
                migration.version not in global_existing for migration in global_migrations
            ):
                raise SchemaTooOld(
                    "global generation migrations must be applied through the default `chunks` "
                    "target before migrating custom/evaluation tables"
                )
            for migration in migrations:
                ledger_target = (
                    GLOBAL_MIGRATION_TARGET
                    if migration.version >= GLOBAL_MIGRATION_START
                    else table
                )
                existing = (
                    global_existing if ledger_target == GLOBAL_MIGRATION_TARGET else table_existing
                )
                row = existing.get(migration.version)
                if row is not None:
                    checksum, state, _applied_at, _error, applied_filename = row
                    if checksum != migration.checksum:
                        raise _checksum_mismatch(
                            migration, applied_filename,
                            f"applied migration {migration.filename} checksum drift",
                        )
                    if state == "applied":
                        continue
                if migration.transactional:
                    _run_transactional(conn, table, dim, migration, ledger_target)
                else:
                    _run_concurrent_index(conn, table, dim, migration, ledger_target)
                applied_now.append(
                    MigrationState(
                        migration.version,
                        migration.filename,
                        migration.checksum,
                        "applied",
                    )
                )
            _validate_current_schema(conn, table, dim, known)
    return tuple(applied_now)


def compact_tables(migration_dsn: str, *, table: str = DEFAULT_TABLE) -> tuple[str, ...]:
    """`REPACK (CONCURRENTLY)` the legacy table and every `COMPACT_TABLES` table that exists.

    Moves the live rows into new files, so bytes `recall forget` erased leave the data files, and
    returns one report line per table. Needs the tables' owner (the migration role) and holds the
    migration lock, so it never overlaps `apply_migrations`.
    """
    table = _chunk_table(table)
    lines: list[str] = []
    with _connect(migration_dsn) as conn:

        def scalar(query: str, *params: object) -> object:
            row = conn.execute(query, params).fetchone()
            return row[0] if row else None

        version = int(str(scalar("SHOW server_version_num")))
        if version < REPACK_MIN_SERVER_VERSION_NUM:
            raise CompactionUnsupported(
                f"schema compact needs PostgreSQL 19 or later for REPACK (CONCURRENTLY); this "
                f"server reports {version}. Before 19 the only rewrite is VACUUM FULL, which locks "
                "each table against reads and writes for its whole run: run it yourself, in a "
                "maintenance window, if that is acceptable."
            )
        with _holding_migration_lock(conn):
            for name in (table, *COMPACT_TABLES):
                size = "SELECT pg_size_pretty(pg_total_relation_size(%s))"
                if scalar("SELECT to_regclass(%s)", name) is None:
                    lines.append(f"{name}: absent, skipped")
                    continue
                before = scalar(size, name)
                started = time.monotonic()
                conn.execute(f"REPACK (CONCURRENTLY) {name}")
                after = scalar(size, name)
                lines.append(f"{name}: {before} -> {after} in {time.monotonic() - started:.1f}s")
    lines.append(
        "Not reached by a rewrite: the WAL, replicas, backups, and filesystem blocks the old files "
        "occupied."
    )
    return tuple(lines)


def check_schema(conn: Connection, *, table: str = DEFAULT_TABLE, dim: int) -> None:
    """Fail unless the schema exactly matches this package. Executes SELECT only."""
    table = _validate_target(table, dim)
    migrations = load_migrations()
    table_applied = _read_applied(conn, table)
    global_applied = _read_applied(conn, GLOBAL_MIGRATION_TARGET)
    known = {m.version for m in migrations}
    if unknown := sorted((set(table_applied) | set(global_applied)) - known):
        raise SchemaTooNew(
            f"table {table!r} has unknown migration(s) {unknown}; upgrade the application"
        )
    pending: list[str] = []
    for migration in migrations:
        applied = global_applied if migration.version >= GLOBAL_MIGRATION_START else table_applied
        row = applied.get(migration.version)
        if row is not None and row[0] != migration.checksum:
            raise _checksum_mismatch(
                migration, row[4],
                f"migration {migration.filename} checksum does not match the running package",
            )
        if row is None or row[1] != "applied":
            pending.append(migration.version)
    if pending:
        raise SchemaTooOld(
            f"table {table!r} needs schema migration(s) {pending}; run `recall schema apply`"
        )
    _validate_current_schema(conn, table, dim, known)
