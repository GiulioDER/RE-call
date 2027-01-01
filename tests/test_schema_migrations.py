"""Versioned schema migration and serving-role regression coverage."""

from __future__ import annotations

import re
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest

from recall.cli import main as cli_main
from recall.fact_current import PostgresTables
from recall.schema import (
    CONTROL_PLANE_READ_TABLES,
    CONTROL_PLANE_SEQUENCES,
    CONTROL_PLANE_WRITE_TABLES,
    GENERATION_TABLES,
    IDEMPOTENCY_RECEIPT_TABLES,
    GLOBAL_MIGRATION_TARGET,
    LEDGER_TABLE,
    MIGRATION_LOCK_NAME,
    MIGRATION_LOCK_WAIT_SECONDS,
    ConcurrentMigrator,
    MigrationChecksumMismatch,
    SchemaError,
    SchemaTooNew,
    SchemaIncompatible,
    SchemaTooOld,
    apply_migrations,
    controller_grants,
    load_migrations,
    schema_plan,
    schema_status,
    serving_grants,
)
from recall.store import PgVectorStore
from recall.types import Chunk
from tests.conftest import TEST_DSN, requires_db

DIM = 4
LATEST_MIGRATION_VERSION = load_migrations()[-1].version


def _name(prefix: str) -> str:
    return prefix + uuid.uuid4().hex[:10]


@contextmanager
def _target(prefix: str = "mig_"):
    table = _name(prefix)
    try:
        yield table
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
            if conn.execute("SELECT to_regclass(%s)", (LEDGER_TABLE,)).fetchone()[0]:
                conn.execute(
                    f"DELETE FROM {LEDGER_TABLE} WHERE target_table = %s", (table,)
                )


def test_packaged_migrations_have_committed_checksums_and_explicit_modes():
    """FIX-004/FIX-005 add revision and concurrent latest-record-index migrations.

    Removing only the two new migration files and their manifest entries must fail this strict
    inventory assertion. The mutation RED/GREEN receipt is recorded with the audit.
    """
    migrations = load_migrations()
    assert [m.version for m in migrations] == [f"{n:04d}" for n in range(1, 50)]
    assert migrations[0].transactional
    assert migrations[7].transactional
    assert all(m.concurrent_index for m in (*migrations[1:7], *migrations[8:10]))
    assert migrations[10].transactional
    assert migrations[13].transactional  # 0014_calibration_carry_forward
    assert migrations[14].concurrent_index  # 0015_learned_sparse_chunk_index
    assert migrations[15].transactional  # 0016_semantic_graph_foundation
    assert migrations[16].transactional  # 0017_dependency_invalidation
    assert migrations[17].transactional  # 0018_provenance_fact_ledger
    assert migrations[18].transactional  # 0019_provenance_evidence_cards
    assert migrations[19].transactional  # 0020_fix_fact_ledger_policy
    assert migrations[20].transactional  # 0021_provenance_materialization_outbox
    assert migrations[21].transactional  # 0022_provenance_protected_append
    assert migrations[22].transactional  # 0023_provenance_deterministic_hardening
    assert migrations[24].transactional  # 0025_allow_supersedes_graph_relations
    assert migrations[25].transactional  # 0026_fact_ledger_retraction
    assert migrations[26].transactional  # 0027_fact_ledger_gc_retraction
    assert migrations[27].transactional  # 0028_validate_fact_ledger_retraction
    assert migrations[28].transactional  # 0029_fact_value_redaction
    assert migrations[29].transactional  # 0030_fact_current_table
    assert migrations[30].concurrent_index == "recall_fact_ledger_order_idx"  # 0031_fact_ledger_order_index
    assert migrations[31].transactional  # 0032_fact_ledger_withdrawal
    assert migrations[32].transactional  # 0033_validate_fact_ledger_withdrawal
    assert migrations[33].transactional  # 0034_supersession_revision
    assert migrations[34].concurrent_index == "recall_supersession_latest_idx"  # 0035
    assert migrations[35].concurrent_index == "recall_chunks_v1_source_ordinal_uidx"  # 0036
    assert migrations[36].transactional  # 0037_fact_observations
    assert migrations[37].concurrent_index == "__RECALL_TABLE___tenant_indexed_at_idx"  # 0038
    assert migrations[38].transactional  # 0039_fact_probe_reservations
    assert migrations[39].concurrent_index == "recall_fact_observations_probe_cooldown_idx"  # 0040
    assert migrations[40].concurrent_index == "recall_fact_current_instant_idx"  # 0041
    assert migrations[41].transactional  # 0042_outbox_snapshot_follows_ledger
    assert migrations[42].transactional  # 0043_redaction_marker_keeps_window
    assert migrations[43].transactional  # 0044_tenant_erase_covers_tenant
    assert migrations[44].transactional  # 0045_redaction_marker_is_json_true
    assert migrations[45].transactional  # 0046_tenant_erase_covers_observations
    assert migrations[46].transactional  # 0047_fact_receipt_value_matching
    assert migrations[47].transactional  # 0048_pruned_supersession_holds
    assert migrations[48].transactional  # 0049_team_decisions
    assert len({m.checksum for m in migrations}) == len(migrations)


def test_store_schema_check_delegates_to_read_only_checker(monkeypatch):
    """The serving API cannot accidentally reach the legacy DDL implementation."""
    store = PgVectorStore.__new__(PgVectorStore)
    store._table = "chunks"
    store._dim = DIM
    store._closed = False
    store._pool = None
    store._conn = object()
    seen: list[tuple[object, str, int]] = []

    def fake_check(conn, *, table, dim):
        seen.append((conn, table, dim))

    monkeypatch.setattr("recall.schema.check_schema", fake_check)
    store.check_schema()
    assert seen == [(store._conn, "chunks", DIM)]


@requires_db
def test_serving_check_refuses_pending_migrations_without_creating_the_table():
    with _target() as table, PgVectorStore(TEST_DSN, dim=DIM, table=table) as store:
        with pytest.raises(SchemaTooOld, match="schema migration"):
            store.check_schema()
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            assert conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0] is None


@requires_db
def test_fresh_apply_repeated_apply_and_plan_is_read_only():
    with _target() as table:
        before = schema_plan(TEST_DSN, table=table, dim=DIM)
        assert len(before) == 7
        # `plan` must not bootstrap its own ledger.
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            existed_before = conn.execute(
                "SELECT to_regclass(%s)", (LEDGER_TABLE,)
            ).fetchone()[0]
        assert len(schema_plan(TEST_DSN, table=table, dim=DIM)) == 7
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            existed_after = conn.execute(
                "SELECT to_regclass(%s)", (LEDGER_TABLE,)
            ).fetchone()[0]
        assert existed_after == existed_before

        applied = apply_migrations(TEST_DSN, table=table, dim=DIM)
        assert [m.version for m in applied] == [f"{n:04d}" for n in range(1, 8)]
        assert apply_migrations(TEST_DSN, table=table, dim=DIM) == ()
        status = schema_status(TEST_DSN, table=table, dim=DIM)
        assert status.compatible and status.current_version == LATEST_MIGRATION_VERSION

        with PgVectorStore(TEST_DSN, dim=DIM, table=table) as store:
            store.check_schema()


@requires_db
def test_dropping_a_table_erases_only_its_pruned_supersession_holds(make_store) -> None:
    """See `red_proofs.toml#supersession-prune-drop-leaves-archived-holds`."""
    dropped, kept = make_store(DIM), make_store(DIM)
    source = "/notes/revised.md"
    note = Chunk("revised", source, "Revised note", {"file": "revised.md", "supersedes_held": "draft.md"})
    scopes = [dropped.table, kept.table]
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (dropped.tenant,))
        try:
            for store in (dropped, kept):
                store.upsert([note], [[1.0, 0.0, 0.0, 0.0]])
                assert store.delete_sources([source]) == 1
                assert store.pruned_sources_for_erasure([source]) == {source: [source]}

            dropped.drop_table()
            assert conn.execute("SELECT to_regclass(%s)", (dropped.table,)).fetchone()[0] is None
            assert not dropped.pruned_sources_for_erasure([source]), "a dropped table retained its pruned hold"
            assert kept.pruned_sources_for_erasure([source]) == {source: [source]}
        finally:
            conn.execute(
                "DELETE FROM recall_pruned_supersession_holds WHERE tenant_id = %s AND scope = ANY(%s)",
                (dropped.tenant, scopes),
            )


#: The tables `recall forget` deletes from or rewrites, besides the legacy table `--table` names
#: (migration 0029's `recall_redact_fact_values`, and the generation erase path), and the
#: observations `recall provenance erase` rewrites.
_COMPACTED = (
    "recall_chunks_v1",
    "recall_pruned_supersession_holds",
    "recall_fact_ledger_events",
    "recall_evidence_cards",
    "recall_fact_materialization_outbox",
    "recall_idempotency_receipts",
    "recall_fact_current",
    "recall_fact_current_events",
    "recall_fact_current_state",
    "recall_fact_observations",
)


def _server_version_num() -> int:
    with psycopg.connect(TEST_DSN) as conn:
        return int(conn.execute("SHOW server_version_num").fetchone()[0])


def _relfilenodes(tables: tuple[str, ...]) -> dict[str, int]:
    with psycopg.connect(TEST_DSN) as conn:
        return {
            t: conn.execute("SELECT relfilenode FROM pg_class WHERE oid = to_regclass(%s)", (t,)).fetchone()[0]
            for t in tables
        }


@requires_db
def test_schema_compact_rewrites_the_chunk_and_fact_tables(capsys):
    """`schema compact` moves every chunk and fact table into new files, so bytes `forget` erased
    leave the live data files; a VACUUM only marks their space reusable.

    Red proof: with `REPACK` removed from `recall.schema.compact_tables` (each table reported but
    not rewritten), this fails on the `unchanged == []` assertion naming every table; with the
    fact tables dropped from `COMPACT_TABLES`, it fails naming the fact tables. Runs on PostgreSQL 19
    only (CI job `test-pg19`); the refusal test below covers older servers.
    """
    if _server_version_num() < 190000:
        pytest.skip("REPACK needs PostgreSQL 19; test_schema_compact_refuses_before_postgresql_19 covers this server")
    with _target("cmp_") as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        tables = (table, *_COMPACTED)
        before = _relfilenodes(tables)
        cli_main(["--serving-dsn", TEST_DSN, "--table", table, "--migration-dsn", TEST_DSN, "schema", "compact"])
        report = capsys.readouterr().out
        after = _relfilenodes(tables)
    unchanged = [t for t in tables if before[t] == after[t]]
    assert unchanged == [], f"not rewritten: {unchanged}"
    assert all(t in report for t in tables), report


class _RecordingConnection:
    """Answers the queries `compact_tables` makes and records every statement, in order."""

    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple]] = []

    def __enter__(self) -> "_RecordingConnection":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, query: str, params: tuple = ()):
        self.statements.append((query, tuple(params)))
        if query.startswith("REPACK"):
            raise psycopg.errors.LockNotAvailable("canceling statement due to lock timeout")
        answers = {
            "SHOW server_version_num": "190000",
            "SHOW lock_timeout": "7s",
            "SHOW statement_timeout": "2min",
        }
        if query.startswith("SELECT pg_try_advisory_lock"):
            value: object = True
        elif query.startswith("SELECT to_regclass"):
            value = params[0]
        else:
            value = answers.get(query)
        return _Rows(value)


class _Rows:
    def __init__(self, value: object) -> None:
        self._value = value

    def fetchone(self):
        return (self._value,)


def test_schema_compact_restores_both_timeouts_before_releasing_the_lock(monkeypatch):
    """red_proofs.toml#schema-compact-restores-timeouts-under-the-migration-lock"""
    import recall.schema as schema

    conn = _RecordingConnection()
    monkeypatch.setattr(schema, "_connect", lambda _dsn: conn)
    with pytest.raises(psycopg.errors.LockNotAvailable):
        schema.compact_tables("postgresql://migrator@localhost/recall")
    restored = {
        params for query, params in conn.statements if query.startswith("SELECT set_config(")
    }
    unlock = next(
        index for index, (query, _params) in enumerate(conn.statements)
        if query.startswith("SELECT pg_advisory_unlock")
    )
    last_restore = max(
        (index for index, (query, _params) in enumerate(conn.statements)
         if query.startswith("SELECT set_config(")),
        default=len(conn.statements),
    )
    assert restored == {("2min",), ("7s",)}, conn.statements
    assert last_restore < unlock, conn.statements


@requires_db
def test_schema_compact_refuses_before_postgresql_19():
    """Before 19 the only rewrite is `VACUUM FULL`, which blocks the table; the command must say so
    instead of running it.

    Red proof: on PostgreSQL 18 with the version gate in `recall.schema.compact_tables` removed, the
    server is asked to run `REPACK` and this fails on the `VACUUM FULL` assertion.
    """
    if _server_version_num() >= 190000:
        pytest.skip("this server has REPACK; test_schema_compact_rewrites_the_chunk_and_fact_tables covers it")
    try:
        cli_main(["--serving-dsn", TEST_DSN, "--migration-dsn", TEST_DSN, "schema", "compact"])
        message = "no refusal"
    except SystemExit as exc:
        message = str(exc)
    except psycopg.Error as exc:
        message = f"the server was asked to run it: {exc}"
    assert "VACUUM FULL" in message, message


def test_schema_compact_needs_the_migration_dsn(monkeypatch):
    """The serving role must not own the tables, so compaction never falls back to its DSN.

    Red proof: with the check in `_cmd_schema` replaced by a fallback to the serving DSN (as
    `status` and `plan` fall back), this fails on the `--migration-dsn` assertion with "it
    connected: connection timeout expired"."""
    import recall.cli as cli_mod

    monkeypatch.setattr(cli_mod, "DEFAULT_MIGRATION_DSN", None)
    try:
        cli_main(["--serving-dsn", "postgresql://u:p@localhost:1/x", "schema", "compact"])
        message = "no refusal"
    except SystemExit as exc:
        message = str(exc)
    except psycopg.Error as exc:
        message = f"it connected: {exc}"
    assert "--migration-dsn" in message, message


@requires_db
def test_schema_cli_plan_apply_and_status_are_wired(capsys):
    with _target("cli_mig_") as table:
        base = ["--serving-dsn", TEST_DSN, "--table", table]
        cli_main([*base, "schema", "--dim", str(DIM), "plan"])
        planned = capsys.readouterr().out
        assert "would apply 0001" in planned and "would apply 0007" in planned
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            assert conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0] is None
            assert conn.execute(
                f"SELECT count(*) FROM {LEDGER_TABLE} WHERE target_table = %s", (table,)
            ).fetchone()[0] == 0

        cli_main(
            [
                *base,
                "--migration-dsn",
                TEST_DSN,
                "schema",
                "--dim",
                str(DIM),
                "apply",
            ]
        )
        applied = capsys.readouterr().out
        assert "applied 0001" in applied and "applied 0007" in applied
        cli_main([*base, "schema", "--dim", str(DIM), "status"])
        status = capsys.readouterr().out
        assert f"current: {LATEST_MIGRATION_VERSION}" in status and "compatible: yes" in status


@requires_db
def test_v08_table_is_adopted_without_rewriting_existing_data():
    with _target("v08_") as table:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                f"""
                CREATE TABLE {table} (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding vector({DIM}),
                    indexed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
                )
                """
            )
            conn.execute(
                f"INSERT INTO {table} (id, source, text, embedding) "
                "VALUES ('old', 'memo.md', 'preserve me', '[1,0,0,0]')"
            )

        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            # Adoption assigns the legacy row to tenant `default` AND turns on forced row level
            # security, so this verification read needs the GUC. Without it the policy matches
            # nothing, `fetchone()` returns None, and the assertion fails with a TypeError that
            # says nothing about tenancy. Invisible while the suite ran as a superuser, for whom
            # the policy is inert.
            conn.execute("SELECT set_config('recall.tenant_id', 'default', false)")
            row = conn.execute(
                f"SELECT tenant_id, id, source, text, first_indexed_at FROM {table}"
            ).fetchone()
            key = conn.execute(
                "SELECT array_length(conkey, 1) FROM pg_constraint "
                "WHERE conrelid = %s::regclass AND contype = 'p'",
                (table,),
            ).fetchone()
        assert row is not None, "the adopted row is not visible to this connection"
        assert row[:4] == ("default", "old", "memo.md", "preserve me")
        assert row[4] is None
        assert key == (2,)


@requires_db
def test_generation_migrations_are_recorded_once_in_the_global_ledger():
    migrations = load_migrations()
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        global_versions = conn.execute(
            f"SELECT version FROM {LEDGER_TABLE} WHERE target_table = %s ORDER BY version",
            (GLOBAL_MIGRATION_TARGET,),
        ).fetchall()
        duplicated = conn.execute(
            f"SELECT target_table, version FROM {LEDGER_TABLE} "
            "WHERE version >= '0008' AND target_table != %s",
            (GLOBAL_MIGRATION_TARGET,),
        ).fetchall()

    assert global_versions == [(migration.version,) for migration in migrations[7:]]
    assert duplicated == []


@requires_db
def test_checksum_drift_and_unknown_future_versions_fail_closed():
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute(
                f"UPDATE {LEDGER_TABLE} SET checksum = %s "
                "WHERE target_table = %s AND version = '0001'",
                ("0" * 64, table),
            )
        with pytest.raises(MigrationChecksumMismatch):
            schema_status(TEST_DSN, table=table, dim=DIM)
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            first = load_migrations()[0]
            conn.execute(
                f"UPDATE {LEDGER_TABLE} SET checksum = %s "
                "WHERE target_table = %s AND version = '0001'",
                (first.checksum, table),
            )
            conn.execute(
                f"INSERT INTO {LEDGER_TABLE} "
                "(target_table, version, filename, checksum, state, applied_at) "
                "VALUES (%s, '9999', '9999_future.sql', %s, 'applied', now())",
                (table, "f" * 64),
            )
        with pytest.raises(SchemaTooNew):
            schema_status(TEST_DSN, table=table, dim=DIM)


@requires_db
def test_advisory_lock_refuses_a_concurrent_migrator():
    """Take the migration lock for real, then hand it back explicitly rather than by closing.

    A session advisory lock is released when the *server-side* backend exits, and closing the
    connection only schedules that. Leaving the release to `with` therefore handed the rest of
    the suite a lock that was, for a moment, still held. Measured against this container: on an
    idle database another session never once observed the stale lock in 400 rounds, but with 16
    connections churning it observed it in 101 of 400, needing 2 to 4 further attempts before the
    lock cleared. A full run is the loaded case, so a test scheduled next by pytest-randomly could
    lose that race and error with `ConcurrentMigrator` from `apply_migrations`, which is what was
    seen about once in four full runs.

    `pg_advisory_unlock` returning true is the assertion that matters: it is true only when this
    session did hold the lock and has now released it, so it fails if the lock was never taken and
    it cannot pass while the release is still pending. Do not replace it with a check from a second
    connection that the lock is free. That check passes on an idle database whether or not the
    release is explicit, which makes it a guard that cannot fail on the machine you run it on.
    """
    lock_sql = "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))"
    unlock_sql = "SELECT pg_advisory_unlock(hashtextextended(%s, 0))"
    with _target() as table, psycopg.connect(TEST_DSN, autocommit=True) as blocker:
        assert blocker.execute(lock_sql, (MIGRATION_LOCK_NAME,)).fetchone() == (True,)
        with pytest.raises(ConcurrentMigrator):
            apply_migrations(TEST_DSN, table=table, dim=DIM)
        assert blocker.execute(unlock_sql, (MIGRATION_LOCK_NAME,)).fetchone() == (True,)


@requires_db
def test_migration_lock_waits_out_a_lock_that_is_merely_being_reaped():
    """`ConcurrentMigrator` reports a migrator that is running, not one that has just stopped.

    A session advisory lock outlives the exit of the process holding it, until the server reaps
    the backend. A migrator restarted straight after a kill, a Ctrl-C or a container restart
    therefore raced its own predecessor's lock and was refused for a condition that had already
    passed. The two cases are told apart by how long the lock is held: a real migrator holds for
    seconds to minutes, a lock awaiting reaping clears in milliseconds.

    The lock is genuinely held when `apply_migrations` is called and is only released part way
    through, so returning at all is the whole assertion: refusing on the first failed attempt
    raises here instead. Do not add a check that the call took at least `hold_for`. It cannot
    acquire the lock before the release, so that check passes however the code behaves.

    The companion is `test_advisory_lock_refuses_a_concurrent_migrator`, where the lock is never
    released and the refusal must still arrive. Together they pin the wait as bounded.
    """
    lock_sql = "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))"
    unlock_sql = "SELECT pg_advisory_unlock(hashtextextended(%s, 0))"
    hold_for = 0.3
    assert hold_for < MIGRATION_LOCK_WAIT_SECONDS, "the lock must clear inside the migrator's wait"
    with _target() as table, psycopg.connect(TEST_DSN, autocommit=True) as blocker:
        assert blocker.execute(lock_sql, (MIGRATION_LOCK_NAME,)).fetchone() == (True,)

        def release_shortly() -> None:
            time.sleep(hold_for)
            blocker.execute(unlock_sql, (MIGRATION_LOCK_NAME,))

        releaser = threading.Thread(target=release_shortly)
        releaser.start()
        try:
            applied = apply_migrations(TEST_DSN, table=table, dim=DIM)
        finally:
            releaser.join(timeout=30)
    assert applied


@requires_db
def test_interrupted_concurrent_index_phase_is_resumed():
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        migration = load_migrations()[1]
        index = f"{table}_tsv_idx"
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute(f"DROP INDEX {index}")
            conn.execute(
                f"UPDATE {LEDGER_TABLE} SET state = 'failed', error = 'simulated interruption' "
                "WHERE target_table = %s AND version = %s",
                (table, migration.version),
            )
        applied = apply_migrations(TEST_DSN, table=table, dim=DIM)
        assert [m.version for m in applied] == [migration.version]
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            assert conn.execute("SELECT to_regclass(%s)", (index,)).fetchone()[0]


@requires_db
def test_serving_check_detects_policy_and_index_drift_without_repairing_it():
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute(
                f"ALTER POLICY {table}_tenant_isolation ON {table} "
                "USING (true) WITH CHECK (true)"
            )
        with PgVectorStore(TEST_DSN, dim=DIM, table=table) as store:
            with pytest.raises(SchemaIncompatible, match="policy drift"):
                store.check_schema()
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            expression = conn.execute(
                "SELECT pg_get_expr(polqual, polrelid) FROM pg_policy WHERE polname = %s",
                (f"{table}_tenant_isolation",),
            ).fetchone()[0]
        assert expression == "true", "serving compatibility check mutated the policy"


@requires_db
@pytest.mark.parametrize(
    "drift",
    [
        "CREATE POLICY {table}_open ON {table} USING (true) WITH CHECK (true)",
        "DROP POLICY {table}_tenant_isolation ON {table}; "
        "CREATE POLICY {table}_tenant_isolation ON {table} AS RESTRICTIVE "
        "USING (tenant_id = current_setting('recall.tenant_id', true)) "
        "WITH CHECK (tenant_id = current_setting('recall.tenant_id', true))",
        "CREATE POLICY {table}_open ON {table} TO {role} USING (true) WITH CHECK (true)",
    ],
    ids=["extra_permissive_policy", "restrictive_named_policy", "permissive_policy_for_another_role"],
)
def test_serving_check_refuses_a_policy_set_that_does_not_isolate_tenants(drift):
    """Postgres ORs permissive policies, so only the named policy may be permissive and present.

    `schema_status` must refuse it too, checked as a role outside every role the drift names, as
    `recall schema status` runs as the migration role rather than the serving role.

    red_proofs.toml#schema-tenant-isolation-requires-sole-permissive-policy
    red_proofs.toml#schema-tenant-isolation-counts-permissive-policies-for-every-role
    """
    role = checker = None
    created: list[str] = []
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        privileges = conn.execute(
            "SELECT rolsuper, rolsuper OR rolcreaterole FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
    superuser = bool(privileges and privileges[0])
    if "{role}" in drift and not (privileges and privileges[1]):
        pytest.skip("RECALL_TEST_DSN's role cannot CREATE ROLE, which this case requires")
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        try:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                if "{role}" in drift:
                    role, checker = _name("recall_pol_"), _name("recall_chk_")
                    conn.execute(f'CREATE ROLE "{role}" NOLOGIN')
                    created.append(role)
                    conn.execute(f'CREATE ROLE "{checker}" NOLOGIN')
                    created.append(checker)
                    conn.execute(f'GRANT SELECT ON TABLE {LEDGER_TABLE} TO "{checker}"')
                conn.execute(drift.format(table=table, role=f'"{role}"'))
            with PgVectorStore(TEST_DSN, dim=DIM, table=table) as store:
                with pytest.raises(SchemaIncompatible, match="policy drift"):
                    store.check_schema()
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                # A superuser is a member of every role, so it checks as a role that is not.
                if checker and superuser:
                    conn.execute(f'SET ROLE "{checker}"')
                with pytest.raises(SchemaIncompatible, match="policy drift"):
                    schema_status(TEST_DSN, table=table, dim=DIM, conn=conn)
        finally:
            if created:
                with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                    conn.execute(f"DROP POLICY IF EXISTS {table}_open ON {table}")
                    for name in created:
                        conn.execute(f'REVOKE ALL ON TABLE {LEDGER_TABLE} FROM "{name}"')
                        conn.execute(f'DROP ROLE IF EXISTS "{name}"')


@requires_db
def test_serving_role_has_dml_but_cannot_run_ddl():
    # This one genuinely needs `CREATEROLE`: its subject is a privilege boundary between two
    # roles, so it has to make the second role. Skipped rather than failed when `RECALL_TEST_DSN`
    # names a role that cannot create one, which is now a supported way to run the suite. It is
    # not weakened: on any DSN that CAN provision (CI's included) it runs exactly as before.
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        may_provision = conn.execute(
            "SELECT rolsuper OR rolcreaterole FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
    if not (may_provision and may_provision[0]):
        pytest.skip("RECALL_TEST_DSN's role cannot CREATE ROLE, which this test's subject requires")
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        role = _name("recall_serve_")
        parts = urlsplit(TEST_DSN)
        serving_dsn = urlunsplit(
            parts._replace(netloc=f"{role}:test-password@{parts.hostname}:{parts.port or 5432}")
        )
        try:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(f'CREATE ROLE "{role}" LOGIN PASSWORD \'test-password\'')
                conn.execute(f'REVOKE CREATE ON SCHEMA public FROM "{role}"')
                conn.execute(f'GRANT USAGE ON SCHEMA public TO "{role}"')
                conn.execute(
                    f'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {table} TO "{role}"'
                )
                conn.execute(f'GRANT SELECT ON TABLE {LEDGER_TABLE} TO "{role}"')
                conn.execute(
                    f'GRANT SELECT, INSERT, UPDATE ON TABLE recall_supersession_revisions TO "{role}"'
                )
                conn.execute(f'GRANT SELECT, DELETE ON TABLE recall_pruned_supersession_holds TO "{role}"')
            with PgVectorStore(serving_dsn, dim=DIM, table=table) as store:
                store.check_schema()
                assert store.upsert(
                    [Chunk(id="one", source="memo.md", text="hello", metadata={})],
                    [[1.0, 0.0, 0.0, 0.0]],
                ) == 1
                assert store.source_content_hashes() == {"memo.md": ""}
            with pytest.raises(PermissionError, match="migration role"):
                apply_migrations(serving_dsn, table=table, dim=DIM)
            with psycopg.connect(serving_dsn, autocommit=True) as conn:
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN forbidden integer")
        finally:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(
                    f'REVOKE ALL PRIVILEGES ON TABLE {table}, {LEDGER_TABLE}, '
                    f'recall_supersession_revisions, recall_pruned_supersession_holds FROM "{role}"'
                )
                conn.execute(f'REVOKE USAGE ON SCHEMA public FROM "{role}"')
                conn.execute(f'DROP ROLE IF EXISTS "{role}"')


@contextmanager
def _fresh_database(prefix: str = "migdb_"):
    """A throwaway database with no migration ledger, so the global migrations really run.

    The shared test database already carries 0008-0011 in the global ledger, so they are
    skipped for any custom target table. Adopting a *populated* v0.8 install is only
    reachable on a database where they have never been applied.
    """
    name = _name(prefix)
    parts = urlsplit(TEST_DSN)
    if not parts.scheme:
        # Same hazard the sibling helper guards: a libpq keyword/value DSN has no URI parts, so
        # rebuilding it yields a string libpq cannot parse.
        pytest.skip("non-URI RECALL_TEST_DSN; cannot derive an admin DSN")
    admin = urlunsplit(parts._replace(path="/postgres"))
    scratch = urlunsplit(parts._replace(path=f"/{name}"))
    with psycopg.connect(admin, autocommit=True) as conn:
        try:
            conn.execute(f'CREATE DATABASE "{name}"')
        except psycopg.errors.InsufficientPrivilege:
            pytest.skip("RECALL_TEST_DSN role cannot CREATE DATABASE")
    try:
        yield scratch
    finally:
        with psycopg.connect(admin, autocommit=True) as conn:
            # WITH (FORCE) terminates and drops atomically. pg_terminate_backend returns as
            # soon as SIGTERM is delivered, not once the backend has exited, so a plain DROP
            # could still fail with ObjectInUse from inside this finally, replacing the real
            # test failure and leaking a uniquely-named database on every retry.
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@requires_db
def test_non_bypass_migration_owner_can_drop_a_table_with_pruned_holds() -> None:
    """The table owner can clear all its archived holds while the archive retains forced RLS."""
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    role, password = _name("hold_owner_"), uuid.uuid4().hex
    table, source = _name("drop_holds_"), "/notes/revised.md"
    role_id = sql.Identifier(role)
    with psycopg.connect(TEST_DSN, autocommit=True) as admin:
        allowed = admin.execute("SELECT rolsuper FROM pg_roles WHERE rolname = current_user").fetchone()
        if not allowed or not allowed[0]:
            pytest.skip("RECALL_TEST_DSN role cannot transfer the isolated migration objects")
        admin.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} NOSUPERUSER NOBYPASSRLS").format(
            role_id, sql.Literal(password),
        ))
        try:
            with _fresh_database(prefix="holdowner_") as dsn, psycopg.connect(dsn, autocommit=True) as conn:
                apply_migrations(dsn, table="chunks", dim=DIM)
                apply_migrations(dsn, table=table, dim=DIM)
                conn.execute(sql.SQL("GRANT USAGE, CREATE ON SCHEMA public TO {}").format(role_id))
                for owned in (table, LEDGER_TABLE, "recall_sparse_v1", "recall_pruned_supersession_holds"):
                    conn.execute(sql.SQL("ALTER TABLE {} OWNER TO {}").format(sql.Identifier(owned), role_id))
                for tenant, scope in (("owner-a", table), ("owner-b", table), ("owner-a", "chunks")):
                    conn.execute(
                        "INSERT INTO recall_pruned_supersession_holds "
                        "(tenant_id, scope, source, file, policy_digest, targets) "
                        "VALUES (%s, %s, %s, 'revised.md', '', ARRAY['draft.md'])",
                        (tenant, scope, source),
                    )

                owner_dsn = make_conninfo(dsn, user=role, password=password)
                with PgVectorStore(owner_dsn, dim=DIM, table=table, tenant="owner-a") as store:
                    assert store.check_rls_effective()
                    assert store.pruned_sources_for_erasure([source]) == {source: [source]}
                    failure = None
                    try:
                        store.drop_table()
                    except psycopg.errors.InsufficientPrivilege as exc:
                        failure = exc.diag.message_primary
                    assert failure is None, f"the non-bypass migration owner could not drop its table: {failure}"

                assert conn.execute("SELECT to_regclass(%s)", (table,)).fetchone() == (None,)
                assert conn.execute(
                    "SELECT tenant_id, scope FROM recall_pruned_supersession_holds WHERE source = %s",
                    (source,),
                ).fetchall() == [("owner-a", "chunks")]
                assert conn.execute(
                    "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
                    "WHERE oid = 'recall_pruned_supersession_holds'::regclass"
                ).fetchone() == (True, True)
        finally:
            admin.execute(sql.SQL("DROP ROLE {}").format(role_id))


@requires_db
def test_pruned_hold_migration_keeps_receipts_only_grants_scoped(monkeypatch) -> None:
    """Upgrading a database keeps privileges assigned solely for the receipts table there.

    Red proof (2026-12-24, remote Linux run `20261224T001431-199035`) failed on
    "migration granted hold privileges to a receipts-only role". The migration 0048
    fixture and its matching checksum occupy two files, so one ledger row cannot express it.
    """
    import recall.schema as schema_module

    before_upgrade = tuple(migration for migration in load_migrations() if migration.version < "0048")
    role = _name("receipt_grantee_")
    with psycopg.connect(TEST_DSN, autocommit=True) as admin:
        try:
            admin.execute(f'CREATE ROLE "{role}"')
        except psycopg.errors.InsufficientPrivilege:
            pytest.skip("RECALL_TEST_DSN role cannot CREATE ROLE")
        try:
            with _fresh_database(prefix="holdgrants_") as dsn, psycopg.connect(dsn, autocommit=True) as conn:
                with monkeypatch.context() as patch:
                    patch.setattr(schema_module, "load_migrations", lambda: before_upgrade)
                    apply_migrations(dsn, table="chunks", dim=DIM)
                conn.execute(f'GRANT SELECT, INSERT, DELETE ON recall_idempotency_receipts TO "{role}"')
                assert conn.execute(
                    "SELECT has_table_privilege(%s, 'recall_idempotency_receipts', 'SELECT, INSERT, DELETE')", (role,)
                ).fetchone() == (True,)

                applied = apply_migrations(dsn, table="chunks", dim=DIM)
                assert [migration.version for migration in applied] == ["0048", "0049"]
                privilege = "SELECT has_table_privilege(%s, 'recall_pruned_supersession_holds', %s)"
                privileges = ("SELECT", "INSERT", "DELETE")
                assert conn.execute(privilege, (role, ", ".join(privileges))).fetchone() == (False,), (
                    "migration granted hold privileges to a receipts-only role"
                )
                for grant in serving_grants(role):
                    conn.execute(grant)
                for verb in privileges:
                    assert conn.execute(privilege, (role, verb)).fetchone() == (True,)
        finally:
            admin.execute(f'DROP ROLE IF EXISTS "{role}"')


@requires_db
def test_a_generation_refuses_a_second_chunk_at_a_taken_source_ordinal():
    """0036: one chunk per (source, ordinal) in a generation, enforced by the database."""
    tenant = "ordinal-" + uuid.uuid4().hex[:10]
    generation = "gen-" + uuid.uuid4().hex
    with _fresh_database(prefix="ordinaldb_") as dsn:
        apply_migrations(dsn, table="chunks", dim=DIM)
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(
                "INSERT INTO recall_generations "
                "(tenant_id, generation_id, state, pipeline_identity, pipeline_fingerprint, "
                "corpus_fingerprint, manifest, manifest_digest, corpus_version) "
                "VALUES (%s, %s, 'ready', '{}'::jsonb, %s, %s, '{}'::jsonb, %s, %s)",
                (tenant, generation, "p" * 64, "c" * 64, "m" * 64, "v1"),
            )

            def insert(chunk_id: str, source: str, ordinal: int) -> None:
                conn.execute(
                    "INSERT INTO recall_chunks_v1 "
                    "(tenant_id, generation_id, chunk_id, source_uri, object_version_id, "
                    "source_sha256, chunk_ordinal, text, metadata, embedding, tsv) "
                    "VALUES (%s, %s, %s, %s, 'v1', %s, %s, 'text', '{}'::jsonb, %s, "
                    "to_tsvector('text'))",
                    (tenant, generation, chunk_id, source, "s" * 64, ordinal, "[0,0,0,1]"),
                )

            insert("a", "/notes/one.md", 3)
            insert("b", "/notes/one.md", 4)
            insert("c", "/notes/two.md", 3)
            with pytest.raises(psycopg.errors.UniqueViolation):
                insert("d", "/notes/one.md", 3)


@requires_db
def test_a_populated_v08_install_can_be_adopted_by_the_generation_migrations():
    """Migration 0008 must survive a legacy table that actually contains rows.

    0008 relaxes FORCE RLS, seeds `recall_generations` and `recall_tenant_state` from the
    distinct tenants of the legacy table, then restores FORCE — all in one transaction.
    The seed into `recall_tenant_state` queues its DEFERRABLE INITIALLY DEFERRED foreign
    key trigger events, and PostgreSQL refuses `ALTER TABLE` while any are pending, so the
    restore aborts with `ObjectInUse` and the whole chain rolls back. An empty legacy table
    queues nothing, which is why every fresh database, and CI, passes.
    """
    with _fresh_database() as dsn:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                f"""
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding vector({DIM}),
                    indexed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
                )
                """
            )
            conn.execute(
                "INSERT INTO chunks (id, source, text, embedding) "
                "VALUES ('old', 'memo.md', 'preserve me', '[1,0,0,0]')"
            )

        apply_migrations(dsn, table="chunks", dim=DIM)

        with psycopg.connect(dsn, autocommit=True) as conn:
            tenants = conn.execute("SELECT tenant_id FROM recall_tenant_state").fetchall()
            legacy = conn.execute(
                "SELECT generation_id, state FROM recall_generations"
            ).fetchall()
            forced = conn.execute(
                "SELECT relforcerowsecurity FROM pg_class WHERE relname = 'recall_tenant_state'"
            ).fetchone()
        # The legacy tenant is adopted as evidence, and FORCE RLS is back on afterwards.
        assert tenants == [("default",)]
        assert legacy == [("legacy-v08", "legacy_unverified")]
        assert forced == (True,)


@requires_db
def test_previous_release_checkpoint_upgrades_without_losing_graph_rows(monkeypatch):
    """The v0.13 migration checkpoint can reach current master without data loss.

    v0.13 shipped migrations 0001 through 0024. Building that exact checkpoint with the package
    loader temporarily limited to those immutable migration objects is safer than duplicating
    twenty-four SQL files in a test. The current package then applies the remaining migrations,
    preserving an existing authored relation and supporting the ``supersedes`` relation.

    FIX-004/FIX-005 extend the strict upgrade inventory by 0034/0035 without weakening any row
    preservation assertion. Removing those new files and manifest entries supplies mutation RED.
    """
    import recall.schema as schema_module

    current = load_migrations()
    prior = tuple(m for m in current if m.version <= "0024")
    assert prior[-1].filename == "0024_idempotency_receipts.sql"
    tenant = "compat-" + uuid.uuid4().hex[:10]
    generation = "gen-" + uuid.uuid4().hex

    with _fresh_database(prefix="compatdb_") as dsn:
        monkeypatch.setattr(schema_module, "load_migrations", lambda: prior)
        assert apply_migrations(dsn, table="chunks", dim=DIM)
        monkeypatch.undo()

        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(
                "INSERT INTO recall_generations "
                "(tenant_id, generation_id, state, pipeline_identity, pipeline_fingerprint, "
                "corpus_fingerprint, manifest, manifest_digest, corpus_version) "
                "VALUES (%s, %s, 'ready', '{}'::jsonb, %s, %s, '{}'::jsonb, %s, %s)",
                (tenant, generation, "p" * 64, "c" * 64, "m" * 64, "v1"),
            )
            for entity_id in ("old", "new"):
                conn.execute(
                    "INSERT INTO recall_graph_entities_v1 "
                    "(tenant_id, generation_id, entity_id, canonical_name, normalized_name, "
                    "entity_kind, extraction_method, confidence) "
                    "VALUES (%s, %s, %s, %s, %s, 'concept', 'test', 1.0)",
                    (tenant, generation, entity_id, entity_id, entity_id),
                )
            conn.execute(
                "INSERT INTO recall_graph_relations_v1 "
                "(tenant_id, generation_id, relation_id, subject_id, object_id, relation, "
                "extraction_method, confidence, status) "
                "VALUES (%s, %s, 'existing', 'old', 'new', 'supports', 'test', 1.0, 'authored')",
                (tenant, generation),
            )

        applied = apply_migrations(dsn, table="chunks", dim=DIM)
        assert [migration.version for migration in applied] == [
            "0025", "0026", "0027", "0028", "0029", "0030", "0031", "0032", "0033", "0034", "0035",
            "0036", "0037", "0038", "0039", "0040", "0041", "0042", "0043", "0044", "0045",
            "0046", "0047", "0048", "0049",
        ]

        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(
                "INSERT INTO recall_graph_relations_v1 "
                "(tenant_id, generation_id, relation_id, subject_id, object_id, relation, "
                "extraction_method, confidence, status) "
                "VALUES (%s, %s, 'successor', 'new', 'old', 'supersedes', 'test', 1.0, 'authored')",
                (tenant, generation),
            )
            relations = conn.execute(
                "SELECT relation_id, relation FROM recall_graph_relations_v1 "
                "WHERE tenant_id = %s AND generation_id = %s ORDER BY relation_id",
                (tenant, generation),
            ).fetchall()
        assert relations == [("existing", "supports"), ("successor", "supersedes")]


@requires_db
def test_0029_lands_last_on_a_database_already_at_0033(monkeypatch):
    """A database migrated to 0033 before 0029 existed (PR 950 held the number) takes it last.

    Master shipped 0030 to 0033 while 0029 was unmerged, so a database built then has every
    migration but 0029. Invariants: the upgrade applies 0029, and 0042 to 0046, which need it; it keeps
    0032's `withdrawn` event type (0029 replaces the ledger's trigger functions, never its
    constraints); and on that database a tenant erase of an asserted, then withdrawn, fact renames the withdrawal with its
    assertion, so the withdrawal still names a ledger event.

    Red proof, 2026-10-24 on the remote test host, each mutation alone with its checksum updated,
    on a database that never applied the real 0029, then restored: 0029 with migration 0026's event-type constraint appended (no `withdrawn`)
    fails on "applying 0029 after 0033 lost 0032's withdrawn event type"; 0029's
    `recall_redact_fact_values` without its `withdrawn` branch fails on "the tenant erase was
    refused" (the function holds the renamed withdrawal to its old ids).
    """
    import recall.schema as schema_module
    from recall.fact_ledger import PostgresFactLedger
    from recall.fact_redaction import TENANT_ERASE_WRITER, PostgresFactRedactor
    from recall.provenance_cards import PostgresEvidenceCardStore
    from recall.provenance_controller import (
        FactApplicationRequest,
        ProvenanceController,
        withdrawn_event_ids,
    )
    from recall.types import AtomicFact
    from tests.fact_fixtures import NOW, evidence_card

    without = tuple(m for m in load_migrations() if m.version not in ("0029", "0042", "0043", "0044", "0045", "0046"))
    tenant = "gap-" + uuid.uuid4().hex[:10]
    with _fresh_database(prefix="gap0029_") as dsn:
        monkeypatch.setattr(schema_module, "load_migrations", lambda: without)
        assert apply_migrations(dsn, table="chunks", dim=DIM)
        monkeypatch.undo()

        applied = apply_migrations(dsn, table="chunks", dim=DIM)
        assert [migration.version for migration in applied] == ["0029", "0042", "0043", "0044", "0045", "0046"]
        with psycopg.connect(dsn, autocommit=True) as conn:
            row = conn.execute(
                "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                "WHERE conname = 'recall_fact_ledger_events_event_type_check'"
            ).fetchone()
        assert row is not None and "withdrawn" in row[0], (
            "applying 0029 after 0033 lost 0032's withdrawn event type"
        )

        fact = AtomicFact(namespace="memory", subject="user", predicate="door_code", object="4512")
        cards = PostgresEvidenceCardStore(dsn, tenant_id=tenant)
        card = evidence_card(fact, tenant=tenant, generation="g1", chunk="chunk-a", source="a.md")
        cards.put((card,))
        ledger = PostgresFactLedger(dsn, tenant_id=tenant)
        ProvenanceController(
            tenant_id=tenant, generation_id="g1", cards=cards, ledger=ledger,
            source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="gap-test",
        ).apply_fact(FactApplicationRequest(fact, (card.card_id,), "r1"))
        assert ledger.withdraw_forgotten(tenant_id=tenant, touched=lambda _c: True, gone=lambda _c: True)

        try:
            report = PostgresFactRedactor(dsn, tenant_id=tenant).redact(
                everything=True, reason="tenant_erase", writer=TENANT_ERASE_WRITER
            )
        except psycopg.Error as exc:
            pytest.fail(f"the tenant erase was refused: {exc}")
        assert report.facts_redacted == 1
        events = PostgresFactLedger(dsn, tenant_id=tenant).events
        named = withdrawn_event_ids(events)
        assert named and named <= {event.event_id for event in events}, (
            "the withdrawal names an assertion the ledger no longer holds"
        )


@requires_db
def test_the_ledger_order_index_serves_the_replay_without_a_sort():
    """Migration 0031 builds an index that serves one tenant's ledger in `created_at, event_id` order.

    That ordering is what the ledger replay, `recall provenance rebuild` and the reconcile read
    (`recall.fact_current`), and `(tenant_id, fact_id, created_at)` cannot serve it. On a fresh
    database migrated to head, the index exists and is valid, and with sequential scans and sorts
    priced out the replay query's plan reads it and sorts nothing.

    Red proof, 2026-10-22 on the remote test host, each mutation alone with its checksum updated:
    0031 deleted (with its checksums.json entry) fails "left no valid index"; 0031 built on
    `(tenant_id, created_at)` only leaves an Incremental Sort on `event_id`, failing the plan
    assertion.
    """
    with _fresh_database(prefix="ledgeridx_") as dsn:
        apply_migrations(dsn, table="chunks", dim=DIM)
        with psycopg.connect(dsn, autocommit=True) as conn:
            row = conn.execute(
                "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE c.relname = 'recall_fact_ledger_order_idx'"
            ).fetchone()
            assert row is not None and row[0], "migration 0031 left no valid recall_fact_ledger_order_idx"
            conn.execute("SET enable_seqscan = off")
            conn.execute("SET enable_bitmapscan = off")
            conn.execute("SET enable_sort = off")
            plan = "\n".join(str(line[0]) for line in conn.execute(
                "EXPLAIN SELECT event_id FROM recall_fact_ledger_events "
                "WHERE tenant_id = 'probe' ORDER BY created_at, event_id"
            ).fetchall())
        assert "recall_fact_ledger_order_idx" in plan and "Sort" not in plan, plan


@requires_db
def test_the_current_facts_read_is_bounded_by_the_intervals_end():
    """Migration 0041 lets `PostgresTables.intervals_at` skip the intervals that closed before the
    instant it reads: the index exists and is valid on a database migrated to head, and the plan of
    the statement the read issues bounds `valid_until` in that index.
    """

    class Explaining:
        """A connection that keeps the plan of every statement executed through it."""

        def __init__(self, conn):
            self.conn = conn
            self.plans = []

        def execute(self, sql, params=()):
            steps = self.conn.execute(f"EXPLAIN {sql}", params).fetchall()
            self.plans.append("\n".join(str(step[0]) for step in steps))
            return self.conn.execute(sql, params)

    with _fresh_database(prefix="instantidx_") as dsn:
        apply_migrations(dsn, table="chunks", dim=DIM)
        with psycopg.connect(dsn, autocommit=True) as conn:
            row = conn.execute(
                "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE c.relname = 'recall_fact_current_instant_idx'"
            ).fetchone()
            assert row is not None and row[0], "migration 0041 left no valid recall_fact_current_instant_idx"
            conn.execute(
                "INSERT INTO recall_fact_current "
                "(tenant_id, conflict_key, valid_from, valid_until, event_id, fact_id) "
                "SELECT 'probe', 'key-' || n, timestamptz '2020-01-01' + n * interval '1 hour', "
                "timestamptz '2020-01-01' + (n + 1) * interval '1 hour', 'event-' || n, 'fact-' || n "
                "FROM generate_series(1, 5000) AS n"
            )
            conn.execute("ANALYZE recall_fact_current")
            explaining = Explaining(conn)
            assert PostgresTables(explaining, "probe").intervals_at(datetime(2026, 1, 1, tzinfo=UTC)) == []
        [plan] = explaining.plans
        assert re.search(
            r"recall_fact_current_instant_idx.*\n\s*Index Cond: \(.*tenant_id = .*valid_until > ", plan
        ), plan


@requires_db
def test_the_newest_indexed_at_read_probes_one_tenant_range():
    """Migration 0038 lets the per-search freshness read find a tenant's newest row in one probe.

    `PgVectorStore._newest_indexed_at` runs `max(indexed_at) WHERE tenant_id = %s` on every search.
    On a fresh database migrated to head, `(tenant_id, indexed_at DESC)` exists and is valid, and
    with sequential and bitmap scans priced out the plan reads it with `tenant_id` as its index
    condition and stops at its first entry (the `Limit` of the min/max rewrite), rather than
    filtering the global `indexed_at` index or aggregating every row of the tenant.
    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    0038 deleted with its checksums.json entry fails "left no valid index"; 0038 built on
    `(tenant_id)` alone fails the `Limit` assertion.
    """
    with _fresh_database(prefix="freshidx_") as dsn:
        apply_migrations(dsn, table="chunks", dim=DIM)
        with psycopg.connect(dsn, autocommit=True) as conn:
            row = conn.execute(
                "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE c.relname = 'chunks_tenant_indexed_at_idx'"
            ).fetchone()
            assert row is not None and row[0], "migration 0038 left no valid chunks_tenant_indexed_at_idx"
            conn.execute("SET enable_seqscan = off")
            conn.execute("SET enable_bitmapscan = off")
            plan = "\n".join(str(line[0]) for line in conn.execute(
                "EXPLAIN SELECT max(indexed_at) FROM chunks WHERE tenant_id = 'probe'"
            ).fetchall())
        # PostgreSQL 16 adds the min/max rewrite's `indexed_at IS NOT NULL` to the same condition,
        # so it opens with two parentheses there and with one from 17.
        assert "chunks_tenant_indexed_at_idx" in plan and re.search(r"Index Cond: \(+tenant_id", plan), plan
        assert "Limit" in plan, plan


@requires_db
def test_the_generated_serving_grants_are_sufficient_for_the_control_plane():
    """A serving role given exactly `serving_grants(...)` must be able to serve.

    No migration emits a GRANT to a serving role, so the privilege list lived only as prose and drifted: it
    named ten objects and missed the four enterprise control-plane tables the serving process
    reads on every routed request, plus the one `bigserial` sequence in the schema. Following
    the documentation literally produced `permission denied` at startup readiness. This pins
    the generated list against the operations that actually run.
    """
    # Like its sibling `test_serving_role_has_dml_but_cannot_run_ddl`, this test's subject is a
    # privilege boundary, so it has to CREATE the second role. Skipped rather than failed when
    # `RECALL_TEST_DSN` names a role that cannot, which is now a supported way to run the suite
    # (an unprivileged DSN is what makes every RLS assertion in it non-vacuous). Unchanged on any
    # DSN that can provision, CI's included.
    with psycopg.connect(TEST_DSN, autocommit=True) as _probe:
        _may = _probe.execute(
            "SELECT rolsuper OR rolcreaterole FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
    if not (_may and _may[0]):
        pytest.skip("RECALL_TEST_DSN's role cannot CREATE ROLE, which this test's subject requires")

    from recall.control_plane import ControlPlane

    role = _name("cca_grantee_")
    # Bind every name the cleanup touches BEFORE the try. The role is a LOGIN role with a known
    # password, so a NameError in the finally would both mask the real failure and leak it into
    # the cluster permanently, once per failing run.
    generation = _name("g_")
    physical = _name("cp_chunks_")
    parts = urlsplit(TEST_DSN)
    as_role = urlunsplit(parts._replace(netloc=f"{role}:probe@{parts.hostname}:{parts.port}"))
    try:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute(f"CREATE ROLE {role} LOGIN PASSWORD 'probe' NOSUPERUSER NOBYPASSRLS")
            conn.execute(f"GRANT CONNECT ON DATABASE {parts.path.lstrip('/')} TO {role}")
            conn.execute(f"GRANT USAGE ON SCHEMA public TO {role}")
        control = ControlPlane(TEST_DSN)
        control.apply_migrations()
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute(f"CREATE TABLE {physical} (id text primary key)")
            # Grant ONLY what the generated list prescribes, nothing more.
            for statement in serving_grants(role, table=physical, enterprise=True):
                conn.execute(statement)
        control.register_generation(generation, physical, "profile-x", DIM)
        control.set_generation_state(generation, "ready")
        control.set_route("probe-tenant", generation)

        # The two operations the panel proved were denied: a routed read and an outbox append.
        as_serving = ControlPlane(as_role)
        assert as_serving.route("probe-tenant") is not None
        # An INSERT here is what needed USAGE on the bigserial sequence.
        assert as_serving.append_event("probe-tenant", _name("op_"), "index", {}) > 0
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            # Each statement independently, so one failure cannot skip DROP ROLE and strand a
            # login role in the cluster.
            failures: list[str] = []
            for statement, params in (
                ("DELETE FROM recall_migration_events WHERE tenant_id = %s", ("probe-tenant",)),
                ("DELETE FROM recall_tenant_routes WHERE tenant_id = %s", ("probe-tenant",)),
                (f"DROP TABLE IF EXISTS {physical}", None),
                (f"REASSIGN OWNED BY {role} TO CURRENT_USER", None),
                (f"DROP OWNED BY {role}", None),
                (f"DROP ROLE IF EXISTS {role}", None),
            ):
                try:
                    conn.execute(statement, params) if params else conn.execute(statement)
                except psycopg.Error as exc:
                    failures.append(f"{statement.split()[0]} {statement.split()[1]}: {exc}")
            leaked = conn.execute(
                "SELECT count(*) FROM pg_roles WHERE rolname = %s", (role,)
            ).fetchone()[0]
        if leaked:
            # Never swallow this silently: it is a LOGIN role with a known password, and
            # `_name()` appends a fresh uuid, so a silent leak accumulates one per failing run.
            raise AssertionError(f"grants test leaked role {role} into the cluster: {failures}")


@requires_db
def test_generated_serving_grants_support_sparse_operations_and_erasure(make_store):
    """DAT-001: generated grants permit sparse DML without bypassing tenant isolation.

    Red target: a6051cac5's serving_grants omits recall_sparse_v1, so the first sparse write
    reaches the assertion naming the missing grant. The role is neither owner nor BYPASSRLS.
    """
    from tests.conftest import role_is_unprivileged, sparse_vector
    from tests.test_fact_rebuild_writer_cca_981 import database_role

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        allowed = conn.execute(
            "SELECT rolsuper OR rolcreaterole FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
    if not (allowed and allowed[0]):
        pytest.skip("RECALL_TEST_DSN's role cannot create the role this privilege test needs")

    owner = make_store(DIM)
    profile = "sparse-grant-probe"
    source = "granted-sparse.md"
    owner.upsert([Chunk(id="one", source=source, text="owned", metadata={})], [[1.0] * DIM])
    with PgVectorStore(
        TEST_DSN, dim=DIM, table=owner.table, tenant=_name("sparse_other_")
    ) as other:
        other.upsert(
            [Chunk(id="one", source=source, text="other tenant", metadata={})], [[1.0] * DIM]
        )
        other.upsert_sparse(profile, {"one": sparse_vector("other tenant", {9: 100.0})})

        with database_role(lambda name: serving_grants(name, table=owner.table)) as role:
            assert role_is_unprivileged(role.dsn)
            try:
                with PgVectorStore(role.dsn, dim=DIM, table=owner.table) as serving:
                    serving.check_schema()
                    assert serving.upsert_sparse(profile, {"one": sparse_vector("owned", {7: 1.0})}) == 1
                    assert serving.sparse_row_count(profile) == 1
                    hits = serving.query_learned_sparse({7: 1.0}, k=5, profile_id=profile)
                    assert [(hit.chunk.id, hit.chunk.text) for hit in hits] == [("one", "owned")]
                    assert serving.upsert_sparse(profile, {"one": sparse_vector("owned", {9: 2.0})}) == 1
                    assert serving.query_learned_sparse({7: 1.0}, k=5, profile_id=profile) == []
                    hits = serving.query_learned_sparse({9: 1.0}, k=5, profile_id=profile)
                    assert [(hit.chunk.id, hit.chunk.text) for hit in hits] == [("one", "owned")]
                    assert serving.delete_sources([source]) == 1
                    assert serving.sparse_row_count(profile) == 0
            except psycopg.errors.InsufficientPrivilege as exc:
                raise AssertionError(f"generated serving grants denied sparse DML or erasure: {exc}") from exc

        assert other.sparse_row_count(profile) == 1
        hits = other.query_learned_sparse({9: 1.0}, k=5, profile_id=profile)
        assert [(hit.chunk.id, hit.chunk.text) for hit in hits] == [("one", "other tenant")]


def test_serving_grants_cover_every_table_the_migrator_manages():
    """A table added to the constants must not be able to fall out of the grant list."""
    statements = " ".join(serving_grants("recall_server", enterprise=True))
    for name in (LEDGER_TABLE, *GENERATION_TABLES, *IDEMPOTENCY_RECEIPT_TABLES, *CONTROL_PLANE_READ_TABLES,
                 *CONTROL_PLANE_WRITE_TABLES, *CONTROL_PLANE_SEQUENCES):
        assert name in statements, f"{name} is created by this project but never granted"
    receipt_grant = " ".join(s for s in serving_grants("recall_server", enterprise=True)
                              if "recall_idempotency_receipts" in s)
    assert "GRANT SELECT, INSERT, DELETE" in receipt_grant
    assert "UPDATE" not in receipt_grant
    # The sequence needs USAGE, not table DML: a table-only grant was the near miss.
    assert "GRANT USAGE ON SEQUENCE" in statements
    with pytest.raises(ValueError, match="role"):
        serving_grants("not a role")
    # PostgreSQL grantee keywords are valid Python identifiers, so `.isidentifier()` alone let
    # `--role public` grant every managed table to every role in the database.
    for keyword in ("public", "PUBLIC", "current_user", "SESSION_USER", "current_role", "user"):
        with pytest.raises(ValueError, match="grantee keyword"):
            serving_grants(keyword)
    # The ROLE is quoted, so PostgreSQL cannot case-fold it onto a different role.
    assert '"Recall_Server"' in " ".join(serving_grants("Recall_Server"))
    # The TABLE must NOT be quoted: the migrator creates it with unquoted DDL, so PostgreSQL
    # folds it to lower case and a quoted GRANT would name an object nothing here can create.
    assert "ON probe_table TO" in " ".join(serving_grants("recall_server", table="probe_table"))
    assert '"probe_table"' not in " ".join(serving_grants("recall_server", table="probe_table"))
    # recall_tenant_routes is read-only for the serving role: only the migration-role CLI
    # writes it, and INSERT/UPDATE would let a tenant repoint its own active generation.
    enterprise = serving_grants("recall_server", enterprise=True)
    assert any("SELECT ON" in s and "recall_tenant_routes" in s for s in enterprise)
    assert not any("INSERT" in s and "recall_tenant_routes" in s for s in enterprise)
    assert any("SELECT, INSERT ON recall_evidence_cards" in s for s in enterprise)
    assert not any("UPDATE, DELETE ON recall_evidence_cards" in s for s in enterprise)
    strict = serving_grants("recall_server", enterprise=True, strict=True)
    assert any("REVOKE INSERT, UPDATE, DELETE ON recall_fact_ledger_events" in s for s in strict)
    assert not any("GRANT SELECT, INSERT ON recall_fact_ledger_events" in s for s in strict)
    grants = controller_grants("recall_fact_writer")
    assert any("GRANT SELECT ON recall_fact_ledger_events" in s for s in grants)
    assert any("REVOKE INSERT, UPDATE, DELETE ON recall_fact_ledger_events" in s for s in grants)
    assert any("GRANT EXECUTE ON FUNCTION recall_append_fact_ledger_event" in s for s in grants)
    assert any("GRANT SELECT, UPDATE ON recall_fact_materialization_outbox" in s for s in grants)
    assert any("REVOKE INSERT, DELETE ON recall_fact_materialization_outbox" in s for s in grants)
    assert any("GRANT EXECUTE ON FUNCTION recall_append_fact_materialization" in s for s in grants)


def test_serving_grants_name_the_table_as_the_migrator_folds_it():
    """The GRANT names the table as `_table_identifier` folds it for the migrator's DDL.

    red_proofs.toml#serving-grants-table-identifier
    """
    statements = " ".join(serving_grants("recall_server", table="Probe_Chunks"))
    assert "ON probe_chunks TO" in statements
    assert "Probe_Chunks" not in statements
    with pytest.raises(ValueError, match="table must be a valid SQL identifier"):
        serving_grants("recall_server", table="probe chunks")


@requires_db
@pytest.mark.parametrize(
    ("drift", "undo"),
    [
        (
            "ALTER TABLE recall_fact_current NO FORCE ROW LEVEL SECURITY",
            "ALTER TABLE recall_fact_current FORCE ROW LEVEL SECURITY",
        ),
        (
            "ALTER TABLE recall_audit_events DISABLE TRIGGER recall_supersession_revision_insert",
            "ALTER TABLE recall_audit_events ENABLE TRIGGER recall_supersession_revision_insert",
        ),
        (
            "ALTER TABLE recall_fact_materialization_outbox DISABLE TRIGGER "
            "recall_fact_materialization_immutable_event",
            "ALTER TABLE recall_fact_materialization_outbox ENABLE TRIGGER "
            "recall_fact_materialization_immutable_event",
        ),
        (
            "ALTER TABLE recall_fact_materialization_outbox ENABLE REPLICA TRIGGER "
            "recall_fact_materialization_immutable_event",
            "ALTER TABLE recall_fact_materialization_outbox ENABLE TRIGGER "
            "recall_fact_materialization_immutable_event",
        ),
    ],
    ids=[
        "fact-current-rls",
        "supersession-revision-trigger",
        "outbox-immutable-event-trigger",
        "outbox-replica-only-trigger",
    ],
)
def test_serving_check_refuses_fact_state_drift(drift, undo):
    """CCA DAT-003: the fact and supersession tables are validated like every other table.

    Red against `6eee13d87` (pre-fix `recall.schema._validate_current_schema`, which never looked
    at 0029, 0030 or 0034): both parameter nodes of
    tests/test_schema_migrations.py::test_serving_check_refuses_fact_state_drift fail on
    "DID NOT RAISE SchemaIncompatible".

    red_proofs.toml#schema-validates-outbox-event-trigger
    red_proofs.toml#schema-refuses-replica-only-fact-state-trigger
    """
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with PgVectorStore(TEST_DSN, dim=DIM, table=table) as store:
            store.check_schema()
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(drift)
            try:
                with pytest.raises(SchemaIncompatible, match="fact state"):
                    store.check_schema()
            finally:
                with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                    conn.execute(undo)
            store.check_schema()


@requires_db
@pytest.mark.parametrize("drift", ["disabled", "replica-only", "missing"])
@pytest.mark.parametrize(
    ("table", "trigger", "family"),
    [
        ("recall_fact_ledger_events", "recall_fact_ledger_no_update", "fact state"),
        ("recall_evidence_cards", "recall_evidence_cards_no_update", "fact state"),
        (
            "recall_fact_materialization_outbox",
            "recall_fact_materialization_no_delete",
            "fact state",
        ),
        ("recall_calibrations", "recall_calibrations_payload_immutable", "calibration"),
        (
            "recall_calibration_query_sets",
            "recall_calibration_query_sets_immutable",
            "calibration",
        ),
    ],
    ids=["fact-ledger", "evidence-cards", "outbox-delete", "calibrations", "calibration-query-sets"],
)
def test_serving_check_refuses_a_lost_immutability_trigger(table, trigger, family, drift):
    """A record whose immutability trigger cannot fire for a serving session is refused.

    red_proofs.toml#schema-validates-fact-ledger-trigger
    red_proofs.toml#schema-validates-evidence-card-trigger
    red_proofs.toml#schema-validates-outbox-delete-trigger
    red_proofs.toml#schema-validates-calibration-triggers
    red_proofs.toml#schema-refuses-replica-only-fact-state-trigger
    red_proofs.toml#schema-refuses-missing-trigger
    """
    statement = {
        "disabled": f"ALTER TABLE {table} DISABLE TRIGGER {trigger}",
        "replica-only": f"ALTER TABLE {table} ENABLE REPLICA TRIGGER {trigger}",
        "missing": f"DROP TRIGGER {trigger} ON {table}",
    }[drift]
    with _target() as target:
        apply_migrations(TEST_DSN, table=target, dim=DIM)
        with PgVectorStore(TEST_DSN, dim=DIM, table=target) as store:
            store.check_schema()
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                definition = conn.execute(
                    "SELECT pg_get_triggerdef(oid) FROM pg_trigger "
                    "WHERE tgrelid = %s::regclass AND tgname = %s",
                    (table, trigger),
                ).fetchone()[0]
                conn.execute(statement)
                try:
                    with pytest.raises(
                        SchemaIncompatible, match=f"{family} schema drift: trigger {trigger} on {table} "
                    ):
                        store.check_schema()
                finally:
                    conn.execute(f"DROP TRIGGER IF EXISTS {trigger} ON {table}")
                    conn.execute(definition)
            store.check_schema()


@requires_db
@pytest.mark.parametrize(
    ("drift", "undo"),
    [
        (
            "ALTER TABLE recall_sparse_v1 NO FORCE ROW LEVEL SECURITY",
            "ALTER TABLE recall_sparse_v1 FORCE ROW LEVEL SECURITY",
        ),
        (
            "DROP POLICY recall_sparse_v1_tenant_isolation ON recall_sparse_v1",
            "CREATE POLICY recall_sparse_v1_tenant_isolation ON recall_sparse_v1 "
            "USING (tenant_id = current_setting('recall.tenant_id', true)) "
            "WITH CHECK (tenant_id = current_setting('recall.tenant_id', true))",
        ),
    ],
    ids=["sparse-rls", "sparse-policy"],
)
def test_serving_check_refuses_learned_sparse_isolation_drift(drift, undo):
    """CCA STAKES-002: the learned sparse table is validated like every other tenant table.

    red_proofs.toml#schema-validates-learned-sparse-isolation
    """
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with PgVectorStore(TEST_DSN, dim=DIM, table=table) as store:
            store.check_schema()
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(drift)
            try:
                with pytest.raises(SchemaIncompatible, match="learned sparse"):
                    store.check_schema()
            finally:
                with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                    conn.execute(undo)
            store.check_schema()


@requires_db
@pytest.mark.parametrize(
    ("drift", "undo"),
    [
        (
            "DROP INDEX recall_chunks_v1_source_ordinal_uidx",
            "CREATE UNIQUE INDEX recall_chunks_v1_source_ordinal_uidx "
            "ON recall_chunks_v1 (tenant_id, generation_id, source_uri, chunk_ordinal)",
        ),
        (
            "ALTER TABLE recall_chunks_v1 DROP CONSTRAINT recall_chunks_v1_pkey CASCADE",
            "ALTER TABLE recall_chunks_v1 ADD PRIMARY KEY (tenant_id, generation_id, chunk_id); "
            "ALTER TABLE recall_graph_mentions_v1 ADD FOREIGN KEY (tenant_id, generation_id, chunk_id) "
            "REFERENCES recall_chunks_v1 (tenant_id, generation_id, chunk_id) ON DELETE CASCADE; "
            "ALTER TABLE recall_graph_relation_evidence_v1 "
            "ADD FOREIGN KEY (tenant_id, generation_id, chunk_id) "
            "REFERENCES recall_chunks_v1 (tenant_id, generation_id, chunk_id) ON DELETE CASCADE",
        ),
    ],
    ids=["source-ordinal-uidx", "primary-key"],
)
def test_serving_check_refuses_chunk_unique_key_drift(drift, undo):
    """CCA DAT-001: the chunk table's uniqueness keys are validated, since its writers rely on them.

    red_proofs.toml#schema-validates-generation-unique-keys
    """
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with PgVectorStore(TEST_DSN, dim=DIM, table=table) as store:
            store.check_schema()
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(drift)
            try:
                with pytest.raises(SchemaIncompatible, match="lacks a valid unique key"):
                    store.check_schema()
            finally:
                with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                    conn.execute(undo)
            store.check_schema()


@requires_db
def test_schema_status_reports_the_drift_the_serving_check_refuses():
    """DEF-6 (CCA DAT-004): `schema status` cannot say compatible when `check_schema` refuses.

    Red against `beb08a605` (`schema_status` reads the ledger alone): node
    tests/test_schema_migrations.py::test_schema_status_reports_the_drift_the_serving_check_refuses
    fails on "DID NOT RAISE SchemaIncompatible".
    """
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        assert schema_status(TEST_DSN, table=table, dim=DIM).compatible
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("ALTER TABLE recall_fact_current NO FORCE ROW LEVEL SECURITY")
        try:
            with pytest.raises(SchemaIncompatible, match="fact state"):
                schema_status(TEST_DSN, table=table, dim=DIM)
        finally:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute("ALTER TABLE recall_fact_current FORCE ROW LEVEL SECURITY")


@requires_db
def test_generation_schema_check_names_the_first_drifted_table_in_a_bounded_number_of_queries():
    """CCA PERF-001: /readyz runs this every cache expiry, so its catalog queries must not grow
    with `GENERATION_TABLES`, and the refusal still names the first drifted table in that order.

    red_proofs.toml#schema-generation-tenant-isolation-is-one-query
    """
    from recall.schema import _validate_generation_schema

    class CountingConnection:
        def __init__(self, conn):
            self.conn, self.queries = conn, 0

        def execute(self, *args, **kwargs):
            self.queries += 1
            return self.conn.execute(*args, **kwargs)

    packaged = {migration.version for migration in load_migrations()}
    drifted = [GENERATION_TABLES[3], GENERATION_TABLES[-1]]
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with psycopg.connect(TEST_DSN) as conn:
            counting = CountingConnection(conn)
            _validate_generation_schema(counting, DIM, packaged, enforce_dimension=False)
            assert counting.queries <= 6, counting.queries
            for name in drifted:
                conn.execute(f"ALTER POLICY {name}_tenant_isolation ON {name} USING (true)")
            with pytest.raises(SchemaIncompatible) as caught:
                _validate_generation_schema(conn, DIM, packaged, enforce_dimension=False)
            conn.rollback()
        assert str(caught.value) == (
            f"generation table {drifted[0]!r} row-level-security policy drift"
        )


@requires_db
def test_a_migration_number_collision_names_both_files():
    """DEF-14 (CCA DEPLOY-003): another branch's migration under one number is named as such.

    Red against `beb08a605` (the ledger's filename is never read, so it reads as checksum drift):
    node tests/test_schema_migrations.py::test_a_migration_number_collision_names_both_files fails
    on 'Regex pattern did not match' for "number collision".
    """
    first = load_migrations()[0]
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute(
                f"UPDATE {LEDGER_TABLE} SET filename = %s, checksum = %s "
                "WHERE target_table = %s AND version = %s",
                (f"{first.version}_from_another_branch.sql", "0" * 64, table, first.version),
            )
        with PgVectorStore(TEST_DSN, dim=DIM, table=table) as store:
            with pytest.raises(MigrationChecksumMismatch, match="number collision") as raised:
                store.check_schema()
        assert first.filename in str(raised.value)
        assert "from_another_branch" in str(raised.value)


@requires_db
@pytest.mark.parametrize("state", ["failed", "running"])
def test_serving_check_refuses_checksum_drift_on_an_unfinished_ledger_row(state):
    """CCA CODE-002: the serving gate reports drift as `schema status` does, whatever the state.

    red_proofs.toml#check-schema-compares-checksum-of-every-ledger-row
    """
    first = load_migrations()[0]
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute(
                f"UPDATE {LEDGER_TABLE} SET state = %s, checksum = %s "
                "WHERE target_table = %s AND version = %s",
                (state, "0" * 64, table, first.version),
            )
        try:
            with pytest.raises(MigrationChecksumMismatch):
                schema_status(TEST_DSN, table=table, dim=DIM)
            with PgVectorStore(TEST_DSN, dim=DIM, table=table) as store:
                with pytest.raises(SchemaError) as raised:
                    store.check_schema()
                assert isinstance(raised.value, MigrationChecksumMismatch), repr(raised.value)
        finally:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(
                    f"UPDATE {LEDGER_TABLE} SET state = 'applied', checksum = %s "
                    "WHERE target_table = %s AND version = %s",
                    (first.checksum, table, first.version),
                )



@requires_db
def test_mixed_case_target_uses_one_physical_migration_identity():
    """BUG-001: accepted spellings must share a usable schema and ledger.

    Red proof: f961d148e, apply_migrations raises policy drift for the accepted uppercase
    spelling; the explicit error assertion fails. The fixed run checks both spellings.
    """
    from recall.schema import SchemaError

    with _target() as table:
        mixed = table.upper()
        error = None
        try:
            apply_migrations(TEST_DSN, table=mixed, dim=DIM)
        except SchemaError as exc:
            error = str(exc)
        assert error is None, f"accepted migration target failed: {error}"
        assert apply_migrations(TEST_DSN, table=table, dim=DIM) == ()
        for spelling in (table, mixed):
            assert schema_status(TEST_DSN, table=spelling, dim=DIM).compatible
            with PgVectorStore(TEST_DSN, table=spelling, dim=DIM) as store:
                store.check_schema()
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            targets = conn.execute(
                f"SELECT DISTINCT target_table FROM {LEDGER_TABLE} "
                "WHERE lower(target_table) = %s", (table,)
            ).fetchall()
        assert targets == [(table,)]


@requires_db
def test_pruned_holds_follow_the_physical_legacy_table_name(make_store) -> None:
    """See `red_proofs.toml#supersession-prune-table-alias-hides-held-standing`."""
    from recall.supersession_hold import SupersessionStanding

    original, other = make_store(DIM), make_store(DIM)
    source = "/notes/revised.md"
    note = Chunk("revised", source, "Revised note", {"file": "revised.md", "supersedes_held": "draft.md"})
    expected = {source: SupersessionStanding(held=("draft.md",))}
    for store in (original, other):
        store.upsert([note], [[1.0, 0.0, 0.0, 0.0]])
        assert store.delete_sources([source]) == 1
        assert store.supersession_standing([source]) == expected

    with PgVectorStore(TEST_DSN, dim=DIM, table=original.table.upper()) as alternate:
        alternate.check_schema()
        assert alternate.supersession_standing([source]) == expected, "the table alias lost the pending hold"
        assert alternate.delete_sources([source], erase=True) == 0
    assert not original.supersession_standing([source]), "the table alias left the pending hold archived"
    assert other.supersession_standing([source]) == expected


@requires_db
def test_pruned_holds_follow_the_server_truncated_legacy_table_name(make_store) -> None:
    """See `red_proofs.toml#supersession-prune-table-clipping-hides-held-standing`."""
    from psycopg import sql

    from recall.supersession_hold import SupersessionStanding

    original = make_store(DIM)
    source = "/notes/revised.md"
    chunk = Chunk("revised", source, "Revised note", {"file": "revised.md", "supersedes_held": "draft.md"})
    expected = {source: SupersessionStanding(held=("draft.md",))}
    rename = sql.SQL("ALTER TABLE {} RENAME TO {}")
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        limit = int(conn.execute("SHOW max_identifier_length").fetchone()[0])
        physical = original.table.ljust(limit, "x")
        first, second = physical + "_first", physical + "_second"
        conn.execute(rename.format(sql.Identifier(original.table), sql.Identifier(physical)))
        try:
            assert conn.execute(
                "SELECT to_regclass(%s) = to_regclass(%s), to_regclass(%s) = to_regclass(%s)",
                (first, physical, second, physical),
            ).fetchone() == (True, True)
            with PgVectorStore(TEST_DSN, DIM, first) as writer, PgVectorStore(TEST_DSN, DIM, second) as reader:
                writer.upsert([chunk], [[1.0, 0.0, 0.0, 0.0]])
                assert writer.delete_sources([source]) == 1
                assert writer.supersession_standing([source]) == expected
                assert reader.supersession_standing([source]) == expected, "the truncated alias lost the pending hold"
                assert reader.delete_sources([source], erase=True) == 0
                assert not writer.supersession_standing([source]), "the truncated alias left the pending hold archived"
        finally:
            conn.execute(rename.format(sql.Identifier(physical), sql.Identifier(original.table)))
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (original.tenant,))
            conn.execute(
                "DELETE FROM recall_pruned_supersession_holds WHERE tenant_id = %s AND scope = ANY(%s)",
                (original.tenant, [physical, first, second]),
            )


@requires_db
@pytest.mark.parametrize("surface", ["store", "status"])
def test_serving_check_refuses_missing_upsert_arbiter(surface):
    """DAT-001: a current ledger cannot certify a missing conflict key.

    Red proof: f961d148e, the real nonempty upsert raises InvalidColumnReference, but
    both compatibility surfaces fail the intended DID NOT RAISE assertion.
    """
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute(f"ALTER TABLE {table} DROP CONSTRAINT {table}_pkey")
        with PgVectorStore(TEST_DSN, table=table, dim=DIM) as store:
            with pytest.raises(psycopg.errors.InvalidColumnReference):
                store.upsert([Chunk("arbiter", "a.md", "text")], [[1.0] * DIM])
            with pytest.raises(SchemaIncompatible, match="uniqueness"):
                if surface == "store":
                    store.check_schema()
                else:
                    schema_status(TEST_DSN, table=table, dim=DIM)
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            assert conn.execute(
                "SELECT count(*) FROM pg_index WHERE indrelid = %s::regclass "
                "AND indisunique", (table,)
            ).fetchone() == (0,), "serving checks repaired the drift"


@requires_db
def test_serving_check_accepts_immediate_unique_upsert_arbiter():
    """DAT-001 control: ON CONFLICT also accepts an immediate standalone unique index.

    Red proof uses the restrictive production mutation requiring indisprimary instead of
    indisunique. A primary-key-only gate rejects this supported replacement arbiter.
    """
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute(f"ALTER TABLE {table} DROP CONSTRAINT {table}_pkey")
            conn.execute(
                f"CREATE UNIQUE INDEX {table}_arbiter ON {table} (id, tenant_id) INCLUDE (source)"
            )
        with PgVectorStore(TEST_DSN, table=table, dim=DIM) as store:
            error = None
            try:
                store.check_schema()
            except SchemaIncompatible as exc:
                error = str(exc)
            assert error is None, f"usable uniqueness index was refused: {error}"
            store.upsert([Chunk("arbiter", "a.md", "text")], [[1.0] * DIM])
            assert store.count() == 1
        assert schema_status(TEST_DSN, table=table, dim=DIM).compatible


@requires_db
def test_mixed_case_ledger_history_is_recognized_without_reapplying():
    """BUG-001: recover aliases already written before catalog validation failed.

    Red proof: f961d148e reads no history under the canonical spelling, so its compatible
    assertion fails after the stored target is changed to the supported uppercase alias.
    """
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        try:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(
                    f"UPDATE {LEDGER_TABLE} SET target_table = %s WHERE target_table = %s",
                    (table.upper(), table),
                )
            assert schema_status(TEST_DSN, table=table, dim=DIM).compatible
            assert apply_migrations(TEST_DSN, table=table, dim=DIM) == ()
            assert schema_status(TEST_DSN, table=table.upper(), dim=DIM).compatible
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                assert conn.execute(
                    f"SELECT DISTINCT target_table FROM {LEDGER_TABLE} "
                    "WHERE lower(target_table) = %s", (table,)
                ).fetchall() == [(table.upper(),)]
        finally:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(
                    f"DELETE FROM {LEDGER_TABLE} WHERE target_table = %s", (table.upper(),)
                )


@requires_db
@pytest.mark.parametrize("uppercase", [False, True], ids=["lowercase", "uppercase"])
def test_dropping_a_table_forgets_its_mixed_case_ledger_history(uppercase):
    """A dropped table can be migrated again whatever case its ledger rows were stored in.

    See `red_proofs.toml#store-drop-keeps-case-alias-ledger-rows`.
    """
    with _target() as table:
        other = _name("mig_")
        spellings = [table, table.upper()]
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        try:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(
                    f"UPDATE {LEDGER_TABLE} SET target_table = %s WHERE target_table = %s",
                    (table.upper(), table),
                )
                conn.execute(
                    f"INSERT INTO {LEDGER_TABLE} "
                    "(target_table, version, filename, checksum, state) "
                    f"SELECT %s, version, filename, checksum, state FROM {LEDGER_TABLE} "
                    "WHERE target_table = %s AND version = '0001'",
                    (other, table.upper()),
                )
            with PgVectorStore(TEST_DSN, dim=DIM, table=spellings[uppercase]) as store:
                store.drop_table()
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                assert conn.execute("SELECT to_regclass(%s)", (table,)).fetchone() == (None,)
                left = conn.execute(
                    f"SELECT DISTINCT target_table FROM {LEDGER_TABLE} WHERE target_table = ANY(%s)",
                    (spellings,),
                ).fetchall()
                assert left == [], "a dropped table kept its migration history"
                assert conn.execute(
                    f"SELECT version FROM {LEDGER_TABLE} WHERE target_table = %s", (other,)
                ).fetchall() == [("0001",)]
            apply_migrations(TEST_DSN, table=table, dim=DIM)
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                assert conn.execute("SELECT to_regclass(%s)", (table,)).fetchone() == (table,)
        finally:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(
                    f"DELETE FROM {LEDGER_TABLE} WHERE target_table = ANY(%s)",
                    ([table.upper(), other],),
                )


@requires_db
def test_conflicting_case_alias_histories_are_not_silently_combined():
    """BUG-001: physical aliases cannot conceal conflicting migration checksums.

    Red proof: f961d148e ignores the conflicting uppercase alias and fails DID NOT RAISE.
    """
    with _target() as table:
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        try:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(
                    f"INSERT INTO {LEDGER_TABLE} "
                    "(target_table, version, filename, checksum, state) "
                    f"SELECT %s, version, filename, %s, state FROM {LEDGER_TABLE} "
                    "WHERE target_table = %s AND version = '0001'",
                    (table.upper(), "0" * 64, table),
                )
            with pytest.raises(SchemaIncompatible, match="conflicting migration aliases"):
                schema_status(TEST_DSN, table=table, dim=DIM)
        finally:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(
                    f"DELETE FROM {LEDGER_TABLE} WHERE target_table = %s", (table.upper(),)
                )



@requires_db
@pytest.mark.parametrize("state", ["failed", "running"])
@pytest.mark.parametrize("duplicate_alias", [False, True])
@pytest.mark.parametrize("version", ["0001", "0002"])
def test_interrupted_case_alias_migrations_recover_consistently(
    state, duplicate_alias, version, monkeypatch,
):
    """BUG-001: a retry must recover every accepted historical case alias.

    Red proof: the schema-only normalization repair reads legacy aliases but writes a new
    canonical row, leaving failed/running aliases inconsistent after the retry. Concurrent
    retries also exercise a real SQL failure before successful recovery.
    """
    from recall import schema

    with _target() as table:
        aliases = [table.upper()]
        if duplicate_alias:
            aliases.append(table.capitalize())
        apply_migrations(TEST_DSN, table=table, dim=DIM)
        try:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(
                    f"UPDATE {LEDGER_TABLE} SET target_table = %s, state = %s "
                    "WHERE target_table = %s AND version = %s",
                    (aliases[0], state, table, version),
                )
                if duplicate_alias:
                    conn.execute(
                        f"INSERT INTO {LEDGER_TABLE} "
                        "(target_table, version, filename, checksum, state) "
                        f"SELECT %s, version, filename, checksum, state FROM {LEDGER_TABLE} "
                        "WHERE target_table = %s AND version = %s",
                        (aliases[1], aliases[0], version),
                    )
            if version == "0002":
                original_render = schema._render

                def failing_render(migration, target, dim):
                    sql, index = original_render(migration, target, dim)
                    return ("RECALL_INTENTIONAL_INVALID_SQL", index) if migration.version == version else (sql, index)

                with monkeypatch.context() as patch:
                    patch.setattr(schema, "_render", failing_render)
                    with pytest.raises(psycopg.errors.SyntaxError):
                        apply_migrations(TEST_DSN, table=table, dim=DIM)
                with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                    states = conn.execute(
                        f"SELECT DISTINCT state FROM {LEDGER_TABLE} "
                        "WHERE lower(target_table) = %s AND version = %s", (table, version),
                    ).fetchall()
                assert states == [("failed",)], f"retry left conflicting failure states: {states}"
            error = None
            try:
                applied = apply_migrations(TEST_DSN, table=table, dim=DIM)
                assert [row.version for row in applied] == [version]
                for spelling in (table, *aliases):
                    assert schema_status(TEST_DSN, table=spelling, dim=DIM).compatible
                    assert apply_migrations(TEST_DSN, table=spelling, dim=DIM) == ()
                    with PgVectorStore(TEST_DSN, table=spelling, dim=DIM) as store:
                        store.check_schema()
            except schema.SchemaError as exc:
                error = str(exc)
            assert error is None, f"historical alias retry failed compatibility: {error}"
        finally:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute(
                    f"DELETE FROM {LEDGER_TABLE} WHERE target_table = ANY(%s)", (aliases,),
                )
