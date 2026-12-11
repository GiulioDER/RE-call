"""Read-only restore search checks against PostgreSQL and pgvector."""

from __future__ import annotations

import uuid

import psycopg

from recall.ops.restore import _check_direct_search, _scalar_reader
from tests.conftest import TEST_DSN, requires_db


@requires_db
def test_both_nearest_ties_are_valid_representatives() -> None:
    """Cites red_proofs.toml#restore-validation-representative-vector-tie."""
    with psycopg.connect(TEST_DSN) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE TEMP TABLE recall_tenant_state (tenant_id text, active_generation_id text)")
        conn.execute(
            "CREATE TEMP TABLE recall_chunks_v1 "
            "(tenant_id text, generation_id text, chunk_id text, embedding vector(3))"
        )
        conn.execute("INSERT INTO recall_tenant_state VALUES ('fixture-tenant', 'active')")
        conn.execute(
            "INSERT INTO recall_chunks_v1 VALUES "
            "('fixture-tenant', 'active', 'a', '[1,0,0]'), "
            "('fixture-tenant', 'active', 'b', '[1,0,0]'), "
            "('fixture-tenant', 'active', 'farther', '[0,1,0]')"
        )
        scalar = _scalar_reader(conn)
        observed: dict[str, dict[str, bool]] = {}
        for chunk_id in ("a", "b"):
            checks: dict[str, bool] = {}
            _check_direct_search(scalar, checks, "fixture-tenant", "active", True, chunk_id)
            observed[chunk_id] = checks

    assert observed == {
        "a": {"direct_database_search": True, "representative_retrieval": True},
        "b": {"direct_database_search": True, "representative_retrieval": True},
    }


@requires_db
def test_restore_refuses_an_extra_permissive_policy_granted_to_a_role_the_checker_is_not_in(
    unprivileged_dsn: str,
) -> None:
    """Restore validation and the serving gate agree: any extra permissive policy fails RLS.

    Cites red_proofs.toml#restore-rls-counts-permissive-policies-for-every-role.
    """
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    from recall.ops.restore import _check_structure

    suffix = uuid.uuid4().hex[:10]
    database, other_role = f"recall_restore_rls_{suffix}", f"recall_restore_other_{suffix}"
    target = make_conninfo(**{**conninfo_to_dict(TEST_DSN), "dbname": database})
    probe = make_conninfo(**{**conninfo_to_dict(unprivileged_dsn), "dbname": database})
    with psycopg.connect(TEST_DSN, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
        admin.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(sql.Identifier(other_role)))
    try:
        with psycopg.connect(target, autocommit=True) as conn:
            conn.execute("CREATE TABLE recall_schema_migrations (version text)")
            conn.execute("CREATE TABLE fixture_chunks (tenant_id text)")
            conn.execute("ALTER TABLE fixture_chunks ENABLE ROW LEVEL SECURITY")
            conn.execute("ALTER TABLE fixture_chunks FORCE ROW LEVEL SECURITY")
            conn.execute(
                "CREATE POLICY fixture_chunks_tenant_isolation ON fixture_chunks "
                "USING (tenant_id = current_setting('recall.tenant_id', true)) "
                "WITH CHECK (tenant_id = current_setting('recall.tenant_id', true))"
            )

        def rls_passes() -> bool:
            checks: dict[str, bool] = {}
            with psycopg.connect(probe, autocommit=True) as conn:
                _check_structure(_scalar_reader(conn), checks, "0000", None)
            return checks["rls"]

        assert rls_passes(), "the control: one correct tenant policy passes"
        with psycopg.connect(target, autocommit=True) as conn:
            conn.execute(
                sql.SQL("CREATE POLICY fixture_chunks_open ON fixture_chunks TO {} USING (true)").format(
                    sql.Identifier(other_role)
                )
            )
        assert not rls_passes(), "a permissive policy for another role opens the table to it"
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(database)))
            admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(other_role)))
