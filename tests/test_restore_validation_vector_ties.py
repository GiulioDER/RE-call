"""Read-only restore search checks against PostgreSQL and pgvector."""

from __future__ import annotations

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
