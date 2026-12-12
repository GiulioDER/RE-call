"""Migration 0037 on PostgreSQL: the observation table, its protected append, its grants."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import psycopg
import pytest

from recall.fact_observations import Observation, PostgresObservationStore, new_observation_id, removal
from recall.schema import controller_grants, serving_grants
from tests.conftest import TEST_DSN, requires_db
from tests.test_fact_current_postgres import role

pytestmark = requires_db

NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)


def observed(tenant: str, value: object, predicate: str = "port") -> Observation:
    return Observation(
        observation_id=new_observation_id(), tenant_id=tenant, row_kind="observed",
        namespace="ops", subject="billing service", predicate=predicate, recorded_at=NOW,
        writer="stdio", context={"env": "prod"}, value=value, observed_at=NOW,
        expires_at=NOW + timedelta(hours=1), probe="port", probe_sha256="a" * 64,
        output_sha256="b" * 64, method="probe port (file, number)", session_id="proc_1",
    )


def test_rows_round_trip_by_key_and_tenant() -> None:
    """red_proofs.toml#observation-rows-ignore-the-key"""
    tenant = f"obs-{uuid4().hex}"
    table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
    first = table.append(observed(tenant, 5433))
    table.append(observed(tenant, {"a": [1]}, predicate="config"))
    assert table.rows(first.key) == (first,)
    assert len(table.rows()) == 2
    assert PostgresObservationStore(TEST_DSN, tenant_id=f"obs-{uuid4().hex}").rows() == ()


def test_the_table_is_append_only_and_a_removal_names_an_observation() -> None:
    tenant = f"obs-{uuid4().hex}"
    table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
    first = table.append(observed(tenant, 5433))
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
            conn.execute("UPDATE recall_fact_observations SET value = '1'::jsonb WHERE tenant_id = %s", (tenant,))
        with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
            conn.execute("DELETE FROM recall_fact_observations WHERE tenant_id = %s", (tenant,))
    stray = removal(first, writer="cli", now=NOW)
    with pytest.raises(psycopg.errors.RaiseException, match="must name an observation"):
        table.append(Observation(**{**stray.__dict__, "target_id": new_observation_id()}))
    table.append(stray)
    assert [row.row_kind for row in table.rows()] == ["observed", "removed"]


def test_the_controller_role_appends_and_a_strict_serving_role_only_reads() -> None:
    """red_proofs.toml#observation-controller-grant-missing"""
    tenant = f"obs-{uuid4().hex}"
    with role(controller_grants) as dsn:
        try:
            written = PostgresObservationStore(dsn, tenant_id=tenant).append(observed(tenant, 5433))
        except psycopg.errors.InsufficientPrivilege as exc:
            written, denied = None, str(exc)
        else:
            denied = ""
        assert not denied, f"the controller role cannot append: {denied}"
    with role(lambda grantee: serving_grants(grantee, strict=True)) as dsn:
        assert PostgresObservationStore(dsn, tenant_id=tenant).rows() == (written,)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            PostgresObservationStore(dsn, tenant_id=tenant).append(observed(tenant, 5434))
