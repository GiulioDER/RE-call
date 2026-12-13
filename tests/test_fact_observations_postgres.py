"""Migration 0037 on PostgreSQL: the observation table, its protected append, its grants."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest

from recall import fact_observations
from recall.fact_observations import Observation, PostgresObservationStore, new_observation_id, removal
from recall.fact_probes import Probe, ProbeError
from recall.schema import controller_grants, serving_grants
from recall.store import PgVectorStore
from recall_mcp import provenance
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


def test_a_probe_reserves_before_concurrent_postgres_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#observation-server-probe-reservation-bypassed"""
    tenant = f"obs-{uuid4().hex}"
    probe = Probe(id="port", tenant=tenant, namespace="ops", subject="billing service",
                  predicate="port", kind="file", parser="number")
    first_started = Event()
    finish_first = Event()
    captures: list[str] = []

    def slow_capture(registered: Probe, **kwargs: object) -> Observation:
        captures.append(registered.id)
        if len(captures) == 1:
            first_started.set()
            assert finish_first.wait(timeout=20), "the second request did not resolve during capture"
        raise ProbeError("synthetic measurement failure")

    monkeypatch.setenv("RECALL_PROBE_REGISTRY", "test-registry")
    monkeypatch.setattr(provenance, "load_registry", lambda path: {probe.id: probe})
    monkeypatch.setattr(provenance, "capture", slow_capture)

    with role(controller_grants) as dsn, PgVectorStore(TEST_DSN, dim=64, tenant=tenant) as store:
        monkeypatch.setenv(provenance.FACT_WRITE_DSN_ENV, dsn)
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(provenance.observe_fact_memory, store, probe_id=probe.id, writer="first")
            try:
                assert first_started.wait(timeout=10), "the first request did not enter capture"
                second = provenance.observe_fact_memory(store, probe_id=probe.id, writer="second")
                assert captures == ["port"], second
                assert second["recorded"] is False and "less than 60 s" in str(second["error"]), second
            finally:
                finish_first.set()
            assert first.result(timeout=10)["recorded"] is False
        assert PostgresObservationStore(dsn, tenant_id=tenant).rows() == ()


def test_a_postgres_probe_uses_application_time_for_observation_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#observation-postgres-probe-history-uses-application-cutoff"""
    tenant = f"obs-{uuid4().hex}"
    cooldown = timedelta(minutes=1)
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        row = conn.execute("SELECT clock_timestamp()").fetchone()
    assert row is not None
    app_now = row[0] - timedelta(minutes=3)
    recorded_at = app_now - timedelta(seconds=10)
    monkeypatch.setattr(fact_observations, "datetime", SimpleNamespace(now=lambda _tz: app_now))

    with role(controller_grants) as dsn:
        reservations = PostgresObservationStore(dsn, tenant_id=tenant)
        recent = reservations.append(
            replace(
                observed(tenant, 5433), recorded_at=recorded_at, observed_at=recorded_at,
                expires_at=recorded_at + timedelta(hours=1), provenance="captured-local",
            )
        )
        assert reservations.reserve_probe("port", recent.key, cooldown=cooldown) is False

        app_now = recorded_at + cooldown
        assert reservations.reserve_probe("port", recent.key, cooldown=cooldown) is True
