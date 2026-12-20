"""Migration 0037 on PostgreSQL: the observation table, its protected append, its grants."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest

from recall import fact_observations
from recall.fact_ledger import PostgresFactLedger
from recall.fact_observations import Observation, PostgresObservationStore, new_observation_id, removal
from recall.fact_probes import Probe, ProbeError
from recall.provenance_controller import DecisionCode
from recall.schema import controller_grants, serving_grants
from recall.store import PgVectorStore
from recall.types import AtomicFact, FactCardinality
from recall.application import provenance
from tests.conftest import TEST_DSN, requires_db
from tests.lite_cli_support import run_cli
from tests.test_fact_application_lock_cca import _erasure_lock, _held
from tests.test_fact_current_postgres import role
from tests.test_fact_observations import (
    CLAIMED_AGAIN,
    LOSSES,
    LOST_CLAIM,
    LOST_SECOND_APPLICATION,
    OTHER_TEXTS,
    RESPELLED,
    Env,
    claimed_again_after_expiry,
    judged,
    lost_claim,
    lost_second_application,
    restated_before_the_expiry,
    spelled,
)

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


@pytest.mark.parametrize("text", ["active", "2.4.1", pytest.param("", id="empty"), "true", "null", "5432", "3.10"])
def test_a_text_value_reads_back_as_the_same_text(text: str) -> None:
    """red_proofs.toml#observation-text-value-decoded-twice"""
    tenant = f"obs-{uuid4().hex}"
    table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
    first = table.append(observed(tenant, text))
    rows: object = None
    try:
        rows = table.rows()
    except ValueError as error:
        rows = error
    assert rows == (first,)


def test_the_cli_lists_and_removes_an_observation_of_a_text_value() -> None:
    """red_proofs.toml#observation-text-value-decoded-twice"""
    tenant = f"obs-{uuid4().hex}"
    first = PostgresObservationStore(TEST_DSN, tenant_id=tenant).append(observed(tenant, "active"))
    command = ["--dsn", TEST_DSN, "--tenant", tenant, "observations"]
    listed = run_cli([*command, "list"])
    assert "RAISED" not in listed
    assert [(row["value"], row["live"]) for row in json.loads(listed)["observations"]] == [("active", True)]
    removed = run_cli([*command, "remove", first.observation_id])
    assert "RAISED" not in removed
    assert json.loads(removed)["removed"] == first.observation_id
    assert [row["live"] for row in json.loads(run_cli([*command, "list"]))["observations"]] == [False, False]


@pytest.mark.parametrize("cardinality", ["set", "event"])
def test_a_claim_that_declares_itself_multi_valued_is_still_judged(cardinality: FactCardinality) -> None:
    """red_proofs.toml#observation-claim-declares-itself-unjudged"""
    tenant = f"obs-{uuid4().hex}"
    env = Env(PostgresFactLedger(TEST_DSN, tenant_id=tenant), tenant)
    table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
    claim = AtomicFact("ops", "billing service", "port", 9999, {"env": "prod"}, cardinality=cardinality)
    email = AtomicFact("ops", "billing service", "email", "a@example.test", {"env": "prod"})
    assert env.apply(claim, "m1.md", "r1").code == DecisionCode.APPLIED
    table.append(observed(tenant, 5432))
    table.append(observed(tenant, "b@example.test", predicate="email"))
    env.observations.extend(table.rows())
    later = env.apply(replace(claim, object=9998), "m2.md", "r2").code
    assert env.apply(email, "m3.md", "r3").code == DecisionCode.APPLIED
    listing = env.listing()
    served, refuted = ([row["fact"]["object"] for row in listing[half]] for half in ("facts", "refuted"))
    assert (later, served, refuted) == (DecisionCode.CONTRADICTS_OBSERVATION, ["a@example.test"], [9999])


@pytest.mark.parametrize(("claimed", "measured"), OTHER_TEXTS)
def test_a_text_fact_is_refuted_by_another_measured_text(claimed: str, measured: str) -> None:
    """red_proofs.toml#observation-texts-compared-as-numbers"""
    tenant = f"obs-{uuid4().hex}"
    env = Env(PostgresFactLedger(TEST_DSN, tenant_id=tenant), tenant)
    table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
    claim = AtomicFact("ops", "billing service", "port", claimed, {"env": "prod"})
    assert judged(env, table, claim, observed(tenant, measured)) == ([], [claimed], True)


@pytest.mark.parametrize(("claimed", "measured"), [(5432, "5432"), ("5432", 5432), ("3.10", "3.10")])
def test_a_number_fits_its_text_and_a_text_fits_itself(claimed: object, measured: object) -> None:
    """The control of the test above: neither is refuted nor refused."""
    tenant = f"obs-{uuid4().hex}"
    env = Env(PostgresFactLedger(TEST_DSN, tenant_id=tenant), tenant)
    table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
    claim = AtomicFact("ops", "billing service", "port", claimed, {"env": "prod"})
    assert judged(env, table, claim, observed(tenant, measured)) == ([claimed], [], False)


def test_a_long_number_is_served_beside_the_float_measured_for_it() -> None:
    """red_proofs.toml#observation-long-number-refuted-by-its-float"""
    tenant = f"obs-{uuid4().hex}"
    env = Env(PostgresFactLedger(TEST_DSN, tenant_id=tenant), tenant)
    table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
    text = "0.123456789012345678901"
    claim = AtomicFact("ops", "billing service", "port", text, {"env": "prod"})
    assert judged(env, table, claim, observed(tenant, float(text))) == ([text], [], False)


@pytest.mark.parametrize(("context", "value"), RESPELLED)
def test_a_number_jsonb_respells_reads_back_as_it_was_measured(context: dict[str, object], value: object) -> None:
    """red_proofs.toml#observation-jsonb-companion-not-read
    red_proofs.toml#observation-jsonb-companion-not-written"""
    tenant = f"obs-{uuid4().hex}"
    table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
    measured = table.append(replace(observed(tenant, value), context=context))
    taken_back = table.append(removal(measured, writer="cli", now=NOW + timedelta(minutes=1)))
    assert spelled(table.rows(measured.key)) == spelled((measured, taken_back))


@pytest.mark.parametrize(("context", "value"), RESPELLED)
def test_a_number_jsonb_respells_judges_as_it_was_measured(context: dict[str, object], value: object) -> None:
    """red_proofs.toml#observation-jsonb-companion-not-read
    red_proofs.toml#observation-jsonb-companion-not-written"""
    found = []
    for stated in (9999, value):
        tenant = f"obs-{uuid4().hex}"
        env = Env(PostgresFactLedger(TEST_DSN, tenant_id=tenant), tenant)
        table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
        claim = AtomicFact("ops", "billing service", "port", stated, context)
        found.append(judged(env, table, claim, replace(observed(tenant, value), context=context)))
    assert found == [([], [9999], True), ([value], [], False)]


@pytest.mark.parametrize("real", [
    pytest.param({"__recall_json": '{"value":{"a":1}}', "value": {"a": 1}}, id="whole-wrapper"),
    pytest.param({"__recall_json": "{}", "value": 1}, id="mismatched-wrapper"),
    pytest.param({"__recall_json": 5}, id="reserved-name"),
])
def test_measured_data_that_looks_like_the_stored_companion_reads_back_whole(real: dict[str, object]) -> None:
    """red_proofs.toml#observation-jsonb-lookalike-not-wrapped"""
    tenant = f"obs-{uuid4().hex}"
    table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
    measured = table.append(replace(observed(tenant, real), context=real))
    rows: object = None
    try:
        rows = spelled(table.rows())
    except ValueError as error:
        rows = error
    assert rows == spelled((measured,))


@pytest.mark.parametrize(("value", "stored"), [
    (5433, "5433"), (2.5, "2.5"), (1e-7, "0.0000001"), ("active", '"active"'), (None, "null"),
    ([1, 0.0], "[1, 0.0]"), ({"a": [True]}, '{"a": [true]}'),
], ids=["integer", "fraction", "small", "text", "null", "list", "object"])
def test_an_ordinary_observation_is_stored_as_plain_json(value: object, stored: str) -> None:
    """red_proofs.toml#observation-jsonb-ordinary-value-wrapped"""
    tenant = f"obs-{uuid4().hex}"
    PostgresObservationStore(TEST_DSN, tenant_id=tenant).append(observed(tenant, value))
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        row = conn.execute(
            "SELECT context::text, value::text FROM recall_fact_observations WHERE tenant_id = %s", (tenant,)
        ).fetchone()
    assert row == ('{"env": "prod"}', stored)


def test_a_claim_after_the_expiry_establishes_a_refuted_fact_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """`red_proofs.toml#observation-listing-judges-the-first-claim`,
    `red_proofs.toml#observation-gate-judges-the-first-claim`"""
    tenant = f"obs-{uuid4().hex}"
    env = Env(PostgresFactLedger(TEST_DSN, tenant_id=tenant), tenant)
    assert claimed_again_after_expiry(env, monkeypatch) == CLAIMED_AGAIN


def test_a_restatement_before_the_expiry_does_not_escape_the_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#observation-restatement-escapes"""
    tenant = f"obs-{uuid4().hex}"
    env = Env(PostgresFactLedger(TEST_DSN, tenant_id=tenant), tenant)
    assert restated_before_the_expiry(env, monkeypatch) == ([], [5432])


def test_the_gate_protects_a_listed_fact_whose_later_application_lost_its_memo() -> None:
    """red_proofs.toml#observation-gate-judges-the-last-application"""
    tenant = f"obs-{uuid4().hex}"
    env = Env(PostgresFactLedger(TEST_DSN, tenant_id=tenant), tenant)
    assert lost_second_application(env) == LOST_SECOND_APPLICATION


@pytest.mark.parametrize("loss", sorted(LOSSES))
def test_a_claim_whose_memo_is_gone_does_not_establish_the_fact(
    make_store: Callable[[int], PgVectorStore], loss: str
) -> None:
    """red_proofs.toml#observation-lost-claim-establishes"""
    tenant = f"obs-{uuid4().hex}"
    store = PgVectorStore(TEST_DSN, dim=4, table=make_store(4).table, tenant=tenant)
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=tenant)
    table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
    assert lost_claim(store, ledger, table, LOSSES[loss]) == LOST_CLAIM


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


def _until_ended_or_waiting(
    call: Future[dict[str, object]], watcher: psycopg.Connection, holder: psycopg.Connection
) -> None:
    """Return once `call` has ended or waits for the advisory lock `holder` has."""
    deadline = time.monotonic() + 20
    while not call.done() and not watcher.execute(
        "SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
        "AND %s = ANY(pg_blocking_pids(pid))",
        (holder.info.backend_pid,),
    ).fetchone():
        assert time.monotonic() < deadline, "control: the call neither ended nor waited"
        time.sleep(0.01)


def test_an_observation_waits_for_an_erase_that_holds_the_erasure_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """While a session holds the tenant's erasure lock, as `recall provenance erase` does, an
    observation is measured and not recorded; once the lock is free it is recorded.
    red_proofs.toml#observation-append-ignores-the-erasure-lock"""
    tenant = f"obs-{uuid4().hex}"
    probe = Probe(id="port", tenant=tenant, namespace="ops", subject="billing service",
                  predicate="port", kind="file", parser="number", context={"env": "prod"})
    monkeypatch.setenv("RECALL_PROBE_REGISTRY", "test-registry")
    monkeypatch.setattr(provenance, "load_registry", lambda path: {probe.id: probe})
    monkeypatch.setattr(provenance, "capture", lambda _probe, **_kwargs: observed(tenant, 5433))

    with role(controller_grants) as dsn, PgVectorStore(TEST_DSN, dim=64, tenant=tenant) as store:
        monkeypatch.setenv(provenance.FACT_WRITE_DSN_ENV, dsn)
        table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
        with ThreadPoolExecutor(max_workers=1) as pool, psycopg.connect(TEST_DSN, autocommit=True) as watcher:
            with _held(_erasure_lock, tenant) as holder:
                call = pool.submit(provenance.observe_fact_memory, store, probe_id=probe.id, writer="stdio")
                _until_ended_or_waiting(call, watcher, holder)
                assert table.rows() == (), "recorded while the erase held the lock"
            answer = call.result(timeout=20)
        assert answer["recorded"] is True, answer
        assert [row.value for row in table.rows()] == [5433]


def test_an_observation_that_waited_for_an_erase_still_obeys_the_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    """The call has reserved its probe and waits for the erasure lock when another observation of
    the probe is recorded; it is then refused.
    red_proofs.toml#observation-cooldown-checked-before-the-erasure-lock"""
    tenant = f"obs-{uuid4().hex}"
    probe = Probe(id="port", tenant=tenant, namespace="ops", subject="billing service",
                  predicate="port", kind="file", parser="number", context={"env": "prod"})
    monkeypatch.setenv("RECALL_PROBE_REGISTRY", "test-registry")
    monkeypatch.setattr(provenance, "load_registry", lambda path: {probe.id: probe})
    monkeypatch.setattr(provenance, "capture", lambda _probe, **_kwargs: observed(tenant, 5434))

    with role(controller_grants) as dsn, PgVectorStore(TEST_DSN, dim=64, tenant=tenant) as store:
        monkeypatch.setenv(provenance.FACT_WRITE_DSN_ENV, dsn)
        table = PostgresObservationStore(TEST_DSN, tenant_id=tenant)
        with ThreadPoolExecutor(max_workers=1) as pool, psycopg.connect(TEST_DSN, autocommit=True) as watcher:
            with _held(_erasure_lock, tenant) as holder:
                call = pool.submit(provenance.observe_fact_memory, store, probe_id=probe.id, writer="stdio")
                _until_ended_or_waiting(call, watcher, holder)
                assert not call.done(), "control: the call did not wait for the lock"
                table.append(observed(tenant, 5433))
            answer = call.result(timeout=20)
        assert answer["recorded"] is False, answer
        assert "less than 60 s" in str(answer["error"]), answer
        assert [row.value for row in table.rows()] == [5433]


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
