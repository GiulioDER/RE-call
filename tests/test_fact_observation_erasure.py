"""`recall provenance erase` erases the observations that measured a value it erases.

The observation table is append-only, and the erase did not reach it: a value erased from the fact
ledger stayed readable in `recall_fact_observations` when a probe had measured it (CCA SEC-010 of
hunt A07.4). Every test that takes `backend` runs on a lite file and on PostgreSQL.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest

import recall.schema as schema_module
from recall.fact_observations import (
    OBSERVATION_TABLE,
    Observation,
    PostgresObservationStore,
    SQLiteObservationStore,
    measured_ids,
    new_observation_id,
    removal,
    values_equal,
)
from recall.fact_redaction import PostgresFactRedactor
from recall.provenance_controller import (
    DecisionCode,
    FactApplicationRequest,
    ProvenanceController,
    fact_conflict_key,
)
from recall.schema import apply_migrations, controller_grants, load_migrations
from recall.types import AtomicFact, is_redaction_marker
from recall.memory_lifecycle import forget_memory, withdraw_memory
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.lite_cli_support import _offline, run_cli  # noqa: F401 (the autouse fixture, by name)
from tests.test_fact_current_postgres import role
from tests.test_fact_outbox_stranded_snapshots import _apply
from tests.test_fact_redaction import DIM, GEN, Backend, _holds
from tests.test_fact_redaction import backend as both_backends
from tests.test_schema_migrations import _fresh_database

backend = both_backends
on_lite = pytest.mark.parametrize("backend", ["lite"], indirect=True)
on_postgres = pytest.mark.parametrize("backend", [pytest.param("pg", marks=requires_db)], indirect=True)

SECRET = "4512"


def _fact(value: object, predicate: str = "door_code", **window: Any) -> AtomicFact:
    return AtomicFact("memory", "user", predicate, value, **window)


def _store(backend: Backend) -> Any:
    if backend.name == "lite":
        return SQLiteObservationStore(backend.store)
    return PostgresObservationStore(TEST_DSN, tenant_id=backend.tenant)


def _seen(
    backend: Backend, value: object, predicate: str = "door_code", *, at: datetime = NOW,
    expires: datetime | None = None, output: str | None = None,
) -> Observation:
    """An observation of `predicate`, recorded in the backend's table. `output` is the probe's whole
    output, when it holds more than the value."""
    row: Observation = _store(backend).append(Observation(
        observation_id=new_observation_id(), tenant_id=backend.tenant, row_kind="observed",
        namespace="memory", subject="user", predicate=predicate, recorded_at=at, writer="stdio",
        value=value, observed_at=at, expires_at=expires, probe="door", probe_sha256="a" * 64,
        output_sha256=hashlib.sha256((output or f"{value}\n").encode()).hexdigest(),
        method="probe door (file, exact)", session_id="proc_1",
    ))
    return row


def _command(backend: Backend) -> list[str]:
    dsn = TEST_DSN if backend.name == "pg" else "sqlite:///" + str(backend.store.path).replace("\\", "/")
    return ["--dsn", dsn, "--tenant", backend.tenant, "provenance", "erase"]


def _erase(backend: Backend) -> dict[str, Any]:
    output = run_cli([*_command(backend), "--yes"])
    assert "RAISED" not in output and "EXIT" not in output, output
    report: dict[str, Any] = json.loads(output)
    return report


def _rows(backend: Backend) -> dict[str, Observation]:
    return {row.observation_id: row for row in _store(backend).rows()}


def test_the_tenant_erase_erases_a_matching_observed_value(backend: Backend) -> None:
    """The value is erased whatever key it was measured for and whether or not the observation was
    removed, and so is the hash of a short output, which a few guesses turn back into it. Nothing else
    of a row changes. Red before the fix on both stores: "the erased value stays readable in the
    observation table". Also `red_proofs.toml#observation-erase-skips-removed-rows`."""
    backend.apply(_fact(SECRET), "a.md", "r1")
    measured = _seen(backend, SECRET)
    taken_back = _seen(backend, SECRET)
    _store(backend).append(removal(taken_back, writer="cli", now=NOW))
    other_key = _seen(backend, int(SECRET), "pin")
    other_value = _seen(backend, "9999", "pin")

    report = _erase(backend)

    rows = _rows(backend)
    kept = [
        str(row.value) for row in rows.values()
        if _holds(SECRET, str(row.value)) or row.output_sha256 == measured.output_sha256
    ]
    assert not kept, f"the erased value stays readable in the observation table: {kept}"
    assert report["observations_redacted"] == 3, report
    for target in (measured, taken_back, other_key):
        row = rows[target.observation_id]
        assert is_redaction_marker(row.value) and row.value["redaction_id"] == report["redaction_id"]
        assert replace(row, value=target.value, output_sha256=target.output_sha256) == target
    assert rows[other_value.observation_id] == other_value
    if backend.name == "lite":
        backend.store.close()
        assert not _holds(SECRET, backend.file_bytes()), "the lite file still holds the erased value"


def test_the_erase_clears_the_hash_of_an_output_another_observation_shares(backend: Backend) -> None:
    """Two probes that read one output store one hash, and it gives the erased value back to anyone
    who tries the candidates. The other observation keeps its value and loses only that hash.
    red_proofs.toml#observation-lite-erase-keeps-a-shared-hash

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    with 0046's UPDATE of the shared hashes removed, `pg` fails on "the hash of the erased output stays on
    the observation of: ['front']"."""
    output = f'{{"door":"front","pin":"{SECRET}"}}'
    backend.apply(_fact(SECRET, "pin"), "a.md", "r1")
    measured = _seen(backend, SECRET, "pin", output=output)
    sibling = _seen(backend, "front", "door", output=output)
    other_output = _seen(backend, "front", "door", output='{"door":"front"}')

    report = _erase(backend)

    rows = _rows(backend)
    left = [row.value for row in rows.values() if row.output_sha256 == measured.output_sha256]
    assert not left, f"the hash of the erased output stays on the observation of: {left}"
    assert rows[sibling.observation_id] == replace(sibling, output_sha256=None)
    assert rows[other_output.observation_id] == other_output
    assert rows[measured.observation_id].erased
    assert report["observations_redacted"] == 1, report


@pytest.mark.parametrize("looks_erased", [
    pytest.param({"redacted": True, "pin": 4512}, id="no-redaction-id"),
    pytest.param({"redacted": True, "redaction_id": SECRET}, id="another-redaction-id"),
    pytest.param({"redacted": True, "redaction_id": "red_" + "0" * 32, "pin": 4512}, id="one-more-key"),
])
def test_a_measured_object_that_lost_its_hash_is_not_taken_for_an_erased_one(
    backend: Backend, looks_erased: dict[str, object],
) -> None:
    """Its value is still there, so a later erase of that value must reach it.
    red_proofs.toml#observation-erase-takes-a-measured-object-for-a-marker
    red_proofs.toml#observation-erase-takes-a-measured-object-with-one-more-key

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    with the `redaction_id` test removed from 0046's rule for an erased row, `pg-another-redaction-id`
    fails, and with the test for exactly two keys removed, `pg-one-more-key`, because
    the second erase is refused: "this tenant erase names an observation that is not an unerased one"."""
    backend.apply(_fact(SECRET, "pin"), "a.md", "r1")
    _seen(backend, SECRET, "pin", output="shared")
    sibling = _seen(backend, looks_erased, "door", output="shared")
    _erase(backend)
    assert not _rows(backend)[sibling.observation_id].erased, "a measured object reads as erased"
    backend.apply(_fact(looks_erased, "door"), "b.md", "r2")
    assert _erase(backend)["observations_redacted"] == 1
    assert _rows(backend)[sibling.observation_id].erased


@pytest.mark.parametrize(("stated", "measured"), [
    pytest.param(4512, "4512.0", id="number-and-its-text"),
    pytest.param("0.10", 0.1, id="text-and-its-number"),
    pytest.param(0.1, "0.1000000000000000000001", id="float-it-rounds-to"),
    pytest.param({"a": [1e16]}, {"a": [1e16]}, id="object-jsonb-respells"),
    pytest.param({"redacted": True, "pin": 4512}, {"redacted": True, "pin": 4512}, id="object-that-looks-erased"),
    pytest.param(None, None, id="null"),
])
def test_the_match_is_the_equality_facts_are_judged_by(backend: Backend, stated: object, measured: object) -> None:
    """red_proofs.toml#observation-erase-matches-one-spelling"""
    backend.apply(_fact("another"), "a.md", "r1")
    backend.apply(_fact(stated, "pin"), "b.md", "r2")
    target = _seen(backend, measured)
    assert _erase(backend)["observations_redacted"] == 1
    assert _rows(backend)[target.observation_id].erased


def test_a_preview_counts_the_observations_and_writes_nothing(backend: Backend) -> None:
    """red_proofs.toml#observation-erase-preview-silent"""
    backend.apply(_fact(SECRET), "a.md", "r1")
    target = _seen(backend, SECRET)
    report = json.loads(run_cli(_command(backend)))
    assert (report["dry_run"], report["observations_redacted"]) == (True, 1)
    assert _rows(backend) == {target.observation_id: target}


def test_an_erased_observation_is_not_planned_again() -> None:
    """Even for a value equal to its marker. The same value measured by a probe is planned.
    red_proofs.toml#observation-erase-plans-erased-rows-again"""
    marker = {"redacted": True, "redaction_id": "red_" + "0" * 32}
    erased = Observation(
        observation_id="obs_erased", tenant_id="t", row_kind="observed", namespace="memory", subject="user",
        predicate="door_code", recorded_at=NOW, writer="stdio", value=marker, observed_at=NOW,
    )
    measured = replace(erased, observation_id="obs_measured", output_sha256="b" * 64)
    assert measured_ids([erased, measured], [marker]) == ("obs_measured",)


def test_a_second_erase_finds_no_observation_left(backend: Backend) -> None:
    """It also passes when erased rows are planned again: the ledger then holds no value equal to a
    marker. `test_an_erased_observation_is_not_planned_again` covers that."""
    backend.apply(_fact(SECRET), "a.md", "r1")
    _seen(backend, SECRET)
    _erase(backend)
    first = _rows(backend)
    assert _erase(backend)["observations_redacted"] == 0
    assert _rows(backend) == first


def test_a_forget_and_a_withdrawal_leave_the_observations(backend: Backend) -> None:
    """The scope of the owner's decision: `recall provenance erase` alone erases observed values.
    red_proofs.toml#observation-erase-runs-on-a-forget"""
    for name in ("a.md", "b.md"):
        backend.remember(name)
        backend.apply(_fact(name, "city" if name == "a.md" else "pet"), name, f"r-{name}")
        _seen(backend, name)
    before = _rows(backend)
    assert forget_memory(backend.store, ["a.md"]).facts_redacted == 1
    assert withdraw_memory(backend.store, ["b.md"]).facts_redacted == 1
    assert _rows(backend) == before


# -- what an erased observation refuted ------------------------------------------------------


def _claim(backend: Backend, fact: AtomicFact, request_id: str, now: datetime = NOW) -> Any:
    """`fact` claimed through the gate the server uses: the observations of its key are read."""
    card = evidence_card(fact, tenant=backend.tenant, generation=GEN, chunk=f"chunk-{request_id}", source="m.md")
    backend.cards.put((card,))
    return ProvenanceController(
        tenant_id=backend.tenant, generation_id=GEN, cards=backend.cards, ledger=backend.ledger(),
        source_digest_for=lambda _card: "digest", now=lambda: now, writer="erasure-test",
        observations=lambda claim: _store(backend).rows(fact_conflict_key(claim)),
    ).apply_fact(FactApplicationRequest(fact, (card.card_id,), request_id))


def test_what_an_erased_observation_refuted_does_not_come_back(
    backend: Backend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`9999` was refuted by the observation of `4512`. The erase takes the measured value away, and
    the stale value is still refused when it is claimed again: the row is known to have judged the
    key, and no longer says which value it measured, so it lets none through. A claim whose window
    leaves the observed instant out is not judged, as before.
    red_proofs.toml#observation-erased-row-discloses-value
    red_proofs.toml#observation-erased-row-stops-judging
    red_proofs.toml#observation-erased-row-refusal-names-no-way-out"""
    monkeypatch.setattr(
        "tests.test_fact_observation_erasure.new_observation_id", lambda: f"obs_{SECRET}{'0' * 28}",
    )
    assert _claim(backend, _fact("9999"), "r1").code == DecisionCode.APPLIED
    target = _seen(backend, SECRET, expires=NOW + timedelta(hours=1))
    assert _claim(backend, _fact(SECRET), "r2").code == DecisionCode.APPLIED
    assert _claim(backend, _fact("9999"), "r3").code == DecisionCode.CONTRADICTS_OBSERVATION

    _erase(backend)

    assert backend.ledger().current(tenant_id=backend.tenant, now=NOW) == ()
    again = _claim(backend, _fact("9999"), "r4")
    assert again.code == DecisionCode.CONTRADICTS_OBSERVATION, "the erased observation let the refuted value back in"
    assert f"recall observations remove {target.observation_id}" in again.detail, again.detail
    assert SECRET not in again.detail.replace(target.observation_id, "")
    assert _claim(backend, _fact(SECRET), "r5").code == DecisionCode.CONTRADICTS_OBSERVATION
    later = _fact("9999", valid_from=NOW + timedelta(seconds=1))
    assert _claim(backend, later, "r6").code == DecisionCode.APPLIED


@pytest.mark.parametrize("ends", ["expiry", "removal"])
def test_an_erased_observation_stops_judging_when_it_expires_or_is_removed(backend: Backend, ends: str) -> None:
    """red_proofs.toml#observation-judges-after-expiry
    red_proofs.toml#observation-removed-row-still-judges"""
    backend.apply(_fact(SECRET), "a.md", "r1")
    target = _seen(backend, SECRET, expires=NOW + timedelta(hours=1))
    _erase(backend)
    now = NOW
    if ends == "expiry":
        now = NOW + timedelta(hours=1)
    else:
        command = [*_command(backend)[:-2], "observations", "remove", target.observation_id]
        assert json.loads(run_cli(command))["removed"] == target.observation_id
    assert _claim(backend, _fact(SECRET), "r2", now).code == DecisionCode.APPLIED


# -- the table stays append-only -------------------------------------------------------------

REDACTION = "red_" + "0" * 32
MARKER = json.dumps({"redacted": True, "redaction_id": REDACTION}, separators=(",", ":"))
ERASE = f"UPDATE {OBSERVATION_TABLE} SET output_sha256 = NULL, value = "  # noqa: S608 (a fixed table name)
CLEAR = f"UPDATE {OBSERVATION_TABLE} SET output_sha256 = NULL"  # noqa: S608 (a fixed table name)

#: An UPDATE or DELETE of one row, whether a redaction is open, and the row's kind.
REFUSED = {
    "the erase with no redaction open": (f"{ERASE}'{MARKER}'", False, "observed"),
    "another redaction's marker": (f"{ERASE}'{MARKER.replace('0' * 32, '1' * 32)}'", True, "observed"),
    "a marker with more in it": (f"{ERASE}'{MARKER[:-1]},\"was\":4512}}'", True, "observed"),
    "another value": (f"{ERASE}'1'", True, "observed"),
    "no value": (f"{ERASE}NULL", True, "observed"),
    "no value, with no redaction open": (f"{ERASE}NULL", False, "observed"),
    "the hash kept": (f"UPDATE {OBSERVATION_TABLE} SET value = '{MARKER}'", True, "observed"),
    "another column too": (f"{ERASE}'{MARKER}', method = 'x'", True, "observed"),
    "only the hash cleared, with no redaction open": (CLEAR, False, "observed"),
    "another hash": (f"UPDATE {OBSERVATION_TABLE} SET output_sha256 = '{'b' * 64}'", True, "observed"),
    "the hash cleared and another column too": (f"{CLEAR}, method = 'x'", True, "observed"),
    "a removal row": (f"{ERASE}'{MARKER}'", True, "removed"),
    "a DELETE": (f"DELETE FROM {OBSERVATION_TABLE}", True, "observed"),  # noqa: S608 (a fixed table name)
}


def _attempt(backend: Backend, statement: str, observation_id: str, *, redacting: bool) -> str | None:
    """Run `statement` on one row as the table's owner, undo it, and return the refusal."""
    if backend.name == "lite":
        conn = backend.store._conn
        conn.execute("BEGIN")
        try:
            if redacting:
                conn.execute("INSERT INTO recall_redaction_session (redaction_id) VALUES (?)", (REDACTION,))
            conn.execute(f"{statement} WHERE observation_id = ?", (observation_id,))
        except sqlite3.DatabaseError as exc:
            return str(exc)
        finally:
            conn.execute("ROLLBACK")
        return None
    import psycopg

    with psycopg.connect(TEST_DSN, autocommit=True) as pg:
        pg.execute("SELECT set_config('recall.tenant_id', %s, false)", (backend.tenant,))
        try:
            with pg.transaction(force_rollback=True):
                if redacting:
                    pg.execute("SELECT set_config('recall.redaction', %s, true)", (REDACTION,))
                pg.execute(f"{statement} WHERE observation_id = %s", (observation_id,))  # type: ignore[arg-type]  # a probe written in this test
        except psycopg.Error as exc:
            return str(exc)
    return None


def test_only_an_erase_may_rewrite_a_row(backend: Backend) -> None:
    """red_proofs.toml#observation-lite-erase-keeps-the-hash
    red_proofs.toml#observation-lite-erase-needs-no-redaction
    red_proofs.toml#observation-lite-erase-rewrites-a-removal
    red_proofs.toml#observation-lite-erase-rewrites-any-column

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    0046's trigger with one condition removed makes `pg` fail on "the table admitted" and these cases:
    other columns unchanged, 'another column too' and 'the hash cleared and another column too';
    `row_kind`, 'a removal row'; the hash cleared, 'the hash kept' and 'another hash'; the marker or the old
    value, "another redaction's marker", 'a marker with more in it', 'another value' and 'no value'; a
    redaction open, 'only the hash cleared, with no redaction open'."""
    observed = _seen(backend, SECRET)
    removed = _store(backend).append(removal(observed, writer="cli", now=NOW))
    ids = {"observed": observed.observation_id, "removed": removed.observation_id}
    assert _attempt(backend, f"{ERASE}'{MARKER}'", ids["observed"], redacting=True) is None, "the erase itself is refused"
    assert _attempt(backend, CLEAR, ids["observed"], redacting=True) is None, "clearing only the hash is refused"
    admitted = [
        case for case, (statement, redacting, kind) in REFUSED.items()
        if "recall fact observations are append-only" not in (_attempt(backend, statement, ids[kind], redacting=redacting) or "")
    ]
    assert not admitted, f"the table admitted: {admitted}"


@on_lite
def test_a_lite_file_made_before_the_change_is_erased_too(backend: Backend) -> None:
    """red_proofs.toml#observation-erase-keeps-the-old-trigger"""
    backend.apply(_fact(SECRET), "a.md", "r1")
    target = _seen(backend, SECRET)
    with backend.store._write():
        backend.store._conn.execute(f"DROP TRIGGER {OBSERVATION_TABLE}_no_update")
        backend.store._conn.execute(
            f"CREATE TRIGGER {OBSERVATION_TABLE}_no_update BEFORE UPDATE ON {OBSERVATION_TABLE} "
            "BEGIN SELECT RAISE(ABORT, 'recall fact observations are append-only'); END"
        )
    output = run_cli([*_command(backend), "--yes"])
    assert "append-only" not in output, f"the older file's trigger refused the erase: {output}"
    assert _rows(backend)[target.observation_id].erased


# -- PostgreSQL's protected functions --------------------------------------------------------


def _plan(backend: Backend) -> Any:
    """The plan of a tenant erase that knows of no observation, as an earlier version makes it."""
    import psycopg

    from recall.fact_redaction import _LEDGER_ROW_SQL, _pg_row, plan_redaction

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (backend.tenant,))
        rows = [_pg_row(row) for row in conn.execute(_LEDGER_ROW_SQL, (backend.tenant,)).fetchall()]
    stored = PostgresFactRedactor(TEST_DSN, tenant_id=backend.tenant)._stored_cards(None)
    return plan_redaction(backend.tenant, rows, stored, erased=None, everything=True)


def _call(backend: Backend, function: str, observation_ids: list[str] | None = None) -> str | None:
    """Run the erase `_plan` makes through `function`, undo it, and return the refusal."""
    import psycopg
    from psycopg.types.json import Jsonb

    plan = _plan(backend)
    events, cards = (Jsonb([item.payload() for item in group]) for group in (plan.events, plan.cards))
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (backend.tenant,))
        try:
            with conn.transaction(force_rollback=True):
                if function == "recall_redact_fact_values":
                    conn.execute(
                        "SELECT recall_redact_fact_values(%s::text, %s::text, 'tenant_erase', 'probe', 0, "
                        "%s::jsonb, %s::jsonb, '[]'::jsonb, true)",
                        (backend.tenant, plan.redaction_id, events, cards),
                    )
                else:
                    conn.execute(
                        "SELECT recall_erase_tenant_facts(%s::text, %s::text, 'probe', 0, %s::jsonb, %s::jsonb, %s::jsonb)",
                        (backend.tenant, plan.redaction_id, events, cards, Jsonb(observation_ids or [])),
                    )
        except psycopg.Error as exc:
            return str(exc)
    return None


@on_postgres
@pytest.mark.parametrize(("stated", "measured"), [
    (SECRET, SECRET), (4512, SECRET), (SECRET, 4512), (1e16, 1e16), (True, True), (None, None),
], ids=["text", "number-text", "text-number", "respelled", "boolean", "null"])
@pytest.mark.parametrize("function", ["recall_redact_fact_values", "recall_erase_tenant_facts"])
def test_the_database_refuses_a_tenant_erase_that_leaves_a_matching_observation(
    backend: Backend, function: str, stated: object, measured: object,
) -> None:
    """Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    each change to 0046's check fails these cases, for both functions, on 'the erase was applied'. The
    check removed: all six. Its equal values clause removed: text, respelled, boolean and null. Its
    number and text clause removed: number-text and text-number. The wrapper of a respelled number not
    opened: respelled."""
    backend.apply(_fact(stated), "a.md", "r1")
    _seen(backend, measured, "pin")
    refusal = _call(backend, function) or "the erase was applied"
    assert "leaves an observation that measured a value it erases" in refusal


@on_postgres
@pytest.mark.parametrize(("stated", "measured"), [
    ([4512, "a"], [4512, "a"]), ({"a": 1}, {"a": 1}), (5432, "5432.0"),
], ids=["list", "object", "other-spelling"])
@pytest.mark.parametrize("function", ["recall_redact_fact_values", "recall_erase_tenant_facts"])
def test_the_database_leaves_lists_objects_and_other_spellings_to_the_plan(
    backend: Backend, function: str, stated: object, measured: object,
) -> None:
    """This documents a limit of the database's check, so it passes before and after the wording was
    corrected: an erase that does not plan an equal value of these kinds is accepted."""
    assert values_equal(stated, measured)
    backend.apply(_fact(stated), "a.md", "r1")
    _seen(backend, measured, "pin")
    assert _call(backend, function) is None


@on_postgres
def test_the_database_lets_an_observation_of_another_value_stay(backend: Backend) -> None:
    """The control: values that `values_equal` tells apart never refuse the erase, which could then
    never succeed.

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    with 0046's check comparing lists and objects too, and with its number and text clause comparing values
    of any two types, this fails on 'this tenant erase leaves an observation that measured a value it erases'."""
    for index, stated in enumerate(("true", "null", "3.1", {"a": 1})):
        backend.apply(_fact(stated, "pin", valid_from=NOW + timedelta(days=index), valid_until=NOW + timedelta(days=index + 1)), f"{index}.md", f"r{index}")
    for other in (True, None, "3.10", {"a": 1.0}):
        _seen(backend, other)
    assert _call(backend, "recall_redact_fact_values") is None
    assert _erase(backend)["observations_redacted"] == 0


@on_postgres
def test_the_database_refuses_an_observation_the_erase_may_not_name(backend: Backend) -> None:
    """Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    with 0046's count of the erased rows not compared with the ids named, this fails on "the function
    erased" and all four cases."""
    backend.apply(_fact("other"), "a.md", "r1")
    mine = _seen(backend, SECRET)
    taken_back = _store(backend).append(removal(mine, writer="cli", now=NOW))
    foreign = replace(mine, observation_id=new_observation_id(), tenant_id=f"{backend.tenant}-other")
    PostgresObservationStore(TEST_DSN, tenant_id=foreign.tenant_id).append(foreign)
    assert _call(backend, "recall_erase_tenant_facts", [mine.observation_id]) is None
    admitted = [
        case for case, ids in {
            "another tenant's": [foreign.observation_id],
            "a removal row": [taken_back.observation_id],
            "an unknown one": [new_observation_id()],
            "one named twice": [mine.observation_id, mine.observation_id],
        }.items()
        if "names an observation that is not an unerased one" not in (_call(backend, "recall_erase_tenant_facts", ids) or "")
    ]
    assert not admitted, f"the function erased: {admitted}"


@on_postgres
def test_the_controller_role_erases_and_cannot_rewrite_an_observation_itself(
    backend: Backend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#observation-erase-controller-grant-missing"""
    import psycopg

    backend.apply(_fact(SECRET), "a.md", "r1")
    target = _seen(backend, SECRET)
    with role(controller_grants) as dsn:
        monkeypatch.setenv("RECALL_FACT_WRITE_DSN", dsn)
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (backend.tenant,))
            conn.execute("SELECT set_config('recall.redaction', %s, false)", (REDACTION,))
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(f"{ERASE}'{MARKER}'")  # type: ignore[arg-type]  # a probe written in this test
        output = run_cli([*_command(backend), "--yes"])
    assert '"observations_redacted": 1' in output, f"the controller role could not erase: {output}"
    assert _rows(backend)[target.observation_id].erased


@requires_db
@pytest.mark.parametrize("takeovers", [
    *({first: applier} for applier in ("member", "superuser") for first in ("0037", "0045", "0046")),
    {"0037": "member", "0045": "superuser"},
], ids=lambda takeovers: "-".join(f"{applier}-{first}" for first, applier in takeovers.items()))
def test_the_erase_works_whichever_role_applied_the_migration(takeovers: dict[str, str]) -> None:
    """The observations table admits the erase from its owner only, and each erase function runs with its
    owner's rights alone. A member of the owner role or a superuser may apply the migrations from any of
    these on, and the member may leave the role afterwards.

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    each change to 0046 fails the cases named, on "the erase was refused: " and the message.
    The function not given to the table's owner: "recall fact observations are append-only" for
    superuser-0045, superuser-0046 and member-0037-superuser-0045, "permission denied for table
    recall_fact_observations" for member-0045 and member-0046.
    Nothing granted: all but the two at 0046, member-0037 on "permission denied for function
    recall_redact_fact_values", the others on the same for recall_is_redaction_marker.
    One grant left out: SELECT on the table, the three from 0037, on the table; EXECUTE on
    recall_redact_fact_values, member-0037 and member-0037-superuser-0045, on that function; EXECUTE on
    the marker function to the redaction function's owner, the three from 0037, and to the table's
    owner, member-0037-superuser-0045, on the marker function."""
    import psycopg
    from psycopg.conninfo import make_conninfo

    tenant, password = "owned", uuid4().hex
    owner, member = (f"{kind}_{uuid4().hex[:12]}" for kind in ("owner", "member"))
    with psycopg.connect(TEST_DSN, autocommit=True) as admin:
        admin.execute(f"CREATE ROLE {owner} LOGIN PASSWORD '{password}' NOSUPERUSER NOBYPASSRLS")
    try:
        with psycopg.connect(TEST_DSN, autocommit=True) as admin:
            admin.execute(f"CREATE ROLE {member} LOGIN PASSWORD '{password}' NOSUPERUSER NOBYPASSRLS IN ROLE {owner}")
        with _fresh_database(prefix="owned_") as dsn, pytest.MonkeyPatch.context() as patch:
            with psycopg.connect(dsn, autocommit=True) as admin:
                admin.execute("CREATE EXTENSION vector")
                admin.execute(f"GRANT USAGE, CREATE ON SCHEMA public TO {owner}")
            by = make_conninfo(dsn, user=owner, password=password)
            for first, applier in takeovers.items():
                before = tuple(m for m in load_migrations() if m.version < first)
                patch.setattr(schema_module, "load_migrations", lambda before=before: before)
                apply_migrations(by, table="chunks", dim=DIM)
                by = dsn if applier == "superuser" else make_conninfo(dsn, user=member, password=password)
            patch.undo()
            assert "0046" in [m.version for m in apply_migrations(by, table="chunks", dim=DIM)]
            with psycopg.connect(dsn, autocommit=True) as admin:
                admin.execute(f"REVOKE {owner} FROM {member}")

            _apply(dsn, tenant, _fact(SECRET), "a.md")
            store = PostgresObservationStore(dsn, tenant_id=tenant)
            store.append(Observation(
                observation_id=new_observation_id(), tenant_id=tenant, row_kind="observed",
                namespace="memory", subject="user", predicate="door_code", recorded_at=NOW, writer="stdio",
                value=SECRET, observed_at=NOW, probe="door", probe_sha256="a" * 64, output_sha256="b" * 64,
                method="probe door (file, exact)", session_id="proc_1",
            ))
            refusal = None
            try:
                PostgresFactRedactor(dsn, tenant_id=tenant).redact(everything=True, reason="tenant_erase")
            except psycopg.Error as error:
                refusal = str(error).splitlines()[0]
            assert refusal is None, f"the erase was refused: {refusal}"
            assert [row.erased for row in store.rows()] == [True]
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as admin:
            admin.execute(f"DROP ROLE IF EXISTS {member}")
            admin.execute(f"DROP ROLE {owner}")
