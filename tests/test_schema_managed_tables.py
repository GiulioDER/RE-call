"""SEC-001: a chunk table cannot take the name of a relation RE-call manages itself.

The surface is the grant generator and the command that prints its SQL. Neither changes a database:
an operator applies the output as the object owner, and the database test below does the same.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from importlib.resources import files

import psycopg
import pytest

from recall import schema
from recall.cli import main as cli_main
from recall.schema import (
    CONTROL_PLANE_SEQUENCES,
    LEDGER_TABLE,
    MANAGED_RELATIONS,
    ManagedTableName,
    apply_migrations,
    check_schema,
    compact_tables,
    schema_status,
    serving_grants,
)
from tests.conftest import TEST_DSN, requires_db
from tests.test_fact_rebuild_writer_cca_981 import database_role

DIM = 4
CUSTOM_TABLES = ("chunks", "chunks_g2026_08", "recall_notes", "recall_code", "Recall_Quickstart")


def _printed_grants(
    capsys: pytest.CaptureFixture[str], table: str, role: str, *flags: str
) -> list[str]:
    """The statements `recall schema grants` prints for `table`; none when it refuses."""
    capsys.readouterr()
    try:
        cli_main(["--table", table, "schema", "grants", "--role", role, *flags])
    except SystemExit as refusal:
        assert "managed by RE-call" in str(refusal.code), refusal.code
    return capsys.readouterr().out.splitlines()


def test_every_relation_the_package_creates_is_reserved():
    """A migration that creates a table under a fixed name must reserve that name.

    red_proofs.toml#managed-relations-omit-a-created-table
    """
    created = set()
    for directory in ("migrations/sql", "sql"):
        for script in files("recall").joinpath(directory).iterdir():
            if script.name.endswith(".sql"):
                created |= set(
                    re.findall(
                        r"(?i)CREATE TABLE (?:IF NOT EXISTS )?(\w+)",
                        script.read_text(encoding="utf-8"),
                    )
                )
    created.remove("__RECALL_TABLE__")
    assert {"recall_chunks_v1", "recall_tenant_routes"} <= created
    assert created | {LEDGER_TABLE, *CONTROL_PLANE_SEQUENCES} == MANAGED_RELATIONS


@pytest.mark.parametrize("strict", [False, True], ids=["default", "strict"])
@pytest.mark.parametrize("spelling", [str.lower, str.upper], ids=["lower", "upper"])
def test_serving_grants_refuse_every_managed_relation(spelling: Callable[[str], str], strict: bool):
    """The table argument receives full DML, so no managed relation may be named there.

    red_proofs.toml#serving-grants-accept-a-managed-table
    red_proofs.toml#chunk-table-check-ignores-postgresql-folding
    """
    accepted = []
    for name in sorted(MANAGED_RELATIONS):
        try:
            serving_grants("srv", table=spelling(name), strict=strict, enterprise=True)
        except ManagedTableName:
            continue
        accepted.append(name)
    assert accepted == []


@pytest.mark.parametrize("table", CUSTOM_TABLES)
def test_the_grants_command_still_serves_a_custom_table(capsys, table):
    """Control: names RE-call does not create keep their grants, a `recall_` prefix included."""
    printed = _printed_grants(capsys, table, "srv", "--strict")
    assert f'GRANT SELECT, INSERT, UPDATE, DELETE ON {table.lower()} TO "srv";' in printed


@pytest.mark.parametrize("table", [LEDGER_TABLE, LEDGER_TABLE.upper(), "recall_fact_ledger_events"])
@pytest.mark.parametrize(
    "flags", [(), ("--strict",), ("--enterprise",)], ids=["default", "strict", "enterprise"]
)
def test_the_grants_command_prints_nothing_for_a_managed_table(capsys, table, flags):
    """red_proofs.toml#serving-grants-accept-a-managed-table"""
    assert _printed_grants(capsys, table, "srv", *flags) == []


class _NoDatabase:
    def execute(self, *_args: object) -> None:
        raise AssertionError("the managed name reached the database")


@pytest.mark.parametrize(
    "command",
    [
        lambda table: apply_migrations("unused", table=table, dim=DIM),
        lambda table: schema_status("unused", table=table, dim=DIM),
        lambda table: check_schema(_NoDatabase(), table=table, dim=DIM),
        lambda table: compact_tables("unused", table=table),
    ],
    ids=["apply", "status", "check", "compact"],
)
def test_the_schema_commands_refuse_a_managed_table_before_the_database(monkeypatch, command):
    """red_proofs.toml#schema-target-accepts-a-managed-table
    red_proofs.toml#schema-compact-accepts-a-managed-table
    """

    def connect(_dsn: str) -> None:
        raise AssertionError("the managed name reached the database")

    monkeypatch.setattr(schema, "_connect", connect)
    with pytest.raises(ManagedTableName, match="managed by RE-call"):
        command("recall_index_generations")


def _denied(conn: psycopg.Connection, table: str) -> set[str]:
    """Which verbs PostgreSQL refuses this role on `table`; no statement touches a row."""
    row = conn.execute(
        "SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attnum = 1", (table,)
    ).fetchone()
    assert row is not None
    denied = set()
    for verb, statement in {
        "SELECT": f"SELECT 1 FROM {table} WHERE false",
        "INSERT": f"INSERT INTO {table} ({row[0]}) SELECT {row[0]} FROM {table} WHERE false",
        "UPDATE": f"UPDATE {table} SET {row[0]} = NULL WHERE false",
        "DELETE": f"DELETE FROM {table} WHERE false",
    }.items():
        try:
            conn.execute(statement)
        except psycopg.errors.InsufficientPrivilege:
            denied.add(verb)
    return denied


@requires_db
@pytest.mark.parametrize(
    ("managed", "flags", "must_be_denied"),
    [
        (LEDGER_TABLE, (), {"INSERT", "UPDATE", "DELETE"}),
        (LEDGER_TABLE, ("--strict",), {"INSERT", "UPDATE", "DELETE"}),
        ("recall_tenant_routes", ("--enterprise",), {"INSERT", "UPDATE", "DELETE"}),
        ("recall_fact_ledger_events", (), {"UPDATE", "DELETE"}),
    ],
    ids=["ledger-default", "ledger-strict", "tenant-routes", "fact-ledger-default"],
)
def test_a_role_given_the_printed_grants_cannot_write_a_managed_table(
    capsys, make_store, managed, flags, must_be_denied
):
    """What PostgreSQL enforces once the operator applies the command's output as the owner.

    The role gets the grants printed for its chunk table, then whatever is printed for the managed
    name. It must still write its chunk table and read the managed one, and nothing more.

    red_proofs.toml#printed-grants-open-a-managed-table-to-the-role
    """
    from recall.control_plane import ControlPlane

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        allowed = conn.execute(
            "SELECT rolsuper OR rolcreaterole FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
    if not (allowed and allowed[0]):
        pytest.skip("RECALL_TEST_DSN's role cannot create the role this privilege test needs")
    ControlPlane(TEST_DSN).apply_migrations()
    chunk_table = make_store(DIM).table

    def printed(role: str) -> list[str]:
        return [
            *_printed_grants(capsys, chunk_table, role, *flags),
            *_printed_grants(capsys, managed, role, *flags),
        ]

    with database_role(printed) as role, psycopg.connect(role.dsn, autocommit=True) as conn:
        assert _denied(conn, chunk_table) == set()
        assert _denied(conn, managed) == must_be_denied
