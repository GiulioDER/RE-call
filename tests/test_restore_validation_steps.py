"""Each check `validate_restored_database` runs, in order, with every failure path it tolerates.

A scripted connection answers each query by its kind, or raises for it, and records the kinds in
the order they ran with their parameters. The checks dict is compared as an ordered list, because
its order is the order of `failures` in the receipt.
"""

from __future__ import annotations

from typing import Any

import pytest
from psycopg.conninfo import conninfo_to_dict

from recall.ops import restore_drill
from recall.ops.restore import CutoverGuard, validate_restored_database
from recall.ops.restore_drill import _validation_dsn
from recall.ops.restore_smoke import ApplicationSmokeError

_TENANT_POLICY = "(tenant_id = current_setting('recall.tenant_id'::text, true))"


@pytest.mark.parametrize(
    "template",
    ["postgresql://{host}/fixture", "host={host} dbname=fixture"],
    ids=["uri", "keywords"],
)
def test_restore_validation_dsn_uses_writer_port_when_template_omits_it(
    monkeypatch: pytest.MonkeyPatch, template: str
) -> None:
    """Cites red_proofs.toml#restore-validation-dsn-loses-writer-port."""
    monkeypatch.setenv("RECALL_RESTORE_VALIDATION_DSN", template)
    monkeypatch.delenv("PGHOSTADDR", raising=False)
    monkeypatch.delenv("PGSERVICE", raising=False)
    parts = conninfo_to_dict(_validation_dsn({"endpoint": "writer.example", "port": 6543}))

    assert (parts.get("host"), parts.get("port"), parts.get("dbname")) == (
        "writer.example",
        "6543",
        "fixture",
    )

def test_restore_drill_checks_smoke_timeout_before_constructing_aws_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cites red_proofs.toml#restore-drill-validates-smoke-timeout-too-late."""
    for name in ("PGHOSTADDR", "PGSERVICE", "RECALL_RESTORE_TARGET_CLUSTER",
                 "RECALL_RESTORE_TARGET_INSTANCE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "RECALL_RESTORE_SOURCE_CLUSTER": "source",
        "RECALL_RESTORE_SUBNET_GROUP": "subnet",
        "RECALL_RESTORE_KMS_KEY_ID": "key",
        "RECALL_RESTORE_INSTANCE_CLASS": "instance",
        "RECALL_RESTORE_SECURITY_GROUP_IDS": "group",
        "RECALL_RESTORE_VALIDATION_DSN": "host={host} dbname=fixture",
        "RECALL_RESTORE_EXPECTED_CHECKSUMS": (
            '{"recall_chunks_v1":"0123456789abcdef0123456789abcdef",'
            '"recall_generations":"0123456789abcdef0123456789abcdef"}'
        ),
        "RECALL_RESTORE_CHECKSUM_MODE": "full",
        "RECALL_RESTORE_SCHEMA_VERSION": "1",
        "RECALL_RESTORE_EXPECTED_GENERATION": "generation",
        "RECALL_RESTORE_EXPECTED_ROLE": "role",
        "RECALL_RESTORE_TENANT": "tenant",
        "RECALL_RESTORE_REPRESENTATIVE_CHUNK_ID": "chunk",
        "RECALL_RESTORE_SMOKE_TIMEOUT_SECONDS": "nan",
    }.items():
        monkeypatch.setenv(name, value)

    def reject_manager(**_kwargs: object) -> None:
        raise AssertionError("restore manager was reached before timeout validation")

    monkeypatch.setattr(restore_drill, "BackupManager", reject_manager)
    with pytest.raises(ApplicationSmokeError, match="timeout must be finite and positive"):
        restore_drill.run()


_KINDS = (
    ("set_config", "set_config"),
    ("pg_roles", "role_is_serving"),
    ("has_table_privilege", "grants"),
    ("max(version)", "schema"),
    ("extname = 'vector'", "pgvector"),
    ("relforcerowsecurity", "rls"),
    ("pg_indexes", "indexes"),
    ("recall_calibrations", "calibration"),
    ("WHERE hit.chunk_id", "retrieval"),
    ("ORDER BY c.embedding", "search"),
    ("active_generation_id FROM recall_tenant_state", "active_generation"),
    ("SELECT current_user", "current_user"),
)


def _kind(sql: str) -> str:
    for needle, kind in _KINDS:
        if needle in sql:
            return kind
    raise AssertionError(f"unscripted query: {sql}")


class _Cursor:
    def __init__(self, connection: _Connection) -> None:
        self.connection = connection
        self.kind = ""

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[object, ...] | None = None) -> None:
        self.kind = _kind(sql)
        self.connection.trace.append((self.kind, params))
        answer = self.connection.answers.get(self.kind, True)
        if isinstance(answer, Exception):
            raise answer

    def fetchone(self) -> tuple[object] | None:
        answer = self.connection.answers.get(self.kind, True)
        return None if answer is None else (answer,)


class _Connection:
    def __init__(self, **answers: Any) -> None:
        self.answers = {"schema": "0023", "current_user": "recall_server", **answers}
        self.trace: list[tuple[str, tuple[object, ...] | None]] = []

    def cursor(self) -> _Cursor:
        return _Cursor(self)


def _raise(_connection: object) -> dict[str, str]:
    raise RuntimeError("boom")


def test_a_tenant_whose_context_cannot_be_set_fails_every_tenant_check() -> None:
    """Cites red_proofs.toml#restore-validation-tenant-context-ignored."""
    connection = _Connection(set_config=RuntimeError("no guc"), active_generation="gen-a")
    result = validate_restored_database(
        connection,
        expected_schema_version="0023",
        expected_tenant=" tenant-a ",
        representative_chunk_id="chunk-a",
    )
    assert list(result.checks.items()) == [
        ("role", True),
        ("grants", True),
        ("schema", True),
        ("pgvector", True),
        ("rls", True),
        ("indexes", True),
        ("tenant", False),
        ("active_generation", False),
        ("calibration", False),
        ("direct_database_search", False),
        ("representative_retrieval", False),
    ]
    assert result.failures == (
        "tenant",
        "active_generation",
        "calibration",
        "direct_database_search",
        "representative_retrieval",
    )
    assert connection.trace == [
        ("set_config", ("tenant-a",)),
        ("role_is_serving", None),
        ("current_user", None),
        ("grants", None),
        ("schema", None),
        ("pgvector", None),
        ("rls", (_TENANT_POLICY, _TENANT_POLICY)),
        ("indexes", None),
        ("active_generation", ("tenant-a",)),
    ]


def test_catalog_probes_that_raise_fail_closed_and_the_rest_still_run() -> None:
    """Cites red_proofs.toml#restore-validation-grants-error-passes."""
    connection = _Connection(
        role_is_serving=RuntimeError("denied"),
        grants=RuntimeError("denied"),
        rls=RuntimeError("denied"),
        pgvector=False,
        indexes=None,
        active_generation="gen-a",
        calibration=RuntimeError("denied"),
        search=RuntimeError("denied"),
    )
    result = validate_restored_database(
        connection,
        expected_schema_version="0023",
        expected_tenant="tenant-a",
        representative_chunk_id="chunk-a",
        expected_checksums={"t": "x"},
        checksum_provider=_raise,
        representative_search=lambda _c: 1,
    )
    assert list(result.checks.items()) == [
        ("role", False),
        ("grants", False),
        ("schema", True),
        ("pgvector", False),
        ("rls", False),
        ("indexes", False),
        ("tenant", True),
        ("active_generation", True),
        ("calibration", False),
        ("direct_database_search", False),
        ("representative_retrieval", False),
        ("checksums", False),
        ("representative_search", True),
    ]
    assert connection.trace == [
        ("set_config", ("tenant-a",)),
        ("role_is_serving", None),
        ("grants", None),
        ("schema", None),
        ("pgvector", None),
        ("rls", (_TENANT_POLICY, _TENANT_POLICY)),
        ("indexes", None),
        ("active_generation", ("tenant-a",)),
        ("calibration", ("tenant-a", "gen-a")),
        ("search", ("tenant-a", "gen-a", "tenant-a", "chunk-a")),
    ]


def test_injected_checks_replace_the_sql_and_a_wrong_role_fails() -> None:
    """Cites red_proofs.toml#restore-validation-calibration-check-ignored."""
    connection = _Connection(active_generation="gen-a", retrieval=False)
    seen: list[str] = []
    result = validate_restored_database(
        connection,
        expected_schema_version="0023",
        expected_tenant="tenant-a",
        expected_generation="gen-b",
        expected_role="someone_else",
        representative_chunk_id="chunk-a",
        expected_checksums={"t": "x"},
        calibration_check=lambda _c: seen.append("calibration") or 0,
        representative_search=lambda _c: seen.append("search") or "",
    )
    assert list(result.checks.items()) == [
        ("role", False),
        ("grants", True),
        ("schema", True),
        ("pgvector", True),
        ("rls", True),
        ("indexes", True),
        ("tenant", True),
        ("active_generation", False),
        ("calibration", False),
        ("direct_database_search", True),
        ("representative_retrieval", False),
        ("checksums", False),
        ("representative_search", False),
    ]
    assert seen == ["calibration", "search"]
    assert connection.trace == [
        ("set_config", ("tenant-a",)),
        ("role_is_serving", None),
        ("current_user", None),
        ("grants", None),
        ("schema", None),
        ("pgvector", None),
        ("rls", (_TENANT_POLICY, _TENANT_POLICY)),
        ("indexes", None),
        ("active_generation", ("tenant-a",)),
        ("search", ("tenant-a", "gen-a", "tenant-a", "chunk-a")),
        ("retrieval", ("tenant-a", "gen-a", "tenant-a", "chunk-a", "chunk-a")),
    ]


def test_without_a_tenant_the_generation_is_read_from_the_session_setting() -> None:
    """Cites red_proofs.toml#restore-validation-untenanted-generation-unchecked."""
    connection = _Connection(active_generation="gen-a")
    result = validate_restored_database(
        connection,
        expected_schema_version="0024",
        expected_generation="gen-b",
        representative_chunk_id="chunk-a",
        expected_checksums={"t": "x"},
        checksum_provider=lambda _c: {"t": "x"},
    )
    assert list(result.checks.items()) == [
        ("role", True),
        ("grants", True),
        ("schema", False),
        ("pgvector", True),
        ("rls", True),
        ("indexes", True),
        ("active_generation", False),
        ("checksums", True),
    ]
    assert connection.trace[-1] == ("active_generation", None)
    assert len(connection.trace) == 8


def test_a_tenant_without_a_representative_chunk_runs_no_search() -> None:
    """Cites red_proofs.toml#restore-validation-search-without-a-chunk."""
    connection = _Connection(active_generation="gen-a")
    result = validate_restored_database(
        connection, expected_schema_version="0023", expected_tenant="tenant-a"
    )
    assert result.passed
    assert list(result.checks) == [
        "role",
        "grants",
        "schema",
        "pgvector",
        "rls",
        "indexes",
        "tenant",
        "active_generation",
        "calibration",
    ]
    assert [kind for kind, _params in connection.trace][-2:] == ["active_generation", "calibration"]


def test_restore_catalog_validation_verifies_the_full_isolation_contract() -> None:
    """Cites red_proofs.toml#restore-verifies-tenant-policy-contract."""
    queries: list[str] = []

    class Cursor(_Cursor):
        def execute(self, sql: str, params: tuple[object, ...] | None = None) -> None:
            queries.append(sql)
            super().execute(sql, params)

    class Connection(_Connection):
        def cursor(self) -> _Cursor:
            return Cursor(self)

    assert validate_restored_database(Connection(), expected_schema_version="0023").passed
    statement = next(sql for sql in queries if "relforcerowsecurity" in sql)
    assert "p.polname = c.relname || '_tenant_isolation'" in statement
    assert "p.polpermissive" in statement
    assert "p.polqual, p.polrelid) = " in statement
    assert "p.polwithcheck, p.polrelid) = " in statement
    assert "NOT EXISTS" in statement and "pg_has_role" in statement



def test_repeated_cutover_to_active_target_retains_original_rollback_target() -> None:
    """Cites red_proofs.toml#restore-cutover-replay-preserves-rollback."""
    guard = CutoverGuard(active_target="original")
    guard.freeze_writes()
    guard.cutover("restored", confirmation="CUTOVER_RESTORED_CLUSTER")
    guard.cutover("restored", confirmation="CUTOVER_RESTORED_CLUSTER")

    guard.rollback(confirmation="ROLLBACK_RESTORE")
    assert guard.active_target == "original"
    assert guard.previous_target == "restored"
    assert guard.events == ["writes_frozen", "cutover", "rollback"]
