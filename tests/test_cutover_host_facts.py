"""`--allow-divergent-corpus` waives corpus divergence, never a host fact about a generation.

STAKES-002. `ControlPlane.cutover(..., allow_divergent_corpus=True)` skipped `_require_parity`
entirely, and `validate_generation_parity` folds two catalog facts (`indexes_valid` and
`rls_enabled`) into the same verdict as the corpus comparison. The flag therefore waived them
too, and promoted a shadow whose serving store refuses to open (`recall_mcp/stores.py`), leaving
the tenant dark at the swap. `_require_non_empty_shadow` was moved out of parity for the same
reason; so is this check.

These tests drive the real `ControlPlane.cutover` and its real flag decision. Only the database
boundary is faked: a scripted connection answers the control-plane rows, and
`recall.store.PgVectorStore` is replaced with a store returning controlled catalog facts and
counts. The cutover's own statements and decisions run against that connection, and
`_generation_stores`, `validate_table_name`, `generation_host_failures` and
`validate_generation_parity` run for real; the transaction, the advisory lock and any rollback
are faked.

Red proof: `tests/red_proofs.toml#cutover-flag-skips-host-facts`.
"""

from __future__ import annotations

import copy

import pytest

import recall.store as store_module
from recall.control_plane import ControlPlane

TENANT = "acme"
ACTIVE = "g_active"
SHADOW = "g_shadow"
ACTIVE_TABLE = "chunks_active"
SHADOW_TABLE = "chunks_shadow"

HOST_OK = {
    ACTIVE_TABLE: {"indexes_valid": True, "rls_enabled": True},
    SHADOW_TABLE: {"indexes_valid": True, "rls_enabled": True},
}
SAME_HASHES = {
    ACTIVE_TABLE: {"s3://x/one.md": "h1"},
    SHADOW_TABLE: {"s3://x/one.md": "h1"},
}
SAME_COUNTS = {
    ACTIVE_TABLE: {"s3://x/one.md": 1},
    SHADOW_TABLE: {"s3://x/one.md": 1},
}
DIVERGENT_HASHES = {
    ACTIVE_TABLE: {"s3://x/one.md": "h1"},
    SHADOW_TABLE: {"s3://x/two.md": "h2"},
}
DIVERGENT_COUNTS = {
    ACTIVE_TABLE: {"s3://x/one.md": 1},
    SHADOW_TABLE: {"s3://x/two.md": 1},
}

FLAG_HINT = "re-run with --allow-divergent-corpus"


class _Cursor:
    def __init__(self, rows=()) -> None:
        self._rows = tuple(rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _Transaction:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None


class _Connection:
    """Answers the control-plane statements cutover issues, in the order it issues them."""

    def __init__(self, rows, declared) -> None:
        self._rows = tuple(rows)
        self._declared = declared
        self._states = {row[0]: "ready" for row in rows}
        self.statements: list[tuple[str, object]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    transaction = _Transaction

    def execute(self, sql, params=None):
        self.statements.append((sql, params))
        text = sql.strip()
        if text.startswith("SELECT active_generation, shadow_generation"):
            return _Cursor(((ACTIVE, SHADOW),))
        if text.startswith("SELECT count(*) FROM recall_migration_events"):
            return _Cursor(((0,),))
        if text.startswith("SELECT state FROM recall_index_generations"):
            return _Cursor(((self._states[params[0]],),))
        if text.startswith(
            "SELECT physical_table, dimension, chunk_count FROM recall_index_generations"
        ):
            return _Cursor((self._declared[params[0]],))
        if text.startswith(
            "SELECT generation_id, physical_table, dimension, embedding_profile, chunk_count"
        ):
            wanted = set(params[0])
            return _Cursor(row for row in self._rows if row[0] in wanted)
        return _Cursor()


def _fake_store(facts, hashes, counts):
    class _Store:
        def __init__(self, _dsn, dim=None, table=None, *, tenant=None, **_kwargs) -> None:
            self.table = table
            self.tenant = tenant

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def catalog_facts(self):
            return dict(facts[self.table])

        def readiness_facts(self):
            return dict(facts[self.table])

        def source_raw_hashes(self):
            return dict(hashes[self.table])

        def source_chunk_counts(self):
            return dict(counts[self.table])

        def count(self):
            return sum(counts[self.table].values())

    return _Store


def _cutover_env(monkeypatch, *, facts, hashes, counts):
    declared = {
        ACTIVE: (ACTIVE_TABLE, 8, sum(counts[ACTIVE_TABLE].values())),
        SHADOW: (SHADOW_TABLE, 8, sum(counts[SHADOW_TABLE].values())),
    }
    rows = [
        (ACTIVE, ACTIVE_TABLE, 8, "profile-a", declared[ACTIVE][2]),
        (SHADOW, SHADOW_TABLE, 8, "profile-a", declared[SHADOW][2]),
    ]
    connection = _Connection(rows, declared)
    control = ControlPlane("postgresql:///unused")
    control._connect = lambda: connection  # type: ignore[method-assign]  # the scripted connection stands in for the database for this test
    monkeypatch.setattr(store_module, "PgVectorStore", _fake_store(facts, hashes, counts))
    return control, connection


def _swapped(connection) -> bool:
    return any(
        sql.strip().startswith("UPDATE recall_tenant_routes")
        for sql, _params in connection.statements
    )


def _refusal(call) -> str:
    with pytest.raises(RuntimeError) as raised:
        call()
    return str(raised.value)


def test_the_flag_does_not_promote_a_shadow_whose_index_is_invalid(monkeypatch) -> None:
    facts = copy.deepcopy(HOST_OK)
    facts[SHADOW_TABLE]["indexes_valid"] = False
    control, connection = _cutover_env(
        monkeypatch, facts=facts, hashes=SAME_HASHES, counts=SAME_COUNTS
    )

    message = _refusal(lambda: control.cutover(TENANT, allow_divergent_corpus=True))

    assert "one or more generation indexes are invalid on the shadow generation" in message, message
    assert "on the active generation" not in message, message
    assert FLAG_HINT not in message, message
    assert not _swapped(connection), "the invalid-index shadow was promoted"


def test_the_flag_does_not_promote_a_generation_without_forced_rls(monkeypatch) -> None:
    facts = copy.deepcopy(HOST_OK)
    facts[ACTIVE_TABLE]["rls_enabled"] = False
    control, connection = _cutover_env(
        monkeypatch, facts=facts, hashes=SAME_HASHES, counts=SAME_COUNTS
    )

    message = _refusal(lambda: control.cutover(TENANT, allow_divergent_corpus=True))

    assert "row level security is not forced on the active generation" in message, message
    assert "on both generations" not in message, message
    assert FLAG_HINT not in message, message
    assert not _swapped(connection), "a generation without forced RLS was promoted"


def test_the_flag_still_promotes_a_divergent_corpus(monkeypatch) -> None:
    """Control: the escape hatch keeps its documented job, or this fix broke the workflow."""
    control, connection = _cutover_env(
        monkeypatch, facts=HOST_OK, hashes=DIVERGENT_HASHES, counts=DIVERGENT_COUNTS
    )

    control.cutover(TENANT, allow_divergent_corpus=True)

    assert _swapped(connection)


def test_the_default_path_still_refuses_divergence_and_still_names_the_flag(monkeypatch) -> None:
    control, connection = _cutover_env(
        monkeypatch, facts=HOST_OK, hashes=DIVERGENT_HASHES, counts=DIVERGENT_COUNTS
    )

    message = _refusal(lambda: control.cutover(TENANT))

    assert "shadow generation contains extra sources" in message, message
    assert FLAG_HINT in message, message
    assert not _swapped(connection)


def test_a_default_path_host_refusal_does_not_name_the_flag(monkeypatch) -> None:
    facts = copy.deepcopy(HOST_OK)
    facts[SHADOW_TABLE]["indexes_valid"] = False
    control, _connection = _cutover_env(
        monkeypatch, facts=facts, hashes=SAME_HASHES, counts=SAME_COUNTS
    )

    message = _refusal(lambda: control.cutover(TENANT))

    assert "one or more generation indexes are invalid on the shadow generation" in message, message
    assert "on the active generation" not in message, message
    assert FLAG_HINT not in message, message


def test_a_combined_refusal_reports_both_causes_without_naming_the_flag(monkeypatch) -> None:
    facts = copy.deepcopy(HOST_OK)
    facts[SHADOW_TABLE]["indexes_valid"] = False
    control, connection = _cutover_env(
        monkeypatch, facts=facts, hashes=DIVERGENT_HASHES, counts=DIVERGENT_COUNTS
    )

    message = _refusal(lambda: control.cutover(TENANT))

    assert "one or more generation indexes are invalid on the shadow generation" in message, message
    assert "shadow generation contains extra sources" in message, message
    assert FLAG_HINT not in message, message
    assert not _swapped(connection)
