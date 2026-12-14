"""The cutover host gate reads catalog facts, never the generation's row counts.

Finding PERF-001. `generation_host_failures` read `readiness_facts()`, which runs a
tenant-scoped `count(*)` and a `count(*) FILTER (WHERE NOT metadata ? 'embedding_profile')`
that this path never uses, and `validate_generation_parity` then runs `count()` for the same
tenant scope. For a base `PgVectorStore` `_row_scope_args()` is empty, so those are one and
the same aggregate: every generation table was scanned twice per parity run. The gate now
reads `catalog_facts()`, and the generation-scoped `count()` stays where it is used.

The stores are fakes that RECORD which accessor produced the facts, so the assertion is about
which read the gate makes, not about a statement count on a live database. No database runs.

Red proof: `red_proofs.toml#migration-host-gate-reads-readiness-facts`.
"""

from __future__ import annotations

from typing import Any

import pytest

import recall.store as store_module
from recall.migration import generation_host_failures, validate_generation_parity


class _FactStore:
    """Both fact accessors, each recording that it was the one the gate asked."""

    tenant = "t1"

    def __init__(
        self,
        *,
        rls_enabled: bool = True,
        indexes_valid: bool = True,
        dimension: int | None = 8,
        rows: int = 7,
        rows_without_profile: int = 2,
    ) -> None:
        self._catalog = {
            "rls_enabled": rls_enabled,
            "indexes_valid": indexes_valid,
            "dimension": dimension,
        }
        self._rows = rows
        self._rows_without_profile = rows_without_profile
        self.catalog_calls = 0
        self.readiness_calls = 0
        self.count_calls = 0

    def catalog_facts(self) -> dict[str, object]:
        self.catalog_calls += 1
        return dict(self._catalog)

    def readiness_facts(self) -> dict[str, object]:
        self.readiness_calls += 1
        return {
            **self._catalog,
            "rows": self._rows,
            "rows_without_profile": self._rows_without_profile,
        }

    def source_raw_hashes(self) -> dict[str, str]:
        return {"s3://x/one.md": "h1"}

    def source_chunk_counts(self) -> dict[str, int]:
        return {"s3://x/one.md": 1}

    def count(self) -> int:
        self.count_calls += 1
        return 1


def test_host_gate_reads_catalog_facts_and_never_the_readiness_counts() -> None:
    """The gate must ask catalog facts, so the readiness count aggregate never runs on this path.

    Red proof: `red_proofs.toml#migration-host-gate-reads-readiness-facts`.
    """
    active = _FactStore(indexes_valid=False)
    shadow = _FactStore(rls_enabled=False)

    failures = generation_host_failures(active, shadow)

    assert failures == (
        "one or more generation indexes are invalid on the active generation",
        "row level security is not forced on the shadow generation",
    ), failures
    assert active.readiness_calls == 0, "the gate ran the readiness count aggregate"
    assert shadow.readiness_calls == 0, "the gate ran the readiness count aggregate"
    assert active.catalog_calls == 1 and shadow.catalog_calls == 1
    assert active.count_calls == 0 and shadow.count_calls == 0


def test_the_both_invalid_index_message_names_both_generations() -> None:
    """A failure string that names neither side is the one an operator cannot map to a generation.

    Red proof: `red_proofs.toml#migration-host-gate-both-invalid-names-both-generations`.
    """
    active = _FactStore(indexes_valid=False, rls_enabled=False)
    shadow = _FactStore(indexes_valid=False, rls_enabled=False)

    failures = generation_host_failures(active, shadow)

    assert failures == (
        "one or more generation indexes are invalid on both generations",
        "row level security is not forced on both generations",
    ), failures


def test_parity_reads_each_generation_with_one_count_and_no_readiness_counts() -> None:
    """The same aggregate must not run twice: one generation-scoped count, no readiness count."""
    active = _FactStore()
    shadow = _FactStore()

    parity = validate_generation_parity(active, shadow)

    assert parity.valid is True, parity.failures
    assert active.readiness_calls == 0 and shadow.readiness_calls == 0
    assert active.catalog_calls == 1 and shadow.catalog_calls == 1
    assert active.count_calls == 1 and shadow.count_calls == 1


class _Cursor:
    def __init__(self, rows: tuple[tuple[Any, ...], ...]) -> None:
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _Connection:
    """Answers the three statements `readiness_facts` sends, by their catalog target."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    def execute(self, sql: str, _params: object = None) -> _Cursor:
        self.statements.append(sql)
        if "pg_attribute" in sql:
            return _Cursor(((True, True, 8),))  # rls on, rls forced, atttypmod 8
        if "pg_index" in sql:
            return _Cursor((("chunks_tsv_idx", True), ("chunks_emb_idx", True)))
        if "count(*)" in sql:
            return _Cursor(((3, 1),))
        return _Cursor(())


def test_readiness_facts_still_answers_the_five_keys_it_always_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refactor must not change `readiness_facts`' keys or values, only where they come from.

    It must also stay ONE `_with_retry` unit: expressing it in terms of `catalog_facts()` made it
    two, so every readiness call paid a second pool checkout, or a second `tenant_transaction`
    with its `SET LOCAL`, for these same three statements.

    Red proof: `red_proofs.toml#readiness-facts-splits-into-two-units`.
    """
    connection = _Connection()
    monkeypatch.setattr(store_module.PgVectorStore, "_connect", lambda _self: connection)
    units: list[object] = []
    one_unit = store_module.PgVectorStore._with_retry

    def _recording_unit(self: Any, op: Any) -> Any:
        units.append(op)
        return one_unit(self, op)

    monkeypatch.setattr(store_module.PgVectorStore, "_with_retry", _recording_unit)
    store = store_module.PgVectorStore("postgresql:///unused", dim=8, table="chunks", tenant="t1")

    facts = store.readiness_facts()

    assert dict(facts) == {
        "rls_enabled": True,
        "indexes_valid": True,
        "dimension": 8,
        "rows": 3,
        "rows_without_profile": 1,
    }, facts
    assert len(connection.statements) == 3, connection.statements
    assert len(units) == 1, "readiness_facts acquired a second execution unit for one call"

