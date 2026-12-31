"""Forgetting a memo retracts its facts on PostgreSQL, exactly as on a lite store.

The lite file is covered by `tests/test_fact_retraction.py`; this module covers what only a database
can show: migration 0026 admits a `retracted` event through the protected append function, and the
same forget sequence writes the same retraction events (ids, request ids, codes, cards) on both
backends.

Invariants and the failure each one catches:
- P1 a fact whose only memo is forgotten is no longer current on PostgreSQL.
- P2 PostgreSQL and lite record the same events for apply, duplicate, forget one memo, forget the
  other, and re-learn, and project the same current facts after each step.

Red proof (2026-10-14), each then restored and green; node ids and failure lines in each docstring.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest

from recall import fact_retraction
from recall.fact_ledger import PostgresFactLedger
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import DecisionCode, FactApplicationRequest, ProvenanceController
from recall.store import PgVectorStore
from recall.types import AtomicFact, Chunk
from recall.memory_lifecycle import forget_memory, withdraw_memory
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card

pytestmark = requires_db
DIM = 4
GEN = "generation-retraction"
DOOR = AtomicFact(namespace="memory", subject="user", predicate="door_code", object="4512")


def _remember(store: Any, name: str) -> None:
    store.upsert(
        [Chunk(f"chunk-{name}", f"/notes/{name}", f"text of {name}", {"file": name})],
        [[1.0] + [0.0] * (DIM - 1)],
    )


def _apply(store: Any, cards: Any, ledger: Any, name: str, request_id: str) -> str:
    card = evidence_card(DOOR, tenant=store.tenant, generation=GEN, chunk=f"chunk-{name}", source=name)
    cards.put((card,))
    decision = ProvenanceController(
        tenant_id=store.tenant, generation_id=GEN, cards=cards, ledger=ledger,
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="retraction-test",
    ).apply_fact(FactApplicationRequest(DOOR, (card.card_id,), request_id))
    return str(decision.code)


def _view(event: Any) -> tuple[Any, ...]:
    """Everything but `created_at`: a forget stamps the wall clock, which two runs cannot share."""
    return (
        event.event_id, event.event_type, event.fact_id, event.generation_id,
        [card.card_id for card in event.evidence_cards], list(event.supersedes_fact_ids),
        event.request_id, event.writer, event.decision_code,
    )


def _pg(make_store: Callable[[int], PgVectorStore], tenant: str) -> PgVectorStore:
    table = make_store(DIM).table  # a migrated throwaway table, dropped after the test
    return PgVectorStore(TEST_DSN, dim=DIM, table=table, tenant=tenant)


def test_p1_forgetting_a_facts_only_memo_retracts_it_on_postgres(make_store: Callable[[int], PgVectorStore]) -> None:
    """Node tests/test_fact_retraction_postgres.py::test_p1_forgetting_a_facts_only_memo_retracts_it_on_postgres.

    Red against the pre-fix chain end `3d7d42b27`: fails on "the fact outlived its forgotten
    memo". Red, with migration 0026 removed from the package (its SQL file and checksum entry):
    the append function refuses the `retracted` envelope, the forget reports -1 and the same
    assertion fails.
    """
    tenant = f"retract-{uuid4().hex}"
    store = _pg(make_store, tenant)
    try:
        _remember(store, "door.md")
        ledger = PostgresFactLedger(TEST_DSN, tenant_id=tenant)
        assert _apply(store, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant), ledger, "door.md", "r1") == "APPLIED"

        result = forget_memory(store, ["door.md"])

        listed = [e.fact_id for e in ledger.current(tenant_id=tenant, now=NOW)]
        assert listed == [], f"the fact outlived its forgotten memo: {listed} ({result.message})"
        assert result.facts_retracted == 1
        assert [e.decision_code for e in ledger.events if e.event_type == "retracted"] == [DecisionCode.SOURCE_FORGOTTEN]
    finally:
        store.close()


@pytest.mark.parametrize("operation", ["forget", "withdraw"])
def test_one_erasure_verifies_each_fact_write_target_once_per_operation(
    make_store: Callable[[int], PgVectorStore], monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """red_proofs.toml#erasure-resolves-its-ledger-twice"""
    tenant = f"retract-targets-{uuid4().hex}"
    store = _pg(make_store, tenant)
    try:
        _remember(store, "door.md")
        ledger = PostgresFactLedger(TEST_DSN, tenant_id=tenant)
        assert _apply(store, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant), ledger, "door.md", "r1") == "APPLIED"
        monkeypatch.setenv(fact_retraction.FACT_WRITE_DSN_ENV, TEST_DSN)
        real = fact_retraction._fact_relations_in_public
        verified: list[str] = []

        def counted(dsn: str, *, operation: fact_retraction.FactOperation = "ledger") -> bool:
            verified.append(operation)
            return real(dsn, operation=operation)

        monkeypatch.setattr(fact_retraction, "_fact_relations_in_public", counted)

        if operation == "forget":
            changed = forget_memory(store, ["door.md"]).facts_retracted
        else:
            changed = withdraw_memory(store, ["door.md"], withdrew=[]).facts_withdrawn

        assert changed == 1
        assert ledger.current(tenant_id=tenant, now=NOW) == ()
        assert verified == ["ledger", "ledger", "redaction", "redaction"]
    finally:
        store.close()


@pytest.mark.parametrize("method", ["retract_forgotten", "withdraw_forgotten"])
def test_an_erasure_that_selects_no_fact_reads_the_history_once(
    make_store: Callable[[int], PgVectorStore], monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """red_proofs.toml#fact-ledger-postgres-empty-retraction-reads-twice and
    red_proofs.toml#fact-ledger-postgres-empty-withdrawal-reads-twice.

    The control is the same call for the memo that does state a fact: planned twice, and appended.
    """
    tenant = f"retract-reads-{uuid4().hex}"
    ledger = PostgresFactLedger(TEST_DSN, tenant_id=tenant)
    store = _pg(make_store, tenant)
    try:
        assert _apply(store, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant), ledger, "door.md", "r1") == "APPLIED"
    finally:
        store.close()
    real = PostgresFactLedger._events
    reads: list[int] = []

    def counted(self: PostgresFactLedger, conn: Any, **kwargs: Any) -> Any:
        events = real(self, conn, **kwargs)
        reads.append(len(events))
        return events

    monkeypatch.setattr(PostgresFactLedger, "_events", counted)

    def erase(name: str) -> tuple[int, list[int]]:
        reads.clear()
        written = getattr(ledger, method)(
            tenant_id=tenant, touched=lambda card: card.source == name, gone=lambda card: card.source == name
        )
        return len(written), list(reads)

    assert erase("other.md") == (0, [1]), "an erasure that selects no fact read the history again"
    assert erase("door.md") == (1, [1, 1]), "an erasure that selects a fact did not plan again under its locks"


def _scenario(store: Any, cards: Any, ledger: Callable[[], Any]) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []

    def step(label: str, value: Any) -> None:
        out.append((label, value))
        out.append((f"{label}: current", [e.event_id for e in ledger().current(tenant_id=store.tenant, now=NOW)]))

    _remember(store, "a.md")
    _remember(store, "b.md")
    step("apply a", _apply(store, cards, ledger(), "a.md", "r1"))
    step("duplicate b", _apply(store, cards, ledger(), "b.md", "r2"))
    step("forget a", forget_memory(store, ["a.md"]).facts_retracted)
    step("forget b", forget_memory(store, ["b.md"]).facts_retracted)
    _remember(store, "c.md")
    step("re-learn c", _apply(store, cards, ledger(), "c.md", "r3"))
    out.append(("events", sorted(_view(e) for e in ledger().events)))
    return out


def test_p2_postgres_and_lite_retract_the_same(
    tmp_path: Path, make_store: Callable[[int], PgVectorStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Node tests/test_fact_retraction_postgres.py::test_p2_postgres_and_lite_retract_the_same.

    Red, mutation of `LiteFactLedger.retract_forgotten` (recall/lite/facts.py) minting its event id
    from `retraction_ids(...)` plus a suffix: fails at step "events". Red against the pre-fix
    chain end: `ForgetResult` has no `facts_retracted`, so the scenario raises AttributeError at
    "forget a" on both backends; that is not an assertion failure, so the mutation is the proof.

    Since forget erases values under fresh random ids (`recall.fact_redaction`), each backend runs
    with the same fixed id sequence, so the ids still compare.
    """
    import itertools

    from recall import fact_redaction

    prefix = uuid4().hex[:16]  # event and card ids are global keys: unique to this test

    def fixed_ids() -> None:
        counter = itertools.count()
        monkeypatch.setattr(fact_redaction, "_token", lambda: f"{prefix}{next(counter):016x}")

    tenant = f"retract-parity-{uuid4().hex}"
    pg_store = _pg(make_store, tenant)
    lite_store = LiteStore(tmp_path / "parity.db", dim=DIM, tenant=tenant)
    try:
        fixed_ids()
        expected = _scenario(
            pg_store, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant),
            lambda: PostgresFactLedger(TEST_DSN, tenant_id=tenant),
        )
        fixed_ids()
        actual = _scenario(lite_store, LiteEvidenceCardStore(lite_store), lambda: LiteFactLedger(lite_store))
    finally:
        pg_store.close()
        lite_store.close()
    assert [label for label, _ in expected] == [label for label, _ in actual]
    for (label, want), (_, got) in zip(expected, actual, strict=True):
        assert got == want, f"step {label}: postgres {want!r} != lite {got!r}"
    steps = dict(expected)
    # The scenario must exercise what it claims: a kept fact, a retraction, a new application.
    assert steps["apply a"] == "APPLIED" and steps["duplicate b"] == "DUPLICATE"
    assert steps["forget a"] == 0 and steps["forget a: current"] != []
    assert steps["forget b"] == 1 and steps["forget b: current"] == []
    assert steps["re-learn c"] == "APPLIED" and len(steps["re-learn c: current"]) == 1


def test_env003_the_latest_chunk_record_is_read_per_tenant_in_append_order(
    make_store: Callable[[int], PgVectorStore],
) -> None:
    """Node tests/test_fact_retraction_postgres.py::test_env003_the_latest_chunk_record_is_read_per_tenant_in_append_order.

    CCA ENV-003 of run 20261106T212835Z: `ReceiptsAuditMixin.latest_chunk_records` had no test on
    PostgreSQL. One tenant prunes chunk c1 and then forgets it; another tenant prunes a chunk of the
    same id afterwards. The first tenant's latest record is its own forget, whatever the other
    tenant wrote, and the ids-only read the prune uses (`PgVectorStore.chunk_ids_for_sources`)
    returns this tenant's chunks only, though the other tenant holds a chunk of the same id and
    source. Red, mutation of `ReceiptsAuditMixin.latest_chunk_records` (recall/store_receipts.py:
    `tenant_id = %s` replaced by `(tenant_id = %s OR TRUE)`, CI run 42312910524): fails on "another
    tenant's record decided this tenant's chunk". (`%s IS NOT NULL` was rejected as proof: it errors
    with IndeterminateDatatype before any assertion.) Red, mutation of
    `PgVectorStore.chunk_ids_for_sources` (recall/store.py: `tenant_id = %s` replaced by
    `(tenant_id = %s OR TRUE)`): fails on "another tenant's chunk was read for this tenant's prune".
    """
    mine = _pg(make_store, f"env003-{uuid4().hex[:8]}")
    other = PgVectorStore(TEST_DSN, dim=DIM, table=mine.table, tenant=f"env003-{uuid4().hex[:8]}")
    mine.append_audit_event("prune_source_chunks", {"chunk_ids": ["c1", "c2"]}, source_uri="/notes/a.md")
    mine.append_audit_event("forget_source_chunks", {"chunk_ids": ["c1"]}, source_uri="/notes/a.md")
    other.append_audit_event("prune_source_chunks", {"chunk_ids": ["c1"]}, source_uri="/elsewhere/a.md")

    latest = mine.latest_chunk_records(["c1", "c2", "c3"])

    assert latest == {
        "c1": ("forget_source_chunks", "/notes/a.md"),
        "c2": ("prune_source_chunks", "/notes/a.md"),
    }, f"another tenant's record decided this tenant's chunk: {latest}"
    assert latest["c1"].kind == "forget_source_chunks" and latest["c2"].source == "/notes/a.md"
    _remember(mine, "a.md")
    _remember(mine, "b.md")
    _remember(other, "a.md")
    ids = mine.chunk_ids_for_sources(["/notes/a.md", "/notes/b.md", "/notes/gone.md"])
    assert ids == {"/notes/a.md": ["chunk-a.md"], "/notes/b.md": ["chunk-b.md"]}, (
        f"another tenant's chunk was read for this tenant's prune: {ids}"
    )


def test_the_records_of_many_chunks_are_read_without_comparing_every_pair(
    make_store: Callable[[int], PgVectorStore],
) -> None:
    """40,000 cited chunk ids against 40,000 recorded ones: about half a second a read when the ids are hashed,
    and more than 40 s when each is compared with every recorded one. PostgreSQL can stop hashing them on the
    sixth run of a prepared statement, so it is read seven times on a connection that prepares at once
    (`red_proofs.toml#chunk-records-compare-every-pair`, `red_proofs.toml#chunk-records-read-by-a-generic-plan`)."""
    tenant = f"many-{uuid4().hex[:8]}"
    store = PgVectorStore(TEST_DSN, dim=DIM, table=make_store(DIM).table, tenant=tenant, statement_timeout_ms=4000)
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        conn.execute(
            "INSERT INTO recall_audit_events (tenant_id, event_id, event_type, actor, source_uri, payload) "
            "SELECT %s, %s || memo, 'prune_source_chunks', 'test', '/m/' || memo || '.md', jsonb_build_object("
            "'chunk_ids', (SELECT jsonb_agg('c' || lpad((memo * 1000 + k)::text, 7, '0')) FROM generate_series(0, 999) k)) "
            "FROM generate_series(1, 40) memo", (tenant, tenant),
        )
    store.append_audit_event("forget_source_chunks", {"chunk_ids": ["c0002000"]}, source_uri="/m/2.md")
    cited = ["c0001000", "c0002000", "c0040999", *(f"d{number:07}" for number in range(39_997))]
    expected = {
        "c0001000": ("prune_source_chunks", "/m/1.md"),
        "c0002000": ("forget_source_chunks", "/m/2.md"),
        "c0040999": ("prune_source_chunks", "/m/40.md"),
    }

    def prepare_at_once(conn: psycopg.Connection) -> None:
        conn.prepare_threshold = 0

    store._with_retry(prepare_at_once)
    answers: list[object] = []
    while len(answers) < 7 and "timed out" not in answers:
        try:
            answers.append(store.latest_chunk_records(cited))
        except psycopg.errors.QueryCanceled:
            answers.append("timed out")

    assert answers == [expected] * 7


def test_owner_sources_forgotten_as_reads_this_tenants_alias_records(
    make_store: Callable[[int], PgVectorStore],
) -> None:
    """Node tests/test_fact_retraction_postgres.py::test_owner_sources_forgotten_as_reads_this_tenants_alias_records.

    Owner decision 2026-11-07: a bare name forgets a pruned memo only when nothing else, a memo a
    forget recorded under it included, carries that name. `ReceiptsAuditMixin.sources_forgotten_as`
    maps each name to the sources this tenant forgot under it, never another tenant's. Red,
    mutation of the SQL now in `_sources_recorded_as` (recall/store_receipts.py: `tenant_id = %s` replaced by
    `(tenant_id = %s OR TRUE)`, CI run 42376218427): fails on "another tenant's forget stood for
    this tenant's name".
    """
    mine = _pg(make_store, f"owner-{uuid4().hex[:8]}")
    other = PgVectorStore(TEST_DSN, dim=DIM, table=mine.table, tenant=f"owner-{uuid4().hex[:8]}")
    mine.append_audit_event("forget_source_aliases", {"aliases": ["x.md", "notes/x.md"]}, source_uri="/A/x.md")
    other.append_audit_event("forget_source_aliases", {"aliases": ["x.md"]}, source_uri="/C/x.md")

    found = mine.sources_forgotten_as(["x.md", "y.md"])

    assert found == {"x.md": {"/A/x.md"}}, f"another tenant's forget stood for this tenant's name: {found}"


def test_sources_once_named_reads_this_tenants_records(
    make_store: Callable[[int], PgVectorStore],
) -> None:
    """red_proofs.toml#pruned-names-read-per-tenant"""
    mine = _pg(make_store, f"pruned-{uuid4().hex[:8]}")
    other = PgVectorStore(TEST_DSN, dim=DIM, table=mine.table, tenant=f"pruned-{uuid4().hex[:8]}")
    mine.append_audit_event("prune_source_chunks", {"chunk_ids": ["c1"], "aliases": ["x.md"]}, source_uri="/A/x.md")
    mine.append_audit_event("prune_source_chunks", {"chunk_ids": ["c2"]}, source_uri="/B/x.md")
    mine.append_audit_event("forget_source_aliases", {"aliases": ["x.md"]}, source_uri="/D/x.md")
    other.append_audit_event("prune_source_chunks", {"chunk_ids": ["c3"], "aliases": ["x.md"]}, source_uri="/C/x.md")

    assert mine.sources_once_named(["x.md", "y.md"]) == {"x.md": {"/A/x.md"}}
    assert mine.sources_forgotten_as(["x.md"]) == {"x.md": {"/D/x.md"}}


def test_perf002_present_chunk_ids_reads_this_tenants_chunks_only(
    make_store: Callable[[int], PgVectorStore],
) -> None:
    """Node tests/test_fact_retraction_postgres.py::test_perf002_present_chunk_ids_reads_this_tenants_chunks_only.

    CCA PERF-002 of run 20261106T121445Z: after deletion a forget asks which erased chunks are
    back in one ids-only read, `PgVectorStore.present_chunk_ids`. It must answer for this tenant
    only, since another tenant may hold a chunk of the same id. Red, mutation of
    `PgVectorStore.present_chunk_ids` (recall/store.py: `tenant_id = %s` replaced by
    `(tenant_id = %s OR TRUE)`): fails on "another tenant's chunk counted as this tenant's".
    """
    mine = _pg(make_store, f"perf002-{uuid4().hex[:8]}")
    other = PgVectorStore(TEST_DSN, dim=DIM, table=mine.table, tenant=f"perf002-{uuid4().hex[:8]}")
    _remember(mine, "a.md")
    _remember(other, "b.md")

    found = mine.present_chunk_ids(["chunk-a.md", "chunk-b.md", "chunk-gone.md"])

    assert found == {"chunk-a.md"}, f"another tenant's chunk counted as this tenant's: {found}"
    assert mine.present_chunk_ids([]) == set()
