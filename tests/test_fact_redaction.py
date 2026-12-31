"""Forgetting a memo erases the fact values it supplied, on PostgreSQL and on a lite store.

`recall_forget` retracted a fact whose only evidence was the forgotten memo, which hid it, but the
value stayed in the append-only fact ledger, in every evidence card citing the memo and in replay
receipts, and the ids that hash the value (fact, card, event) let a low-entropy value be recovered
by enumeration. `recall.fact_redaction` now rewrites all of them in place, through migration 0029's
protected function on PostgreSQL and under the lite file's redaction session.

Invariants and the failure each one catches (every test runs on both backends; `pg` needs the
test database):
- T1 after forgetting the memo that stated `door_code 4512` (and a refused `7777`), no row of the
  ledger, card, outbox or receipt tables contains either value; on a lite store neither does the
  file or its write-ahead log.
- T2 enumerating `0000` to `9999` against every id left in the tenant finds no match, although the
  same enumeration recovers the value before the forget.
- T3 every fact that survives is listed exactly as before (only cards of the forgotten memo are
  replaced), and every forgotten fact stays hidden, including one whose value another memo's
  records still hold.
- T4 a fact a surviving memo also states is neither retracted nor erased.
- T5 the triggers still refuse every DELETE and every ordinary UPDATE, and under the redaction
  flag an UPDATE of a column a redaction never changes.
- T6 a second forget of the same names erases nothing new; an injected failure reports -1 and
  leaves the value, and the same forget re-run erases it.
- T7 both backends write the same events, ids included, for the same sequence.
- T8 (PostgreSQL) a role granted UPDATE on the outbox that sets the redaction flag itself is
  still refused: the triggers honour the flag only for the table's owner.
- T9 (PostgreSQL) the redaction function refuses a plan that renames an event whose value it
  does not erase, and the outbox refuses a snapshot whose fact turns into another value.
- T10 a withdraw erases the values like a forget, and its `withdrawn` event follows the assertion
  the redaction renamed: it still names a ledger event, the value the withdrawn successor hid is
  current again, and no id left recovers the erased value (the withdrawal's id hashes the old
  assertion id, which hashes the value).
- T11 the materialized current facts (migration 0030) are rebuilt in the redaction: they name no
  id the redaction replaced, and the next read is answered from them.

Red proof, 2026-10-19, run on the remote test host, each then restored and green; the node id,
baseline or mutation, production symbol and failure are in each test's docstring.
"""

from __future__ import annotations

import itertools
import json
import re
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from recall.fact_events import FactEvent
from recall.fact_ledger import (
    PostgresFactLedger,
    PostgresMaterializationOutbox,
    assertion_event_id,
    decision_event_id,
)
from recall.fact_projection import windowed_successors
from recall.fact_redaction import (
    _LEDGER_ROW_SQL,
    LedgerRow,
    LiteFactRedactor,
    PostgresFactRedactor,
    RedactionPlan,
    _lite_row,
    _pg_row,
    plan_redaction,
)
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger, ensure_fact_tables
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import (
    DecisionCode,
    FactApplicationRequest,
    current_fact_listing,
    WITHDRAWAL_REQUEST_PREFIX,
    ProvenanceController,
    fact_identity,
    withdrawn_event_ids,
)
from recall.store import PgVectorStore
from recall.types import AtomicFact, Chunk, is_redaction_marker
from recall.memory_lifecycle import forget_memory, withdraw_memory
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card

DIM = 4
GEN = "generation-redaction"


def _fact(predicate: str, value: str) -> AtomicFact:
    return AtomicFact(namespace="memory", subject="user", predicate=predicate, object=value)


DOOR = _fact("door_code", "4512")
REFUSED = _fact("door_code", "7777")
CITY = _fact("city", "Turin")
PET = _fact("pet", "cat")
PLATE = _fact("plate", "AB123")


@dataclass
class Backend:
    name: str
    store: Any
    tenant: str
    cards: Any

    def ledger(self) -> Any:
        if self.name == "lite":
            return LiteFactLedger(self.store)
        return PostgresFactLedger(TEST_DSN, tenant_id=self.tenant)

    def remember(self, name: str, text: str | None = None) -> None:
        self.store.upsert(
            [Chunk(f"chunk-{name}", f"/notes/{name}", text or f"text of {name}", {"file": name})],
            [[1.0] + [0.0] * (DIM - 1)],
        )

    def apply(self, fact: AtomicFact, name: str, request_id: str, links: tuple[str, ...] = ()) -> str:
        card = evidence_card(
            fact, tenant=self.tenant, generation=GEN, chunk=f"chunk-{name}", source=name, links=links
        )
        self.cards.put((card,))
        decision = ProvenanceController(
            tenant_id=self.tenant, generation_id=GEN, cards=self.cards, ledger=self.ledger(),
            source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="redaction-test",
        ).apply_fact(FactApplicationRequest(fact, (card.card_id,), request_id))
        return str(decision.code)

    def rows(self) -> list[str]:
        """Every value-bearing column of the tenant's fact tables, as text."""
        tables = [
            "SELECT event_id, request_id, fact_id, fact, evidence_cards, supersedes_fact_ids "
            "FROM recall_fact_ledger_events WHERE tenant_id = {p}",
            "SELECT card_id, chunk_id, source_digest, card FROM recall_evidence_cards WHERE tenant_id = {p}",
            "SELECT result FROM recall_idempotency_receipts WHERE tenant_id = {p}",
        ]
        if self.name == "lite":
            present = {name for (name,) in self.store._metadata_values("SELECT name FROM sqlite_master WHERE type = 'table'")}
            return [
                " ".join(str(value) for value in row)
                for sql in tables
                if sql.split(" FROM ")[1].split()[0] in present  # a file makes its receipt table on first use
                for row in self.store._metadata_values(sql.format(p="?"), (self.tenant,))
            ]
        import psycopg

        tables.append("SELECT event_id, event FROM recall_fact_materialization_outbox WHERE tenant_id = {p}")
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (self.tenant,))
            return [
                " ".join(json.dumps(v) if isinstance(v, (dict, list)) else str(v) for v in row)
                for sql in tables
                for row in conn.execute(sql.format(p="%s"), (self.tenant,)).fetchall()
            ]

    def current_fact_ids(self) -> set[str]:
        """Every id the tenant's materialized current-facts tables hold (`recall.fact_current`)."""
        sql = [
            "SELECT event_id, fact_id FROM recall_fact_current_events WHERE tenant_id = {p}",
            "SELECT event_id, fact_id FROM recall_fact_current WHERE tenant_id = {p}",
        ]
        if self.name == "lite":
            rows = [row for q in sql for row in self.store._metadata_values(q.format(p="?"), (self.tenant,))]
        else:
            import psycopg

            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (self.tenant,))
                rows = [row for q in sql for row in conn.execute(q.format(p="%s"), (self.tenant,)).fetchall()]
        return {str(value) for row in rows for value in row if value is not None}

    def file_bytes(self) -> bytes:
        if self.name != "lite":
            return b""
        path = Path(self.store.path)
        wal = path.with_name(path.name + "-wal")
        return path.read_bytes() + (wal.read_bytes() if wal.exists() else b"")


@pytest.fixture(params=["lite", pytest.param("pg", marks=requires_db)])
def backend(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Backend]:
    tenant = f"redact-{uuid4().hex}"
    if request.param == "lite":
        lite = LiteStore(tmp_path / "memory.db", dim=DIM, tenant=tenant)
        yield Backend("lite", lite, tenant, LiteEvidenceCardStore(lite))
        lite.close()
        return
    make_store: Callable[[int], PgVectorStore] = request.getfixturevalue("make_store")
    table = make_store(DIM).table
    pg = PgVectorStore(TEST_DSN, dim=DIM, table=table, tenant=tenant)
    yield Backend("pg", pg, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))
    pg.close()


def _holds(value: str, text: str | bytes) -> bool:
    """Whether `text` holds `value` as a value: not inside a longer run of letters and digits.

    A bare substring test also matches the random hex ids a redaction mints, so it failed about
    once in a few hundred runs on an id that happened to contain the four digits of a code (CI
    `floor`, 2026-10-27: `card_c8dda6b905cada350079878f38d45126`). A stored value is bounded by
    quotes, spaces or punctuation, so this keeps every real leak and drops only that collision.
    Red proof for the checks that use it, 2026-10-27 on the remote test host: with
    `FactErasure.redact` (recall/fact_retraction.py) erasing nothing, T1, T6 and T10 fail on their
    value assertions (lite; the PostgreSQL params ran in CI).
    """
    pattern = rf"(?<![0-9A-Za-z]){re.escape(value)}(?![0-9A-Za-z])"
    if isinstance(text, bytes):
        return re.search(pattern.encode(), text) is not None
    return re.search(pattern, text) is not None


def _view(event: Any, forgotten: str) -> tuple[Any, ...]:
    """A listed fact as `recall_current_facts` shows it, with the forgotten memo's card ids out."""
    return (
        event.event_id, event.fact_id, event.fact.to_payload() if event.fact else None,
        event.created_at, len(event.evidence_cards),
        [card.card_id for card in event.evidence_cards if card.source != forgotten],
    )


def _ids(backend: Backend) -> set[str]:
    """Every id the tenant's fact tables still hold, wherever it sits."""
    found: set[str] = set()
    for text in backend.rows():
        for mark in '",[]{}:':
            text = text.replace(mark, " ")
        for token in text.split():
            if token.startswith(("fact_", "card_", "evt_")):
                found.add(token)
    return found


def test_t1_values_are_gone_after_forget(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_t1_values_are_gone_after_forget[lite|pg].

    Red against the base commit `cd93af5fc` (PR 946, before `recall.fact_redaction`), both
    params: fails on "4512 is still in the fact tables" (the asserted payload, its card's
    structured_facts, the retraction's card copy, the receipt). Targets `forget_memory`
    (recall_mcp/lifecycle.py) calling `FactErasure.redact`.
    """
    backend.remember("a.md", "door_code: 4512")
    assert backend.apply(DOOR, "a.md", "r1") == "APPLIED"
    assert backend.apply(REFUSED, "a.md", "r2") == DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION
    applied = next(e for e in backend.ledger().events if e.event_type == "asserted")
    backend.store.record_operation_receipt(
        "apply-key", json.dumps({"fact_id": applied.fact_id, "fact": DOOR.to_payload()}),
        operation="recall_apply_fact",
    )
    if backend.name == "pg":
        PostgresMaterializationOutbox(TEST_DSN, tenant_id=backend.tenant).enqueue(applied)
    before = " ".join(backend.rows())
    assert _holds("4512", before) and _holds("7777", before), "the scenario must put both values in the tables"

    result = forget_memory(backend.store, ["a.md"])

    after = backend.rows()
    for value in ("4512", "7777"):
        holders = [text for text in after if _holds(value, text)]
        assert not holders, f"{value} is still in the fact tables after forget: {holders[:2]} ({result.message})"
        assert not _holds(value, backend.file_bytes()), f"{value} is still in the lite file's bytes"


@pytest.mark.parametrize("backend", ["lite"], indirect=True)
def test_lite_forget_distinguishes_erased_from_never_known(backend: Backend) -> None:
    """Keep only an erasure mark. See `red_proofs.toml#forget-lite-delete-does-not-mark-forgotten`."""
    remembered, erased, unknown = "/notes/kept.md", "/notes/erased.md", "/notes/never-indexed.md"
    sources = [remembered, erased, unknown]
    removed_fact = _fact("project_decision", "discarded-project-value")
    old_evidence = "Private evidence for the discarded project decision."
    backend.remember("kept.md", "Current city is Turin.")
    backend.remember("erased.md", old_evidence)
    assert backend.apply(CITY, "kept.md", "kept") == "APPLIED"
    assert backend.apply(removed_fact, "erased.md", "erased") == "APPLIED"
    assert backend.store.sources_present(sources) == {remembered, erased}
    assert backend.store.forgotten_sources(sources) == set()
    before, evidence = current_fact_listing(backend.ledger(), backend.tenant, NOW, None)
    erased_fact = next(event for event in before if event.fact == removed_fact)
    (erased_card,) = evidence[erased_fact.fact_id]
    assert backend.cards.resolve(erased_card.card_id) == erased_card
    assert backend.store.scored_chunk_by_id(erased_card.chunk_id, 1.0).chunk.text == old_evidence

    receipt = forget_memory(backend.store, [erased, unknown])

    assert receipt.sources_removed == [erased]
    assert receipt.sources_not_found == [unknown]
    assert receipt.facts_redacted == 1
    assert backend.store.sources_present(sources) == {remembered}
    assert backend.store.forgotten_sources(sources) == {erased}
    assert backend.store._metadata_values(
        "SELECT source_uri, payload FROM audit_events WHERE event_type = 'memo_forgotten'"
    ) == [(erased, "{}")]
    after, evidence = current_fact_listing(backend.ledger(), backend.tenant, NOW, None)
    assert [event.fact for event in after] == [CITY]
    assert {card.source for cards in evidence.values() for card in cards} == {"kept.md"}
    assert backend.cards.resolve(erased_card.card_id) is None
    assert backend.store.scored_chunk_by_id(erased_card.chunk_id, 1.0) is None
    retained = "\n".join(backend.rows())
    assert removed_fact.object not in retained
    assert erased_card.card_id not in retained
    assert old_evidence not in retained


def test_t2_low_entropy_values_are_not_recoverable_from_ids(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_t2_low_entropy_values_are_not_recoverable_from_ids[lite|pg].

    Red against the base commit `cd93af5fc`, both params: fails on "recovered 4512 from the ids
    left after forget" (the retained `fact_id`). Also red, mutation of `plan_redaction`
    (recall/fact_redaction.py) keeping each old fact and card id as its new one
    (`fact_map = {value: value ...}`, `card_map = {card_id: card_id ...}`): the same failure.
    """
    backend.remember("a.md", "door_code: 4512")
    assert backend.apply(DOOR, "a.md", "r1") == "APPLIED"

    def recovered() -> list[str]:
        ids = _ids(backend)
        hits = []
        for code in (f"{n:04d}" for n in range(10_000)):
            guess = _fact("door_code", code)
            card = evidence_card(guess, tenant=backend.tenant, generation=GEN, chunk="chunk-a.md", source="a.md")
            candidates = {
                fact_identity(guess), card.card_id, assertion_event_id(backend.tenant, guess, "r1"),
            }
            if candidates & ids:
                hits.append(code)
        return hits

    assert recovered() == ["4512"], "the enumeration must work while the value is held"
    forget_memory(backend.store, ["a.md"])
    hits = recovered()
    assert hits == [], f"recovered {hits} from the ids left after forget"


def test_t3_projections_are_unchanged_for_what_survives(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_t3_projections_are_unchanged_for_what_survives[lite|pg].

    Red, mutation of `plan_redaction` (recall/fact_redaction.py) leaving the card copies of
    `retracted` events as they were (`cards = new_cards(...) if row.event_type != "retracted"
    else list(row.evidence_cards)`), so the assertion's card ids are replaced and its
    retraction's are not: fails on "a forgotten fact is listed again: door_code", the DOOR fact
    whose value the removed memo c.md still holds (retracted, not erased).
    """
    for name in ("a.md", "s.md", "k.md", "c.md"):
        backend.remember(name)
    assert backend.apply(CITY, "k.md", "r-city") == "APPLIED"
    assert backend.apply(PET, "a.md", "r-pet-a") == "APPLIED"
    assert backend.apply(PET, "s.md", "r-pet-s") == "DUPLICATE"
    assert backend.apply(DOOR, "a.md", "r-door-a") == "APPLIED"
    assert backend.apply(DOOR, "c.md", "r-door-c") == "DUPLICATE"
    assert backend.apply(PLATE, "a.md", "r-plate") == "APPLIED"
    # c.md leaves without a forget (a state, as gc or a deleted file): its records keep DOOR's value.
    backend.store.delete_sources(["/notes/c.md"])
    before = {e.fact.predicate: _view(e, "a.md") for e in backend.ledger().current(tenant_id=backend.tenant, now=NOW)}
    assert set(before) == {"city", "pet", "door_code", "plate"}

    result = forget_memory(backend.store, ["a.md"])

    after = {e.fact.predicate: _view(e, "a.md") for e in backend.ledger().current(tenant_id=backend.tenant, now=NOW)}
    for predicate in ("door_code", "plate"):
        assert predicate not in after, f"a forgotten fact is listed again: {predicate} ({result.message})"
    assert after == {k: before[k] for k in ("city", "pet")}, "a surviving fact is listed differently"
    text = " ".join(backend.rows())
    assert not _holds("AB123", text), "the value only the forgotten memo supplied must be erased"
    assert _holds("4512", text), "the value a memo this forget did not name still holds stays"
    assert result.facts_redacted == 1


def test_t4_a_shared_fact_survives(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_t4_a_shared_fact_survives[lite|pg].

    Red, mutation of `plan_redaction` (recall/fact_redaction.py) erasing a value when ANY of its
    cards is erased (`all(...)` replaced by `any(...)` in the fact rule): fails on "the fact a
    surviving memo states is no longer listed".
    """
    backend.remember("a.md")
    backend.remember("s.md")
    assert backend.apply(PET, "a.md", "r1") == "APPLIED"
    assert backend.apply(PET, "s.md", "r2") == "DUPLICATE"

    result = forget_memory(backend.store, ["a.md"])

    listed = [e.fact for e in backend.ledger().current(tenant_id=backend.tenant, now=NOW)]
    assert listed == [PET], f"the fact a surviving memo states is no longer listed: {listed} ({result.message})"
    events = backend.ledger().events
    assert not [e for e in events if e.event_type == "retracted"], "the shared fact was retracted"
    assert all(e.fact == PET for e in events if e.event_type == "asserted"), "the shared fact was erased"
    assert (result.facts_retracted, result.facts_redacted) == (0, 0)


def test_a_listing_without_a_store_cites_no_forgotten_memo(backend: Backend) -> None:
    """Two memos state a fact and one is forgotten; `recall provenance current` reads the ledger alone.

    Red proof: red_proofs.toml#fact-listing-without-a-store-cites-a-forgotten-memo
    """
    backend.remember("a.md")
    backend.remember("s.md")
    assert backend.apply(PET, "a.md", "r1") == "APPLIED"
    assert backend.apply(PET, "s.md", "r2") == "DUPLICATE"
    forget_memory(backend.store, ["a.md"])

    events, evidence = current_fact_listing(backend.ledger(), backend.tenant, NOW, None)

    assert [event.fact for event in events] == [PET]
    assert [[card.source for card in cards] for cards in evidence.values()] == [["s.md"]]


def test_a_listing_without_a_store_leaves_out_a_fact_whose_memos_are_all_forgotten(backend: Backend) -> None:
    """The second memo is withdrawn and its redaction has not run, so the ledger still holds the value.

    Red proof: red_proofs.toml#fact-listing-without-a-store-keeps-a-forgotten-fact
    """
    backend.remember("a.md")
    backend.remember("s.md")
    backend.apply(PET, "a.md", "r1")
    backend.apply(PET, "s.md", "r2")
    forget_memory(backend.store, ["a.md"])
    withdrawn = backend.ledger().withdraw_forgotten(
        tenant_id=backend.tenant, touched=lambda card: card.source == "s.md", gone=lambda _card: True
    )
    assert len(withdrawn) == 1
    assert PET in [event.fact for event in backend.ledger().events if event.event_type == "asserted"]

    events, evidence = current_fact_listing(backend.ledger(), backend.tenant, NOW, None)

    assert events == ()
    assert not any(evidence.values())


_MARKER_ID = "red_" + "0" * 32


def _refuses(run: Callable[[str], Any], statement: str, errors: tuple[type[BaseException], ...]) -> bool:
    """Whether the database refused `statement`. Only a database error counts: `run` raises an
    AssertionError when the statement matched no row, which would otherwise read as a refusal."""
    try:
        run(statement)
    except errors:
        return True
    return False


def test_t5_the_triggers_still_refuse(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_t5_the_triggers_still_refuse[lite|pg].

    Red, mutation dropping the writer check from the ledger's redaction rule: lite, `AND NEW.writer
    IS OLD.writer` removed from `SQLITE_FACT_LEDGER_DDL` (recall/fact_ledger.py); pg, `AND
    NEW.writer = OLD.writer` removed from `recall_fact_ledger_append_only` in
    0029_fact_value_redaction.sql (checksum recomputed). Fails on "under the redaction flag, the
    ledger admitted: UPDATE ... SET writer".
    """
    backend.remember("a.md")
    assert backend.apply(DOOR, "a.md", "r1") == "APPLIED"
    forget_memory(backend.store, ["a.md"])  # leaves a recall_fact_redactions row
    t = backend.tenant
    plain = [
        f"UPDATE recall_fact_ledger_events SET writer = 'x' WHERE tenant_id = '{t}'",
        f"DELETE FROM recall_fact_ledger_events WHERE tenant_id = '{t}'",
        f"UPDATE recall_evidence_cards SET chunk_id = 'x' WHERE tenant_id = '{t}'",
        f"DELETE FROM recall_evidence_cards WHERE tenant_id = '{t}'",
        f"UPDATE recall_fact_redactions SET writer = 'x' WHERE tenant_id = '{t}'",
        f"DELETE FROM recall_fact_redactions WHERE tenant_id = '{t}'",
    ]
    flagged = [
        f"UPDATE recall_fact_ledger_events SET writer = 'x' WHERE tenant_id = '{t}'",
        f"UPDATE recall_fact_ledger_events SET created_at = created_at || 'x' WHERE tenant_id = '{t}'"
        if backend.name == "lite" else
        f"UPDATE recall_fact_ledger_events SET created_at = created_at + interval '1 second' WHERE tenant_id = '{t}'",
        f"UPDATE recall_evidence_cards SET source_digest = 'x' WHERE tenant_id = '{t}'",
    ]
    errors: tuple[type[BaseException], ...]
    if backend.name == "lite":
        conn = backend.store._conn
        errors = (sqlite3.DatabaseError,)

        def run(statement: str, flag: bool) -> Any:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if flag:
                    conn.execute("INSERT INTO recall_redaction_session VALUES (?)", (_MARKER_ID,))
                cursor = conn.execute(statement)
                if cursor.rowcount < 1:
                    raise AssertionError(f"matched no row, so nothing was tested: {statement}")
            finally:
                conn.execute("ROLLBACK")
    else:
        import psycopg

        errors = (psycopg.Error,)

        def run(statement: str, flag: bool) -> Any:
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (t,))
                with conn.transaction(force_rollback=True):
                    if flag:
                        conn.execute("SELECT set_config('recall.redaction', %s, true)", (_MARKER_ID,))
                    cursor = conn.execute(statement)  # type: ignore[call-overload]
                    if cursor.rowcount < 1:
                        raise AssertionError(f"matched no row, so nothing was tested: {statement}")

        plain += [
            f"UPDATE recall_fact_materialization_outbox SET event_id = 'evt_{'1' * 32}' WHERE tenant_id = '{t}'",
            f"DELETE FROM recall_fact_materialization_outbox WHERE tenant_id = '{t}'",
        ]
        applied = next(e for e in backend.ledger().events if e.event_type == "asserted")
        PostgresMaterializationOutbox(TEST_DSN, tenant_id=t).enqueue(applied)

    admitted = [s for s in plain if not _refuses(lambda s: run(s, False), s, errors)]
    assert not admitted, f"without the redaction flag, the tables admitted: {admitted}"
    admitted = [s for s in flagged if not _refuses(lambda s: run(s, True), s, errors)]
    assert not admitted, f"under the redaction flag, the ledger admitted: {admitted}"
    # The positive control: the flag does admit the rewrite a redaction makes.
    run(
        f"UPDATE recall_fact_ledger_events SET request_id = request_id || 'x' WHERE tenant_id = '{t}'",
        True,
    )


def test_t6_idempotent_and_recoverable(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Node tests/test_fact_redaction.py::test_t6_idempotent_and_recoverable[lite|pg].

    Red, mutation of `prepare_fact_erasure` (recall/fact_retraction.py) erasing only memos this
    call deleted (the redaction predicate tests `{n for n, v in resolved.items() if set(v) &
    gone_sources}` instead of `touched_names`): the re-run after the injected failure deletes
    nothing, so it erases nothing; fails on "the re-run did not complete the erasure".
    """
    from recall import fact_redaction

    backend.remember("a.md")
    backend.remember("b.md")
    assert backend.apply(PLATE, "a.md", "r1") == "APPLIED"
    assert backend.apply(DOOR, "b.md", "r2") == "APPLIED"

    first = forget_memory(backend.store, ["a.md"])
    assert first.facts_redacted == 1
    snapshot = sorted(backend.rows())
    again = forget_memory(backend.store, ["a.md"])
    assert again.facts_redacted == 0, again.message
    assert sorted(backend.rows()) == snapshot, "a second forget of the same name rewrote rows"

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("injected redaction failure")

    with monkeypatch.context() as patch:
        patch.setattr(fact_redaction, "plan_redaction", boom)
        failed = forget_memory(backend.store, ["b.md"])
    assert (failed.facts_retracted, failed.facts_redacted) == (1, -1), failed.message
    assert "WARNING" in failed.message and "re-run this forget" in failed.message
    assert _holds("4512", " ".join(backend.rows())), "a failed erasure must leave the value, not half of it"

    rerun = forget_memory(backend.store, ["b.md"])
    assert rerun.facts_redacted == 1, f"the re-run did not complete the erasure: {rerun.message}"
    assert not _holds("4512", " ".join(backend.rows()))


def _scenario(backend: Backend) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for name in ("a.md", "s.md"):
        backend.remember(name)
    out.append(("apply", [
        backend.apply(PET, "a.md", "r1"), backend.apply(PET, "s.md", "r2"), backend.apply(PLATE, "a.md", "r3"),
        backend.apply(_fact("colour", "blue"), "s.md", "r4"),
    ]))
    applied = [e for e in backend.ledger().events if e.event_type == "asserted"]
    backend.store.record_operation_receipt(
        "k1", json.dumps({"fact_id": applied[0].fact_id}), operation="recall_apply_fact"
    )
    backend.store.record_operation_receipt("k2", json.dumps({"note": "unrelated"}), operation="recall_apply_fact")
    first = forget_memory(backend.store, ["a.md"])
    out.append(("forget a", (first.facts_retracted, first.facts_redacted)))
    second = forget_memory(backend.store, ["s.md"])
    out.append(("forget s", (second.facts_retracted, second.facts_redacted)))
    out.append(("events", sorted(
        (e.event_id, e.event_type, e.fact_id, e.redaction_id, e.fact.to_payload() if e.fact else None,
         [c.to_payload() for c in e.evidence_cards], list(e.supersedes_fact_ids), e.request_id,
         e.writer, e.decision_code)
        for e in backend.ledger().events
    )))
    out.append(("receipts", sorted(text for text in backend.rows() if text.startswith("{"))))
    return out


@requires_db
def test_t7_postgres_and_lite_redact_the_same(tmp_path: Path, make_store: Callable[[int], PgVectorStore], monkeypatch: pytest.MonkeyPatch) -> None:
    """Node tests/test_fact_redaction.py::test_t7_postgres_and_lite_redact_the_same.

    Red, mutation of `LiteFactRedactor.redact` (recall/fact_redaction.py) deleting receipts only
    for a tenant erase (`if everything:` without its `else` branch): fails on step "receipts".
    """
    from recall import fact_redaction

    tenant = f"redact-parity-{uuid4().hex}"
    # The same id sequence on both backends, unique to this test: event and card ids are global
    # primary keys, so two tests counting from zero would collide in one database.
    prefix = uuid4().hex[:16]
    results = []
    for name in ("pg", "lite"):
        counter = itertools.count()
        monkeypatch.setattr(fact_redaction, "_token", lambda c=counter: f"{prefix}{next(c):016x}")
        if name == "pg":
            pg = PgVectorStore(TEST_DSN, dim=DIM, table=make_store(DIM).table, tenant=tenant)
            try:
                results.append(_scenario(Backend("pg", pg, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))))
            finally:
                pg.close()
        else:
            lite = LiteStore(tmp_path / "parity.db", dim=DIM, tenant=tenant)
            try:
                results.append(_scenario(Backend("lite", lite, tenant, LiteEvidenceCardStore(lite))))
            finally:
                lite.close()
    expected, actual = results
    for (label, want), (_, got) in zip(expected, actual, strict=True):
        assert got == want, f"step {label}: postgres {want!r} != lite {got!r}"
    steps = dict(expected)
    assert steps["forget a"] == (1, 1) and steps["forget s"] == (2, 2), steps
    assert steps["receipts"] == ['{"note": "unrelated"}'], steps["receipts"]



@requires_db
def test_t8_a_role_granted_update_cannot_raise_the_flag_itself(make_store: Callable[[int], PgVectorStore]) -> None:
    """Node tests/test_fact_redaction.py::test_t8_a_role_granted_update_cannot_raise_the_flag_itself.

    The outbox grants UPDATE (its delivery columns) to the controller role, and to the serving role
    without `--strict`, and `recall.redaction` is a setting any session can set. Found by an
    automated security review of this change: such a role could set it and rewrite an event
    snapshot. The triggers now honour it only for the table's owner, which `current_user` is only
    inside `recall_redact_fact_values`.

    The rewrite is one the owner may make, to what the ledger holds, so only the owner check refuses it.

    Red, mutation of 0042_outbox_snapshot_follows_ledger.sql dropping the owner check of the outbox trigger
    (`WHEN current_user = ...` made `WHEN true OR current_user = ...`, checksum recomputed): fails
    on "a role granted UPDATE rewrote an outbox snapshot under its own redaction flag".
    """
    import psycopg

    tenant = f"redact-role-{uuid4().hex}"
    store = PgVectorStore(TEST_DSN, dim=DIM, table=make_store(DIM).table, tenant=tenant)
    try:
        backend = Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))
        backend.remember("a.md")
        assert backend.apply(DOOR, "a.md", "r1") == "APPLIED"
        applied = next(e for e in backend.ledger().events if e.event_type == "asserted")
        PostgresMaterializationOutbox(TEST_DSN, tenant_id=tenant).enqueue(
            replace(applied, supersedes_fact_ids=("fact_elsewhere",))
        )
    finally:
        store.close()
    role = f"recall_redact_probe_{uuid4().hex[:12]}"
    refused = None
    with psycopg.connect(TEST_DSN, autocommit=True) as conn, conn.transaction(force_rollback=True):
        conn.execute(f'CREATE ROLE "{role}" NOLOGIN')
        conn.execute(f'GRANT SELECT, UPDATE ON recall_fact_materialization_outbox TO "{role}"')
        conn.execute(f'GRANT SELECT ON recall_fact_ledger_events TO "{role}"')
        conn.execute(f'SET LOCAL ROLE "{role}"')
        conn.execute("SELECT set_config('recall.tenant_id', %s, true)", (tenant,))
        conn.execute("SELECT set_config('recall.redaction', %s, true)", (_MARKER_ID,))
        visible = conn.execute(
            "SELECT count(*) FROM recall_fact_materialization_outbox WHERE tenant_id = %s", (tenant,)
        ).fetchone()
        assert visible == (1,), f"the probe role must see the row it tries to rewrite: {visible}"
        try:
            with conn.transaction():
                conn.execute(
                    "UPDATE recall_fact_materialization_outbox "
                    "SET event = jsonb_set(event, '{supersedes_fact_ids}', '[]') WHERE tenant_id = %s",
                    (tenant,),
                )
        except psycopg.Error as exc:
            refused = str(exc)
    assert refused and "immutable" in refused, (
        "a role granted UPDATE rewrote an outbox snapshot under its own redaction flag"
    )


@requires_db
def test_t9_the_function_and_the_outbox_refuse_a_rewrite_that_is_not_a_redaction(
    make_store: Callable[[int], PgVectorStore],
) -> None:
    """Node tests/test_fact_redaction.py::test_t9_the_function_and_the_outbox_refuse_a_rewrite_that_is_not_a_redaction.

    `recall_redact_fact_values` runs as the owner, so it must not take the controller's plan on
    trust (found by an automated security review of this change): it refuses a plan that renames
    an event whose value it does not erase, and the outbox trigger refuses a snapshot whose fact
    changes into anything but the redaction marker.

    Red, two mutations (checksum recomputed), one per refusal: in 0029_fact_value_redaction.sql the
    function's `RAISE EXCEPTION 'fact redaction renames event %, ...'` made a `RAISE NOTICE`,
    failing on "the function applied a plan that renames an event it does not erase"; and in
    0042_outbox_snapshot_follows_ledger.sql the outbox trigger's `NEW.event = OLD.event || ...` made
    `NEW.event IS DISTINCT FROM ...`, failing on "the outbox took a snapshot whose fact was rewritten to another value".
    """
    import psycopg
    from psycopg.types.json import Jsonb

    tenant = f"redact-forge-{uuid4().hex}"
    store = PgVectorStore(TEST_DSN, dim=DIM, table=make_store(DIM).table, tenant=tenant)
    try:
        backend = Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))
        backend.remember("a.md")
        assert backend.apply(DOOR, "a.md", "r1") == "APPLIED"
        applied = next(e for e in backend.ledger().events if e.event_type == "asserted")
        PostgresMaterializationOutbox(TEST_DSN, tenant_id=tenant).enqueue(applied)
    finally:
        store.close()
    forged = {
        "event_id": applied.event_id, "new_event_id": "evt_" + "2" * 32, "request_id": applied.request_id,
        "fact_id": applied.fact_id, "fact": DOOR.to_payload(),
        "evidence_cards": [card.to_payload() for card in applied.evidence_cards], "supersedes_fact_ids": [],
    }
    function_refused = outbox_refused = None
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        try:
            with conn.transaction(force_rollback=True):
                conn.execute(
                    "SELECT recall_redact_fact_values(%s::text, %s::text, 'forget', 'probe', 0, "
                    "%s::jsonb, '[]'::jsonb, '[]'::jsonb, false)",
                    (tenant, _MARKER_ID, Jsonb([forged])),
                )
        except psycopg.Error as exc:
            function_refused = str(exc)
        try:
            with conn.transaction(force_rollback=True):
                conn.execute("SELECT set_config('recall.redaction', %s, true)", (_MARKER_ID,))
                changed = conn.execute(
                    "UPDATE recall_fact_materialization_outbox "
                    "SET event = jsonb_set(event, '{fact,object}', '\"9999\"') WHERE tenant_id = %s",
                    (tenant,),
                ).rowcount
                assert changed == 1, "the forged snapshot update matched no row, so nothing was tested"
        except psycopg.Error as exc:
            outbox_refused = str(exc)
    assert function_refused and "does not erase" in function_refused, (
        "the function applied a plan that renames an event it does not erase"
    )
    assert outbox_refused and "immutable" in outbox_refused, (
        "the outbox took a snapshot whose fact was rewritten to another value"
    )


OLD_DOOR = _fact("door_code", "1111")


def test_t10_a_withdrawal_follows_the_assertion_it_names(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_t10_a_withdrawal_follows_the_assertion_it_names[lite|pg].

    Red proof 2026-10-24 on the remote test host, each mutation alone, then restored and green.
    Red, mutation of `plan_redaction` (recall/fact_redaction.py) renaming only retractions
    (`_NAMING_PREFIXES` without its "withdrawn" entry): on lite fails on "the withdrawal names an
    assertion the ledger no longer holds" (and the old successor hides 1111 again); on PostgreSQL
    migration 0029's function refuses the plan, failing on "the withdraw did not erase the value".
    Red, mutation of `recall_redact_fact_values` (migration 0029) without its `withdrawn` branch,
    checksum updated: PostgreSQL fails on "the withdraw did not erase the value".
    """
    backend.remember("old.md")
    backend.remember("a.md", "door_code: 4512")
    assert backend.apply(OLD_DOOR, "old.md", "r-old") == "APPLIED"
    assert backend.apply(DOOR, "a.md", "r-new", links=("old.md",)) == "APPLIED"
    ledger = backend.ledger()
    assert [e.fact.object for e in ledger.current(tenant_id=backend.tenant, now=NOW)] == ["4512"]

    result = withdraw_memory(backend.store, ["a.md"])

    assert (result.facts_withdrawn, result.facts_redacted) == (1, 1), (
        f"the withdraw did not erase the value: {result.message}"
    )
    events = backend.ledger().events
    named = withdrawn_event_ids(events)
    assert named and named <= {e.event_id for e in events}, (
        "the withdrawal names an assertion the ledger no longer holds"
    )
    listed = [e.fact.object for e in backend.ledger().current(tenant_id=backend.tenant, now=NOW) if e.fact]
    assert listed == ["1111"], f"withdrawing the erased successor did not give 1111 back: {listed}"
    ids = _ids(backend)
    hits = []
    for code in (f"{n:04d}" for n in range(10_000)):
        old_id = assertion_event_id(backend.tenant, _fact("door_code", code), "r-new")
        withdrawal = decision_event_id(backend.tenant, WITHDRAWAL_REQUEST_PREFIX + old_id, "withdrawn")
        if {old_id, withdrawal} & ids:
            hits.append(code)
    assert hits == [], f"recovered {hits} from the ids left after the withdraw"
    assert not _holds("4512", " ".join(backend.rows()))


def test_t11_the_current_facts_tables_are_rebuilt(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_t11_the_current_facts_tables_are_rebuilt[lite|pg].

    Red proof 2026-10-24 on the remote test host, then restored and green.
    Red, mutation removing the rebuild from both redactors (`_rebuild_pg_current_facts(...)` in
    `PostgresFactRedactor.redact`, `rebuild_tables(...)` in `LiteFactRedactor.redact`,
    recall/fact_redaction.py): fails on "the current-facts tables still name ids the redaction
    replaced", both params.
    """
    backend.remember("a.md")
    backend.remember("k.md")
    assert backend.apply(DOOR, "a.md", "r-door") == "APPLIED"
    assert backend.apply(CITY, "k.md", "r-city") == "APPLIED"
    door = next(e for e in backend.ledger().events if e.event_type == "asserted" and e.fact == DOOR)
    replaced = {door.event_id, str(door.fact_id)}
    assert replaced <= backend.current_fact_ids(), "the tables must file the fact before the forget"

    result = forget_memory(backend.store, ["a.md"])

    assert result.facts_redacted == 1, result.message
    left = replaced & backend.current_fact_ids()
    assert not left, f"the current-facts tables still name ids the redaction replaced: {sorted(left)}"
    ledger = backend.ledger()
    listed = [e.fact.object for e in ledger.current(tenant_id=backend.tenant, now=NOW) if e.fact]
    assert listed == ["Turin"]
    assert ledger.last_read == "table", "the read after the redaction was not answered by the tables"


@pytest.mark.parametrize("backend", ["pg"], indirect=True)
@requires_db
def test_repeat_postgres_tenant_erase_preserves_only_a_fresh_projection(backend: Backend) -> None:
    """An empty erase repairs a stale projection and leaves a verified one in place
    (`red_proofs.toml#fact-ledger-repeat-tenant-erase-rebuilds-fresh-projection`,
    `red_proofs.toml#fact-ledger-repeat-tenant-erase-reuses-stale-projection`)."""
    import psycopg

    backend.remember("museum.md")
    assert backend.apply(CITY, "museum.md", "museum") == "APPLIED"
    redactor = _redactor(backend)
    assert redactor.redact(everything=True, reason="tenant_erase").facts_redacted == 1

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (backend.tenant,))
        filed_sql = (
            "SELECT event_id, fact_id, xmin::text FROM recall_fact_current_events "
            "WHERE tenant_id = %s ORDER BY event_id"
        )
        tenant = (backend.tenant,)
        original = conn.execute(filed_sql, tenant).fetchall()
        assert original, "the first erase must file the ledger markers"
        changed = conn.execute(
            "UPDATE recall_fact_current_events SET fact_id = %s "
            "WHERE tenant_id = %s AND event_id = %s",
            ("stale-projection-fixture", backend.tenant, original[0][0]),
        )
        assert changed.rowcount == 1

        repair = redactor.redact(everything=True, reason="tenant_erase")
        assert (repair.events_rewritten, repair.cards_redacted) == (0, 0)
        repaired = conn.execute(filed_sql, tenant).fetchall()
        assert [row[:2] for row in repaired] == [row[:2] for row in original], (
            "an empty erase did not repair the stale projection"
        )

        assert backend.store.record_operation_receipt("repeat-erase", "{}", operation="recall_index")
        repeat = redactor.redact(everything=True, reason="tenant_erase")
        assert (repeat.events_rewritten, repeat.cards_redacted, repeat.receipts_deleted) == (0, 0, 1)
        assert backend.store.get_operation_receipt("repeat-erase", operation="recall_index") is None
        assert conn.execute(filed_sql, tenant).fetchall() == repaired, (
            "an empty repeat rewrote a projection that already matched its ledger"
        )


ROME = _fact("office", "Rome")
#: A successor that holds only in a later window: it hides ROME there and nowhere else.
PARIS = AtomicFact(
    namespace="memory", subject="user", predicate="office", object="Paris",
    valid_from=NOW + timedelta(days=90), valid_until=NOW + timedelta(days=180),
)
INSIDE_PARIS = NOW + timedelta(days=120)


def _event(
    event_id: str, fact: AtomicFact, *, kind: str = "asserted", code: str = "APPLIED",
    supersedes: tuple[AtomicFact, ...] = (),
) -> FactEvent:
    return FactEvent(
        event_id=event_id, event_type=kind, tenant_id="t", generation_id=GEN, fact=fact,
        fact_id=fact_identity(fact), evidence_cards=(),
        supersedes_fact_ids=tuple(fact_identity(old) for old in supersedes), request_id="r-" + event_id,
        writer="w", decision_code=code, policy_version="p", controller_version=1, created_at=NOW,
    )


def _office_at(backend: Backend, instant: datetime) -> list[Any]:
    return [e.fact.object for e in backend.ledger().current(tenant_id=backend.tenant, now=instant) if e.fact]


def _bounded_successor(backend: Backend) -> None:
    backend.remember("old.md")
    backend.remember("s.md")
    assert backend.apply(ROME, "old.md", "r-rome") == "APPLIED"
    assert backend.apply(PARIS, "s.md", "r-paris", links=("old.md",)) == "APPLIED"
    assert _office_at(backend, NOW) == ["Rome"] and _office_at(backend, INSIDE_PARIS) == ["Paris"]


def test_t14_an_erased_successor_hides_its_predecessor_only_inside_its_window(backend: Backend) -> None:
    """Forgetting a bounded successor changes nothing about what is current at any instant
    (`red_proofs.toml#fact-redaction-marker-drops-the-window`)."""
    _bounded_successor(backend)

    result = forget_memory(backend.store, ["s.md"])

    assert result.facts_redacted == 1, result.message
    assert _office_at(backend, NOW) == ["Rome"], "the erased successor hides Rome outside its window"
    assert _office_at(backend, INSIDE_PARIS) == [], "inside the erased successor's window Rome is listed again"


def _stored_facts(backend: Backend) -> list[tuple[str, str, dict[str, Any]]]:
    """Every fact payload the tenant's ledger stores, as stored, after its event type and decision code."""
    sql = (
        "SELECT event_type, decision_code, fact FROM recall_fact_ledger_events "
        "WHERE tenant_id = {p} AND fact IS NOT NULL"
    )
    if backend.name == "lite":
        rows = backend.store._metadata_values(sql.format(p="?"), (backend.tenant,))
        return [(kind, code, json.loads(fact)) for kind, code, fact in rows]
    import psycopg

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (backend.tenant,))
        return list(conn.execute(sql.format(p="%s"), (backend.tenant,)).fetchall())


def _redactor(backend: Backend) -> Any:
    if backend.name == "lite":
        return LiteFactRedactor(backend.store)
    return PostgresFactRedactor(TEST_DSN, tenant_id=backend.tenant)


def _erase_tenant(backend: Backend) -> Any:
    """Erase the tenant. On PostgreSQL migration 0044 refuses an erase that leaves anything: a failure."""
    import psycopg

    try:
        return _redactor(backend).redact(everything=True, reason="tenant_erase")
    except psycopg.errors.RaiseException as exc:
        raise AssertionError(f"the tenant erase was refused: {exc}") from exc


def _windowed(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The redaction markers among `facts` that hold more than the bare marker's keys."""
    return [fact for fact in facts if fact.get("redacted") and sorted(fact) != ["fact_id", "redacted", "redaction_id"]]


def _markers(backend: Backend) -> list[dict[str, Any]]:
    return [fact for _kind, _code, fact in _stored_facts(backend) if fact.get("redacted")]


def _asserted_markers(backend: Backend) -> dict[str, dict[str, Any]]:
    """The stored redaction marker of each `asserted` event that has one, by its decision code."""
    markers = [
        (code, fact) for kind, code, fact in _stored_facts(backend) if kind == "asserted" and fact.get("redacted")
    ]
    assert len({code for code, _fact in markers}) == len(markers), f"two markers share a decision code: {markers}"
    return dict(markers)


@pytest.mark.parametrize(
    "arguments", [{"everything": True}, {"reason": "tenant_erase"}], ids=["everything-as-forget", "tenant-erase-of-some"]
)
def test_t33_a_redaction_whose_scope_and_reason_disagree_is_refused(backend: Backend, arguments: dict[str, Any]) -> None:
    """`everything` and the reason `tenant_erase` state one thing, so either without the other is
    refused on both stores and writes nothing.
    red_proofs.toml#fact-redaction-scope-unchecked-lite
    red_proofs.toml#fact-redaction-scope-unchecked-postgres"""
    backend.remember("a.md")
    assert backend.apply(DOOR, "a.md", "r1") == "APPLIED"
    before = backend.rows()

    try:
        outcome = str(_redactor(backend).redact(**arguments))
    except ValueError as error:
        outcome = str(error)

    assert outcome == "everything must be true exactly when reason is 'tenant_erase'"
    assert backend.rows() == before, "a refused redaction rewrote rows"


def test_t17_a_tenant_erase_keeps_no_window(backend: Backend) -> None:
    """A tenant erase leaves only the bare marker, so no value is left of a windowed fact either
    (`red_proofs.toml#fact-redaction-tenant-erase-keeps-the-window`)."""
    _bounded_successor(backend)

    report = _erase_tenant(backend)

    assert report.facts_redacted == 2
    facts = _markers(backend)
    assert len(facts) == 2, f"expected the markers of the two erased facts: {facts}"
    assert not _windowed(facts), f"a tenant erase left more than the bare marker: {_windowed(facts)}"


#: Two windowed facts that supersede nothing, the second refused because it contradicts the first.
DESK = AtomicFact(
    namespace="memory", subject="user", predicate="desk", object="D4",
    valid_from=NOW + timedelta(days=10), valid_until=NOW + timedelta(days=40),
)
OTHER_DESK = replace(DESK, object="D9", valid_from=NOW + timedelta(days=20))


def test_t19_a_forget_keeps_no_window_of_a_fact_that_supersedes_nothing(backend: Backend) -> None:
    """Only a successor's marker keeps the window, since only a successor hides anything (owner
    decision 2026-12-18); an applied or refused fact that supersedes nothing keeps the bare marker
    (`red_proofs.toml#fact-redaction-keeps-the-window-of-every-holder`)."""
    backend.remember("w.md")
    assert backend.apply(DESK, "w.md", "r-desk") == "APPLIED"
    assert backend.apply(OTHER_DESK, "w.md", "r-other") == DecisionCode.CONTRADICTION_WITHOUT_SUPERSESSION

    result = forget_memory(backend.store, ["w.md"])

    assert result.facts_redacted == 2, result.message
    facts = _markers(backend)
    assert len(facts) == 2, f"expected the markers of one application and one refusal: {facts}"
    assert not _windowed(facts), f"a forget kept the window of a fact that supersedes nothing: {_windowed(facts)}"


def test_t20_a_tenant_erase_strips_the_window_an_earlier_forget_kept(backend: Backend) -> None:
    """A tenant erase leaves no window anywhere, not even on the marker a forget wrote before it,
    and that marker keeps its fact id, so its events still pair
    (`red_proofs.toml#fact-redaction-tenant-erase-keeps-a-forgets-window`)."""
    _bounded_successor(backend)
    assert forget_memory(backend.store, ["s.md"]).facts_redacted == 1
    (marker,) = _windowed(_markers(backend))  # the scenario: the forget kept the successor's window

    report = _erase_tenant(backend)

    assert report.facts_redacted == 1, report
    facts = _markers(backend)
    assert not _windowed(facts), f"a tenant erase left a window on: {_windowed(facts)}"
    assert marker["fact_id"] in {fact["fact_id"] for fact in facts}, "the erase gave the forget's marker a new fact id"


def test_t21_a_withdrawn_successor_keeps_no_window(backend: Backend) -> None:
    """A withdrawn successor hides nothing in its own window (`recall.fact_projection`), so the
    marker of its erased value keeps none, and what is current stays as it was
    (`red_proofs.toml#fact-redaction-withdrawn-successor-keeps-the-window`)."""
    _bounded_successor(backend)

    result = withdraw_memory(backend.store, ["s.md"])

    assert (result.facts_withdrawn, result.facts_redacted) == (1, 1), result.message
    markers = _asserted_markers(backend)
    assert list(markers) == ["APPLIED"], f"expected the marker of the withdrawn successor alone: {markers}"
    assert not _windowed(list(markers.values())), f"the withdrawn successor's marker kept a window: {markers}"
    assert _office_at(backend, NOW) == ["Rome"] and _office_at(backend, INSIDE_PARIS) == ["Rome"]


def _successor_stated_twice(backend: Backend) -> None:
    """`a.md` holds the APPLIED successor, `b.md` a DUPLICATE of the same fact."""
    for name in ("old.md", "a.md", "b.md"):
        backend.remember(name)
    assert backend.apply(ROME, "old.md", "r-rome") == "APPLIED"
    assert backend.apply(PARIS, "a.md", "r-paris", links=("old.md",)) == "APPLIED"
    assert backend.apply(PARIS, "b.md", "r-paris-again", links=("old.md",)) == "DUPLICATE"


def test_t22_a_duplicate_standing_in_for_a_withdrawn_successor_keeps_the_window(backend: Backend) -> None:
    """A DUPLICATE counted in place of its withdrawn application is read as the successor, so its
    marker keeps the window and the withdrawn application's does not; Rome stays hidden inside the
    window alone (`red_proofs.toml#fact-redaction-stand-in-keeps-no-window`)."""
    _successor_stated_twice(backend)
    assert forget_memory(backend.store, ["b.md"]).facts_redacted == 0  # a.md still states Paris

    result = withdraw_memory(backend.store, ["a.md"])

    assert result.facts_redacted == 1, result.message
    markers = _asserted_markers(backend)
    assert sorted(markers) == ["APPLIED", "DUPLICATE"], markers
    assert _windowed([markers["DUPLICATE"]]), f"the stand-in's marker lost the window it is read with: {markers}"
    assert not _windowed([markers["APPLIED"]]), f"the withdrawn application's marker kept a window: {markers}"
    assert _office_at(backend, NOW) == ["Rome"] and _office_at(backend, INSIDE_PARIS) == []


def test_t24_a_duplicate_forgotten_with_its_successor_stands_in_with_its_window(backend: Backend) -> None:
    """Forgetting a successor and its DUPLICATE together, then withdrawing the successor, makes the
    DUPLICATE stand in for it, so its marker must already hold the window: the value it came from is
    gone by then (`red_proofs.toml#fact-redaction-possible-stand-in-keeps-no-window`)."""
    _successor_stated_twice(backend)
    assert forget_memory(backend.store, ["a.md", "b.md"]).facts_redacted == 1
    assert _office_at(backend, NOW) == ["Rome"] and _office_at(backend, INSIDE_PARIS) == []

    result = withdraw_memory(backend.store, ["a.md"])

    assert result.facts_withdrawn == 1, result.message
    assert _office_at(backend, NOW) == ["Rome"], "the stand-in hides Rome outside its window"
    assert _office_at(backend, INSIDE_PARIS) == [], "inside the stand-in's window Rome is listed again"


@pytest.mark.parametrize(
    ("steps", "inside"),
    [
        ("forget a, forget b", []),
        ("forget b, forget a", []),
        ("forget a b, withdraw b", []),
        ("forget a b, withdraw b, withdraw a", ["Rome"]),
        ("forget a b, withdraw a, withdraw b", ["Rome"]),
        ("forget a b, withdraw a b", ["Rome"]),
        ("forget a b, withdraw a, restate c", ["Paris"]),
    ],
)
def test_t27_no_order_of_erasing_a_successor_changes_what_is_current_outside_its_window(
    backend: Backend, steps: str, inside: list[str],
) -> None:
    """Whatever the order a successor's memos are forgotten, withdrawn or restated in, Rome is current
    outside its window, and inside it is hidden until every memo of the successor is withdrawn
    (`red_proofs.toml#fact-redaction-marker-drops-the-window`,
    `red_proofs.toml#fact-redaction-possible-stand-in-keeps-no-window`)."""
    _successor_stated_twice(backend)

    for step in steps.split(", "):
        kind, *names = step.split()
        files = [f"{name}.md" for name in names]
        if kind == "restate":
            backend.remember(files[0])
            assert backend.apply(PARIS, files[0], "r-restated", links=("old.md",)) == "APPLIED"
        else:
            (forget_memory if kind == "forget" else withdraw_memory)(backend.store, files)
        assert _office_at(backend, NOW) == ["Rome"], f"after {step!r} of {steps!r} Rome is hidden outside the window"

    assert _office_at(backend, INSIDE_PARIS) == inside


def test_t25_every_duplicate_of_a_successor_may_stand_in_and_keeps_the_window() -> None:
    """With two DUPLICATEs, the second stands in once the first is withdrawn too, so both keep the
    window; a DUPLICATE of a fact that supersedes nothing, and a refusal of the successor's value, do
    not (`red_proofs.toml#fact-redaction-possible-stand-in-keeps-no-window`)."""
    history = [
        _event("rome", ROME), _event("paris", PARIS, supersedes=(ROME,)),
        _event("paris-2", PARIS, code="DUPLICATE"), _event("paris-3", PARIS, code="DUPLICATE"),
        _event("desk", DESK), _event("desk-2", DESK, code="DUPLICATE"),
        _event("paris-refused", PARIS, kind="rejected", code="CONTRADICTION_WITHOUT_SUPERSESSION"),
    ]
    assert windowed_successors(history) == {"paris", "paris-2", "paris-3"}


def test_t26_a_successor_of_no_applied_fact_keeps_no_window() -> None:
    """A successor whose superseded ids name no applied fact, as an imported ledger can hold, hides
    nothing, so its window is never read and not kept
    (`red_proofs.toml#fact-redaction-successor-of-nothing-keeps-the-window`)."""
    refused = _event("rome", ROME, kind="rejected", code="CONTRADICTION_WITHOUT_SUPERSESSION")
    paris, again = _event("paris", PARIS, supersedes=(ROME,)), _event("paris-2", PARIS, code="DUPLICATE")
    assert windowed_successors([refused, paris, again]) == frozenset()
    assert windowed_successors([_event("rome", ROME), paris, again]) == {"paris", "paris-2"}


def _plan_and_decodes(monkeypatch: pytest.MonkeyPatch, forgotten: str) -> tuple[RedactionPlan, int]:
    """The plan that forgets `forgotten`, and how many payloads it decoded, over a ledger of three
    stored facts: Rome, its successor Paris, and a retraction, which holds no value of its own."""
    rows = [
        LedgerRow(
            event_id=event_id, event_type=kind, generation_id=GEN, fact_id=fact_identity(fact), fact=fact.to_payload(),
            evidence_cards=[{"card_id": f"card-{event_id}", "chunk_id": event_id, "source": f"{event_id}.md"}],
            supersedes_fact_ids=supersedes, request_id=f"r-{event_id}", decision_code="APPLIED",
        )
        for event_id, kind, fact, supersedes in (
            ("rome", "asserted", ROME, []), ("paris", "asserted", PARIS, [fact_identity(ROME)]),
            ("gone", "retracted", DOOR, []),
        )
    ]
    decoded: list[Any] = []
    decode = AtomicFact.from_payload
    monkeypatch.setattr(AtomicFact, "from_payload", lambda payload: decoded.append(payload) or decode(payload))
    plan = plan_redaction("t", rows, [], erased=lambda name: name == forgotten)
    return plan, len(decoded)


def test_t28_a_forget_that_erases_no_value_looks_for_no_successor(monkeypatch: pytest.MonkeyPatch) -> None:
    """It decodes the two value rows once each and the retraction, which only the search for
    successors reads, never (`red_proofs.toml#fact-redaction-scans-successors-for-nothing`)."""
    plan, decodes = _plan_and_decodes(monkeypatch, "absent.md")
    assert plan.empty
    assert decodes == 2, f"a forget of nothing decoded {decodes} payloads for 2 value rows"


def test_t29_a_forget_decodes_each_stored_fact_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search for successors reuses the values already decoded, and the erased one keeps its
    window (`red_proofs.toml#fact-redaction-decodes-the-ledger-twice`)."""
    plan, decodes = _plan_and_decodes(monkeypatch, "paris.md")
    assert len(_windowed([event.fact for event in plan.events if event.fact])) == 1, plan.events
    assert decodes == 3, f"a forget of one memo decoded {decodes} payloads for 3 stored facts"


@pytest.mark.parametrize(
    ("fact", "cards", "supersedes"),
    [
        ({"fact_id": "f1", "value": "blue"}, [{"card_id": "c1", "source": "a.md"}], ["f0"]),
        (None, [], []),
        (None, None, None),
    ],
    ids=["filled", "empty", "null"],
)
def test_lite_and_postgres_decode_one_ledger_row_the_same(
    fact: dict[str, Any] | None, cards: list[dict[str, Any]] | None, supersedes: list[str] | None
) -> None:
    """A lite file stores the JSON columns as text and PostgreSQL's driver returns them decoded;
    either way the planner gets the same row (`red_proofs.toml#fact-redaction-lite-row-decodes-null-as-list`)."""
    head = ("e1", "asserted", "g1", "f1")
    tail = ("r1", "applied")

    def text(value: Any) -> str | None:
        return None if value is None else json.dumps(value)

    assert _lite_row((*head, text(fact), text(cards), text(supersedes), *tail)) == _pg_row(
        (*head, fact, cards, supersedes, *tail)
    )


def test_t15_a_redaction_keeps_only_the_window_the_fact_had(backend: Backend) -> None:
    """Under the redaction flag the ledger admits a marker keeping the fact's own window and
    refuses one with any other window, one bound of two, a null bound or a repeated key included
    (`red_proofs.toml#fact-ledger-sqlite-redaction-window-unchecked`,
    `red_proofs.toml#fact-ledger-sqlite-redaction-window-partial`,
    `red_proofs.toml#fact-ledger-sqlite-redaction-window-repeated-key`)."""
    _bounded_successor(backend)
    t, fid = backend.tenant, "fact_" + "3" * 32
    if backend.name == "lite":
        conn = backend.store._conn
        errors: tuple[type[BaseException], ...] = (sqlite3.DatabaseError,)

        def marker(window: str) -> str:
            return (
                f"UPDATE recall_fact_ledger_events SET fact_id = '{fid}', fact = json_object('fact_id', '{fid}', "
                f"'redacted', json('true'), 'redaction_id', '{_MARKER_ID}', {window}) WHERE tenant_id = '{t}' "
                "AND event_type = 'asserted' AND json_extract(fact, '$.object') = 'Paris'"
            )

        def run(statement: str) -> None:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("INSERT INTO recall_redaction_session VALUES (?)", (_MARKER_ID,))
                if conn.execute(statement).rowcount != 1:
                    raise AssertionError(f"matched no row, so nothing was tested: {statement}")
            finally:
                conn.execute("ROLLBACK")

        kept = "'valid_from', json_extract(fact, '$.valid_from'), 'valid_until', json_extract(fact, '$.valid_until')"
        forged = [
            "'valid_from', '2000-01-01T00:00:00+00:00', 'valid_until', json_extract(fact, '$.valid_until')",
            "'valid_from', json_extract(fact, '$.valid_from'), 'valid_until', '2999-01-01T00:00:00+00:00'",
            "'valid_from', json_extract(fact, '$.valid_from'), 'object', 'Paris'",
            "'valid_from', json_extract(fact, '$.valid_from')",
            "'valid_from', json_extract(fact, '$.valid_from'), 'valid_until', json('null')",
            # PostgreSQL's jsonb keeps one of two equal keys; a lite file's text keeps both.
            "'valid_from', json_extract(fact, '$.valid_from'), 'valid_from', json_extract(fact, '$.valid_from')",
        ]
    else:
        import psycopg

        errors = (psycopg.Error,)

        def marker(window: str) -> str:
            return (
                f"UPDATE recall_fact_ledger_events SET fact_id = '{fid}', fact = jsonb_build_object('fact_id', "
                f"'{fid}', 'redacted', true, 'redaction_id', '{_MARKER_ID}', {window}) WHERE tenant_id = '{t}' "
                "AND event_type = 'asserted' AND fact->>'object' = 'Paris'"
            )

        def run(statement: str) -> None:
            with psycopg.connect(TEST_DSN, autocommit=True) as pg:
                pg.execute("SELECT set_config('recall.tenant_id', %s, false)", (t,))
                with pg.transaction(force_rollback=True):
                    pg.execute("SELECT set_config('recall.redaction', %s, true)", (_MARKER_ID,))
                    if pg.execute(statement).rowcount != 1:  # type: ignore[call-overload]  # a probe composed from test constants
                        raise AssertionError(f"matched no row, so nothing was tested: {statement}")

        kept = "'valid_from', fact->'valid_from', 'valid_until', fact->'valid_until'"
        forged = [
            "'valid_from', to_jsonb('2000-01-01T00:00:00+00:00'::text), 'valid_until', fact->'valid_until'",
            "'valid_from', fact->'valid_from', 'valid_until', to_jsonb('2999-01-01T00:00:00+00:00'::text)",
            "'valid_from', fact->'valid_from', 'object', to_jsonb('Paris'::text)",
            "'valid_from', fact->'valid_from'",
            "'valid_from', fact->'valid_from', 'valid_until', 'null'::jsonb",
        ]
    run(marker(kept))  # the positive control: the window the fact had is admitted
    admitted = [window for window in forged if not _refuses(run, marker(window), errors)]
    assert not admitted, f"under the redaction flag, the ledger admitted a marker keeping: {admitted}"


@requires_db
def test_t18_the_function_refuses_a_plan_keeping_a_forged_window(make_store: Callable[[int], PgVectorStore]) -> None:
    """`recall_redact_fact_values` (migration 0043) applies a plan whose marker keeps the fact's whole
    window and refuses one keeping one bound of two, a null bound or another bound."""
    import psycopg
    from psycopg.types.json import Jsonb

    tenant = f"redact-window-{uuid4().hex}"
    store = PgVectorStore(TEST_DSN, dim=DIM, table=make_store(DIM).table, tenant=tenant)
    try:
        _bounded_successor(Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant)))
    finally:
        store.close()
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        event_id, request_id, fact, cards, supersedes = conn.execute(
            "SELECT event_id, request_id, fact, evidence_cards, supersedes_fact_ids FROM recall_fact_ledger_events "
            "WHERE tenant_id = %s AND event_type = 'asserted' AND fact->>'object' = 'Paris'",
            (tenant,),
        ).fetchone()
        fid = "fact_" + "3" * 32

        def apply(window: dict[str, Any]) -> str | None:
            item = {
                "event_id": event_id, "new_event_id": "evt_" + "4" * 32, "request_id": "redacted:" + "5" * 32,
                "fact_id": fid, "fact": {"fact_id": fid, "redacted": True, "redaction_id": _MARKER_ID, **window},
                "evidence_cards": cards, "supersedes_fact_ids": supersedes,
            }
            try:
                with conn.transaction(force_rollback=True):
                    conn.execute(
                        "SELECT recall_redact_fact_values(%s::text, %s::text, 'forget', 'probe', 1, "
                        "%s::jsonb, '[]'::jsonb, '[]'::jsonb, false)",
                        (tenant, _MARKER_ID, Jsonb([item])),
                    )
            except psycopg.Error as exc:
                return str(exc)
            return None

        whole = {"valid_from": fact["valid_from"], "valid_until": fact["valid_until"]}
        assert apply(whole) is None, "the function refused the marker keeping the fact's own window"
        assert apply({}) is None, "the function refused the bare marker"
        forged = [
            {"valid_from": fact["valid_from"]},
            {"valid_from": fact["valid_from"], "valid_until": None},
            {"valid_from": "2000-01-01T00:00:00+00:00", "valid_until": fact["valid_until"]},
        ]
        admitted = [window for window in forged if "into something else" not in (apply(window) or "")]
    assert not admitted, f"the function applied a marker keeping: {admitted}"


@requires_db
def test_t23_the_function_lets_only_a_tenant_erase_strip_a_kept_window(make_store: Callable[[int], PgVectorStore]) -> None:
    """`recall_redact_fact_values` (migration 0043) lets a tenant erase rewrite the marker a forget
    left with a window to the bare marker of the same fact id, and refuses that rewrite to a forget,
    and to a tenant erase that changes the fact id or keeps one bound."""
    import psycopg
    from psycopg.types.json import Jsonb

    tenant = f"redact-strip-{uuid4().hex}"
    store = PgVectorStore(TEST_DSN, dim=DIM, table=make_store(DIM).table, tenant=tenant)
    try:
        _bounded_successor(Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant)))
        # Both memos: the function refuses a tenant erase that leaves any value (migration 0044).
        assert forget_memory(store, ["s.md", "old.md"]).facts_redacted == 2
    finally:
        store.close()
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        event_id, request_id, fact_id, fact, cards, supersedes = conn.execute(
            "SELECT event_id, request_id, fact_id, fact, evidence_cards, supersedes_fact_ids "
            "FROM recall_fact_ledger_events WHERE tenant_id = %s AND event_type = 'asserted' AND fact ? 'valid_from'",
            (tenant,),
        ).fetchone()

        def apply(reason: str, new_fact: dict[str, Any]) -> str | None:
            item = {
                "event_id": event_id, "new_event_id": event_id, "request_id": request_id,
                "fact_id": new_fact["fact_id"], "fact": new_fact, "evidence_cards": cards,
                "supersedes_fact_ids": supersedes,
            }
            try:
                with conn.transaction(force_rollback=True):
                    conn.execute(
                        "SELECT recall_redact_fact_values(%s::text, %s::text, %s::text, 'probe', 0, "
                        "%s::jsonb, '[]'::jsonb, '[]'::jsonb, %s::boolean)",
                        (tenant, _MARKER_ID, reason, Jsonb([item]), reason == "tenant_erase"),
                    )
            except psycopg.Error as exc:
                return str(exc)
            return None

        bare = {"fact_id": fact_id, "redacted": True, "redaction_id": _MARKER_ID}
        assert apply("tenant_erase", bare) is None, "the function refused a tenant erase the bare marker"
        refused = {
            "a forget": apply("forget", bare),
            "another fact id": apply("tenant_erase", bare | {"fact_id": "fact_" + "3" * 32}),
            "one bound kept": apply("tenant_erase", bare | {"valid_from": fact["valid_from"]}),
        }
    admitted = [case for case, error in refused.items() if "changes the fact of event" not in (error or "")]
    assert not admitted, f"the function stripped a kept window for: {admitted}"


@requires_db
def test_t30_the_function_refuses_a_tenant_erase_that_leaves_anything(make_store: Callable[[int], PgVectorStore]) -> None:
    """`recall_redact_fact_values` (migration 0044) applies a tenant erase that covers the tenant and
    refuses one that leaves a fact value, an evidence card in the ledger or in the card table or a
    kept window, or that keeps the replay receipts. A forget may leave all of them.

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor), each
    clause of 0044's check removed alone with its checksum updated: the case that clause covers is
    the only one listed by "the function applied a tenant erase that left". The check applied to a
    forget as well refuses the forget that sets the test up."""
    import psycopg
    from psycopg.types.json import Jsonb

    tenant = f"redact-whole-{uuid4().hex}"
    store = PgVectorStore(TEST_DSN, dim=DIM, table=make_store(DIM).table, tenant=tenant)
    try:
        _bounded_successor(Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant)))
        assert forget_memory(store, ["s.md"]).facts_redacted == 1
    finally:
        store.close()
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        rows = [_pg_row(row) for row in conn.execute(_LEDGER_ROW_SQL, (tenant,)).fetchall()]
        stored = PostgresFactRedactor(TEST_DSN, tenant_id=tenant)._stored_cards(None)
        plan = plan_redaction(tenant, rows, stored, erased=None, everything=True)
        kept = {row.event_id for row in rows if "valid_from" in (row.fact or {}) and "redacted" in (row.fact or {})}
        assert kept and plan.cards, "the tenant holds no kept window or no card, so nothing would be tested"

        def apply(
            *, reason: str = "tenant_erase", events: list[Any] | None = None, cards: list[Any] | None = None,
            all_receipts: bool = True, before: str | None = None,
        ) -> str | None:
            chosen = list(plan.events) if events is None else events
            try:
                with conn.transaction(force_rollback=True):
                    if before is not None:
                        conn.execute(before, (tenant,))  # type: ignore[call-overload]  # a probe written in this test
                    conn.execute(
                        "SELECT recall_redact_fact_values(%s::text, %s::text, %s::text, 'probe', 0, "
                        "%s::jsonb, %s::jsonb, '[]'::jsonb, %s::boolean)",
                        (
                            tenant, plan.redaction_id, reason, Jsonb([item.payload() for item in chosen]),
                            Jsonb([item.payload() for item in (plan.cards if cards is None else cards)]), all_receipts,
                        ),
                    )
            except psycopg.Error as exc:
                return str(exc)
            return None

        assert apply() is None, "the function refused a tenant erase that covers the tenant"
        assert apply(reason="forget", events=[], cards=[], all_receipts=False) is None, "a forget may leave values"
        carded = """INSERT INTO recall_fact_ledger_events (tenant_id, generation_id, event_id, event_type,
                request_id, writer, decision_code, policy_version, controller_version, evidence_cards)
            SELECT tenant_id, generation_id, 'evt_' || md5(random()::text), 'abstained', 'r-card', writer,
                decision_code, policy_version, controller_version, '[{"card_id": "c"}]'::jsonb
              FROM recall_fact_ledger_events WHERE tenant_id = %s LIMIT 1"""
        valued = carded.replace("evidence_cards)", "fact)").replace("abstained", "rejected").replace(
            '[{"card_id": "c"}]', '{"object": "x"}'
        )
        left = {
            "a fact value": apply(before=valued),
            "a card in the ledger": apply(before=carded),
            "a card in the card table": apply(cards=[]),
            "a kept window": apply(events=[item for item in plan.events if item.event_id not in kept]),
            "the replay receipts": apply(all_receipts=False),
        }
    admitted = [case for case, error in left.items() if "does not cover the tenant" not in (error or "")]
    assert not admitted, f"the function applied a tenant erase that left: {admitted} ({left})"


@pytest.mark.parametrize("backend", ["lite"], indirect=True)
def test_t16_an_older_lite_file_admits_the_window_after_its_upgrade(backend: Backend) -> None:
    """A file whose redaction trigger predates the kept window gets the current one
    (`red_proofs.toml#fact-ledger-sqlite-window-trigger-not-upgraded`,
    `red_proofs.toml#fact-ledger-sqlite-window-trigger-upgrade-drops-it`)."""
    _bounded_successor(backend)
    conn = backend.store._conn
    conn.execute("DROP TRIGGER recall_fact_ledger_redaction_shape")
    conn.execute(
        "CREATE TRIGGER recall_fact_ledger_redaction_shape BEFORE UPDATE ON recall_fact_ledger_events "
        "WHEN EXISTS (SELECT 1 FROM recall_redaction_session) AND NEW.fact IS NOT OLD.fact "
        "AND (SELECT count(*) FROM json_each(NEW.fact)) <> 3 "
        "BEGIN SELECT RAISE(ABORT, 'recall fact ledger redaction may change only what it erases'); END"
    )

    ensure_fact_tables(backend.store)

    triggers = backend.store._metadata_values(
        "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = 'recall_fact_ledger_redaction_shape'"
    )
    assert len(triggers) == 1 and "valid_until" in str(triggers[0][0]), f"the upgrade left {triggers}"
    result = forget_memory(backend.store, ["s.md"])
    assert result.facts_redacted == 1, f"the older file refused the marker: {result.message}"
    assert _office_at(backend, NOW) == ["Rome"]


@requires_db
def test_t12_a_card_only_redaction_waits_for_the_facts_key_lock(make_store: Callable[[int], PgVectorStore]) -> None:
    """Node tests/test_fact_redaction.py::test_t12_a_card_only_redaction_waits_for_the_facts_key_lock.

    CCA 2026-11-03 STAKES-001. A fact two memos support keeps its value when one is forgotten,
    but that memo's card is rewritten in the assertion. Forget's retraction holds the fact's key
    lock while it copies an assertion's cards, so the redaction must take the same lock, or a
    retraction read before the rewrite keeps the raw card (the value with it) where no later
    redaction reaches. Here a transaction holding the key lock stands in for that retraction.

    Red: pre-fix `conflict_keys` (recall/fact_redaction.py) locks only the keys of values it
    erases, so the redaction finishes while the lock is held and fails on "did not wait".
    """
    import threading

    import psycopg

    from recall.fact_current import PostgresTables
    from recall.fact_redaction import PostgresFactRedactor
    from recall.provenance_controller import fact_conflict_key

    tenant = f"redact-{uuid4().hex}"
    table = make_store(DIM).table
    store = PgVectorStore(TEST_DSN, dim=DIM, table=table, tenant=tenant)
    try:
        backend = Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))
        backend.remember("a.md")
        backend.remember("s.md")
        assert backend.apply(PET, "a.md", "r1") == "APPLIED"
        assert backend.apply(PET, "s.md", "r2") == "DUPLICATE"
        reports: list[Any] = []
        redactor = PostgresFactRedactor(TEST_DSN, tenant_id=tenant)
        with psycopg.connect(TEST_DSN) as holder:
            # The key lock every writer of PET's key takes (here, as the current-facts tables do).
            PostgresTables(holder, tenant).lock_keys([fact_conflict_key(PET)])
            worker = threading.Thread(
                target=lambda: reports.append(redactor.redact(erased=lambda name: name == "a.md", names=["a.md"]))
            )
            worker.start()
            worker.join(timeout=3)
            waited = worker.is_alive()
            holder.rollback()
        worker.join(timeout=30)
        assert waited, "the redaction rewrote the card without waiting for the fact's key lock"
        assert reports and reports[0].events_rewritten >= 1 and reports[0].facts_redacted == 0, reports
    finally:
        store.close()


def test_t13_a_card_of_a_forgotten_chunk_is_erased_whatever_name_it_carries(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_t13_a_card_of_a_forgotten_chunk_is_erased_whatever_name_it_carries[lite|pg].

    Owner decision 2026-11-06 (erasure decides per card) and CCA SEC-001 of run 20261106T121445Z.
    Two roots hold `x.md`; the only card of DOOR cites /A's chunk under the name `old/x.md` it was
    stamped with, which no memo now carries. Forgetting /A must erase DOOR's value from every fact
    table, the PostgreSQL card table included, whose read was bounded by name only. Red, lite,
    against the first per-card change (`touched` by name only): fails on "a card of the forgotten
    chunk left its fact unretracted". The [pg] param runs only where a database is configured
    (CI); its red proof (mutation `card->>'chunk_id' = ANY(%s)` dropped from
    `PostgresFactRedactor._stored_cards`, expected to fail on "the forgotten chunk's value is
    still in the fact tables") was not run on the test host, which has no database.
    """
    for root in ("A", "B"):
        backend.store.upsert(
            [Chunk(f"chunk-{root}", f"/{root}/x.md", f"text of {root}/x.md", {"file": "x.md"})],
            [[1.0] + [0.0] * (DIM - 1)],
        )
    card = evidence_card(DOOR, tenant=backend.tenant, generation=GEN, chunk="chunk-A", source="old/x.md")
    backend.cards.put((card,))
    decision = ProvenanceController(
        tenant_id=backend.tenant, generation_id=GEN, cards=backend.cards, ledger=backend.ledger(),
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="redaction-test",
    ).apply_fact(FactApplicationRequest(DOOR, (card.card_id,), "r-door"))
    assert decision.code == DecisionCode.APPLIED

    result = forget_memory(backend.store, ["/A/x.md"])

    assert result.facts_retracted == 1, f"a card of the forgotten chunk left its fact unretracted: {result.message}"
    assert not _holds("4512", " ".join(backend.rows())), "the forgotten chunk's value is still in the fact tables"


_TARGETED_LITE_REDACTION_SAMPLE = """
import json
import sys
import tracemalloc
from pathlib import Path

from recall.fact_redaction import LiteFactRedactor
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore
from recall.types import AtomicFact
from tests.fact_fixtures import evidence_card

db_path, dim, generation, count, size, target_payload = sys.argv[1:]
tracemalloc.stop()
target_fact = AtomicFact.from_payload(json.loads(target_payload))
unrelated_fact = AtomicFact(namespace="memory", subject="user", predicate="allocation", object="x" * int(size))
with LiteStore(Path(db_path), dim=int(dim)) as store:
    cards = LiteEvidenceCardStore(store)
    target = evidence_card(target_fact, tenant=store.tenant, generation=generation, chunk="target", source="target.md")
    unrelated = [
        evidence_card(
            unrelated_fact, tenant=store.tenant, generation=generation,
            chunk=f"kept-{index}", source=f"kept-{index}.md",
        )
        for index in range(int(count))
    ]
    cards.put((target, *unrelated))
    redactor = LiteFactRedactor(store)

    tracemalloc.start()
    try:
        report = redactor.redact(erased=lambda name: name == target.source)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    print(json.dumps((
        peak,
        report.cards_redacted,
        cards.resolve(target.card_id) is None,
        cards.resolve(unrelated[-1].card_id) == unrelated[-1],
    )))
"""


def test_targeted_lite_redaction_bounds_card_allocations(tmp_path: Path) -> None:
    """A targeted redaction keeps temporary card allocations below the unrelated payload size.

    The fresh interpreter isolates the allocation peak from other pytest worker threads.
    See `red_proofs.toml#fact-ledger-lite-redaction-retains-unrelated-cards`.
    """
    card_count = 96
    payload_bytes = 32 * 1024
    done = subprocess.run(
        [
            sys.executable, "-E", "-c", _TARGETED_LITE_REDACTION_SAMPLE,
            str(tmp_path / "memory.db"), str(DIM), GEN, str(card_count), str(payload_bytes),
            json.dumps(CITY.to_payload()),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert done.returncode == 0, done.stderr or done.stdout
    peak, cards_redacted, target_removed, unrelated_kept = json.loads(done.stdout.strip().rpartition("\n")[2])
    assert cards_redacted == 1
    assert target_removed
    assert unrelated_kept
    assert peak < card_count * payload_bytes // 2, (
        f"targeted redaction held {peak} bytes while erasing one standalone card"
    )


def test_owner_a_name_needle_deletes_only_receipts_naming_that_whole_name(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_owner_a_name_needle_deletes_only_receipts_naming_that_whole_name[lite|pg].

    Owner decision 2026-11-07: forgetting `x.md` deletes the receipt whose result names `x.md`,
    and keeps those that only name `notes/x.md` or `box.md` (another memo, a longer name).
    Red against the needles before this change (a bare name matched as a substring of any
    result): fails on "a receipt naming another memo was deleted". Red, mutation of
    `recall.fact_redaction._name_needles` (quotes dropped, `{name for name in names if name}`):
    same failure, [lite] and [pg] (CI run 42380131503).
    """
    backend.remember("x.md")
    assert backend.apply(DOOR, "x.md", "r1") == "APPLIED"
    for key, payload in (
        ("k-own", {"source": "x.md", "fact": "door"}),
        ("k-path", {"source": "notes/x.md"}),
        ("k-longer", {"note": "see box.md"}),
    ):
        backend.store.record_operation_receipt(key, json.dumps(payload), operation="recall_apply_fact")

    forget_memory(backend.store, ["x.md"])

    kept = {
        key: backend.store.get_operation_receipt(key, operation="recall_apply_fact")
        for key in ("k-own", "k-path", "k-longer")
    }
    assert kept["k-own"] is None, f"the forgotten memo's receipt survived: {kept}"
    assert kept["k-path"] is not None and kept["k-longer"] is not None, (
        f"a receipt naming another memo was deleted: {kept}"
    )


@pytest.mark.parametrize("rerun", [False, True], ids=["once", "rerun"])
def test_a_receipt_naming_the_forgotten_memo_by_its_source_goes(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, rerun: bool
) -> None:
    """Node tests/test_fact_redaction.py::test_a_receipt_naming_the_forgotten_memo_by_its_source_goes[*].

    A tool's receipt names a memo by its absolute source (`/notes/x.md`), while its card carries
    the root-relative name (`x.md`): forgetting `x.md` deletes that receipt and keeps one naming
    only `/notes/box.md`, on the first forget and on a re-run after a failed redaction, which
    deletes nothing (CCA BUG-001 of run 20261107T140808Z). Red against the quoted-name needles
    without `sources` (`plan_redaction` adding only `_name_needles(names)`): fails on "the
    forgotten memo's receipt survived". Red for [rerun] only, mutation of `prepare_fact_erasure`
    reading no recorded sources (the `sources_forgotten_as` loop removed): same failure. The [pg]
    params were red on CI under the first mutation (run 42381881443), with no other test failing.
    """
    from recall import fact_redaction

    backend.remember("x.md")
    backend.remember("box.md")
    assert backend.apply(DOOR, "x.md", "r1") == "APPLIED"
    for key, payload in (("k-abs", {"used": ["/notes/x.md"]}), ("k-sibling", {"used": ["/notes/box.md"]})):
        backend.store.record_operation_receipt(key, json.dumps(payload), operation="recall_report_use")

    if rerun:
        def boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("injected redaction failure")

        with monkeypatch.context() as patch:
            patch.setattr(fact_redaction, "plan_redaction", boom)
            assert forget_memory(backend.store, ["x.md"]).facts_redacted == -1
    result = forget_memory(backend.store, ["x.md"])
    assert result.facts_redacted == 1, result.message

    kept = {key: backend.store.get_operation_receipt(key, operation="recall_report_use") for key in ("k-abs", "k-sibling")}
    assert kept["k-abs"] is None, f"the forgotten memo's receipt survived: {kept}"
    assert kept["k-sibling"] is not None, f"a receipt naming another memo was deleted: {kept}"


def test_the_latest_prune_or_forget_record_of_a_source_decides_its_state(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_the_latest_prune_or_forget_record_of_a_source_decides_its_state[lite|pg].

    `latest_source_records` answers each source's latest `prune_source_chunks` or
    `forget_source_chunks` record in append order, by `source_uri`, whatever chunks it names,
    and nothing for a source without one (`prepare_fact_erasure` keeps a source an old forget
    recorded only while it was not pruned since). Red, lite, mutation of
    `LiteStore.latest_source_records` (`ORDER BY rowid DESC`): fails on "an earlier record
    decided"; [pg] red on CI under `ORDER BY created_at DESC` in `ReceiptsAuditMixin`, same failure.
    """
    append = backend.store.append_audit_event
    append("forget_source_chunks", {"chunk_ids": ["c1"]}, source_uri="/B/x.md")
    append("prune_source_chunks", {"chunk_ids": ["c2"]}, source_uri="/B/x.md")
    append("prune_source_chunks", {"chunk_ids": ["c3"]}, source_uri="/C/x.md")
    append("forget_source_chunks", {"chunk_ids": ["c4"]}, source_uri="/C/x.md")

    latest = backend.store.latest_source_records(["/B/x.md", "/C/x.md", "/D/x.md"])

    assert {source: record.kind for source, record in latest.items()} == {
        "/B/x.md": "prune_source_chunks", "/C/x.md": "forget_source_chunks",
    }, f"an earlier record decided: {latest}"


def test_a_non_ascii_name_deletes_its_receipts_escaped_or_not(backend: Backend) -> None:
    """Node tests/test_fact_redaction.py::test_a_non_ascii_name_deletes_its_receipts_escaped_or_not[lite|pg].

    Tools write a receipt's JSON escaped (`json.dumps` default: report_use, report_stale) or not
    (`ensure_ascii=False`: apply_fact, index, forget), so forgetting `café.md` deletes both forms
    (CCA CODE-002 of run 20261107T140808Z). Red, lite, mutations of `recall.fact_redaction.
    _name_needles`: the escaped needle dropped fails on "the escaped receipt survived", the raw
    needle dropped fails on "the raw receipt survived"; [pg] red on CI under the first.
    """
    backend.remember("café.md")
    assert backend.apply(DOOR, "café.md", "r1") == "APPLIED"
    payload = {"source": "café.md"}
    backend.store.record_operation_receipt("k-escaped", json.dumps(payload), operation="recall_report_use")
    backend.store.record_operation_receipt("k-raw", json.dumps(payload, ensure_ascii=False), operation="recall_apply_fact")

    forget_memory(backend.store, ["café.md"])

    escaped = backend.store.get_operation_receipt("k-escaped", operation="recall_report_use")
    raw = backend.store.get_operation_receipt("k-raw", operation="recall_apply_fact")
    assert escaped is None, f"the escaped receipt survived: {escaped}"
    assert raw is None, f"the raw receipt survived: {raw}"


def _replace_first_redaction(store: LiteStore, rowid: str, redaction_id: str) -> tuple[str | None, bool]:
    """Why the file refused an `INSERT OR REPLACE` of its first redaction record with another writer
    (None: it did not), and whether its rows are unchanged."""
    everything = "SELECT rowid, * FROM recall_fact_redactions ORDER BY rowid"
    columns = [row[1] for row in store._conn.execute("PRAGMA table_info(recall_fact_redactions)")]
    new = {"redaction_id": redaction_id, "writer": "'forged'"}
    before = store._conn.execute(everything).fetchall()
    refused = None
    try:
        store._conn.execute(
            f"INSERT OR REPLACE INTO recall_fact_redactions (rowid, {', '.join(columns)}) "
            f"SELECT {rowid}, {', '.join(new.get(name, name) for name in columns)} "
            "FROM recall_fact_redactions ORDER BY rowid LIMIT 1"
        )
    except sqlite3.IntegrityError as error:
        refused = str(error)
    return refused, store._conn.execute(everything).fetchall() == before


def _forget_one(backend: Backend, name: str) -> None:
    backend.remember(name)
    assert backend.apply(DOOR, name, name) == "APPLIED"
    forget_memory(backend.store, [name])


@pytest.mark.parametrize("backend", ["lite"], indirect=True)
@pytest.mark.parametrize(("rowid", "redaction_id"), [
    pytest.param("NULL", "redaction_id", id="redaction_id"),
    pytest.param("rowid", f"'{_MARKER_ID}'", id="rowid"),
])
def test_a_stored_lite_redaction_record_cannot_be_replaced(
    backend: Backend, rowid: str, redaction_id: str
) -> None:
    """Whichever key the new row shares with it
    (`red_proofs.toml#fact-ledger-sqlite-redaction-replace-by-id`,
    `red_proofs.toml#fact-ledger-sqlite-redaction-replace-by-rowid`); a later redaction is still recorded."""
    _forget_one(backend, "a.md")
    refused = _replace_first_redaction(backend.store, rowid, redaction_id)
    assert refused == ("recall fact redactions are append-only", True)
    _forget_one(backend, "b.md")
    assert backend.store._metadata_values("SELECT count(*) FROM recall_fact_redactions") == [(2,)]


@pytest.mark.parametrize("backend", ["lite"], indirect=True)
@pytest.mark.parametrize("rowid", [-1, -2, -3])
def test_a_stored_negative_redaction_rowid_does_not_stop_a_later_one(backend: Backend, rowid: int) -> None:
    """An older file may hold one
    (`red_proofs.toml#fact-ledger-sqlite-redaction-negative-rowid-blocks-appends`)."""
    _forget_one(backend, "a.md")
    backend.store._conn.execute("DROP TRIGGER recall_fact_redactions_no_update")
    backend.store._conn.execute("UPDATE recall_fact_redactions SET rowid = ?", (rowid,))
    for name in ("b.md", "c.md", "d.md"):
        _forget_one(backend, name)
    rowids = backend.store._metadata_values("SELECT rowid FROM recall_fact_redactions ORDER BY rowid")
    assert rowids == [(rowid + n,) for n in range(4)]


@pytest.mark.parametrize("backend", ["lite"], indirect=True)
def test_an_older_lite_file_refuses_a_replaced_redaction_record_once_written(backend: Backend) -> None:
    """A file made without the trigger gains it with its next redaction
    (`red_proofs.toml#fact-ledger-sqlite-redaction-replace-is-not-watched`,
    `red_proofs.toml#fact-ledger-sqlite-redaction-write-adds-no-trigger`)."""
    _forget_one(backend, "a.md")
    backend.store._conn.execute("DROP TRIGGER IF EXISTS recall_fact_redactions_no_replace")
    assert _replace_first_redaction(backend.store, "NULL", "redaction_id") == (None, False)
    _forget_one(backend, "b.md")
    refused = _replace_first_redaction(backend.store, "NULL", "redaction_id")
    assert refused == ("recall fact redactions are append-only", True)


def test_pruned_standalone_reference_is_passed_to_the_redaction_preserve_rule() -> None:
    """An independently indexed card participates in prune preservation.

    red_proofs.toml#fact-redaction-standalone-prune-preservation
    """
    from types import SimpleNamespace

    from recall.chunk_records import PRUNE_SOURCE_CHUNKS, ChunkRecord
    from recall.fact_redaction import RedactionReport
    from recall.fact_retraction import prepare_fact_erasure

    class Store:
        def sources_for_identifiers(self, names: list[str]) -> dict[str, list[str]]:
            return {}

        def chunk_ids_for_sources(self, sources: list[str]) -> dict[str, list[str]]:
            return {}

        def latest_chunk_records(self, ids: list[str]) -> dict[str, ChunkRecord]:
            return {
                chunk_id: ChunkRecord(PRUNE_SOURCE_CHUNKS, "/notes/topic.md")
                for chunk_id in ids if chunk_id == "pruned"
            }

        def present_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
            return set()

    kept: dict[str, bool] = {}

    def record_preservation(*, kept_chunk: Callable[[str], bool], **_: Any) -> RedactionReport:
        kept.update({chunk_id: kept_chunk(chunk_id) for chunk_id in ("pruned", "ordinary")})
        return RedactionReport()

    redactor = SimpleNamespace(
        card_sources=lambda: {"topic.md"},
        card_references=lambda: {("topic.md", "pruned"), ("topic.md", "ordinary")},
        redact=record_preservation,
    )
    prepare_fact_erasure(
        SimpleNamespace(events=()), Store(), None, named=["other.md"], erased=[], redactor=redactor,
    ).redact()

    assert kept == {"pruned": True, "ordinary": False}


def test_pruned_source_aliases_do_not_rescan_references(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#fact-redaction-pruned-aliases-indexed-once"""
    from types import SimpleNamespace

    from recall import fact_retraction
    from recall.chunk_records import PRUNE_SOURCE_CHUNKS, ChunkRecord

    first, second = "/memos/first.md", "/memos/second.md"
    pruned = {
        "first-head": ChunkRecord(PRUNE_SOURCE_CHUNKS, first),
        "first-tail": ChunkRecord(PRUNE_SOURCE_CHUNKS, first),
        "second": ChunkRecord(PRUNE_SOURCE_CHUNKS, second),
    }

    class CountingReferences(set[tuple[str, str]]):
        scans = 0

        def __iter__(self) -> Iterator[tuple[str, str]]:
            self.scans += 1
            return super().__iter__()

    def prepare(names: list[str]) -> tuple[int, list[tuple[str, list[str]]]]:
        references = CountingReferences({
            ("first.md", "first-head"),
            ("first.md", "first-tail"),
            ("notes/first.md", "first-tail"),
            ("second.md", "second"),
            ("unrelated.md", "ordinary"),
        })
        written: list[tuple[str, list[str]]] = []
        store = SimpleNamespace(
            sources_for_identifiers=lambda _: {},
            chunk_ids_for_sources=lambda _: {},
            present_chunk_ids=lambda _: set(),
            latest_chunk_records=lambda ids: {chunk_id: pruned[chunk_id] for chunk_id in ids if chunk_id in pruned},
        )

        def record_aliases(_store: object, _append: object, source: str, aliases: list[str]) -> None:
            written.append((source, aliases))

        monkeypatch.setattr(fact_retraction, "_card_references", lambda *_: references)
        monkeypatch.setattr(fact_retraction, "_record_aliases", record_aliases)
        fact_retraction.prepare_fact_erasure(SimpleNamespace(events=()), store, None, named=names, erased=[])
        return references.scans, written

    one_scan_count, one_aliases = prepare([first])
    two_scan_count, two_aliases = prepare([second, first])

    assert one_aliases == [(first, ["first.md", "notes/first.md"])]
    assert two_aliases == [*one_aliases, (second, ["second.md"])]
    assert two_scan_count == one_scan_count


@pytest.mark.parametrize("flag", [False, 1, "true"], ids=["false", "one", "string"])
def test_only_a_card_whose_redacted_is_true_is_a_marker_to_the_card_reads(backend: Backend, flag: object) -> None:
    """The card table's reads skip exactly the cards `is_redaction_marker` names
    (`red_proofs.toml#fact-redaction-lite-card-sources-takes-one-for-true`,
    `red_proofs.toml#fact-redaction-pg-card-sources-takes-any-flag-for-true`,
    `red_proofs.toml#fact-redaction-pg-stored-cards-takes-any-flag-for-true`)."""
    odd = evidence_card(PET, tenant=backend.tenant, generation=GEN, chunk="chunk-odd.md", source="odd.md")
    marker = evidence_card(CITY, tenant=backend.tenant, generation=GEN, chunk="chunk-marker.md", source="marker.md")
    payloads = {
        odd.card_id: odd.to_payload() | {"redacted": flag},
        marker.card_id: marker.to_payload() | {"redacted": True},
    }
    insert = (
        "INSERT INTO recall_evidence_cards (card_id, tenant_id, generation_id, chunk_id, source_digest, card) "
        "VALUES ({p}, {p}, {p}, {p}, 'digest', {j})"
    )
    rows = [(card_id, backend.tenant, GEN, f"chunk-{payload['source']}", json.dumps(payload, default=str))
            for card_id, payload in payloads.items()]
    redactor: Any
    if backend.name == "lite":
        redactor = LiteFactRedactor(backend.store)
        backend.store._conn.executemany(insert.format(p="?", j="?"), rows)
    else:
        import psycopg

        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (backend.tenant,))
            conn.cursor().executemany(insert.format(p="%s", j="%s::jsonb"), rows)
        redactor = PostgresFactRedactor(TEST_DSN, tenant_id=backend.tenant)

    assert [is_redaction_marker(payload) for payload in payloads.values()] == [False, True]
    assert redactor.card_sources() == {"odd.md"}
    if backend.name == "pg":
        assert [card_id for card_id, _card in redactor._stored_cards(None)] == [odd.card_id]


@pytest.mark.parametrize("erase", ["forget", "tenant"])
@pytest.mark.parametrize("flag", [False, 1, "true"], ids=["false", "one", "string"])
def test_t31_a_value_whose_redacted_is_not_true_is_erased(backend: Backend, flag: object, erase: str) -> None:
    """Only `redacted: true` marks a value as erased, so a forget and a tenant erase both erase a
    fact and the cards that hold any other `redacted`.

    Red proof (prose: the mutation is in a SQL migration, which a ledger row cannot anchor):
    migration 0045's `recall_is_redaction_marker` returning whether `p_value` has the key, as
    0044 judged it, with its checksum updated, fails the six PostgreSQL cases."""
    backend.remember("a.md")
    assert backend.apply(DOOR, "a.md", "r1") == "APPLIED"
    _flag_stored_values(backend, flag)

    if erase == "tenant":
        assert _erase_tenant(backend).facts_redacted == 1
    else:
        result = forget_memory(backend.store, ["a.md"])
        assert result.facts_redacted == 1, result.message

    left = [row for row in backend.rows() if _holds(str(DOOR.object), row)]
    assert not left, f"the value outlived the erase: {left}"


def _flag_stored_values(backend: Backend, flag: object) -> None:
    """Add `redacted: flag` to the tenant's stored facts and cards, which no writer of RE-call does,
    past the append-only triggers."""
    value = json.dumps(flag)
    if backend.name == "lite":
        conn = backend.store._conn
        for name in ("recall_fact_ledger_no_update", "recall_evidence_cards_no_update"):
            conn.execute(f"DROP TRIGGER {name}")
        conn.execute(
            "UPDATE recall_fact_ledger_events SET fact = json_set(fact, '$.redacted', json(?)), "
            "evidence_cards = json_set(evidence_cards, '$[0].redacted', json(?))", (value, value),
        )
        conn.execute("UPDATE recall_evidence_cards SET card = json_set(card, '$.redacted', json(?))", (value,))
        ensure_fact_tables(backend.store)
        return
    import psycopg

    with psycopg.connect(TEST_DSN) as pg:
        pg.execute("SELECT set_config('recall.tenant_id', %s, true)", (backend.tenant,))
        pg.execute("SET LOCAL session_replication_role = replica")
        pg.execute(
            "UPDATE recall_fact_ledger_events SET fact = jsonb_set(fact, '{redacted}', %s::jsonb), "
            "evidence_cards = jsonb_set(evidence_cards, '{0,redacted}', %s::jsonb) WHERE tenant_id = %s",
            (value, value, backend.tenant),
        )
        pg.execute(
            "UPDATE recall_evidence_cards SET card = jsonb_set(card, '{redacted}', %s::jsonb) WHERE tenant_id = %s",
            (value, backend.tenant),
        )


_LITE_CARD_MARKER = (
    "json_object('card_id', 'card_{n}', 'generation_id', json_extract({old}, '$.generation_id'), "
    "'redacted', json('{{flag}}'), 'redaction_id', '{marker}', 'source', json_extract({old}, '$.source'), "
    "'tenant_id', json_extract({old}, '$.tenant_id'))"
)
#: A lite UPDATE that writes one marker, whose `redacted` is `{flag}`.
_LITE_MARKERS = {
    "fact": (
        f"UPDATE recall_fact_ledger_events SET fact_id = 'fact_1', fact = json_object('fact_id', 'fact_1', "
        f"'redacted', json('{{flag}}'), 'redaction_id', '{_MARKER_ID}')"
    ),
    "ledger card": (
        "UPDATE recall_fact_ledger_events SET evidence_cards = json_array("
        + _LITE_CARD_MARKER.format(n=1, marker=_MARKER_ID, old="json_extract(evidence_cards, '$[0]')") + ")"
    ),
    "stored card": (
        "UPDATE recall_evidence_cards SET card_id = 'card_1', chunk_id = 'redacted', source_digest = 'redacted', "
        "card = " + _LITE_CARD_MARKER.format(n=1, marker=_MARKER_ID, old="card")
    ),
}


@pytest.mark.parametrize("backend", ["lite"], indirect=True)
@pytest.mark.parametrize("age", ["current", "older"])
@pytest.mark.parametrize("kind", list(_LITE_MARKERS))
def test_t32_a_lite_marker_needs_the_boolean_true(backend: Backend, age: str, kind: str) -> None:
    """The lite triggers admit a marker whose `redacted` is true and refuse 1, as PostgreSQL's do, in
    a file made now and in an older one once it is opened
    (`red_proofs.toml#fact-ledger-sqlite-trigger-takes-one-for-true-fact`,
    `red_proofs.toml#fact-ledger-sqlite-trigger-takes-one-for-true-card`,
    `red_proofs.toml#fact-ledger-sqlite-trigger-takes-one-for-true-stored-card`,
    `red_proofs.toml#fact-ledger-sqlite-one-for-true-trigger-not-upgraded`)."""
    backend.remember("a.md")
    assert backend.apply(DOOR, "a.md", "r1") == "APPLIED"
    conn = backend.store._conn
    if age == "older":
        for name, sql in conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'trigger' AND name LIKE '%redaction_shape'"
        ).fetchall():
            older = re.sub(r"json_type\(([\w.]+), '\$\.redacted'\) IS 'true'", r"json_extract(\1, '$.redacted') IS 1", sql)
            assert older != sql, f"{name} has no test of the flag to make older"
            conn.execute(f"DROP TRIGGER {name}")
            conn.execute(older)
        ensure_fact_tables(backend.store)

    def run(statement: str) -> None:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("INSERT INTO recall_redaction_session VALUES (?)", (_MARKER_ID,))
            if conn.execute(statement).rowcount != 1:
                raise AssertionError(f"matched no row, so nothing was tested: {statement}")
        finally:
            conn.execute("ROLLBACK")

    run(_LITE_MARKERS[kind].format(flag="true"))  # the positive control
    refused = _refuses(run, _LITE_MARKERS[kind].format(flag="1"), (sqlite3.DatabaseError,))
    assert refused, f"the {kind} marker was admitted with redacted 1"
