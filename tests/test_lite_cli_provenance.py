"""`recall provenance current` and `apply` on a `sqlite:///` DSN, with PostgreSQL's output.

Before this, both subcommands reached PostgreSQL on a lite DSN and died in psycopg; only the
separate `--sqlite-path` adapter worked, and it is not linked to the store's chunks or cards.

Invariants and the failure each one catches:
- P1 on a lite store, cards a trusted search mints can be applied from the CLI, and `current`
  then returns the fact.
- P2 a `--generation` that is not the lite store's own is refused, naming the right one, and
  nothing is written.
- P3 `provenance current` prints the same JSON on PostgreSQL and on lite for the same ledger.
- P4 the generation route is refused on a lite DSN by name.
- P7 `provenance current` cites every memo that states a fact, as `recall_current_facts` does.
- P8 after a memo is withdrawn, `provenance current` and `recall_current_facts` list the same
  facts: the value the withdrawn memo had superseded, and not the withdrawn one.
- P9 `provenance erase` on a lite store says when its closing checkpoint was blocked, as
  `recall forget` does, so erased bytes left in the write-ahead log are not reported as gone.

Red proof: recorded in each test's docstring.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from recall.evidence import cards_from_trusted_result
from recall.fact_ledger import PostgresFactLedger, SQLiteMaterializationOutbox
from recall.index import Indexer
from recall.lite import LiteStore
from recall.lite.calibration import ensure_calibrated
from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import DecisionCode, FactApplicationRequest, ProvenanceController
from recall.application.evidence_cards import register_evidence_cards
from recall.application.retrieval import _retrieve_trusted
from tests.conftest import TEST_DSN, requires_db
from tests.test_lite_calibration import DIM, ContentWordEmbedder, _write_memos
from tests.test_lite_cli import _run
from tests.test_lite_fact_parity import COFFEE, GEN, NOW, TEA, card

TEA_CLAIM = {"namespace": "memory", "subject": "user", "predicate": "drink", "object": "tea"}


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", "RECALL_DSN", "RECALL_TRUST_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")


def _dsn(path: Path) -> str:
    return "sqlite:///" + path.as_posix()


def _calibrated_store(tmp_path: Path) -> LiteStore:
    """48 memos plus one carrying a structured fact whose body states it, indexed and calibrated."""
    folder = tmp_path / "mem"
    _write_memos(folder, 48)
    graph = json.dumps({"facts": [TEA_CLAIM]})
    (folder / "user-drink.md").write_text(
        f"---\nrecall_graph: {graph}\n---\n# The user drink tea\n\nThe user drink tea, every morning.\n",
        encoding="utf-8",
    )
    store = LiteStore(tmp_path / "memory.db", dim=DIM)
    embedder = ContentWordEmbedder()
    Indexer(store, embedder, env={}).index_path(folder)
    ensure_calibrated(store, embedder)
    return store


def test_p1_apply_then_current_on_a_lite_dsn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red: baseline `c5eec57c` (the provenance command before this change) reaches PostgreSQL on a
    lite DSN and raises from psycopg, so "apply did not run on the lite store" fails."""
    store = _calibrated_store(tmp_path)
    embedder = ContentWordEmbedder()
    retrieval = _retrieve_trusted(
        store, embedder, "user drink tea", source=None, k=5, calibration=None, policy=None
    )
    cards = cards_from_trusted_result(retrieval.result)
    assert cards, "the trusted search minted no card for the fact memo"
    register_evidence_cards(cards, store=store)
    (tmp_path / "cards.json").write_text(json.dumps([c.to_payload() for c in cards]), encoding="utf-8")
    (tmp_path / "claim.json").write_text(json.dumps(TEA_CLAIM), encoding="utf-8")
    monkeypatch.setattr("recall.cli_commands._shared._make_embedder", lambda *_a, **_k: ContentWordEmbedder())
    base = ["--dsn", _dsn(tmp_path / "memory.db")]

    out = _run([*base, "provenance", "apply", "--claim", str(tmp_path / "claim.json"),
                "--cards", str(tmp_path / "cards.json"), "--request-id", "r1",
                "--generation", store.generation_id])
    assert out.lstrip().startswith("{"), f"apply did not run on the lite store: {out}"
    decision = json.loads(out)
    assert decision["allowed"] is True and decision["decision_code"] == "APPLIED", decision

    current = json.loads(_run([*base, "provenance", "current"]))
    assert [f["fact"]["object"] for f in current["facts"]] == ["tea"], current


def test_p2_a_foreign_generation_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red: the generation check removed from `_cmd_provenance`: the apply runs (and is decided by
    the controller) instead of stopping with the store's own generation named."""
    store = _calibrated_store(tmp_path)
    one_card = card("default", TEA, "chunk-tea", "user-drink.md").to_payload()
    (tmp_path / "cards.json").write_text(json.dumps([one_card]), encoding="utf-8")
    (tmp_path / "claim.json").write_text(json.dumps(TEA_CLAIM), encoding="utf-8")
    monkeypatch.setattr("recall.cli_commands._shared._make_embedder", lambda *_a, **_k: ContentWordEmbedder())
    out = _run(["--dsn", _dsn(tmp_path / "memory.db"), "provenance", "apply",
                "--claim", str(tmp_path / "claim.json"), "--cards", str(tmp_path / "cards.json"),
                "--request-id", "r1", "--generation", "lite-0000000000000000"])
    assert "EXIT" in out and store.generation_id in out, f"a foreign generation was not refused: {out}"
    assert LiteFactLedger(store).events == (), "the refused apply still wrote to the ledger"


def _seed(
    cards_store: PostgresEvidenceCardStore | LiteEvidenceCardStore,
    ledger: PostgresFactLedger | LiteFactLedger,
    tenant: str,
) -> None:
    tea = card(tenant, TEA, "chunk-tea", "tea.md")
    coffee = card(tenant, COFFEE, "chunk-coffee", "coffee.md", links=("tea.md",))
    cards_store.put((tea, coffee))
    for fact, evidence, rid in ((TEA, tea, "r1"), (COFFEE, coffee, "r2")):
        ProvenanceController(
            tenant_id=tenant, generation_id=GEN, cards=cards_store, ledger=ledger,
            source_digest_for=lambda _c: "digest", now=lambda: NOW, writer="parity",
        ).apply_fact(FactApplicationRequest(fact, (evidence.card_id,), rid))


@requires_db
def test_p3_current_prints_the_same_on_postgres_and_lite(tmp_path: Path) -> None:
    """Red: the lite branch of `provenance current` reading `LiteFactLedger(store).events` (every
    event, superseded ones included) instead of `.current(...)`: the JSON differs."""
    tenant = f"cli-parity-{uuid4().hex}"
    _seed(PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant), PostgresFactLedger(TEST_DSN, tenant_id=tenant), tenant)
    lite = LiteStore(tmp_path / "parity.db", dim=64, tenant=tenant)
    _seed(LiteEvidenceCardStore(lite), LiteFactLedger(lite), tenant)
    as_of = (NOW + timedelta(hours=1)).isoformat()
    tail = ["--embedder", "hashing", "--tenant", tenant, "provenance", "current", "--as-of", as_of]
    postgres = _run(["--dsn", TEST_DSN, *tail])
    on_lite = _run(["--dsn", _dsn(tmp_path / "parity.db"), *tail])
    assert json.loads(postgres)["facts"], f"the PostgreSQL ledger was not seeded: {postgres}"
    assert on_lite == postgres, f"postgres {postgres!r} != lite {on_lite!r}"


def test_p4_the_generation_route_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Red: the `lite_route_refusal` check removed from `_cmd_provenance`: no refusal by name."""
    monkeypatch.setenv("RECALL_INDEX_MODE", "generation")
    out = _run(["--embedder", "hashing", "--dsn", _dsn(tmp_path / "x.db"), "provenance", "current"])
    assert "has no generations" in out, f"the generation route was not refused: {out}"
    assert not (tmp_path / "x.db").exists(), "the refused command still created the store"


def _tables(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    finally:
        conn.close()


def test_p5_current_never_writes_a_store(tmp_path: Path) -> None:
    """BUG-001 (P1). Red: `provenance current` before this fix opened a `LiteStore` and a
    `LiteFactLedger`, which created a missing file and wrote the lite schema and the fact tables
    into an empty or foreign SQLite file (pinning a tenant and a width), then exited 0."""
    missing = tmp_path / "absent" / "new.db"
    out = _run(["--embedder", "hashing", "--dsn", _dsn(missing), "provenance", "current"])
    assert "EXIT" in out and "does not exist" in out, out
    assert not missing.exists(), "provenance current created a store"
    empty = tmp_path / "empty.db"
    empty.write_bytes(b"")
    foreign = tmp_path / "foreign.db"
    conn = sqlite3.connect(foreign)
    conn.execute("CREATE TABLE notes (x TEXT)")
    conn.commit()
    conn.close()
    for path in (empty, foreign):
        before = path.read_bytes()
        out = _run(["--embedder", "hashing", "--dsn", _dsn(path), "provenance", "current"])
        assert "EXIT" in out and "not a lite store" in out, out
        assert path.read_bytes() == before, f"provenance current wrote into {path.name}"
    plain = tmp_path / "plain.db"
    LiteStore(plain, dim=7).close()
    listed = json.loads(_run(["--embedder", "hashing", "--dsn", _dsn(plain), "provenance", "current"]))
    assert listed["facts"] == [], listed
    assert "recall_fact_ledger_events" not in _tables(plain), "a read created the fact tables"


def test_p6_the_width_comes_from_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """BUG-002, PERF-001 and PERF-002. Red: the code before this fix built the embedder for the
    width, so `current` on a store of another width died with a `LiteStoreError` traceback (and
    paid for a model load or a billed probe), and `apply` built the embedder twice."""
    store = _calibrated_store(tmp_path)
    store.close()
    built: list[str] = []

    def _counting(*_a: object, **_k: object) -> ContentWordEmbedder:
        built.append("embedder")
        return ContentWordEmbedder()

    monkeypatch.setattr("recall.cli_commands._shared._make_embedder", _counting)
    base = ["--dsn", _dsn(tmp_path / "memory.db")]
    out = _run([*base, "provenance", "current"])
    assert out.lstrip().startswith("{") and json.loads(out)["facts"] == [], out
    assert built == [], f"provenance current built an embedder {len(built)} time(s)"
    other = _run([*base, "--tenant", "other", "provenance", "current"])
    assert other.lstrip().startswith("{") and json.loads(other)["facts"] == [], f"another tenant was not an empty listing: {other}"
    (tmp_path / "claim.json").write_text(json.dumps(TEA_CLAIM), encoding="utf-8")
    one_card = card("default", TEA, "chunk-tea", "user-drink.md").to_payload()
    (tmp_path / "cards.json").write_text(json.dumps([one_card]), encoding="utf-8")
    applied = _run([*base, "provenance", "apply", "--claim", str(tmp_path / "claim.json"),
                    "--cards", str(tmp_path / "cards.json"), "--request-id", "r9",
                    "--generation", "lite-0000000000000000"])
    assert "EXIT" in applied, applied
    assert built == ["embedder"], f"provenance apply built the embedder {len(built)} time(s)"
    monkeypatch.setattr("recall.cli_commands._shared._make_embedder", lambda *_a, **_k: SimpleNamespace(dim=7))
    narrow = _run([*base, "provenance", "apply", "--claim", str(tmp_path / "claim.json"),
                   "--cards", str(tmp_path / "cards.json"), "--request-id", "r9", "--generation", "g"])
    assert "EXIT" in narrow and "width" in narrow and "RAISED" not in narrow, f"a width mismatch was not refused by name: {narrow}"


def test_p7_current_cites_every_memo_that_states_a_fact(tmp_path: Path) -> None:
    """Node tests/test_lite_cli_provenance.py::test_p7_current_cites_every_memo_that_states_a_fact.

    A fact stated by a second memo is recorded DUPLICATE with that memo's card, and
    `recall_current_facts` cites both memos through `live_cards` (PR 982). `provenance current`
    printed the APPLIED event's own cards, so the memo that restated the fact was missing, and the
    two surfaces disagreed about one ledger.
    Red against master `e5d87caba` (`_cmd_provenance` listing `event.evidence_cards`): fails on
    "the restating memo is not cited".
    """
    tenant = "cli-restated"
    lite = LiteStore(tmp_path / "restated.db", dim=64, tenant=tenant)
    cards_store, ledger = LiteEvidenceCardStore(lite), LiteFactLedger(lite)
    first = card(tenant, TEA, "chunk-tea", "tea.md")
    again = card(tenant, TEA, "chunk-tea-again", "tea-again.md")
    cards_store.put((first, again))
    codes = [
        ProvenanceController(
            tenant_id=tenant, generation_id=GEN, cards=cards_store, ledger=ledger,
            source_digest_for=lambda _c: "digest", now=lambda: NOW, writer="restated",
        ).apply_fact(FactApplicationRequest(TEA, (evidence.card_id,), rid)).code
        for evidence, rid in ((first, "r1"), (again, "r2"))
    ]
    assert codes == [DecisionCode.APPLIED, DecisionCode.DUPLICATE], codes
    lite.close()
    as_of = (NOW + timedelta(hours=1)).isoformat()
    listed = json.loads(_run(["--embedder", "hashing", "--dsn", _dsn(tmp_path / "restated.db"),
                              "--tenant", tenant, "provenance", "current", "--as-of", as_of]))
    [fact] = listed["facts"]
    assert set(fact["evidence_card_ids"]) == {first.card_id, again.card_id}, (
        f"the restating memo is not cited: {fact}"
    )
    assert fact["sources"] == ["tea-again.md", "tea.md"], fact
    assert listed["served_state"] == "unchecked", listed


def test_p8_both_listings_show_what_a_withdrawn_memo_had_superseded(tmp_path: Path) -> None:
    """Node tests/test_lite_cli_provenance.py::test_p8_both_listings_show_what_a_withdrawn_memo_had_superseded.

    Withdrawal changes what is listed only through the projections both surfaces share
    (`current_fact_listing`: the materialized view, `project_current`, `live_cards`), so the CLI and
    the MCP tool must agree after one. Coffee's memo superseded tea's and is withdrawn: both list
    tea, neither lists coffee.
    Red, mutation of `fact_supersession` (recall/provenance_controller.py) counting a withdrawn
    successor's own window (`if holder is None:` made `if True:`): both list nothing, and it fails
    on "provenance current did not list what the withdrawn memo had superseded".
    """
    from recall.types import Chunk
    from recall.memory_lifecycle import withdraw_memory
    from recall.application.provenance import current_facts_memory

    tenant = "cli-withdrawn"
    lite = LiteStore(tmp_path / "withdrawn.db", dim=64, tenant=tenant)
    lite.upsert(
        [Chunk(f"chunk-{name}", f"/notes/{name}", f"text of {name}", {"file": name}) for name in ("tea.md", "coffee.md")],
        [[1.0] + [0.0] * 63, [0.0, 1.0] + [0.0] * 62],
    )
    cards_store, ledger = LiteEvidenceCardStore(lite), LiteFactLedger(lite)
    tea = card(tenant, TEA, "chunk-tea.md", "tea.md")
    coffee = card(tenant, COFFEE, "chunk-coffee.md", "coffee.md", links=("tea.md",))
    cards_store.put((tea, coffee))
    codes = [
        ProvenanceController(
            tenant_id=tenant, generation_id=GEN, cards=cards_store, ledger=ledger,
            source_digest_for=lambda _c: "digest", now=lambda: NOW, writer="withdrawn",
        ).apply_fact(FactApplicationRequest(fact, (evidence.card_id,), rid)).code
        for fact, evidence, rid in ((TEA, tea, "r1"), (COFFEE, coffee, "r2"))
    ]
    assert codes == [DecisionCode.APPLIED, DecisionCode.APPLIED], codes
    assert withdraw_memory(lite, ["coffee.md"]).facts_withdrawn == 1
    mcp = sorted(str(item["fact"]["object"]) for item in current_facts_memory(lite)["facts"])  # type: ignore[index, union-attr]
    lite.close()

    as_of = (NOW + timedelta(hours=1)).isoformat()
    listed = json.loads(_run(["--embedder", "hashing", "--dsn", _dsn(tmp_path / "withdrawn.db"),
                              "--tenant", tenant, "provenance", "current", "--as-of", as_of]))
    cli = sorted(str(fact["fact"]["object"]) for fact in listed["facts"])
    assert cli == ["tea"], f"provenance current did not list what the withdrawn memo had superseded: {listed}"
    assert mcp == cli, f"the two listings disagree after a withdrawal: mcp {mcp}, cli {cli}"


def test_p9_erase_reports_a_blocked_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P9. Red against master 04baa1cb2, whose `_erase` printed its counts and never read
    `erase_checkpoint_blocked`: "provenance erase did not say the erased bytes may stay in the
    write-ahead log". The blocking itself is `tests/test_lite_cca_hunt2_fixes.py::test_k4_a_blocked_erase_checkpoint_is_reported`;
    here `checkpoint` reports it blocked."""
    store = _calibrated_store(tmp_path)
    embedder = ContentWordEmbedder()
    retrieval = _retrieve_trusted(
        store, embedder, "user drink tea", source=None, k=5, calibration=None, policy=None
    )
    cards = cards_from_trusted_result(retrieval.result)
    register_evidence_cards(cards, store=store)
    (tmp_path / "cards.json").write_text(json.dumps([c.to_payload() for c in cards]), encoding="utf-8")
    (tmp_path / "claim.json").write_text(json.dumps(TEA_CLAIM), encoding="utf-8")
    monkeypatch.setattr("recall.cli_commands._shared._make_embedder", lambda *_a, **_k: ContentWordEmbedder())
    base = ["--dsn", _dsn(tmp_path / "memory.db")]
    applied = json.loads(_run([*base, "provenance", "apply", "--claim", str(tmp_path / "claim.json"),
                               "--cards", str(tmp_path / "cards.json"), "--request-id", "r1",
                               "--generation", store.generation_id]))
    assert applied["allowed"] is True, applied
    store.close()

    monkeypatch.setattr(LiteStore, "checkpoint", lambda self: False)
    erased = json.loads(_run([*base, "provenance", "erase", "--yes"]))
    assert erased["facts_redacted"] >= 1, erased
    warning = erased.get("warning", "")
    assert "write-ahead log" in warning, (
        f"provenance erase did not say the erased bytes may stay in the write-ahead log: {erased}"
    )
    assert "recall provenance erase --yes --vacuum" in warning, warning
    # Control: an erase whose checkpoint completed says nothing more.
    monkeypatch.setattr(LiteStore, "checkpoint", lambda self: True)
    assert "warning" not in json.loads(_run([*base, "provenance", "erase", "--yes"]))


def test_erase_reports_the_committed_receipt_when_explicit_vacuum_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#lite-provenance-erase-receipt-survives-vacuum-failure"""
    from recall.fact_redaction import LiteFactRedactor

    path = tmp_path / "memory.db"
    with LiteStore(path, dim=DIM) as store:
        _seed(LiteEvidenceCardStore(store), LiteFactLedger(store), store.tenant)
        expected = LiteFactRedactor(store).preview().facts_redacted
    assert expected > 0

    vacuum_attempts = []

    def blocked_vacuum(store: LiteStore) -> None:
        vacuum_attempts.append(store.path)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(LiteStore, "vacuum", blocked_vacuum)
    output = _run(["--dsn", _dsn(path), "provenance", "erase", "--yes", "--vacuum"]).lstrip()
    assert vacuum_attempts == [path]
    with LiteStore(path, dim=DIM) as store:
        assert LiteFactRedactor(store).preview().facts_redacted == 0
    assert output.startswith("{"), f"the committed erase did not emit a receipt: {output}"
    receipt, _ = json.JSONDecoder().raw_decode(output)
    assert receipt["dry_run"] is False
    assert receipt["facts_redacted"] == expected
    assert receipt["redaction_id"]
    assert "VACUUM" in receipt["warning"]
    assert "could not" in receipt["warning"] or "failed" in receipt["warning"]


def test_erase_reaches_an_outbox_in_a_file_without_a_ledger(tmp_path: Path) -> None:
    """red_proofs.toml#lite-provenance-erase-needs-a-ledger-table"""
    path = tmp_path / "memory.db"
    with LiteStore(tmp_path / "facts.db", dim=DIM) as facts:
        ledger = LiteFactLedger(facts)
        _seed(LiteEvidenceCardStore(facts), ledger, facts.tenant)
        event = ledger.events[0]
    with LiteStore(path, dim=DIM) as store, SQLiteMaterializationOutbox(str(path), tenant_id=store.tenant) as outbox:
        outbox.enqueue(event)
        assert outbox.status(event.event_id) == "pending"

    _run(["--dsn", _dsn(path), "provenance", "erase", "--yes"])

    with SQLiteMaterializationOutbox(str(path), tenant_id=event.tenant_id) as outbox:
        left = outbox.status(event.event_id)
    assert left is None, f"the tenant erase left a queued event: {left}"
