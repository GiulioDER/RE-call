"""`forget_memory` and `withdraw_memory` with `exact=True`: the names given are the stored addresses of ONE memory.

A memo on disk can be stored under more than one full address (its path in a table an upgrade adopted, its
`file://` URI in a generation), and another memory can carry one of those addresses as its `file`. So:

- E1 an address matches a stored `source` only, never the `file` of another memory.
- E2 every address the store holds goes, rows and facts, whether it still has rows or only records.
- E3 which addresses are held is decided under the erasure lock, not before it.
- E4 an address the store does not hold neither refuses the call nor is recorded as erased; with none held, the
  first one stands for the memory.
- E5 one held address the source policy denies refuses the whole call.
- E6 the memory is not found only when no address has a row, a waiting removal or, in a withdrawal, a record of
  what it superseded. A build's manifest goes on listing an erased address, so that alone is not "found".
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call
from uuid import uuid4

import psycopg
import pytest

from recall import memory_lifecycle
from recall.chunk_records import PRUNE_SOURCE_CHUNKS
from recall.generation_repository import GenerationRepository
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore
from recall.memory_lifecycle import ErasureNotAuthorized, ErasurePreflightRefused, forget_memory, withdraw_memory
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import DecisionCode, FactApplicationRequest, ProvenanceController
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.store import PgVectorStore
from recall.types import AtomicFact, Chunk
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.test_assistant_postgres import promote_local
from tests.test_erasure_by_file_name import ERASERS, SUPERSEDES
from tests.test_erasure_of_held_memos import _held as _waiting
from tests.test_erasure_of_held_memos import _index_as_an_agent
from tests.test_fact_application_lock_cca import _erasure_lock, _run_while_held
from tests.test_fact_redaction import CITY, Backend, _holds
from tests.test_generations import _Embedder, manager as manager  # noqa: F401  # `manager` is a fixture
from tests.test_stated_facts_postgres import DOOR, body, served

KEY = "memos/note-0001.md"
OTHER, SECOND = "tool:17", "tool:18"
COLOUR, WALNUT = "The meeting room is painted blue.", "The walnut cake needs an oven."
DIM = _Embedder(1).dim


def kinds(*names: str) -> Any:
    """Run a test on these kinds of store."""
    return pytest.mark.parametrize(
        "memory", [name if name == "lite" else pytest.param(name, marks=requires_db) for name in names], indirect=True
    )


ALL = kinds("lite", "legacy", "generation")


class Memory:
    """A store of one kind and one memo of the folder `memos`, with the two full addresses the memo can have."""

    def __init__(self, kind: str, store: Any, root: Path, generations: Any = None) -> None:
        self.kind, self.store, self.root, self.generations, self.version = kind, store, root, generations, 0
        self.path = root / KEY
        self.by_path, self.by_uri = str(self.path), self.path.as_uri()
        self.addresses = [self.by_path, self.by_uri]
        self.source = self.by_uri if kind == "generation" else self.by_path
        cards = LiteEvidenceCardStore(store) if kind == "lite" else PostgresEvidenceCardStore(
            TEST_DSN, tenant_id=store.tenant)
        self.facts = Backend("lite" if kind == "lite" else "pg", store, store.tenant, cards)

    def sql(self, statement: str, *values: Any) -> int:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (self.store.tenant,))
            return int(conn.execute(statement, values).rowcount)

    def place(self, source: str, text: str = WALNUT, **metadata: str) -> str:
        """One row stored under `source`; on a generation store, in the table an upgrade adopted. Its chunk id."""
        chunk = f"placed-{uuid4().hex[:12]}"
        if self.kind == "lite":
            self.store.upsert([Chunk(chunk, source, text, dict(metadata))], [[1.0] + [0.0] * (DIM - 1)])
            return chunk
        table = "chunks" if self.kind == "generation" else self.store.table
        self.sql(
            f"INSERT INTO {table} (tenant_id, id, source, text, embedding, metadata) VALUES (%s, %s, %s, %s, %s, %s)",
            self.store.tenant, chunk, source, text, "[" + ",".join(["0.0"] * (DIM - 1)) + ",1.0]",
            json.dumps(metadata),
        )
        return chunk

    def build(self, memo: bytes | None) -> None:
        """Promote a generation of the garden note and, unless None, of the memo."""
        self.version += 1
        (self.root / "garden.md").write_text(f"# Garden\n\nThe pond is {self.version} m deep.\n", encoding="utf-8")
        if memo is not None:
            self.path.write_bytes(memo)
        names = ["garden.md", *([KEY] if memo is not None else [])]
        promote_local(self.generations, self.root, names, f"build-v{self.version}")

    def remember(self, **metadata: str) -> None:
        """Store the memo as this kind does: a row under its path, or a build's row under its `file://` URI."""
        if self.kind != "generation":
            self.place(self.source, COLOUR, file=KEY, **metadata)
            return
        self.build(body(text=COLOUR, **{k: v for k, v in metadata.items() if k == "supersedes"}))
        self.sql(
            "UPDATE recall_chunks_v1 SET metadata = metadata || %s::jsonb WHERE tenant_id = %s AND source_uri = %s",
            json.dumps(metadata), self.store.tenant, self.source,
        )

    def cite(self, chunk: str, fact: AtomicFact) -> None:
        card = evidence_card(fact, tenant=self.store.tenant, generation="exact", chunk=chunk, source=KEY)
        self.facts.cards.put((card,))
        assert ProvenanceController(
            tenant_id=self.store.tenant, generation_id="exact", cards=self.facts.cards, ledger=self.facts.ledger(),
            source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="exact-test",
        ).apply_fact(FactApplicationRequest(fact, (card.card_id,), f"apply-{chunk}")).code == DecisionCode.APPLIED

    def stored(self, *sources: str) -> list[bool]:
        return [bool(self.store.texts_for_sources([source])) for source in sources]

    def marks(self) -> int:
        """How often the store was told that the memo is erased for good."""
        if self.kind == "lite":
            return len(self.store.forgotten_sources(self.addresses))
        if self.kind == "legacy":
            return 0
        return self.sql("SELECT 1 FROM recall_source_tombstones WHERE tenant_id = %s AND source_uri = ANY(%s)",
                        self.store.tenant, self.addresses)

    def keeps(self, value: object) -> bool:
        """Whether a row of the tenant's fact ledger, evidence cards or receipts still holds `value`."""
        return any(_holds(str(value), text) for text in self.facts.rows())


@pytest.fixture
def memory(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Memory]:
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    root = tmp_path / "notes"
    (root / "memos").mkdir(parents=True)
    tenant, generations, store = f"exact-{uuid4().hex}", None, None
    if request.param == "lite":
        store = LiteStore(tmp_path / "store.db", dim=DIM, tenant=tenant)
    elif request.param == "legacy":
        table = request.getfixturevalue("make_store")(DIM).table
        store = PgVectorStore(TEST_DSN, dim=DIM, table=table, tenant=tenant)
    else:
        generations = request.getfixturevalue("manager")
        store = served(generations)
    made = Memory(request.param, store, root, generations)
    if generations is not None:
        made.build(None)
    yield made
    store.close()


def _exact(erase: Callable[..., Any], memory: Memory, addresses: list[str] | None = None, **options: Any) -> Any:
    """What `erase` answers for the memo's addresses, or the refusal it raised before it wrote anything."""
    try:
        return erase(memory.store, memory.addresses if addresses is None else addresses, exact=True, **options)
    except ErasurePreflightRefused as refused:
        return refused


def _answer(result: Any) -> tuple[Any, ...]:
    """`(chunks removed, addresses found, addresses not found)`, or the words of a refusal."""
    if isinstance(result, Exception):
        return (f"refused: {result}",)
    found = result.sources_removed if hasattr(result, "sources_removed") else result.sources_withdrawn
    return result.chunks_removed, found, result.sources_not_found


def _allowed(memory: Memory, prefix: str) -> dict[str, Any]:
    """A policy that lets the caller erase what is filed under `prefix`, and that caller."""
    rule = SourceRule(prefix, principals=frozenset({"local"}), purposes=frozenset({"erasure"}))
    return {
        "security_policy": SourceSecurityPolicy((rule,)),
        "security_context": AccessContext("local", memory.store.tenant, purpose="erasure"),
    }


@ALL
@ERASERS
def test_an_exact_erasure_leaves_a_memory_filed_under_the_address(memory: Memory, erase: Callable[..., Any]) -> None:
    """E1, with no row of the memo. red_proofs.toml#exact-erasure-reads-addresses-as-names"""
    memory.place(OTHER, file=memory.by_path)
    memory.place(SECOND, file=memory.by_uri)
    answer = _answer(_exact(erase, memory))
    assert memory.stored(OTHER, SECOND) == [True, True], f"a memory filed under the address was erased: {answer}"
    assert answer == (0, [], [memory.by_path])


@ALL
@ERASERS
def test_an_exact_erasure_takes_every_address_that_holds_the_memory(
    memory: Memory, erase: Callable[..., Any]
) -> None:
    """E2. red_proofs.toml#exact-erasure-takes-one-address"""
    memory.remember()
    memory.place(memory.by_uri if memory.source == memory.by_path else memory.by_path)
    memory.place(OTHER, file=KEY)
    assert memory.stored(*memory.addresses) == [True, True], "the memo is not stored under both addresses"
    answer = _answer(_exact(erase, memory))
    assert memory.stored(*memory.addresses, OTHER) == [False, False, True], answer
    assert answer == (2, memory.addresses, [])


@kinds("generation")
@ERASERS
def test_the_facts_recorded_under_the_other_address_go_too(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, erase: Callable[..., Any]
) -> None:
    """E2 for a memo with a row at its path and, at its URI, only what cleaning up a build recorded.
    red_proofs.toml#exact-erasure-forgets-the-recorded-addresses"""
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", memory.path.parent.as_uri())
    memory.build(body([DOOR]))
    memory.build(None)
    memory.build(None)
    later = datetime.now(UTC) + timedelta(minutes=1)
    assert memory.generations.gc(now=later, retention_days=0, retain_previous=0), "no build was cleaned up"
    memory.place(memory.by_path)
    assert memory.stored(*memory.addresses) == [True, False] and memory.keeps(DOOR["object"]), "not the state meant"

    answer = _answer(_exact(erase, memory))
    assert not memory.keeps(DOOR["object"]), f"the value stated under the other address is left: {answer}"
    assert (memory.stored(memory.by_path), answer) == ([False], (1, [memory.by_path], []))


@ALL
@ERASERS
def test_each_held_address_is_recorded_as_erased(memory: Memory, erase: Callable[..., Any]) -> None:
    """E2 for an address with a removal record alone, which no fact cites and another memory is filed under: the
    record that answers a later receipt for it is written.
    red_proofs.toml#exact-erasure-passes-over-an-address-with-no-row"""
    memory.place(memory.by_path)
    memory.place(OTHER, file=memory.by_uri)
    removal = {"chunk_ids": ["older"], "names": [KEY], "aliases": [KEY]}
    memory.store.append_audit_event(PRUNE_SOURCE_CHUNKS, removal, source_uri=memory.by_uri)
    answer = _answer(_exact(erase, memory))
    assert memory.store.forgotten_source_aliases([memory.by_uri]) != set(), f"nothing says it was erased: {answer}"
    assert memory.stored(memory.by_path, OTHER) == [False, True], answer


@kinds("generation")
@ERASERS
def test_a_repeat_after_a_cut_between_two_addresses_finishes_the_facts(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, erase: Callable[..., Any]
) -> None:
    """E2 for an erasure that stopped once the rows of the first address were gone.
    red_proofs.toml#exact-erasure-forgets-the-recorded-addresses"""
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", memory.path.parent.as_uri())
    memory.build(body([DOOR]))
    memory.cite(memory.place(memory.by_path, file=KEY), CITY)
    assert memory.keeps(DOOR["object"]) and memory.keeps(CITY.object), "a value is not in the ledger"
    forget, asked = GenerationRepository.forget, list[str]()

    def cut(self: GenerationRepository, source: str, **options: Any) -> Any:
        asked.append(source)
        if len(asked) == 2:
            raise OSError("the connection was lost")
        return forget(self, source, **options)

    with monkeypatch.context() as patched:
        patched.setattr(GenerationRepository, "forget", cut)
        with pytest.raises(OSError, match="connection was lost"):
            _exact(erase, memory)
    assert asked == memory.addresses and memory.stored(*memory.addresses) == [False, True], "not cut between the two"
    assert memory.keeps(DOOR["object"]) and memory.keeps(CITY.object), "nothing was left for the repeat"

    answer = _answer(_exact(erase, memory))
    left = [value for value in (DOOR["object"], CITY.object) if memory.keeps(value)]
    assert (left, memory.stored(*memory.addresses)) == ([], [False, False]), answer
    assert answer == (1, [memory.by_uri], [])


@kinds("legacy", "generation")
@ERASERS
def test_a_row_stored_while_the_erasure_waits_is_erased(memory: Memory, erase: Callable[..., Any]) -> None:
    """E3 for the address the memo did not have when the call began.
    red_proofs.toml#exact-forget-decides-before-the-lock
    red_proofs.toml#exact-withdrawal-decides-before-the-lock"""

    def arrives() -> bool:
        memory.place(memory.by_uri)
        return True

    _seen, result = _run_while_held(
        _erasure_lock, memory.store.tenant, lambda: _exact(erase, memory), arrives, held_s=0.0
    )
    assert memory.stored(memory.by_uri) == [False], f"the row that arrived is left: {_answer(result)}"
    assert _answer(result) == (1, [memory.by_uri], [])


@ALL
@ERASERS
def test_an_unknown_address_is_not_a_reason_to_refuse(memory: Memory, erase: Callable[..., Any]) -> None:
    """E4 for a policy written on file names, which matches no full address.
    red_proofs.toml#exact-erasure-asks-the-policy-about-unknown-addresses"""
    caller = _allowed(memory, "memos")
    memory.remember(security_policy_digest=caller["security_policy"].digest)
    answer = _answer(_exact(erase, memory, **caller))
    assert answer == (1, [memory.source], []), "a caller the policy allows did not erase the memo"
    assert memory.stored(memory.source) == [False]


def _cleanup_probe(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    cleanup = Mock()
    cleanup.outbox.return_value = 0
    cleanup.graph.return_value = (0, [])
    control_plane = Mock()
    control_plane.erasure_session.return_value = nullcontext(cleanup.outbox)
    monkeypatch.setattr(memory_lifecycle, "_erase_compiled_graph", cleanup.graph)
    return cleanup, control_plane


@kinds("lite")
@ERASERS
def test_exact_erasure_sends_authorized_addresses_to_cleanup(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, erase: Callable[..., Any]
) -> None:
    """An authorized exact erasure passes the approved address to both cleanup steps."""
    caller = _allowed(memory, "memos")
    memory.remember(security_policy_digest=caller["security_policy"].digest)
    unrelated = memory.place(OTHER, file=KEY)
    cleanup, control_plane = _cleanup_probe(monkeypatch)

    answer = _answer(_exact(erase, memory, control_plane=control_plane, **caller))

    assert answer == (1, [memory.source], [])
    assert [chunk.id for chunk in memory.store.iter_chunks()] == [unrelated]
    assert cleanup.mock_calls == [
        call.outbox([memory.source]),
        call.graph(memory.store, [memory.source]),
    ]


@kinds("lite")
@ERASERS
def test_exact_erasure_policy_refusal_leaves_data_unchanged(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, erase: Callable[..., Any]
) -> None:
    """A caller without erasure permission sees only the submitted address and starts no cleanup."""
    policy = _allowed(memory, "memos")["security_policy"]
    caller = AccessContext("reader", memory.store.tenant, purpose="erasure")
    memory.path.write_text(COLOUR, encoding="utf-8")
    memory.remember(security_policy_digest=policy.digest)
    memory.place(str(memory.root / "other.md"))
    memo_chunk = next(chunk.id for chunk in memory.store.iter_chunks() if chunk.source == memory.source)
    memory.cite(memo_chunk, CITY)
    assert memory.facts.rows(), "the fact fixture was not stored"
    cleanup, control_plane = _cleanup_probe(monkeypatch)

    def state() -> tuple[bytes, tuple[Chunk, ...], list[str], int]:
        return (
            memory.path.read_bytes(), tuple(memory.store.iter_chunks()), sorted(memory.facts.rows()), memory.marks()
        )

    before = state()
    result = _exact(
        erase, memory, [memory.source], control_plane=control_plane, security_policy=policy, security_context=caller
    )

    assert isinstance(result, ErasureNotAuthorized)
    assert str(result) == f"source {memory.source!r} is not authorized for erasure"
    assert state() == before
    assert cleanup.mock_calls == []
    control_plane.erasure_session.assert_not_called()


@kinds("generation")
@ERASERS
def test_a_known_address_the_policy_denies_refuses_the_whole_call(memory: Memory, erase: Callable[..., Any]) -> None:
    """E5 for a row at the memo's path that carries no file name, beside a row the policy allows.
    red_proofs.toml#exact-erasure-takes-one-address"""
    caller = _allowed(memory, "memos")
    digest = caller["security_policy"].digest
    memory.remember(security_policy_digest=digest)
    memory.place(memory.by_path, security_policy_digest=digest)
    result = _exact(erase, memory, **caller)
    assert isinstance(result, ErasureNotAuthorized), f"the denied address was passed over: {_answer(result)}"
    assert memory.stored(*memory.addresses) == [True, True], "a refused erasure erased a row"


@ALL
@ERASERS
@pytest.mark.parametrize("allowed", [True, False], ids=["allowed", "denied"])
def test_with_no_address_held_the_policy_decides_the_first(
    memory: Memory, erase: Callable[..., Any], allowed: bool
) -> None:
    """E4. red_proofs.toml#exact-erasure-asks-the-policy-about-unknown-addresses
    red_proofs.toml#exact-erasure-asks-no-policy-when-nothing-is-held"""
    result = _exact(erase, memory, **_allowed(memory, str(memory.path.parent) if allowed else "memos"))
    if allowed:
        assert _answer(result) == (0, [], [memory.by_path])
    else:
        assert isinstance(result, ErasureNotAuthorized), f"the policy was not asked: {_answer(result)}"


@ALL
def test_an_exact_withdrawal_gives_back_what_the_memo_replaced(memory: Memory) -> None:
    """E1 in a withdrawal, beside a memory filed under the memo's address.
    red_proofs.toml#exact-erasure-reads-addresses-as-names"""
    if memory.kind != "generation":
        memory.place("/elsewhere/garden.md", file="garden.md")
    memory.remember(supersedes="garden.md")
    memory.place(OTHER, file=memory.source)
    assert memory.store.supersession_graph().successor("garden.md") == KEY, "the memo replaced nothing"
    answer = _answer(_exact(withdraw_memory, memory))
    assert memory.store.supersession_graph().successor("garden.md") is None, f"it is still replaced: {answer}"
    assert (memory.stored(memory.source, OTHER), answer) == ([False, True], (1, [memory.source], []))


@ALL
def test_a_withdrawal_of_a_forgotten_memo_finds_its_record(memory: Memory) -> None:
    """E6 for a memo with no row whose record still retires what it superseded.
    red_proofs.toml#exact-withdrawal-does-not-find-a-record"""
    if memory.kind != "generation":
        memory.place("/elsewhere/garden.md", file="garden.md")
    memory.remember(supersedes="garden.md")
    assert _answer(_exact(forget_memory, memory)) == (1, [memory.source], [])
    assert memory.store.supersession_graph().successor("garden.md") == KEY, "the forget gave the garden note back"
    assert _answer(_exact(withdraw_memory, memory)) == (0, [memory.source], [])
    assert memory.store.supersession_graph().successor("garden.md") is None


@kinds("generation")
@ERASERS
def test_an_address_only_a_build_lists_is_tombstoned_and_not_reported_found(
    memory: Memory, erase: Callable[..., Any]
) -> None:
    """E6 for an address that a build's manifest lists and no row holds: no later build may store it, and nothing
    is reported erased. red_proofs.toml#exact-erasure-reports-a-manifest-entry-as-found
    red_proofs.toml#exact-erasure-passes-over-an-address-with-no-row"""
    memory.remember()
    statement = "DELETE FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s"
    assert memory.sql(statement, memory.store.tenant, memory.by_uri) == 1
    assert memory.store.sources_for_identifiers([memory.by_uri]) == {memory.by_uri: [memory.by_uri]}
    answer = _answer(_exact(erase, memory))
    assert answer == (0, [], [memory.by_uri]), "an address with no row is reported erased"
    tombstones = "SELECT 1 FROM recall_source_tombstones WHERE tenant_id = %s AND source_uri = %s"
    assert memory.sql(tombstones, memory.store.tenant, memory.by_uri) > 0, "a later build may store the memo again"


@ALL
@ERASERS
def test_an_erasure_that_finds_nothing_records_nothing(memory: Memory, erase: Callable[..., Any]) -> None:
    """E4: a permanent record of an erasure would refuse every later receipt that names the memo.
    red_proofs.toml#exact-erasure-records-an-address-never-held"""
    answer = _answer(_exact(erase, memory))
    recorded = memory.store.forgotten_source_aliases(memory.addresses)
    assert (recorded, memory.store.latest_source_records(memory.addresses)) == (set(), {}), answer
    assert answer == (0, [], [memory.by_path])


@ALL
@ERASERS
def test_a_memory_with_a_record_alone_is_not_recorded_as_erased(memory: Memory, erase: Callable[..., Any]) -> None:
    """E4 for a memo whose only trace is the record of an older removal: nothing is found, and nothing written.
    red_proofs.toml#exact-erasure-marks-a-memory-it-did-not-find"""
    removal = {"chunk_ids": ["older"], "names": [KEY], "aliases": [KEY]}
    memory.store.append_audit_event(PRUNE_SOURCE_CHUNKS, removal, source_uri=memory.source)
    before = memory.store.forgotten_source_aliases(memory.addresses), memory.marks()
    answer = _answer(_exact(erase, memory))
    after = memory.store.forgotten_source_aliases(memory.addresses), memory.marks()
    assert after == before, f"an erasure that found nothing was recorded: {answer}"
    assert answer == (0, [], [memory.source])


@ALL
@ERASERS
def test_a_repeat_after_a_failed_fact_step_finishes_the_facts(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, erase: Callable[..., Any]
) -> None:
    """E2 for a memo whose rows went while the fact step failed.
    red_proofs.toml#exact-erasure-forgets-the-recorded-addresses"""
    memory.cite(memory.place(memory.by_uri, file=KEY), CITY)
    with monkeypatch.context() as patched:
        patched.setattr(memory_lifecycle, "_erase_facts", lambda *_a: (-1, -1))
        first = _answer(_exact(erase, memory))
    assert (memory.stored(memory.by_uri), memory.keeps(CITY.object)) == ([False], True), f"not cut there: {first}"
    second = _answer(_exact(erase, memory))
    assert not memory.keeps(CITY.object), f"the value is left after the repeat: {second}"


@kinds("lite", "legacy")
@ERASERS
@pytest.mark.parametrize("beside", [True, False], ids=["beside", "alone"])
def test_a_held_removal_is_finished_beside_a_memory_filed_under_the_address(
    memory: Memory, erase: Callable[..., Any], beside: bool
) -> None:
    """E1 and E6 for a memo whose file is gone while what it supersedes waited for a person, with and without that memory.
    red_proofs.toml#exact-erasure-misses-a-waiting-removal"""
    memory.path.write_text(f"{SUPERSEDES}{COLOUR}\n", encoding="utf-8")
    (memory.root / "garden.md").write_text("The garden has a pond.\n", encoding="utf-8")
    _index_as_an_agent(memory.facts, memory.root)
    memory.path.unlink()
    _index_as_an_agent(memory.facts, memory.root)
    assert _waiting(memory.facts, memory.by_path) == ("old.md",), "no removal waits"
    if beside:
        memory.place(OTHER, file=memory.by_path)
    answer = _answer(_exact(erase, memory))
    assert _waiting(memory.facts, memory.by_path) == (), f"the removal still waits: {answer}"
    assert (memory.stored(OTHER), answer) == ([beside], (0, [memory.by_path], []))


@ALL
@ERASERS
def test_a_plain_name_still_finds_a_memory_by_its_file_name(memory: Memory, erase: Callable[..., Any]) -> None:
    """A control for `exact=False`, the default, which this change leaves as it was: green before and after it."""
    memory.place(OTHER, file=memory.by_path)
    memory.place(SECOND, file="notes/cake.md")
    names = [memory.by_path, "notes/cake.md"]
    assert _answer(erase(memory.store, names)) == (2, names, [])
    assert memory.stored(OTHER, SECOND) == [False, False]
