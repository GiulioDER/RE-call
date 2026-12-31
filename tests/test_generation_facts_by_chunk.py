"""On a generation store a removed memo's facts are decided by its chunks, not by the name it shared.

Two memos of one tenant can be stored under one file name: here `memo.md` in two buckets of one manifest.
Every test runs on PostgreSQL, through `recall.memory_lifecycle`, on generations a build wrote.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import psycopg
import pytest

from recall.chunk_records import PRUNE_SOURCE_CHUNKS, RENAME_SOURCE
from recall.fact_ledger import PostgresFactLedger, fact_erasure_lock
from recall.generation_store import GenerationStore
from recall.generation_types import InvalidGenerationTransition
from recall.generations import GenerationManager
from recall.lineage import IndexManifestV1, ManifestObjectV1
from recall.manifest import S3Allowlist, S3ObjectReader
from recall.memory_lifecycle import ErasureRequestInvalid, forget_memory, withdraw_memory
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import DecisionCode, FactApplicationRequest, ProvenanceController
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.store import PgVectorStore
from recall.types import AtomicFact, Chunk
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.test_absent_memo_facts import _S3
from tests.test_generations import _Embedder, _pipeline
from tests.test_generations import manager as manager  # noqa: F401  # the fixture

pytestmark = requires_db

FIRST, SECOND = "s3://team-a/notes/memo.md", "s3://team-b/notes/memo.md"
FILLER = "s3://team-b/other/filler.md"
DOOR = AtomicFact(namespace="memory", subject="user", predicate="door_code", object="4512")
OTHER_DOOR = AtomicFact(namespace="memory", subject="user", predicate="door_code", object="9026")
GATE = AtomicFact(namespace="memory", subject="garden", predicate="gate_code", object="7731")
TEXTS = {FIRST: "The door code is on the fridge.", SECOND: "The garden gate squeaks in winter."}
EDITED = "The door code moved."
#: alice may erase what a build names `memo.md`; the owner may index everything here. No rule matches a URI.
POLICY = SourceSecurityPolicy((
    SourceRule("memo.md", principals=frozenset({"alice", "owner"}), purposes=frozenset({"indexing", "erasure"})),
    SourceRule("filler.md", principals=frozenset({"owner"}), purposes=frozenset({"indexing"})),
))
ERASERS = pytest.mark.parametrize("erase", [forget_memory, withdraw_memory], ids=["forget", "withdraw"])


class Corpus:
    """The generations of one tenant and its fact ledger."""

    def __init__(self, manager: GenerationManager) -> None:
        self.manager = manager
        self.tenant = manager.tenant_id
        self.version = 0
        self.ledger = PostgresFactLedger(TEST_DSN, tenant_id=self.tenant)

    def promote(self, memos: dict[str, str], policy: SourceSecurityPolicy | None = None) -> None:
        """Build under `policy`, validate and promote a generation that holds exactly `memos`, `{uri: text}`."""
        self.version += 1
        data = {uri: text.encode() for uri, text in memos.items()}
        objects = {}
        for uri, body in data.items():
            at = urlsplit(uri)
            objects[(at.netloc, at.path.lstrip("/"), "v1")] = body
        manifest = IndexManifestV1(self.tenant, f"corpus-v{self.version}", tuple(
            ManifestObjectV1(uri, "v1", "text/markdown", len(body), hashlib.sha256(body).hexdigest())
            for uri, body in sorted(data.items())
        ))
        reader = S3ObjectReader(_S3(objects), S3Allowlist.parse("team-a/,team-b/"))
        generation = self.manager.create(manifest, _pipeline("model-a")).generation_id
        owner = AccessContext("owner", self.tenant, purpose="indexing") if policy else None
        self.manager.build(
            generation, reader, _Embedder(1), lambda text: [text], security_policy=policy, security_context=owner,
        )
        self.manager.validate(generation)
        self.manager.promote(generation, unsafe_development=True)

    def collect_all_but(self, memos: dict[str, str]) -> None:
        """Promote `memos` twice and collect every earlier generation, since gc keeps the previous one."""
        self.promote(memos)
        self.promote({**memos, FILLER: f"Filler {self.version}."})
        assert self.collect(), "gc collected nothing"
        assert self.manager.last_gc_facts_retracted == 0, "gc itself retracted a fact"

    def collect(self) -> tuple[str, ...]:
        later = datetime.now(UTC) + timedelta(minutes=1)
        return self.manager.gc(now=later, retention_days=0, retain_previous=0)

    def apply(self, source: str, fact: AtomicFact) -> DecisionCode:
        """Apply `fact` on the evidence of the memo served as `source`, cited as a search hit names it."""
        with self.store() as store:
            chunk = next(chunk for chunk in store.iter_chunks() if chunk.source == source)
            generation = store.generation_id
        return self.cite(chunk.id, chunk.metadata["file"], fact, generation)

    def cite(self, chunk: str, name: str, fact: AtomicFact, generation: str) -> DecisionCode:
        cards = PostgresEvidenceCardStore(TEST_DSN, tenant_id=self.tenant)
        card = evidence_card(fact, tenant=self.tenant, generation=generation, chunk=chunk, source=name)
        cards.put((card,))
        return ProvenanceController(
            tenant_id=self.tenant, generation_id=generation, cards=cards, ledger=self.ledger,
            source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="by-chunk-test",
        ).apply_fact(FactApplicationRequest(fact, (card.card_id,), f"apply-{chunk}-{fact.object}")).code

    def store(self) -> GenerationStore:
        return GenerationStore(TEST_DSN, 64, tenant=self.tenant)

    def erase(self, erase: Callable[..., Any], *names: str) -> Any:
        with self.store() as store:
            return erase(store, list(names))

    def forget_as(self, user: str, name: str) -> str:
        """What `user` is answered when they forget `name` under `POLICY`."""
        context = AccessContext(user, self.tenant, purpose="erasure")
        with self.store() as store:
            try:
                return forget_memory(store, [name], security_policy=POLICY, security_context=context).message
            except PermissionError as refused:
                return f"REFUSED: {refused}"

    def current(self) -> list[object]:
        """The values the ledger lists, whatever the store serves."""
        return sorted(
            str(event.fact.object) for event in self.ledger.current(tenant_id=self.tenant, now=NOW) if event.fact
        )

    def values(self) -> set[object]:
        """Every value any event of the ledger still holds."""
        return {event.fact.object for event in self.ledger.events if event.fact}

    def renames(self) -> list[tuple[Any, ...]]:
        """`(source, names)` of every rename the audit trail records."""
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (self.tenant,))
            return conn.execute(
                "SELECT source_uri, payload->'names' FROM recall_audit_events WHERE tenant_id = %s AND event_type = %s",
                (self.tenant, RENAME_SOURCE),
            ).fetchall()

    def stored(self) -> dict[str, set[str]]:
        """`{source: names}` of the memos any generation holds."""
        with self.store() as store:
            return store.erasure_subjects([FIRST, SECOND])


@pytest.fixture
def corpus(manager: GenerationManager) -> Corpus:  # noqa: F811  # the parameter is the fixture imported above
    return Corpus(manager)


def _both_served(corpus: Corpus) -> None:
    corpus.promote(TEXTS)
    assert corpus.stored() == {FIRST: {"memo.md"}, SECOND: {"memo.md"}}, "the memos do not share a name"


@ERASERS
def test_an_erased_memo_takes_its_fact_though_a_namesake_is_stored(corpus: Corpus, erase: Callable[..., Any]) -> None:
    """`red_proofs.toml#generation-facts-decided-by-name`."""
    _both_served(corpus)
    assert corpus.apply(FIRST, DOOR) == corpus.apply(SECOND, GATE) == DecisionCode.APPLIED

    answer = corpus.erase(erase, FIRST).message

    assert corpus.current() == ["7731"], f"the fact of the erased memo is still listed: {answer}"
    assert corpus.values() == {"7731"}, "the value of the erased memo is still in the ledger"
    assert corpus.stored() == {SECOND: {"memo.md"}}


def test_the_namesake_may_state_its_own_value_once_the_other_memo_is_erased(corpus: Corpus) -> None:
    """`red_proofs.toml#generation-facts-decided-by-name`."""
    _both_served(corpus)
    assert corpus.apply(FIRST, DOOR) == DecisionCode.APPLIED
    corpus.erase(forget_memory, FIRST)

    assert corpus.apply(SECOND, OTHER_DOOR) == DecisionCode.APPLIED, "an erased value refused the namesake's own"
    assert corpus.current() == ["9026"]


@ERASERS
@pytest.mark.parametrize("text", [TEXTS[SECOND], "The garden gate was oiled."], ids=["unchanged", "edited"])
def test_erasing_a_memo_again_leaves_the_fact_of_a_namesake_since_renamed(
    corpus: Corpus, text: str, erase: Callable[..., Any]
) -> None:
    """The namesake is stored under a longer name, and gc collected every generation that had the short one
    (`red_proofs.toml#generation-facts-decided-by-name`,
    `red_proofs.toml#generation-gc-records-no-chunks`)."""
    _both_served(corpus)
    assert corpus.apply(FIRST, DOOR) == corpus.apply(SECOND, GATE) == DecisionCode.APPLIED
    corpus.erase(erase, FIRST)
    corpus.collect_all_but({SECOND: text, FILLER: "Tulips."})
    assert corpus.stored() == {SECOND: {"notes/memo.md"}}, "the namesake was not renamed"

    answer = corpus.erase(erase, FIRST).message

    assert "7731" in corpus.values(), f"the fact of a memo still stored was erased: {answer}"
    assert corpus.current() == ["7731"]


@ERASERS
def test_a_memo_that_shares_no_name_takes_its_fact(corpus: Corpus, erase: Callable[..., Any]) -> None:
    """The control: this held before chunks decided
    (`red_proofs.toml#generation-chunk-lookup-calls-every-chunk-stored`)."""
    other = "s3://team-b/notes/other.md"
    corpus.promote({FIRST: TEXTS[FIRST], other: TEXTS[SECOND]})
    assert corpus.apply(FIRST, DOOR) == corpus.apply(other, GATE) == DecisionCode.APPLIED

    corpus.erase(erase, "memo.md")

    assert (corpus.current(), corpus.values()) == (["7731"], {"7731"})


@ERASERS
def test_a_name_two_stored_memos_have_is_refused(corpus: Corpus, erase: Callable[..., Any]) -> None:
    """A control for behaviour this file does not change: the name is refused before any fact is read."""
    _both_served(corpus)
    assert corpus.apply(FIRST, DOOR) == DecisionCode.APPLIED

    with pytest.raises(ErasureRequestInvalid, match="'memo.md' is ambiguous"):
        corpus.erase(erase, "memo.md")

    assert corpus.current() == ["4512"]
    assert set(corpus.stored()) == {FIRST, SECOND}


@pytest.mark.parametrize("text", [TEXTS[SECOND], "The garden gate was oiled."], ids=["unchanged", "edited"])
def test_a_name_two_removed_memos_had_erases_neither_fact(corpus: Corpus, text: str) -> None:
    """The first memo left with the generations gc collected, and the second is stored under a longer name. No
    fact cites the second, so only what gc recorded says that it had the name too
    (`red_proofs.toml#generation-facts-decided-by-name`,
    `red_proofs.toml#generation-gc-records-no-chunks`,
    `red_proofs.toml#generation-gc-records-no-lost-name`)."""
    _both_served(corpus)
    assert corpus.apply(FIRST, DOOR) == DecisionCode.APPLIED
    corpus.collect_all_but({SECOND: text, FILLER: "Tulips."})
    assert corpus.stored() == {SECOND: {"notes/memo.md"}}

    answer = corpus.erase(forget_memory, "memo.md").message
    assert corpus.current() == ["4512"], f"a name two memos had erased the fact of one: {answer}"
    assert "repeat with its full source path" in answer

    corpus.erase(forget_memory, FIRST)
    assert corpus.values() == set(), "the memo's own path does not erase its fact"


def test_a_fact_both_memos_state_goes_with_the_second(corpus: Corpus) -> None:
    """`red_proofs.toml#generation-chunk-lookup-calls-every-chunk-stored`."""
    _both_served(corpus)
    assert corpus.apply(FIRST, DOOR) == DecisionCode.APPLIED
    assert corpus.apply(SECOND, DOOR) == DecisionCode.DUPLICATE

    corpus.erase(forget_memory, FIRST)
    assert corpus.current() == ["4512"], "a fact the namesake states was taken back"

    corpus.erase(forget_memory, SECOND)
    assert (corpus.current(), corpus.values()) == ([], set())


def test_an_edited_memo_takes_the_fact_of_its_collected_text(corpus: Corpus) -> None:
    """Its cited chunk went with the generation gc collected, and the namesake keeps the name in use
    (`red_proofs.toml#generation-facts-decided-by-name`,
    `red_proofs.toml#generation-gc-records-no-chunks`)."""
    _both_served(corpus)
    assert corpus.apply(FIRST, DOOR) == corpus.apply(SECOND, GATE) == DecisionCode.APPLIED
    corpus.collect_all_but({**TEXTS, FIRST: EDITED})

    corpus.erase(forget_memory, FIRST)

    assert (corpus.current(), corpus.values()) == (["7731"], {"7731"})


@pytest.mark.parametrize("built", ["under-the-policy", "under-none", "under-none-then-the-policy"])
def test_the_names_gc_recorded_decide_a_path_no_rule_matches(corpus: Corpus, built: str) -> None:
    """Users: alice, allowed `memo.md`, and bob, whom no rule admits. Only an index under a policy vouches for the
    file name of the memo gc removed
    (`red_proofs.toml#generation-gc-records-an-unverified-name`,
    `red_proofs.toml#generation-gc-verifies-names-by-collected-rows`,
    `red_proofs.toml#generation-gc-verifies-no-name`)."""
    corpus.promote({FIRST: TEXTS[FIRST]}, POLICY if built == "under-the-policy" else None)
    assert corpus.apply(FIRST, DOOR) == DecisionCode.APPLIED
    if built == "under-none-then-the-policy":
        corpus.promote({FIRST: EDITED}, POLICY)
        corpus.promote({FIRST: EDITED, FILLER: "Tulips."}, POLICY)
        assert len(corpus.collect()) == 1, "gc did not collect the one generation built under no policy"
    corpus.collect_all_but({SECOND: TEXTS[SECOND]})
    assert corpus.stored().keys() == {SECOND}, "gc left the first memo stored"

    answer = corpus.forget_as("bob", FIRST)
    assert corpus.values() == {"4512"}, answer
    answer = corpus.forget_as("alice", FIRST)
    assert corpus.values() == ({"4512"} if built == "under-none" else set()), answer


def _unchanged_under_no_policy(corpus: Corpus) -> None:
    corpus.promote({FIRST: TEXTS[FIRST]})
    corpus.collect_all_but({FIRST: TEXTS[FIRST]})
    assert corpus.stored() == {FIRST: {"memo.md"}}, "the memo lost its name"


def test_gc_records_no_rename_of_a_memo_that_kept_its_name(corpus: Corpus) -> None:
    """`red_proofs.toml#generation-gc-records-a-name-not-lost`."""
    _unchanged_under_no_policy(corpus)

    assert corpus.renames() == [], "gc recorded a name the memo still has as lost"


def test_gc_records_a_renamed_memo_no_policy_verified_under_its_own_path_too(corpus: Corpus) -> None:
    """`red_proofs.toml#generation-gc-renames-without-the-unverified-marker`."""
    _both_served(corpus)
    corpus.collect_all_but({SECOND: TEXTS[SECOND], FILLER: "Tulips."})
    assert corpus.stored() == {SECOND: {"notes/memo.md"}}, "the memo was not renamed"

    assert corpus.renames() == [(SECOND, ["memo.md", SECOND])], "the record does not say no policy verified the name"


def test_a_memo_unchanged_since_before_the_policy_is_erased_by_its_path(corpus: Corpus) -> None:
    """`red_proofs.toml#generation-gc-records-a-name-not-lost`."""
    _unchanged_under_no_policy(corpus)
    corpus.promote({FIRST: TEXTS[FIRST], FILLER: "Tulips."}, POLICY)
    assert corpus.stored() == {FIRST: {"memo.md"}}, "the build under the policy renamed the memo"

    answer = corpus.forget_as("alice", FIRST)

    assert corpus.stored() == {}, answer


def test_a_memo_only_an_older_generation_holds_takes_its_fact(corpus: Corpus) -> None:
    """`red_proofs.toml#generation-chunk-lookup-reads-the-active-generation`."""
    corpus.promote({FIRST: TEXTS[FIRST]})
    assert corpus.apply(FIRST, DOOR) == DecisionCode.APPLIED
    corpus.promote({SECOND: TEXTS[SECOND]})
    assert corpus.apply(SECOND, GATE) == DecisionCode.APPLIED

    corpus.erase(forget_memory, FIRST)

    assert (corpus.current(), corpus.values()) == (["7731"], {"7731"})


def test_a_memo_only_an_older_generation_holds_is_evidence(corpus: Corpus) -> None:
    """Two buckets never meet in one generation here, and a rollback brings the first memo back
    (`red_proofs.toml#generation-chunk-lookup-calls-every-chunk-stored`)."""
    corpus.promote({FIRST: TEXTS[FIRST]})
    assert corpus.apply(FIRST, DOOR) == DecisionCode.APPLIED
    corpus.promote({SECOND: TEXTS[SECOND]})
    assert corpus.apply(SECOND, DOOR) == DecisionCode.DUPLICATE

    corpus.erase(forget_memory, SECOND)
    assert corpus.current() == ["4512"], "a memo an older generation holds is no longer evidence"

    corpus.erase(forget_memory, FIRST)
    assert (corpus.current(), corpus.values()) == ([], set())


def test_a_memo_of_the_adopted_table_is_told_from_its_namesake(
    corpus: Corpus, make_store: Callable[[int], PgVectorStore]
) -> None:
    """The v0.8 rows a tenant adopted stay beside its generations, and a forget reaches them too
    (`red_proofs.toml#generation-chunk-lookup-skips-the-adopted-table`,
    `red_proofs.toml#generation-facts-decided-by-name`)."""
    adopted = PgVectorStore(TEST_DSN, dim=64, table=make_store(64).table, tenant=corpus.tenant)
    corpus.promote({SECOND: TEXTS[SECOND]})
    old = "/notes/memo.md"
    with adopted, GenerationStore(TEST_DSN, 64, tenant=corpus.tenant, migration_target=adopted.table) as store:
        adopted.upsert([Chunk("adopted-chunk", old, "The old door.", {"file": "memo.md"})], [[1.0] * 64])
        assert corpus.cite("adopted-chunk", "memo.md", DOOR, "legacy") == DecisionCode.APPLIED
        assert corpus.apply(SECOND, GATE) == DecisionCode.APPLIED

        forget_memory(store, [old])
        assert (corpus.current(), corpus.values()) == (["7731"], {"7731"})

        adopted.upsert([Chunk("adopted-chunk", old, "The old door.", {"file": "memo.md"})], [[1.0] * 64])
        assert corpus.cite("adopted-chunk", "memo.md", DOOR, "legacy") == DecisionCode.APPLIED
        forget_memory(store, [SECOND])
        assert (corpus.current(), corpus.values()) == (["4512"], {"4512"})


def _gc_while_locked(corpus: Corpus, monkeypatch: pytest.MonkeyPatch, take: str) -> str:
    """What gc answers while another session holds the tenant's erasure lock, taken with the function `take`.
    Its wait may last 0.3 s; the server ends a wait of 5 s that has no limit of its own."""
    _both_served(corpus)
    corpus.promote({SECOND: TEXTS[SECOND]})
    corpus.promote({SECOND: TEXTS[SECOND], FILLER: "Tulips."})
    monkeypatch.setattr("recall.fact_pg.ERASURE_LOCK_WAIT_S", 0.3)
    ending = psycopg.conninfo.make_conninfo(TEST_DSN, options="-c statement_timeout=5s")
    peer = Corpus(GenerationManager(ending, corpus.tenant, actor="pytest-gc", environment="test"))
    with psycopg.connect(TEST_DSN, autocommit=True) as other:
        other.execute(f"SELECT {take}(hashtextextended(%s, 0))", (fact_erasure_lock(corpus.tenant),))
        try:
            return f"collected {len(peer.collect())}"
        except (InvalidGenerationTransition, psycopg.errors.QueryCanceled) as stopped:
            return str(stopped)
        finally:
            other.execute("SELECT pg_advisory_unlock_all()")


def test_gc_keeps_a_generation_held_while_it_waited(corpus: Corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a server whose transactions read from one snapshot by default
    (`red_proofs.toml#generation-gc-misses-a-hold-placed-while-it-waited`)."""
    _both_served(corpus)
    with corpus.store() as store:
        assert list(store.iter_chunks())
        held = store.generation_id
    corpus.promote({SECOND: TEXTS[SECOND]})
    corpus.promote({SECOND: TEXTS[SECOND], FILLER: "Tulips."})
    snapshot = psycopg.conninfo.make_conninfo(TEST_DSN, options=r"-c default_transaction_isolation=repeatable\ read")
    manager = GenerationManager(snapshot, corpus.tenant, actor="pytest-gc", environment="test")
    wait = manager._wait_for_erasures

    def held_meanwhile(conn: psycopg.Connection) -> None:
        wait(conn)
        corpus.manager.hold(held, "pinned while gc waited")

    monkeypatch.setattr(manager, "_wait_for_erasures", held_meanwhile)

    assert Corpus(manager).collect() == (), "gc collected a generation held while it waited"
    assert FIRST in corpus.stored()


def test_gc_runs_beside_a_fact_application(corpus: Corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    """`red_proofs.toml#generation-gc-shuts-out-a-fact-application`."""
    assert _gc_while_locked(corpus, monkeypatch, "pg_advisory_lock_shared") == "collected 1"


def test_gc_records_all_the_memos_it_removes_in_one_batch(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`red_proofs.toml#generation-gc-records-one-memo-at-a-time`."""
    memos = {f"s3://team-a/notes/{number}.md": f"Note {number}." for number in range(4)}
    corpus.promote(memos)
    corpus.promote({FIRST: TEXTS[FIRST]})
    corpus.promote({FIRST: TEXTS[FIRST], FILLER: "Tulips."})
    batches: list[int] = []
    execute, executemany = psycopg.Cursor.execute, psycopg.Cursor.executemany

    def count(rows: list[Any]) -> None:
        recorded = sum(PRUNE_SOURCE_CHUNKS in (row or ()) for row in rows)
        if recorded:
            batches.append(recorded)

    def one(cursor: Any, query: Any, params: Any = None, **options: Any) -> Any:
        count([params])
        return execute(cursor, query, params, **options)

    def many(cursor: Any, query: Any, params_seq: Any, **options: Any) -> Any:
        rows = list(params_seq)
        count(rows)
        return executemany(cursor, query, rows, **options)

    with monkeypatch.context() as patch:
        patch.setattr(psycopg.Cursor, "execute", one)
        patch.setattr(psycopg.Cursor, "executemany", many)
        assert len(corpus.collect()) == 1

    assert batches == [4], "gc sent the records of the four memos in more than one batch"
    with corpus.store() as store:
        assert store.latest_source_records(list(memos)).keys() == memos.keys()


def test_gc_waits_for_an_erasure_before_it_records_or_deletes(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A removal recorded after a running forget recorded the same chunk would read as the later decision
    (`red_proofs.toml#generation-gc-ignores-a-running-erasure`,
    `red_proofs.toml#generation-gc-waits-without-a-limit`)."""
    answer = _gc_while_locked(corpus, monkeypatch, "pg_advisory_lock")

    assert answer == "an erasure of this tenant did not end in time, so nothing was collected"
    assert FIRST in corpus.stored()
    assert len(corpus.collect()) == 1, "gc collects nothing once the erasure is over"
