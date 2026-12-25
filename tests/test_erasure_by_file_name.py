"""A bare file name decides a pruned memo only when no other memo ever carried it.

Two memos indexed from different roots share the name a search hit shows, `x.md`. Once both are pruned
no row tells them apart, so whatever removes a memo records its names with its chunk ids.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from recall import fact_retraction, provenance_controller
from recall.embeddings import HashingEmbedder
from recall.index import Indexer
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore
from recall.memory_lifecycle import ErasurePreflightRefused, forget_memory, withdraw_memory
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import DecisionCode, FactApplicationRequest, ProvenanceController
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.store import PgVectorStore
from recall.types import AtomicFact, Chunk
from recall_mcp.provenance import current_facts_memory
from recall_mcp.server import build_server
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.lite_cli_support import run_cli
from tests.server_modules import setattr_on_server
from tests.test_fact_redaction import CITY, DIM, DOOR, GEN, Backend, backend as backend

ERASERS = pytest.mark.parametrize("erase", [forget_memory, withdraw_memory], ids=["forget", "withdraw"])
SUPERSEDES = "---\nsupersedes: old.md\n---\n"
DECLARES = pytest.mark.parametrize("header", ["", SUPERSEDES], ids=["plain", "declares"])


def _index(backend: Backend, root: Path) -> None:
    Indexer(
        backend.store, HashingEmbedder(dim=backend.store._dim), allow_prune=True, env={"RECALL_EMBED_CACHE": "off"},
    ).index_path(root)


def _write(backend: Backend, root: Path, text: str) -> str:
    """`root`/x.md, indexed beside a memo that keeps the root from being empty; its stored source."""
    root.mkdir()
    (root / "x.md").write_text(text, encoding="utf-8")
    (root / f"{root.name}-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    _index(backend, root)
    return str(root / "x.md")


def _prune(backend: Backend, root: Path) -> None:
    (root / "x.md").unlink()
    _index(backend, root)
    assert backend.store.chunk_ids_for_sources([str(root / "x.md")]) == {}, "the memo was not pruned"


def _state_door(backend: Backend, source: str, cited: str = "x.md", fact: AtomicFact = DOOR) -> None:
    """Apply `fact` on the evidence of the memo stored as `source`, cited as `cited`."""
    chunk = next(iter(backend.store.chunk_ids_for_sources([source])[source]))
    card = evidence_card(fact, tenant=backend.tenant, generation=GEN, chunk=chunk, source=cited)
    backend.cards.put((card,))
    decision = ProvenanceController(
        tenant_id=backend.tenant, generation_id=GEN, cards=backend.cards, ledger=backend.ledger(),
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="file-name-test",
    ).apply_fact(FactApplicationRequest(fact, (card.card_id,), f"apply-{fact.predicate}"))
    assert decision.code == DecisionCode.APPLIED


def _values(backend: Backend) -> list[object]:
    return [event.fact.object for event in backend.ledger().events if event.fact]


def _refused(backend: Backend, erase: Callable[..., Any], name: str, **policy: Any) -> str:
    """The words `erase` refused `name` in before writing anything, or "" when it did not refuse."""
    try:
        erase(backend.store, [name], **policy)
    except ErasurePreflightRefused as refused:
        return str(refused)
    return ""


def _ambiguous(name: str, *sources: str) -> str:
    return f"source {name!r} is ambiguous; use an exact canonical source identifier from {sorted(sources)!r}"


def _not_by_that_name(name: str) -> str:
    """The refusal of a file name whose memos the caller may not all erase. It tells nothing of them."""
    return f"source {name!r} is not authorized for erasure by that name; a full source path is decided separately"


def _shared_name_refusal(erase: Callable[..., Any], header: str, *sources: str) -> str:
    """What `erase` answers `x.md` once `sources` are gone. A withdrawal finds the first by its
    supersession record when it `declares`, and refuses the name for both (CCA DOC-001 of run
    20261223T123329Z); otherwise the name finds no memo."""
    return _ambiguous("x.md", *sources) if erase is withdraw_memory and header else ""


def _nested(backend: Backend, root: Path, text: str) -> str:
    """`root`/n/x.md, indexed from `root` as `n/x.md` beside another memo; its stored source."""
    (root / "n").mkdir(parents=True)
    (root / "n" / "x.md").write_text(text, encoding="utf-8")
    (root / "n" / f"{root.name}-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    _index(backend, root)
    return str(root / "n" / "x.md")


def _index_from_subfolder(backend: Backend, source: str, text: str) -> None:
    """Edit the memo and index it from its own folder, which gives it the name `x.md`."""
    Path(source).write_text(text, encoding="utf-8")
    _index(backend, Path(source).parent)
    assert backend.store.erasure_subjects([source]) == {source: {"x.md"}}, "the memo was not renamed"


def _records(backend: Backend, source: str) -> list[tuple[str, dict[str, Any]]]:
    """`(event type, payload)` of every audit event about `source`, by type."""
    if backend.name == "lite":
        rows = backend.store._metadata_values(
            "SELECT event_type, payload FROM audit_events WHERE source_uri = ? ORDER BY event_type", (source,)
        )
        return [(kind, json.loads(payload)) for kind, payload in rows]
    return list(backend.store._with_retry(lambda conn: conn.execute(
        "SELECT event_type, payload FROM recall_audit_events WHERE tenant_id = %s AND source_uri = %s "
        "ORDER BY event_type", (backend.tenant, source),
    ).fetchall()))


@DECLARES
@ERASERS
def test_a_name_two_pruned_memos_carried_erases_neither(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any], header: str
) -> None:
    """No fact cites a/x.md, so only the record its prune left says that `x.md` also named it. The
    fact of b/x.md is erased by its own path (`red_proofs.toml#prune-record-keeps-no-file-name`,
    `red_proofs.toml#bare-name-ignores-the-pruned-namesakes`,
    `red_proofs.toml#withdrawal-name-skips-plain-namesakes`)."""
    first = _write(backend, tmp_path / "a", f"{header}text of A\n")
    stated = _write(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "a")
    _prune(backend, tmp_path / "b")

    refusal = _refused(backend, erase, "x.md")
    assert _values(backend) == ["4512"], "a name two memos carried erased the fact of one"
    assert refusal == _shared_name_refusal(erase, header, first, stated)

    erase(backend.store, [stated])
    assert _values(backend) == [], "the memo's own path no longer erases its fact"


@DECLARES
@ERASERS
def test_a_name_stays_ambiguous_after_its_first_memo_is_erased_by_path(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any], header: str
) -> None:
    """a/x.md is pruned and erased by its path before b/x.md exists or anything cites `x.md`
    (`red_proofs.toml#prune-record-keeps-no-file-name`,
    `red_proofs.toml#bare-name-ignores-the-pruned-namesakes`,
    `red_proofs.toml#withdrawal-name-skips-plain-namesakes`)."""
    first = _write(backend, tmp_path / "a", f"{header}text of A\n")
    _prune(backend, tmp_path / "a")
    erase(backend.store, [first])
    stated = _write(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "b")

    refusal = _refused(backend, erase, "x.md")

    assert _values(backend) == ["4512"], "a name two memos carried erased the fact of one"
    assert refusal == _shared_name_refusal(erase, header, first, stated)


@DECLARES
@ERASERS
def test_a_name_stays_ambiguous_after_a_served_memo_is_erased_by_path(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any], header: str
) -> None:
    """a/x.md is erased while still served, so no prune ever recorded the name it had, and no card
    cites it. Erasing it again by its path decides nothing about b/x.md, whose own path still erases
    its fact (`red_proofs.toml#forget-record-keeps-no-file-name`,
    `red_proofs.toml#once-named-skips-forget-records`,
    `red_proofs.toml#once-named-skips-forget-records-postgres`,
    `red_proofs.toml#withdrawal-name-skips-plain-namesakes`)."""
    first = _write(backend, tmp_path / "a", f"{header}text of A\n")
    erase(backend.store, [first])
    stated = _write(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "b")

    erase(backend.store, [first])
    assert _values(backend) == ["4512"], "a repeat by path erased the fact of a namesake"

    refusal = _refused(backend, erase, "x.md")
    assert _values(backend) == ["4512"], "a name two memos carried erased the fact of one"
    assert refusal == _shared_name_refusal(erase, header, first, stated)

    erase(backend.store, [stated])
    assert _values(backend) == [], "the memo's own path no longer erases its fact"


def _pruned_beside_a_plain_namesake(backend: Backend, tmp_path: Path) -> tuple[str, str]:
    """a/x.md, plain and cited by nothing, and b/x.md, which supersedes old.md and states DOOR, both
    pruned; their stored sources."""
    first = _write(backend, tmp_path / "a", "text of A\n")
    stated = _write(backend, tmp_path / "b", f"{SUPERSEDES}door_code: 4512\n")
    (tmp_path / "b" / "old.md").write_text("the old door\n", encoding="utf-8")
    _index(backend, tmp_path / "b")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "a")
    _prune(backend, tmp_path / "b")
    assert backend.store.supersession_graph().successor("old.md") == "x.md"
    return first, stated


def test_a_withdrawal_by_a_name_a_plain_pruned_memo_also_had_is_refused(backend: Backend, tmp_path: Path) -> None:
    """Only b/x.md left a supersession record, so the name looked like its own (CCA DOC-001 of run
    20261223T123329Z, `red_proofs.toml#withdrawal-name-skips-plain-namesakes`)."""
    first, stated = _pruned_beside_a_plain_namesake(backend, tmp_path)
    before = [_records(backend, source) for source in (first, stated)]

    refusal = _refused(backend, withdraw_memory, "x.md")

    assert _values(backend) == ["4512"], "a name two memos carried withdrew the fact of one"
    assert refusal == _ambiguous("x.md", first, stated)
    assert backend.store.supersession_graph().successor("old.md") == "x.md", "a refused withdrawal gave old.md back"
    assert [_records(backend, source) for source in (first, stated)] == before, "a refused withdrawal wrote a record"

    taken_back = withdraw_memory(backend.store, [stated])

    assert (_values(backend), taken_back.facts_withdrawn) == ([], 1)
    assert backend.store.supersession_graph().successor("old.md") is None


def test_the_cli_preview_of_a_withdrawal_refuses_a_name_a_plain_pruned_memo_also_had(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Route: `recall withdraw` without `--yes` (`red_proofs.toml#withdrawal-name-skips-plain-namesakes`)."""
    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", "RECALL_DSN", "RECALL_TRUST_MODE",
                 "RECALL_SOURCE_POLICY_FILE"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "memory.db"
    with LiteStore(path, dim=DIM, tenant="cli-preview") as store:
        backend = Backend("lite", store, "cli-preview", LiteEvidenceCardStore(store))
        first, stated = _pruned_beside_a_plain_namesake(backend, tmp_path)
        base = ["--embedder", "hashing", "--dsn", "sqlite:///" + path.as_posix(), "--tenant", "cli-preview"]

        shared = run_cli([*base, "withdraw", "x.md"]).strip()
        exact = run_cli([*base, "withdraw", stated])

        assert shared == f"EXIT: withdraw: {_ambiguous('x.md', first, stated)}; nothing deleted"
        assert "DRY RUN: would withdraw 1 source(s)" in exact, exact
        assert _values(backend) == ["4512"]


def test_a_served_memo_is_withdrawn_by_its_name_beside_a_pruned_namesake(backend: Backend, tmp_path: Path) -> None:
    """The name stands for the memo served under it
    (`red_proofs.toml#withdrawal-name-counts-namesakes-of-a-served-memo`)."""
    _write(backend, tmp_path / "a", "text of A\n")
    _prune(backend, tmp_path / "a")
    served = _write(backend, tmp_path / "b", f"{SUPERSEDES}door_code: 4512\n")
    _state_door(backend, served)

    assert _refused(backend, withdraw_memory, "x.md") == "", "a pruned namesake blocked a served memo's name"
    assert _values(backend) == []
    assert backend.store.chunk_ids_for_sources([served]) == {}


@pytest.mark.parametrize("pruned", [False, True], ids=["served", "pruned"])
def test_a_sole_memo_is_withdrawn_by_its_name_again_after_a_cut_and_after_success(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pruned: bool
) -> None:
    """The records each run leaves name the same memo, so its name stays its own
    (`red_proofs.toml#withdrawal-name-misses-supersession-records`)."""
    stated = _write(backend, tmp_path / "b", f"{SUPERSEDES}door_code: 4512\n")
    _state_door(backend, stated)
    if pruned:
        _prune(backend, tmp_path / "b")

    def cut(_prepared: object) -> int:
        raise OSError("cut after the deletion")

    with monkeypatch.context() as patch:
        patch.setattr(fact_retraction._PreparedErasure, "retract", cut)
        patch.setattr(fact_retraction._PreparedErasure, "redact", cut)
        withdraw_memory(backend.store, ["x.md"])
    assert backend.store.chunk_ids_for_sources([stated]) == {}, "the cut run did not delete the rows"
    assert _values(backend) == ["4512"], "the cut run already erased the fact"

    completed = withdraw_memory(backend.store, ["x.md"])
    assert (completed.sources_withdrawn, completed.facts_withdrawn, _values(backend)) == (["x.md"], 1, [])

    repeated = withdraw_memory(backend.store, ["x.md"])
    assert repeated.sources_withdrawn == ["x.md"], repeated.message


def test_a_withdrawal_by_a_name_with_no_supersession_record_finds_nothing(backend: Backend, tmp_path: Path) -> None:
    """`red_proofs.toml#withdrawal-name-joins-without-a-supersession-record`"""
    stated = _write(backend, tmp_path / "b", "door_code: 4512\n")
    _prune(backend, tmp_path / "b")
    assert backend.store.sources_once_named(["x.md"]) == {"x.md": {stated}}

    result = withdraw_memory(backend.store, ["x.md"])

    assert (result.sources_withdrawn, result.sources_not_found) == ([], ["x.md"])


def test_a_path_another_memo_carried_as_its_name_still_withdraws_its_own_memo(backend: Backend, tmp_path: Path) -> None:
    """A full path is the last spelling a refusal leaves, so no other memo's name can take it
    (`red_proofs.toml#withdrawal-path-read-as-a-shared-name`)."""
    stated = _write(backend, tmp_path / "b", f"{SUPERSEDES}door_code: 4512\n")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "b")
    backend.store.append_audit_event("rename_source", {"names": [stated]}, source_uri="/other/y.md")

    assert _refused(backend, withdraw_memory, stated) == "", "a memo's own path was refused as a shared name"
    assert _values(backend) == []


@ERASERS
def test_an_erasure_by_path_cut_after_the_deletion_completes_on_a_repeat(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows are gone and the facts are not. a/x.md still serves the name, so the repeat knows the
    fact's card only by the chunks the first run recorded
    (`red_proofs.toml#forget-record-recovers-no-chunks`)."""
    _write(backend, tmp_path / "a", "text of A\n")
    stated = _write(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated)

    def cut(_prepared: object) -> int:
        raise OSError("cut after the deletion")

    with monkeypatch.context() as patch:
        patch.setattr(fact_retraction._PreparedErasure, "retract", cut)
        patch.setattr(fact_retraction._PreparedErasure, "redact", cut)
        erase(backend.store, [stated])
    assert backend.store.chunk_ids_for_sources([stated]) == {}, "the cut run did not delete the rows"
    assert _values(backend) == ["4512"], "the cut run already erased the fact"

    erase(backend.store, [stated])

    assert _values(backend) == [], "the repeat did not complete the erasure"


@ERASERS
def test_a_name_lost_to_an_index_from_another_root_stays_ambiguous(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """a/n/x.md was `n/x.md`, then `x.md` once indexed from a/n, and no chunk id was lost, so its prune
    records the second name only (`red_proofs.toml#renamed-memo-records-no-lost-name`,
    `red_proofs.toml#renamed-memo-name-is-not-read`,
    `red_proofs.toml#renamed-memo-name-is-not-read-postgres`)."""
    first = _nested(backend, tmp_path / "a", "text of A\n")
    _index_from_subfolder(backend, first, "edited text of A\n")
    Path(first).unlink()
    _index(backend, tmp_path / "a" / "n")
    stated = _nested(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated, cited="n/x.md")
    Path(stated).unlink()
    _index(backend, tmp_path / "b")
    assert backend.store.chunk_ids_for_sources([first, stated]) == {}, "a memo was not pruned"

    erase(backend.store, ["n/x.md"])
    assert _values(backend) == ["4512"], "a name two memos carried erased the fact of one"

    erase(backend.store, [stated])
    assert _values(backend) == [], "the memo's own path no longer erases its fact"


def test_an_index_that_keeps_the_name_records_nothing_and_takes_no_lock(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`red_proofs.toml#renamed-memo-records-only-lost-names`"""
    source = _nested(backend, tmp_path / "a", "text of A\n")
    reads: list[int] = []
    locks: list[bool] = []
    real_read, real_lock = backend.store.erasure_subjects, provenance_controller.erasure_lock_for

    def read(sources: list[str]) -> dict[str, set[str]]:
        reads.append(len(sources))
        return real_read(sources)

    def lock(ledger: object, *, shared: bool) -> Any:
        locks.append(shared)
        return real_lock(ledger, shared=shared)

    monkeypatch.setattr(backend.store, "erasure_subjects", read)
    monkeypatch.setattr(provenance_controller, "erasure_lock_for", lock)
    Path(source).write_text("edited text of A\n", encoding="utf-8")
    _index(backend, tmp_path / "a")

    assert _records(backend, source) == [], "an index that kept the name recorded one"
    assert locks == [] and len(reads) <= 1, f"an index that kept the name paid for a record: {locks} {reads}"


def test_a_renamed_memo_still_served_is_not_read_as_pruned(backend: Backend, tmp_path: Path) -> None:
    """The record of the lost name is no prune. The fact cites its memo by path, since a fact is listed
    while the store serves the name its card cites, and it outlives a forget of another memo
    (`red_proofs.toml#renamed-memo-reads-as-pruned`)."""
    source = _nested(backend, tmp_path / "a", "door_code: 4512\n")
    _state_door(backend, source, cited=source)
    _index_from_subfolder(backend, source, "the door_code: 4512\n")

    assert backend.store.latest_source_records([source]) == {}, "a served memo reads as pruned"
    assert _records(backend, source) == [("rename_source", {"names": sorted(["n/x.md", source])})]
    forget_memory(backend.store, [str(tmp_path / "a" / "n" / "a-other.md")])
    assert [fact["fact"]["object"] for fact in current_facts_memory(backend.store)["facts"]] == ["4512"]


def test_a_rename_that_shortens_the_memo_records_the_lost_chunks_and_the_lost_name(
    backend: Backend, tmp_path: Path
) -> None:
    """`red_proofs.toml#renamed-memo-records-no-lost-name`"""
    long = "\n\n".join(f"{word} " * 170 for word in ("alpha", "bravo", "charlie"))
    source = _nested(backend, tmp_path / "a", long)
    before = set(backend.store.chunk_ids_for_sources([source])[source])
    _index_from_subfolder(backend, source, "short text\n")
    lost = before - set(backend.store.chunk_ids_for_sources([source])[source])

    assert lost, "the memo lost no chunk"
    assert _records(backend, source) == [
        ("prune_source_chunks", {"chunk_ids": sorted(lost), "names": sorted(["n/x.md", source])}),
        ("rename_source", {"names": sorted(["n/x.md", source])}),
    ]


@ERASERS
def test_a_name_one_pruned_memo_carried_erases_its_fact(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """The memo pruned twice, with the same path each time, is still one memo
    (`red_proofs.toml#bare-name-decides-no-recorded-memo`)."""
    stated = _write(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "b")
    (tmp_path / "b" / "x.md").write_text("door_code: 4512\n", encoding="utf-8")
    _index(backend, tmp_path / "b")
    _prune(backend, tmp_path / "b")

    erase(backend.store, ["x.md"])

    assert _values(backend) == [], "a name only one memo carried no longer erases its fact"


def test_a_withdrawal_that_traced_no_fact_says_so(backend: Backend, tmp_path: Path) -> None:
    """The rows went with no prune record, as an index before those records left them, so nothing ties
    the path to its card. A withdrawal that deleted the rows says nothing of it
    (`red_proofs.toml#withdrawal-that-traced-no-fact-reports-success`,
    `red_proofs.toml#withdrawal-that-deleted-rows-warns-of-its-facts`)."""
    stated = _write(backend, tmp_path / "b", "---\nsupersedes: old.md\n---\ndoor_code: 4512\n")
    other = str(tmp_path / "b" / "b-other.md")
    _state_door(backend, stated)
    backend.store.delete_sources([stated])

    traced = withdraw_memory(backend.store, [stated])
    deleted = withdraw_memory(backend.store, [other])

    assert _values(backend) == ["4512"]
    assert (traced.sources_withdrawn, traced.facts_withdrawn) == ([stated], 0)
    assert "could not be traced" in traced.message, traced.message
    assert deleted.chunks_removed == 1
    assert "could not be traced" not in deleted.message, deleted.message


def _untraced_note(*names: str) -> str:
    return (
        f" NOTE: no chunk and no record of chunks was left of {', '.join(map(repr, names))}. A fact that cites such a "
        "memo under another name could not be traced: if there is one, recall_current_facts may still list it."
    )


def _gone_without_a_record(backend: Backend, root: Path, text: str) -> str:
    """`root`/x.md, a memo that supersedes, its rows gone as an index before prune records left them."""
    source = _write(backend, root, f"{SUPERSEDES}{text}")
    backend.store.delete_sources([source])
    assert backend.store.latest_source_records([source]) == {}, "the deletion left a record of the chunks"
    return source


@pytest.mark.parametrize("beside", ["pruned", "served"])
def test_a_withdrawal_names_the_memo_it_could_not_trace_whatever_the_others_did(
    backend: Backend, tmp_path: Path, beside: str
) -> None:
    """The other memo's fact, or its rows, went in the same call, which once dropped the note (CCA CODE-001
    of run 20261223T123329Z, `red_proofs.toml#withdrawal-untraced-note-read-from-call-totals`,
    `red_proofs.toml#withdrawal-untraced-note-names-every-memo`,
    `red_proofs.toml#withdrawal-that-traced-no-fact-reports-success`)."""
    untraced = _gone_without_a_record(backend, tmp_path / "a", "text of A\n")
    traced = _write(backend, tmp_path / "b", f"{SUPERSEDES}door_code: 4512\n")
    _state_door(backend, traced)
    if beside == "pruned":
        _prune(backend, tmp_path / "b")

    result = withdraw_memory(backend.store, [traced, untraced])

    assert (result.sources_withdrawn, result.facts_withdrawn, _values(backend)) == ([traced, untraced], 1, [])
    assert _untraced_note(untraced) in result.message, result.message


def test_a_withdrawal_that_traced_every_memo_reports_none_untraced(backend: Backend, tmp_path: Path) -> None:
    """A pruned memo that states a fact, a pruned one that states none and a served one; then the same
    call again, which finds nothing left to take back (CCA CODE-002 of run 20261223T123329Z,
    `red_proofs.toml#withdrawal-that-deleted-rows-warns-of-its-facts`,
    `red_proofs.toml#withdrawal-untraced-note-skips-prune-records`)."""
    stated = _write(backend, tmp_path / "a", f"{SUPERSEDES}door_code: 4512\n")
    silent = _write(backend, tmp_path / "b", f"{SUPERSEDES}text of B\n")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "a")
    _prune(backend, tmp_path / "b")
    served = _write(backend, tmp_path / "c", f"{SUPERSEDES}text of C\n")

    messages = {
        "a served memo": withdraw_memory(backend.store, [served]).message,
        "a pruned memo with no fact": withdraw_memory(backend.store, [silent]).message,
        "every memo traced": withdraw_memory(backend.store, [stated, silent]).message,
    }
    assert _values(backend) == [], "the withdrawal did not erase the fact"
    again = withdraw_memory(backend.store, [stated, silent, served])
    assert again.sources_withdrawn == [stated, silent, served], "the repeat did not find the memos"
    messages["the call again"] = again.message

    assert [name for name, text in messages.items() if "could not be traced" in text] == []


def test_the_mcp_tool_names_an_untraced_memo_by_the_name_the_caller_used(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Route: `recall_withdraw`. Users: alice, allowed under `notes`, who named the memo by its file name
    and is told no path, and bob, whom no rule admits and who is told nothing of the memo
    (`red_proofs.toml#withdrawal-untraced-note-tells-the-path`,
    `red_proofs.toml#withdrawal-that-traced-no-fact-reports-success`)."""
    source = _policed_memo(backend, tmp_path / "a", f"{SUPERSEDES}text of A\n")
    backend.store.delete_sources([source])

    assert _call_tool(backend, monkeypatch, "recall_withdraw", "bob", "notes/x.md") == _refusal("notes/x.md")
    answer = json.loads(_call_tool(backend, monkeypatch, "recall_withdraw", "alice", "notes/x.md"))

    assert answer["sources_withdrawn"] == ["notes/x.md"]
    assert _untraced_note("notes/x.md") in answer["message"], answer["message"]


def test_the_names_a_removal_recorded_are_read_by_name(backend: Backend) -> None:
    """The names of a prune, a forget and a rename all answer; a record with no names, as an older
    release wrote, answers nothing (`red_proofs.toml#once-named-skips-forget-records`,
    `red_proofs.toml#once-named-skips-forget-records-postgres`)."""
    append = backend.store.append_audit_event
    append("prune_source_chunks", {"chunk_ids": ["c1"], "names": ["x.md", "n/x.md"]}, source_uri="/A/x.md")
    append("prune_source_chunks", {"chunk_ids": ["c2"], "names": ["x.md"]}, source_uri="/B/x.md")
    append("prune_source_chunks", {"chunk_ids": ["c3"]}, source_uri="/C/x.md")
    append("forget_source_chunks", {"chunk_ids": ["c4"], "names": ["x.md"]}, source_uri="/D/x.md")
    append("forget_source_chunks", {"chunk_ids": ["c5"]}, source_uri="/E/x.md")
    append("rename_source", {"names": ["x.md"]}, source_uri="/F/x.md")

    assert backend.store.sources_once_named(["x.md", "y.md"]) == {
        "x.md": {"/A/x.md", "/B/x.md", "/D/x.md", "/F/x.md"}
    }
    assert backend.store.sources_once_named([]) == {}


def test_the_names_release_0_19_2_recorded_are_read_too(backend: Backend) -> None:
    """Its prune records keep the names as `aliases`, without saying who verified them, so the source
    stands beside them as an unverified name does (`red_proofs.toml#once-named-skips-0-19-2-records`,
    `red_proofs.toml#once-named-skips-0-19-2-records-postgres`)."""
    append = backend.store.append_audit_event
    append("prune_source_chunks", {"chunk_ids": ["c1"], "aliases": ["n/x.md", "x.md"]}, source_uri="/A/x.md")

    assert backend.store.sources_once_named(["x.md"]) == {"x.md": {"/A/x.md"}}
    assert backend.store.names_once_recorded(["/A/x.md"]) == {"/A/x.md": {"/A/x.md", "n/x.md", "x.md"}}


@ERASERS
def test_an_earlier_name_of_a_pruned_memo_erases_its_fact(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """The fact cites `n/x.md`, the first name; the call gives the last one (CCA FA-1-16 of run
    20261223T123329Z, `red_proofs.toml#recorded-name-decides-no-memo`)."""
    source = _nested(backend, tmp_path / "a", "door_code: 4512\n")
    _state_door(backend, source, cited="n/x.md")
    _index_from_subfolder(backend, source, "the door_code: 4512\n")
    Path(source).unlink()
    _index(backend, Path(source).parent)
    assert backend.store.sources_present([source]) == set(), "the memo was not pruned"

    erase(backend.store, ["x.md"])

    assert _values(backend) == [], "the memo's fact survived under its earlier name"


@ERASERS
def test_an_earlier_name_of_a_served_memo_erases_the_memo(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """No other memo had the name, so it stands for the one served under a new one, and its fact never
    goes while the memo stays (`red_proofs.toml#recorded-name-finds-no-served-memo`)."""
    source = _nested(backend, tmp_path / "a", "door_code: 4512\n")
    _state_door(backend, source, cited="n/x.md")
    _index_from_subfolder(backend, source, "the door_code: 4512\n")

    erase(backend.store, ["n/x.md"])

    assert (backend.store.sources_present([source]), _values(backend)) == (set(), [])


@ERASERS
def test_a_name_two_memos_had_leaves_the_fact_of_the_one_served_under_another(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """a/n/x.md, now served as `x.md`, states the fact under `n/x.md`; b/n/x.md is gone. The name erases
    neither, so the fact of the served memo stays (`red_proofs.toml#stored-chunk-reads-as-gone`)."""
    source = _nested(backend, tmp_path / "a", "door_code: 4512\n")
    _state_door(backend, source, cited="n/x.md")
    _index_from_subfolder(backend, source, "door_code: 4512\n\nedited\n")
    held = set(backend.store.chunk_ids_for_sources([source])[source])
    cited = {card.chunk_id for event in backend.ledger().events for card in event.evidence_cards}
    if not cited & held:
        backend.store.upsert(
            [Chunk(next(iter(cited)), source, "door_code: 4512", {"file": "x.md"})], [[1.0] * backend.store._dim]
        )
    gone = _nested(backend, tmp_path / "b", "text of B\n")
    Path(gone).unlink()
    _index(backend, tmp_path / "b")

    erase(backend.store, ["n/x.md"])

    assert backend.store.sources_present([source]) == {source}
    assert _values(backend) == ["4512"], "a memo still served lost its fact to a name it shared"


@ERASERS
def test_a_recorded_name_is_ambiguous_beside_a_cited_memo_whose_record_kept_none(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """An older release pruned a/x.md without its name, but the fact cites it under that name, so
    `x.md` never stood for b/x.md alone (`red_proofs.toml#recorded-name-ignores-a-cited-namesake`)."""
    older = _write(backend, tmp_path / "a", "city: Oslo\n")
    _state_door(backend, older, fact=CITY)
    held = sorted(backend.store.chunk_ids_for_sources([older])[older])
    backend.store.append_audit_event("prune_source_chunks", {"chunk_ids": held}, source_uri=older)
    backend.store.delete_sources([older])
    stated = _write(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "b")
    before = _values(backend)

    erase(backend.store, ["x.md"])

    assert _values(backend) == before, "a name two memos had erased a fact"


@ERASERS
def test_a_cut_erasure_is_completed_by_the_name_a_later_index_gave_the_memo(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, erase: Callable[..., Any]
) -> None:
    """The memo is erased as `n/x.md` with the fact step cut, then indexed again as `x.md` with other
    text. What the first call recorded is found by the source itself (CCA FA-3-6 of run
    20261223T123329Z, `red_proofs.toml#rerun-skips-the-erased-source`)."""
    source = _nested(backend, tmp_path / "a", "door_code: 4512\n")
    _state_door(backend, source, cited="n/x.md")
    cut = _cut_after_the_records(monkeypatch, lambda: str(erase(backend.store, ["n/x.md"])))
    assert _values(backend) == ["4512"], cut
    if backend.name == "lite":
        backend.store.restore_forgotten([source])
    _index_from_subfolder(backend, source, "another text\n")

    erase(backend.store, ["x.md"])

    assert _values(backend) == [], "the first erasure's fact was left for good"


def _rule(prefix: str, *principals: str) -> SourceRule:
    return SourceRule(prefix, principals=frozenset(principals), purposes=frozenset({"indexing", "erasure"}))


#: alice may erase `notes`; the owner may erase `hr` too. No rule admits bob.
NOTES_POLICY = SourceSecurityPolicy((_rule("notes", "alice", "owner"), _rule("hr", "owner")))
TOOLS = pytest.mark.parametrize("tool", ["recall_forget", "recall_withdraw"])


def _index_as_owner(backend: Backend, root: Path, policy: SourceSecurityPolicy) -> None:
    Indexer(
        backend.store, HashingEmbedder(dim=backend.store._dim), allow_prune=True, env={"RECALL_EMBED_CACHE": "off"},
        security_policy=policy, security_context=AccessContext("owner", backend.tenant, purpose="indexing"),
    ).index_path(root)


def _policed_memo(
    backend: Backend, root: Path, text: str, policy: SourceSecurityPolicy = NOTES_POLICY, folder: str = "notes"
) -> str:
    """`root`/`folder`/x.md, indexed under `policy` beside another memo; its stored source."""
    (root / folder).mkdir(parents=True)
    (root / folder / "x.md").write_text(text, encoding="utf-8")
    (root / folder / f"{root.name}-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    _index_as_owner(backend, root, policy)
    source = str(root / folder / "x.md")
    assert backend.store.sources_present([source]) == {source}, "the policy kept the memo out of the index"
    return source


def _prune_policed(backend: Backend, root: Path, source: str, policy: SourceSecurityPolicy = NOTES_POLICY) -> None:
    Path(source).unlink()
    _index_as_owner(backend, root, policy)
    assert backend.store.chunk_ids_for_sources([source]) == {}, "the memo was not pruned"


def _pruned_namesakes(backend: Backend, tmp_path: Path, policy: SourceSecurityPolicy = NOTES_POLICY) -> str:
    """a/notes/x.md, which no fact cites, and b/notes/x.md, which states DOOR, both pruned; the
    stored source of the second."""
    first = _policed_memo(backend, tmp_path / "a", "text of A\n", policy)
    stated = _policed_memo(backend, tmp_path / "b", "door_code: 4512\n", policy)
    _state_door(backend, stated, cited="notes/x.md")
    _prune_policed(backend, tmp_path / "a", first, policy)
    _prune_policed(backend, tmp_path / "b", stated, policy)
    return stated


def _served_after_hr(
    backend: Backend, tmp_path: Path, text: str, policy: SourceSecurityPolicy = NOTES_POLICY
) -> str:
    """b/hr/notes/x.md, first `hr/notes/x.md`, then served as `notes/x.md`; its stored source."""
    stated = _policed_memo(backend, tmp_path / "b", text, policy, folder="hr/notes")
    assert backend.store.erasure_subjects([stated]) == {stated: {"hr/notes/x.md"}}
    Path(stated).write_text(f"{text}edited\n", encoding="utf-8")
    _index_as_owner(backend, tmp_path / "b" / "hr", policy)
    assert backend.store.erasure_subjects([stated]) == {stated: {"notes/x.md"}}, "the memo was not renamed"
    _state_door(backend, stated, cited="notes/x.md")
    return stated


def _renamed_from_hr(
    backend: Backend, tmp_path: Path, text: str, policy: SourceSecurityPolicy = NOTES_POLICY
) -> str:
    """`_served_after_hr`, then pruned; its stored source."""
    stated = _served_after_hr(backend, tmp_path, text, policy)
    _prune_policed(backend, tmp_path / "b" / "hr", stated, policy)
    return stated


def _call_tool(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tool: str, user: str, source: str,
    policy: SourceSecurityPolicy = NOTES_POLICY,
) -> str:
    """What the registered MCP tool answers `user` for `source`, or the refusal it raised."""
    token = SimpleNamespace(client_id=user, claims={"principal": user, "tenant": backend.tenant}, scopes=[])
    setattr_on_server(monkeypatch, "get_access_token", lambda: token)
    registered = next(found for found in build_server()._tool_manager.list_tools() if found.name == tool)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context={
        "embedder": None, "store": backend.store, "source_security_policy": policy,
    }))
    try:
        return str(asyncio.run(registered.fn(sources=[source], ctx=ctx)))
    except PermissionError as refused:
        return f"REFUSED: {refused}"


def _refusal(source: str) -> str:
    return f"REFUSED: source {source!r} is not authorized for erasure"


@TOOLS
def test_the_mcp_tool_erases_a_pruned_memo_by_its_path_when_the_policy_allows_its_name(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice, whom the policy allows under `notes`. The shared name decides
    neither memo, so the path is the only spelling left
    (`red_proofs.toml#erasure-path-refused-under-a-relative-policy`)."""
    stated = _pruned_namesakes(backend, tmp_path)

    _call_tool(backend, monkeypatch, tool, "alice", "notes/x.md")
    assert _values(backend) == ["4512"], "a name two memos carried erased the fact of one"

    answer = _call_tool(backend, monkeypatch, tool, "alice", stated)

    assert _values(backend) == [], f"alice could not erase the memo by its path: {answer}"


@TOOLS
def test_the_mcp_tool_refuses_a_pruned_memo_by_its_path_when_the_policy_denies_its_name(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: bob, whom no rule admits. A path the store knows is refused in the
    words that refuse one it never held (`red_proofs.toml#erasure-path-refusal-tells-a-known-memo`)."""
    stated = _pruned_namesakes(backend, tmp_path)
    unknown = str(tmp_path / "c" / "notes" / "x.md")

    known_answer = _call_tool(backend, monkeypatch, tool, "bob", stated)
    unknown_answer = _call_tool(backend, monkeypatch, tool, "bob", unknown)

    assert _values(backend) == ["4512"], "a refused erasure erased the fact"
    assert (known_answer, unknown_answer) == (_refusal(stated), _refusal(unknown))


@TOOLS
def test_a_path_the_store_never_held_is_refused_to_a_caller_the_policy_allows(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice, allowed under `notes`. No name is recorded for the path
    (`red_proofs.toml#erasure-path-allowed-without-a-name`)."""
    unknown = str(tmp_path / "c" / "notes" / "x.md")

    assert _call_tool(backend, monkeypatch, tool, "alice", unknown) == _refusal(unknown)


def _cut_after_the_records(monkeypatch: pytest.MonkeyPatch, call: Callable[[], str]) -> str:
    """What `call` answers when its erasure stops once it has recorded what it decided."""
    def cut(_prepared: object) -> int:
        raise OSError("cut after the records")

    with monkeypatch.context() as patch:
        patch.setattr(fact_retraction._PreparedErasure, "retract", cut)
        patch.setattr(fact_retraction._PreparedErasure, "redact", cut)
        return call()


@TOOLS
def test_the_mcp_tool_completes_an_erasure_of_a_pruned_memo_by_its_path(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. Users: alice, allowed under `notes`, whose first call is cut, and bob, whom
    no rule admits. The record of the first call keeps the memo's names, so its path still decides it
    (`red_proofs.toml#erasure-path-lost-to-a-decided-memos-record`)."""
    stated = _pruned_namesakes(backend, tmp_path)

    def erase(user: str) -> str:
        return _call_tool(backend, monkeypatch, tool, user, stated)

    cut = _cut_after_the_records(monkeypatch, lambda: erase("alice"))
    assert _values(backend) == ["4512"], f"the cut call already erased the fact: {cut}"
    assert erase("bob") == _refusal(stated)
    assert _values(backend) == ["4512"], "a refused erasure erased the fact"

    completed = erase("alice")
    assert _values(backend) == [], f"alice could not complete her erasure by the path: {completed}"
    repeated = erase("alice")
    assert not repeated.startswith("REFUSED"), f"a repeat of a finished erasure was refused: {repeated}"


@TOOLS
def test_a_memo_restored_and_pruned_again_is_still_erased_by_its_path(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice, whose first call is cut before the memo comes back
    (`red_proofs.toml#erasure-path-lost-to-a-decided-memos-record`)."""
    stated = _pruned_namesakes(backend, tmp_path)
    _cut_after_the_records(monkeypatch, lambda: _call_tool(backend, monkeypatch, tool, "alice", stated))
    Path(stated).write_text("door_code: 4512\n", encoding="utf-8")
    _index_as_owner(backend, tmp_path / "b", NOTES_POLICY)
    assert backend.store.sources_present([stated]) == {stated}, "the memo was not restored"
    _prune_policed(backend, tmp_path / "b", stated)
    assert _values(backend) == ["4512"]

    answer = _call_tool(backend, monkeypatch, tool, "alice", stated)

    assert _values(backend) == [], f"alice could not erase the memo by its path: {answer}"


def _use_policy_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, policy: SourceSecurityPolicy = NOTES_POLICY
) -> None:
    """Make `policy` the source policy of the CLI commands."""
    rules = [{"prefix": rule.prefix, "purposes": sorted(rule.purposes), "principals": sorted(rule.principals),
              "redactions": []} for rule in policy.rules]
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(json.dumps({"default_deny": True, "rules": rules}), encoding="utf-8")
    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", "RECALL_DSN", "RECALL_TRUST_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(policy_file))


def _cli_refuses_bob_and_serves_alice(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base: list[str], command: str
) -> None:
    stated = _pruned_namesakes(backend, tmp_path)
    unknown = str(tmp_path / "c" / "notes" / "x.md")
    _use_policy_file(monkeypatch, tmp_path)

    monkeypatch.setenv("RECALL_PRINCIPAL", "bob")
    refusals = [run_cli([*base, command, source, "--yes"]).strip() for source in (stated, unknown)]
    assert _values(backend) == ["4512"], "a refused erasure erased the fact"
    assert refusals == [f"EXIT: {command}: source authorization denied for {source}" for source in (stated, unknown)]

    monkeypatch.setenv("RECALL_PRINCIPAL", "alice")
    erased = run_cli([*base, command, stated, "--yes"])
    assert _values(backend) == [], f"alice could not erase the memo by its path: {erased}"


@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_the_cli_decides_a_pruned_memo_named_by_its_path_by_the_name_it_had(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Route: the CLI command on a lite store. Users: bob, whom no rule admits, is refused and the value
    stays; alice, allowed under `notes`, erases it
    (`red_proofs.toml#erasure-path-refused-under-a-relative-policy`)."""
    path = tmp_path / "memory.db"
    with LiteStore(path, dim=DIM, tenant="cli-path") as store:
        backend = Backend("lite", store, "cli-path", LiteEvidenceCardStore(store))
        base = ["--embedder", "hashing", "--dsn", "sqlite:///" + path.as_posix(), "--tenant", "cli-path"]
        _cli_refuses_bob_and_serves_alice(backend, monkeypatch, tmp_path, base, command)


@requires_db
@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_the_cli_decides_a_pruned_memo_named_by_its_path_by_the_name_it_had_on_postgres(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Route: the CLI command on PostgreSQL. Users: bob, refused with the value kept, and alice, who
    erases it (`red_proofs.toml#erasure-path-refused-under-a-relative-policy`)."""
    tenant = f"cli-path-{uuid4().hex}"
    with PgVectorStore(TEST_DSN, dim=64, table=cli_table, tenant=tenant) as store:
        backend = Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))
        base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "--tenant", tenant]
        _cli_refuses_bob_and_serves_alice(backend, monkeypatch, tmp_path, base, command)


def _cli_completes_an_erasure_by_path(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base: list[str], command: str
) -> None:
    stated = _pruned_namesakes(backend, tmp_path)
    _use_policy_file(monkeypatch, tmp_path)

    def erase(user: str) -> str:
        monkeypatch.setenv("RECALL_PRINCIPAL", user)
        return run_cli([*base, command, stated, "--yes"]).strip()

    denied = f"EXIT: {command}: source authorization denied for {stated}"
    cut = _cut_after_the_records(monkeypatch, lambda: erase("alice"))
    assert _values(backend) == ["4512"], f"the cut command already erased the fact: {cut}"
    assert erase("bob") == denied
    assert _values(backend) == ["4512"], "a refused erasure erased the fact"

    completed = erase("alice")
    assert _values(backend) == [], f"alice could not complete her erasure by the path: {completed}"
    assert denied not in erase("alice"), "a repeat of a finished erasure was refused"


@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_the_cli_completes_an_erasure_of_a_pruned_memo_by_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Route: the CLI command on a lite store. Users: alice, allowed under `notes`, whose first command
    is cut, and bob, whom no rule admits
    (`red_proofs.toml#erasure-path-lost-to-a-decided-memos-record`)."""
    path = tmp_path / "memory.db"
    with LiteStore(path, dim=DIM, tenant="cli-repeat") as store:
        backend = Backend("lite", store, "cli-repeat", LiteEvidenceCardStore(store))
        base = ["--embedder", "hashing", "--dsn", "sqlite:///" + path.as_posix(), "--tenant", "cli-repeat"]
        _cli_completes_an_erasure_by_path(backend, monkeypatch, tmp_path, base, command)


@requires_db
@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_the_cli_completes_an_erasure_of_a_pruned_memo_by_its_path_on_postgres(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Route: the CLI command on PostgreSQL. Users: alice, whose first command is cut, and bob, whom no
    rule admits (`red_proofs.toml#erasure-path-lost-to-a-decided-memos-record`)."""
    tenant = f"cli-repeat-{uuid4().hex}"
    with PgVectorStore(TEST_DSN, dim=64, table=cli_table, tenant=tenant) as store:
        backend = Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))
        base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "--tenant", tenant]
        _cli_completes_an_erasure_by_path(backend, monkeypatch, tmp_path, base, command)


@TOOLS
def test_a_rule_that_denies_the_path_is_not_undone_by_an_allowed_name(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice, allowed under `notes` and denied under the folder of b; the
    owner, whom both rules admit, erases it (`red_proofs.toml#erasure-path-rule-undone-by-a-name`)."""
    policy = SourceSecurityPolicy((_rule("notes", "alice", "owner"), _rule(str(tmp_path / "b"), "owner")))
    stated = _pruned_namesakes(backend, tmp_path, policy)

    answer = _call_tool(backend, monkeypatch, tool, "alice", stated, policy)
    assert _values(backend) == ["4512"], f"an allowed name undid the rule that denies the path: {answer}"
    assert answer == _refusal(stated)

    _call_tool(backend, monkeypatch, tool, "owner", stated, policy)
    assert _values(backend) == []


@TOOLS
def test_a_memo_once_named_in_a_denied_folder_is_refused_by_its_path(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice, denied `hr`, the folder of the memo's first name
    (`red_proofs.toml#erasure-path-misses-a-renamed-memos-name`,
    `red_proofs.toml#erasure-path-misses-a-renamed-memos-name-postgres`)."""
    stated = _renamed_from_hr(backend, tmp_path, "door_code: 4512\n")

    answer = _call_tool(backend, monkeypatch, tool, "alice", stated)
    assert _values(backend) == ["4512"], f"one allowed name erased a memo another name denies: {answer}"
    assert answer == _refusal(stated)

    _call_tool(backend, monkeypatch, tool, "owner", stated)
    assert _values(backend) == []


def test_a_withdrawal_by_name_is_refused_when_the_memo_once_had_a_denied_name(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Route: `recall_withdraw`. User: alice, denied `hr`. The memo has no rows, so under the locks every
    name its records hold decides it, not only its last one. The refusal does not tell the denied one,
    which alice never typed (CCA FA-1-4 of run 20261223T123329Z,
    `red_proofs.toml#erasure-authorization-skips-recorded-names`,
    `red_proofs.toml#erasure-refusal-tells-a-recorded-name`)."""
    _renamed_from_hr(backend, tmp_path, "---\nsupersedes: old.md\n---\ndoor_code: 4512\n")

    answer = _call_tool(backend, monkeypatch, "recall_withdraw", "alice", "notes/x.md")
    assert _values(backend) == ["4512"], f"the last name alone decided the memo: {answer}"
    assert answer == "REFUSED: " + _not_by_that_name("notes/x.md")

    _call_tool(backend, monkeypatch, "recall_withdraw", "owner", "notes/x.md")
    assert _values(backend) == []


def test_a_refused_shared_name_does_not_tell_the_path_of_a_memo_the_policy_denies(
    backend: Backend, tmp_path: Path
) -> None:
    """alice may not erase the memo that was once `hr/notes/x.md`, so the refusal of the name it
    shares with hers gives neither its path nor that name; the owner, who may erase both, is shown both
    paths (`red_proofs.toml#erasure-refusal-tells-a-recorded-name`)."""
    denied = _renamed_from_hr(backend, tmp_path, "door_code: 4512\n")
    own = _policed_memo(backend, tmp_path / "a", f"{SUPERSEDES}text of A\n")
    _prune_policed(backend, tmp_path / "a", own)

    def refusal(user: str) -> str:
        context = AccessContext(user, backend.tenant, purpose="erasure")
        return _refused(
            backend, withdraw_memory, "notes/x.md", security_policy=NOTES_POLICY, security_context=context
        )

    assert refusal("alice") == _not_by_that_name("notes/x.md")
    assert refusal("owner") == _ambiguous("notes/x.md", own, denied)
    assert _values(backend) == ["4512"]


@TOOLS
def test_a_pruned_memo_whose_record_kept_no_name_is_refused_by_its_path(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice. An older release kept no name, so a denied one cannot be ruled
    out, though a later record of b/notes/x.md holds an allowed one
    (`red_proofs.toml#erasure-path-ignores-a-nameless-record`)."""
    append = backend.store.append_audit_event
    stated = _policed_memo(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated, cited="notes/x.md")
    append("prune_source_chunks", {"chunk_ids": ["older"]}, source_uri=stated)
    _prune_policed(backend, tmp_path / "b", stated)
    nameless = str(tmp_path / "d" / "notes" / "x.md")
    append("prune_source_chunks", {"chunk_ids": ["old"]}, source_uri=nameless)

    answers = [_call_tool(backend, monkeypatch, tool, "alice", source) for source in (stated, nameless)]

    assert _values(backend) == ["4512"], f"a memo with an unknown name was erased: {answers}"
    assert answers == [_refusal(stated), _refusal(nameless)]


@TOOLS
def test_a_memo_release_0_19_2_pruned_is_decided_by_every_name_it_recorded(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice. The record says nothing of who verified `notes/x.md`, so the
    path is refused and the name is not, unless the record holds a denied one as well
    (`red_proofs.toml#erasure-path-trusts-0-19-2-names`, `red_proofs.toml#erasure-ignores-0-19-2-names`)."""
    stated = _policed_memo(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated, cited="notes/x.md")
    held = sorted(backend.store.chunk_ids_for_sources([stated])[stated])

    def pruned(*aliases: str) -> None:
        backend.store.append_audit_event(
            "prune_source_chunks", {"chunk_ids": held, "aliases": list(aliases)}, source_uri=stated
        )

    pruned("notes/x.md")
    backend.store.delete_sources([stated])
    by_path = _call_tool(backend, monkeypatch, tool, "alice", stated)
    assert (by_path, _values(backend)) == (_refusal(stated), ["4512"])

    pruned("hr/x.md", "notes/x.md")
    by_name = _call_tool(backend, monkeypatch, tool, "alice", "notes/x.md")
    assert (by_name, _values(backend)) == (f"REFUSED: {_not_by_that_name('notes/x.md')}", ["4512"])

    owner = _call_tool(backend, monkeypatch, tool, "owner", "notes/x.md")
    assert _values(backend) == [], f"the owner could not erase the memo by its name: {owner}"


@TOOLS
def test_an_allowed_name_does_not_erase_a_gone_memo_that_also_had_a_denied_one(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. Users: alice, allowed the memo's last name and denied its first, and the
    owner (CCA FA-1-14 of run 20261223T123329Z,
    `red_proofs.toml#erasure-by-name-ignores-a-denied-recorded-name`)."""
    _renamed_from_hr(backend, tmp_path, "door_code: 4512\n")

    refused = _call_tool(backend, monkeypatch, tool, "alice", "notes/x.md")
    assert _values(backend) == ["4512"], f"an allowed name erased a memo that had a denied one: {refused}"
    assert refused == f"REFUSED: {_not_by_that_name('notes/x.md')}"

    erased = _call_tool(backend, monkeypatch, tool, "owner", "notes/x.md")
    assert _values(backend) == [], f"the owner could not erase the memo by its name: {erased}"


@TOOLS
def test_a_served_memo_is_erased_by_its_path_only_when_its_name_was_verified(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice. A row not written under this policy can carry a `file` its
    document chose, so that name allows nothing
    (`red_proofs.toml#erasure-path-trusts-an-unverified-name`,
    `red_proofs.toml#erasure-path-allowed-by-one-of-its-names`)."""
    policy = SourceSecurityPolicy((_rule("notes", "alice", "owner"), _rule("n", "alice")))
    verified = _policed_memo(backend, tmp_path / "a", "text of A\n", policy)
    unverified = _nested(backend, tmp_path / "b", "text of B\n")

    refused = _call_tool(backend, monkeypatch, tool, "alice", unverified, policy)
    erased = _call_tool(backend, monkeypatch, tool, "alice", verified, policy)

    assert backend.store.sources_present([verified, unverified]) == {unverified}, (refused, erased)
    assert refused == _refusal(unverified)


#: What a memo was indexed under before NOTES_POLICY: it names files alike and admits the owner only.
OLDER_POLICY = SourceSecurityPolicy((_rule("notes", "owner"), _rule("hr", "owner")))


def _unverified_memo(backend: Backend, root: Path, header: str = "") -> str:
    """`root`/notes/x.md, indexed under no policy, which states DOOR; its stored source."""
    (root / "notes").mkdir(parents=True, exist_ok=True)
    (root / "notes" / "x.md").write_text(f"{header}door_code: 4512\n", encoding="utf-8")
    (root / "notes" / f"{root.name}-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    _index(backend, root)
    source = str(root / "notes" / "x.md")
    _state_door(backend, source, cited="notes/x.md")
    return source


@TOOLS
def test_a_memo_no_policy_verified_is_refused_by_its_path_served_and_pruned(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice, allowed under `notes`. The memo was indexed under no policy, so
    its file name allows nothing by path, on its row or in the record of its prune (CCA FA-1-2 of run
    20261223T123329Z). The name itself, which she may erase, still does
    (`red_proofs.toml#erasure-path-trusts-a-recorded-unverified-name`,
    `red_proofs.toml#prune-record-trusts-an-unverified-name`)."""
    stated = _unverified_memo(backend, tmp_path / "b")

    served = _call_tool(backend, monkeypatch, tool, "alice", stated)
    assert (served, _values(backend)) == (_refusal(stated), ["4512"])
    _prune_policed(backend, tmp_path / "b", stated)
    pruned = _call_tool(backend, monkeypatch, tool, "alice", stated)
    assert _values(backend) == ["4512"], f"the prune made an unverified name count: {pruned}"
    assert pruned == _refusal(stated)

    by_name = _call_tool(backend, monkeypatch, tool, "alice", "notes/x.md")
    assert _values(backend) == [], f"alice could not erase the memo by its name: {by_name}"


@TOOLS
@pytest.mark.parametrize("indexed_under", [NOTES_POLICY, OLDER_POLICY], ids=["current", "older"])
def test_a_pruned_memo_a_policy_verified_is_erased_by_its_path(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, indexed_under: SourceSecurityPolicy
) -> None:
    """Route: the MCP tool. Users: bob, whom no rule admits, and alice, allowed under `notes` by the
    current policy, which decides a name an older one verified
    (`red_proofs.toml#erasure-path-lost-to-a-verified-name`)."""
    stated = _policed_memo(backend, tmp_path / "b", "door_code: 4512\n", indexed_under)
    _state_door(backend, stated, cited="notes/x.md")
    _prune_policed(backend, tmp_path / "b", stated)

    refused = _call_tool(backend, monkeypatch, tool, "bob", stated)
    assert (refused, _values(backend)) == (_refusal(stated), ["4512"])
    erased = _call_tool(backend, monkeypatch, tool, "alice", stated)
    assert _values(backend) == [], f"alice could not erase the memo by its path: {erased}"


@TOOLS
def test_the_current_policy_denies_a_name_an_older_one_verified(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. Users: alice, whom the current policy denies `hr` though the older one
    admitted her, and the owner (`red_proofs.toml#erasure-path-refusal-tells-a-known-memo`)."""
    older = SourceSecurityPolicy((_rule("hr", "alice", "owner"),))
    stated = _policed_memo(backend, tmp_path / "b", "door_code: 4512\n", older, folder="hr")
    _state_door(backend, stated, cited="hr/x.md")
    _prune_policed(backend, tmp_path / "b", stated)

    answer = _call_tool(backend, monkeypatch, tool, "alice", stated)
    assert _values(backend) == ["4512"], f"the older policy decided the memo: {answer}"
    assert answer == _refusal(stated)
    erased = _call_tool(backend, monkeypatch, tool, "owner", stated)
    assert _values(backend) == [], f"the owner could not erase the memo by its path: {erased}"


@TOOLS
@pytest.mark.parametrize("pruned", [False, True], ids=["served", "pruned"])
def test_an_erasure_record_does_not_verify_the_name_of_a_memo_no_policy_named(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, pruned: bool
) -> None:
    """Route: the MCP tool. Users: an operator with no policy, whose erasure is cut after its records,
    then alice, allowed under `notes`, who may finish it by the name and not by the path. The record of
    a pruned memo repeats what its prune recorded
    (`red_proofs.toml#forget-record-trusts-an-unverified-name`,
    `red_proofs.toml#decided-record-drops-the-unverified-source`,
    `red_proofs.toml#erasure-path-trusts-a-recorded-unverified-name`)."""
    stated = _unverified_memo(backend, tmp_path / "b")
    if pruned:
        _prune_policed(backend, tmp_path / "b", stated)
    erase = forget_memory if tool == "recall_forget" else withdraw_memory
    cut = _cut_after_the_records(monkeypatch, lambda: erase(backend.store, [stated]).message)
    assert _values(backend) == ["4512"], f"the cut call already erased the fact: {cut}"
    names = [payload["names"] for kind, payload in _records(backend, stated) if kind == "forget_source_chunks"]

    answer = _call_tool(backend, monkeypatch, tool, "alice", stated)
    assert _values(backend) == ["4512"], f"the erasure record made an unverified name count: {answer}"
    assert (answer, names) == (_refusal(stated), [sorted(["notes/x.md", stated])])

    by_name = _call_tool(backend, monkeypatch, tool, "alice", "notes/x.md")
    assert _values(backend) == [], f"alice could not erase the memo by its name: {by_name}"


@TOOLS
@pytest.mark.parametrize("first_policy", [False, True], ids=["no-policy", "policy"])
def test_a_name_lost_to_a_policed_index_counts_only_when_a_policy_verified_it(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, first_policy: bool
) -> None:
    """Route: the MCP tool. User: alice, allowed under `notes` and `n`. The memo is `notes/x.md`, then
    `n/notes/x.md` once the policy's index takes the folder above. A first name no policy verified
    refuses the path, and the name erases; named by the policy both times, the path erases
    (`red_proofs.toml#rename-record-trusts-an-unverified-name`,
    `red_proofs.toml#erasure-path-lost-to-a-verified-name`,
    `red_proofs.toml#erasure-path-trusts-a-recorded-unverified-name`)."""
    policy = SourceSecurityPolicy((_rule("notes", "alice", "owner"), _rule("n", "alice", "owner")))
    folder = tmp_path / "b" / "n" / "notes"
    folder.mkdir(parents=True)
    (folder / "x.md").write_text("door_code: 4512\n", encoding="utf-8")
    (folder / "other.md").write_text("an unrelated memo\n", encoding="utf-8")
    stated = str(folder / "x.md")
    if first_policy:
        _index_as_owner(backend, tmp_path / "b" / "n", policy)
    else:
        _index(backend, tmp_path / "b" / "n")
    (folder / "x.md").write_text("the door_code: 4512\n", encoding="utf-8")
    _index_as_owner(backend, tmp_path / "b", policy)
    assert backend.store.erasure_subjects([stated]) == {stated: {"n/notes/x.md"}}, "the memo was not renamed"
    _state_door(backend, stated, cited="n/notes/x.md")
    _prune_policed(backend, tmp_path / "b", stated, policy)

    answer = _call_tool(backend, monkeypatch, tool, "alice", stated, policy)
    if not first_policy:
        assert _values(backend) == ["4512"], f"the rename made an unverified name count: {answer}"
        assert answer == _refusal(stated)
        answer = _call_tool(backend, monkeypatch, tool, "alice", "n/notes/x.md", policy)
    assert _values(backend) == [], f"alice could not erase the memo: {answer}"


@TOOLS
def test_a_cut_erasure_of_a_partly_verified_memo_is_completed_by_its_path(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. Users: alice, allowed under `notes`, whose call is cut after the deletion,
    and bob, whom no rule admits. One row of the memo was written under the policy and one under none,
    so its path is accepted while it is served, and on the repeat
    (`red_proofs.toml#erasure-record-marks-a-partly-verified-memo`)."""
    stated = _policed_memo(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated, cited="notes/x.md")
    row = Chunk("unverified", stated, "text", {"file": "notes/x.md"})
    backend.store.upsert([row], [[1.0] * backend.store._dim])
    assert len({digest for _source, _file, digest in backend.store._erasure_subject_rows([stated])}) == 2

    def erase(user: str) -> str:
        return _call_tool(backend, monkeypatch, tool, user, stated)

    cut = _cut_after_the_records(monkeypatch, lambda: erase("alice"))
    assert (_values(backend), backend.store.sources_present([stated])) == (["4512"], set()), cut
    assert (erase("bob"), _values(backend)) == (_refusal(stated), ["4512"])

    completed = erase("alice")
    assert _values(backend) == [], f"alice could not complete her own erasure: {completed}"


@TOOLS
def test_a_memo_pruned_under_no_policy_is_refused_by_its_path_once_indexed_again(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice, allowed under `notes`. The limit docs/SECURITY_MODEL.md states:
    the old record still counts, and the memo is named by its file name instead
    (`red_proofs.toml#erasure-path-trusts-a-recorded-unverified-name`,
    `red_proofs.toml#prune-record-trusts-an-unverified-name`)."""
    stated = _unverified_memo(backend, tmp_path / "b")
    Path(stated).unlink()
    _index(backend, tmp_path / "b")
    Path(stated).write_text("door_code: 4512\n", encoding="utf-8")
    _index_as_owner(backend, tmp_path / "b", NOTES_POLICY)

    answer = _call_tool(backend, monkeypatch, tool, "alice", stated)
    assert _values(backend) == ["4512"], f"indexing the memo again dropped its older record: {answer}"
    assert (answer, backend.store.sources_present([stated])) == (_refusal(stated), {stated})

    by_name = _call_tool(backend, monkeypatch, tool, "alice", "notes/x.md")
    assert (_values(backend), backend.store.sources_present([stated])) == ([], set()), by_name


def _after_a_read_under_the_lock(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, method: str, change: Callable[[], object]
) -> None:
    """Run `change`, another writer's, once: after the first `method` read under the erasure lock."""
    real_read, real_lock = getattr(backend.store, method), provenance_controller.erasure_lock_for
    due: list[Callable[[], object]] = []

    def lock(ledger: object, *, shared: bool) -> Any:
        due.append(change)
        return real_lock(ledger, shared=shared)

    def read(sources: list[str]) -> Any:
        answer = real_read(sources)
        if due:
            due.pop()()
        return answer

    monkeypatch.setattr(provenance_controller, "erasure_lock_for", lock)
    monkeypatch.setattr(backend.store, method, read)


def _index_or_failure(backend: Backend, root: Path) -> str:
    try:
        _index_as_owner(backend, root, NOTES_POLICY)
    except KeyError as failed:
        return repr(failed)
    return ""


@pytest.mark.parametrize("written", ["deleted", "renamed"])
def test_a_rename_is_recorded_from_one_read_of_the_rows(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, written: str
) -> None:
    """The memo is indexed from another root while another writer deletes its rows, or gives them the
    new name, after the first read under the lock (CCA FA-2-4 of run 20261223T123329Z,
    `red_proofs.toml#renamed-memo-names-read-twice`)."""
    source = _policed_memo(backend, tmp_path / "b", "text of B\n", folder="hr/notes")
    row = Chunk("theirs", source, "text", {"file": "notes/x.md", "security_policy_digest": NOTES_POLICY.digest})

    def write() -> None:
        backend.store.delete_sources([source])
        if written == "renamed":
            backend.store.upsert([row], [[1.0] * backend.store._dim])

    _after_a_read_under_the_lock(backend, monkeypatch, "_erasure_subject_rows", write)
    Path(source).write_text("edited text of B\n", encoding="utf-8")
    failure = _index_or_failure(backend, tmp_path / "b" / "hr")

    renames = [payload for kind, payload in _records(backend, source) if kind == "rename_source"]
    assert (failure, renames) == ("", [{"names": ["hr/notes/x.md"]}])
    assert backend.store.erasure_subjects([source]) == {source: {"notes/x.md"}}


@pytest.mark.parametrize("pruned", [False, True], ids=["shortened", "pruned"])
def test_the_record_of_lost_chunks_keeps_the_name_of_a_memo_deleted_meanwhile(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pruned: bool
) -> None:
    """Another writer deletes the rows after the chunk ids are read
    (`red_proofs.toml#shortened-memo-names-read-after-its-chunks`,
    `red_proofs.toml#prune-record-names-read-after-its-chunks`)."""
    long = "\n\n".join(f"{word} " * 170 for word in ("alpha", "bravo", "charlie"))
    source = _policed_memo(backend, tmp_path / "b", long)
    held = set(backend.store.chunk_ids_for_sources([source])[source])
    _after_a_read_under_the_lock(
        backend, monkeypatch, "chunk_ids_for_sources", lambda: backend.store.delete_sources([source])
    )
    if pruned:
        Path(source).unlink()
    else:
        Path(source).write_text("short text\n", encoding="utf-8")
    _index_as_owner(backend, tmp_path / "b", NOTES_POLICY)

    lost = held - set(backend.store.chunk_ids_for_sources([source]).get(source, ()))
    assert lost, "the memo lost no chunk"
    assert _records(backend, source) == [
        ("prune_source_chunks", {"chunk_ids": sorted(lost), "names": ["notes/x.md"]})
    ]


def test_a_memo_written_while_a_prune_is_recorded_is_named_by_its_source(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its rows come after the first read of the names and go before the second, so only its chunk ids
    are known, and the record refuses its path as one of unknown name
    (`red_proofs.toml#lost-chunks-record-has-no-name`)."""
    source = _policed_memo(backend, tmp_path / "b", "text of B\n")
    row = Chunk("theirs", source, "text", {"file": "notes/x.md"})
    backend.store.delete_sources([source])
    _after_a_read_under_the_lock(
        backend, monkeypatch, "_erasure_subject_rows",
        lambda: backend.store.upsert([row], [[1.0] * backend.store._dim]),
    )
    _after_a_read_under_the_lock(
        backend, monkeypatch, "chunk_ids_for_sources", lambda: backend.store.delete_sources([source])
    )
    indexer = Indexer(backend.store, HashingEmbedder(dim=backend.store._dim), env={"RECALL_EMBED_CACHE": "off"})
    with provenance_controller.erasure_lock_for(backend.ledger(), shared=True):
        indexer._record_pruned_chunks([source])

    assert _records(backend, source) == [("prune_source_chunks", {"chunk_ids": ["theirs"], "names": [source]})]


@pytest.mark.parametrize("pruned", [False, True], ids=["shortened", "pruned"])
def test_the_record_of_lost_chunks_holds_the_name_another_writer_gave_meanwhile(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pruned: bool
) -> None:
    """Another writer renames the memo between the read of its names and the read of its chunk ids, so
    the ids recorded are those of a memo of both names (CCA FA-3-5 of run 20261223T123329Z,
    `red_proofs.toml#lost-chunks-record-misses-a-rename`)."""
    long = "\n\n".join(f"{word} " * 170 for word in ("alpha", "bravo", "charlie"))
    source = _policed_memo(backend, tmp_path / "b", long)
    row = Chunk("theirs", source, "text", {"file": "hr/x.md", "security_policy_digest": NOTES_POLICY.digest})

    def rename() -> None:
        backend.store.delete_sources([source])
        backend.store.upsert([row], [[1.0] * backend.store._dim])

    _after_a_read_under_the_lock(backend, monkeypatch, "_erasure_subject_rows", rename)
    if pruned:
        Path(source).unlink()
    else:
        Path(source).write_text("short text\n", encoding="utf-8")
    _index_as_owner(backend, tmp_path / "b", NOTES_POLICY)

    assert _records(backend, source) == [
        ("prune_source_chunks", {"chunk_ids": ["theirs"], "names": ["hr/x.md", "notes/x.md"]})
    ]


def _path_rule_policy(root: Path) -> SourceSecurityPolicy:
    """alice and the owner may erase the folder `root` by path and `notes` by name; `hr` is the owner's."""
    return SourceSecurityPolicy((
        _rule("notes", "alice", "owner"), _rule("hr", "owner"), _rule(str(root), "alice", "owner"),
    ))


@TOOLS
def test_a_rule_that_allows_the_path_does_not_lift_a_denial_on_a_recorded_name(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. Users: alice, whom a rule admits to the path and another denies the name, as
    refused once the memo is pruned as while it is served; and the owner, whom both admit (CCA FA-1-7 of
    run 20261223T123329Z, `red_proofs.toml#erasure-path-rule-lifts-a-denied-recorded-name`)."""
    policy = _path_rule_policy(tmp_path / "b")
    stated = _policed_memo(backend, tmp_path / "b", "door_code: 4512\n", policy, folder="hr")
    _state_door(backend, stated, cited="hr/x.md")
    served = _call_tool(backend, monkeypatch, tool, "alice", stated, policy)
    assert served.startswith("REFUSED") and _values(backend) == ["4512"], served
    _prune_policed(backend, tmp_path / "b", stated, policy)

    pruned = _call_tool(backend, monkeypatch, tool, "alice", stated, policy)
    assert _values(backend) == ["4512"], f"the rule on the path undid the one on the name: {pruned}"
    assert pruned == _refusal(stated)

    erased = _call_tool(backend, monkeypatch, tool, "owner", stated, policy)
    assert _values(backend) == [], f"the owner could not erase the memo by its path: {erased}"


@TOOLS
def test_a_rule_that_allows_the_path_erases_a_memo_no_policy_named(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice, whom one rule admits to the path and another to the name. The
    record says no policy verified the name, which matters only when no rule matches the path
    (`red_proofs.toml#erasure-path-rule-refuses-an-unverified-name`)."""
    policy = _path_rule_policy(tmp_path / "b")
    stated = _unverified_memo(backend, tmp_path / "b")
    _prune_policed(backend, tmp_path / "b", stated, policy)
    backend.store.append_audit_event("prune_source_chunks", {"chunk_ids": ["old"]}, source_uri=stated)

    erased = _call_tool(backend, monkeypatch, tool, "alice", stated, policy)
    assert _values(backend) == [], f"alice could not erase the memo by its path: {erased}"


@pytest.mark.parametrize(("tool", "first", "again", "path_rule"), [
    pytest.param("recall_forget", "path", "path", True, id="forget-path"),
    pytest.param("recall_withdraw", "path", "path", True, id="withdraw-path"),
    pytest.param("recall_withdraw", "name", "name", True, id="withdraw-name"),
    pytest.param("recall_forget", "name", "path", False, id="forget-name-then-unmatched-path"),
    pytest.param("recall_withdraw", "name", "path", False, id="withdraw-name-then-unmatched-path"),
])
def test_a_cut_erasure_of_a_renamed_memo_is_completed_by_its_caller(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    tool: str, first: str, again: str, path_rule: bool,
) -> None:
    """Route: the MCP tool. Users: alice, denied `hr`, the folder of the memo's first name, whose call
    on the memo served as `notes/x.md` is cut after the deletion, and bob, whom no rule admits. The
    names that let alice erase it still do (CCA FA-2-2 of run 20261223T123329Z,
    `red_proofs.toml#erasure-names-ignore-the-last-forget`,
    `red_proofs.toml#erasure-names-read-backwards`, `red_proofs.toml#erasure-names-read-backwards-postgres`)."""
    policy = _path_rule_policy(tmp_path / "b") if path_rule else NOTES_POLICY
    stated = _served_after_hr(backend, tmp_path, f"{SUPERSEDES}door_code: 4512\n", policy)
    spelled = {"path": stated, "name": "notes/x.md"}

    def erase(user: str, by: str) -> str:
        return _call_tool(backend, monkeypatch, tool, user, spelled[by], policy)

    cut = _cut_after_the_records(monkeypatch, lambda: erase("alice", first))
    assert (_values(backend), backend.store.sources_present([stated])) == (["4512"], set()), cut
    assert erase("bob", again) == _refusal(spelled[again])
    assert _values(backend) == ["4512"], "a refused erasure erased the fact"

    completed = erase("alice", again)
    assert _values(backend) == [], f"alice could not complete her own erasure: {completed}"
    repeated = erase("alice", again)
    assert not repeated.startswith("REFUSED"), f"a repeat of a finished erasure was refused: {repeated}"


@TOOLS
def test_a_memo_pruned_after_its_erasure_is_decided_by_every_name_it_had(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. Users: alice, denied `hr`, whose cut erasure is followed by an index of the
    memo and its prune, and the owner, whose own cut erasure repeats every name in its record
    (`red_proofs.toml#erasure-names-keep-an-older-forget`)."""
    policy = _path_rule_policy(tmp_path / "b")
    stated = _served_after_hr(backend, tmp_path, "door_code: 4512\n", policy)
    _cut_after_the_records(monkeypatch, lambda: _call_tool(backend, monkeypatch, tool, "alice", stated, policy))
    Path(stated).write_text("door_code: 4512\n", encoding="utf-8")
    if backend.name == "lite":
        backend.store.restore_forgotten([stated])  # or an index of the folder leaves the file out
    _index_as_owner(backend, tmp_path / "b" / "hr", policy)
    assert backend.store.sources_present([stated]) == {stated}, "the memo was not indexed again"
    _prune_policed(backend, tmp_path / "b" / "hr", stated, policy)

    pruned = _call_tool(backend, monkeypatch, tool, "alice", stated, policy)
    assert _values(backend) == ["4512"], f"an older erasure decided a memo pruned since: {pruned}"
    assert pruned == _refusal(stated)

    _cut_after_the_records(monkeypatch, lambda: _call_tool(backend, monkeypatch, tool, "owner", stated, policy))
    decided = _call_tool(backend, monkeypatch, tool, "alice", stated, policy)
    assert (decided, _values(backend)) == (_refusal(stated), ["4512"])
    erased = _call_tool(backend, monkeypatch, tool, "owner", stated, policy)
    assert _values(backend) == [], f"the owner could not erase the memo by its path: {erased}"


@TOOLS
def test_a_supersession_record_does_not_verify_the_path_of_a_memo(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice, allowed under `notes`. The memo no policy verified left only a
    supersession record, which says nothing of that, so its path is refused as while it was served, and
    its name is accepted (CCA FA-2-1 of run 20261223T123329Z,
    `red_proofs.toml#erasure-path-verified-by-a-supersession-record`)."""
    (tmp_path / "b" / "notes").mkdir(parents=True)
    (tmp_path / "b" / "notes" / "old.md").write_text("the old door\n", encoding="utf-8")
    stated = _unverified_memo(backend, tmp_path / "b", "---\nsupersedes: notes/old.md\n---\n")
    assert _call_tool(backend, monkeypatch, tool, "alice", stated) == _refusal(stated)
    backend.store.delete_sources([stated])
    assert backend.store.names_once_recorded([stated]) == {}, "the deletion left a record of the names"

    gone = _call_tool(backend, monkeypatch, tool, "alice", stated)
    assert backend.store.supersession_graph().successor("notes/old.md") == "notes/x.md", gone
    assert (gone, _values(backend)) == (_refusal(stated), ["4512"])

    by_name = _call_tool(backend, monkeypatch, tool, "alice", "notes/x.md")
    assert not by_name.startswith("REFUSED"), f"alice could not use the memo's name: {by_name}"
    if tool == "recall_withdraw":
        assert backend.store.supersession_graph().successor("notes/old.md") is None, by_name


def _cli_keeps_a_denied_name_denied_beside_an_allowed_path(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base: list[str], command: str
) -> None:
    policy = _path_rule_policy(tmp_path / "b")
    stated = _policed_memo(backend, tmp_path / "b", "door_code: 4512\n", policy, folder="hr")
    _state_door(backend, stated, cited="hr/x.md")
    _prune_policed(backend, tmp_path / "b", stated, policy)
    _use_policy_file(monkeypatch, tmp_path, policy)

    def erase(user: str) -> str:
        monkeypatch.setenv("RECALL_PRINCIPAL", user)
        return run_cli([*base, command, stated, "--yes"]).strip()

    answer = erase("alice")
    assert _values(backend) == ["4512"], f"the rule on the path undid the one on the name: {answer}"
    assert answer == f"EXIT: {command}: source {stated!r} is not authorized for erasure; nothing deleted"
    erased = erase("owner")
    assert _values(backend) == [], f"the owner could not erase the memo by its path: {erased}"


@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_the_cli_keeps_a_recorded_name_denied_beside_a_path_a_rule_allows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Route: the CLI command on a lite store. Users: alice, admitted to the path and denied the name,
    and the owner (`red_proofs.toml#erasure-path-rule-lifts-a-denied-recorded-name`)."""
    path = tmp_path / "memory.db"
    with LiteStore(path, dim=DIM, tenant="cli-rule") as store:
        backend = Backend("lite", store, "cli-rule", LiteEvidenceCardStore(store))
        base = ["--embedder", "hashing", "--dsn", "sqlite:///" + path.as_posix(), "--tenant", "cli-rule"]
        _cli_keeps_a_denied_name_denied_beside_an_allowed_path(backend, monkeypatch, tmp_path, base, command)


@requires_db
@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_the_cli_keeps_a_recorded_name_denied_beside_a_path_a_rule_allows_on_postgres(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Route: the CLI command on PostgreSQL. Users: alice, admitted to the path and denied the name,
    and the owner (`red_proofs.toml#erasure-path-rule-lifts-a-denied-recorded-name`)."""
    tenant = f"cli-rule-{uuid4().hex}"
    with PgVectorStore(TEST_DSN, dim=64, table=cli_table, tenant=tenant) as store:
        backend = Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))
        base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "--tenant", tenant]
        _cli_keeps_a_denied_name_denied_beside_an_allowed_path(backend, monkeypatch, tmp_path, base, command)


def _cli_decides_a_path_by_who_named_the_memo(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base: list[str], command: str,
    policed: bool,
) -> None:
    root = tmp_path / "b"
    if policed:
        stated = _policed_memo(backend, root, "door_code: 4512\n", OLDER_POLICY)
        _state_door(backend, stated, cited="notes/x.md")
    else:
        stated = _unverified_memo(backend, root)
    _use_policy_file(monkeypatch, tmp_path)

    def erase(user: str, name: str) -> str:
        monkeypatch.setenv("RECALL_PRINCIPAL", user)
        return run_cli([*base, command, name, "--yes"]).strip()

    denied = f"EXIT: {command}: source authorization denied for {stated}"
    assert (erase("alice", stated), _values(backend)) == (denied, ["4512"]), "the row is not the current policy's"
    _prune_policed(backend, root, stated)
    user = "bob" if policed else "alice"
    answer = erase(user, stated)
    assert _values(backend) == ["4512"], f"{user} erased the fact by the path: {answer}"
    assert answer == denied
    erased = erase("alice", stated if policed else "notes/x.md")
    assert _values(backend) == [], f"alice could not erase the memo: {erased}"


POLICED = pytest.mark.parametrize("policed", [False, True], ids=["no-policy", "older-policy"])


@POLICED
@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_the_cli_decides_a_path_by_a_recorded_name_only_when_a_policy_verified_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, policed: bool
) -> None:
    """Route: the CLI command on a lite store. Users: alice, allowed under `notes`, refused by path when
    no policy named the memo; bob, whom no rule admits, refused when one did, and alice erases it
    (`red_proofs.toml#erasure-path-trusts-a-recorded-unverified-name`,
    `red_proofs.toml#erasure-path-lost-to-a-verified-name`,
    `red_proofs.toml#prune-record-trusts-an-unverified-name`)."""
    path = tmp_path / "memory.db"
    with LiteStore(path, dim=DIM, tenant="cli-named") as store:
        backend = Backend("lite", store, "cli-named", LiteEvidenceCardStore(store))
        base = ["--embedder", "hashing", "--dsn", "sqlite:///" + path.as_posix(), "--tenant", "cli-named"]
        _cli_decides_a_path_by_who_named_the_memo(backend, monkeypatch, tmp_path, base, command, policed)


@requires_db
@POLICED
@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_the_cli_decides_a_path_by_a_recorded_name_only_when_a_policy_verified_it_on_postgres(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch, command: str, policed: bool
) -> None:
    """Route: the CLI command on PostgreSQL. Users: alice, refused by path when no policy named the memo;
    bob, refused when one did, and alice erases it
    (`red_proofs.toml#erasure-path-trusts-a-recorded-unverified-name`,
    `red_proofs.toml#erasure-path-lost-to-a-verified-name`,
    `red_proofs.toml#prune-record-trusts-an-unverified-name`)."""
    tenant = f"cli-named-{uuid4().hex}"
    with PgVectorStore(TEST_DSN, dim=64, table=cli_table, tenant=tenant) as store:
        backend = Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))
        base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "--tenant", tenant]
        _cli_decides_a_path_by_who_named_the_memo(backend, monkeypatch, tmp_path, base, command, policed)


def _shared_name_note(call: str, *names: str) -> str:
    return (
        f" NOTE: under a name that more than one memo had ({', '.join(map(repr, names))}), this {call} left in "
        f"place a fact of a memo no longer indexed under it; to {call} that memo, repeat with its full source path."
    )


def _not_found(name: str) -> str:
    return f"No matching source(s) found \u2014 nothing deleted: {name}."


@ERASERS
def test_a_name_two_pruned_memos_carried_is_reported(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """The value stays, so the answer is not the one for a name no memo had, and it holds no path (CCA
    SEC-001 of run 20261223T123329Z, `red_proofs.toml#shared-name-erasure-is-silent`)."""
    _write(backend, tmp_path / "a", "text of A\n")
    _state_door(backend, _write(backend, tmp_path / "b", "door_code: 4512\n"))
    _prune(backend, tmp_path / "a")
    _prune(backend, tmp_path / "b")

    result = erase(backend.store, ["x.md"])

    call = "forget" if erase is forget_memory else "withdraw"
    assert _values(backend) == ["4512"], "a name two memos carried erased the fact of one"
    assert result.message == _not_found("x.md") + _shared_name_note(call, "x.md")


@ERASERS
def test_a_name_a_served_memo_shares_with_a_pruned_one_is_reported(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """The served memo goes and the fact of the pruned one stays
    (`red_proofs.toml#shared-name-erasure-is-silent`)."""
    _state_door(backend, _write(backend, tmp_path / "b", "door_code: 4512\n"))
    _prune(backend, tmp_path / "b")
    served = _write(backend, tmp_path / "a", "text of A\n")

    result = erase(backend.store, ["x.md"])

    call = "forget" if erase is forget_memory else "withdraw"
    assert (backend.store.chunk_ids_for_sources([served]), _values(backend)) == ({}, ["4512"])
    assert _shared_name_note(call, "x.md") in result.message, result.message


@ERASERS
def test_a_repeat_by_a_shared_name_that_completes_an_erasure_says_what_it_left(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, erase: Callable[..., Any]
) -> None:
    """The first run deleted the served memo and stopped. The repeat erases the fact of that memo, by then
    no longer indexed, and leaves the fact of the other (CCA FA-1-9 of run 20261223T123329Z,
    `red_proofs.toml#shared-name-note-denies-a-completed-erasure`)."""
    _state_door(backend, _write(backend, tmp_path / "b", "door_code: 4512\n"))
    _prune(backend, tmp_path / "b")
    served = _write(backend, tmp_path / "a", "city: Turin\n")
    _state_door(backend, served, fact=CITY)
    call, did = ("forget", "Retracted") if erase is forget_memory else ("withdraw", "Withdrew")
    note = _shared_name_note(call, "x.md")

    cut = _cut_after_the_records(monkeypatch, lambda: erase(backend.store, ["x.md"]).message)
    assert backend.store.chunk_ids_for_sources([served]) == {}, "the cut run did not delete the rows"
    assert sorted(map(str, _values(backend))) == ["4512", "Turin"], "the cut run already erased a fact"
    repeat = erase(backend.store, ["x.md"])

    assert _values(backend) == ["4512"], "the repeat did not complete the erasure"
    assert repeat.message == (
        f"{_not_found('x.md')}{note} {did} 1 fact(s) that no other memo currently supports. "
        "Erased the values of 1 fact(s) from the fact ledger."
    )
    assert "NOTE: under a name" not in cut, f"the failure asks for a repeat, which says it: {cut}"


@ERASERS
def test_a_name_that_leaves_no_fact_behind_is_not_reported_as_shared(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """An unknown name and the path of the memo no fact cites leave a fact the call did not name
    (`red_proofs.toml#shared-name-note-for-a-name-not-asked`). The shared name beside the path that erases
    the fact, and a name one memo had, leave none (`red_proofs.toml#shared-name-note-for-an-erased-fact`)."""
    first = _write(backend, tmp_path / "a", "text of A\n")
    stated = _write(backend, tmp_path / "b", "door_code: 4512\n")
    _state_door(backend, stated)
    _prune(backend, tmp_path / "a")
    _prune(backend, tmp_path / "b")

    messages = {
        "unknown name": erase(backend.store, ["y.md"]).message,
        "full path": erase(backend.store, [first]).message,
    }
    assert _values(backend) == ["4512"]
    messages["name beside its path"] = erase(backend.store, ["x.md", stated]).message
    assert _values(backend) == []

    alone = _nested(backend, tmp_path / "c", "door_code: 7788\n")
    _state_door(backend, alone, cited="n/x.md")
    Path(alone).unlink()
    _index(backend, tmp_path / "c")
    messages["unique name"] = erase(backend.store, ["n/x.md"]).message
    assert _values(backend) == []

    assert [name for name, text in messages.items() if "more than one memo" in text] == []


@TOOLS
def test_the_mcp_tool_reports_a_shared_name_to_a_caller_who_may_erase_every_memo_that_had_it(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. User: alice, allowed under `notes`, the folder of both memos
    (`red_proofs.toml#shared-name-erasure-is-silent`)."""
    _pruned_namesakes(backend, tmp_path)

    answer = json.loads(_call_tool(backend, monkeypatch, tool, "alice", "notes/x.md"))

    assert _values(backend) == ["4512"], "a name two memos carried erased the fact of one"
    note = _shared_name_note(tool.removeprefix("recall_"), "notes/x.md")
    assert answer["message"] == _not_found("notes/x.md") + note


#: Each denies alice the memo under b that was once `hr/notes/x.md`: by that name, by its folder on disk,
#: and by that name though a rule on its folder allows her.
HIDDEN_FROM_ALICE: dict[str, Callable[[Path], SourceSecurityPolicy]] = {
    "name": lambda _root: NOTES_POLICY,
    "folder": lambda root: SourceSecurityPolicy(
        (_rule("notes", "alice", "owner"), _rule("hr", "alice", "owner"), _rule(str(root), "owner"))
    ),
    "name-in-an-allowed-folder": lambda root: SourceSecurityPolicy(
        (*NOTES_POLICY.rules, _rule(str(root), "alice", "owner"))
    ),
}


@TOOLS
@pytest.mark.parametrize("hidden", HIDDEN_FROM_ALICE)
def test_a_shared_name_is_answered_like_an_unknown_one_when_the_policy_hides_a_memo_that_had_it(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, hidden: str
) -> None:
    """Route: the MCP tool. Users: alice, who may erase a/notes/x.md but not b/hr/notes/x.md, and the
    owner, who may erase both. The note says another memo had the name, so alice must not get it
    (`red_proofs.toml#shared-name-note-tells-of-a-denied-memo`,
    `red_proofs.toml#shared-name-note-ignores-a-denied-path`,
    `red_proofs.toml#shared-name-note-ignores-a-denied-name`)."""
    policy = HIDDEN_FROM_ALICE[hidden](tmp_path / "b")
    _renamed_from_hr(backend, tmp_path, "door_code: 4512\n", policy)
    own = _policed_memo(backend, tmp_path / "a", "text of A\n", policy)
    _prune_policed(backend, tmp_path / "a", own, policy)

    shared = _call_tool(backend, monkeypatch, tool, "alice", "notes/x.md", policy)
    unknown = _call_tool(backend, monkeypatch, tool, "alice", "notes/y.md", policy)
    assert shared == unknown.replace("notes/y.md", "notes/x.md"), "alice was told that another memo had the name"

    told = _call_tool(backend, monkeypatch, tool, "owner", "notes/x.md", policy)
    assert _shared_name_note(tool.removeprefix("recall_"), "notes/x.md") in json.loads(told)["message"]
    assert _values(backend) == ["4512"]


def _cli_reports_a_shared_name(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base: list[str], command: str
) -> None:
    for name in ("RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", "RECALL_DSN", "RECALL_TRUST_MODE",
                 "RECALL_SOURCE_POLICY_FILE"):
        monkeypatch.delenv(name, raising=False)
    _pruned_namesakes(backend, tmp_path)

    printed = run_cli([*base, command, "notes/x.md", "--yes"])

    assert _values(backend) == ["4512"], "a name two memos carried erased the fact of one"
    assert _shared_name_note(command, "notes/x.md") in printed, printed


@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_the_cli_reports_a_shared_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    """Route: the CLI command on a lite store (`red_proofs.toml#shared-name-erasure-is-silent`)."""
    path = tmp_path / "memory.db"
    with LiteStore(path, dim=DIM, tenant="cli-note") as store:
        backend = Backend("lite", store, "cli-note", LiteEvidenceCardStore(store))
        base = ["--embedder", "hashing", "--dsn", "sqlite:///" + path.as_posix(), "--tenant", "cli-note"]
        _cli_reports_a_shared_name(backend, monkeypatch, tmp_path, base, command)


@requires_db
@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_the_cli_reports_a_shared_name_on_postgres(
    tmp_path: Path, cli_table: str, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Route: the CLI command on PostgreSQL (`red_proofs.toml#shared-name-erasure-is-silent`)."""
    tenant = f"cli-note-{uuid4().hex}"
    with PgVectorStore(TEST_DSN, dim=64, table=cli_table, tenant=tenant) as store:
        backend = Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant))
        base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "--tenant", tenant]
        _cli_reports_a_shared_name(backend, monkeypatch, tmp_path, base, command)


@contextmanager
def _cli_backend(kind: str, tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[tuple[Backend, list[str]]]:
    """A lite or PostgreSQL store with a tenant of its own, and the CLI arguments that name it."""
    tenant = f"cli-{uuid4().hex}"
    if kind == "lite":
        path = tmp_path / "memory.db"
        with LiteStore(path, dim=DIM, tenant=tenant) as lite:
            yield Backend("lite", lite, tenant, LiteEvidenceCardStore(lite)), [
                "--embedder", "hashing", "--dsn", "sqlite:///" + path.as_posix(), "--tenant", tenant,
            ]
        return
    table = request.getfixturevalue("cli_table")
    with PgVectorStore(TEST_DSN, dim=64, table=table, tenant=tenant) as store:
        yield Backend("pg", store, tenant, PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant)), [
            "--embedder", "hashing", "--dsn", TEST_DSN, "--table", table, "--tenant", tenant,
        ]


CLI_STORES = pytest.mark.parametrize("kind", ["lite", pytest.param("pg", marks=requires_db)])
COMMANDS = pytest.mark.parametrize("command", ["forget", "withdraw"])


def _hidden_folder_policy(root: Path) -> SourceSecurityPolicy:
    """alice may erase every name; a rule on `root` leaves its paths to the owner."""
    return HIDDEN_FROM_ALICE["folder"](root)


def _served_namesakes(backend: Backend, tmp_path: Path, policy: SourceSecurityPolicy) -> list[str]:
    """a/notes/x.md and b/notes/x.md, both served; their stored sources."""
    return [_policed_memo(backend, tmp_path / root, f"text of {root}\n", policy) for root in ("a", "b")]


@TOOLS
def test_the_mcp_tool_lists_the_paths_of_a_shared_name_only_to_a_caller_who_may_erase_each(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Route: the MCP tool. Users: alice, whom a rule denies the folder of the second memo, and the
    owner (CCA FA-1-5 of run 20261223T123329Z, `red_proofs.toml#ambiguity-refusal-lists-a-denied-path`)."""
    policy = _hidden_folder_policy(tmp_path / "b")
    both = _served_namesakes(backend, tmp_path, policy)

    def answer(user: str) -> str:
        try:
            return _call_tool(backend, monkeypatch, tool, user, "notes/x.md", policy)
        except ErasurePreflightRefused as refused:
            return str(refused)

    assert answer("alice") == "REFUSED: " + _not_by_that_name("notes/x.md")
    assert answer("owner") == _ambiguous("notes/x.md", *both)
    assert backend.store.sources_present(both) == set(both), "a refused erasure deleted a memo"


def test_a_withdrawal_lists_the_path_of_a_gone_namesake_only_to_a_caller_who_may_erase_it(
    backend: Backend, tmp_path: Path
) -> None:
    """Every recorded name is allowed to alice; only a rule on the folder of the plain memo denies it
    (`red_proofs.toml#ambiguity-refusal-lists-a-denied-path`)."""
    policy = _hidden_folder_policy(tmp_path / "b")
    hidden = _policed_memo(backend, tmp_path / "b", "text of B\n", policy)
    own = _policed_memo(backend, tmp_path / "a", f"{SUPERSEDES}text of A\n", policy)
    _prune_policed(backend, tmp_path / "b", hidden, policy)
    _prune_policed(backend, tmp_path / "a", own, policy)

    def refusal(user: str) -> str:
        context = AccessContext(user, backend.tenant, purpose="erasure")
        return _refused(backend, withdraw_memory, "notes/x.md", security_policy=policy, security_context=context)

    assert refusal("alice") == _not_by_that_name("notes/x.md")
    assert refusal("owner") == _ambiguous("notes/x.md", own, hidden)


@CLI_STORES
@COMMANDS
def test_the_cli_lists_the_paths_of_a_shared_name_only_to_a_caller_who_may_erase_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, kind: str, command: str
) -> None:
    """Route: the CLI preview and `--yes`. Users: alice, whom a rule denies the folder of the second
    memo, and the owner (`red_proofs.toml#ambiguity-refusal-lists-a-denied-path`)."""
    policy = _hidden_folder_policy(tmp_path / "b")
    with _cli_backend(kind, tmp_path, request) as (backend, base):
        both = _served_namesakes(backend, tmp_path, policy)
        _use_policy_file(monkeypatch, tmp_path, policy)

        def answers(user: str) -> list[str]:
            monkeypatch.setenv("RECALL_PRINCIPAL", user)
            return [run_cli([*base, command, "notes/x.md", *yes]).strip() for yes in ([], ["--yes"])]

        neutral = f"EXIT: {command}: {_not_by_that_name('notes/x.md')}; nothing deleted"
        assert answers("alice") == [neutral, neutral]
        listed = f"EXIT: {command}: {_ambiguous('notes/x.md', *both)}; nothing deleted"
        assert answers("owner") == [listed, listed]
        assert backend.store.sources_present(both) == set(both), "a refused erasure deleted a memo"


@CLI_STORES
@COMMANDS
def test_the_cli_preview_refuses_a_path_as_the_erasure_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, kind: str, command: str
) -> None:
    """Route: the CLI preview and `--yes`. Users: alice, whom a rule admits to the path and another
    denies the recorded name of the pruned memo, and the owner
    (`red_proofs.toml#cli-preview-skips-a-path-with-no-rows`,
    `red_proofs.toml#erasure-path-refusal-carries-denied-subjects`)."""
    policy = _path_rule_policy(tmp_path / "b")
    with _cli_backend(kind, tmp_path, request) as (backend, base):
        stated = _policed_memo(backend, tmp_path / "b", "door_code: 4512\n", policy, folder="hr")
        _state_door(backend, stated, cited="hr/x.md")
        _prune_policed(backend, tmp_path / "b", stated, policy)
        _use_policy_file(monkeypatch, tmp_path, policy)

        monkeypatch.setenv("RECALL_PRINCIPAL", "alice")
        answers = [run_cli([*base, command, stated, *yes]).strip() for yes in ([], ["--yes"])]
        refusal = f"EXIT: {command}: source {stated!r} is not authorized for erasure; nothing deleted"
        assert answers == [refusal, refusal]
        assert _values(backend) == ["4512"], "a refused erasure erased the fact"

        monkeypatch.setenv("RECALL_PRINCIPAL", "owner")
        preview = run_cli([*base, command, stated])
        assert f"DRY RUN: would {command} 0 source(s)" in preview, preview
        run_cli([*base, command, stated, "--yes"])
        assert _values(backend) == [], "the owner could not erase the fact by the path"


@CLI_STORES
@COMMANDS
@pytest.mark.parametrize("policed", [False, True], ids=["no-policy", "policy"])
def test_the_cli_preview_of_a_name_no_memo_had_says_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, kind: str, command: str,
    policed: bool,
) -> None:
    """Route: the CLI preview. User: alice. A control: authorizing every request refuses no mistyped name
    (`red_proofs.toml#cli-preview-refuses-an-unknown-name`; without a policy nothing is authorized)."""
    with _cli_backend(kind, tmp_path, request) as (backend, base):
        _policed_memo(backend, tmp_path / "b", "text of B\n")
        _use_policy_file(monkeypatch, tmp_path)
        monkeypatch.setenv("RECALL_PRINCIPAL", "alice")
        if not policed:
            monkeypatch.delenv("RECALL_SOURCE_POLICY_FILE")

        assert run_cli([*base, command, "notes/typo.md"]).splitlines() == [
            f"DRY RUN: would {command} 0 source(s): (none)",
            "not found (check for typos): notes/typo.md",
            "nothing deleted: re-run with --yes to actually delete.",
        ]


def test_a_cut_withdrawal_by_a_shared_name_says_to_repeat_it_by_the_path(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The served memo's name decided the first run. Its rows went, so a repeat by that name is refused
    beside the pruned memo that also had it, and only the path completes the withdrawal (CCA FA-1-3 of
    run 20261223T123329Z, `red_proofs.toml#withdraw-retry-advice-omits-the-path`)."""
    first = _write(backend, tmp_path / "a", "text of A\n")
    _prune(backend, tmp_path / "a")
    served = _write(backend, tmp_path / "b", f"{SUPERSEDES}door_code: 4512\n")
    _state_door(backend, served)

    cut = _cut_after_the_records(monkeypatch, lambda: withdraw_memory(backend.store, ["x.md"]).message)
    assert _values(backend) == ["4512"], "the cut run already erased the fact"
    advice = (
        "with the same source names, with the memo's full source path if a name is refused because another memo "
        "had it, or with its file name if the path is refused and no other memo has or had that name,"
    )
    assert cut.count(advice) == 2, cut
    assert str(tmp_path) not in cut, "the advice printed a path"

    assert _refused(backend, withdraw_memory, "x.md") == _ambiguous("x.md", first, served)
    withdraw_memory(backend.store, [served])
    assert _values(backend) == []
