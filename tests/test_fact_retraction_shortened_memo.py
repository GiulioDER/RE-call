"""A memo that loses chunks when it is indexed again: a state for its facts, never a decision.

Its lost chunk ids are recorded as the indexer's prune records a deleted memo's
(`recall.application.index_pruning`), so a forget of another memo keeps a card that cites one, and
a forget of the memo itself still erases it (CCA STAKES-002 of run 20261222T093725Z).
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall.index import Indexer
from recall.lite import LiteStore
from recall.lite.facts import LiteEvidenceCardStore, LiteFactLedger
from recall.memory_lifecycle import forget_memory, withdraw_memory
from recall.provenance_controller import DecisionCode, FactApplicationRequest, ProvenanceController
from recall.types import Chunk
from tests.fact_fixtures import NOW, evidence_card
from tests.test_fact_retraction import DOOR
from tests.test_lite_calibration import DIM, ContentWordEmbedder

SHORT = "# B\n\nThe door code is 4512.\n"
LONG = "# B\n\n" + "".join(f"{(word + ' ') * 170}\n\n" for word in ("alpha", "bravo", "charlie")) + "The door code is 4512.\n"


@pytest.fixture
def store(tmp_path: Path) -> LiteStore:
    return LiteStore(tmp_path / "memory.db", dim=DIM)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """a.md and b.md both state DOOR, b.md in its last chunk; c.md is unrelated."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "a.md").write_text("# A\n\nThe door code is 4512.\n", encoding="utf-8")
    (root / "b.md").write_text(LONG, encoding="utf-8")
    (root / "c.md").write_text("# C\n\nan unrelated memo\n", encoding="utf-8")
    return root


def _index(store: LiteStore, root: Path) -> None:
    Indexer(
        store, ContentWordEmbedder(), allow_prune=True, env={"RECALL_EMBED_CACHE": "off"},
    ).index_path(root)


def _last_chunk(store: LiteStore, path: Path) -> str:
    return max(
        (chunk for chunk in store.iter_chunks() if chunk.source == str(path)), key=lambda c: c.metadata["ord"]
    ).id


def _apply(store: LiteStore, path: Path, request_id: str, name: str = "") -> str:
    """Apply DOOR with one card citing `path`'s last chunk as `name`, or its file name; answers that chunk's id."""
    chunk = _last_chunk(store, path)
    card = evidence_card(DOOR, tenant=store.tenant, generation="g1", chunk=chunk, source=name or path.name)
    cards = LiteEvidenceCardStore(store)
    cards.put((card,))
    decision = ProvenanceController(
        tenant_id=store.tenant, generation_id="g1", cards=cards, ledger=LiteFactLedger(store),
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="stakes002-test",
    ).apply_fact(FactApplicationRequest(DOOR, (card.card_id,), request_id))
    assert decision.code in (DecisionCode.APPLIED, DecisionCode.DUPLICATE)
    return chunk


def _retracted(store: LiteStore) -> int:
    return sum(event.event_type == "retracted" for event in LiteFactLedger(store).events)


def _value_kept(store: LiteStore) -> bool:
    return any(event.fact is not None and event.fact.object == "4512" for event in LiteFactLedger(store).events)


def _listed(store: LiteStore) -> list[object]:
    from recall_mcp.provenance import current_facts_memory

    return list(current_facts_memory(store)["facts"])


@pytest.mark.parametrize("left", [SHORT, ""], ids=["shortened", "emptied"])
def test_a_memo_shortened_then_pruned_keeps_its_fact_when_another_is_forgotten(
    store: LiteStore, folder: Path, left: str
) -> None:
    """red_proofs.toml#shortened-memo-records-lost-chunks"""
    a, b = folder / "a.md", folder / "b.md"
    _index(store, folder)
    _apply(store, a, "r1")
    lost = _apply(store, b, "r2")
    b.write_text(left, encoding="utf-8")
    _index(store, folder)
    assert not store.present_chunk_ids([lost]), "the shortened memo kept its last chunk"
    b.unlink()
    _index(store, folder)

    result = forget_memory(store, ["a.md"])
    a.unlink()

    assert (_retracted(store), result.facts_retracted) == (0, 0), "a memo only shortened and pruned was read as forgotten"
    b.write_text(SHORT, encoding="utf-8")
    _index(store, folder)
    assert len(_listed(store)) == 1, "the restored memo's fact is not current"


@pytest.mark.parametrize("by", ["absolute", "relative"])
@pytest.mark.parametrize("pruned", [False, True], ids=["served", "pruned"])
def test_control_forgetting_the_shortened_memo_erases_its_lost_chunks_fact(
    store: LiteStore, folder: Path, by: str, pruned: bool
) -> None:
    """red_proofs.toml#shortened-memo-record-names-its-source"""
    b = folder / "b.md"
    _index(store, folder)
    lost = _apply(store, b, "r1")
    b.write_text(SHORT, encoding="utf-8")
    _index(store, folder)
    if pruned:
        b.unlink()
        _index(store, folder)

    result = forget_memory(store, [str(b) if by == "absolute" else "b.md"])

    assert (_retracted(store), result.facts_retracted) == (1, 1), f"the forgotten memo kept its fact: {result.message}"
    assert result.facts_redacted == 1 and not _value_kept(store), "the forgotten memo kept its fact's value"
    assert store.latest_chunk_records([lost]).get(lost) == ("forget_source_chunks", str(b)), "no forget record"


def test_control_a_memo_forgotten_then_written_again_and_shortened_is_forgotten_again(
    store: LiteStore, folder: Path
) -> None:
    """Control: the first forget recorded the same chunk ids, so the second reaches the fact by them too."""
    b = folder / "b.md"
    _index(store, folder)
    _apply(store, b, "r1")
    forget_memory(store, ["b.md"])
    store.restore_forgotten([str(b)])
    _index(store, folder)
    _apply(store, b, "r2")
    assert _value_kept(store)
    b.write_text(SHORT, encoding="utf-8")
    _index(store, folder)

    forget_memory(store, ["b.md"])

    assert _retracted(store) == 2 and not _value_kept(store), "the memo forgotten again kept its fact"


def test_forgetting_a_namesake_leaves_the_shortened_memos_fact(store: LiteStore, tmp_path: Path) -> None:
    """red_proofs.toml#shortened-memo-records-lost-chunks

    Two roots hold `x.md`. /B's was forgotten once, written again, shortened and pruned; forgetting
    /A's, by its source and then by the bare name, decides nothing about /B's.
    """
    roots = [tmp_path / "A", tmp_path / "B"]
    for root in roots:
        root.mkdir()
        (root / "x.md").write_text(LONG, encoding="utf-8")
        (root / "keep.md").write_text(f"# keep {root.name}\n", encoding="utf-8")
        _index(store, root)
    ours, theirs = (root / "x.md" for root in roots)
    forget_memory(store, [str(theirs)])
    store.restore_forgotten([str(theirs)])
    _index(store, roots[1])
    _apply(store, ours, "r1")
    lost = _apply(store, theirs, "r2")
    theirs.write_text(SHORT, encoding="utf-8")
    _index(store, roots[1])
    theirs.unlink()
    _index(store, roots[1])

    forget_memory(store, [str(ours)])
    forget_memory(store, ["x.md"])

    assert _retracted(store) == 0 and _value_kept(store), "forgetting a namesake decided the shortened memo"
    assert store.latest_chunk_records([lost])[lost] == ("prune_source_chunks", str(theirs))


@pytest.mark.parametrize(
    "text", [LONG, LONG.replace("4512", "4513"), LONG + f"\n{'delta ' * 170}\n"], ids=["unchanged", "edited", "grown"]
)
def test_an_index_that_loses_no_chunk_records_nothing_and_takes_no_lock(
    store: LiteStore, folder: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """red_proofs.toml#shortened-memo-records-only-lost-chunks"""
    import recall.provenance_controller as controller

    _index(store, folder)
    reads: list[int] = []
    locks: list[bool] = []
    real_read, real_lock = store.chunk_ids_for_sources, controller.erasure_lock_for

    def read(sources: list[str]) -> dict[str, list[str]]:
        reads.append(len(sources))
        return real_read(sources)

    def lock(ledger: object, *, shared: bool) -> Any:
        locks.append(shared)
        return real_lock(ledger, shared=shared)

    monkeypatch.setattr(store, "chunk_ids_for_sources", read)
    monkeypatch.setattr(controller, "erasure_lock_for", lock)
    (folder / "b.md").write_text(text, encoding="utf-8")
    _index(store, folder)

    assert store.latest_source_records([str(folder / "b.md")]) == {}, "an index that lost no chunk recorded one"
    assert locks == [] and len(reads) <= 1, f"an index that lost no chunk paid for a record: {locks} {reads}"


def test_a_lost_chunk_record_that_fails_keeps_the_rows(
    store: LiteStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#shortened-memo-records-before-replacing"""
    b = folder / "b.md"
    _index(store, folder)
    before = store.chunk_ids_for_sources([str(b)])
    b.write_text(SHORT, encoding="utf-8")

    def down(*args: object, **kwargs: object) -> str:
        raise RuntimeError("audit ledger unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(store, "append_audit_event", down)
        with pytest.raises(RuntimeError, match="audit ledger unavailable"):
            _index(store, folder)

    assert store.chunk_ids_for_sources([str(b)]) == before, "a failed record let the rows go"


def _keep_receipts(store: LiteStore, *memos: Path) -> None:
    """One `recall_report_use` receipt per memo, naming it by its absolute source as the tool does."""
    for memo in memos:
        store.record_operation_receipt(f"k-{memo}", json.dumps({"used": [str(memo)]}), operation="recall_report_use")


def _receipts(store: LiteStore, *memos: Path) -> list[bool]:
    return [store.get_operation_receipt(f"k-{memo}", operation="recall_report_use") is not None for memo in memos]


def _written_again(store: LiteStore, memo: Path) -> None:
    """Forget `memo` by the name a search shows, then index its folder again with the file still there."""
    forget_memory(store, [memo.name])
    store.restore_forgotten([str(memo)])
    _index(store, memo.parent)
    assert store.chunk_ids_for_sources([str(memo)]), "the memo was not indexed again"


def _drop(store: LiteStore, memo: Path, how: str) -> None:
    """Leave `memo` without chunks and its latest record a prune: emptied on disk, or unlinked."""
    if how == "emptied":
        memo.write_text("", encoding="utf-8")
    else:
        memo.unlink()
    _index(store, memo.parent)
    assert not store.chunk_ids_for_sources([str(memo)])
    assert store.latest_source_records([str(memo)])[str(memo)].kind == "prune_source_chunks"


def _root(store: LiteStore, folder: Path, text: str) -> Path:
    """`x.md` holding `text`, indexed from the new root `folder` beside another memo."""
    folder.mkdir()
    (folder / "x.md").write_text(text, encoding="utf-8")
    (folder / "keep.md").write_text(f"# keep {folder.name}\n", encoding="utf-8")
    _index(store, folder)
    return folder / "x.md"


def _uncited_pruned(store: LiteStore, folder: Path, case: str) -> Path:
    """`b.md`, cited by no card and pruned: forgotten once and written again first, or superseding `a`."""
    before, how = case.split("-")
    b = folder / "b.md"
    if before == "superseding":
        b.write_text("---\nname: b\nsupersedes: a\n---\n" + SHORT, encoding="utf-8")
    _index(store, folder)
    if before == "forgotten":
        _written_again(store, b)
    _keep_receipts(store, b, folder / "c.md")
    _drop(store, b, how)
    return b


@pytest.mark.parametrize("case", ["forgotten-emptied", "forgotten-unlinked", "indexed-emptied", "indexed-unlinked"])
def test_forgetting_a_pruned_memo_by_its_source_deletes_its_receipts(
    store: LiteStore, folder: Path, case: str
) -> None:
    """red_proofs.toml#named-pruned-memo-loses-its-receipts

    No card cites the memo, so only the call's name and the memo's own record say what it forgets."""
    b = _uncited_pruned(store, folder, case)

    forget_memory(store, [str(b)])

    assert _receipts(store, b, folder / "c.md") == [False, True], "the memo's receipt survived, or another memo's went"


@pytest.mark.parametrize("case", ["forgotten-emptied", "forgotten-unlinked", "superseding-unlinked"])
def test_a_bare_name_keeps_an_uncited_pruned_memos_receipts(store: LiteStore, folder: Path, case: str) -> None:
    """red_proofs.toml#named-pruned-memo-only-by-its-source"""
    b = _uncited_pruned(store, folder, case)

    forget_memory(store, ["b.md"])

    assert _receipts(store, b) == [True], "a bare name forgot a pruned memo no card cites"


def test_a_bare_name_two_pruned_memos_carried_keeps_both_receipts(store: LiteStore, tmp_path: Path) -> None:
    """red_proofs.toml#named-pruned-memo-only-by-its-source

    /B/x.md was forgotten, written again and pruned; /A/x.md was only pruned. Both prune records
    hold the name `x.md`, yet a pruned memo no card cites loses its receipts only when the call names
    its absolute source (`_named_and_gone`)."""
    b = _root(store, tmp_path / "B", SHORT)
    _written_again(store, b)
    _drop(store, b, "unlinked")
    a = _root(store, tmp_path / "A", SHORT)
    _drop(store, a, "unlinked")
    _keep_receipts(store, a, b)

    forget_memory(store, ["x.md"])

    assert _receipts(store, a, b) == [True, True], "a bare name two memos carried forgot a pruned one"


def test_a_bare_name_never_decides_a_cited_pruned_memo_with_an_uncited_namesake(
    store: LiteStore, tmp_path: Path
) -> None:
    """red_proofs.toml#prune-record-keeps-no-file-name

    Both roots' `x.md` are pruned and only /B's is cited, so /A's record alone says the name stood for two."""
    b = _root(store, tmp_path / "B", SHORT)
    a = _root(store, tmp_path / "A", SHORT)
    chunk = _apply(store, b, "r1")
    _drop(store, a, "unlinked")
    _drop(store, b, "unlinked")

    result = forget_memory(store, ["x.md"])

    assert store.latest_chunk_records([chunk])[chunk].kind == "prune_source_chunks", "a bare name forgot one of two memos"
    assert (result.facts_retracted, _retracted(store), _value_kept(store)) == (0, 0, True), result.message

    assert forget_memory(store, [str(b)]).facts_retracted == 1, "the absolute source no longer names the memo"


def _cited_with_an_uncited_namesake(store: LiteStore, tmp_path: Path, uncited: str = SHORT) -> tuple[Path, Path]:
    """The pruned `x.md` a card cites, under /B, and the pruned one no card cites, under /A, holding `uncited`."""
    b, a = _root(store, tmp_path / "B", SHORT), _root(store, tmp_path / "A", uncited)
    _apply(store, b, "r1")
    for memo in (a, b):
        _drop(store, memo, "unlinked")
    return b, a


def _forget_its_names(store: LiteStore, memo: Path) -> None:
    """Leave the records of `memo` as a release before 0.19.2 wrote them, with no name."""
    with store._lock:
        store._conn.execute(
            "UPDATE audit_events SET payload = json_remove(payload, '$.names', '$.aliases') WHERE source_uri = ?",
            (str(memo),),
        )
        store._conn.commit()


def _kept_note(verb: str, *names: str) -> str:
    return (
        f" NOTE: this {verb} left in place a fact or saved evidence of a memo that had the file name "
        f"{' or '.join(map(repr, names))}, "
        f"which is not enough to erase it; to {verb} that memo, repeat with its full source path."
    )


def test_a_forget_says_which_bare_name_it_declined(store: LiteStore, tmp_path: Path) -> None:
    """red_proofs.toml#declined-bare-name-is-reported"""
    b, a = _cited_with_an_uncited_namesake(store, tmp_path)

    message = forget_memory(store, ["x.md", "typo.md"]).message

    assert _kept_note("forget", "x.md") in message, f"the forget did not say it kept the cited memo's fact: {message}"
    assert str(a) not in message and str(b) not in message, "the note names a path the caller did not give"


def test_a_withdrawal_that_finds_only_the_namesake_says_the_name_was_declined(store: LiteStore, tmp_path: Path) -> None:
    """red_proofs.toml#declined-bare-name-is-reported, red_proofs.toml#declined-name-note-says-withdraw

    Only /A's memo left a supersession record, and an older release removed /B's without its name, so
    the name resolves to /A's alone."""
    b, a = _cited_with_an_uncited_namesake(store, tmp_path, "---\nname: x\nsupersedes: keep\n---\n" + SHORT)
    _forget_its_names(store, b)
    assert store.recorded_sources_for_identifiers(["x.md"]) == {"x.md": [str(a)]}

    result = withdraw_memory(store, ["x.md"])

    assert (result.sources_withdrawn, result.facts_withdrawn, _value_kept(store)) == (["x.md"], 0, True)
    assert _kept_note("withdraw", "x.md") in result.message, f"the withdrawal hid the fact it kept: {result.message}"


def test_a_forget_that_erases_a_served_namesake_says_the_name_was_declined(store: LiteStore, tmp_path: Path) -> None:
    """red_proofs.toml#declined-name-hidden-when-a-namesake-is-erased"""
    b, a = _root(store, tmp_path / "B", SHORT), _root(store, tmp_path / "A", SHORT)
    _apply(store, b, "r1")
    _drop(store, b, "unlinked")

    result = forget_memory(store, ["x.md"])

    assert result.sources_removed == ["x.md"] and not store.chunk_ids_for_sources([str(a)])
    assert (result.facts_retracted, _value_kept(store)) == (0, True), result.message
    assert _kept_note("forget", "x.md") in result.message, f"the forget hid the pruned namesake's fact: {result.message}"


def test_a_name_declined_for_one_chunk_is_reported_though_another_name_decides_the_memo(
    store: LiteStore, tmp_path: Path
) -> None:
    """red_proofs.toml#declined-name-hidden-by-another-name

    /P/B/x.md was indexed from /P/B, then shortened and indexed from /P: a card cites its lost chunk
    as `x.md`, which /A's memo carried too, and another its last chunk as `B/x.md`. An older release
    removed it without its names, or `B/x.md` would decide the whole memo."""
    (tmp_path / "P").mkdir()
    b = _root(store, tmp_path / "P" / "B", LONG)
    lost = _apply(store, b, "r1")
    b.write_text(SHORT, encoding="utf-8")
    _index(store, tmp_path / "P")
    assert {chunk.metadata["file"] for chunk in store.iter_chunks() if chunk.source == str(b)} == {"B/x.md"}
    last = _apply(store, b, "r2", name="B/x.md")
    b.unlink()
    _index(store, tmp_path / "P")
    _forget_its_names(store, b)
    _drop(store, _root(store, tmp_path / "A", SHORT), "unlinked")

    result = forget_memory(store, ["B/x.md", "x.md"])

    kinds = {chunk: record.kind for chunk, record in store.latest_chunk_records([lost, last]).items()}
    assert kinds == {lost: "prune_source_chunks", last: "forget_source_chunks"}, result.message
    assert (result.facts_retracted, _value_kept(store)) == (0, True), result.message
    assert _kept_note("forget", "B/x.md", "x.md") in result.message, f"the forget hid the chunk it left undecided: {result.message}"

    by_source = forget_memory(store, [str(b)])
    assert by_source.facts_retracted == 1 and "left in place" not in by_source.message, by_source.message


@pytest.mark.parametrize("named", ["cited", "cited-and-bare", "uncited"])
def test_a_forget_by_absolute_source_reports_no_declined_name(store: LiteStore, tmp_path: Path, named: str) -> None:
    """red_proofs.toml#declined-name-reported-though-decided, red_proofs.toml#declined-name-reported-unasked"""
    b, a = _cited_with_an_uncited_namesake(store, tmp_path)
    names = {"cited": [str(b)], "cited-and-bare": ["x.md", str(b)], "uncited": [str(a)]}[named]

    result = forget_memory(store, names)

    assert result.facts_retracted == (0 if named == "uncited" else 1), result.message
    assert "left in place" not in result.message, f"a name nobody was left to decide was reported: {result.message}"


def test_a_failed_retraction_reports_no_declined_name(
    store: LiteStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#declined-name-reported-after-a-failure"""
    _cited_with_an_uncited_namesake(store, tmp_path)

    def down(*args: object, **kwargs: object) -> object:
        raise RuntimeError("fact ledger unavailable")

    monkeypatch.setattr(LiteFactLedger, "retract_forgotten", down)
    message = forget_memory(store, ["x.md"]).message

    assert "retracting the facts these sources supported failed" in message
    assert "left in place" not in message, f"a failed erasure claimed what it kept: {message}"


def test_a_corrupt_supersession_record_does_not_stop_a_forget(store: LiteStore, folder: Path) -> None:
    """red_proofs.toml#named-pruned-memo-only-by-its-source

    The record is another memo's; the call names a served memo and a name that serves nothing."""
    _index(store, folder)
    store.append_audit_event(
        "supersession_forgotten", {"scope": "chunks", "file": "z.md", "claims": "corrupt"}, source_uri="/other/z.md",
    )
    try:
        outcome: object = forget_memory(store, ["a.md", "gone.md"]).sources_removed
    except TypeError as error:
        outcome = error

    assert outcome == ["a.md"], "an unrelated corrupt record stopped the forget"
    assert not store.chunk_ids_for_sources([str(folder / "a.md")])


def test_forgetting_a_served_namesake_keeps_the_pruned_memos_receipts(store: LiteStore, tmp_path: Path) -> None:
    """red_proofs.toml#recorded-sources-keep-pruned-ones"""
    b = _root(store, tmp_path / "B", SHORT)
    _written_again(store, b)
    _drop(store, b, "unlinked")
    a = _root(store, tmp_path / "A", SHORT)
    _keep_receipts(store, a, b)

    forget_memory(store, ["x.md"])

    assert _receipts(store, a, b) == [False, True], "forgetting the served memo forgot its pruned namesake"


def test_forgetting_another_memo_keeps_a_pruned_memos_receipts(store: LiteStore, folder: Path) -> None:
    """A control with no ledger row: the call names neither the pruned memo's source nor its name."""
    b = folder / "b.md"
    _index(store, folder)
    _written_again(store, b)
    _apply(store, b, "r1")
    _keep_receipts(store, b)
    _drop(store, b, "unlinked")

    forget_memory(store, ["c.md"])

    assert _receipts(store, b) == [True], "forgetting another memo forgot the pruned one"


def test_a_pruned_memo_indexed_again_before_the_redaction_keeps_its_receipts(store: LiteStore, folder: Path) -> None:
    """red_proofs.toml#named-pruned-memo-served-again-keeps-receipts"""
    from recall.fact_redaction import fact_redactor_for
    from recall.fact_retraction import prepare_fact_erasure

    b = folder / "b.md"
    _index(store, folder)
    _keep_receipts(store, b)
    _drop(store, b, "emptied")
    erasure = prepare_fact_erasure(
        LiteFactLedger(store), store, None, named=[str(b)], erased=[], redactor=fact_redactor_for(store),
    )
    b.write_text(SHORT, encoding="utf-8")
    _index(store, folder)

    erasure.redact()

    assert _receipts(store, b) == [True], "a memo served again lost its receipts"


class _Recorder:
    """A primary or shadow store that notes what the write does to it, in order."""

    tenant = "t"
    generation_id = "g"

    def __init__(self, name: str, held: list[list[str]], log: list[str]) -> None:
        self.name, self.held, self.log = name, held, log

    def chunk_ids_for_sources(self, sources: list[str]) -> dict[str, list[str]]:
        self.log.append(f"read {self.name}")
        return {"/n/b.md": self.held.pop(0)}

    def append_audit_event(self, kind: str, payload: dict[str, Any], *, source_uri: str) -> str:
        self.log.append(f"record {source_uri} {payload['chunk_ids']}")
        return "event"

    def replace_sources(self, *args: object) -> int:
        self.log.append(f"replace {self.name}")
        return 1


@pytest.mark.parametrize("dual", [False, True], ids=["plain", "shadow"])
def test_the_erasure_lock_spans_the_second_read_the_record_and_the_replacement(
    monkeypatch: pytest.MonkeyPatch, dual: bool
) -> None:
    """red_proofs.toml#shortened-memo-lock-covers-the-replacement

    The shadow case also pins the lock order of a forget: the erasure lock, then the outbox. `k2`
    was erased between the two reads, so only the second read may decide the record.
    """
    import recall.fact_retraction as retraction
    import recall.provenance_controller as controller

    log: list[str] = []
    environments: list[dict[str, str]] = []

    @contextmanager
    def noted(what: str) -> Iterator[None]:
        log.append(f"take {what}")
        yield
        log.append(f"release {what}")

    monkeypatch.setattr(retraction, "fact_ledger_for", lambda _store, env=None: environments.append(env or {}))
    monkeypatch.setattr(controller, "erasure_lock_for", lambda _ledger, *, shared: noted(f"erasure shared={shared}"))
    primary = _Recorder("primary", [["k0", "k1", "k2"], ["k0", "k1"]], log)
    indexer = Indexer(
        primary, ContentWordEmbedder(), env={"RECALL_EMBED_CACHE": "off", "PROBE": "1"},
    )
    if dual:
        indexer._shadow = SimpleNamespace(
            store=_Recorder("shadow", [["k0", "s1"], ["k0", "s1"]], log), embedder=ContentWordEmbedder(),
            control_plane=SimpleNamespace(index_event=lambda *args, **kwargs: noted("outbox")),
        )
    kept = [Chunk("k0", "/n/b.md", "short", {"file": "b.md"})]
    indexer._flush(["/n/b.md"], kept, ["short"], list(kept), ["short"])

    read = ["read primary", "read shadow"] if dual else ["read primary"]
    write = ["take outbox", "replace primary", "replace shadow", "release outbox"] if dual else ["replace primary"]
    lost = ["k1", "s1"] if dual else ["k1"]
    assert log == [
        *read, "take erasure shared=True", *read, f"record /n/b.md {lost}", *write, "release erasure shared=True",
    ], f"the write left the erasure lock: {log}"
    assert [env.get("PROBE") for env in environments] == ["1"], "the lock was looked up without the Indexer's environment"
