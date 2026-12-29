"""A pruned memo whose `supersedes:` still waits for a person is erased by the names any gone memo is.

Pruning keeps the waiting declaration (`recall.supersession_hold`), and an erasure must find the memo to
clear it. That record is not a row: a file name still decides a gone memo only when it is that memo's alone
(`tests/test_erasure_by_file_name.py`), and every name recorded for the memo must be allowed.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from recall.embeddings import HashingEmbedder
from recall.index import Indexer
from recall.memory_lifecycle import ErasureNotAuthorized, forget_memory, withdraw_memory
from recall.provenance_controller import DecisionCode
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.types import Chunk
from tests.fact_fixtures import NOW
from tests.test_erasure_by_file_name import (
    ERASERS, NOTES_POLICY, SUPERSEDES, TOOLS, _ambiguous, _call_tool, _cut_after_the_records, _index, _index_as_owner,
    _index_from_subfolder, _nested, _not_by_that_name, _policed_memo, _prune, _records, _refusal, _refused, _rule, _state_door,
    _values, _withdrawn, _write,
)
from tests.test_fact_redaction import CITY, Backend, _fact, backend as backend


def _index_as_an_agent(backend: Backend, root: Path, **policy: Any) -> None:
    Indexer(
        backend.store, HashingEmbedder(dim=backend.store._dim), allow_prune=True, env={"RECALL_EMBED_CACHE": "off"},
        indexed_via="recall_index", **policy,
    ).index_path(root)


def _held(backend: Backend, source: str) -> tuple[str, ...]:
    standing = backend.store.supersession_standing([source]).get(source)
    return standing.held if standing else ()


def _pruned_while_held(backend: Backend, root: Path) -> str:
    """`root`/x.md, which states DOOR and whose declaration waits for a person, pruned; its stored source."""
    root.mkdir()
    (root / "x.md").write_text(f"{SUPERSEDES}door_code: 4512\n", encoding="utf-8")
    (root / f"{root.name}-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    _index_as_an_agent(backend, root)
    source = str(root / "x.md")
    _state_door(backend, source)
    _prune(backend, root)
    assert _held(backend, source) == ("old.md",), "the prune lost the waiting declaration"
    return source


@ERASERS
def test_a_name_a_held_memo_shared_with_a_gone_one_erases_neither(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """`red_proofs.toml#withdrawal-name-skips-plain-namesakes`."""
    plain = _write(backend, tmp_path / "a", "city: Turin\n")
    _state_door(backend, plain, fact=CITY)
    _prune(backend, tmp_path / "a")
    held = _pruned_while_held(backend, tmp_path / "b")

    refusal = _refused(backend, erase, "x.md")

    assert sorted(map(str, _values(backend))) == ["4512", "Turin"], "a name two gone memos had erased a fact"
    assert refusal == _ambiguous("x.md", plain, held)
    erase(backend.store, [held])
    assert (_values(backend), _held(backend, held)) == (["Turin"], ()), "the full path did not erase the held memo alone"


@ERASERS
def test_a_held_memo_does_not_make_the_name_of_a_stored_one_ambiguous(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """`red_proofs.toml#held-memo-shares-the-name-of-a-stored-one`."""
    held = _pruned_while_held(backend, tmp_path / "b")
    stored = _write(backend, tmp_path / "a", "city: Turin\n")
    _state_door(backend, stored, fact=CITY)

    refusal = _refused(backend, erase, "x.md")

    assert refusal == "", "a stored memo could not be erased by its name"
    assert (_values(backend), _held(backend, held)) == (["4512"], ("old.md",))
    assert backend.store.sources_present([stored]) == set()


def test_a_cut_forget_by_a_name_a_held_memo_had_says_to_repeat_it_by_the_path(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stored memo's name decided the first run. Its rows went, so a repeat by that name is refused beside the
    held memo, and only the path completes the forget (CCA STAKES-004 of run 20261227T183554Z,
    `red_proofs.toml#withdraw-retry-advice-omits-the-path`)."""
    held = _pruned_while_held(backend, tmp_path / "b")
    stored = _write(backend, tmp_path / "a", "city: Turin\n")
    _state_door(backend, stored, fact=CITY)

    cut = _cut_after_the_records(monkeypatch, lambda: forget_memory(backend.store, ["x.md"]).message)
    assert sorted(map(str, _values(backend))) == ["4512", "Turin"], "the cut run already erased a fact"
    advice = (
        "with the same source names, with the memo's full source path if a name is refused because another memo "
        "had it, or with its file name if the path is refused and no other memo has or had that name,"
    )
    assert cut.count(advice) == 2, cut
    assert str(tmp_path) not in cut, "the advice printed a path"

    assert _refused(backend, forget_memory, "x.md") == _ambiguous("x.md", stored, held)
    forget_memory(backend.store, [stored])
    assert (_values(backend), _held(backend, held)) == (["4512"], ("old.md",)), "the path did not finish the forget"


def _held_memo_renamed_x_md(backend: Backend, root: Path, **policy: Any) -> str:
    """`root`/n/x.md, which states DOOR and whose declaration waits, indexed as `n/x.md` and then as `x.md`; its
    stored source."""
    memo = root / "n" / "x.md"
    memo.parent.mkdir(parents=True)
    memo.with_name(f"{root.name}-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    for folder, edit in ((root, ""), (memo.parent, "edited\n")):
        memo.write_text(f"{SUPERSEDES}door_code: 4512\n{edit}", encoding="utf-8")
        _index_as_an_agent(backend, folder, **policy)
    _state_door(backend, str(memo))
    assert backend.store.erasure_subjects([str(memo)]) == {str(memo): {"x.md"}}, "the memo was not renamed"
    return str(memo)


@ERASERS
def test_an_earlier_name_erases_a_held_memo_whole_once_it_is_gone(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """While the memo is stored as `x.md`, the name `n/x.md` erases nothing
    (`red_proofs.toml#held-memo-missed-by-an-earlier-name`)."""
    source = _held_memo_renamed_x_md(backend, tmp_path / "a")

    erase(backend.store, ["n/x.md"])
    assert (_values(backend), _held(backend, source)) == (["4512"], ("old.md",))
    assert backend.store.sources_present([source]) == {source}, "a former name erased a stored memo"

    _prune(backend, tmp_path / "a" / "n")
    assert _held(backend, source) == ("old.md",), "the prune lost the waiting declaration"
    result = erase(backend.store, ["n/x.md"])

    assert (_values(backend), _held(backend, source)) == ([], ()), result.message
    assert result.sources_not_found == [], result.message


@ERASERS
def test_an_earlier_name_a_held_memo_shared_with_a_gone_one_erases_neither(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """`red_proofs.toml#held-memo-missed-by-an-earlier-name`."""
    held = _held_memo_renamed_x_md(backend, tmp_path / "a")
    _prune(backend, tmp_path / "a" / "n")
    plain = _nested(backend, tmp_path / "b", "city: Turin\n")
    _state_door(backend, plain, cited="n/x.md", fact=CITY)
    Path(plain).unlink()
    _index(backend, tmp_path / "b")

    refusal = _refused(backend, erase, "n/x.md")

    assert refusal == _ambiguous("n/x.md", held, plain)
    assert sorted(map(str, _values(backend))) == ["4512", "Turin"], "a name two gone memos had erased a fact"
    assert _held(backend, held) == ("old.md",)


def test_an_earlier_name_withdraws_what_a_held_memo_superseded(backend: Backend, tmp_path: Path) -> None:
    """The memo's first declaration took effect; the one an agent added waits
    (`red_proofs.toml#held-memo-counted-as-stored`)."""
    source = _nested(backend, tmp_path / "a", f"{SUPERSEDES}door_code: 4512\n")
    Path(source).write_text("---\nsupersedes: [old.md, older.md]\n---\ndoor_code: 4512\n", encoding="utf-8")
    _index_as_an_agent(backend, Path(source).parent)
    _state_door(backend, source)
    Path(source).unlink()
    _index(backend, Path(source).parent)
    standing = backend.store.supersession_standing([source])[source]
    assert (standing.effective, standing.held) == (("old.md",), ("older.md",))

    withdraw_memory(backend.store, ["n/x.md"])

    assert backend.store.supersession_standing([source]) == {}, "the withdrawn memo still retires what it replaced"
    assert _values(backend) == []


@TOOLS
def test_a_held_memo_is_not_erased_under_a_name_recorded_after_a_denied_one(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """alice may erase `notes`, not `hr`; the memo was `hr/notes/x.md` before it was `notes/x.md`
    (`red_proofs.toml#held-memo-skips-the-recorded-names`)."""
    owner = {
        "security_policy": NOTES_POLICY,
        "security_context": AccessContext("owner", backend.tenant, purpose="indexing"),
    }
    memo = tmp_path / "b" / "hr" / "notes" / "x.md"
    memo.parent.mkdir(parents=True)
    memo.with_name("b-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    memo.write_text(f"{SUPERSEDES}door_code: 4512\n", encoding="utf-8")
    _index_as_an_agent(backend, tmp_path / "b", **owner)
    memo.write_text(f"{SUPERSEDES}door_code: 4512\nedited\n", encoding="utf-8")
    _index_as_an_agent(backend, tmp_path / "b" / "hr", **owner)
    _state_door(backend, str(memo), cited="notes/x.md")
    memo.unlink()
    _index_as_an_agent(backend, tmp_path / "b" / "hr", **owner)
    assert _held(backend, str(memo)) == ("old.md",)

    answer = _call_tool(backend, monkeypatch, tool, "alice", "notes/x.md")

    assert _values(backend) == ["4512"], f"alice erased the fact of a memo recorded under a denied name: {answer}"
    _call_tool(backend, monkeypatch, tool, "owner", "notes/x.md")
    assert (_values(backend), _held(backend, str(memo))) == ([], ())


def _refused_to_alice(
    backend: Backend, erase: Callable[..., Any], policy: SourceSecurityPolicy, *names: str
) -> tuple[str, tuple[str, ...]]:
    """What `erase` answers alice for `names`: the words of the refusal, "" when it did not refuse, and the denied
    names it carries."""
    try:
        erase(
            backend.store, list(names), security_policy=policy,
            security_context=AccessContext("alice", backend.tenant, purpose="erasure"),
        )
    except ErasureNotAuthorized as refused:
        return str(refused), refused.denied_subjects
    return "", ()


@ERASERS
def test_a_shared_earlier_name_does_not_tell_the_denied_name_a_stored_memo_has_now(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """alice may erase the gone a/n/x.md. b/hr/n/x.md was `n/x.md` too and is now `hr/n/x.md`, which she did not
    type (`red_proofs.toml#erasure-refusal-tells-the-name-a-memo-has-now`)."""
    policy = SourceSecurityPolicy((
        _rule("n", "alice", "owner"), _rule("x.md", "alice", "owner"), _rule("hr", "owner"), _rule("a-other.md", "owner"),
    ))
    owner = {"security_policy": policy, "security_context": AccessContext("owner", backend.tenant, purpose="indexing")}
    held = _held_memo_renamed_x_md(backend, tmp_path / "a", **owner)
    Path(held).unlink()
    _index_as_an_agent(backend, tmp_path / "a" / "n", **owner)
    stored = tmp_path / "b" / "hr" / "n" / "x.md"
    stored.parent.mkdir(parents=True)
    for folder in (tmp_path / "b" / "hr", tmp_path / "b"):
        stored.write_text(f"city: Turin\nindexed from {folder.name}\n", encoding="utf-8")
        _index_as_owner(backend, folder, policy)
    _state_door(backend, str(stored), cited="hr/n/x.md", fact=CITY)
    assert backend.store.erasure_subjects([str(stored)]) == {str(stored): {"hr/n/x.md"}}

    answer = _refused_to_alice(backend, erase, policy, "n/x.md")

    assert answer == (_not_by_that_name("n/x.md"), ())
    assert sorted(map(str, _values(backend))) == ["4512", "Turin"], "a refused name erased a fact"
    assert _held(backend, held) == ("old.md",)
    assert backend.store.sources_present([str(stored)]) == {str(stored)}


@ERASERS
def test_a_name_a_stored_memo_has_now_tells_the_denied_one_on_its_other_row(
    backend: Backend, erase: Callable[..., Any]
) -> None:
    """`red_proofs.toml#erasure-refusal-hides-the-denied-name-of-a-named-memo`"""
    source = "/data/a.md"
    backend.store.upsert(
        [Chunk(name, source, "a memo", {"file": f"{name}/a.md"}) for name in ("notes", "hr")],
        [[1.0] * backend.store._dim] * 2,
    )

    answer = _refused_to_alice(backend, erase, NOTES_POLICY, "notes/a.md")

    assert answer == ("source 'hr/a.md' is not authorized for erasure", ("hr/a.md",))
    assert backend.store.sources_present([source]) == {source}


def _policed_and_pruned_while_held(
    backend: Backend, root: Path, folder: str, policy: SourceSecurityPolicy | None
) -> str:
    """`root`/`folder`/x.md, which states DOOR, indexed and pruned under `policy` while its declaration waits."""
    indexed = {} if policy is None else {
        "security_policy": policy,
        "security_context": AccessContext("owner", backend.tenant, purpose="indexing"),
    }
    memo = root / folder / "x.md"
    memo.parent.mkdir(parents=True)
    memo.with_name("b-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    memo.write_text(f"{SUPERSEDES}door_code: 4512\n", encoding="utf-8")
    _index_as_an_agent(backend, root, **indexed)
    _state_door(backend, str(memo), cited=f"{folder}/x.md")
    memo.unlink()
    _index_as_an_agent(backend, root, **indexed)
    assert _held(backend, str(memo)) == ("old.md",)
    return str(memo)


@pytest.mark.parametrize("last", [False, True], ids=["former-name", "last-name"])
@ERASERS
def test_a_name_an_unverified_memo_once_had_does_not_tell_that_it_is_unverified(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any], last: bool
) -> None:
    """a/n/x.md is gone, and `n/x.md` was its former or its last name. b/n/x.md had that name too and is stored as
    `x.md`, which no policy verified (`red_proofs.toml#erasure-refusal-tells-that-a-memo-is-unverified`)."""
    policy = SourceSecurityPolicy((
        _rule("n", "alice", "owner"), _rule("x.md", "alice", "owner"), _rule("a-other.md", "owner"),
    ))
    if last:
        held = _policed_and_pruned_while_held(backend, tmp_path / "a", "n", policy)
    else:
        owner = {
            "security_policy": policy, "security_context": AccessContext("owner", backend.tenant, purpose="indexing"),
        }
        held = _held_memo_renamed_x_md(backend, tmp_path / "a", **owner)
        Path(held).unlink()
        _index_as_an_agent(backend, tmp_path / "a" / "n", **owner)
    stored = _nested(backend, tmp_path / "b", "city: Turin\n")
    _index_from_subfolder(backend, stored, "the city: Turin\n")
    _state_door(backend, stored, fact=CITY)

    answer = _refused_to_alice(backend, erase, policy, "n/x.md")

    assert answer == (_not_by_that_name("n/x.md"), ())
    reindex = ("source identity must be verified before erasure; reindex under the current policy", ())
    assert _refused_to_alice(backend, erase, policy, "x.md") == reindex
    assert _refused_to_alice(backend, erase, policy, "n/x.md", "x.md") == reindex
    assert sorted(map(str, _values(backend))) == ["4512", "Turin"], "a refused name erased a fact"
    assert (_held(backend, held), backend.store.sources_present([stored])) == (("old.md",), {stored})


@TOOLS
@pytest.mark.parametrize("earlier", [NOTES_POLICY, None], ids=["earlier-policy", "no-policy"])
def test_a_held_memo_is_erased_under_a_policy_newer_than_its_prune(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, earlier: SourceSecurityPolicy | None
) -> None:
    """The memo is gone, so no index can verify it again: its allowed name decides
    (`red_proofs.toml#held-memo-asked-for-a-reindex`)."""
    held = _policed_and_pruned_while_held(backend, tmp_path / "b", "notes", earlier)
    policy = SourceSecurityPolicy((*NOTES_POLICY.rules, _rule("extra", "owner")))

    answer = _call_tool(backend, monkeypatch, tool, "alice", "notes/x.md", policy)

    assert (_values(backend), _held(backend, held)) == ([], ()), answer


def _forgotten_then_pruned_again(backend: Backend, root: Path, header: str) -> str:
    """`root`/notes/x.md, forgotten by its name after its DOOR replaced 1111, then indexed again with `header`, as
    `x.md` and as `notes/x.md`, and pruned; all under no policy. Its stored source."""
    memo = root / "notes" / "x.md"
    memo.parent.mkdir(parents=True)
    memo.with_name("b-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    memo.write_text("door_code: 4512\n", encoding="utf-8")
    _index_as_an_agent(backend, root)
    backend.remember("old.md")
    assert backend.apply(_fact("door_code", "1111"), "old.md", "apply-old-door") == DecisionCode.APPLIED
    _state_door(backend, str(memo), cited="notes/x.md", links=("old.md",))
    forget_memory(backend.store, ["notes/x.md"])
    assert (_values(backend), _current(backend)) == (["1111"], []), "the forget did not leave 1111 superseded"
    # A lite store leaves a forgotten file out of an index of its folder until the file itself is indexed.
    for indexed, text in ((memo, "new text\n"), (root, "new text\nedited\n")):
        memo.write_text(f"{header}{text}", encoding="utf-8")
        _index_as_an_agent(backend, indexed)
        assert backend.store.sources_present([str(memo)]) == {str(memo)}, "the memo was not indexed again"
    memo.unlink()
    _index_as_an_agent(backend, root)
    assert backend.store.sources_present([str(memo)]) == set(), "the memo was not pruned"
    assert _held(backend, str(memo)) == (("old.md",) if header else ())
    return str(memo)


def _current(backend: Backend) -> list[object]:
    return [event.fact.object for event in backend.ledger().current(tenant_id=backend.tenant, now=NOW) if event.fact]


def _notes_policy_and_x_md_for(*principals: str) -> SourceSecurityPolicy:
    return SourceSecurityPolicy((*NOTES_POLICY.rules, _rule("x.md", *principals)))


@pytest.mark.parametrize("header", [SUPERSEDES, ""], ids=["held", "plain"])
def test_an_allowed_name_withdraws_the_forgotten_fact_of_a_held_memo(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: str
) -> None:
    """Route: the MCP tool recall_withdraw. User: alice, allowed every recorded name while no rule matches the
    path. A memo that declared nothing gives the same answer
    (`red_proofs.toml#held-memo-keeps-its-forgotten-fact`)."""
    source = _forgotten_then_pruned_again(backend, tmp_path / "b", header)
    policy = _notes_policy_and_x_md_for("alice", "owner")

    answer = _call_tool(backend, monkeypatch, "recall_withdraw", "alice", "notes/x.md", policy)

    assert (_withdrawn(backend), _current(backend)) == (1, ["1111"]), f"the forgotten fact stays: {answer}"
    assert _held(backend, source) == ()


def test_an_allowed_name_leaves_the_forgotten_fact_of_a_held_memo_with_a_denied_name(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Route: the MCP tool recall_withdraw. User: alice, denied `x.md`, which the memo was before its last name
    (`red_proofs.toml#held-memo-asked-for-a-reindex`)."""
    source = _forgotten_then_pruned_again(backend, tmp_path / "b", SUPERSEDES)
    policy = _notes_policy_and_x_md_for("owner")

    answer = _call_tool(backend, monkeypatch, "recall_withdraw", "alice", "notes/x.md", policy)

    assert (_held(backend, source), _withdrawn(backend), _current(backend)) == (("old.md",), 0, []), answer
    assert answer == "REFUSED: " + _not_by_that_name("notes/x.md")


def _pruned_after_replacing_1111(backend: Backend, root: Path, header: str, *former: str) -> str:
    """`root`/notes/x.md, whose DOOR replaced 1111, indexed once from each folder of `former` below `root` and then as
    `notes/x.md`, and pruned; all under no policy. Its stored source."""
    memo = root / "notes" / "x.md"
    memo.parent.mkdir(parents=True)
    memo.with_name("b-other.md").write_text("an unrelated memo\n", encoding="utf-8")
    for folder in (*former, "."):
        memo.write_text(f"{header}door_code: 4512\nindexed from {folder}\n", encoding="utf-8")
        _index_as_an_agent(backend, root / folder)
    backend.remember("old.md")
    assert backend.apply(_fact("door_code", "1111"), "old.md", "apply-old-door") == DecisionCode.APPLIED
    _state_door(backend, str(memo), cited="notes/x.md", links=("old.md",))
    memo.unlink()
    _index_as_an_agent(backend, root)
    assert backend.store.sources_present([str(memo)]) == set(), "the memo was not pruned"
    assert _held(backend, str(memo)) == (("old.md",) if header else ())
    return str(memo)


@pytest.mark.parametrize("header", [SUPERSEDES, ""], ids=["held", "plain"])
def test_the_name_that_forgot_a_held_memo_withdraws_its_fact(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: str
) -> None:
    """Route: the MCP tools. User: alice, who forgets the pruned memo and then withdraws it, both by `notes/x.md`. A
    memo that declared nothing gives the same answer (`red_proofs.toml#pruned-memo-erased-by-name-recorded-by-path`)."""
    _pruned_after_replacing_1111(backend, tmp_path / "b", header)
    forgot = _call_tool(backend, monkeypatch, "recall_forget", "alice", "notes/x.md")
    assert (_values(backend), _current(backend)) == (["1111"], []), forgot

    answer = _call_tool(backend, monkeypatch, "recall_withdraw", "alice", "notes/x.md")

    assert (_withdrawn(backend), _current(backend)) == (1, ["1111"]), f"the forgotten fact stays: {answer}"


@pytest.mark.parametrize("header", [SUPERSEDES, ""], ids=["held", "plain"])
def test_a_cut_withdrawal_of_a_held_memo_is_completed_by_its_name(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: str
) -> None:
    """Route: the MCP tool recall_withdraw. User: alice, whose first call stops before its fact step
    (`red_proofs.toml#pruned-memo-erased-by-name-recorded-by-path`)."""
    _forgotten_then_pruned_again(backend, tmp_path / "b", header)
    policy = _notes_policy_and_x_md_for("alice", "owner")

    def withdraw() -> str:
        return _call_tool(backend, monkeypatch, "recall_withdraw", "alice", "notes/x.md", policy)

    cut = _cut_after_the_records(monkeypatch, withdraw)
    assert (_withdrawn(backend), _current(backend)) == (0, []), f"the cut call already withdrew the fact: {cut}"

    repeated = withdraw()

    assert (_withdrawn(backend), _current(backend)) == (1, ["1111"]), f"the repeat left the fact: {repeated}"


@pytest.mark.parametrize("repeat", ["n/x.md", "x.md"], ids=["former-name", "last-name"])
def test_a_cut_withdrawal_by_a_former_name_is_completed_by_either_name(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repeat: str
) -> None:
    """Route: the MCP tool recall_withdraw. User: alice, allowed both names of a memo whose `supersedes:` took
    effect and which was forgotten by its last name while stored; her first call gives the former one
    (`red_proofs.toml#pruned-memo-erased-by-name-recorded-by-path`)."""
    source = _nested(backend, tmp_path / "b", f"{SUPERSEDES}door_code: 4512\n")
    _index_from_subfolder(backend, source, f"{SUPERSEDES}door_code: 4512\nedited\n")
    backend.remember("old.md")
    assert backend.apply(_fact("door_code", "1111"), "old.md", "apply-old-door") == DecisionCode.APPLIED
    _state_door(backend, source, links=("old.md",))
    forget_memory(backend.store, ["x.md"])
    assert (_values(backend), _current(backend)) == (["1111"], []), "the forget did not leave 1111 superseded"
    policy = SourceSecurityPolicy((_rule("n", "alice"), _rule("x.md", "alice")))

    def withdraw(name: str) -> str:
        return _call_tool(backend, monkeypatch, "recall_withdraw", "alice", name, policy)

    cut = _cut_after_the_records(monkeypatch, lambda: withdraw("n/x.md"))
    assert (_withdrawn(backend), _current(backend)) == (0, []), f"the cut call already withdrew the fact: {cut}"

    repeated = withdraw(repeat)

    assert (_withdrawn(backend), _current(backend)) == (1, ["1111"]), f"the repeat left the fact: {repeated}"


@pytest.mark.parametrize("by_path", [False, True], ids=["names", "name-and-path"])
@pytest.mark.parametrize("forgotten", [False, True], ids=["stored", "forgotten"])
def test_a_held_memo_is_not_recorded_under_a_name_the_call_gave_for_another(
    backend: Backend, tmp_path: Path, forgotten: bool, by_path: bool
) -> None:
    """One forget names `x.md`, which stands for another memo, and the pruned one, `x.md` once. The other is
    stored under that file name, or had the bare source `x.md` and was forgotten by it before. `x.md` then takes
    back only the fact of the other (`red_proofs.toml#gone-memo-recorded-under-a-name-its-records-hold`)."""
    pruned = _pruned_after_replacing_1111(backend, tmp_path / "b", SUPERSEDES, "notes")
    if forgotten:
        backend.store.upsert([Chunk("bare", "x.md", "city: Turin", {})], [[1.0] * backend.store._dim])
        _state_door(backend, "x.md", fact=CITY)
        forget_memory(backend.store, ["x.md"])
        assert _held(backend, pruned) == ("old.md",), "the name of the other memo erased the pruned one"
    else:
        _state_door(backend, _write(backend, tmp_path / "a", "city: Turin\n"), fact=CITY)
    assert pruned in backend.store.sources_once_named(["x.md"])["x.md"]
    forget_memory(backend.store, ["x.md", pruned if by_path else "notes/x.md"])
    assert (_values(backend), _current(backend)) == (["1111"], []), "the forgets did not erase both facts"

    answer = withdraw_memory(backend.store, ["x.md"])

    assert (_withdrawn(backend), _current(backend)) == (1, []), f"the fact of the pruned memo came back: {answer.message}"
    withdraw_memory(backend.store, [pruned])
    assert (_withdrawn(backend), _current(backend)) == (2, ["1111"]), "its own path no longer takes back its fact"


def test_a_withdrawal_takes_back_nothing_of_a_later_memo_that_has_a_former_name(
    backend: Backend, tmp_path: Path
) -> None:
    """The pruned memo, `x.md` once, is forgotten by `x.md`. Another memo, stored later as `x.md`, is forgotten by
    its path; withdrawing the first by its path leaves that one forgotten
    (`red_proofs.toml#gone-memo-recorded-under-a-name-its-records-hold`)."""
    first = _pruned_after_replacing_1111(backend, tmp_path / "b", SUPERSEDES, "notes")
    forget_memory(backend.store, ["x.md"])
    later = _write(backend, tmp_path / "a", "city: Turin\n")
    _state_door(backend, later, fact=CITY)
    forget_memory(backend.store, [later])
    assert (_values(backend), _current(backend), _withdrawn(backend)) == (["1111"], [], 0), "the forgets failed"

    answer = withdraw_memory(backend.store, [first])

    assert (_withdrawn(backend), _current(backend)) == (1, ["1111"]), f"the later memo was withdrawn: {answer.message}"


def test_the_name_that_forgot_a_held_memo_withdraws_nothing_when_a_former_one_is_denied(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Route: the MCP tools. The owner forgets the memo, which was `x.md` first, by `notes/x.md`; alice, denied
    `x.md`, cannot withdraw it by that name
    (`red_proofs.toml#decided-record-keeps-only-the-names-cited`)."""
    source = _pruned_after_replacing_1111(backend, tmp_path / "b", SUPERSEDES, "notes")
    policy = _notes_policy_and_x_md_for("owner")
    assert {"x.md", "notes/x.md"} <= backend.store.names_once_recorded([source])[source]
    forgot = _call_tool(backend, monkeypatch, "recall_forget", "owner", "notes/x.md", policy)
    assert (_values(backend), _current(backend)) == (["1111"], []), forgot

    answer = _call_tool(backend, monkeypatch, "recall_withdraw", "alice", "notes/x.md", policy)

    assert (_withdrawn(backend), _current(backend)) == (0, []), f"a denied name was passed over: {answer}"
    _call_tool(backend, monkeypatch, "recall_withdraw", "owner", "notes/x.md", policy)
    assert (_withdrawn(backend), _current(backend)) == (1, ["1111"])


@ERASERS
def test_a_held_memo_erased_by_its_path_is_not_recorded_under_a_former_name(
    backend: Backend, tmp_path: Path, erase: Callable[..., Any]
) -> None:
    """The fact cites `x.md`; no call and no card gave `n/x.md`
    (`red_proofs.toml#pruned-memo-erased-by-path-recorded-by-name`)."""
    source = _held_memo_renamed_x_md(backend, tmp_path / "a")
    _prune(backend, tmp_path / "a" / "n")
    assert "n/x.md" in backend.store.names_once_recorded([source])[source]

    erase(backend.store, [source])

    aliases = [payload["aliases"] for kind, payload in _records(backend, source) if kind == "forget_source_aliases"]
    assert [source] in aliases, aliases
    assert backend.store.sources_forgotten_as(["n/x.md"]) == {}, "the path recorded a name nobody gave"


@pytest.mark.parametrize(
    ("allowed", "facts"), [(("owner",), (0, [])), (("alice", "owner"), (1, ["1111"]))], ids=["denied", "allowed"]
)
def test_a_callers_own_memo_reaches_the_forgotten_fact_of_a_held_namesake_only_by_allowed_names(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, allowed: tuple[str, ...],
    facts: tuple[int, list[str]],
) -> None:
    """Route: the MCP tool recall_withdraw. User: alice, whose stored k/notes/x.md the name stands for. The held
    memo was `x.md` before it had that name too, so its forgotten fact is withdrawn, and 1111 is current again,
    only when she is allowed `x.md` (`red_proofs.toml#forgotten-fact-reached-beside-a-denied-recorded-name`)."""
    policy = _notes_policy_and_x_md_for(*allowed)
    held = _forgotten_then_pruned_again(backend, tmp_path / "b", SUPERSEDES)
    own = _policed_memo(backend, tmp_path / "k", "city: Turin\n", policy)

    answer = _call_tool(backend, monkeypatch, "recall_withdraw", "alice", "notes/x.md", policy)

    assert (_withdrawn(backend), _current(backend)) == facts, answer
    assert (_held(backend, held), backend.store.sources_present([own])) == (("old.md",), set()), answer


@TOOLS
def test_a_refusal_does_not_tell_the_denied_name_of_a_held_memo(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """A rule allows alice the path, none allows the name (`red_proofs.toml#held-memo-asked-for-a-reindex`)."""
    policy = SourceSecurityPolicy((*NOTES_POLICY.rules, _rule(str(tmp_path / "b"), "alice", "owner")))
    held = _policed_and_pruned_while_held(backend, tmp_path / "b", "hr", policy)

    answer = _call_tool(backend, monkeypatch, tool, "alice", held, policy)

    assert answer == _refusal(held)
    assert _values(backend) == ["4512"]
