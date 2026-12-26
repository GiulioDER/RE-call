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
from recall.memory_lifecycle import withdraw_memory
from recall.security_policy import AccessContext, SourceSecurityPolicy
from tests.test_erasure_by_file_name import (
    ERASERS, NOTES_POLICY, SUPERSEDES, TOOLS, _ambiguous, _call_tool, _index, _nested, _prune, _refusal,
    _refused, _rule, _state_door, _values, _write,
)
from tests.test_fact_redaction import CITY, Backend, backend as backend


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
    """`red_proofs.toml#held-memo-decided-by-a-shared-name`."""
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
