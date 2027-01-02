"""The memo tools erase a memo by its own stored addresses.

`tests/test_assistant_erasure_names.py` holds which names stand for a memo. Here, for a name that does:

- A1 a memory filed under the memo's full path or its `file://` URI is left, whether or not the memo has a row or
  a file.
- A2 a memo stored under both addresses goes whole, rows and facts, and is listed once, by the name the caller
  typed, also when one of the two has no row left.
- A3 a refusal repeats that name and tells no stored address.
- A5 a call that keeps the memo because its text is stored under another name has written nothing.
- A4 the memo's file goes last: a row that arrives while the memo is erased keeps the file, the call fails as
  incomplete, and a repeat finishes.
- A6 a memory is the memo only when its stored address is the memo's path or its `file://` URI, letter for letter.
  One whose address is written in another way is another memory, whatever the address leads to.
- A7 a path typed through a link asks for the memory stored at that address, where there is one: the call is refused,
  and the memo is left. With none there it stands for the memo.
- A8 a path typed through a link is never answered as not found while a memory is stored at that address.
- A9 with nothing stored at the address typed, a full path through a link is answered as the memo's full path is: a
  memory that only shares the memo's name does not refuse it once the memo's file is gone. A short one is answered as
  the memo's short name is: such a memory refuses it until the memo has neither a file nor a row.
- A10 the address of the memo that a refusal prints is one `recall forget` takes as printed, and it erases the memo alone.
  So is each other address it lists, for that memory, unless it holds a character that is printed as an escape.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from recall import memory_lifecycle, object_access
from recall.chunk_records import PRUNE_SOURCE_CHUNKS
from recall_mcp.assistant import AssistantMemos
from tests.conftest import TEST_DSN
from tests.lite_cli_support import run_cli
from tests.test_assistant_erasure_names import TOOLS, _policy, _tool
from tests.test_assistant_postgres import promote_local
from tests.test_exact_address_erasure import ALL, COLOUR, KEY, OTHER, SECOND, WALNUT, Memory, kinds, memory as memory
from tests.test_fact_redaction import CITY
from tests.test_generations import manager as manager
from tests.test_stated_facts_postgres import DOOR, body

EACH = pytest.mark.parametrize("tool", ["recall_forget", "recall_withdraw", "recall_forget_memo"])


@pytest.fixture(autouse=True)
def memo_folder(memory: Memory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(memory.root))
    monkeypatch.setenv("RECALL_ASSISTANT_MEMOS", str(memory.path.parent))


def _by_id(call: Callable[..., str], tool: str) -> str:
    return call(tool, **({"memo_id": "note-0001"} if tool == "recall_forget_memo" else {"sources": ["note-0001"]}))


@kinds("legacy", "generation")
@EACH
@pytest.mark.parametrize("on_disk", [True, False], ids=["file", "no-file"])
def test_a_memory_filed_under_the_memos_full_address_is_left(memory: Memory, on_disk: bool, tool: str) -> None:
    """A1 for a memo with no row. red_proofs.toml#assistant-memo-erased-by-names
    red_proofs.toml#assistant-memo-kept-for-a-memory-filed-under-it
    red_proofs.toml#assistant-memo-with-no-file-erased-by-names"""
    if on_disk:
        memory.path.write_bytes(body(text=COLOUR))
    memory.place(OTHER, file=memory.by_path)
    memory.place(SECOND, file=memory.by_uri)
    answer = _by_id(_tool(memory.store), tool)
    assert memory.stored(OTHER, SECOND) == [True, True], f"another memory was erased for the memo: {answer}"
    assert not answer.startswith("RAISED"), answer
    said = json.loads(answer)
    if tool == "recall_forget_memo":
        assert said["deleted"] == int(on_disk), answer
    else:
        assert said["sources_removed" if tool == "recall_forget" else "sources_withdrawn"] == [], answer
    assert not memory.path.exists(), f"the memo's file is left: {answer}"


@kinds("generation")
@TOOLS
def test_a_memo_with_one_of_two_addresses_left_is_listed_once(memory: Memory, tool: str, field: str) -> None:
    """A2 for a row at the memo's path beside an address only a build's manifest lists.
    red_proofs.toml#assistant-memo-half-found-is-reported-missing"""
    memory.remember()
    memory.store.delete_sources([memory.by_uri])
    memory.place(memory.by_path)
    assert memory.stored(*memory.addresses) == [True, False] and memory.path.exists(), "not the state meant"
    answer = _by_id(_tool(memory.store), tool)
    assert not answer.startswith("RAISED"), answer
    said = json.loads(answer)
    assert (said[field], said["sources_not_found"], said["chunks_removed"]) == (["note-0001"], [], 1), answer
    assert not any(address in answer for address in memory.addresses), f"the answer gives an address: {answer}"
    assert (memory.stored(memory.by_path), memory.path.exists()) == ([False], False), answer


@kinds("generation")
@EACH
def test_both_values_of_a_memo_stored_twice_are_erased(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """A2 for a fact cited from each address. red_proofs.toml#assistant-memo-erased-under-one-address"""
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", memory.path.parent.as_uri())
    memory.build(body([DOOR]))
    memory.cite(memory.place(memory.by_path, file=KEY), CITY)
    assert memory.keeps(DOOR["object"]) and memory.keeps(CITY.object), "a value is not in the ledger"
    answer = _by_id(_tool(memory.store), tool)
    left = [value for value in (DOOR["object"], CITY.object) if memory.keeps(value)]
    assert (left, memory.stored(*memory.addresses), memory.path.exists()) == ([], [False, False], False), answer


@kinds("legacy", "generation")
@TOOLS
@pytest.mark.parametrize("asked", ["path", "id"])
def test_a_memo_without_its_file_loses_only_its_own_rows(memory: Memory, asked: str, tool: str, field: str) -> None:
    """A1 and A2 for a memo whose file somebody deleted, with a row at each address.
    red_proofs.toml#assistant-memo-with-no-file-erased-by-names"""
    memory.remember()
    memory.place(memory.by_uri if memory.source == memory.by_path else memory.by_path)
    memory.place(OTHER, file=memory.by_path)
    memory.path.unlink(missing_ok=True)
    name = memory.by_path if asked == "path" else "note-0001"
    answer = _tool(memory.store)(tool, sources=[name])
    assert memory.stored(*memory.addresses, OTHER) == [False, False, True], answer
    said = json.loads(answer)
    assert (said[field], said["sources_not_found"], said["chunks_removed"]) == ([name], [], 2), answer


@kinds("generation")
@EACH
def test_a_refusal_of_a_memo_id_names_no_address(memory: Memory, tool: str) -> None:
    """A3 under a policy on file names, for a row the caller may erase beside an older record of the other address
    that holds no verified name. red_proofs.toml#assistant-erasure-denied-address-is-told"""
    policy = _policy({"memos": "local"})
    memory.path.write_bytes(body(text=COLOUR))
    memory.place(memory.by_path, file=KEY, security_policy_digest=policy.digest)
    older = {"chunk_ids": ["older"], "names": sorted([KEY, memory.by_uri]), "aliases": [KEY]}
    memory.store.append_audit_event(PRUNE_SOURCE_CHUNKS, older, source_uri=memory.by_uri)
    refusal = _by_id(_tool(memory.store, policy), tool)
    assert (memory.stored(memory.by_path), memory.path.exists()) == ([True], True), f"something was erased: {refusal}"
    assert refusal.startswith("RAISED ErasureNotAuthorized") and "'note-0001'" in refusal, refusal
    assert not any(address in refusal for address in memory.addresses), f"the refusal tells an address: {refusal}"


@kinds("legacy", "generation")
@EACH
def test_a_row_that_arrives_before_the_file_goes_keeps_the_file(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """A4. red_proofs.toml#assistant-memo-file-deleted-beside-a-row"""
    memory.remember()
    if memory.kind == "legacy":
        memory.path.write_bytes(body(text=COLOUR))
    arrived: list[str] = []

    def then_a_row(erase: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: Any, **kwargs: Any) -> Any:
            result = erase(*args, **kwargs)
            if not arrived:
                arrived.append(memory.place(memory.by_path))
            return result

        return run

    for name in ("forget_memory", "withdraw_memory"):
        monkeypatch.setattr(memory_lifecycle, name, then_a_row(getattr(memory_lifecycle, name)))
    first = _by_id(_tool(memory.store), tool)
    assert len(arrived) == 1, f"no row arrived: {first}"
    assert (memory.stored(memory.by_path), memory.path.exists()) == ([True], True), first
    assert first.startswith("RAISED") and "incomplete" in first, f"the call is not reported incomplete: {first}"
    second = _by_id(_tool(memory.store), tool)
    assert (memory.stored(*memory.addresses), memory.path.exists()) == ([False, False], False), second


@kinds("generation")
@TOOLS
def test_a_memo_kept_for_another_copy_of_its_text_is_not_marked(memory: Memory, tool: str, field: str) -> None:
    """A5 for a memo with a file and no row that a build's manifest lists, beside another file of the same name and
    bytes. red_proofs.toml#assistant-memo-copy-looked-for-after-the-erasure"""
    copy = memory.root / "note-0001.md"
    for path in (memory.path, copy):
        path.write_bytes(body(text=COLOUR))
    promote_local(memory.generations, memory.root, ["garden.md", KEY, copy.name], "build-copied")
    statement = "DELETE FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s"
    assert memory.sql(statement, memory.store.tenant, memory.by_uri) == 1
    before = memory.store.forgotten_source_aliases(memory.addresses), memory.marks()
    answer = _tool(memory.store)(tool, sources=[memory.by_path])
    after = memory.store.forgotten_source_aliases(memory.addresses), memory.marks()
    assert answer.startswith("RAISED"), f"the copy was passed over: {answer}"
    assert (memory.stored(copy.as_uri()), memory.path.exists()) == ([True], True), answer
    assert after == before, f"a memo that was kept is recorded as erased: {answer}"


@kinds("generation")
@EACH
@pytest.mark.parametrize("linked", ["file", "folder"])
def test_a_memory_whose_file_became_a_link_to_the_memo_is_left(memory: Memory, linked: str, tool: str) -> None:
    """A1 for a memory built from a file of its own, which was then replaced by a link to the memo, or whose folder
    was replaced by a link to the memo's folder: a short name the two have is refused, and the memo's full path
    erases the memo alone.
    red_proofs.toml#assistant-memo-owns-what-a-link-leads-to"""
    name = "note-0001.md" if linked == "file" else "older/note-0001.md"
    other = memory.root / name
    other.parent.mkdir(exist_ok=True)
    other.write_text(f"{WALNUT}\n", encoding="utf-8")
    memory.path.write_bytes(body(text=COLOUR))
    promote_local(memory.generations, memory.root, ["garden.md", KEY, name], "build-linked")
    statement = "UPDATE recall_chunks_v1 SET metadata = metadata || %s::jsonb WHERE tenant_id = %s AND source_uri = %s"
    memory.sql(statement, json.dumps({"file": other.name}), memory.store.tenant, other.as_uri())
    assert other.as_uri() in memory.store.sources_for_identifiers([other.name])[other.name], "it is filed otherwise"
    other.unlink()
    try:
        if linked == "file":
            other.symlink_to(memory.path)
        else:
            other.parent.rmdir()
            other.parent.symlink_to(memory.path.parent, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        pytest.skip("creating a symlink needs a privilege on Windows")
    both = [memory.by_uri, other.as_uri()]
    assert memory.stored(*both) == [True, True], "not the state meant"
    call = _tool(memory.store)
    refusal = _by_id(call, tool)
    assert memory.stored(*both) == [True, True], f"another memory was erased for the memo: {refusal}"
    assert refusal.startswith("RAISED") and memory.path.exists(), refusal
    answer = call("recall_withdraw" if tool == "recall_withdraw" else "recall_forget", sources=[memory.by_path])
    assert memory.stored(*both) == [False, True], f"the full path did not erase the memo alone: {answer}"
    assert not answer.startswith("RAISED") and not memory.path.exists(), answer


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        pytest.skip("creating a symlink needs a privilege on Windows")


def _through_a_link(memory: Memory, filed: str, *, memo: bool) -> str:
    """A memory of the folder `older`, its `file` being `filed`, whose folder then became a link to the memo folder;
    the memo itself is stored too if `memo`. The memory's stored address."""
    other = memory.root / "older/note-0001.md"
    other.parent.mkdir()
    other.write_text(f"{WALNUT}\n", encoding="utf-8")
    memory.path.write_bytes(body(text=COLOUR))
    if memory.kind == "generation":
        names = ["garden.md", "older/note-0001.md", *([KEY] if memo else [])]
        promote_local(memory.generations, memory.root, names, "build-linked")
        stored = other.as_uri()
        memory.sql(
            "UPDATE recall_chunks_v1 SET metadata = metadata || %s::jsonb WHERE tenant_id = %s AND source_uri = %s",
            json.dumps({"file": filed}), memory.store.tenant, stored,
        )
    else:
        stored = memory.place(str(other), file=filed) and str(other)
        if memo:
            memory.remember()
    other.unlink()
    other.parent.rmdir()
    _link(other.parent, memory.path.parent)
    assert memory.stored(stored, memory.source) == [True, memo], "not the state meant"
    return stored


@ALL
@EACH
@pytest.mark.parametrize("leads_to", ["another-file", "the-memo"])
def test_a_memory_whose_address_is_written_otherwise_is_left(memory: Memory, leads_to: str, tool: str) -> None:
    """A6 for an address that reads as the memo's path only when its segments are folded.
    red_proofs.toml#assistant-memo-owns-an-address-that-folds-to-its-path"""
    if leads_to == "another-file":
        (memory.root / "area/deep").mkdir(parents=True)
        (memory.root / "area/memos").mkdir()
        (memory.root / "area" / KEY).write_text(f"{WALNUT}\n", encoding="utf-8")
        _link(memory.root / "link", memory.root / "area/deep")
    other = os.path.join(memory.root, "link" if leads_to == "another-file" else "memos", "..", "memos", "note-0001.md")
    memory.path.write_bytes(body(text=COLOUR))
    memory.remember()
    memory.place(other, file=KEY)
    refusal = _by_id(_tool(memory.store), tool)
    assert memory.stored(other) == [True], f"another memory was erased for the memo: {refusal}"
    assert refusal.startswith("RAISED ErasureRequestInvalid"), refusal
    assert (memory.stored(memory.source), memory.path.exists()) == ([True], True), refusal


@kinds("lite")
@pytest.mark.parametrize("inside", [False, True], ids=["outside-root", "inside-root"])
def test_assistant_checks_lexical_source_root_before_filesystem_access(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, inside: bool,
) -> None:
    """red_proofs.toml#assistant-erasure-source-uri-resolves-before-root-check"""
    base = memory.root if inside else memory.root.parent
    candidate = base / "other %20 memo.md"
    candidate.write_text(WALNUT, encoding="utf-8")
    uri = candidate.as_uri()
    memory.place(uri, file=memory.path.name)
    assistant = AssistantMemos(memory.path.parent, index_root=memory.root)
    decode, exists = object_access.local_path_for, os.path.exists
    events: list[tuple[str, bool]] = []

    def decode_lexically(value: str, *, resolve: bool = True) -> Path:
        if value == uri:
            events.append(("decode", resolve))
        return decode(value, resolve=False)

    def observe_exists(path: Any) -> bool:
        if path == candidate:
            events.append(("exists", True))
        return exists(path)

    with monkeypatch.context() as patch:
        patch.setattr(object_access, "local_path_for", decode_lexically)
        patch.setattr(os.path, "exists", observe_exists)
        _, _, other_sources = assistant._stored_sources(memory.store, memory.path)

    assert (uri in other_sources) == (not inside)
    assert events == [("decode", False)] + ([("exists", True)] if inside else [])


@kinds("lite")
def test_assistant_keeps_a_source_with_a_resolved_target_outside_the_root(
    memory: Memory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#assistant-erasure-resolved-source-outside-root-is-ignored"""
    candidate = memory.root / "other memo.md"
    candidate.write_text(WALNUT, encoding="utf-8")
    target = memory.root.parent / "other local memo.md"
    target.write_text(WALNUT, encoding="utf-8")
    uri = candidate.as_uri()
    memory.place(uri, file=memory.path.name)
    assistant = AssistantMemos(memory.path.parent, index_root=memory.root)
    resolve = Path.resolve

    def follow_test_link(path: Path, strict: bool = False) -> Path:
        return target if path == candidate else resolve(path, strict=strict)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", follow_test_link)
        _, _, other_sources = assistant._stored_sources(memory.store, memory.path)

    assert uri in other_sources


@ALL
@EACH
@pytest.mark.parametrize("spelled", ["fragment", "query", "host", "percent"])
def test_a_memory_at_another_spelling_of_the_memos_uri_is_left(memory: Memory, spelled: str, tool: str) -> None:
    """A6 for an address another program stored: the id is refused, and the memo's full path erases the memo alone on a
    lite store and is refused on PostgreSQL, where the memory is filed under the memo's path.
    red_proofs.toml#assistant-memo-owns-another-spelling-of-its-uri"""
    memory.path.write_bytes(body(text=COLOUR))
    memory.remember()
    other = {
        "fragment": f"{memory.by_uri}#part-2", "query": f"{memory.by_uri}?rev=1",
        "host": memory.by_uri.replace("file:///", "file://localhost/"),
        "percent": memory.by_uri.replace("/note-", "/%6Eote-"),
    }[spelled]
    memory.place(other, file=KEY)
    call = _tool(memory.store)
    refusal = _by_id(call, tool)
    assert memory.stored(other) == [True], f"another memory was erased for the memo: {refusal}"
    assert refusal.startswith("RAISED ErasureRequestInvalid"), refusal
    assert (memory.stored(memory.source), memory.path.exists()) == ([True], True), refusal
    answer = call("recall_withdraw" if tool == "recall_withdraw" else "recall_forget", sources=[memory.by_path])
    assert memory.stored(other) == [True], f"another memory was erased for the memo's full path: {answer}"
    left = memory.kind != "lite"
    assert (memory.stored(memory.source), memory.path.exists()) == ([left], left), answer


TYPED = pytest.mark.parametrize("asked", ["full", "short", "slash"])


def _typed(memory: Memory, folder: str, asked: str) -> str:
    """The path of the memo's file name in `folder`: in full, under the index root, or ending in a separator."""
    short = f"{folder}/note-0001.md"
    return {"full": str(memory.root / short), "short": short, "slash": f"{folder}/note-0001/"}[asked]


@ALL
@TOOLS
@TYPED
@pytest.mark.parametrize("on_disk", [True, False], ids=["file", "no-file"])
def test_a_path_through_a_link_does_not_erase_the_memo_for_another_memory(
    memory: Memory, on_disk: bool, asked: str, tool: str, field: str
) -> None:
    """A7 for a memory filed under its file name alone. The cases of a full path on a lite store or on a table without
    generations are controls: the name as typed is the stored address.
    red_proofs.toml#assistant-erasure-address-typed-is-not-compared
    red_proofs.toml#assistant-erasure-address-typed-keeps-its-last-separator"""
    stored = _through_a_link(memory, "note-0001.md", memo=True)
    if not on_disk:
        memory.path.unlink()
    answer = _tool(memory.store)(tool, sources=[_typed(memory, "older", asked)])
    assert memory.stored(memory.source, stored) == [True, True], f"the memo was erased for the address typed: {answer}"
    assert answer.startswith("RAISED ErasureRequestInvalid"), answer
    assert memory.path.exists() == on_disk, answer


@ALL
@TOOLS
@TYPED
@pytest.mark.parametrize("on_disk", [True, False], ids=["file", "no-file"])
def test_an_address_that_holds_a_memory_is_not_answered_as_not_found(
    memory: Memory, on_disk: bool, asked: str, tool: str, field: str
) -> None:
    """A8 for a memo with no row, with a file or with none, and a memory filed as an index files it. The cases of a
    short path beside the memo's file, and those of a full path on a lite store or on a table without generations, are
    controls: that name was compared already.
    red_proofs.toml#assistant-erasure-address-typed-is-not-compared
    red_proofs.toml#assistant-erasure-address-typed-is-compared-only-for-a-memo"""
    stored = _through_a_link(memory, "older/note-0001.md", memo=False)
    if not on_disk:
        memory.path.unlink()
    answer = _tool(memory.store)(tool, sources=[_typed(memory, "older", asked)])
    assert answer.startswith("RAISED ErasureRequestInvalid"), f"a memory still stored was not told of: {answer}"
    assert (memory.stored(stored), memory.path.exists()) == ([True], on_disk), f"something was erased: {answer}"


@ALL
@TOOLS
@TYPED
def test_a_path_through_a_link_still_stands_for_the_memo(memory: Memory, asked: str, tool: str, field: str) -> None:
    """A7 with nothing stored at the address typed. red_proofs.toml#assistant-erasure-memo-is-its-own-rival"""
    memory.path.write_bytes(body(text=COLOUR))
    memory.remember()
    _link(memory.root / "mine", memory.path.parent)
    typed = _typed(memory, "mine", asked)
    answer = _tool(memory.store)(tool, sources=[typed])
    assert not answer.startswith("RAISED"), answer
    said = json.loads(answer)
    assert (said[field], said["sources_not_found"]) == ([typed], []), answer
    assert (memory.stored(memory.source), memory.path.exists()) == ([False], False), answer


@ALL
@TOOLS
@TYPED
def test_a_finished_erasure_repeated_through_a_link_is_not_found(
    memory: Memory, asked: str, tool: str, field: str
) -> None:
    """A9 for a memo that is gone, beside a memory of the same file name.
    red_proofs.toml#assistant-erasure-namesake-refuses-a-memo-that-is-gone"""
    memory.path.write_bytes(body(text=COLOUR))
    memory.remember()
    memory.place(OTHER, file="note-0001.md")
    _link(memory.root / "mine", memory.path.parent)
    call, typed = _tool(memory.store), _typed(memory, "mine", asked)
    first = call(tool, sources=[typed])
    assert (memory.stored(memory.source, OTHER), memory.path.exists()) == ([False, True], False), first
    again = call(tool, sources=[typed])
    assert not again.startswith("RAISED"), f"a finished erasure is refused when it is repeated: {again}"
    said = json.loads(again)
    assert (said[field], said["sources_not_found"], memory.stored(OTHER)) == ([], [memory.source], [True]), again


@ALL
@TOOLS
@pytest.mark.parametrize("on_disk", [True, False], ids=["file", "no-file"])
def test_a_full_path_through_a_link_is_answered_as_the_memos_own(
    memory: Memory, on_disk: bool, tool: str, field: str
) -> None:
    """A9 beside a memory filed under the memo's path: the memo goes alone, except on PostgreSQL while its file is
    there, where its own full path is refused too. Those cases are controls.
    red_proofs.toml#assistant-erasure-full-path-through-a-link-held-to-the-short-name"""
    memory.path.write_bytes(body(text=COLOUR))
    memory.remember()
    memory.place(OTHER, file=KEY)
    _link(memory.root / "mine", memory.path.parent)
    if not on_disk:
        memory.path.unlink()
    answer = _tool(memory.store)(tool, sources=[_typed(memory, "mine", "full")])
    kept = on_disk and memory.kind != "lite"
    assert memory.stored(memory.source, OTHER) == [kept, True], answer
    assert (answer.startswith("RAISED ErasureRequestInvalid"), memory.path.exists()) == (kept, kept), answer


@ALL
@TOOLS
def test_a_short_path_through_a_link_is_answered_as_the_memos_short_name(
    memory: Memory, tool: str, field: str
) -> None:
    """A9 for a memo with a row and no file, beside a memory filed under the memo's path.
    red_proofs.toml#assistant-erasure-memo-judged-by-its-file-alone"""
    memory.path.write_bytes(body(text=COLOUR))
    memory.remember()
    memory.place(OTHER, file=KEY)
    _link(memory.root / "mine", memory.path.parent)
    memory.path.unlink()
    answer = _tool(memory.store)(tool, sources=[_typed(memory, "mine", "short")])
    assert memory.stored(memory.source, OTHER) == [True, True], f"a short name that two memories have erased one: {answer}"
    assert answer.startswith("RAISED ErasureRequestInvalid"), answer


@ALL
@TOOLS
@pytest.mark.parametrize("typed", ["double-slash", "no-ending"])
def test_a_full_path_is_compared_as_it_was_typed(memory: Memory, typed: str, tool: str, field: str) -> None:
    """A8 for another way to write the memo's own path, once the memo's file is gone.
    red_proofs.toml#assistant-erasure-full-path-compared-only-in-its-clean-form"""
    memory.path.write_bytes(body(text=COLOUR))
    memory.remember()
    other = {"double-slash": memory.by_path.replace("note-", "/note-"), "no-ending": memory.by_path.removesuffix(".md")}[typed]
    memory.place(other, file=OTHER)
    memory.path.unlink()
    answer = _tool(memory.store)(tool, sources=[other])
    assert memory.stored(other) == [True] and answer.startswith("RAISED ErasureRequestInvalid"), (
        f"a memory still stored at the path typed was not told of: {answer}")
    assert memory.stored(memory.source) == [True], f"the memo was erased for a refused path: {answer}"


def _forget_in_a_terminal(memory: Memory, monkeypatch: pytest.MonkeyPatch, address: str) -> str:
    where = {
        "lite": ["--dsn", f"sqlite:///{(memory.root.parent / 'store.db').as_posix()}"],
        "legacy": ["--dsn", TEST_DSN, "--table", getattr(memory.store, "table", "")],
        "generation": ["--serving-dsn", TEST_DSN],
    }[memory.kind]
    if memory.kind == "generation":
        monkeypatch.setenv("RECALL_INDEX_MODE", "generation")
    return run_cli(["--embedder", "hashing", *where, "--tenant", memory.store.tenant, "forget", address, "--yes"])


@ALL
def test_an_address_with_a_backslash_that_a_refusal_prints_is_the_stored_one(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A10 for addresses that hold a backslash: of a Windows path, of a network share, and one or two in a folder's name.
    A line break in an address stays escaped. red_proofs.toml#assistant-erasure-refusal-doubles-a-backslash
    red_proofs.toml#assistant-erasure-refusal-prints-a-line-break"""
    typed = [r"C:\Notes\new\note-0001.md", r"\\server\share\note-0001.md", r"/other/a\b/note-0001.md", r"/other/a\\b/note-0001.md"]
    broken = "/other/a\nb/note-0001.md"
    memory.path.write_bytes(body(text=COLOUR))
    memory.remember()
    for address in [*typed, broken]:
        memory.place(address, file="note-0001.md")
    refusal = _tool(memory.store)("recall_forget", sources=["note-0001"])
    assert refusal.startswith("RAISED ErasureRequestInvalid"), refusal
    assert memory.stored(memory.source, *typed, broken) == [True] * 6, refusal
    assert "\n" not in refusal and r"'/other/a\nb/note-0001.md'" in refusal, f"a line break is printed: {refusal!r}"
    printed = re.findall("'([^']+)'", refusal.partition("the stored memories [")[2].partition("]")[0])
    assert sorted(printed) == sorted([memory.source, *typed, r"/other/a\nb/note-0001.md"]), f"not as stored: {refusal}"
    for count, address in enumerate(typed, 1):
        said = _forget_in_a_terminal(memory, monkeypatch, address)
        assert memory.stored(*typed) == [False] * count + [True] * (4 - count), f"not that memory alone: {said}"
    assert memory.stored(memory.source, broken) == [True, True] and memory.path.exists(), "the memo was erased too"


@ALL
@pytest.mark.parametrize("beside", ["another-folder", "linked-folder"])
def test_the_terminal_erases_the_memo_by_the_address_a_refusal_prints(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, beside: str
) -> None:
    """A10 for the two states RE-call itself leaves: a file of the same name in another indexed folder, asked by the id,
    and a folder that became a link to the memo folder, asked by its path.
    red_proofs.toml#assistant-erasure-refusal-leaves-out-the-memos-address
    red_proofs.toml#terminal-forget-erases-by-the-file-name"""
    if beside == "linked-folder":
        other, asked = _through_a_link(memory, "older/note-0001.md", memo=True), "older/note-0001.md"
    else:
        memory.path.write_bytes(body(text=COLOUR))
        memory.remember()
        other, asked = str(memory.root.parent / "journal/note-0001.md"), "note-0001"
        memory.place(other, file="note-0001.md")
    refusal = _tool(memory.store)("recall_forget", sources=[asked])
    assert refusal.startswith("RAISED ErasureRequestInvalid"), refusal
    assert (memory.stored(memory.source, other), memory.path.exists()) == ([True, True], True), refusal
    printed = re.findall("'([^']+)'", refusal.partition("the stored memories [")[2].partition("]")[0])
    assert sorted(printed) == sorted([memory.source, other]), f"the refusal does not print both addresses: {refusal}"

    said = _forget_in_a_terminal(memory, monkeypatch, next(address for address in printed if address != other))
    assert memory.stored(memory.source, other) == [False, True], f"not the memo alone: {said}"
    assert "EXIT" not in said and "RAISED" not in said, said
    memory.path.unlink()
    again = _tool(memory.store)("recall_forget", sources=[str(memory.path)])
    assert json.loads(again)["sources_not_found"] == [memory.source], f"the memo is not gone: {again}"
    assert memory.stored(other) == [True], again


#: The platform is the only reason to skip: the walk of `docs/verify/assistant.md` runs these on Windows and reports an
#: exit code alone, so a skip there would pass unseen.
WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows reads a path in any letter case, and has drives")


@pytest.fixture
def drive(memory: Memory) -> Iterator[str]:
    """A free drive letter that stands for the index root while the test runs."""
    letters = (f"{letter}:" for letter in "ZYXWVUTSRQP")
    free = next(d for d in letters if subprocess.run(["subst", d, str(memory.root)], capture_output=True).returncode == 0)
    yield free
    subprocess.run(["subst", free, "/D"], check=True)


@WINDOWS
@kinds("lite")
@TOOLS
def test_a_path_typed_in_another_letter_case_is_another_address(memory: Memory, tool: str, field: str) -> None:
    """A7 for a path that Windows reads as the memo's own. Not seen failing: no proof run is on Windows."""
    memory.path.write_bytes(body(text=COLOUR))
    memory.remember()
    other = str(memory.root / "MEMOS" / "note-0001.md")
    memory.place(other, file="note-0001.md")
    answer = _tool(memory.store)(tool, sources=["MEMOS/note-0001.md"])
    assert memory.stored(memory.source, other) == [True, True], f"the memo was erased for the address typed: {answer}"
    assert answer.startswith("RAISED ErasureRequestInvalid") and memory.path.exists(), answer


@WINDOWS
@kinds("lite")
@TOOLS
def test_a_path_from_a_drives_current_folder_stands_for_the_memo(
    memory: Memory, drive: str, tool: str, field: str
) -> None:
    """A7 for a path that names a drive and no root, so that it is no full address to compare. Not seen failing: no
    proof run is on Windows."""
    memory.path.write_bytes(body(text=COLOUR))
    memory.remember()
    typed = f"{drive}memos/note-0001.md"
    answer = _tool(memory.store)(tool, sources=[typed])
    assert not answer.startswith("RAISED"), answer
    said = json.loads(answer)
    assert (said[field], said["sources_not_found"]) == ([typed], []), answer
    assert (memory.stored(memory.source), memory.path.exists()) == ([False], False), answer
