"""The assistant surface (`recall_mcp.assistant`) on a lite server, and the contract it is pinned to.

A model that learned this surface reads the six tools' texts and schemas, and their answers, field
for field. `tests/fixtures/assistant_surface_contract.json` states that contract: each tool's
description and parameter schema as a client vendors them (`inspect.cleandoc` of the description,
the input schema without its top-level title), and the fields of each compact answer, in order.

Invariants and the failure each one catches:
- A1 with RECALL_ASSISTANT_MEMOS set and the `assistant` preset, `tools/list` is exactly the
  contract's six tools: a reworded description, a renamed, retyped or newly offered parameter.
- A2 without it, a lite server offers neither new tool and `recall_search` keeps its full schema:
  the surface leaking into every lite install.
- A3 a remembered fact is found by the very next search, and the compact answer is byte for byte
  `json.dumps` of the contract's projection of the plain server's answer on the same store: a
  dropped, added, reordered or renamed field. A hit is named by its file stem when it lies in the
  memo folder, and by its path under the index root otherwise (`mem/memo-003`), which only
  `recall_remember`'s `supersedes` accepts, and only for another assistant folder's memo
  (`tests/test_assistant_cross_folder_supersession.py`), so a forget by id can never reach a file
  outside the folder.
- A4 the same for `recall_evidence` (items and cards), `recall_apply_fact` and
  `recall_current_facts`.
- A5 `supersedes` is refused for a memo the assistant did not write and for an unknown id, a text
  that opens with its own frontmatter block (a forged `supersedes`) is refused, and `supersedes` is
  accepted for the assistant's own memo, written as the contract's frontmatter, after which the old memo's hit
  reads superseded.
- A6 `recall_forget_memo` removes the memo's file, its rows and the fact it was the only evidence
  for; an id outside the memo folder deletes nothing.
- A7 startup refuses the surface for a folder outside RECALL_INDEX_ROOT.
- A8 `recall_withdraw` takes a memo of the folder by its id or its file, removes its rows and its
  file, and the next refresh does not index it again; a source outside the folder is withdrawn by
  the plain tool and keeps its file.
- A12 `recall_forget` does the same for a forget: a memo of the folder named by its id or its file
  loses its rows and its file, and the next refresh does not index it again; a source outside the
  folder is forgotten by the plain tool and keeps its file (CCA STAKES-003).
- A13 a remembered `scope` is written so that the reader gives back its exact trimmed text, and the
  next search returns it as `rule_scope`: a scope lost between the tool and the file, or written in
  a form the reader refuses or changes.
- A14 a bad scope is refused by name and the folder keeps its bytes: a memo saved without the limit
  its author stated.
- A15 without a scope (omitted or blank) the memo is byte for byte what it was before.
- A16 the scope is part of a request: a retry with another one is `request_mismatch`, and a retry of
  a memo saved before its scope's form was refused still returns its receipt: a caller told that
  its saved memo was refused.

Red proof, 2026-10-16, on a Linux test host: each mutation applied alone to the commit's tree, its
test run alone, failing in the intended assertion, then restored byte for byte (sha256 checked) and
the whole file green. M5, M6, M9 and M10 were run again on 2026-10-16 after the file writes moved
from `recall_mcp.assistant` to `recall.lite.assistant_memos` (`MemoFolder`), at their new lines.
- M1 (A1) `REMEMBER_DESCRIPTION` "Store ONE fact" reworded to "Store one fact": "tool
  recall_remember no longer matches the assistant contract".
- M2b (A2) `build_server` no longer subtracts `ASSISTANT_TOOLS` and `_register_assistant_tools` no
  longer returns early without a surface: "the assistant tools were offered without
  RECALL_ASSISTANT_MEMOS". Either guard alone keeps them out, so removing one (M2) stays green; that
  is the redundancy, not a gap in A2.
- M3 (A3) `"historical"` dropped from `SEARCH_FIELDS`: "recall_search's compact view is not the
  contract's projection".
- M8 (A3) `AssistantMemos.memo_id` naming a file outside the memo folder by its stem: the same
  assertion, on the `mem/memo-0NN` hits.
- M4 (A4) `supersession_links` dropped from the compact card: "recall_evidence's compact view is not
  the contract's projection".
- M5 (A5) the author check in `AssistantMemos.write` disabled: a seeded memo was superseded
  (`{'memo_id': 'note-0003'}` where the refusal was expected).
- M9 (A5) the leading `---` refusal in `AssistantMemos.write` disabled: the forged frontmatter was
  written (`{'memo_id': 'note-0003'}`).
- M10 (A5) the refusal back to `text.lstrip().startswith("---")`, which a BOM before the fence
  slips past while the frontmatter parser still reads the block: the `bom` assertion fails
  (`{'memo_id': 'note-0003'}`), the plain forged block is still refused. Run 2026-10-16, after
  a security review found the bypass in the first form of the refusal.
- M6 (A6) `path.unlink()` dropped from `MemoFolder.delete` (`recall.lite.assistant_memos`): "the forgotten memo's file is still
  on disk".
- M7 (A7) the RECALL_INDEX_ROOT containment check disabled: "DID NOT RAISE AssistantSurfaceError".
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import socket
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall.backends import write_session
from recall.document import parse_document
from recall.lite.assistant_memos import ASSISTANT_AUTHOR, MemoFolder
from recall.lite.memo_requests import write_memo
from recall.memory_lifecycle import held_supersessions_named
from recall.rule_scope import OPENS_WITH_AN_EXCEPTION
from recall_mcp import server as srv
from recall_mcp.assistant import ASSISTANT_TOOLS, AssistantMemos, AssistantSurfaceError
from recall_mcp.settings import bootstrap_settings
from tests.test_lite_calibration import ContentWordEmbedder, _write_memos
from tests.test_lite_mcp import _env
from tests.server_modules import setattr_on_server

CONTRACT = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "assistant_surface_contract.json").read_text(encoding="utf-8")
)
VIEWS = CONTRACT["views"]
TEA = {"subject": "user", "predicate": "drink", "object": "tea"}
AS_OF = "2030-01-01T00:00:00+00:00"

Call = Callable[..., Awaitable[str]]


@pytest.fixture
def envs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, str], dict[str, str]]:
    """(assistant, plain): one lite file and index root, with and without the surface."""
    for name in ("RECALL_SERVING_DSN", "RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_TRUST_MODE",
                 "RECALL_PINNED_GENERATION_ID", "RECALL_MCP_TOOLS", "RECALL_DECISION_LEDGER",
                 "RECALL_ASSISTANT_MEMOS"):
        monkeypatch.delenv(name, raising=False)
    plain = _env(tmp_path)
    for name, value in plain.items():
        monkeypatch.setenv(name, value)  # the route is resolved from the process environment
    setattr_on_server(monkeypatch, "make_embedder", lambda *a, **k: ContentWordEmbedder())
    _write_memos(tmp_path / "mem", 48)  # enough for the lite calibration to certify
    return {**plain, "RECALL_ASSISTANT_MEMOS": str(tmp_path / "memos")}, plain


def _published(env: dict[str, str]) -> dict[str, dict[str, Any]]:
    """`tools/list` as a client vendors it: cleandoc'd description, schema without its title."""
    out = {}
    for tool in asyncio.run(srv.build_server(bootstrap_settings(env)).list_tools()):
        schema = dict(tool.input_schema)
        schema.pop("title", None)
        out[tool.name] = {"description": inspect.cleandoc(tool.description or ""), "parameters": schema}
    return out


def _caller(mcp: Any, state: dict[str, Any]) -> Call:
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))

    async def call(name: str, **kwargs: Any) -> str:
        try:
            out = await tools[name].fn(ctx=ctx, **kwargs)
        except Exception as exc:  # noqa: BLE001  # the text of a failure is what is asserted on
            return f"RAISED {type(exc).__name__}: {exc}"
        return out if isinstance(out, str) else json.dumps(out, default=str)

    return call


def _serve_both(
    envs: tuple[dict[str, str], dict[str, str]],
    body: Callable[[Call, Call, dict[str, Any]], Awaitable[Any]],
) -> Any:
    """Run both servers' real lifespans on the one lite file, and hand `body` a caller for each."""
    settings = [bootstrap_settings(env) for env in envs]
    servers = [srv.build_server(s) for s in settings]

    async def run() -> Any:
        async with srv._make_lifespan(None, None, settings[0])(servers[0]) as a_state, \
                srv._make_lifespan(None, None, settings[1])(servers[1]) as p_state:
            await _caller(servers[1], p_state)("recall_index", path=str(Path(envs[1]["RECALL_INDEX_ROOT"]) / "mem"))
            return await body(_caller(servers[0], a_state), _caller(servers[1], p_state), a_state)

    return asyncio.run(run())


# -- the contract's projection, restated from the fixture rather than imported --------------------
def _memo_id(source: str) -> str:
    """The memo id of a memo-folder file. The fixtures keep the memo folder at `<root>/memos`."""
    path = Path(source)
    if path.parent.name == "memos":
        return path.stem
    parts = path.parts
    return "/".join(parts[parts.index("mem"):]).removesuffix(".md")


def _project_search(full: dict[str, Any]) -> dict[str, Any]:
    v = VIEWS["recall_search"]
    hits = [
        {
            **{k: (_memo_id(h["source"]) if k == "memo_id" else h.get(k)) for k in v["hit"]},
            **{k: h[k] for k in v["hit_when_stated"] if h.get(k)},
        }
        for h in full["hits"]
    ]
    present = {k: full[k] for k in v["top_when_present"] if full.get(k)}
    return {**{k: full.get(k) for k in v["top"]}, **present, "hits": hits}


def _project_evidence(full: dict[str, Any]) -> dict[str, Any]:
    v = VIEWS["recall_evidence"]

    def row(fields: list[str], record: dict[str, Any]) -> dict[str, Any]:
        return {k: (_memo_id(record["source"]) if k == "memo_id" else record.get(k)) for k in fields}

    return {
        **{k: full.get(k) for k in v["top"]},
        "items": [
            {**row(v["item"], i), **{k: i[k] for k in v["item_when_stated"] if i.get(k)}} for i in full["items"]
        ],
        "cards": [row(v["card"], c) for c in full["cards"]],
    }


def test_the_published_tools_are_the_contract(envs: tuple[dict[str, str], dict[str, str]]) -> None:
    """A1: pin the complete assistant tool contract.

    DOC-001 red proof, 2026-10-26: restore the original PR970 recall_search and
    recall_evidence descriptions independently while retaining the corrected contract.
    Each mutation failed published[name] == expected for its intended tool. The six-tool
    set, schemas and unrelated descriptions remain subject to the unchanged assertions.
    """
    published = _published({**envs[0], "RECALL_MCP_TOOLS": "assistant"})
    assert sorted(published) == sorted(CONTRACT["tools"]), f"the assistant preset offers {sorted(published)}"
    for name, expected in CONTRACT["tools"].items():
        assert published[name] == expected, f"tool {name} no longer matches the assistant contract"


def test_without_the_variable_nothing_changes(envs: tuple[dict[str, str], dict[str, str]]) -> None:
    """A2."""
    published = _published(envs[1])
    assert not ASSISTANT_TOOLS & set(published), "the assistant tools were offered without RECALL_ASSISTANT_MEMOS"
    offered = set(published["recall_search"]["parameters"]["properties"])
    assert {"source", "locale", "explain"} <= offered, f"recall_search lost parameters: {sorted(offered)}"


def test_remember_then_search_answers_in_the_compact_view(envs: tuple[dict[str, str], dict[str, str]]) -> None:
    """A3."""

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        stored = await a("recall_remember", text="The user drink tea, every morning.", kind="pref", fact=TEA)
        assert stored == '{"memo_id": "pref-0001"}', stored
        compact = await a("recall_search", query="user drink tea")
        full = json.loads(await p("recall_search", query="user drink tea"))
        assert full["hits"], "the plain server found nothing"
        assert _memo_id(full["hits"][0]["source"]) == "pref-0001", "the remembered memo was not found by the next search"
        assert compact == json.dumps(_project_search(full)), "recall_search's compact view is not the contract's projection"

    _serve_both(envs, body)


def test_compact_search_names_the_held_claimant_for_approval(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path
) -> None:
    """See `red_proofs.toml#supersession-compact-omits-approval-source`."""
    query = "The community library opens on Saturday."
    (tmp_path / "mem" / "library-hours.md").write_text(query, encoding="utf-8")
    folder = tmp_path / "memos"
    folder.mkdir()
    revised = folder / "revised-hours.md"
    revised.write_text(
        "---\nsupersedes: mem/library-hours.md\n---\nThe community library opens on Sunday.\n",
        encoding="utf-8",
    )

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        receipt = await p("recall_index", path=str(revised))
        assert "wait for a person's approval" in receipt, receipt
        (claim,) = json.loads(await a("recall_search", query=query))["held_supersessions"]
        assert claim["memo_id"] == "revised-hours", claim
        selected = held_supersessions_named(state["store"], claim.get("approval_source", claim["memo_id"]))
        assert [row.file for row in selected] == ["memos/revised-hours.md"], claim

    _serve_both(envs, body)


def test_a_stated_scope_is_in_the_compact_view_and_an_absent_one_is_not(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path
) -> None:
    """A3. Red proof: `red_proofs.toml#rule-scope-missing-from-compact-hit`,
    `red_proofs.toml#rule-scope-null-in-compact-hit`."""
    scope = "The docs monorepo only. Not for repositories whose build output sits at the top level."
    (tmp_path / "mem" / "scoped.md").write_text(
        f"---\nscope: {scope}\n---\nThe sitemap generator skips nested folders.\n", encoding="utf-8"
    )
    (tmp_path / "mem" / "unscoped.md").write_text(
        "The sitemap generator emits weekly archives, compressed and signed.\n", encoding="utf-8"
    )

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        query = "sitemap generator skips nested folders"
        compact = await a("recall_search", query=query)
        first, second = json.loads(compact)["hits"][:2]
        assert [first["memo_id"], second["memo_id"]] == ["mem/scoped", "mem/unscoped"], compact
        assert list(first.items())[-1] == ("rule_scope", scope), first
        assert "rule_scope" not in second, second
        full = json.loads(await p("recall_search", query=query))
        assert compact == json.dumps(_project_search(full)), "recall_search's compact view is not the contract's projection"

    _serve_both(envs, body)


def test_the_compact_views_carry_the_dates_of_relative_words(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red proofs: `red_proofs.toml#relative-dates-compact-hit`,
    `red_proofs.toml#relative-dates-compact-item`."""
    monkeypatch.setenv("RECALL_RELATIVE_DATES", "1")
    (tmp_path / "mem" / "ferry.md").write_text(
        "---\nsaid_at: 2023-05-10\n---\nThe ferry was repainted yesterday.\n", encoding="utf-8"
    )
    switched = tuple({**env, "RECALL_RELATIVE_DATES": "1"} for env in envs)

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        for tool, rows, project in (
            ("recall_search", "hits", _project_search), ("recall_evidence", "items", _project_evidence)
        ):
            compact = await a(tool, query="ferry was repainted yesterday")
            row = next(row for row in json.loads(compact)[rows] if row["memo_id"] == "mem/ferry")
            assert [entry["date"] for entry in row.get("dates", {}).get("phrases", [])] == ["2023-05-09"], row
            full = json.loads(await p(tool, query="ferry was repainted yesterday"))
            assert compact == json.dumps(project(full)), tool

    _serve_both(switched, body)


def test_evidence_and_facts_answer_in_the_compact_view(envs: tuple[dict[str, str], dict[str, str]]) -> None:
    """A4."""

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        await a("recall_remember", text="The user drink tea, every morning.", kind="pref", fact=TEA)
        compact = await a("recall_evidence", query="user drink tea")
        full = json.loads(await p("recall_evidence", query="user drink tea"))
        assert compact == json.dumps(_project_evidence(full)), "recall_evidence's compact view is not the contract's projection"
        cards = [c["card_id"] for c in json.loads(compact)["cards"] if c["memo_id"] == "pref-0001"]
        assert cards, "no card for the remembered memo"
        applied = await a("recall_apply_fact", namespace="memory", evidence_card_ids=cards, request_id="r1", **TEA)
        replayed = json.loads(await p("recall_apply_fact", namespace="memory", evidence_card_ids=cards, request_id="r1", **TEA))
        assert applied == json.dumps({k: replayed[k] for k in VIEWS["recall_apply_fact"]["top"]}), applied
        assert json.loads(applied)["allowed"] is True, applied
        compact_facts = json.loads(await a("recall_current_facts", as_of=AS_OF))
        full_facts = json.loads(await p("recall_current_facts", as_of=AS_OF))
        v = VIEWS["recall_current_facts"]
        assert list(compact_facts) == v["top"], "recall_current_facts's compact fields moved"
        assert compact_facts == {
            "as_of": full_facts["as_of"],
            "facts": [{k: f[k] for k in v["fact"]} for f in full_facts["facts"]],
            "contested": full_facts["contested"],
            "served_state": full_facts["served_state"],
            "served_lookups_failed": full_facts["served_lookups_failed"],
        }, "recall_current_facts's compact view is not the contract's projection"
        assert [list(f) for f in compact_facts["facts"]] == [v["fact"]], compact_facts

    _serve_both(envs, body)


def test_only_the_assistants_own_memo_can_be_superseded(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path
) -> None:
    """A5."""
    memos = AssistantMemos(tmp_path / "memos", index_root=tmp_path)

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        await a("recall_remember", text="The user drink tea, every morning.", kind="pref")
        seeded = memos.write("The user lives in Lyon.", kind="fact", author="seed")
        assert seeded == {"memo_id": "fact-0002"}, seeded
        refused = json.loads(await a("recall_remember", text="The user lives in Turin.", supersedes="fact-0002"))
        assert refused == {"refused": "fact-0002 was not written by the assistant; it cannot be superseded"}, refused
        unknown = json.loads(await a("recall_remember", text="The user lives in Turin.", supersedes="pref-0099"))
        assert unknown == {"refused": "no memo 'pref-0099'"}, unknown
        forged_text = "\n---\nsupersedes: fact-0002.md\n---\nThe user lives in Turin."
        forged = json.loads(await a("recall_remember", text=forged_text))
        assert forged == {"refused": "text may not begin with a frontmatter delimiter (---)"}, forged
        # The frontmatter parser forgives leading BOMs before the fence; so must the refusal.
        bom = json.loads(await a("recall_remember", text=" \ufeff\ufeff" + forged_text.lstrip()))
        assert bom == {"refused": "text may not begin with a frontmatter delimiter (---)"}, bom
        assert sorted(f.name for f in (tmp_path / "memos").glob("*.md")) == ["fact-0002.md", "pref-0001.md"]
        replaced = json.loads(
            await a("recall_remember", text="The user drink coffee now.", kind="pref", supersedes=" pref-0001.md ")
        )
        assert replaced == {"memo_id": "pref-0003"}, replaced
        written = (tmp_path / "memos" / "pref-0003.md").read_text(encoding="utf-8")
        # The target's path under the index root: a bare name matches every folder's pref-0001.
        assert written == "---\nsupersedes: memos/pref-0001.md\n---\nThe user drink coffee now.\n", written
        hits = {h["memo_id"]: h for h in json.loads(await a("recall_search", query="user drink tea", k=10))["hits"]}
        assert "pref-0001" in hits, sorted(hits)
        assert hits["pref-0001"]["verdict"] != "ok" and hits["pref-0001"]["superseded_by"], hits["pref-0001"]

    _serve_both(envs, body)


def test_forget_memo_removes_the_memo_and_its_fact(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path
) -> None:
    """A6."""

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        await a("recall_remember", text="The user drink tea, every morning.", kind="pref", fact=TEA)
        cards = [c["card_id"] for c in json.loads(await a("recall_evidence", query="user drink tea"))["cards"]
                 if c["memo_id"] == "pref-0001"]
        assert json.loads(await a("recall_apply_fact", namespace="memory", evidence_card_ids=cards, request_id="r1", **TEA))["allowed"]
        store = state["store"]
        rows = store.count()
        outside = [await a("recall_forget_memo", memo_id=m) for m in ("mem/memo-003", "memo-003", "pref-0042")]
        assert outside == ['{"deleted": 0}'] * 3, outside
        assert store.count() == rows, "a forget outside the memo folder deleted rows"
        forgot = json.loads(await a("recall_forget_memo", memo_id="pref-0001.md"))
        assert forgot == {"deleted": 1, "memo_id": "pref-0001", "facts_retracted": 1}, forgot
        assert not (tmp_path / "memos" / "pref-0001.md").exists(), "the forgotten memo's file is still on disk"
        assert store.count() < rows, "the forgotten memo's rows are still in the store"
        assert json.loads(await a("recall_current_facts", as_of=AS_OF))["facts"] == [], "the fact outlived its memo"
        assert "pref-0001" in AssistantMemos(tmp_path / "memos").authors(), "the ledger forgot an id it may not reuse"

    _serve_both(envs, body)


def test_a_busy_forget_memo_deletes_nothing_and_does_not_name_the_other_process(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#busy-refusal-names-the-other-process"""

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        await a("recall_remember", text="The user drink tea, every morning.", kind="pref")
        rows, memo = state["store"].count(), tmp_path / "memos" / "pref-0001.md"
        monkeypatch.setenv("RECALL_LITE_WRITE_WAIT", "0")
        with write_session(state["store"], "refresh"):
            answer = await a("recall_forget_memo", memo_id="pref-0001")
        assert answer.startswith("RAISED ToolError: "), answer
        for identity in (socket.gethostname(), str(os.getpid()), "pid "):
            assert identity not in answer, f"the refusal told the client who holds the lock: {answer}"
        refusal = json.loads(answer.removeprefix("RAISED ToolError: "))
        assert refusal["error"] == "lite_writer_busy"
        assert all(part in refusal["message"] for part in ("(refresh)", "deleted nothing", "Retry"))
        assert memo.exists() and state["store"].count() == rows
        assert json.loads(await a("recall_forget_memo", memo_id="pref-0001"))["deleted"] == 1
        assert not memo.exists()

    _serve_both(envs, body)


def test_withdraw_takes_a_memo_by_id_or_file_and_it_stays_withdrawn(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path
) -> None:
    """A8. Hits here are named by memo id, and an agent in a live run (2026-11-18) withdrew by
    that id, which matched nothing; by file, the rows went and the file stayed, so the next refresh
    indexed the memo again. Red proof is recorded in the pull request."""

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        await a("recall_remember", text="My bike lock combination is 8153.", kind="note")
        await a("recall_remember", text="My locker code at the gym is 4729.", kind="note")
        store = state["store"]
        rows = store.count()
        by_id = json.loads(await a("recall_withdraw", sources=["note-0001"]))
        assert (by_id["sources_withdrawn"], by_id["sources_not_found"]) == (["note-0001"], []), by_id
        second = tmp_path / "memos" / "note-0002.md"
        by_file = json.loads(await a("recall_withdraw", sources=[str(second)]))
        assert (by_file["sources_withdrawn"], by_file["sources_not_found"]) == ([str(second)], []), by_file
        assert not (tmp_path / "memos" / "note-0001.md").exists(), "a memo withdrawn by id is still on disk"
        assert not second.exists(), "a memo withdrawn by file is still on disk"
        assert store.count() == rows - 2, "a withdrawn memo's rows are still in the store"
        await a("recall_remember", text="The user parks in spot fourteen.", kind="note")
        assert store.count() == rows - 1, "the refresh after a withdrawal indexed a withdrawn memo again"
        outside = str(tmp_path / "mem" / "memo-003.md")
        plain = json.loads(await a("recall_withdraw", sources=[outside]))
        assert plain["sources_withdrawn"] == [outside], plain
        assert (tmp_path / "mem" / "memo-003.md").exists(), "a source outside the memo folder lost its file"

    _serve_both(envs, body)


def test_forget_takes_a_memo_by_id_or_file_and_it_stays_forgotten(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path
) -> None:
    """A12 (CCA STAKES-003, owner decision 2026-11-19). The plain `recall_forget` erased a memo's
    rows and left its file, so the next refresh indexed the memo again, within one check while the
    atomic rescue is on; by id it matched nothing.

    Red proof, on the test host: against master 69aaa90bd (`recall_forget` not held) it failed with
    "a memo forgotten by id matched nothing"; with only the by-file half kept (`folder_memo`
    answering None for a path), with "a memo forgotten by file is still on disk"."""

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        await a("recall_remember", text="My bike lock combination is 8153.", kind="note")
        await a("recall_remember", text="My locker code at the gym is 4729.", kind="note")
        store = state["store"]
        rows = store.count()
        by_id = json.loads(await a("recall_forget", sources=["note-0001"]))
        assert (by_id["sources_removed"], by_id["sources_not_found"]) == (["note-0001"], []), (
            f"a memo forgotten by id matched nothing: {by_id}"
        )
        second = tmp_path / "memos" / "note-0002.md"
        by_file = json.loads(await a("recall_forget", sources=[str(second)]))
        assert (by_file["sources_removed"], by_file["sources_not_found"]) == ([str(second)], []), by_file
        assert not (tmp_path / "memos" / "note-0001.md").exists(), "a memo forgotten by id is still on disk"
        assert not second.exists(), "a memo forgotten by file is still on disk"
        assert store.count() == rows - 2, "a forgotten memo's rows are still in the store"
        await a("recall_remember", text="The user parks in spot fourteen.", kind="note")
        assert store.count() == rows - 1, "the refresh after a forget indexed a forgotten memo again"
        outside = str(tmp_path / "mem" / "memo-003.md")
        plain = json.loads(await a("recall_forget", sources=[outside]))
        assert plain["sources_removed"] == [outside], plain
        assert (tmp_path / "mem" / "memo-003.md").exists(), "a source outside the memo folder lost its file"

    _serve_both(envs, body)



@pytest.mark.parametrize(
    ("tool", "method", "result_field"),
    [
        ("recall_forget", "forget_result", "sources_removed"),
        ("recall_withdraw", "withdraw", "sources_withdrawn"),
    ],
)
def test_keyed_assistant_erasure_replays_without_repeating_the_effect(
    envs: tuple[dict[str, str], dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    method: str,
    result_field: str,
) -> None:
    from recall.application.models import ForgetResult, WithdrawResult

    effects: list[str] = []
    model = ForgetResult if method == "forget_result" else WithdrawResult

    def fake_erasure(_assistant, _store, memo, **_policy):
        effects.append(memo)
        return model(chunks_removed=1, message="fixture result", **{result_field: [memo]})

    monkeypatch.setattr(AssistantMemos, method, fake_erasure)

    async def body(assistant: Call, _plain: Call, _state: dict[str, Any]) -> None:
        args = {"sources": ["note-2244"], "idempotency_key": "fixture-retry"}
        first = await assistant(tool, **args)
        assert json.loads(first)[result_field] == ["note-2244"]
        assert await assistant(tool, **args) == first
        assert effects == ["note-2244"]

    _serve_both(envs, body)


def test_concurrent_keyed_lite_erasure_admits_one_effect(
    envs: tuple[dict[str, str], dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall_mcp import server_memory_admin
    from recall.application.models import ForgetResult

    effects: list[list[str]] = []

    def fake_erasure(_store, sources, *_args, **_kwargs):
        effects.append(sources)
        return ForgetResult(chunks_removed=1, sources_removed=sources, message="fixture result")

    monkeypatch.setattr(server_memory_admin, "forget_memory", fake_erasure)
    durable_replay = srv._durable_replay

    async def body(assistant: Call, plain: Call, _state: dict[str, Any]) -> None:
        admitted = 0
        both = asyncio.Event()

        async def admit_both(*args, **kwargs):
            nonlocal admitted
            receipt = await durable_replay(*args, **kwargs)
            admitted += 1
            if admitted == 2:
                both.set()
            await asyncio.wait_for(both.wait(), 5)
            return receipt

        monkeypatch.setattr(srv, "_durable_replay", admit_both)
        kwargs = {"sources": ["fixture.md"], "idempotency_key": "fixture-concurrency"}
        first, second = await asyncio.gather(
            assistant("recall_forget", **kwargs), plain("recall_forget", **kwargs)
        )
        assert json.loads(first)["sources_removed"] == ["fixture.md"]
        assert second == first
        assert effects == [["fixture.md"]]

    _serve_both(envs, body)


def test_keyed_assistant_erasure_receipt_is_bound_to_its_folder(
    envs: tuple[dict[str, str], dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.application.models import ForgetResult

    effects: list[Path] = []

    def fake_erasure(assistant, _store, memo, **_policy):
        effects.append(assistant.folder)
        return ForgetResult(chunks_removed=1, sources_removed=[memo], message="fixture result")

    monkeypatch.setattr(AssistantMemos, "forget_result", fake_erasure)
    first = Path(envs[0]["RECALL_ASSISTANT_MEMOS"]).resolve()
    second_env = {**envs[0], "RECALL_ASSISTANT_MEMOS": str(first.with_name("other-memos"))}

    async def body(assistant: Call, other: Call, _state: dict[str, Any]) -> None:
        args = {"sources": ["note-2244"], "idempotency_key": "fixture-alias"}
        assert json.loads(await assistant("recall_forget", **args))["sources_removed"] == ["note-2244"]
        assert "idempotency_conflict" in await other("recall_forget", **args)
        assert effects == [first]

    _serve_both((envs[0], second_env), body)


def test_oversized_keyed_assistant_result_is_replay_safe(
    envs: tuple[dict[str, str], dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.constants import MAX_IDEMPOTENCY_RESULT_BYTES
    from recall.application.models import ForgetResult

    effects: list[str] = []

    def fake_erasure(_assistant, _store, memo, **_policy):
        effects.append(memo)
        return ForgetResult(
            chunks_removed=1, sources_removed=[memo], message="x" * (MAX_IDEMPOTENCY_RESULT_BYTES + 1)
        )

    monkeypatch.setattr(AssistantMemos, "forget_result", fake_erasure)

    async def body(assistant: Call, _plain: Call, _state: dict[str, Any]) -> None:
        args = {"sources": ["note-2244"], "idempotency_key": "fixture-size-limit"}
        result = await assistant("recall_forget", **args)
        assert "reconciliation_required" in result
        assert await assistant("recall_forget", **args) == result
        assert effects == ["note-2244"]

    _serve_both(envs, body)


def test_keyed_assistant_relative_aliases_bind_the_index_root(
    envs: tuple[dict[str, str], dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall_mcp import server_memory_admin
    from recall.application.models import ForgetResult

    effects: list[str] = []

    def fake_memo(_assistant, _store, memo, **_policy):
        effects.append(memo)
        return ForgetResult(chunks_removed=1, sources_removed=[memo], message="fixture memo")

    def fake_plain(_store, sources, *_args, **_policy):
        return ForgetResult(chunks_removed=1, sources_removed=sources, message="fixture source")

    monkeypatch.setattr(AssistantMemos, "forget_result", fake_memo)
    monkeypatch.setattr(server_memory_admin, "forget_memory", fake_plain)
    root = Path(envs[0]["RECALL_INDEX_ROOT"])
    nested = root / "nested"
    nested.mkdir()
    _write_memos(nested / "mem", 48)
    first = {**envs[0], "RECALL_ASSISTANT_MEMOS": str(nested / "assistant")}
    other = {**first, "RECALL_INDEX_ROOT": str(nested)}

    async def body(assistant: Call, second: Call, _state: dict[str, Any]) -> None:
        sources = ["note-2244", "assistant/note-2245"]
        args = {"sources": sources, "idempotency_key": "fixture-index-root"}
        assert json.loads(await assistant("recall_forget", **args))["sources_removed"] == sources
        assert "idempotency_conflict" in await second("recall_forget", **args)
        assert effects == ["note-2244"]

    _serve_both((first, other), body)


def test_keyed_assistant_replay_skips_filesystem_alias_resolution(
    envs: tuple[dict[str, str], dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.application.models import ForgetResult

    def fake_erasure(_assistant, _store, memo, **_policy):
        return ForgetResult(chunks_removed=1, sources_removed=[memo], message="fixture result")

    def unexpected_lookup(*_args):
        raise AssertionError("receipt replay resolved a filesystem alias")

    monkeypatch.setattr(AssistantMemos, "forget_result", fake_erasure)

    async def body(assistant: Call, _plain: Call, _state: dict[str, Any]) -> None:
        args = {"sources": ["memos/note-2244"], "idempotency_key": "fixture-replay"}
        first = await assistant("recall_forget", **args)
        assert json.loads(first)["sources_removed"] == ["memos/note-2244"]
        monkeypatch.setattr(AssistantMemos, "folder_memo", unexpected_lookup)
        assert await assistant("recall_forget", **args) == first

    _serve_both(envs, body)


def test_folder_memo_skips_parent_resolution_for_non_memo_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assistant = AssistantMemos(tmp_path / "assistant", index_root=tmp_path)
    source = tmp_path / "ordinary" / "fixture.md"
    original_resolve = Path.resolve

    def resolve(path: Path, *args: Any, **kwargs: Any) -> Path:
        assert path != source.parent, "a non-memo source reached assistant parent resolution"
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    assert assistant.folder_memo(source) is None


def test_keyed_ordinary_erasure_receipt_replays_without_assistant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recall.lite import LiteStore
    from recall_mcp import server_memory_admin
    from recall.application.models import ForgetResult

    effects: list[list[str]] = []

    def fake_erasure(_store, sources, *_args, **_kwargs):
        effects.append(sources)
        return ForgetResult(chunks_removed=1, sources_removed=sources, message="fixture source")

    def unexpected_lookup(*_args):
        raise AssertionError("receipt replay resolved a filesystem alias")

    async def inline(call):
        return call()

    monkeypatch.setattr(server_memory_admin, "forget_memory", fake_erasure)
    monkeypatch.setattr(srv, "_to_thread", inline)
    monkeypatch.setattr(server_memory_admin, "_to_thread", inline)
    env = _env(tmp_path)
    configured = {**env, "RECALL_ASSISTANT_MEMOS": str(tmp_path / "assistant")}
    other_env = {**env, "RECALL_ASSISTANT_MEMOS": str(tmp_path / "mem")}

    async def body(store: LiteStore) -> None:
        state = {"store": store, "embedder": object()}
        assistant, plain, other = [
            _caller(srv.build_server(bootstrap_settings(settings)), state)
            for settings in (configured, env, other_env)
        ]
        sources = ["mem/note-2244.md"]
        args = {"sources": sources, "idempotency_key": "fixture-ordinary"}
        first = await assistant("recall_forget", **args)
        assert json.loads(first)["sources_removed"] == sources
        monkeypatch.setattr(AssistantMemos, "folder_memo", unexpected_lookup)
        assert await plain("recall_forget", **args) == first, (
            "ordinary receipt conflicted without assistant"
        )
        assert await assistant("recall_forget", **args) == first
        assert "idempotency_conflict" in await other("recall_forget", **args)
        store.record_operation_receipt(
            "fixture-legacy",
            first,
            operation="recall_forget",
            request_fingerprint=srv._mutation_fingerprint("recall_forget", {"sources": sources}),
        )
        legacy = await assistant("recall_forget", sources=sources, idempotency_key="fixture-legacy")
        assert "idempotency_conflict" in legacy
        assert effects == [sources]

    with LiteStore(tmp_path / "receipts.db", dim=2) as store:
        # Dispatch is inline, so the tool calls can finish without a Windows event-loop socket.
        with pytest.raises(StopIteration):
            body(store).send(None)


def test_a_half_configured_surface_refuses_to_start(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path
) -> None:
    """A7. A PostgreSQL DSN is served (`tests/test_assistant_postgres.py` Q0)."""
    outside = {**envs[0], "RECALL_ASSISTANT_MEMOS": str(tmp_path.parent / "elsewhere")}
    with pytest.raises(AssistantSurfaceError, match="outside RECALL_INDEX_ROOT"):
        srv.build_server(bootstrap_settings(outside))


def test_a_stated_facts_receipt_names_its_key_and_the_edge_left_to_settle(
    envs: tuple[dict[str, str], dict[str, str]],
) -> None:
    """A8. A receipt for a memo stating a fact says which key it went under (`fact_key`), what is in
    force for it, and the edge rule R(a') proposes, for a reviewer: none for a key only this memo
    holds; pref-0001 superseded by pref-0002 when the second states another value with no
    `supersedes`; and, after pref-0003 supersedes pref-0002 only, pref-0001 still stands against it
    and is proposed again, against pref-0003.

    Red by mutation, 2026-10-23 on the remote test host: the `fact_key` assignment in
    `recall_mcp.assistant.AssistantMemos.remember` written under another name; this test failed at
    its "no fact_key" assertion on the first receipt (the receipt was written, its key part was not).
    """

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        def key_of(answer: str) -> dict[str, Any]:
            receipt = json.loads(answer)["receipt"]
            assert "fact_key" in receipt, f"no fact_key in the receipt: {receipt}"
            return receipt["fact_key"]

        first = key_of(await a("recall_remember", text="The user drink tea, every morning.", kind="pref",
                               fact=TEA, valid_from="2026-01-01", include_receipt=True))
        assert first["state"] == "current" and first["proposals"] == [], first
        assert [v["memos"] for v in first["in_force"]] == [["pref-0001"]], first
        second = key_of(await a("recall_remember", text="The user drink coffee now.", kind="pref",
                                fact={**TEA, "object": "coffee"}, valid_from="2026-02-01", include_receipt=True))
        assert second["state"] == "contested", second
        assert second["proposals"] == [{
            "rule_id": "deterministic.stated_key_successor", "status": "requires_review", "relation": "supersedes",
            "superseded": "pref-0001", "superseder": "pref-0002",
        }], second
        third = key_of(await a("recall_remember", text="The user drink water now.", kind="pref",
                               fact={**TEA, "object": "water"}, valid_from="2026-03-01", supersedes="pref-0002",
                               include_receipt=True))
        assert third["state"] == "contested", third
        assert [(x["superseded"], x["superseder"]) for x in third["proposals"]] == [("pref-0001", "pref-0003")], third
        assert sorted(m for v in third["in_force"] for m in v["memos"]) == ["pref-0001", "pref-0003"], third

    _serve_both(envs, body)


def test_current_facts_can_be_looked_up_by_subject(envs: tuple[dict[str, str], dict[str, str]]) -> None:
    """A9. `recall_current_facts(subject=...)` keeps that subject's facts whatever its case and
    spacing, `predicate` narrows it further, `similar_subjects` names the look-alikes, and without a
    subject both views answer as before.

    Red by mutation, 2026-10-23 on the remote test host: the `subject_view` call removed from the
    compact `recall_current_facts` in `recall_mcp.server._register_assistant_views`; this test failed
    with both facts listed for "  USER ".
    """

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        await a("recall_remember", text="The user drink tea, every morning.", kind="pref", fact=TEA)
        await a("recall_remember", text="The user's sister lives in Lyon.", kind="fact",
                fact={"subject": "user's sister", "predicate": "city", "object": "Lyon"})
        compact = json.loads(await a("recall_current_facts", subject="  USER "))
        assert [f["fact"]["object"] for f in compact["facts"]] == ["tea"], compact
        assert compact["similar_subjects"] == [{"subject": "user's sister", "predicate": "city"}], compact
        full = json.loads(await p("recall_current_facts", subject="user", predicate="drink"))
        assert [f["fact"]["object"] for f in full["facts"]] == ["tea"] and full["predicate"] == "drink", full
        assert list(json.loads(await a("recall_current_facts"))) == VIEWS["recall_current_facts"]["top"], \
            "the compact view without a subject changed"

    _serve_both(envs, body)


def test_a_writer_without_the_read_scope_gets_its_own_key_and_nothing_else(
    envs: tuple[dict[str, str], dict[str, str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A10. `recall_remember` needs only the write scope, so its receipt must not report what
    `recall_current_facts` would serve under the read scope: for a caller without it, `fact_key`
    names the caller's own key, `unchecked`, with no value in force, no other memo and no proposal
    (security review of PR 990).

    Red by mutation, 2026-10-23 on the remote test host: `read_facts=_caller_may_read(state)`
    written as `read_facts=True` in `recall_mcp.server`'s `recall_remember`; this test failed at its
    equality assertion with pref-0001's value and id in `in_force`.
    """
    setattr_on_server(monkeypatch, "_caller_may_read", lambda state: False)

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        await a("recall_remember", text="The user drink tea, every morning.", kind="pref", fact=TEA,
                valid_from="2026-01-01")
        answer = json.loads(await a("recall_remember", text="The user drink coffee now.", kind="pref",
                                    fact={**TEA, "object": "coffee"}, valid_from="2026-02-01", include_receipt=True))
        assert answer["receipt"]["fact_key"] == {
            "key": {"namespace": "memory", "subject": "user", "predicate": "drink", "context": {}},
            "state": "unchecked", "reason": "reading what else is in force needs the read scope",
        }, answer["receipt"]

    _serve_both(envs, body)


def test_the_read_scope_is_decided_as_the_tools_decide_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A11. `_caller_may_read`: an unauthenticated stdio server's one caller may read; an
    authenticated caller only with the read scope; no token, no read.

    Red by mutation, 2026-10-23 on the remote test host: `SCOPE_READ` replaced by `SCOPE_WRITE` in
    `recall_mcp.server._caller_may_read`'s `authorize` call; this test failed at the write-only
    token's assertion (`True is False`).
    """
    assert srv._caller_may_read({}) is True
    stores = {"stores": object()}
    for scopes, expected in (([srv.SCOPE_WRITE], False), ([srv.SCOPE_READ], True), ([srv.SCOPE_READ, srv.SCOPE_WRITE], True)):
        setattr_on_server(monkeypatch, "get_access_token", lambda scopes=scopes: SimpleNamespace(scopes=scopes, claims={"tenant": "t"}))
        assert srv._caller_may_read(stores) is expected, scopes
    setattr_on_server(monkeypatch, "get_access_token", lambda: None)
    assert srv._caller_may_read(stores) is False


def test_a_remembered_scope_comes_back_with_the_next_search(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path
) -> None:
    """A13. Red proof: `red_proofs.toml#remember-scope-dropped-by-the-tool`,
    `red_proofs.toml#remember-scope-not-passed-to-write`,
    `red_proofs.toml#remember-scope-not-trimmed`, `red_proofs.toml#remember-scope-unquoted`."""
    scope = r'Only "lite" stores under C:\data'

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        text = "The sitemap generator skips nested folders."
        stored = json.loads(await a("recall_remember", text=text, scope=f"  {scope} "))
        assert stored == {"memo_id": "note-0001"}, stored
        written = (tmp_path / "memos" / "note-0001.md").read_text(encoding="utf-8")
        assert written == '---\nscope: "Only \\"lite\\" stores under C:\\\\data"\n---\n' + text + "\n", written
        hits = json.loads(await a("recall_search", query="sitemap generator skips nested folders"))["hits"]
        assert hits[0]["memo_id"] == "note-0001", hits
        assert hits[0].get("rule_scope") == scope, hits[0]

    _serve_both(envs, body)


@pytest.mark.parametrize(
    "scope",
    [
        pytest.param("""it's "both" quotes""", id="quotes"),
        pytest.param("ends with a backslash \\", id="final-backslash"),
        pytest.param(r'\" \\" \n \u0041', id="looks-escaped"),
        pytest.param("solo in caffè ✅ 日本", id="non-ascii"),
        pytest.param("inner\u00a0space \ufeff mark", id="invisible"),
        pytest.param("null", id="null"),
        pytest.param("|", id="bar"),
        pytest.param("---", id="fence"),
        pytest.param("supersedes: note-0001.md # not a comment", id="other-key"),
        pytest.param('"' * 500, id="longest-quotes"),
        pytest.param("\\" * 500, id="longest-backslashes"),
    ],
)
def test_a_scope_is_read_back_as_it_was_written(tmp_path: Path, scope: str) -> None:
    """A13. Red proof: `red_proofs.toml#remember-scope-escapes-non-ascii`,
    `red_proofs.toml#remember-scope-unquoted`."""
    memos = AssistantMemos(tmp_path / "memos", index_root=tmp_path)
    written = memos.write("The sitemap generator skips nested folders.", scope=scope)
    assert written == {"memo_id": "note-0001"}, written
    document = parse_document((tmp_path / "memos" / "note-0001.md").read_text(encoding="utf-8"))
    assert document.meta == {"rule_scope": scope}, document.meta


@pytest.mark.parametrize(
    ("scope", "reason"),
    [
        pytest.param("a\nb", "it holds a control character or a line separator", id="two-lines"),
        pytest.param("\nOnly here.", "it holds a control character or a line separator", id="leading-newline"),
        pytest.param("Only here.\t", "it holds a control character or a line separator", id="trailing-tab"),
        pytest.param("\u2028", "it holds a control character or a line separator", id="separator-only"),
        pytest.param("x" * 501, "it is longer than 500 characters", id="too-long"),
        pytest.param("a\x1bb", "it holds a control character or a line separator", id="escape-character"),
        pytest.param(" Except when the build is local.", OPENS_WITH_AN_EXCEPTION, id="exception-first"),
    ],
)
def test_a_bad_scope_is_refused_and_writes_nothing(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path, scope: str, reason: str
) -> None:
    """A14. Red proof: `red_proofs.toml#remember-bad-scope-written`,
    `red_proofs.toml#remember-scope-controls-trimmed-away`,
    `red_proofs.toml#remember-scope-exception-published`."""
    memos = tmp_path / "memos"

    def held() -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in memos.iterdir() if path.suffix in (".md", ".json")}

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        await a("recall_remember", text="The user drink tea, every morning.")
        before = held()
        assert sorted(before) == [".recall-authors.json", "note-0001.md"], sorted(before)
        refused = json.loads(await a("recall_remember", text="The sitemap skips folders.", scope=scope, request_id="r1"))
        assert refused == {"refused": f"scope is not a valid scope: {reason}"}, refused
        assert held() == before, "a refused scope changed the memo folder"

    _serve_both(envs, body)


def test_a_scope_opening_with_an_exception_is_refused_without_a_request_id(tmp_path: Path) -> None:
    """A14. Red proof: `red_proofs.toml#remember-scope-exception-written`."""
    memos = MemoFolder(tmp_path / "memos", index_root=tmp_path)
    refused = memos.write("The sitemap skips folders.", scope="Unless the build is local.")
    assert refused == {"refused": f"scope is not a valid scope: {OPENS_WITH_AN_EXCEPTION}"}, refused
    assert not list(tmp_path.rglob("*.md"))


def test_a_memo_saved_with_an_exception_scope_still_returns_its_receipt(tmp_path: Path) -> None:
    """A14, A16. Red proof: `red_proofs.toml#remember-scope-exception-retry-refused`."""
    memos = MemoFolder(tmp_path / "memos", index_root=tmp_path)
    text, scope = "The sitemap skips folders.", "Except when the build is local."
    saved = write_memo(
        memos.folder, memos.ledger_path, f'---\nscope: "{scope}"\n---\n{text}\n', kind="note",
        author=ASSISTANT_AUTHOR, supersedes=None, request_id="first", expected_revision=None, include_receipt=True,
    )
    replay = memos.write(text, scope=scope, request_id="first")
    assert replay.get("memo_id") == saved["memo_id"], replay
    assert replay["receipt"]["replayed"] is True
    assert len(list(memos.folder.glob("*.md"))) == 1


@pytest.mark.parametrize(
    "absent",
    [
        pytest.param({}, id="omitted"),
        pytest.param({"scope": ""}, id="empty"),
        pytest.param({"scope": "  "}, id="blank"),
    ],
)
def test_without_a_scope_the_file_is_what_it_was(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path, absent: dict[str, str]
) -> None:
    """A15. Red proof: `red_proofs.toml#remember-blank-scope-written`,
    `red_proofs.toml#remember-scope-not-trimmed`."""

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        await a("recall_remember", text="The user drink coffee now.", kind="pref")
        stored = json.loads(await a(
            "recall_remember", text="The user drink tea, every morning.", kind="pref", fact=TEA,
            valid_from="2026-01-01", supersedes="pref-0001", **absent))
        assert stored == {"memo_id": "pref-0002"}, stored
        written = (tmp_path / "memos" / "pref-0002.md").read_bytes()
        assert written == (
            b"---\nvalid_from: 2026-01-01\nsupersedes: memos/pref-0001.md\n"
            b'recall_graph: {"facts": [{"namespace": "memory", "subject": "user", "predicate": "drink", "object": "tea", "context": {}, "valid_from": null, "valid_until": null}]}\n'
            b"---\nThe user drink tea, every morning.\n"
        ), written

    _serve_both(envs, body)


def test_a_retry_with_another_scope_is_a_request_mismatch(
    envs: tuple[dict[str, str], dict[str, str]], tmp_path: Path
) -> None:
    """A16. Red proof: `red_proofs.toml#remember-scope-not-passed-to-write`."""

    async def body(a: Call, p: Call, state: dict[str, Any]) -> None:
        fields = {"text": "The sitemap generator skips nested folders.", "request_id": "r1"}
        first = json.loads(await a("recall_remember", scope="The docs monorepo only.", **fields))
        same = json.loads(await a("recall_remember", scope=" The docs monorepo only. ", **fields))
        assert same["memo_id"] == first["memo_id"] and same["receipt"]["replayed"] is True, same
        other = json.loads(await a("recall_remember", scope="Every repository.", **fields))
        assert other.get("conflict") == "request_mismatch", other
        assert [path.name for path in (tmp_path / "memos").glob("*.md")] == ["note-0001.md"]

    _serve_both(envs, body)
