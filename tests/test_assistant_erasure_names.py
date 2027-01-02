"""Which memory a name given to an erasure tool stands for, with an assistant memo folder on.

`recall_forget`, `recall_withdraw` and `recall_forget_memo` read `note-0001` (`.md` or not) as the memo
of that id in the folder. Another stored memory can have that name as its own source or file. An erasure
cannot be undone, so:

- N1 while the memo is there, a name another stored memory also has is refused, and nothing is written.
  The memo's full path still erases the memo alone, unless the other memory is stored or filed under the
  memo's own path under the index root on PostgreSQL (N6).
- N2 without such a memo, with no row and no file, its id, its file name and its path under the index root ask
  for that memo only: "not found", however often. A memory stored or filed under such a name goes by its full
  address, or by `recall forget` when the name is all it is stored under.
- N3 a name no memory is stored under exactly erases nothing, and is not reported removed.
- N4 a call with one refused name is refused whole, before its first write, and its key stays usable. The limit
  on the number of names counts the memos too.
- N5 a caller the source policy keeps from the other memory is not told what it is.
- N6 a memory filed under the memo's name under the index root is never erased in the memo's place. On
  PostgreSQL a stored source is the memo's own when it names the memo's file; beside any other one of that
  name, bare or not, every name of the memo is refused, its full path too, until no other memory has it.
- N7 the refusal names the memo's file apart from the stored memories, lists every stored address of the name,
  says how to look at each, and says when the memo is gone.
- N8 on PostgreSQL an erasure of the memo, while its file is there, takes every row stored under its own
  address, with or without a `file` on the row.
- N9 a source policy written on file names decides a stored memo by its file name. The memo is erased by its
  own address, so one with no stored row, or with an older record from before the policy, is refused.
- N10 the answer lists a memo as erased only when something stored was, and gives a number, not an address.
- N11 a memory stored under the memo's name while the memo is being erased is left: only the memo's own
  addresses are asked for.
- N12 the facts of a memo with no stored row left are erased by the address its records hold, never by its short
  name, which the records may tie to another memory alone.

N1 to N4 and N6 to N12 drive the registered tools, on a lite store, the legacy table or a promoted generation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import uuid
from collections.abc import Awaitable, Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest

from recall import memory_lifecycle
from recall.chunk_records import PRUNE_SOURCE_CHUNKS
from recall.cli import main as cli_main
from recall.errors import RecallError
from recall.fact_retraction import memos_recorded_under
from recall.generation_store import GenerationStore
from recall.index import Indexer
from recall.lite import LiteStore
from recall.lite.memo_requests import load_ledger
from recall.memory_lifecycle import MAX_FORGET_SOURCES, forget_memory
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.store import PgVectorStore
from recall.types import Chunk
from recall_mcp.assistant import AssistantMemos
from recall_mcp.auth import SCOPE_FORGET
from recall_mcp.settings import Settings
from tests.conftest import TEST_DSN, requires_db
from tests.test_assistant_postgres import (  # noqa: F401  # `corpus` is a fixture
    _build_tea,
    _remember,
    corpus,
    promote_local,
)
from tests.test_assistant_surface import Call, _serve_both, envs  # noqa: F401  # `envs` is a fixture
from tests.test_code_anchor_chunks import manager  # noqa: F401  # `manager` is a fixture
from tests.test_generations import _Embedder
from tests.test_mcp_auth_deferred_regressions import _authenticated, _ReleasingLimiter, _run, _Token
from tests.test_stated_facts_postgres import DOOR, body, listed, promote, served, uri

Envs = tuple[dict[str, str], dict[str, str]]
TOOLS = pytest.mark.parametrize(
    ("tool", "field"), [("recall_forget", "sources_removed"), ("recall_withdraw", "sources_withdrawn")]
)
KINDS = pytest.mark.parametrize(
    "kind", ["lite", pytest.param("legacy", marks=requires_db), pytest.param("generation", marks=requires_db)]
)
TABLES = pytest.mark.parametrize("kind", ["lite", pytest.param("legacy", marks=requires_db)])
COLOUR, WALNUT = "The meeting room is painted blue.", "The walnut cake needs an oven."
LITE_DIM = 2
DIM = _Embedder(1).dim


@pytest.fixture
def own_tenant() -> Iterator[Callable[[], str]]:
    """Hands out tenants no other store has, and deletes what their erasures recorded. The names an erased memory
    had are kept per tenant, not per table, so two stores of one tenant answer from each other's history."""
    tenants: list[str] = []

    def _factory() -> str:
        tenants.append(f"erasure-names-{uuid.uuid4().hex}")
        return tenants[-1]

    yield _factory
    for tenant in tenants:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
            conn.execute("DELETE FROM recall_audit_events WHERE tenant_id = %s", (tenant,))
            conn.execute("DELETE FROM recall_supersession_revisions WHERE tenant_id = %s", (tenant,))


@pytest.fixture
def make_store(
    make_store: Callable[[int], PgVectorStore], own_tenant: Callable[[], str]
) -> Iterator[Callable[[int], PgVectorStore]]:
    """The shared fixture's throwaway tables, each opened for a tenant of its own."""
    opened: list[PgVectorStore] = []

    def _factory(dim: int) -> PgVectorStore:
        opened.append(PgVectorStore(TEST_DSN, dim=dim, table=make_store(dim).table, tenant=own_tenant()))
        return opened[-1]

    yield _factory
    for store in opened:
        store.close()


@requires_db
def test_two_stores_of_one_test_do_not_see_each_others_recorded_names(make_store: Any) -> None:
    """The fixture above, which every legacy table of this file comes from; the other tests rely on it.
    red_proofs.toml#assistant-erasure-names-tests-share-a-tenant"""
    name, source = "memos/note-0001.md", "/another/root/memos/note-0001.md"
    first, second = make_store(4), make_store(4)
    _store_as(first, source, dim=4, file=name)
    forget_memory(first, [name])
    assert memos_recorded_under([first], [name])[name] == {source}, "the first store recorded no name"
    assert memos_recorded_under([second], [name, source]) == {}, "a store sees a name recorded by another one"


def _store_as(store: Any, source: str, text: str = WALNUT, *, dim: int, **metadata: str) -> None:
    """One memory stored under `source`, as an integration that writes to the store does."""
    chunk = Chunk(f"chunk-{source}", source, text, {"file": source, "ordinal": 0, "ord": 0, **metadata})
    store.upsert([chunk], [[1.0] + [0.0] * (dim - 1)])


def _texts(store: Any, *sources: Any) -> list[str]:
    return sorted(text for text, _metadata in store.texts_for_sources([str(source) for source in sources]))


def _policy(rules: dict[str, str]) -> SourceSecurityPolicy:
    """A policy that lets one principal erase what is filed under each prefix. The tools' caller is `local`."""
    return SourceSecurityPolicy(tuple(
        SourceRule(prefix, principals=frozenset({principal}), purposes=frozenset({"erasure"}))
        for prefix, principal in rules.items()
    ))


def _verified_by(store: Any, policy: SourceSecurityPolicy, source: str) -> None:
    """Mark the PostgreSQL rows of `source` as an index under `policy` writes them."""
    column = "source_uri" if isinstance(store, GenerationStore) else "source"
    table = "recall_chunks_v1" if isinstance(store, GenerationStore) else store.table
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (store.tenant,))
        marked = conn.execute(
            f"UPDATE {table} SET metadata = metadata || %s::jsonb WHERE tenant_id = %s AND {column} = %s",
            (json.dumps({"security_policy_digest": policy.digest}), store.tenant, source),
        ).rowcount
    assert marked, f"no row of {source} was marked"


def _notes_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str = "memos") -> Path:
    """An index root with one file of the person's and an empty memo folder, which the tools are set to."""
    root = tmp_path / "notes"
    (root / folder).mkdir(parents=True)
    (root / "garden.md").write_text("# Garden\n\nThe garden has a pond.\n", encoding="utf-8")
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(root))
    monkeypatch.setenv("RECALL_ASSISTANT_MEMOS", str(root / folder))
    return root


def _write_note(root: Path, folder: str = "memos", text: str = COLOUR) -> Path:
    """The next note of the memo folder, on disk and not indexed."""
    written = AssistantMemos(root / folder, index_root=root).write(text, "note")
    return root / folder / f"{written['memo_id']}.md"


def _empty_store(kind: str, tmp_path: Path, request: pytest.FixtureRequest) -> Any:
    """A lite store or a legacy table with no row."""
    if kind == "legacy":
        return request.getfixturevalue("make_store")(DIM)
    store = LiteStore(tmp_path / "store.db", dim=DIM)
    request.addfinalizer(store.close)
    return store


def _indexed(kind: str, root: Path, request: pytest.FixtureRequest) -> tuple[Any, Callable[[Path], str]]:
    """A store of every file under `root`, indexed or built as `kind` does it, and the address it gives a file."""
    if kind != "generation":
        store = _empty_store(kind, root.parent, request)
        Indexer(store, _Embedder(1), env={}).index_path(root)
        return store, str
    generations = request.getfixturevalue("manager")
    promote_local(generations, root, [path.relative_to(root).as_posix() for path in root.rglob("*.md")], "local-v1")
    store = served(generations)
    request.addfinalizer(store.close)
    return store, Path.as_uri


def _with_memo(
    servers: Envs, body: Callable[[Call, Any, Path, Callable[..., None]], Awaitable[None]]
) -> None:
    """Run `body` on the assistant server after it remembered note-0001 in its folder; the last argument
    stores another memory beside it."""
    memo = Path(servers[0]["RECALL_ASSISTANT_MEMOS"]) / "note-0001.md"

    async def run(assistant: Call, _plain: Call, state: dict[str, Any]) -> None:
        assert json.loads(await assistant("recall_remember", text=COLOUR))["memo_id"] == "note-0001"
        store, dim = state["store"], state["embedder"].dim
        await body(assistant, store, memo, lambda source, **kwargs: _store_as(store, source, dim=dim, **kwargs))

    _serve_both(servers, run)


def _on_disk(memo: Path) -> bool:
    return memo.is_file()


def _memo_refusal_state(store: LiteStore, memo: Path, journal: Path) -> tuple[bytes, bytes, tuple[Chunk, ...]]:
    return memo.read_bytes(), journal.read_bytes(), tuple(store.iter_chunks())


def _path_spellings(path: Path) -> set[str]:
    return {str(path), path.as_posix(), path.as_uri()}


def _names_each(refusal: str, memo: Path | str, other: str) -> bool:
    return refusal.startswith("RAISED ErasureRequestInvalid") and all(
        part in refusal for part in ("is ambiguous", f"'{memo}'", f"'{other}'", "`recall forget`")
    )


@TOOLS
@pytest.mark.parametrize(
    ("asked", "stored"),
    [("note-0001.md", "note-0001.md"), ("note-0001", "note-0001"), ("note-0001", "note-0001.md"),
     ("memos/note-0001.md", "memos/note-0001.md")],
)
def test_a_name_two_memories_have_is_refused_until_one_is_chosen(
    envs: Envs, tool: str, field: str, asked: str, stored: str  # noqa: F811  # the fixture, by name
) -> None:
    """N1 and N2. red_proofs.toml#assistant-erasure-name-read-without-the-store
    red_proofs.toml#assistant-erasure-absent-memo-name-goes-to-the-ordinary-eraser"""

    async def body(assistant: Call, store: Any, memo: Path, store_as: Callable[..., None]) -> None:
        store_as(stored)
        rows = store.count()
        refusal = await assistant(tool, sources=[asked])
        assert _names_each(refusal, memo, stored), f"the name two memories have was not refused: {refusal}"
        assert (store.count(), _on_disk(memo)) == (rows, True), "a refused erasure wrote something"

        chosen = json.loads(await assistant(tool, sources=[str(memo)]))
        assert (chosen[field], _on_disk(memo)) == ([str(memo)], False), chosen
        assert _texts(store, memo, stored) == [WALNUT], "the full path did not choose the assistant's memo alone"

        gone = json.loads(await assistant(tool, sources=[stored]))
        assert _texts(store, stored) == [WALNUT], f"the other memory was erased once the memo was gone: {gone}"
        assert (gone[field], gone["sources_not_found"]) == ([], [str(memo)]), gone

    _with_memo(envs, body)


@pytest.mark.parametrize("at_index_root", [False, True])
def test_forget_memo_refuses_an_id_another_memory_is_shown_by(
    envs: Envs, at_index_root: bool  # noqa: F811  # the fixture, by name
) -> None:
    """N1 for `recall_forget_memo`, beside a memory stored by name and beside a file at the index root.
    red_proofs.toml#assistant-forget-memo-reads-the-id-without-the-store"""

    async def body(assistant: Call, store: Any, memo: Path, store_as: Callable[..., None]) -> None:
        stored = str(memo.parents[1] / "note-0001.md") if at_index_root else "note-0001.md"
        store_as(stored, file="note-0001.md")
        rows = store.count()
        refusal = await assistant("recall_forget_memo", memo_id="note-0001")
        assert _names_each(refusal, memo, stored), f"the id two memories are shown by was not refused: {refusal}"
        assert (store.count(), _on_disk(memo)) == (rows, True), "a refused erasure wrote something"
        assert json.loads(await assistant("recall_forget", sources=[str(memo)]))["sources_removed"] == [str(memo)]
        assert (_texts(store, memo, stored), _on_disk(memo)) == ([WALNUT], False)

    _with_memo(envs, body)


@TOOLS
@pytest.mark.parametrize("name", ["note-0007.md", "note-0007", "memos/note-0007.md"])
def test_without_the_memo_a_short_name_leaves_the_memory_stored_under_it(
    envs: Envs, tool: str, field: str, name: str  # noqa: F811  # the fixture, by name
) -> None:
    """N2, with a key, whose repeat gives the same answer.
    red_proofs.toml#assistant-erasure-absent-memo-name-goes-to-the-ordinary-eraser"""

    async def body(assistant: Call, store: Any, memo: Path, store_as: Callable[..., None]) -> None:
        store_as(name)
        first = await assistant(tool, sources=[name], idempotency_key="names")
        assert _texts(store, name) == [WALNUT], f"the other memory was erased for a memo that is not there: {first}"
        answer, absent = json.loads(first), str(memo.with_name("note-0007.md"))
        assert (answer[field], answer["sources_not_found"]) == ([], [absent]), answer
        assert await assistant(tool, sources=[name], idempotency_key="names") == first
        assert _on_disk(memo) and _texts(store, memo) != [], "another memo of the folder was erased"

    _with_memo(envs, body)


@TOOLS
def test_without_the_memo_a_name_stored_otherwise_erases_nothing(
    envs: Envs, tool: str, field: str  # noqa: F811  # the fixture, by name
) -> None:
    """N3. red_proofs.toml#assistant-erasure-absent-memo-name-goes-to-the-ordinary-eraser"""

    async def body(assistant: Call, store: Any, memo: Path, store_as: Callable[..., None]) -> None:
        store_as("note-0007.md")
        raw = await assistant(tool, sources=["note-0007"])
        assert not raw.startswith("RAISED"), raw
        answer, absent = json.loads(raw), str(memo.with_name("note-0007.md"))
        assert (answer[field], answer["sources_not_found"]) == ([], [absent]), answer
        assert _texts(store, "note-0007.md") == [WALNUT]

    _with_memo(envs, body)


@TOOLS
def test_a_memo_whose_file_is_gone_is_still_told_from_its_namesake(
    envs: Envs, tool: str, field: str  # noqa: F811  # the fixture, by name
) -> None:
    """N1 for a memo with rows and no file. red_proofs.toml#assistant-erasure-memo-judged-by-its-file-alone"""

    async def body(assistant: Call, store: Any, memo: Path, store_as: Callable[..., None]) -> None:
        os.unlink(memo)
        store_as("note-0001.md")
        rows = store.count()
        refusal = await assistant(tool, sources=["note-0001.md"])
        assert _names_each(refusal, memo, "note-0001.md"), f"a memo still stored was passed over: {refusal}"
        assert store.count() == rows
        assert json.loads(await assistant(tool, sources=[str(memo)]))[field] == [str(memo)]
        assert _texts(store, memo, "note-0001.md") == [WALNUT]

    _with_memo(envs, body)


@TOOLS
@pytest.mark.parametrize("key", [None, "names"])
def test_a_refused_name_leaves_the_whole_call_undone_and_its_key_free(
    envs: Envs, tool: str, field: str, key: str | None  # noqa: F811  # the fixture, by name
) -> None:
    """N4, for a file name two memories outside the folder share, beside a memo of it.
    red_proofs.toml#assistant-erasure-shared-name-left-to-the-plain-eraser"""

    async def body(assistant: Call, store: Any, memo: Path, store_as: Callable[..., None]) -> None:
        elsewhere = [str(memo.parents[1] / part / "plan.md") for part in ("a", "b")]
        for source in elsewhere:
            store_as(source, file="plan.md")
        rows, sources = store.count(), ["note-0001", "plan.md"]
        refusal = await assistant(tool, sources=sources, idempotency_key=key)
        assert refusal.startswith("RAISED ErasureRequestInvalid"), refusal
        assert (store.count(), _on_disk(memo)) == (rows, True), "a memo was erased before the call was refused"
        assert json.loads(await assistant(tool, sources=[elsewhere[0]]))[field] == [elsewhere[0]]
        answer = json.loads(await assistant(tool, sources=sources, idempotency_key=key))
        assert answer[field] == sources, answer
        assert not _on_disk(memo) and _texts(store, memo, *elsewhere) == []

    _with_memo(envs, body)


def test_a_caller_the_policy_keeps_from_the_other_memory_is_not_told_of_it(tmp_path: Path) -> None:
    """N5, with the caller who may erase both as the control.
    red_proofs.toml#assistant-erasure-refusal-ignores-the-policy"""

    def rule(prefix: str, *principals: str) -> SourceRule:
        return SourceRule(prefix, principals=frozenset(principals), purposes=frozenset({"erasure"}))

    memos = AssistantMemos(tmp_path / "memos", index_root=tmp_path)
    policy = SourceSecurityPolicy((rule("memos", "agent", "owner"), rule(str(tmp_path / "hr"), "owner"),
                                   rule("note-0001.md", "owner")))
    memo, hidden = tmp_path / "memos" / "note-0001.md", tmp_path / "hr" / "note-0001.md"
    told = {}
    with LiteStore(tmp_path / "store.db", dim=LITE_DIM) as store:
        assert memos.write(COLOUR, "note", request_id="seed-memo")["memo_id"] == "note-0001"
        for source, file in ((memo, "memos/note-0001.md"), (hidden, "note-0001.md")):
            _store_as(store, str(source), dim=LITE_DIM, file=file, security_policy_digest=policy.digest)
        before = _memo_refusal_state(store, memo, memos.ledger_path)
        assert {chunk.source for chunk in before[2]} == {str(memo), str(hidden)}
        for principal in ("agent", "owner"):
            caller = AccessContext(principal, store.tenant, purpose="erasure")
            with pytest.raises(RecallError) as refused:
                memos.check_memo_name(
                    store, "note-0001", "note-0001", withdraw=False, security_policy=policy, security_context=caller
                )
            told[principal] = str(refused.value)
            assert _memo_refusal_state(store, memo, memos.ledger_path) == before
    assert "is ambiguous" in told["owner"] and str(hidden) in told["owner"], told
    assert "a full source path is decided separately" in told["agent"], told
    protected = _path_spellings(memo) | _path_spellings(hidden) | {hidden.relative_to(tmp_path).as_posix()}
    assert not any(path in told["agent"] for path in protected), told


def _tool(
    store: Any, policy: SourceSecurityPolicy | None = None, *, embedder: _Embedder | None = None,
) -> Callable[..., str]:
    """The registered tools over `store`, configured by the environment and under `policy`."""
    from recall_mcp.server import build_server

    tools = {tool.name: tool for tool in build_server()._tool_manager.list_tools()}
    state = {"store": store, "embedder": embedder, "calibration": None, "settings": Settings.from_env(dict(os.environ)),
             "source_security_policy": policy}
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))

    def call(name: str, **kwargs: Any) -> str:
        try:
            return str(asyncio.run(tools[name].fn(ctx=ctx, **kwargs)))
        except Exception as exc:  # noqa: BLE001  # the text of a failure is what is asserted on
            return f"RAISED {type(exc).__name__}: {exc}"

    return call


@requires_db
@TOOLS
@pytest.mark.parametrize("indexed", [True, False])
def test_the_legacy_table_tells_the_two_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_store: Any, tool: str, field: str, indexed: bool
) -> None:
    """N1 and N2 on the legacy table, for a memo at the index root itself, whose file has the name the
    other memory is stored under, before and after it is indexed.
    red_proofs.toml#assistant-erasure-one-source-of-the-name-is-the-memo
    red_proofs.toml#assistant-erasure-absent-memo-name-goes-to-the-ordinary-eraser"""
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    monkeypatch.setenv("RECALL_ASSISTANT_MEMOS", str(tmp_path))
    AssistantMemos(tmp_path, index_root=tmp_path).write(COLOUR, "note")
    path, store = tmp_path / "note-0001.md", make_store(4)
    if indexed:
        _store_as(store, str(path), COLOUR, dim=4, file="note-0001.md")
    _store_as(store, "note-0001.md", dim=4)
    rows, call = store.count(), _tool(store)

    refusal = call(tool, sources=["note-0001"])
    assert _names_each(refusal, path, "note-0001.md"), f"the name two memories have was not refused: {refusal}"
    assert (store.count(), path.exists()) == (rows, True), "a refused erasure wrote something"

    path.unlink()
    store.delete_sources([str(path)])
    gone = json.loads(call(tool, sources=["note-0001.md"]))
    assert store.count() == 1, f"the other memory was erased once the memo was gone: {gone}"
    assert (gone[field], gone["sources_not_found"]) == ([], [str(path)]), gone


@requires_db
@TOOLS
def test_a_generation_tells_the_two_apart(
    corpus: tuple[Any, Path], tool: str, field: str  # noqa: F811  # the fixture, by name
) -> None:
    """N1 and N2 on a promoted generation, whose rows name a memo by its manifest URI and its file.
    red_proofs.toml#assistant-erasure-local-uri-not-read-as-its-path
    red_proofs.toml#assistant-erasure-absent-memo-name-goes-to-the-ordinary-eraser"""
    generations, root = corpus
    (root / "pref-0001.md").write_text("# Cake\n\nThe walnut cake needs an oven.\n", encoding="utf-8")
    (root / "pref-0002.md").write_text("# Tart\n\nThe apple tart needs a dish.\n", encoding="utf-8")
    _build_tea(corpus, local=True)
    memo, other, tart = root / "memos" / "pref-0001.md", *((root / f"pref-000{n}.md").as_uri() for n in (1, 2))
    with served(generations) as store:
        call, rows = _tool(store), store.count()
        for name in ("pref-0001", "pref-0001.md"):
            refusal = call(tool, sources=[name])
            assert _names_each(refusal, memo, other), f"the name two memories have was not refused: {refusal}"
            assert f"'{memo.as_uri()}'" in refusal, f"the memo's own stored address is not listed: {refusal}"
        assert (store.count(), memo.exists()) == (rows, True), "a refused erasure wrote something"

        absent = json.loads(call(tool, sources=["pref-0002.md"]))
        assert _texts(store, tart) != [], f"another memory was erased for a memo that is not there: {absent}"
        assert (absent[field], absent["sources_not_found"]) == ([], [str(memo.with_name("pref-0002.md"))]), absent

        by_file = call(tool, sources=["memos/pref-0001.md"])
        assert not by_file.startswith("RAISED"), f"the memo's own file was taken for another memory: {by_file}"
        assert (json.loads(by_file)[field], memo.exists()) == (["memos/pref-0001.md"], False), by_file
        assert _texts(store, memo.as_uri()) == [] and _texts(store, other) != []
        gone = json.loads(call(tool, sources=["pref-0001.md"]))
        assert _texts(store, other) != [], f"the other memory was erased once the memo was gone: {gone}"
        assert (gone[field], gone["sources_not_found"]) == ([], [memo.as_uri()]), gone
        assert json.loads(call(tool, sources=[other]))[field] == [other] and _texts(store, other) == []


@TOOLS
@pytest.mark.parametrize("asked", ["id", "name", "path"])
@pytest.mark.parametrize("filed", ["bare", "elsewhere"])
@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("folder", ["root", "memos"])
@pytest.mark.parametrize("kind", ["lite", pytest.param("legacy", marks=requires_db)])
def test_a_memory_filed_under_the_memos_name_is_not_erased_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    kind: str, folder: str, indexed: bool, filed: str, asked: str, tool: str, field: str,
) -> None:
    """N6. red_proofs.toml#assistant-erasure-bare-name-passed-over-for-the-full-path
    red_proofs.toml#assistant-erasure-id-does-not-ask-for-the-file-name
    red_proofs.toml#assistant-erasure-lite-path-refused-for-a-namesake
    red_proofs.toml#assistant-erasure-namesake-passed-over-for-the-full-path"""
    memos = tmp_path if folder == "root" else tmp_path / folder
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    monkeypatch.setenv("RECALL_ASSISTANT_MEMOS", str(memos))
    if kind == "legacy":
        store = request.getfixturevalue("make_store")(4)
    else:
        store = LiteStore(tmp_path / "store.db", dim=4)
        request.addfinalizer(store.close)
    AssistantMemos(memos, index_root=tmp_path).write(COLOUR, "note")
    path = memos / "note-0001.md"
    key = path.relative_to(tmp_path).as_posix()
    other = key if filed == "bare" else f"/another/root/{key}"
    if indexed:
        _store_as(store, str(path), COLOUR, dim=4, file=key)
    _store_as(store, other, dim=4, file=key)
    rows, name = store.count(), {"id": "note-0001", "name": key, "path": str(path)}[asked]

    answer = _tool(store)(tool, sources=[name])
    assert _texts(store, other) == [WALNUT], f"the other memory was erased in the memo's place: {answer}"
    if asked == "path" and indexed and kind == "lite":
        assert not answer.startswith("RAISED"), f"the full path of the indexed memo was refused: {answer}"
        assert json.loads(answer)[field] == [name], answer
        assert (_texts(store, path), path.exists()) == ([], False), f"the memo was not erased: {answer}"
    else:
        assert _names_each(answer, path, other), f"the name two memories have was not refused: {answer}"
        assert (store.count(), path.exists()) == (rows, True), "a refused erasure wrote something"


@requires_db
@TOOLS
@pytest.mark.parametrize("asked", ["id", "name", "path"])
def test_a_generation_of_another_folder_is_not_erased_for_the_memo(
    corpus: tuple[Any, Path], monkeypatch: pytest.MonkeyPatch,  # noqa: F811  # the fixture, by name
    asked: str, tool: str, field: str,
) -> None:
    """N6 on a generation built from `sub/` alone, which files `sub/pref-0001.md` as `pref-0001.md`, the
    name of a memo at the index root that no build has read.
    red_proofs.toml#assistant-erasure-one-source-of-the-name-is-the-memo"""
    generations, root = corpus
    monkeypatch.setenv("RECALL_ASSISTANT_MEMOS", str(root))
    promote(generations, {"sub/pref-0001.md": b"# Cake\n\nThe walnut cake needs an oven.\n"}, "corpus-v1")
    written = AssistantMemos(root, index_root=root).write(COLOUR, "pref")
    memo, other = root / "pref-0001.md", uri(generations, "sub/pref-0001.md")
    assert written == {"memo_id": "pref-0001"} and memo.exists(), written
    with served(generations) as store:
        filed = store.sources_for_identifiers(["pref-0001.md"])
        assert filed == {"pref-0001.md": [other]}, f"the build filed the other memory otherwise: {filed}"
        rows, name = store.count(), {"id": "pref-0001", "name": "pref-0001.md", "path": str(memo)}[asked]
        answer = _tool(store)(tool, sources=[name])
        assert _texts(store, other) != [], f"the other memory was erased in the memo's place: {answer}"
        assert _names_each(answer, memo, other), f"the name two memories have was not refused: {answer}"
        assert (store.count(), memo.exists()) == (rows, True), "a refused erasure wrote something"


def _refused_by_every_name(
    call: Callable[..., str], tool: str, memo: Path, key: str, *others: str, by_path: bool = True
) -> None:
    """`tool` refuses the memo's id, its file's name and, if `by_path`, its full path, and names every source it
    could be."""
    for name in (memo.stem, key, *([str(memo)] if by_path else [])):
        answer = call(tool, sources=[name])
        assert all(_names_each(answer, memo, other) for other in others), f"{name} was not refused: {answer}"


def _memo_on_the_legacy_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    """note-0001 written in `memos/`, which no build has read, and the digest of its bytes."""
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(tmp_path))
    monkeypatch.setenv("RECALL_ASSISTANT_MEMOS", str(tmp_path / "memos"))
    AssistantMemos(tmp_path / "memos", index_root=tmp_path).write(COLOUR, "note")
    path = tmp_path / "memos" / "note-0001.md"
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@requires_db
@TOOLS
@pytest.mark.parametrize("state", ["copy", "copy-and-other", "file-gone"])
def test_a_name_with_no_certain_memo_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_store: Any, state: str, tool: str, field: str
) -> None:
    """N6 on the legacy table: beside an unindexed memo, a copy of it from another folder; beside an indexed
    one, that copy and a third memory; and the rows of a memo whose file is gone, beside another memory.
    red_proofs.toml#assistant-erasure-one-source-of-the-name-is-the-memo
    red_proofs.toml#assistant-erasure-memo-judged-by-its-file-alone"""
    path, digest = _memo_on_the_legacy_table(tmp_path, monkeypatch)
    key, copy, other = "memos/note-0001.md", "/a/copy/memos/note-0001.md", "/another/root/memos/note-0001.md"
    stored = {"copy": {copy: COLOUR}, "copy-and-other": {str(path): COLOUR, copy: COLOUR, other: WALNUT},
              "file-gone": {str(path): COLOUR, other: WALNUT}}[state]
    store = make_store(4)
    for source, text in stored.items():
        _store_as(store, source, text, dim=4, file=key, content_hash=digest if text == COLOUR else "0" * 64)
    if state == "file-gone":
        path.unlink()
    call, others = _tool(store), [source for source in stored if source != str(path)]
    _refused_by_every_name(call, tool, path, key, *others, by_path=state != "file-gone")
    by_id = call("recall_forget_memo", memo_id="note-0001")
    assert all(_names_each(by_id, path, source) for source in others), f"the id was not refused: {by_id}"
    assert _texts(store, *stored) == sorted(stored.values()), "a refused erasure erased a memory"
    assert path.exists() == (state != "file-gone"), "a refused erasure deleted the memo's file"
    if state == "file-gone":
        exact = call(tool, sources=[str(path)])
        assert not exact.startswith("RAISED"), f"the exact address of a stored row was refused: {exact}"
        assert (json.loads(exact)[field], _texts(store, *stored)) == ([str(path)], [WALNUT]), exact


def _adopt(tenant: str, source: str, **metadata: str) -> None:
    """A row of the table an upgrade adopted, which stays beside the tenant's generations."""
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        conn.execute(
            "INSERT INTO chunks (tenant_id, id, source, text, embedding, metadata) VALUES (%s, %s, %s, %s, %s, %s)",
            (tenant, f"legacy-{uuid.uuid4().hex[:8]}", source, "adopted body",
             "[" + ",".join(["0.0"] * 63) + ",1.0]", json.dumps(metadata)),
        )


@requires_db
@TOOLS
@pytest.mark.parametrize("state", ["object-store", "third-elsewhere"])
def test_adopted_rows_beside_a_generation_leave_the_memo_uncertain(
    corpus: tuple[Any, Path], state: str, tool: str, field: str  # noqa: F811  # the fixture, by name
) -> None:
    """N6 for a memo stored by its full path in the rows an upgrade adopted, and edited since: beside an
    object store's build of its name, and beside its own `file://` URI and a memory of another folder.
    red_proofs.toml#assistant-erasure-one-source-of-the-name-is-the-memo"""
    generations, root = corpus
    _build_tea(corpus, local=state == "third-elsewhere")
    key, memo = "memos/pref-0001.md", root / "memos" / "pref-0001.md"
    others = [uri(generations, key)] if state == "object-store" else [memo.as_uri(), f"/another/root/{key}"]
    for source in [str(memo), *others[1:]]:
        _adopt(generations.tenant_id, source, file=key)
    memo.write_bytes(memo.read_bytes() + b"\nEdited since the build.\n")
    with served(generations) as store:
        before = [_texts(store, source) for source in (memo, *others)]
        assert all(before), f"a memory was not stored: {before}"
        _refused_by_every_name(_tool(store), tool, memo, key, *others)
        assert [_texts(store, source) for source in (memo, *others)] == before, "a refused erasure erased a memory"
    assert memo.exists(), "a refused erasure deleted the memo's file"


@requires_db
@pytest.mark.parametrize("filed", [True, False])
@pytest.mark.parametrize(
    ("tool", "asked"),
    [(tool, asked) for tool in ("recall_forget", "recall_withdraw") for asked in ("id", "name", "path")]
    + [("recall_forget_memo", "id")],
)
def test_a_memo_stored_by_its_path_and_by_its_uri_is_one_memo(
    corpus: tuple[Any, Path], tool: str, asked: str, filed: bool  # noqa: F811  # the fixture, by name
) -> None:
    """N6 for a tenant moved to generations of local files: the adopted row under the memo's full path, with
    or without a `file` of its own, and the generation's row under its `file://` URI go in one call, with the
    memo's fact, its file and its write request.
    red_proofs.toml#assistant-erasure-local-uri-not-read-as-its-path
    red_proofs.toml#assistant-erasure-eraser-asks-by-the-shared-name"""
    generations, root = corpus
    _build_tea(corpus, local=True, request_id="write-1")
    key, memo = "memos/pref-0001.md", root / "memos" / "pref-0001.md"
    _adopt(generations.tenant_id, str(memo), **({"file": key} if filed else {}))
    name = {"id": "pref-0001", "name": key, "path": str(memo)}[asked]
    with served(generations) as store:
        assert _texts(store, memo) == ["adopted body"] and _texts(store, memo.as_uri()) != []
        answer = _tool(store)(tool, **({"memo_id": name} if tool == "recall_forget_memo" else {"sources": [name]}))
        assert not answer.startswith("RAISED"), f"the memo's two addresses were taken for two memories: {answer}"
        assert _texts(store, memo, memo.as_uri()) == [], f"a row of the memo is left: {answer}"
        assert listed(store) == [], f"the memo's fact is still listed: {answer}"
    assert not memo.exists(), f"the memo's file is left: {answer}"
    requests = load_ledger(AssistantMemos(memo.parent, index_root=root).ledger_path)["requests"]
    assert requests["write-1"].get("erased") is True, requests


@requires_db
def test_a_withdrawal_leaves_a_forgotten_namesake_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_store: Any
) -> None:
    """N6 for a namesake with no rows left, whose record still retires what it superseded. Withdrawing the memo,
    which no build has read, removes the memo's file alone; the namesake is withdrawn by its address.
    red_proofs.toml#assistant-erasure-eraser-asks-by-the-shared-name"""
    path, _digest = _memo_on_the_legacy_table(tmp_path, monkeypatch)
    key, other, store = "memos/note-0001.md", "/another/root/memos/note-0001.md", make_store(4)
    _store_as(store, "/another/root/old.md", COLOUR, dim=4, file="old.md")
    _store_as(store, other, dim=4, file=key, supersedes="old.md")
    forget_memory(store, [other])
    assert (_texts(store, other), store.supersession_graph().successor("old.md")) == ([], key)
    answer = _tool(store)("recall_withdraw", sources=["note-0001"])
    assert store.supersession_graph().successor("old.md") == key, f"the other memory was withdrawn: {answer}"
    assert not answer.startswith("RAISED"), f"a memory that is no longer stored kept the memo's file: {answer}"
    assert (json.loads(answer)["sources_withdrawn"], path.exists()) == ([], False), answer

    withdrawn = json.loads(_tool(store)("recall_withdraw", sources=[other]))
    assert withdrawn["sources_withdrawn"] == [other], withdrawn
    assert store.supersession_graph().successor("old.md") is None, f"the address was not withdrawn: {withdrawn}"


@requires_db
@pytest.mark.parametrize("state", ["built", "edited", "another"])
def test_a_memory_in_an_object_store_is_not_taken_for_the_memo(
    corpus: tuple[Any, Path], monkeypatch: pytest.MonkeyPatch, state: str  # noqa: F811  # the fixture, by name
) -> None:
    """N4 and N6 on a generation of `s3://` sources, which name no local path: the memo as built, the memo
    edited since, and another memory of the same bytes while no build has read the memo.
    Once the stored address is erased, the refused request itself, under its key, removes the memo's file
    and its write request. red_proofs.toml#assistant-erasure-one-source-of-the-name-is-the-memo"""
    generations, root = corpus
    key, memo, tenant = "memos/pref-0001.md", root / "memos" / "pref-0001.md", generations.tenant_id
    if state == "another":
        with served(generations) as store:
            _remember(_tool(store), "tea", "2026-01-01", request_id="write-1")
        elsewhere = {f"sub/{key}": memo.read_bytes(), "sub/mem/garden.md": b"# Garden\n\nThe garden has a pond.\n"}
        promote(generations, elsewhere, "corpus-v1")
    else:
        _build_tea(corpus, request_id="write-1")
    source = uri(generations, f"sub/{key}" if state == "another" else key)
    journal = AssistantMemos(memo.parent, index_root=root).ledger_path
    limiter = _ReleasingLimiter()
    if state == "edited":
        memo.write_bytes(b"The user drinks cocoa.\n")
    with served(generations) as store:
        filed = store.sources_for_identifiers([key])
        assert filed == {key: [source]}, f"the build filed the memory otherwise: {filed}"
        call, before = _tool(store), (_texts(store, source), memo.read_bytes(), journal.read_bytes())
        state_of_server = _authenticated(limiter)
        state_of_server["stores"] = SimpleNamespace(
            control_plane=None, get=lambda _tenant: store, get_shadow=lambda _tenant: None
        )

        def keyed() -> str:
            try:
                return str(_run("recall_forget", state_of_server, monkeypatch, _Token([SCOPE_FORGET], tenant),
                                sources=["pref-0001"], idempotency_key="key-1"))
            except Exception as exc:  # noqa: BLE001  # the text of a failure is what is asserted on
                return f"RAISED {type(exc).__name__}: {exc}"

        for tool in ("recall_forget", "recall_withdraw"):
            _refused_by_every_name(call, tool, memo, key, source)
        by_id = call("recall_forget_memo", memo_id="pref-0001")
        assert _names_each(by_id, memo, source), f"the id was not refused: {by_id}"
        refusal = keyed()
        assert _names_each(refusal, memo, source), f"the id was not refused under a key: {refusal}"
        assert limiter.released == [(tenant, "key-1")], f"the key is still reserved: {limiter.released}"
        after = (_texts(store, source), memo.read_bytes(), journal.read_bytes())
        assert before[0] != [] and after == before, "a refused erasure wrote something"

        erased = json.loads(call("recall_forget", sources=[source]))
        assert erased["sources_removed"] == [source], erased
        assert (_texts(store, source), memo.exists()) == ([], True), erased
        answer = keyed()
        assert not answer.startswith("RAISED"), f"the request is still refused: {answer}"
        assert not memo.exists(), f"the memo's file is left: {answer}"
        assert json.loads(answer)["sources_removed"] == [], f"a memo with no stored row is listed: {answer}"
        assert "No stored row of pref-0001 was found" in answer, answer
    requests = load_ledger(journal)["requests"]
    assert requests["write-1"].get("erased") is True, requests


@pytest.mark.parametrize(
    ("kind", "state"),
    [("lite", "stored"), ("lite", "not-stored"), ("lite", "file-gone"),
     pytest.param("legacy", "stored", marks=requires_db)],
)
def test_the_refusal_says_how_to_look_and_when_the_memo_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, kind: str, state: str
) -> None:
    """N7, beside two memories of its file name, for a memo with its row, with its file only and with no file.
    red_proofs.toml#assistant-erasure-refusal-calls-an-address-the-memo
    red_proofs.toml#assistant-erasure-refusal-hides-when-the-memo-is-gone
    red_proofs.toml#assistant-erasure-refusal-asks-the-policy-for-the-memos-path
    red_proofs.toml#assistant-erasure-memo-judged-by-its-file-alone"""
    path, key = _write_note(_notes_folder(tmp_path, monkeypatch)), "memos/note-0001.md"
    store = _empty_store(kind, tmp_path, request)
    stored = [*(f"/another/{folder}/{key}" for folder in ("a", "b")), *([] if state == "not-stored" else [str(path)])]
    for source in stored:
        _store_as(store, source, dim=DIM, file=key)
    if state == "file-gone":
        path.unlink()
    advice = _tool(store)("recall_forget", sources=[key])
    assert _names_each(advice, path, stored[0]), f"the name three memories have was not refused: {advice}"
    assert (len(_texts(store, *stored)), path.exists()) == (len(stored), state != "file-gone"), advice
    listed = ", ".join(f"'{source}'" for source in sorted(stored))
    assert f"the stored memories [{listed}]" in advice, f"not every stored address is listed: {advice}"
    assert all(part in advice for part in (
        "Nothing was erased", "cannot tell which one is meant", "Look at each first",
        "recall_forget_memo in docs/API.md", "gone once each address that holds it is erased",
    )), advice
    assert not any(claim in advice for claim in (
        "is this memo", "is the memo", "use an exact", "delete its file by hand", "erases the memo alone",
    )), advice


@requires_db
def test_the_command_line_erases_the_one_source_meant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cli_table: str,
    own_tenant: Callable[[], str],
) -> None:
    """The way out the refusal gives, for a memo indexed from another path than its folder's: the source on
    the command line, then the file by its id.
    red_proofs.toml#assistant-erasure-one-source-of-the-name-is-the-memo"""
    path, digest = _memo_on_the_legacy_table(tmp_path, monkeypatch)
    monkeypatch.setenv("RECALL_TRUST_MODE", "development")
    source = "/another/root/memos/note-0001.md"
    with PgVectorStore(TEST_DSN, 64, table=cli_table, tenant=own_tenant()) as store:
        base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "--tenant", store.tenant]
        _store_as(store, source, COLOUR, dim=64, file="memos/note-0001.md", content_hash=digest)
        call = _tool(store)
        refusal = call("recall_forget", sources=["note-0001"])
        assert _names_each(refusal, path, source), f"a memory of another folder was not refused: {refusal}"
        assert (_texts(store, source), path.exists()) == ([COLOUR], True), "a refused erasure wrote something"

        cli_main([*base, "forget", source, "--yes"])
        assert "forgot 1 chunk(s) from 1 source(s)" in capsys.readouterr().out
        assert (_texts(store, source), path.exists()) == ([], True), "the command erased something else"

        answer = call("recall_forget", sources=["note-0001"])
        assert not answer.startswith("RAISED"), f"the memo is still refused: {answer}"
        assert not path.exists(), f"the memo's file is left: {answer}"
        assert json.loads(answer)["sources_removed"] == [], f"a memo with no stored row is listed: {answer}"
        assert "No stored row of note-0001 was found" in answer, answer


@requires_db
@TOOLS
@pytest.mark.parametrize("built_from", ["root", "elsewhere"])
def test_a_generation_of_local_files_knows_the_memo_by_its_path(
    manager: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811  # the fixture, by name
    built_from: str, tool: str, field: str,
) -> None:
    """N6 on a generation of `file://` sources: the memo is erased whatever its bytes are since the build, and
    a file of the same bytes in another folder is not the memo.
    red_proofs.toml#assistant-erasure-one-source-of-the-name-is-the-memo
    red_proofs.toml#assistant-erasure-local-uri-not-read-as-its-path"""
    root, built = tmp_path / "root", tmp_path / built_from
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(root))
    monkeypatch.setenv("RECALL_ASSISTANT_MEMOS", str(root / "memos"))
    AssistantMemos(root / "memos", index_root=root).write(COLOUR, "note")
    key, memo = "memos/note-0001.md", root / "memos" / "note-0001.md"
    for name, data in ((key, memo.read_bytes()), ("mem/garden.md", b"# Garden\n\nThe garden has a pond.\n")):
        (built / name).parent.mkdir(parents=True, exist_ok=True)
        (built / name).write_bytes(data)
    promote_local(manager, built, [key, "mem/garden.md"], "local-v1")
    source = (built / key).as_uri()
    if built_from == "root":
        memo.write_bytes(memo.read_bytes() + b"Edited since the build.\n")
    with served(manager) as store:
        filed = store.sources_for_identifiers([key])
        assert filed == {key: [source]}, f"the build filed the memory otherwise: {filed}"
        if built_from == "elsewhere":
            _refused_by_every_name(_tool(store), tool, memo, key, source)
            assert _texts(store, source) != [] and memo.exists(), "a refused erasure wrote something"
            return
        answer = _tool(store)(tool, sources=["note-0001"])
        assert not answer.startswith("RAISED"), f"the memo's own file was taken for another memory: {answer}"
        assert json.loads(answer)[field] == ["note-0001"], answer
        assert (_texts(store, source), memo.exists()) == ([], False), f"the memo was not erased: {answer}"


BY_EACH_NAME = pytest.mark.parametrize(
    ("tool", "asked"),
    [(tool, asked) for tool in ("recall_forget", "recall_withdraw") for asked in ("id", "name", "path")]
    + [("recall_forget_memo", "id")],
)


def _erased_by(call: Callable[..., str], tool: str, name: str) -> None:
    """`tool` erases the memo asked for as `name`, and its answer says so."""
    answer = call(tool, **({"memo_id": name} if tool == "recall_forget_memo" else {"sources": [name]}))
    assert not answer.startswith("RAISED"), f"the memo was refused: {answer}"
    said = {"recall_forget": "sources_removed", "recall_withdraw": "sources_withdrawn", "recall_forget_memo": "deleted"}
    assert json.loads(answer)[said[tool]] == (1 if tool == "recall_forget_memo" else [name]), answer


@pytest.mark.parametrize("tool", ["recall_forget", "recall_withdraw", "recall_forget_memo"])
@pytest.mark.parametrize("file_rule", [None, "local", "owner"], ids=["relative", "allowed", "denied"])
def test_memo_file_erasure_respects_its_full_path_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str, file_rule: str | None,
) -> None:
    """The native file rule governs deletion, and a refusal leaves the memo and its stored data intact."""
    root = _notes_folder(tmp_path, monkeypatch)
    memos = AssistantMemos(root / "memos", index_root=root)
    memo_id = memos.write(COLOUR, "note", request_id="seed-memo")["memo_id"]
    memo = memos.folder / f"{memo_id}.md"
    uri = memo.as_uri()
    rules = {"memos": "local"}
    if file_rule is not None:
        rules[str(memo)] = file_rule
    policy = _policy(rules)
    store = _empty_store("lite", tmp_path, request)
    _store_as(store, uri, COLOUR, dim=DIM, file=f"memos/{memo.name}", security_policy_digest=policy.digest)
    call = _tool(store, policy, embedder=_Embedder(1))

    def state():
        return (
            memo.read_bytes(), memos.ledger_path.read_bytes(), tuple(store.iter_chunks()),
            store.forgotten_sources([str(memo), uri]),
        )

    before = state()
    assert [(chunk.source, chunk.text) for chunk in before[2]] == [(uri, COLOUR)]
    if file_rule == "owner":
        asked = {"memo_id": memo_id} if tool == "recall_forget_memo" else {"sources": [memo_id]}
        refusal = call(tool, **asked)
        assert refusal == (
            f"RAISED ErasureNotAuthorized: source {memo_id!r} is not authorized for erasure by that name; "
            "a full source path is decided separately"
        )
        assert state() == before
        return

    _erased_by(call, tool, memo_id)
    assert not memo.exists() and store.count() == 0
    assert load_ledger(memos.ledger_path)["requests"]["seed-memo"].get("erased") is True


@requires_db
@BY_EACH_NAME
def test_a_memo_stored_only_by_its_path_loses_that_row_with_its_file(
    corpus: tuple[Any, Path], tool: str, asked: str  # noqa: F811  # the fixture, by name
) -> None:
    """N8 for an adopted row under the memo's full path, with no `file` of its own, that no generation holds.
    red_proofs.toml#assistant-erasure-eraser-asks-by-the-shared-name"""
    generations, root = corpus
    assert AssistantMemos(root / "memos", index_root=root).write(COLOUR, "pref") == {"memo_id": "pref-0001"}
    key, memo = "memos/pref-0001.md", root / "memos" / "pref-0001.md"
    _adopt(generations.tenant_id, str(memo))
    with served(generations) as store:
        assert _texts(store, memo) == ["adopted body"] and store.sources_for_identifiers([key]) == {}
        _erased_by(_tool(store), tool, {"id": "pref-0001", "name": key, "path": str(memo)}[asked])
        assert _texts(store, memo) == [], "the memo's row is left"
    assert not memo.exists(), "the memo's file is left"


@requires_db
@TOOLS
@pytest.mark.parametrize("recorded", [False, True])
@pytest.mark.parametrize("kind", ["legacy", "generation"])
def test_a_policy_on_file_names_decides_who_erases_the_memo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    kind: str, recorded: bool, tool: str, field: str,
) -> None:
    """N9 for a memo stored by its path in the legacy table or by its `file://` URI in a generation: a caller the
    policy allows erases it, unless an older record holds its address as one of its names.
    red_proofs.toml#assistant-erasure-denied-address-is-told"""
    path, _digest = _memo_on_the_legacy_table(tmp_path, monkeypatch)
    key = "memos/note-0001.md"
    if kind == "legacy":
        store, source = request.getfixturevalue("make_store")(4), str(path)
        _store_as(store, source, COLOUR, dim=4, file=key)
    else:
        generations, source = request.getfixturevalue("manager"), path.as_uri()
        (tmp_path / "mem").mkdir()
        (tmp_path / "mem" / "garden.md").write_bytes(b"# Garden\n\nThe garden has a pond.\n")
        promote_local(generations, tmp_path, [key, "mem/garden.md"], "local-v1")
        store = served(generations)
        request.addfinalizer(store.close)
    if recorded:
        names = {"chunk_ids": ["older"], "names": sorted([key, source]), "aliases": [key]}
        store.append_audit_event(PRUNE_SOURCE_CHUNKS, names, source_uri=source)

    denies, allows = _policy({"memos": "owner"}), _policy({"memos": "local"})
    journal = AssistantMemos(path.parent, index_root=tmp_path).ledger_path
    before = (_texts(store, source), path.read_bytes(), journal.read_bytes())
    assert before[0] != [], "the memo was not stored"
    _verified_by(store, denies, source)
    refusal = _tool(store, denies)(tool, sources=["note-0001"])
    assert refusal.startswith("RAISED ErasureNotAuthorized"), f"a caller the policy denies was let in: {refusal}"
    assert (_texts(store, source), path.read_bytes(), journal.read_bytes()) == before, "a refused erasure wrote"

    _verified_by(store, allows, source)
    answer = _tool(store, allows)(tool, sources=["note-0001"])
    if recorded:
        assert answer.startswith("RAISED ErasureNotAuthorized"), f"the older record was passed over: {answer}"
        assert "'note-0001'" in answer and str(path) not in answer and source not in answer, (
            f"the refusal does not name the memo as the caller did: {answer}"
        )
        assert (_texts(store, source), path.read_bytes(), journal.read_bytes()) == before, "a refused erasure wrote"
        return
    assert not answer.startswith("RAISED"), f"a caller the policy allows was refused: {answer}"
    assert json.loads(answer)[field] == ["note-0001"], answer
    assert (_texts(store, source), path.exists()) == ([], False), f"the memo was not erased: {answer}"


@KINDS
@TOOLS
@pytest.mark.parametrize("name", ["note-0001.md", "note-0001"])
def test_a_repeated_short_name_never_reaches_the_persons_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    kind: str, name: str, tool: str, field: str,
) -> None:
    """N1 and N2 for the person's own `note-0001.md` at the top of the index root, beside the memo: refused twice,
    then the memo goes by its full path, and the same call finds nothing. The person's address erases theirs.
    red_proofs.toml#assistant-erasure-absent-memo-name-goes-to-the-ordinary-eraser"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo, person = _write_note(root), root / "note-0001.md"
    person.write_text(f"# Cake\n\n{WALNUT}\n", encoding="utf-8")
    store, address = _indexed(kind, root, request)
    call, theirs = _tool(store), _texts(store, address(person))
    before = _texts(store, address(memo), address(person))
    assert theirs != [] and len(before) > len(theirs), f"a memory was not stored: {before}"

    for turn in ("first", "second"):
        for refusal in (call(tool, sources=[name]), call("recall_forget_memo", memo_id="note-0001")):
            assert _names_each(refusal, memo, address(person)), f"the {turn} call was not refused: {refusal}"
        assert _texts(store, address(memo), address(person)) == before, f"the {turn} call erased a memory"
        assert memo.exists() and person.exists(), f"the {turn} call deleted a file"

    chosen = call(tool, sources=[str(memo)])
    assert not chosen.startswith("RAISED"), f"the memo's full path was refused: {chosen}"
    assert json.loads(chosen)[field] == [str(memo)], chosen
    assert (_texts(store, address(memo)), memo.exists()) == ([], False), f"the memo was not erased: {chosen}"

    again = json.loads(call(tool, sources=[name]))
    assert _texts(store, address(person)) == theirs, f"the person's memory was erased by a repeated call: {again}"
    assert (again[field], again["sources_not_found"]) == ([], [address(memo)]), again
    assert json.loads(call("recall_forget_memo", memo_id="note-0001")) == {"deleted": 0}
    assert _texts(store, address(person)) == theirs and person.exists(), "the person's memory was erased by the id"

    meant = json.loads(call(tool, sources=[address(person)]))
    assert (meant[field], _texts(store, address(person))) == ([address(person)], []), meant


@TABLES
@TOOLS
@pytest.mark.parametrize("second", ["allowed", "denied", "file-gone", "never-there"])
def test_a_second_memo_the_policy_denies_leaves_the_whole_call_undone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    kind: str, second: str, tool: str, field: str,
) -> None:
    """N4 under a source policy written on file names that allows the first memo: the second one denied, denied
    with its file gone, and denied with neither row nor file. Allowed, both go.
    red_proofs.toml#assistant-erasure-policy-asked-about-stored-rows-alone"""
    root = _notes_folder(tmp_path, monkeypatch)
    notes = [_write_note(root), _write_note(root, text=WALNUT)]
    assert [note.name for note in notes] == ["note-0001.md", "note-0002.md"]
    policy = _policy({"memos/note-0001.md": "local", "memos/note-0002.md": "local" if second == "allowed" else "owner"})
    store = _empty_store(kind, tmp_path, request)
    for note in notes[:1] if second == "never-there" else notes:
        _store_as(store, str(note), COLOUR, dim=DIM, file=f"memos/{note.name}",
                  security_policy_digest=policy.digest)
    if second in ("file-gone", "never-there"):
        notes[1].unlink()
    before = (_texts(store, *notes), [note.exists() for note in notes])
    answer = _tool(store, policy)(tool, sources=["note-0001", "note-0002"])
    after = (_texts(store, *notes), [note.exists() for note in notes])
    if second == "allowed":
        assert not answer.startswith("RAISED"), f"two memos the caller may erase were refused: {answer}"
        assert (json.loads(answer)[field], after) == (["note-0001", "note-0002"], ([], [False, False])), answer
    else:
        assert after == before, f"a memo was erased before the call was refused: {answer}"
        assert answer.startswith("RAISED ErasureNotAuthorized"), f"a memo the policy denies was let in: {answer}"


@KINDS
@TOOLS
@pytest.mark.parametrize("stored", [True, False])
def test_the_answer_says_whether_a_row_of_the_memo_was_erased(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    kind: str, stored: bool, tool: str, field: str,
) -> None:
    """N10 for a memo asked for by its id, with its row and with its file only.
    red_proofs.toml#assistant-erasure-memo-with-no-row-is-listed
    red_proofs.toml#assistant-erasure-answer-does-not-say-no-row-was-found
    red_proofs.toml#assistant-erasure-answer-gives-the-stored-address"""
    root = _notes_folder(tmp_path, monkeypatch)
    if stored:
        memo = _write_note(root)
        store, address = _indexed(kind, root, request)
    else:
        store, address = _indexed(kind, root, request)
        memo = _write_note(root)
    held, garden = _texts(store, address(memo)), _texts(store, address(root / "garden.md"))
    assert (held != [], garden != []) == (stored, True), "the store does not hold what the test needs"
    answer = _tool(store)(tool, sources=["note-0001"])
    assert not answer.startswith("RAISED"), f"the memo was refused: {answer}"
    assert (_texts(store, address(memo)), memo.exists()) == ([], False), f"the memo was not erased: {answer}"
    assert _texts(store, address(root / "garden.md")) == garden, f"another memory was erased: {answer}"
    listed_as, message = json.loads(answer)[field], json.loads(answer)["message"]
    if stored:
        assert listed_as == ["note-0001"], f"an erased memo is not listed: {answer}"
        assert f"{len(held)} chunk(s) from 1 source(s)" in message, message
        assert "file://" not in answer and str(memo) not in answer, f"the answer gives an address: {answer}"
    else:
        assert listed_as == [], f"a memo with no stored row is listed as erased: {answer}"
        assert "No stored row of note-0001 was found" in message, message


@pytest.mark.parametrize("stored_by", ["path", "uri"])
def test_a_memo_put_back_after_a_forget_is_listed_when_its_record_is_withdrawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, stored_by: str
) -> None:
    """N10 for a memo with no row left, whose record still retires the memory it superseded. The record has the
    address the memo was stored under, its path or its `file://` URI.
    red_proofs.toml#assistant-erasure-withdrawn-record-is-not-listed
    red_proofs.toml#exact-withdrawal-does-not-find-a-record"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo, store = _write_note(root), _empty_store("lite", tmp_path, request)
    text, call, address = memo.read_bytes(), _tool(store), str(memo) if stored_by == "path" else memo.as_uri()
    _store_as(store, str(root / "garden.md"), dim=DIM, file="garden.md")
    _store_as(store, address, COLOUR, dim=DIM, file="memos/note-0001.md", supersedes="garden.md")
    assert json.loads(call("recall_forget", sources=["note-0001"]))["sources_removed"] == ["note-0001"]
    retired_by = store.supersession_graph().successor("garden.md")
    assert (_texts(store, address), memo.exists(), retired_by) == ([], False, "memos/note-0001.md")
    memo.write_bytes(text)
    answer = call("recall_withdraw", sources=["note-0001"])
    assert not answer.startswith("RAISED"), f"the memo put back was refused: {answer}"
    assert json.loads(answer)["sources_withdrawn"] == ["note-0001"], f"a withdrawn record is not listed: {answer}"
    assert store.supersession_graph().successor("garden.md") is None, f"the record was not withdrawn: {answer}"
    assert not memo.exists() and _texts(store, root / "garden.md") == [WALNUT], answer


@TOOLS
def test_the_limit_on_names_counts_the_memos(
    envs: Envs, tool: str, field: str  # noqa: F811  # the fixture, by name
) -> None:
    """N4 for one memo and as many other names as one call may have.
    red_proofs.toml#assistant-erasure-names-looked-up-before-they-are-counted"""

    async def body(assistant: Call, store: Any, memo: Path, store_as: Callable[..., None]) -> None:
        rows, names = store.count(), [f"missing-{number}.md" for number in range(MAX_FORGET_SOURCES)]
        answer = await assistant(tool, sources=["note-0001", *names])
        assert (store.count(), _on_disk(memo)) == (rows, True), "a memo was erased by a call over the limit"
        assert answer.startswith("RAISED ErasureRequestInvalid"), f"a call over the limit was let in: {answer[:300]}"

    _with_memo(envs, body)


@TOOLS
def test_a_call_over_the_limit_is_refused_before_a_name_is_looked_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str, field: str
) -> None:
    """N4 for one name more than a call may have, each the id of a memo that is not there.
    red_proofs.toml#assistant-erasure-names-looked-up-before-they-are-counted"""
    _notes_folder(tmp_path, monkeypatch)
    store, asked = _empty_store("lite", tmp_path, request), []
    find = store.sources_for_identifiers
    monkeypatch.setattr(store, "sources_for_identifiers", lambda names: asked.append(names) or find(names))
    call = _tool(store)
    call(tool, sources=["note-0001"])
    assert asked, "the store was not watched"
    asked.clear()
    answer = call(tool, sources=[f"note-{number:04d}" for number in range(1, MAX_FORGET_SOURCES + 2)])
    assert answer.startswith("RAISED ErasureRequestInvalid"), f"a call over the limit was let in: {answer[:300]}"
    assert len(asked) == 0, f"{len(asked)} lookups ran before the call was refused"


@TOOLS
def test_a_hidden_memory_does_not_change_the_answer_for_a_memo_that_is_not_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str, field: str
) -> None:
    """N2 and N5 for a memory stored under the asked name, whose file name the source policy keeps from the caller:
    the answer is the one given before it was stored.
    red_proofs.toml#assistant-erasure-absent-memo-name-goes-to-the-ordinary-eraser"""
    _notes_folder(tmp_path, monkeypatch)
    name, store = "note-0007.md", _empty_store("lite", tmp_path, request)
    policy = _policy({"memos": "local", name: "local", "hr": "owner"})
    call = _tool(store, policy)
    before = call(tool, sources=[name])
    _store_as(store, name, dim=DIM, file="hr/pay.md", security_policy_digest=policy.digest)
    after = call(tool, sources=[name])
    assert _texts(store, name) == [WALNUT], f"the hidden memory was erased: {after}"
    assert after == before, f"the answer tells that a hidden memory has the name: {after}"


@TOOLS
def test_a_longer_name_that_fits_the_memo_and_another_memory_is_refused_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str, field: str
) -> None:
    """N4 for a memo and a memory of another root, both filed under a folder above the index root: asked for in
    one call by the memo's id and by that file name, and then in two calls.
    red_proofs.toml#assistant-erasure-shared-name-left-to-the-plain-eraser"""
    memo, store = _write_note(_notes_folder(tmp_path, monkeypatch)), _empty_store("lite", tmp_path, request)
    longer, other = "notes/memos/note-0001.md", "/another/root/notes/memos/note-0001.md"
    _store_as(store, str(memo), COLOUR, dim=DIM, file=longer)
    _store_as(store, other, dim=DIM, file=longer)
    call = _tool(store)
    answer = call(tool, sources=["note-0001", longer])
    assert _texts(store, memo, other) == [COLOUR, WALNUT], f"a memory was erased for a name two have: {answer}"
    assert memo.exists() and answer.startswith("RAISED ErasureRequestInvalid"), f"the call was let in: {answer}"

    alone = json.loads(call(tool, sources=["note-0001"]))
    assert (alone[field], _texts(store, memo, other), memo.exists()) == (["note-0001"], [WALNUT], False), alone
    rest = json.loads(call(tool, sources=[longer]))
    assert (rest[field], _texts(store, other)) == ([longer], []), rest


@requires_db
def test_the_command_line_erases_a_memory_stored_under_a_memo_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cli_table: str,
    own_tenant: Callable[[], str],
) -> None:
    """N2 for a memory whose stored address is the bare `note-0001.md`, with no such memo: the tools find nothing,
    and `recall forget` erases it. red_proofs.toml#assistant-erasure-absent-memo-name-goes-to-the-ordinary-eraser"""
    memo = _notes_folder(tmp_path, monkeypatch) / "memos" / "note-0001.md"
    monkeypatch.setenv("RECALL_TRUST_MODE", "development")
    with PgVectorStore(TEST_DSN, 64, table=cli_table, tenant=own_tenant()) as store:
        base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "--tenant", store.tenant]
        _store_as(store, memo.name, dim=64)
        for tool, field in (("recall_forget", "sources_removed"), ("recall_withdraw", "sources_withdrawn")):
            answer = json.loads(_tool(store)(tool, sources=[memo.name]))
            assert _texts(store, memo.name) == [WALNUT], f"{tool} erased a memory for an absent memo: {answer}"
            assert (answer[field], answer["sources_not_found"]) == ([], [str(memo)]), answer
        cli_main([*base, "forget", memo.name, "--yes"])
        assert "forgot 1 chunk(s) from 1 source(s)" in capsys.readouterr().out
        assert _texts(store, memo.name) == [], "the command left the memory stored"


@pytest.mark.parametrize(
    ("allowed", "absolute_rule"),
    [pytest.param(True, False, id="True"), pytest.param(False, False, id="False"),
     pytest.param(True, True, id="absolute")],
)
@pytest.mark.parametrize("tool", ["recall_forget", "recall_withdraw", "recall_forget_memo"])
def test_only_a_caller_who_may_erase_the_stored_memory_is_told_its_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str,
    allowed: bool, absolute_rule: bool,
) -> None:
    """N5 for a file-only memo beside a stored namesake. The memo path shown follows its source policy.
    red_proofs.toml#assistant-erasure-refusal-ignores-the-policy
    red_proofs.toml#assistant-erasure-refusal-asks-the-policy-for-the-memos-path"""
    root = _notes_folder(tmp_path, monkeypatch)
    memos = AssistantMemos(root / "memos", index_root=root)
    assert memos.write(COLOUR, "note", request_id="seed-memo")["memo_id"] == "note-0001"
    memo = memos.folder / "note-0001.md"
    store = _empty_store("lite", tmp_path, request)
    rules = {"memos": "local" if allowed else "owner"}
    if absolute_rule:
        rules[str(memo)] = "local"
    key = "memos/note-0001.md"
    policy, other = _policy(rules), tmp_path / "other-root" / key
    _store_as(store, str(other), dim=DIM, file=key, security_policy_digest=policy.digest)
    before = _memo_refusal_state(store, memo, memos.ledger_path)
    assert [(chunk.source, chunk.text) for chunk in before[2]] == [(str(other), WALNUT)]
    asked = {"memo_id": "note-0001"} if tool == "recall_forget_memo" else {"sources": ["note-0001"]}
    refusal = _tool(store, policy)(tool, **asked)
    assert _memo_refusal_state(store, memo, memos.ledger_path) == before, f"refusal changed data: {refusal}"
    if allowed:
        shown_memo = str(memo) if absolute_rule else key
        assert _names_each(refusal, shown_memo, str(other)), refusal
        if not absolute_rule:
            assert not any(path in refusal for path in _path_spellings(memo)), refusal
    else:
        assert refusal.startswith("RAISED ErasureNotAuthorized"), f"a denied caller was let in: {refusal}"
        protected = _path_spellings(memo) | _path_spellings(other) | {key}
        assert not any(path in refusal for path in protected), refusal


def test_a_withdrawal_of_two_names_is_not_stopped_by_a_forgotten_namesake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """N4 for a memo and for a name with no memo, which a stored memory and a forgotten one were filed under: the
    memo goes, and neither of the two is touched.
    red_proofs.toml#assistant-erasure-absent-memo-name-goes-to-the-ordinary-eraser"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo, store = _write_note(root), _empty_store("lite", tmp_path, request)
    name, theirs, forgotten = "note-0009.md", "/a/root/note-0009.md", "/another/root/note-0009.md"
    _store_as(store, str(memo), COLOUR, dim=DIM, file="memos/note-0001.md")
    _store_as(store, "/another/root/old.md", dim=DIM, file="old.md")
    _store_as(store, forgotten, dim=DIM, file=name, supersedes="old.md")
    forget_memory(store, [forgotten])
    _store_as(store, theirs, dim=DIM, file=name)
    recorded = store.recorded_sources_for_identifiers([forgotten])
    assert (_texts(store, forgotten), recorded) == ([], {forgotten: [forgotten]}), "no record of the forgotten memory"

    answer = _tool(store)("recall_withdraw", sources=["note-0001", name])
    assert not (answer.startswith("RAISED") and not memo.exists()), f"refused after the memo was erased: {answer}"
    assert not answer.startswith("RAISED"), f"a name with no memo was refused: {answer}"
    said = json.loads(answer)
    assert said["sources_withdrawn"] == ["note-0001"], said
    assert said["sources_not_found"] == [str(memo.with_name(name))], said
    assert (_texts(store, memo), memo.exists(), _texts(store, theirs)) == ([], False, [WALNUT]), said
    assert store.recorded_sources_for_identifiers([forgotten]) == recorded, f"the forgotten one was withdrawn: {said}"


@requires_db
def test_beside_a_bare_name_the_memo_goes_by_its_address_and_its_file_by_hand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cli_table: str,
    own_tenant: Callable[[], str],
) -> None:
    """N6 for a memo of the legacy table beside a memory stored under the bare `memos/note-0001.md`: every name
    is refused, `recall forget` erases the memo's row, the memo stays refused while the other memory is stored,
    and once a person deletes the file nothing has reached that memory.
    red_proofs.toml#assistant-erasure-bare-name-passed-over-for-the-full-path"""
    memo, _digest = _memo_on_the_legacy_table(tmp_path, monkeypatch)
    monkeypatch.setenv("RECALL_TRUST_MODE", "development")
    bare, tools = "memos/note-0001.md", ("recall_forget", "recall_withdraw")
    with PgVectorStore(TEST_DSN, 64, table=cli_table, tenant=own_tenant()) as store:
        base = ["--embedder", "hashing", "--dsn", TEST_DSN, "--table", cli_table, "--tenant", store.tenant]
        _store_as(store, str(memo), COLOUR, dim=64, file=bare)
        _store_as(store, bare, dim=64)
        call = _tool(store)
        for tool in tools:
            _refused_by_every_name(call, tool, memo, bare, bare)
        assert (_texts(store, memo, bare), memo.exists()) == ([COLOUR, WALNUT], True), "a refused erasure wrote"

        cli_main([*base, "forget", str(memo), "--yes"])
        assert "forgot 1 chunk(s) from 1 source(s)" in capsys.readouterr().out
        assert (_texts(store, memo), _texts(store, bare), memo.exists()) == ([], [WALNUT], True)
        for tool in tools:
            _refused_by_every_name(call, tool, memo, bare, bare)
        by_id = call("recall_forget_memo", memo_id="note-0001")
        assert _names_each(by_id, memo, bare), f"the id was not refused: {by_id}"
        assert (_texts(store, bare), memo.exists()) == ([WALNUT], True), "a refused erasure wrote something"

        os.unlink(memo)
        for name in ("note-0001", bare, str(memo)):
            for tool in tools:
                answer = call(tool, sources=[name])
                assert not answer.startswith("RAISED"), f"{name} is still refused: {answer}"
                assert _texts(store, bare) == [WALNUT], f"{name} erased the other memory: {answer}"


@TABLES
@TOOLS
@pytest.mark.parametrize("beside", ["a-file-of-the-person", "a-memory-of-another-root"])
def test_a_memory_of_the_memos_file_name_alone_does_not_stop_its_full_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    kind: str, beside: str, tool: str, field: str,
) -> None:
    """N1 for the memo's full path beside a memory filed as `note-0001.md`: the person's own file under the index
    root, for a memo no build has read, and a memory of another root, for a stored memo.
    red_proofs.toml#assistant-erasure-file-of-the-person-stops-the-full-path
    red_proofs.toml#assistant-erasure-file-name-alone-stops-the-full-path"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo, store = _write_note(root), _empty_store(kind, tmp_path, request)
    other, stored = root / "note-0001.md", beside == "a-memory-of-another-root"
    if stored:
        _store_as(store, str(memo), COLOUR, dim=DIM, file="memos/note-0001.md")
        other = Path("/another/root/note-0001.md")
    else:
        other.write_text(WALNUT, encoding="utf-8")
    _store_as(store, str(other), dim=DIM, file="note-0001.md")
    answer = _tool(store)(tool, sources=[str(memo)])
    assert _texts(store, other) == [WALNUT], f"the other memory was erased in the memo's place: {answer}"
    assert not answer.startswith("RAISED"), f"the memo's full path was refused: {answer}"
    assert json.loads(answer)[field] == ([str(memo)] if stored else []), answer
    assert (_texts(store, memo), memo.exists()) == ([], False), f"the memo was not erased: {answer}"


@requires_db
@TOOLS
@pytest.mark.parametrize("link", ["to-the-file", "to-the-folder", "to-the-folder-of-a-linked-memo"])
def test_an_address_that_leads_to_the_memo_through_a_link_is_refused_by_every_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_store: Any, link: str, tool: str, field: str
) -> None:
    """N6 on the legacy table for a memo with no row of its own, beside a row filed as `note-0001.md` whose address
    leads to the memo through a link under the index root: a link to its file, or to its folder, where the memo is
    a file or itself a link to one. Such a row may hold the memo's text, so every name of the memo is refused, its
    full path too, and nothing is written.
    red_proofs.toml#assistant-erasure-address-through-a-link-passed-over
    red_proofs.toml#assistant-erasure-link-to-the-memos-file-passed-over
    red_proofs.toml#assistant-erasure-link-to-the-memos-folder-passed-over"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo, address = _write_note(root), root / "older" / "note-0001.md"
    text = memo.read_bytes()
    try:
        if link == "to-the-file":
            address.parent.mkdir()
            address.symlink_to(memo)
        else:
            address.parent.symlink_to(memo.parent, target_is_directory=True)
        if link == "to-the-folder-of-a-linked-memo":
            memo.rename(root / "colours.md")
            memo.symlink_to(root / "colours.md")
    except OSError:
        if os.name != "nt":
            raise
        pytest.skip("creating a symlink needs a privilege on Windows")
    assert address.read_bytes() == text, "the address does not lead to the memo"
    store = make_store(4)
    _store_as(store, str(address), COLOUR, dim=4, file="note-0001.md")
    call = _tool(store)
    _refused_by_every_name(call, tool, memo, "memos/note-0001.md", str(address))
    by_id = call("recall_forget_memo", memo_id="note-0001")
    assert _names_each(by_id, memo, str(address)), f"the id was not refused: {by_id}"
    assert (_texts(store, address), store.count()) == ([COLOUR], 1), "a refused erasure erased the row"
    assert memo.read_bytes() == address.read_bytes() == text, "a refused erasure changed a file"


@requires_db
@TOOLS
def test_a_copy_of_a_memo_folder_with_a_space_in_its_name_is_refused_by_every_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str, field: str
) -> None:
    """N6 for a build of another root, which files its own `my memos/note-0001.md` percent encoded, beside a memo
    of that path that no build has read. red_proofs.toml#assistant-erasure-percent-encoded-name-is-not-looked-up"""
    memo = _write_note(_notes_folder(tmp_path, monkeypatch, "my memos"), "my memos")
    copy = tmp_path / "copy"
    (copy / "my memos").mkdir(parents=True)
    (copy / "garden.md").write_text("# Garden\n\nThe garden has a pond.\n", encoding="utf-8")
    (copy / "my memos" / memo.name).write_text(f"# Cake\n\n{WALNUT}\n", encoding="utf-8")
    store, address = _indexed("generation", copy, request)
    source = address(copy / "my memos" / memo.name)
    before, filed = _texts(store, source), "my%20memos/note-0001.md"
    assert before != [] and store.sources_for_identifiers([filed]) == {filed: [source]}, "it is filed otherwise"
    _refused_by_every_name(_tool(store), tool, memo, "my memos/note-0001.md", source)
    assert (_texts(store, source), memo.exists()) == (before, True), "a refused erasure wrote something"


@requires_db
@BY_EACH_NAME
@pytest.mark.parametrize("edited", [True, False])
@pytest.mark.parametrize("built", ["folder-alone", "folder-with-a-space"])
def test_a_build_that_files_the_memo_otherwise_loses_its_row_with_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    built: str, edited: bool, tool: str, asked: str,
) -> None:
    """N8 for a generation built from the memo folder alone, which files the memo as `note-0001.md`, and for a
    memo folder with a space in its name, which is filed percent encoded; changed since the build or not.
    red_proofs.toml#assistant-erasure-eraser-asks-by-the-shared-name"""
    folder = "memos" if built == "folder-alone" else "my memos"
    root = _notes_folder(tmp_path, monkeypatch, folder)
    memo, key = _write_note(root, folder), f"{folder}/note-0001.md"
    (root / folder / "tart.md").write_text("# Tart\n\nThe apple tart needs a dish.\n", encoding="utf-8")
    store, address = _indexed("generation", root / folder if built == "folder-alone" else root, request)
    assert store.sources_for_identifiers([key]) == {} and _texts(store, address(memo)) != [], "filed under its path"
    tart = _texts(store, address(memo.with_name("tart.md")))
    if edited:
        memo.write_bytes(memo.read_bytes() + b"\nEdited since the build.\n")
    _erased_by(_tool(store), tool, {"id": "note-0001", "name": key, "path": str(memo)}[asked])
    assert _texts(store, address(memo)) == [], "the memo's row is left while it is reported erased"
    assert not memo.exists(), "the memo's file is left"
    assert _texts(store, address(memo.with_name("tart.md"))) == tart != [], "another memory was erased"


@requires_db
@TOOLS
def test_an_object_store_build_of_the_memo_folder_alone_is_refused_by_every_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str, field: str
) -> None:
    """N6 for `s3://` sources filed as `note-0001.md`, which name no local path, for a memo changed since.
    red_proofs.toml#assistant-erasure-only-one-layout-is-looked-up"""
    memo = _write_note(_notes_folder(tmp_path, monkeypatch))
    generations = request.getfixturevalue("manager")
    promote(generations, {memo.name: memo.read_bytes(), "tart.md": b"# Tart\n\nThe tart needs a dish.\n"}, "corpus-v1")
    memo.write_bytes(memo.read_bytes() + b"\nEdited since the build.\n")
    source = uri(generations, memo.name)
    with served(generations) as store:
        before = _texts(store, source)
        assert before != [] and store.sources_for_identifiers([memo.name]) == {memo.name: [source]}
        _refused_by_every_name(_tool(store), tool, memo, "memos/note-0001.md", source)
        assert (_texts(store, source), memo.exists()) == (before, True), "a refused erasure wrote something"


@requires_db
@pytest.mark.parametrize(
    ("tool", "asked"), [("recall_forget", "id"), ("recall_forget", "name"), ("recall_forget_memo", "id")]
)
def test_a_denied_caller_is_not_told_where_the_memo_is_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str, asked: str
) -> None:
    """N5 and N9 for a memo filed as `note-0001.md` by a build of its folder alone, under a source policy that
    allows its path under the index root and has no rule for the name it is filed under.
    red_proofs.toml#assistant-erasure-denied-address-is-told"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo, policy = _write_note(root), _policy({"memos": "local"})
    (memo.parent / "tart.md").write_text("# Tart\n\nThe apple tart needs a dish.\n", encoding="utf-8")
    store, address = _indexed("generation", memo.parent, request)
    _verified_by(store, policy, address(memo))
    memo.write_bytes(memo.read_bytes() + b"\nEdited since the build.\n")
    before, name = _texts(store, address(memo)), {"id": "note-0001", "name": "memos/note-0001.md"}[asked]
    refusal = _tool(store, policy)(tool, **({"memo_id": name} if tool == "recall_forget_memo" else {"sources": [name]}))
    assert before != [] and (_texts(store, address(memo)), memo.exists()) == (before, True), (
        f"a memo the policy denies was erased: {refusal}"
    )
    assert refusal.startswith("RAISED ErasureNotAuthorized"), f"a denied caller was let in: {refusal}"
    assert address(memo) not in refusal, f"a denied caller is told the stored address: {refusal}"


@requires_db
@TOOLS
@pytest.mark.parametrize("under_policy", [True, False])
def test_a_memo_named_twice_in_one_call_is_erased_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    under_policy: bool, tool: str, field: str,
) -> None:
    """N4 and N10 for the id and the file name of one memo of a generation, with a source policy written on file
    names and without one. red_proofs.toml#assistant-erasure-second-spelling-goes-to-the-ordinary-eraser
    red_proofs.toml#assistant-erasure-one-spelling-is-listed"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo, policy = _write_note(root), _policy({"memos": "local"}) if under_policy else None
    store, address = _indexed("generation", root, request)
    if policy is not None:
        _verified_by(store, policy, address(memo))
    answer = _tool(store, policy)(tool, sources=["note-0001", "note-0001.md"])
    assert not answer.startswith("RAISED"), f"the second name of an erased memo was refused: {answer}"
    said = json.loads(answer)
    assert said[field] == ["note-0001", "note-0001.md"], f"a name of the erased memo is not listed: {said}"
    assert said["sources_not_found"] == [], f"an erased memo is reported as not found: {said}"
    assert (_texts(store, address(memo)), memo.exists()) == ([], False), f"the memo was not erased: {said}"


@KINDS
@pytest.mark.parametrize("tool", ["recall_forget", "recall_withdraw", "recall_forget_memo"])
def test_a_policy_on_file_names_refuses_a_memo_with_no_stored_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, kind: str, tool: str
) -> None:
    """N4, N5 and N9 for the id of a memo with its file only, under a source policy that allows its file name,
    beside a stored memo the caller may erase and names first in the same call.
    red_proofs.toml#assistant-erasure-policy-asked-about-stored-rows-alone"""
    root = _notes_folder(tmp_path, monkeypatch)
    policy, stored = _policy({"memos": "local"}), _write_note(root)
    if kind == "generation":
        store, address = _indexed(kind, root, request)
        _verified_by(store, policy, address(stored))
    else:
        store, address = _empty_store(kind, tmp_path, request), str
        _store_as(store, str(stored), COLOUR, dim=DIM, file=f"memos/{stored.name}",
                  security_policy_digest=policy.digest)
    memo = _write_note(root, text=WALNUT)
    assert (stored.name, memo.name, _texts(store, address(memo))) == ("note-0001.md", "note-0002.md", [])
    journal, call = AssistantMemos(memo.parent, index_root=root).ledger_path, _tool(store, policy)
    before = (_texts(store, address(stored)), stored.read_bytes(), memo.read_bytes(), journal.read_bytes())
    assert before[0] != [], "the first memo is not stored"

    asked = {"memo_id": "note-0002"} if tool == "recall_forget_memo" else {"sources": ["note-0001", "note-0002"]}
    refusal = call(tool, **asked)
    assert stored.exists() and memo.exists(), f"a refused erasure deleted a file: {refusal}"
    after = (_texts(store, address(stored)), stored.read_bytes(), memo.read_bytes(), journal.read_bytes())
    assert after == before, f"a refused erasure wrote something: {refusal}"
    assert refusal.startswith("RAISED ErasureNotAuthorized"), f"a memo with no verified row was let in: {refusal}"
    assert "'note-0002'" in refusal, f"the refusal does not name the memo as the caller did: {refusal}"
    assert str(root) not in refusal and root.as_uri() not in refusal, f"the refusal tells the folder: {refusal}"

    if tool != "recall_forget_memo":  # the first memo was the caller's to erase, so the second one refused the call
        _erased_by(call, tool, "note-0001")
        assert (_texts(store, address(stored)), stored.exists(), memo.exists()) == ([], False, True)


@requires_db
@pytest.mark.parametrize("tool", ["recall_forget", "recall_withdraw", "recall_forget_memo"])
@pytest.mark.parametrize("state", ["no-row", "row-replaced"])
@pytest.mark.parametrize("moment", ["after-the-check", "after-the-last-lookup"])
@pytest.mark.parametrize("kind", ["legacy", "generation"])
def test_a_memory_stored_while_the_memo_is_erased_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    kind: str, moment: str, state: str, tool: str,
) -> None:
    """N11 for another program that stores a memory filed as `memos/note-0001.md` between the check of the name and
    the erasure, or between the erasure's own lookup and its eraser: beside a memo with its file only, or as it
    removes the memo's own row. The generation store gets it by a build of `s3://` sources promoted at that moment.

    The memo's file stays, and the call fails as incomplete, whichever tool asks: no address of the memo is found,
    and the other memory has its name. red_proofs.toml#assistant-erasure-eraser-asks-by-the-shared-name"""
    root, key = _notes_folder(tmp_path, monkeypatch), "memos/note-0001.md"
    arrived: list[str] = []
    if state == "no-row":
        store, address = _indexed(kind, root, request)
        memo = _write_note(root)
    else:
        memo = _write_note(root)
        store, address = _indexed(kind, root, request)
    assert (_texts(store, address(memo)) != []) == (state == "row-replaced"), "the store does not hold the state"
    generations = request.getfixturevalue("manager") if kind == "generation" else None
    other = f"/another/root/{key}" if generations is None else uri(generations, f"sub/{key}")

    def arrive() -> None:
        if arrived:
            return
        arrived.append(moment)
        if state == "row-replaced":
            store.delete_sources([address(memo)])
        if generations is None:
            _store_as(store, other, dim=DIM, file=key)
        else:
            files = {f"sub/{key}": f"# Cake\n\n{WALNUT}\n".encode(), "sub/tart.md": b"# Tart\n\nThe tart needs a dish.\n"}
            promote(generations, files, "corpus-v2")
        assert _texts(store, address(memo)) == [], "the memo still has a row"
        assert store.sources_for_identifiers([key]) == {key: [other]}, "the other memory does not have the memo's name"

    where, names = {
        "after-the-check": (AssistantMemos, ["_erase_memo"]),
        "after-the-last-lookup": (memory_lifecycle, ["forget_memory", "withdraw_memory"]),
    }[moment]

    def after_the_writer(real: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: Any, **kwargs: Any) -> Any:
            arrive()
            return real(*args, **kwargs)

        return run

    for name in names:
        monkeypatch.setattr(where, name, after_the_writer(getattr(where, name)))
    asked = {"memo_id": "note-0001"} if tool == "recall_forget_memo" else {"sources": ["note-0001"]}
    answer = _tool(store)(tool, **asked)
    assert arrived == [moment], f"the other program never came: {answer}"
    assert WALNUT in "".join(_texts(store, other)), f"the other memory was erased in the memo's place: {answer}"
    assert answer.startswith("RAISED") and "incomplete" in answer, f"the call is not reported incomplete: {answer}"
    assert memo.exists(), f"the memo's file was deleted: {answer}"


@requires_db
@TOOLS
def test_an_address_only_a_kept_build_lists_is_not_a_stored_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str, field: str
) -> None:
    """N10 on a generation for a memo with its file and no row, whose address the build's manifest still lists.
    red_proofs.toml#exact-erasure-reports-a-manifest-entry-as-found"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo = _write_note(root)
    store, address = _indexed("generation", root, request)
    source, garden = address(memo), address(root / "garden.md")
    store.delete_sources([source])
    found = store.sources_for_identifiers([source, "memos/note-0001.md"])
    assert (_texts(store, source), found, memo.exists()) == ([], {source: [source]}, True), "not the state meant"
    kept, answer = _texts(store, garden), _tool(store)(tool, sources=["note-0001"])
    assert not answer.startswith("RAISED"), f"the memo was refused: {answer}"
    assert json.loads(answer)[field] == [], f"a memo with no stored row is listed as erased: {answer}"
    assert "No stored row of note-0001 was found" in json.loads(answer)["message"], answer
    assert not memo.exists() and _texts(store, garden) == kept != [], f"the wrong thing was erased: {answer}"


BY_ID = pytest.mark.parametrize("tool", ["recall_forget", "recall_withdraw", "recall_forget_memo"])
FACT = {**DOOR, "object": "quince-lane"}


def _by_id(call: Callable[..., str], tool: str) -> str:
    return call(tool, **({"memo_id": "note-0001"} if tool == "recall_forget_memo" else {"sources": ["note-0001"]}))


def _rows_holding(tenant: str, value: str) -> int:
    """The rows of the tenant's fact ledger, and of the tables of its current facts, that hold `value`."""
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        return sum(
            conn.execute(
                f"SELECT count(*) FROM {table} t WHERE t.tenant_id = %s AND strpos(t::text, %s) > 0", (tenant, value)
            ).fetchone()[0]
            for table in ("recall_fact_ledger_events", "recall_fact_current", "recall_fact_current_events")
        )


def _collect_the_first_build(generations: Any, root: Path) -> None:
    """Promote two builds of other files, then collect the build before them, the only one of its memos."""
    pond = root / "mem" / "pond.md"
    pond.parent.mkdir()
    for number, colour in ((2, "green"), (3, "blue")):
        pond.write_text(f"# Pond\n\nThe pond is {colour}.\n", encoding="utf-8")
        promote_local(generations, root, ["garden.md", "mem/pond.md"], f"local-v{number}")
    later = datetime.now(UTC) + timedelta(days=30)
    assert len(generations.gc(now=later, retention_days=0, retain_previous=0)) == 1, "the first build was not collected"


def _erased_with_no_row(answer: str, tool: str) -> None:
    """`answer` says that the memo's file was deleted, and does not list the memo as erased."""
    assert not answer.startswith("RAISED"), f"the memo was refused: {answer}"
    said = json.loads(answer)
    if tool == "recall_forget_memo":
        assert said["deleted"] == 1, answer
    else:
        field = "sources_removed" if tool == "recall_forget" else "sources_withdrawn"
        assert (said[field], said["sources_not_found"]) == ([], []), f"a memo with no stored row is listed: {answer}"
        assert "No stored row of note-0001 was found" in said["message"], answer


@requires_db
@BY_ID
def test_a_repeat_after_a_failed_fact_step_erases_the_facts_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str
) -> None:
    """N12 on a generation whose rows of the memo went in a call that could not erase its facts.
    red_proofs.toml#exact-erasure-asks-for-the-first-address-alone"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo, generations = _write_note(root), request.getfixturevalue("manager")
    memo.write_bytes(body([FACT]))
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", memo.parent.as_uri())
    store, address = _indexed("generation", root, request)
    value, tenant = str(FACT["object"]), generations.tenant_id
    assert _texts(store, address(memo)) != [] and _rows_holding(tenant, value) > 0, "the memo's fact is not stored"
    erase, calls = memory_lifecycle._erase_facts, []

    def fails_once(*args: Any) -> tuple[int, int]:
        calls.append(args)
        return (-1, -1) if len(calls) == 1 else erase(*args)

    monkeypatch.setattr(memory_lifecycle, "_erase_facts", fails_once)
    first = _by_id(_tool(store), tool)
    assert first.startswith("RAISED") and "incomplete" in first, f"the failed fact step is not reported: {first}"
    assert (_texts(store, address(memo)), memo.exists()) == ([], True), first
    assert _rows_holding(tenant, value) > 0, "nothing was left for the repeat"

    second = _by_id(_tool(store), tool)
    assert _rows_holding(tenant, value) == 0, f"the value is left in the fact ledger: {second}"
    assert not memo.exists(), f"the memo's file is left: {second}"
    _erased_with_no_row(second, tool)


@requires_db
@BY_ID
def test_the_facts_of_a_memo_whose_only_build_was_collected_are_erased(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str
) -> None:
    """N12 for a memo no kept generation holds or lists.
    red_proofs.toml#exact-erasure-forgets-the-recorded-addresses"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo, generations = _write_note(root), request.getfixturevalue("manager")
    memo.write_bytes(body([FACT]))
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", memo.parent.as_uri())
    store, address = _indexed("generation", root, request)
    assert _texts(store, address(memo)) != [], "the memo was not built"
    _collect_the_first_build(generations, root)
    value, tenant = str(FACT["object"]), generations.tenant_id
    assert store.sources_for_identifiers([address(memo), "memos/note-0001.md"]) == {}, "a kept build has the memo"
    assert _rows_holding(tenant, value) > 0, "the collection left nothing to erase"

    answer = _by_id(_tool(store), tool)
    assert _rows_holding(tenant, value) == 0, f"the value is left in the fact ledger: {answer}"
    assert not memo.exists(), f"the memo's file is left: {answer}"
    _erased_with_no_row(answer, tool)


@requires_db
@BY_ID
def test_a_collected_memory_of_the_memos_name_keeps_its_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tool: str
) -> None:
    """N12 for a memo no build has read, whose path under the index root the records hold for one collected memory
    of another root. red_proofs.toml#assistant-erasure-eraser-asks-by-the-shared-name"""
    root, key = _notes_folder(tmp_path, monkeypatch), "memos/note-0001.md"
    elsewhere, generations = tmp_path / "elsewhere", request.getfixturevalue("manager")
    theirs = elsewhere / key
    theirs.parent.mkdir(parents=True)
    theirs.write_bytes(body([FACT]))
    (elsewhere / "garden.md").write_text("# Garden\n\nTheir garden has a pond.\n", encoding="utf-8")
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", theirs.parent.as_uri())
    promote_local(generations, elsewhere, [key, "garden.md"], "elsewhere-v1")
    _collect_the_first_build(generations, root)
    memo, tenant = _write_note(root), generations.tenant_id
    store = served(generations)
    request.addfinalizer(store.close)
    assert memos_recorded_under([store], [key]) == {key: {theirs.as_uri()}}, "the name is not that memory's alone"
    assert store.sources_for_identifiers([key, memo.as_uri(), theirs.as_uri()]) == {}, "a kept build has a memory"
    before = _rows_holding(tenant, str(FACT["object"]))
    assert before > 0, "the other memory's fact is not in the ledger"

    answer = _by_id(_tool(store), tool)
    assert _rows_holding(tenant, str(FACT["object"])) == before, f"the other memory's fact was erased: {answer}"
    assert not memo.exists(), f"the memo's file is left: {answer}"
    _erased_with_no_row(answer, tool)


@requires_db
def test_the_warning_of_a_repeated_forget_gives_no_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """N10 for `recall_forget_memo` of a memo whose rows an earlier forget erased, whose address the kept build still
    lists, when the staged files cannot be cleaned. red_proofs.toml#assistant-erasure-warning-gives-the-path"""
    root = _notes_folder(tmp_path, monkeypatch)
    memo = _write_note(root)
    store, address = _indexed("generation", root, request)
    forget_memory(store, [address(memo)], erase_memo_requests=False)
    assert _texts(store, address(memo)) == [] and store.names_once_recorded([address(memo)]) != {}, "no record is left"
    assert store.sources_for_identifiers([address(memo)]) == {address(memo): [address(memo)]}, "no build lists the memo"
    monkeypatch.setattr("recall.lite.assistant_memos.sweep_staged", lambda _folder: False)
    answer = _by_id(_tool(store), "recall_forget_memo")
    assert not answer.startswith("RAISED") and not memo.exists(), answer
    warning = json.loads(answer)["warning"]
    assert "staged memo cleanup failed" in warning, warning
    assert str(root) not in warning and root.as_uri() not in warning, f"the warning gives an address: {warning}"
    assert warning.startswith("Deleted the memo file. No indexed chunks matched."), warning
