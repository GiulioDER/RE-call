"""The assistant surface on PostgreSQL: memos written now, indexed by the next build of the corpus.

Production indexes nothing at write time (`recall.runtime_route`): a memo reaches a tenant only in a
generation the operator builds and promotes. So on PostgreSQL `recall_remember` writes the memo and
leaves it to that build, and `recall_remember(settle=true)` settles against what the served
generation holds. These tests drive the registered tools against a real promoted generation, whose
rows name each memo by its manifest URI and its file under the corpus root (`metadata.file`).

Invariants and the failure each one catches:
- Q0 a server whose DSN is PostgreSQL and which names RECALL_ASSISTANT_MEMOS starts and registers
  `recall_remember`: the surface refused as lite only.
- Q1 a settled write of a later value names the built memo it replaces (`supersedes`), its receipt
  says `pending`, and once the next generation is promoted the key reads current with the new value
  alone: the write failing on the lite-only refresh, a receipt claiming the memo indexed, or an edge
  the generation does not resolve.
- Q2 `recall_forget_memo` of a memo built from its own file erases its rows and its fact, and deletes the file, so the
  next build leaves it out: the forget naming the memo by a path the generation does not store, and
  refusing as incomplete.
- Q3 `recall_withdraw` given a memo id deletes the file too: the held tool falling back to the plain
  erase on a store that is not lite, which leaves the file for the next build to index again.
- Q4 a settled write keeps its `scope`, and the next generation holds it as the memo's `rule_scope`:
  a scope lost on the route that indexes nothing at write time.

Not covered: two servers writing one folder at once (the folder lane, `AssistantMemos._lane`).

Red proof: in the pull request that added this file.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall.lite.memo_requests import load_ledger
from recall_mcp.assistant import SETTLE_ENV, AssistantMemos
from recall_mcp.settings import Settings
from tests.conftest import requires_db
from tests.test_code_anchor_chunks import manager  # noqa: F401  # `manager` is a fixture
from tests.test_fact_application_lock_cca import _erasure_lock, _held
from tests.test_stated_facts_postgres import listed, promote, served, uri

TEA = {"subject": "user", "predicate": "drink", "object": "tea"}
#: A file outside the memo folder, so the manifest's common directory is the corpus root and the
#: memos keep their folder in `metadata.file` (`recall.generations.manifest_relative_paths`).
OTHER = {"mem/other.md": b"# Other\n\nA plain note about the garden.\n"}


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> tuple[Any, Path]:
    """(the generation manager, the corpus root), with the surface and settle on and the memo
    folder stating facts."""
    generations = request.getfixturevalue("manager")
    root = tmp_path / "root"
    for name, data in OTHER.items():
        # On disk, not only in the first generation: every later build reads the corpus from here.
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    monkeypatch.setenv("RECALL_INDEX_ROOT", str(root))
    monkeypatch.setenv("RECALL_ASSISTANT_MEMOS", str(root / "memos"))
    monkeypatch.setenv(SETTLE_ENV, "1")
    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", f"{uri(generations, 'memos')},memos")
    promote(generations, _corpus_files(root), "corpus-v0")
    return generations, root


def _corpus_files(root: Path) -> dict[str, bytes]:
    """What a build of `root` reads: its markdown files, hidden ones (the journal, the lane) left out."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*.md"))
        if not any(part.startswith(".") for part in path.relative_to(root).parts)
    }


def _tools(store: Any) -> Any:
    """Call a registered tool with `store` as the served store (`tests/test_report_tools_postgres.py`)."""
    from recall_mcp.server import build_server

    tools = {t.name: t for t in build_server()._tool_manager.list_tools()}
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context={
        "store": store, "embedder": None, "calibration": None, "settings": Settings.from_env(dict(os.environ)),
    }))

    def call(name: str, **kwargs: Any) -> str:
        try:
            return str(asyncio.run(tools[name].fn(ctx=ctx, **kwargs)))
        except Exception as exc:  # noqa: BLE001  # the text of a failure is what is asserted on
            return f"RAISED {type(exc).__name__}: {exc}"

    return call


def _remember(call: Any, obj: str, day: str, **kwargs: Any) -> Any:
    answer = call("recall_remember", text=f"The user drink {obj} now.", kind="pref", fact={**TEA, "object": obj},
                  valid_from=day, settle=True, **kwargs)
    return answer if answer.startswith("RAISED") else json.loads(answer)


def promote_local(generations: Any, root: Path, names: list[str], version: str) -> None:
    """A promoted generation of the files `names` under `root`, read from disk by their `file://` URIs."""
    from recall.lineage import IndexManifestV1, ManifestObjectV1
    from recall.manifest import LocalObjectReader
    from tests.test_generations import _Embedder, _pipeline

    entries = []
    for path in (root / name for name in sorted(names)):
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        entries.append(ManifestObjectV1(path.as_uri(), digest, "text/markdown", len(data), digest))
    manifest = IndexManifestV1(generations.tenant_id, version, tuple(entries))
    generation = generations.create(manifest, _pipeline("model-a")).generation_id
    generations.build(generation, LocalObjectReader([root]), _Embedder(1), lambda text: [text])
    generations.validate(generation)
    generations.promote(generation, unsafe_development=True)


def _build_tea(corpus: tuple[Any, Path], *, local: bool = False, request_id: str = "") -> None:
    """pref-0001 (tea) written by the surface and promoted in a generation, of `file://` sources if `local`."""
    generations, root = corpus
    with served(generations) as store:
        first = _remember(_tools(store), "tea", "2026-01-01", request_id=request_id)
    assert not isinstance(first, str), first
    if request_id:  # a write with a request id also answers with its receipt
        first.pop("receipt", None)
    assert first == {"memo_id": "pref-0001", "settle": {"settled": None}}, first
    files = _corpus_files(root)
    if local:
        promote_local(generations, root, list(files), "corpus-v1")
    else:
        promote(generations, files, "corpus-v1")
    with served(generations) as store:
        built = listed(store)
    assert built == [("tea", ("memos/pref-0001.md",))], f"the generation does not name the memo by its file: {built}"


def test_q0_a_postgres_server_serves_the_surface(tmp_path: Path) -> None:
    """Node tests/test_assistant_postgres.py::test_q0_a_postgres_server_serves_the_surface. Needs no database."""
    from recall_mcp.assistant import AssistantSurfaceError
    from recall_mcp.server import build_server
    from recall_mcp.settings import bootstrap_settings

    env = {"RECALL_DSN": "postgresql://recall@127.0.0.1:1/recall", "RECALL_INDEX_ROOT": str(tmp_path),
           "RECALL_ASSISTANT_MEMOS": str(tmp_path / "memos"), SETTLE_ENV: "1"}
    try:
        names: object = {t.name for t in asyncio.run(build_server(bootstrap_settings(env)).list_tools())}
    except AssistantSurfaceError as exc:
        names = f"refused: {exc}"
    assert isinstance(names, set) and "recall_remember" in names, f"the surface is not served on PostgreSQL: {names}"


@requires_db
def test_q1_a_settled_write_supersedes_the_built_memo(corpus: tuple[Any, Path]) -> None:
    """Node tests/test_assistant_postgres.py::test_q1_a_settled_write_supersedes_the_built_memo."""
    _build_tea(corpus)
    generations, root = corpus
    with served(generations) as store:
        second = _remember(_tools(store), "coffee", "2026-02-01", include_receipt=True)
    assert not isinstance(second, str), second
    assert (second["memo_id"], second["settle"]) == ("pref-0002", {"settled": "pref-0001"}), second
    receipt = second["receipt"]
    assert (receipt["index_state"], receipt["retrieval_ready"]) == ("pending", False), receipt
    assert receipt["fact_key"]["state"] == "unchecked", receipt
    memo = (root / "memos" / "pref-0002.md").read_text(encoding="utf-8")
    assert "supersedes: memos/pref-0001.md" in memo, memo
    promote(generations, _corpus_files(root), "corpus-v2")
    with served(generations) as store:
        got = listed(store)
    assert got == [("coffee", ("memos/pref-0002.md",))], f"the settled edge did not retire tea: {got}"


@requires_db
def test_q2_forget_memo_erases_a_built_memo_and_its_file(corpus: tuple[Any, Path]) -> None:
    """Node tests/test_assistant_postgres.py::test_q2_forget_memo_erases_a_built_memo_and_its_file.

    One call by the id leaves no row, no file and no request the memo's write could be replayed by.
    red_proofs.toml#assistant-erasure-local-uri-not-read-as-its-path"""
    _build_tea(corpus, local=True, request_id="write-1")
    generations, root = corpus
    with served(generations) as store:
        answer = _tools(store)("recall_forget_memo", memo_id="pref-0001")
        got, left = listed(store), store.sources_for_identifiers(["memos/pref-0001.md"])
    assert not answer.startswith("RAISED"), answer
    assert json.loads(answer)["deleted"] == 1, answer
    assert (got, left) == ([], {}), f"the forgotten memo's fact or rows are still there: {got}, {left}"
    assert not (root / "memos" / "pref-0001.md").exists(), "the next build would index the forgotten memo again"
    journal = load_ledger(AssistantMemos(root / "memos", index_root=root).ledger_path)["requests"]
    assert journal["write-1"].get("erased") is True, journal


@requires_db
def test_a_forget_memo_that_gives_up_on_the_erasure_lock_says_so_and_deletes_nothing(
    corpus: tuple[Any, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#forget-memo-hides-a-busy-erasure-lock"""
    _build_tea(corpus, local=True)
    generations, root = corpus
    memo = root / "memos" / "pref-0001.md"
    monkeypatch.setattr("recall.fact_pg.ERASURE_LOCK_WAIT_S", 0.3)
    with served(generations) as store:
        call, rows = _tools(store), store.count()
        with _held(_erasure_lock, generations.tenant_id):
            answer = call("recall_forget_memo", memo_id="pref-0001")
        assert answer.startswith("RAISED ToolError: "), f"the client reads no reason: {answer}"
        refusal = json.loads(answer.removeprefix("RAISED ToolError: "))
        assert refusal["error"] == "erasure_lock_busy" and "nothing was deleted" in refusal["message"]
        assert memo.exists() and store.count() == rows
        assert json.loads(call("recall_forget_memo", memo_id="pref-0001"))["deleted"] == 1
    assert not memo.exists()


@requires_db
def test_q3_withdraw_by_memo_id_deletes_the_file(corpus: tuple[Any, Path]) -> None:
    """Node tests/test_assistant_postgres.py::test_q3_withdraw_by_memo_id_deletes_the_file.
    red_proofs.toml#assistant-erasure-local-uri-not-read-as-its-path"""
    _build_tea(corpus, local=True)
    generations, root = corpus
    with served(generations) as store:
        answer = _tools(store)("recall_withdraw", sources=["pref-0001"])
        got = listed(store)
    assert not answer.startswith("RAISED"), answer
    assert got == [], f"the withdrawn memo's fact is still listed: {got}"
    assert not (root / "memos" / "pref-0001.md").exists(), (
        f"the withdrawn memo's file is left for the next build to index again: {answer}"
    )


@requires_db
def test_q4_a_remembered_scope_is_in_the_next_generation(corpus: tuple[Any, Path]) -> None:
    """Node tests/test_assistant_postgres.py::test_q4_a_remembered_scope_is_in_the_next_generation.
    Red proof: `red_proofs.toml#remember-scope-not-passed-to-write`."""
    _build_tea(corpus)
    generations, root = corpus
    with served(generations) as store:
        second = _remember(_tools(store), "coffee", "2026-02-01", scope="At the office only.")
    assert second == {"memo_id": "pref-0002", "settle": {"settled": "pref-0001"}}, second
    generation = promote(generations, _corpus_files(root), "corpus-v2")
    with generations._connect() as conn:
        rows = conn.execute(
            "SELECT metadata->>'file', metadata->>'rule_scope' FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s",
            (generations.tenant_id, generation),
        ).fetchall()
    assert dict(rows) == {
        "mem/other.md": None, "memos/pref-0001.md": None, "memos/pref-0002.md": "At the office only.",
    }, rows
