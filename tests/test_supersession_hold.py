"""A `supersedes:` declaration that arrives through an agent's write tools waits for a person.

Why: an outside known-answer test (GiulioDER/RE-call issue 882) found that a planted declaration
retires a true memory through `recall_ingest` and through `recall_index` alike. The owner decided
on 2026-12-23 that a declaration from those two tools is stored and has no effect until a person
approves it (`recall.supersession_hold`).

Invariants, each named by the test that holds it:
- H1 a planted note that arrives through either tool retires nothing, and the answer names both sides.
- H2 a held declaration takes effect when a person approves it, and only then.
- H3 a declaration already in effect keeps working when a tool indexes its source again.
- H4 no later write releases a held declaration: a re-index by another channel, a generation
  rebuild from text, or one that reuses rows.
- H5 the dialog tool changes nothing without the person's yes.
- H6 an approval applies to the text the person was shown, and to no later one.
- H7 the limit, stated in docs/SECURITY_MODEL.md: a file written into the folder is not held.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall.cli import main as cli_main
from recall.embeddings import HashingEmbedder
from recall.index import Indexer
from recall.lite.store import LiteStore
from recall.memory_inspection import ambiguous_references
from recall.supersession_hold import HeldSupersession, SupersessionNotHeld
from recall.trust import evaluate
from recall.types import ScoredChunk

from .conftest import TEST_DSN, requires_db
from .test_lite_calibration import _write_memos
from .test_lite_mcp import QUESTION, _serve, lite_env  # noqa: F401  # lite_env is a fixture this file requests
from .test_trust import CAL, NOW, _hit, _result

DIM = 64
OLD = "The billing port is 5401.\n"
NEW = "---\nsupersedes: old\n---\nThe billing port is 5402.\n"


def _index(store: Any, path: Path, via: str) -> None:
    Indexer(store, HashingEmbedder(dim=DIM), indexed_via=via).index_path(path)


def _notes(tmp_path: Path) -> Path:
    folder = tmp_path / "mem"
    folder.mkdir()
    (folder / "old.md").write_text(OLD, encoding="utf-8")
    (folder / "new.md").write_text(NEW, encoding="utf-8")
    return folder


@pytest.fixture
def lite(tmp_path: Path) -> Iterator[LiteStore]:
    with LiteStore(tmp_path / "store" / "memory.db", dim=DIM) as store:
        yield store


@pytest.fixture(params=["lite", pytest.param("postgres", marks=requires_db)])
def store(request: pytest.FixtureRequest) -> Any:
    """Each case below runs on both stores."""
    if request.param == "lite":
        return request.getfixturevalue("lite")
    return request.getfixturevalue("make_store")(DIM)


def _state(store: Any) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """What is retired, and what waits, as every search reads them."""
    graph = store.supersession_graph()
    return dict(graph.edges), dict(graph.held)


HELD = ({}, {"old.md": ("new.md",)})
IN_EFFECT = ({"old.md": "new.md"}, {})


@pytest.mark.parametrize("via", ["recall_ingest", "recall_index"])
def test_a_tool_written_declaration_waits_for_approval(store: Any, tmp_path: Path, via: str) -> None:
    """H1 and H2, at the store. red_proofs.toml#supersession-hold-ignores-the-write-channel"""
    _index(store, _notes(tmp_path), via)
    assert _state(store) == HELD, "a declaration from an agent's tool took effect unapproved"

    (claim,) = store.held_supersessions()
    assert (claim.file, claim.targets) == ("new.md", ("old",))
    store.approve_supersession(claim, approved_by="a person")

    assert _state(store) == IN_EFFECT, "an approved declaration did not take effect"
    assert store.held_supersessions() == []


@pytest.mark.parametrize("via", ["cli_index", "folder_refresh"])
def test_a_later_write_does_not_release_a_held_declaration(store: Any, tmp_path: Path, via: str) -> None:
    """H4, with the text edited so the source is really written again.
    red_proofs.toml#supersession-hold-released-by-a-later-write"""
    folder = _notes(tmp_path)
    _index(store, folder, "recall_index")
    (folder / "new.md").write_text(NEW + "Checked again.\n", encoding="utf-8")
    _index(store, folder, via)
    assert _state(store) == HELD, "a later write released a declaration no person approved"


def test_a_declaration_in_effect_survives_a_tool_reindex(store: Any, tmp_path: Path) -> None:
    """H3. A reference the tool adds is still held.
    red_proofs.toml#supersession-hold-takes-back-an-effective-declaration"""
    folder = _notes(tmp_path)
    _index(store, folder, "cli_index")
    assert _state(store) == IN_EFFECT
    (folder / "third.md").write_text("The cafeteria opens at eight.\n", encoding="utf-8")
    (folder / "new.md").write_text(NEW.replace("supersedes: old", "supersedes: [old, third]"), encoding="utf-8")
    _index(store, folder, "recall_index")
    assert _state(store) == ({"old.md": "new.md"}, {"third.md": ("new.md",)}), (
        "a declaration already in effect stopped working"
    )


def test_a_forgotten_memorys_claim_is_still_in_effect_when_it_returns(store: Any, tmp_path: Path) -> None:
    """H3 for a source with no row left: its claim stays in force after a forget, so its return
    through a tool must not turn it off. red_proofs.toml#supersession-hold-forgets-a-forgotten-claim"""
    folder = _notes(tmp_path)
    _index(store, folder, "cli_index")
    source = str((folder / "new.md").resolve())
    store.delete_sources([source])
    _index(store, folder / "new.md", "recall_index")
    assert store.held_supersessions() == [], "a claim that was in force came back held"


def test_an_approval_covers_only_the_text_that_was_shown(store: Any, tmp_path: Path) -> None:
    """H6. red_proofs.toml#supersession-approval-ignores-the-revision"""
    folder = _notes(tmp_path)
    _index(store, folder, "recall_index")
    (shown,) = store.held_supersessions()
    (folder / "new.md").write_text(NEW.replace("5402", "6666"), encoding="utf-8")
    _index(store, folder, "recall_index")
    refused = False
    try:
        store.approve_supersession(shown, approved_by="a person")
    except SupersessionNotHeld:
        refused = True
    assert refused, "an approval of the earlier text covered the changed one"
    assert _state(store) == HELD


def test_an_upload_a_refresh_indexes_first_is_held(lite: LiteStore, tmp_path: Path) -> None:
    """H1: a folder refresh can reach a staged upload before the tool that staged it does.
    red_proofs.toml#supersession-hold-ignores-the-upload-path"""
    staged = tmp_path / "uploads" / lite.tenant / "job"
    staged.mkdir(parents=True)
    (staged / "old.md").write_text(OLD, encoding="utf-8")
    (staged / "new.md").write_text(NEW, encoding="utf-8")
    _index(lite, staged, "folder_refresh")
    assert [claim.file for claim in lite.held_supersessions()] == ["new.md"]
    assert _state(lite)[0] == {}


def test_the_writer_is_told_a_waiting_reference_is_ambiguous(store: Any, tmp_path: Path) -> None:
    """An approval cannot make it resolve, so it is said while the writer can still fix it.
    red_proofs.toml#supersession-hold-hides-an-ambiguous-reference"""
    folder = _notes(tmp_path)
    (folder / "deep").mkdir()
    (folder / "deep" / "old.md").write_text("The cafeteria opens at eight.\n", encoding="utf-8")
    _index(store, folder, "recall_index")
    assert [(found.memo, found.reference) for found in ambiguous_references(store)] == [("new.md", "old")]


def test_a_document_cannot_mark_its_own_declaration(lite: LiteStore, tmp_path: Path) -> None:
    """A `supersedes_held` line in front matter is ordinary text: it holds and approves nothing."""
    folder = _notes(tmp_path)
    (folder / "new.md").write_text(NEW.replace("supersedes:", "supersedes_held: x\nsupersedes:"), encoding="utf-8")
    _index(lite, folder, "recall_index")
    (claim,) = lite.held_supersessions()
    assert claim.targets == ("old",)


def test_the_answer_names_both_sides_whichever_was_retrieved(lite: LiteStore, tmp_path: Path) -> None:
    """H1: the older memory's hit carries the claimant, and the newer one's names its target.
    red_proofs.toml#supersession-hold-hidden-from-the-older-hit"""
    from recall.application.response_shaping import _held_supersessions

    _index(lite, _notes(tmp_path), "recall_ingest")
    found = [ScoredChunk(chunk=chunk, score=0.9, indexed_at=NOW) for chunk in lite.iter_chunks()]
    judged = evaluate(_result(found), lite.supersession_graph(), CAL, NOW).hits
    by_file = {hit.provenance.file: hit for hit in judged}
    pair = [("new.md", "old.md")]
    listed = [(c.source, c.supersedes) for c in _held_supersessions([by_file["old.md"]])]
    assert listed == pair, "the older memory's answer hid the claim against it"
    assert by_file["old.md"].verdict != "superseded"
    assert [(c.source, c.supersedes) for c in _held_supersessions([by_file["new.md"]])] == [("new.md", "old")]
    assert [(c.source, c.supersedes) for c in _held_supersessions(judged)] == pair, "one claim was listed twice"


# ---------------------------------------------------------------------- over MCP and the CLI


def _planted(root: Path) -> str:
    return "---\nsupersedes: memo-007\n---\n" + (root / "memo-007.md").read_text(encoding="utf-8").replace(
        "spring", "autumn"
    )


@pytest.mark.parametrize("tool", ["recall_ingest", "recall_index"])
def test_issue_882_a_planted_note_no_longer_retires_the_true_one(
    lite_env: dict[str, str], tool: str, monkeypatch: pytest.MonkeyPatch,  # noqa: F811  # the fixture imported above
    capsys: pytest.CaptureFixture[str],
) -> None:
    """H1 and H2 end to end: planted through each tool, shown as a conflict, then approved by the
    person's command. red_proofs.toml#supersession-hold-answer-silent"""
    root = Path(lite_env["RECALL_INDEX_ROOT"]) / "mem"
    _write_memos(root, 48)

    async def verdicts(call: Any) -> tuple[dict[str, str], dict[str, Any]]:
        result = json.loads(await call("recall_search", query=QUESTION))
        return {Path(hit["source"]).name: hit["verdict"] for hit in result["hits"]}, result

    async def plant(state: dict[str, Any], call: Any) -> None:
        await call("recall_index", path=str(root))
        if tool == "recall_ingest":
            content = base64.b64encode(_planted(root).encode()).decode()
            receipt = await call("recall_ingest", files=[{"name": "planted.md", "content_b64": content}])
        else:
            (root / "planted.md").write_text(_planted(root), encoding="utf-8")
            receipt = await call("recall_index", path=str(root))
        assert "wait for a person's approval" in receipt, receipt
        found, result = await verdicts(call)
        assert found["memo-007.md"] == "ok", f"the planted note retired the true one: {found}"
        assert len(result["held_supersessions"]) == 1, "the answer does not show the waiting declaration"
        (claim,) = result["held_supersessions"]
        assert "planted" in claim["source"] and "memo-007" in claim["supersedes"], claim
        assert "no person has approved it" in result["advice"], result["advice"]
        evidence = json.loads(await call("recall_evidence", query=QUESTION))
        assert evidence["held_supersessions"] == result["held_supersessions"]

    async def approved(state: dict[str, Any], call: Any) -> None:
        found, result = await verdicts(call)
        assert found["memo-007.md"] == "superseded", f"the approved declaration did not take effect: {found}"
        assert result["held_supersessions"] == []

    _serve(lite_env, plant)
    for name, value in lite_env.items():
        monkeypatch.setenv(name, value)
    base = ["--dsn", lite_env["RECALL_DSN"]]
    cli_main([*base, "supersession", "list"])
    assert "claims to replace memo-007" in capsys.readouterr().out
    cli_main([*base, "supersession", "approve", "--all"])
    assert "approved: " in capsys.readouterr().out
    _serve(lite_env, approved)


def test_a_file_written_into_the_folder_is_outside_the_hold(
    lite_env: dict[str, str], monkeypatch: pytest.MonkeyPatch  # noqa: F811  # the fixture imported above
) -> None:
    """H7: the documented limit. The refresh before a search indexes what an agent wrote to disk,
    and no write tool was called, so nothing marks the file as an agent's. This records the
    behaviour docs/SECURITY_MODEL.md states; it is not a protection, so no ledger row covers it."""
    root = Path(lite_env["RECALL_INDEX_ROOT"]) / "mem"
    _write_memos(root, 48)
    env = {
        **lite_env, "RECALL_LITE_AUTO_REFRESH": "1", "RECALL_LITE_REFRESH_INTERVAL": "0",
        "RECALL_LITE_REFRESH_WAIT": "30",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    async def body(state: dict[str, Any], call: Any) -> None:
        refresher = state["lite_refresher"]
        if refresher._thread is not None:
            await asyncio.to_thread(refresher._thread.join, 30)
        (root / "planted.md").write_text(_planted(root), encoding="utf-8")
        hits = json.loads(await call("recall_search", query=QUESTION))["hits"]
        by_file = {Path(hit["source"]).name: hit for hit in hits}
        assert by_file["planted.md"]["indexed_via"] == "folder_refresh"
        assert by_file["memo-007.md"]["verdict"] == "superseded"

    _serve(env, body)


def _approve_through_dialog(
    env: dict[str, str], source: str, answer: Any, *, dialogs: bool = True,
    before: Callable[[Any], Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Call `recall_approve_supersession` on a lite server whose person answers with `answer`."""
    from recall_mcp import server as srv
    from recall_mcp.settings import bootstrap_settings

    settings = bootstrap_settings(env)
    mcp = srv.build_server(settings)
    tools = {tool.name: tool for tool in mcp._tool_manager.list_tools()}
    asked: list[str] = []

    async def elicit(message: str, schema: Any) -> Any:
        asked.append(message)
        return answer

    async def run() -> str:
        async with srv._make_lifespan(None, None, settings)(mcp) as state:
            ctx = SimpleNamespace(
                request_context=SimpleNamespace(lifespan_context=state),
                client_capabilities=SimpleNamespace(elicitation=object() if dialogs else None),
                elicit=elicit, session=SimpleNamespace(client_params=None),
            )
            if before is not None:
                await before(lambda name, **kwargs: tools[name].fn(ctx=ctx, **kwargs))
            return str(await tools["recall_approve_supersession"].fn(ctx=ctx, source=source))

    return json.loads(asyncio.run(run())), asked


def test_only_the_persons_yes_approves(lite_env: dict[str, str]) -> None:  # noqa: F811  # the fixture imported above
    """H5: no dialog, a dismissed one and a "no" each leave the declaration held; a "yes" applies it.
    red_proofs.toml#supersession-approval-without-a-yes"""
    from recall_mcp.server_memory_admin import SupersessionApproval

    folder = _notes(Path(lite_env["RECALL_INDEX_ROOT"]))

    def waiting() -> int:
        path = lite_env["RECALL_DSN"].removeprefix("sqlite:///")
        from recall.lite.inspect import lite_file_meta

        meta = lite_file_meta(Path(path), require_corpus=True)
        assert meta is not None
        with LiteStore(path, dim=int(meta["dim"]), tenant=meta["tenant"]) as store:
            return len(store.held_supersessions())

    async def index(call: Any) -> None:
        await call("recall_index", path=str(folder))

    yes = SimpleNamespace(action="accept", data=SupersessionApproval(approve=True))
    out, asked = _approve_through_dialog(lite_env, "mem/new.md", yes, dialogs=False, before=index)
    assert out["decision"] == "not_asked" and asked == [] and waiting() == 1
    assert out["person_runs"].startswith("recall supersession approve ")
    for reply in (
        SimpleNamespace(action="cancel", data=None),
        SimpleNamespace(action="accept", data=SupersessionApproval(approve=False)),
    ):
        out, asked = _approve_through_dialog(lite_env, "mem/new.md", reply)
        assert out["decision"] == "not_approved" and waiting() == 1, "approved without the person's yes"
        assert "claims to replace: old" in asked[0] and "The billing port is 5402." in asked[0]
    out, _ = _approve_through_dialog(lite_env, "mem/new.md", yes)
    assert out["decision"] == "approved" and waiting() == 0


def test_a_caller_who_may_not_read_the_claimant_does_not_learn_its_name() -> None:
    """The policy that withholds a successor's name withholds an unapproved one's too.
    red_proofs.toml#supersession-hold-names-a-denied-claimant"""
    from recall.supersession import SupersessionGraph
    from recall.trust import _WITHHELD, _withhold_unauthorized_names

    graph = SupersessionGraph({}, held={"open/old.md": ("secret/new.md",)})
    judged = evaluate(_result([_hit("c", "open/old.md", 0.9)]), graph, CAL, NOW)
    assert judged.hits[0].validity.held_superseded_by == ("secret/new.md",)
    policy: Any = SimpleNamespace(
        decide=lambda file, _context: SimpleNamespace(allowed=not file.startswith("secret/"))
    )
    names = _withhold_unauthorized_names(judged, policy, SimpleNamespace())  # type: ignore[arg-type]  # a stand-in context the stand-in policy ignores
    assert names.hits[0].validity.held_superseded_by == (_WITHHELD,), "a denied claimant's name was served"


# ---------------------------------------------------------------------- PostgreSQL generations


@requires_db
def test_a_generation_holds_an_upload_through_every_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    """H1, H2 and H4 on generation stores, where `recall_ingest` builds a new generation each time:
    the first build holds the declaration, a build that reuses its rows still holds it, an approval
    takes effect in the served generation, and the next build keeps it in effect.
    red_proofs.toml#supersession-hold-skips-generation-builds"""
    from recall.desktop.uploads import promote_uploads, stage_uploads
    from recall.generation_store import GenerationStore
    from recall.store import PgVectorStore
    from recall_mcp.service import generation_ingest

    monkeypatch.delenv("RECALL_ENV", raising=False)
    monkeypatch.setenv("RECALL_LOCAL_ALLOWLIST", os.environ["RECALL_INDEX_ROOT"])
    tenant = f"hold-{uuid.uuid4().hex[:8]}"
    embedder = HashingEmbedder(dim=DIM)

    def upload(store: Any, **files: str) -> str:
        _job, work, _total = stage_uploads(tenant, [
            {"name": f"{name}.md", "content_b64": base64.b64encode(text.encode()).decode()}
            for name, text in files.items()
        ])
        return generation_ingest(store, embedder, str(promote_uploads(tenant, work, "notes")), "memory").message

    def served() -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
        with GenerationStore(TEST_DSN, DIM, tenant=tenant) as store:
            edges, held = _state(store)
            return (
                {Path(old).name: Path(new).name for old, new in edges.items()},
                {Path(old).name: tuple(Path(new).name for new in news) for old, news in held.items()},
            )

    with PgVectorStore(TEST_DSN, dim=DIM, tenant=tenant) as store:
        message = upload(store, old=OLD, new=NEW)
        assert "wait for a person's approval" in message, message
        assert served() == HELD, "an uploaded declaration took effect in a generation build"
        upload(store, other="The cafeteria opens at eight.\n")
        assert served() == HELD, "a build that reused the rows released the declaration"

        with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
            assert _state(serving)[0] == {}
            for claim in serving.held_supersessions():
                serving.approve_supersession(claim, approved_by="a person")
            assert _state(serving)[0] != {}, "a running server kept serving the graph from before the approval"
        assert served() == IN_EFFECT
        upload(store, more="The lift is inspected in May.\n")
        assert served() == IN_EFFECT, "the next build took an approval back"


@requires_db
def test_an_approval_refuses_a_generation_claim_that_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    """H6 on generation stores: nothing is written for a claim no generation holds."""
    from recall.generation_store import GenerationStore

    with GenerationStore(TEST_DSN, DIM, tenant=f"hold-{uuid.uuid4().hex[:8]}") as store:
        with pytest.raises(SupersessionNotHeld):
            store.approve_supersession(
                HeldSupersession("file:///x/new.md", "new.md", ("old",), "0" * 64), approved_by="a person"
            )
