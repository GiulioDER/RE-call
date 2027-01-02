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

import ast
import asyncio
import base64
import json
import os
import socket
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from functools import partial
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from recall import store_sources
from recall.application import retrieval
from recall.backends import write_session
from recall.cli import main as cli_main
from recall.embeddings import HashingEmbedder
from recall.index import Indexer
from recall.index_lock import ENV_ALLOW_CONCURRENT, ConcurrentIndex, single_writer
from recall.lite import LiteWriterBusy
from recall.lite.store import LiteStore
from recall.memory_inspection import ambiguous_references
from recall.security_policy import SOURCE_POLICY_ENV
from recall.store import PgVectorStore
from recall.supersession_hold import HeldSupersession, SupersessionNotHeld, held_note, hold_unapproved, standing_of
from recall.trust import evaluate
from recall.types import ScoredChunk
from recall_agent import RecallAgentMemory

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


def test_standing_keeps_distinct_raw_references_in_chunk_order() -> None:
    """See `red_proofs.toml#supersession-standing-repeats-declared-references`."""
    source = "file:///notes/new.md"
    first = {"ord": 0, "supersedes": ["old", "archive"], "supersedes_held": ["waiting", "old"]}
    second = {"ord": 1, "supersedes": ["old", "./Old.MD"], "supersedes_held": ["waiting", "./Waiting.MD"]}
    third = {**first, "ord": 2}

    standing = standing_of([(source, first), (source, second), (source, third)])[source]

    assert standing.effective == ("old", "archive", "./Old.MD")
    assert standing.held == ("waiting", "old", "./Waiting.MD")

    metadata = {"supersedes": ["./Old.MD", "./Waiting.MD"]}
    hold_unapproved(metadata, standing, hold_new=False)
    assert metadata == {"supersedes": "./Old.MD", "supersedes_held": "./Waiting.MD"}


def test_one_module_holds_the_statement_that_advances_the_revision() -> None:
    """An approval and an ordinary write advance the tenant's revision with the same statement.

    A second copy lets one path change without the other, and the two feed one graph freshness key.
    red_proofs.toml#supersession-revision-statement-has-two-copies
    """
    root = Path(__file__).resolve().parents[1]
    statement = "INSERT INTO recall_supersession_revisions"
    copies = {
        path.relative_to(root).as_posix(): count
        for package in ("recall", "recall_mcp", "recall_agent")
        for path in (root / package).rglob("*.py")
        if (count := path.read_text(encoding="utf-8").count(statement))
    }
    assert copies == {"recall/supersession_hold.py": 1}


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


@pytest.mark.parametrize("restricted", [False, True], ids=["no-policy", "source-policy"])
def test_a_declaration_the_in_process_agent_indexes_waits_for_approval(
    store: Any, tmp_path: Path, restricted: bool,
) -> None:
    """H1, through `RecallAgentMemory`, whose `recall_index` tool runs inside the host application.
    red_proofs.toml#supersession-hold-misses-the-in-process-agent"""
    folder = _notes(tmp_path)
    env = {"RECALL_INDEX_ROOT": str(folder)}
    if restricted:
        rules = [
            {"prefix": name, "principals": [], "purposes": ["indexing"], "redactions": []}
            for name in ("old.md", "new.md")
        ]
        policy = tmp_path / "policy.json"
        policy.write_text(json.dumps({"default_deny": True, "rules": rules}), encoding="utf-8")
        env[SOURCE_POLICY_ENV] = str(policy)
    memory = RecallAgentMemory(store=store, embedder=HashingEmbedder(dim=DIM), env=env)

    receipt = asyncio.run(memory._recall_index({"path": str(folder)}))

    assert not receipt.get("isError"), receipt
    assert _state(store) == HELD, "a declaration the in-process agent indexed took effect unapproved"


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


def test_the_receipt_counts_a_source_held_at_two_revisions_once() -> None:
    """red_proofs.toml#supersession-hold-note-counts-revisions"""
    active = HeldSupersession("file:///notes/new.md", "new.md", ("old",), "a" * 64)
    ready = HeldSupersession("file:///notes/new.md", "new.md", ("old",), "b" * 64)
    other = HeldSupersession("file:///notes/later.md", "later.md", ("prior",), "c" * 64)

    assert held_note([active, ready]).startswith(" 1 source(s) declare")
    assert held_note([active, ready, other]).startswith(" 2 source(s) declare")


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


@pytest.fixture
def cli_held_claim(monkeypatch: pytest.MonkeyPatch) -> tuple[HeldSupersession, Mock]:
    from recall.cli_commands import supersession_cmd

    claim = HeldSupersession("file:///notes/new.md", "new.md", ("old",), "0123456789abcdef" * 4)
    approve = Mock(return_value=None)
    store = SimpleNamespace(held_supersessions=lambda: [claim], approve_supersession=approve)
    monkeypatch.setattr("recall.cli._DOTENV_ERROR", None)
    monkeypatch.setattr(supersession_cmd, "_open_store", lambda _args: nullcontext(store))
    return claim, approve


def test_cli_list_displays_the_full_held_revision(
    cli_held_claim: tuple[HeldSupersession, Mock], capsys: pytest.CaptureFixture[str],
) -> None:
    """H6 at the CLI. The listing gives the reviewer the full identity of each claim.
    red_proofs.toml#supersession-cli-list-omits-the-revision"""
    claim, _ = cli_held_claim
    cli_main(["--dsn", "postgresql://localhost/unused", "supersession", "list"])
    assert any(
        f"source={claim.source!r}" in line and f"revision={claim.revision}" in line.split()
        for line in capsys.readouterr().out.splitlines()
    )


@pytest.mark.parametrize("selection", [pytest.param("new.md", id="source"), pytest.param("--all", id="all")])
def test_cli_approval_requires_review_in_a_noninteractive_session(
    cli_held_claim: tuple[HeldSupersession, Mock], monkeypatch: pytest.MonkeyPatch, selection: str,
) -> None:
    """H6 at the CLI. Unreviewed approval does not reach the store.
    red_proofs.toml#supersession-cli-approves-without-review"""
    _, approve = cli_held_claim
    monkeypatch.setattr("sys.stdin", StringIO())
    refusal = None
    try:
        cli_main(["--dsn", "postgresql://localhost/unused", "supersession", "approve", selection])
    except SystemExit as exc:
        refusal = str(exc)
    assert not approve.called, "an approval without a reviewed revision reached storage"
    assert refusal is not None


def test_cli_refuses_a_truncated_revision(cli_held_claim: tuple[HeldSupersession, Mock]) -> None:
    """H6 at the CLI. A partial revision cannot identify a reviewed declaration.
    red_proofs.toml#supersession-cli-accepts-a-revision-prefix"""
    claim, approve = cli_held_claim
    assert claim.revision
    refusal = None
    try:
        cli_main([
            "--dsn", "postgresql://localhost/unused", "supersession", "approve", claim.source,
            "--revision", claim.revision[:12],
        ])
    except SystemExit as exc:
        refusal = str(exc)
    assert refusal is not None, "a truncated revision was accepted"
    assert "that revision does not wait" in refusal
    approve.assert_not_called()


def test_cli_can_approve_the_batch_shown_in_the_terminal(
    cli_held_claim: tuple[HeldSupersession, Mock], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """H6 at the CLI. Interactive approval still works after the claims are shown.
    red_proofs.toml#supersession-cli-terminal-omits-the-revision"""
    claim, approve = cli_held_claim

    def confirm(_prompt: str) -> str:
        assert f"revision={claim.revision}" in capsys.readouterr().out
        approve.assert_not_called()
        return "yes"

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", confirm)
    monkeypatch.setattr("getpass.getuser", lambda: "reviewer")
    cli_main(["--dsn", "postgresql://localhost/unused", "supersession", "approve", "--all"])
    approve.assert_called_once_with(claim, approved_by="reviewer")


@contextmanager
def _index_run(store: Any) -> Iterator[None]:
    """Hold the lock an index run of `store`'s corpus holds, on a connection of its own."""
    if isinstance(store, LiteStore):
        with write_session(store, "index"):
            yield
        return
    with PgVectorStore(TEST_DSN, dim=DIM, table=store._table, tenant=store.tenant) as indexing:
        with single_writer(indexing) as taken:
            assert taken
            yield


@pytest.fixture
def refuse_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """An approval that finds either store's lock taken tries once instead of waiting it out."""
    monkeypatch.delenv(ENV_ALLOW_CONCURRENT, raising=False)
    monkeypatch.setenv("RECALL_LITE_WRITE_WAIT", "0")
    monkeypatch.setattr(store_sources, "single_writer", partial(single_writer, wait_seconds=0.0))


@requires_db
def test_cli_approval_during_an_index_run_is_refused_and_can_be_retried(
    make_store: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    refuse_at_once: None,
) -> None:
    """See `red_proofs.toml#supersession-cli-leaks-a-concurrent-index`."""
    for name in ("RECALL_SERVING_DSN", "RECALL_ENV", "RECALL_INDEX_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("recall.cli._DOTENV_ERROR", None)
    store = make_store(DIM)
    _index(store, _notes(tmp_path), "recall_index")
    (claim,) = store.held_supersessions()
    command = [
        "--dsn", TEST_DSN, "--table", store._table, "--tenant", store.tenant,
        "supersession", "approve", claim.source, "--revision", claim.revision,
    ]
    outcome: BaseException | None = None
    with _index_run(store):
        try:
            cli_main(command)
        except (SystemExit, ConcurrentIndex) as exc:
            outcome = exc
    assert isinstance(outcome, SystemExit), f"the busy corpus left the command as {outcome!r}"
    message = str(outcome)
    assert message.startswith("supersession: ") and "was not approved" in message, message
    assert "Retry once that run ends" in message, message
    assert ENV_ALLOW_CONCURRENT not in message, "the refusal told the operator to bypass the lock"
    assert _state(store) == HELD
    assert "approved: " not in capsys.readouterr().out

    cli_main(command)
    assert "approved: " in capsys.readouterr().out
    assert _state(store) == IN_EFFECT


def test_cli_batch_stopped_by_an_index_run_keeps_its_earlier_approvals(
    cli_held_claim: tuple[HeldSupersession, Mock], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """See `red_proofs.toml#supersession-cli-leaks-a-concurrent-index`."""
    from recall.cli_commands import supersession_cmd

    first, approve = cli_held_claim
    second = HeldSupersession("file:///notes/later.md", "later.md", ("prior",), "f" * 64)
    approve.side_effect = [None, ConcurrentIndex("another process is already indexing chunks/default.")]
    store = SimpleNamespace(held_supersessions=lambda: [first, second], approve_supersession=approve)
    monkeypatch.setattr(supersession_cmd, "_open_store", lambda _args: nullcontext(store))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    monkeypatch.setattr("getpass.getuser", lambda: "reviewer")
    outcome: BaseException | None = None
    try:
        cli_main(["--dsn", "postgresql://localhost/unused", "supersession", "approve", "--all"])
    except (SystemExit, ConcurrentIndex) as exc:
        outcome = exc
    assert isinstance(outcome, SystemExit), f"the busy corpus left the command as {outcome!r}"
    message = str(outcome)
    assert f"{second.source} was not approved" in message, message
    assert first.source not in message and "Any approval printed above stands" in message, message
    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("approved: ")]
    assert len(printed) == 1 and first.file in printed[0], printed


def test_mcp_approval_during_an_index_run_is_refused_and_can_be_retried(
    store: Any, tmp_path: Path, refuse_at_once: None,
) -> None:
    """See `red_proofs.toml#supersession-mcp-leaks-a-busy-writer`,
    `red_proofs.toml#supersession-mcp-names-the-busy-writer` and
    `red_proofs.toml#supersession-mcp-promises-a-waiting-declaration`."""
    from mcp.server.mcpserver.exceptions import ToolError

    from recall_mcp.server import build_server
    from recall_mcp.server_memory_admin import SupersessionApproval
    from recall_mcp.settings import Settings

    _index(store, _notes(tmp_path), "recall_index")
    (claim,) = store.held_supersessions()
    settings = Settings.from_env({"RECALL_TRANSPORT": "stdio"})
    state = {"embedder": None, "store": store, "stores": None, "settings": settings}

    async def yes(_message: str, _schema: Any) -> Any:
        return SimpleNamespace(action="accept", data=SupersessionApproval(approve=True))

    ctx: Any = SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context=state),
        client_capabilities=SimpleNamespace(elicitation=object()),
        elicit=yes, session=SimpleNamespace(client_params=None),
    )
    tools = {tool.name: tool for tool in build_server(settings)._tool_manager.list_tools()}

    def approve() -> str:
        return str(asyncio.run(tools["recall_approve_supersession"].fn(ctx=ctx, source=claim.source)))

    outcome: Exception | None = None
    with _index_run(store):
        try:
            approve()
        except (ToolError, ConcurrentIndex, LiteWriterBusy) as exc:
            outcome = exc
    assert isinstance(outcome, ToolError), f"the busy store left the tool as {outcome!r}"
    refusal = json.loads(str(outcome))
    assert refusal["error"] == "approval_busy"
    assert "still waits" not in refusal["message"]
    assert "this call approved nothing" in refusal["message"]
    for identity in (socket.gethostname(), str(os.getpid()), "pid "):
        assert identity not in str(outcome), "the refusal told the client who holds the lock"
    assert _state(store) == HELD

    assert json.loads(approve())["decision"] == "approved"
    assert _state(store) == IN_EFFECT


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
    (claim_line,) = (
        line for line in capsys.readouterr().out.splitlines() if "claims to replace memo-007" in line
    )
    source, revision = claim_line.split("  source=", 1)[1].rsplit("  revision=", 1)
    cli_main([*base, "supersession", "approve", ast.literal_eval(source), "--revision", revision])
    assert "approved: " in capsys.readouterr().out
    _serve(lite_env, approved)


@pytest.mark.parametrize("tool", ["recall_search", "recall_evidence"])
def test_an_answer_works_out_its_waiting_claims_once(
    lite_env: dict[str, str], tool: str, monkeypatch: pytest.MonkeyPatch,  # noqa: F811  # the fixture imported above
) -> None:
    """The advice and the listed claims come from one computation.
    red_proofs.toml#supersession-hold-computed-twice-by-search,
    red_proofs.toml#supersession-hold-computed-twice-by-evidence"""
    root = Path(lite_env["RECALL_INDEX_ROOT"]) / "mem"
    _write_memos(root, 48)
    (root / "planted.md").write_text(_planted(root), encoding="utf-8")
    counted = Mock(wraps=retrieval._held_supersessions)
    monkeypatch.setattr(retrieval, "_held_supersessions", counted)

    async def ask(state: dict[str, Any], call: Any) -> dict[str, Any]:
        await call("recall_index", path=str(root))
        counted.reset_mock()
        return json.loads(await call(tool, query=QUESTION))

    result = _serve(lite_env, ask)
    (claim,) = result["held_supersessions"]
    assert "planted" in claim["source"] and "memo-007" in claim["supersedes"], claim
    assert "no person has approved it" in result["advice"], result["advice"]
    assert counted.call_count == 1, f"one request worked out its waiting claims {counted.call_count} times"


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
    assert out["person_runs"] == "recall supersession list"
    for reply in (
        SimpleNamespace(action="cancel", data=None),
        SimpleNamespace(action="accept", data=SupersessionApproval(approve=False)),
    ):
        out, asked = _approve_through_dialog(lite_env, "mem/new.md", reply)
        assert out["decision"] == "not_approved" and waiting() == 1, "approved without the person's yes"
        assert "claims to replace:\n> old\n" in asked[0] and "\n> The billing port is 5402." in asked[0]
    out, _ = _approve_through_dialog(lite_env, "mem/new.md", yes)
    assert out["decision"] == "approved" and waiting() == 0


def test_the_dialog_marks_every_line_of_the_memory() -> None:
    """red_proofs.toml#supersession-approval-dialog-line-marks"""
    from recall_mcp.server_memory_admin import _approval_question

    text = "alpha one\n\nalpha two\r\nalpha three\u2028alpha four\x1b[2K\n"
    store: Any = SimpleNamespace(texts_for_sources=lambda _sources: [(text, {"content_hash": "r1"})])
    claim = HeldSupersession("/mem/new.md", "alpha\nnew.md", ("alpha\nold", "alpha older"), "r1")

    question = _approval_question(store, claim, None, None)

    ours = [line for line in question.splitlines() if not line.startswith("> ")]
    assert not [line for line in ours if "alpha" in line], question
    assert question.index("If you approve") < question.index("> ")
    assert question.endswith("> alpha one\n> alpha two\n> alpha three\n> alpha four"), question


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
def test_approval_preserves_a_validating_generation_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """See `red_proofs.toml#generation-supersession-updates-a-validating-generation`."""
    from dataclasses import replace

    from recall.application.generation_build import BuildRequest, build_generation
    from recall.desktop.uploads import promote_uploads, stage_uploads
    from recall.embeddings import embedder_artifact_digest
    from recall.generation_lifecycle import GenerationState
    from recall.generation_store import GenerationStore
    from recall.generations import GenerationManager
    from recall.index_graph import read_graph_readiness
    from recall.manifest_readers import ExtractingLocalObjectReader
    from recall.store import PgVectorStore
    from recall_mcp.service import generation_ingest

    monkeypatch.delenv("RECALL_ENV", raising=False)
    monkeypatch.setenv("RECALL_LOCAL_ALLOWLIST", os.environ["RECALL_INDEX_ROOT"])
    tenant = f"hold-{uuid.uuid4().hex[:8]}"
    embedder = HashingEmbedder(dim=DIM)
    _job, work, _total = stage_uploads(tenant, [
        {"name": name, "content_b64": base64.b64encode(text.encode()).decode()}
        for name, text in (("old.md", OLD), ("new.md", NEW))
    ])
    staged = promote_uploads(tenant, work, "notes")
    with PgVectorStore(TEST_DSN, dim=DIM, tenant=tenant) as store:
        generation_ingest(store, embedder, str(staged), "memory")

    manager = GenerationManager(TEST_DSN, tenant)
    manifest = manager.active_manifest()
    request = BuildRequest(artifact_digest=embedder_artifact_digest(embedder), unverified=True, commit_root=None)

    def build(version: str) -> str:
        return build_generation(
            manager, replace(manifest, corpus_version=version),
            ExtractingLocalObjectReader((staged,)), embedder, request,
        ).generation_id

    (first,) = manager.list_generations()
    active_id = build("next-active")
    manager.validate(active_id)
    manager.promote(active_id, unsafe_development=True)
    assert manager.get(first.generation_id).state is GenerationState.RETIRED
    generation_id = build("next-build")
    assert manager.get(generation_id).state is GenerationState.VALIDATING

    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving, manager._connect() as conn:
        (claim,) = serving.held_supersessions()

        def partition(generation_id: str) -> list[tuple[str | None, str | None]]:
            return conn.execute(
                "SELECT metadata->>'supersedes_held', metadata->>'supersedes' "
                "FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s AND source_uri = %s",
                (tenant, generation_id, claim.source),
            ).fetchall()

        marker = read_graph_readiness(conn, tenant, generation_id)
        retired_marker = read_graph_readiness(conn, tenant, first.generation_id)
        assert marker.ready and partition(generation_id) == [("old", None)]
        assert retired_marker.ready and partition(first.generation_id) == [("old", None)]
        serving.approve_supersession(claim, approved_by="a person")
        assert _state(serving)[0]
        assert partition(generation_id) == [("old", None)], "approval changed the validating generation's graph inputs"
        assert read_graph_readiness(conn, tenant, generation_id) == marker
        assert manager.validate(generation_id).state is GenerationState.READY
        assert partition(generation_id) == [(None, "old")], "validation took back the approval"
        assert read_graph_readiness(conn, tenant, generation_id).relation_count > marker.relation_count
        assert manager.rollback() == first.generation_id
        assert partition(first.generation_id) == [(None, "old")], "rollback took back the approval"
        assert read_graph_readiness(conn, tenant, first.generation_id).relation_count > retired_marker.relation_count


@requires_db
def test_an_approval_refuses_a_generation_claim_that_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    """H6 on generation stores: nothing is written for a claim no generation holds."""
    from recall.generation_store import GenerationStore

    with GenerationStore(TEST_DSN, DIM, tenant=f"hold-{uuid.uuid4().hex[:8]}") as store:
        with pytest.raises(SupersessionNotHeld):
            store.approve_supersession(
                HeldSupersession("file:///x/new.md", "new.md", ("old",), "0" * 64), approved_by="a person"
            )


@pytest.fixture
def staged_generation_upload(monkeypatch: pytest.MonkeyPatch) -> tuple[str, Callable[..., None]]:
    from recall.desktop.uploads import promote_uploads, stage_uploads
    from recall.store import PgVectorStore
    from recall_mcp.service import generation_ingest

    monkeypatch.delenv("RECALL_ENV", raising=False)
    monkeypatch.setenv("RECALL_LOCAL_ALLOWLIST", os.environ["RECALL_INDEX_ROOT"])
    tenant = f"hold-{uuid.uuid4().hex[:8]}"
    embedder = HashingEmbedder(dim=DIM)

    def upload(**files: str) -> None:
        _job, work, _total = stage_uploads(tenant, [
            {"name": f"{name}.md", "content_b64": base64.b64encode(text.encode()).decode()}
            for name, text in files.items()
        ])
        with PgVectorStore(TEST_DSN, dim=DIM, tenant=tenant) as store:
            generation_ingest(store, embedder, str(promote_uploads(tenant, work, "notes")), "memory")

    return tenant, upload


@requires_db
def test_a_restored_declaration_requires_fresh_generation_approval(
    staged_generation_upload: tuple[str, Callable[..., None]],
) -> None:
    from recall.generation_store import GenerationStore

    tenant, upload = staged_generation_upload
    upload(old=OLD, new=NEW)
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        (original,) = serving.held_supersessions()
        serving.approve_supersession(original, approved_by="a person")
        assert _state(serving)[0]

    upload(new="The billing port is 5402.\n")
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        assert _state(serving) == ({}, {})

    upload(new=NEW)
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        assert not _state(serving)[0], "an earlier approval released the restored declaration"
        assert serving.held_supersessions() == [original]


@requires_db
def test_a_ready_generation_from_before_an_edit_cannot_release_a_restored_upload(
    staged_generation_upload: tuple[str, Callable[..., None]],
) -> None:
    """See `red_proofs.toml#generation-supersession-build-inherits-from-an-older-ready-generation`."""
    from dataclasses import replace

    from recall.application.generation_build import BuildRequest, build_generation
    from recall.embeddings import embedder_artifact_digest
    from recall.generation_lifecycle import GenerationState
    from recall.generation_store import GenerationStore
    from recall.generations import GenerationManager
    from recall.manifest_readers import ExtractingLocalObjectReader

    tenant, upload = staged_generation_upload
    upload(old=OLD, new=NEW)
    manager = GenerationManager(TEST_DSN, tenant)
    manifest = replace(manager.active_manifest(), corpus_version="independent-ready")
    embedder = HashingEmbedder(dim=DIM)
    request = BuildRequest(artifact_digest=embedder_artifact_digest(embedder), unverified=True, commit_root=None)
    reader = ExtractingLocalObjectReader((Path(os.environ["RECALL_INDEX_ROOT"]),))
    ready = build_generation(manager, manifest, reader, embedder, request).generation_id
    assert manager.validate(ready).state is GenerationState.READY

    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        (original,) = serving.held_supersessions()
        serving.approve_supersession(original, approved_by="a person")
        assert _state(serving)[0]
    with manager._connect() as conn:
        assert conn.execute(
            "SELECT metadata->>'supersedes' FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s AND source_uri = %s",
            (tenant, ready, original.source),
        ).fetchall() == [("old",)]

    upload(new="The billing port is 5402.\n")
    assert manager.get(ready).state is GenerationState.READY
    upload(new=NEW)
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        assert not _state(serving)[0], "an obsolete ready generation released the restored upload"
        assert serving.held_supersessions() == [original]


@requires_db
@pytest.mark.parametrize("phase", ["validating", "ready"])
def test_rebuild_keeps_the_targets_actually_approved_during_a_partial_review(
    staged_generation_upload: tuple[str, Callable[..., None]], monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    """See `red_proofs.toml#generation-supersession-ready-discards-a-partial-approval`
    and `red_proofs.toml#generation-supersession-validation-discards-a-partial-approval`.
    The other target stays held, per `red_proofs.toml#supersession-approval-releases-unreviewed-targets`.
    The list shows the active hold, per `red_proofs.toml#generation-supersession-ready-hides-the-active-hold`.
    """
    from psycopg.types.json import Jsonb

    from recall.generation_lifecycle import GenerationState
    from recall.generation_store import GenerationStore
    from recall.generation_types import ValidationResult
    from recall.generations import GenerationManager
    from recall.supersession_model import SUPERSEDES_APPROVED_AT_KEY

    tenant, upload = staged_generation_upload
    upload(old=OLD, archive="The billing desk used a different port last year.\n", new=NEW)
    manager = GenerationManager(TEST_DSN, tenant)
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        (initial,) = serving.held_supersessions()
        serving.approve_supersession(initial, approved_by="a person")
    with manager._connect() as conn:
        ((stamp,),) = conn.execute(
            "SELECT metadata->%s FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s",
            (SUPERSEDES_APPROVED_AT_KEY, tenant, initial.source),
        ).fetchall()
        assert set(stamp) == {"old"}

    edited = NEW.replace("supersedes: old", "supersedes: [old, archive]")
    upload(new=edited)
    active = next(g for g in manager.list_generations() if g.state is GenerationState.ACTIVE)
    with manager._connect() as conn, conn.transaction():
        metadata = {"supersedes": "old", "supersedes_held": "archive", SUPERSEDES_APPROVED_AT_KEY: stamp}
        assert conn.execute(
            "UPDATE recall_chunks_v1 SET metadata = metadata || %s "
            "WHERE tenant_id = %s AND generation_id = %s AND source_uri = %s",
            (Jsonb(metadata), tenant, active.generation_id, initial.source),
        ).rowcount == 1
    manager.rebuild_graph(active.generation_id)

    def approve_archive() -> None:
        with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
            (claim,) = serving.held_supersessions()
            assert claim.targets == ("archive",), "the list did not show the active revision's hold"
            assert claim.revision != initial.revision
            serving.approve_supersession(claim, approved_by="a person")

    validate = GenerationManager.validate
    promote = GenerationManager.promote

    def approve_during_validation(manager: GenerationManager, generation_id: str) -> ValidationResult:
        assert manager.get(generation_id).state is GenerationState.VALIDATING
        approve_archive()
        return validate(manager, generation_id)

    def approve_while_ready(manager: GenerationManager, generation_id: str, *, unsafe_development: bool) -> None:
        assert manager.get(generation_id).state is GenerationState.READY
        approve_archive()
        promote(manager, generation_id, unsafe_development=unsafe_development)

    if phase == "validating":
        monkeypatch.setattr(GenerationManager, "validate", approve_during_validation)
    else:
        monkeypatch.setattr(GenerationManager, "promote", approve_while_ready)

    upload(other="The cafeteria opens at eight.\n")
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        effective, held = _state(serving)
        names = {Path(old).name: Path(new).name for old, new in effective.items()}
        assert names.get("archive.md") == "new.md", "the rebuild lost the approval of the reviewed target"
        assert "old.md" not in names, "the partial approval released an unreviewed target"
        assert {Path(old).name: tuple(Path(new).name for new in news) for old, news in held.items()} == HELD[1]


@requires_db
def test_a_declaration_only_a_retired_generation_holds_cannot_be_approved(
    staged_generation_upload: tuple[str, Callable[..., None]],
) -> None:
    """See `red_proofs.toml#generation-supersession-reviews-a-retired-generation`."""
    from recall.generation_store import GenerationStore
    from recall.generations import GenerationManager

    tenant, upload = staged_generation_upload
    upload(old=OLD, new=NEW)
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        (claim,) = serving.held_supersessions()
    upload(new="The billing port is 5402.\n")

    def versions() -> list[tuple[str, str | None, str | None]]:
        with GenerationManager(TEST_DSN, tenant)._connect() as conn:
            return conn.execute(
                "SELECT g.state, c.metadata->>'supersedes_held', c.metadata->>'supersedes' "
                "FROM recall_chunks_v1 AS c JOIN recall_generations AS g "
                "  ON g.tenant_id = c.tenant_id AND g.generation_id = c.generation_id "
                "WHERE c.tenant_id = %s AND c.source_uri = %s ORDER BY g.state",
                (tenant, claim.source),
            ).fetchall()

    only_retired_holds = [("active", None, None), ("retired", "old", None)]
    assert versions() == only_retired_holds

    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        listed = serving.held_supersessions()
        refused = False
        try:
            serving.approve_supersession(claim, approved_by="a person")
        except SupersessionNotHeld:
            refused = True
    assert (listed, refused) == ([], True), "a declaration only a retired generation holds was open to approval"
    assert versions() == only_retired_holds, "a refused approval changed the retired generation"


@requires_db
@pytest.mark.parametrize("stored_stamp", [{"old": "invalid"}, {"old": None}, "invalid"], ids=[
    "invalid-time", "null-time", "invalid-map",
])
def test_a_rebuild_reholds_a_declaration_with_a_malformed_stamp(
    staged_generation_upload: tuple[str, Callable[..., None]], stored_stamp: object,
) -> None:
    """See `red_proofs.toml#generation-supersession-build-inherits-a-malformed-stamp`."""
    from psycopg.types.json import Jsonb

    from recall.generation_store import GenerationStore
    from recall.generations import GenerationManager
    from recall.supersession_model import SUPERSEDES_APPROVED_AT_KEY

    tenant, upload = staged_generation_upload
    upload(old=OLD, new=NEW)
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        (claim,) = serving.held_supersessions()
        serving.approve_supersession(claim, approved_by="a person")
        assert _state(serving)[0]

    manager = GenerationManager(TEST_DSN, tenant)
    (active,) = manager.list_generations()
    with manager._connect() as conn, conn.transaction():
        changed = conn.execute(
            "UPDATE recall_chunks_v1 SET metadata = metadata || %s "
            "WHERE tenant_id = %s AND generation_id = %s AND source_uri = %s",
            (Jsonb({SUPERSEDES_APPROVED_AT_KEY: stored_stamp}), tenant, active.generation_id, claim.source),
        ).rowcount
        assert changed > 0

    upload(other="The cafeteria opens at eight.\n")
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        assert not _state(serving)[0], "a malformed timestamp preserved an approval"
        assert serving.held_supersessions() == [claim]


@requires_db
def test_an_upload_from_before_the_hold_stays_in_effect_until_it_is_edited(
    staged_generation_upload: tuple[str, Callable[..., None]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H3 for a build made before the hold, which left neither an approval time nor an audit event.
    red_proofs.toml#generation-supersession-build-holds-an-unstamped-declaration"""
    from recall.generation_store import GenerationStore
    from recall.generations import GenerationManager
    from recall.supersession_records import pg_record_revision

    tenant, upload = staged_generation_upload

    def build_without_a_hold(manager: GenerationManager, generation_id: str) -> int:
        with manager._connect() as conn:
            return pg_record_revision(conn, manager.tenant_id)

    def retired() -> dict[str, str]:
        with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
            return {Path(old).name: Path(new).name for old, new in _state(serving)[0].items()}

    with monkeypatch.context() as earlier_release:
        earlier_release.setattr(GenerationManager, "_hold_staged_supersession", build_without_a_hold)
        upload(old=OLD, new=NEW)
    assert retired() == IN_EFFECT[0]

    upload(other="The cafeteria opens at eight.\n")
    assert retired() == IN_EFFECT[0], "an unrelated upload held a declaration from before the hold"

    upload(new=NEW.replace("5402", "5403"))
    assert retired() == {}, "an edit kept a declaration no person approved"


@requires_db
def test_a_rebuild_accepts_an_earlier_approval_of_the_same_revision(
    staged_generation_upload: tuple[str, Callable[..., None]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rollback can serve the first of two approvals of one revision, when only the second is the
    latest event. red_proofs.toml#generation-supersession-build-reads-only-the-latest-approval"""
    from recall.generation_store import GenerationStore
    from recall.generations import GenerationManager

    tenant, upload = staged_generation_upload
    approved: list[HeldSupersession] = []

    def approve_what_is_held() -> None:
        with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
            (claim,) = serving.held_supersessions()
            serving.approve_supersession(claim, approved_by="a person")
        approved.append(claim)

    def fail_after_approval(_manager: GenerationManager, _generation_id: str, *, unsafe_development: bool) -> None:
        approve_what_is_held()
        raise RuntimeError("promotion stopped")

    upload(old=OLD, new=NEW)
    approve_what_is_held()
    upload(new="The billing port is 5402.\n")
    with monkeypatch.context() as stopped:
        stopped.setattr(GenerationManager, "promote", fail_after_approval)
        with pytest.raises(RuntimeError, match="promotion stopped"):
            upload(new=NEW)
    first, second = approved
    assert first == second
    GenerationManager(TEST_DSN, tenant).rollback(provisional_reason="restore the first approved generation")

    upload(other="The cafeteria opens at eight.\n")
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        effective, held = _state(serving)
    assert {Path(old).name: Path(new).name for old, new in effective.items()} == IN_EFFECT[0], (
        "the build ignored the approval the served generation carries"
    )
    assert not held


@requires_db
@pytest.mark.parametrize("phase", ["before_build", "validating", "ready"])
def test_a_changed_upload_needs_fresh_approval(
    staged_generation_upload: tuple[str, Callable[..., None]], monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    """red_proofs.toml#generation-supersession-build-inherits-an-edited-approval
    red_proofs.toml#generation-supersession-ready-inherits-an-edited-approval
    red_proofs.toml#generation-supersession-validation-inherits-an-edited-approval
    """
    from recall.generation_lifecycle import GenerationState
    from recall.generation_store import GenerationStore
    from recall.generation_types import ValidationResult
    from recall.generations import GenerationManager

    tenant, upload = staged_generation_upload
    upload(old=OLD, new=NEW)
    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        (original,) = serving.held_supersessions()

    def approve_original() -> None:
        with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
            serving.approve_supersession(original, approved_by="a person")

    validate = GenerationManager.validate
    promote = GenerationManager.promote

    def validate_after_approval(manager: GenerationManager, generation_id: str) -> ValidationResult:
        assert manager.get(generation_id).state is GenerationState.VALIDATING
        approve_original()
        return validate(manager, generation_id)

    def promote_after_approval(manager: GenerationManager, generation_id: str, *, unsafe_development: bool) -> None:
        assert manager.get(generation_id).state is GenerationState.READY
        approve_original()
        promote(manager, generation_id, unsafe_development=unsafe_development)

    if phase == "before_build":
        approve_original()
    elif phase == "validating":
        monkeypatch.setattr(GenerationManager, "validate", validate_after_approval)
    else:
        monkeypatch.setattr(GenerationManager, "promote", promote_after_approval)
    upload(new=NEW.replace("5402", "5403"))

    with GenerationStore(TEST_DSN, DIM, tenant=tenant) as serving:
        effective, held = _state(serving)
        assert not effective, "an approval of the original upload released the edited revision"
        assert {Path(old).name: tuple(Path(new).name for new in news) for old, news in held.items()} == HELD[1]
        (edited,) = serving.held_supersessions()
        assert edited.source == original.source
        assert edited.targets == original.targets
        assert edited.revision != original.revision
        serving.approve_supersession(edited, approved_by="a person")
        effective, held = _state(serving)
        assert {Path(old).name: Path(new).name for old, new in effective.items()} == IN_EFFECT[0]
        assert not held
