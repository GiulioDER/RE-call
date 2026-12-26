"""Write-time supersession proposals (`recall.supersession_proposals`) on a lite store.

- P1 a refresh that indexes a memo restating an older memo's subject queues the claim, with one
  verbatim line of each memo, and writes nothing into either memo.
- P2 a new memo on another subject is proposed nothing.
- P3 the store's first build proposes nothing, however alike its memos are.
- P4 `RECALL_SUPERSESSION_PROPOSALS=off` proposes nothing; a typo is reported, never a failed refresh.
- P5 a new memo that already declares `supersedes:` is left alone.
- P6 an accepted claim writes `supersedes:` into the newer memo and the next refresh serves the edge.
- P7 a rejected claim is never proposed again.
- P8 two memos stating one single-valued fact key are paired by rule R(a') with no subject words shared.
- P9 the prompt hook lists claim IDs for proposals whose memo evidence is current.
- P10 `recall lite review` lists, accepts and refuses an unknown claim.
- P11 `recall_decide_supersession` writes only what the person answers in the dialog, and a client
  without dialogs gets the command instead; a PostgreSQL server does not register it.
- P12 the search answer, and a trust refusal on a store too small to certify, list the pending proposals.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall.cli import main as cli_main
from recall.lite import LiteStore
from recall.lite.refresh import RefreshReport, refresh
from recall.supersession import store_supersession_graph
from recall.application.supersession_proposals import CLIENT, decide, pending
from recall.types import AtomicFact
from recall_hooks.prompt_time import PROPOSAL_CLIENT, pending_proposals
from tests.test_lite_calibration import DIM, ContentWordEmbedder
from tests.test_lite_mcp import lite_env  # noqa: F401 (pytest uses the fixture by name)

POOL = "# Database pool size\n\nThe database connection pool size is 20.\n"
RAISED = "# Database pool size raised\n\nThe database connection pool size was raised to 50.\n"
LUNCH = "# Lunch\n\nThe team eats lunch at noon on Fridays.\n"
DEPLOY = "# Deploy window\n\nDeploys happen on Tuesday mornings only, never on Fridays.\n"


@pytest.fixture
def memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    monkeypatch.delenv("RECALL_SUPERSESSION_PROPOSALS", raising=False)
    root = tmp_path / "memory"
    root.mkdir()
    (root / "pool.md").write_text(POOL, encoding="utf-8")
    (root / "lunch.md").write_text(LUNCH, encoding="utf-8")
    return root


@pytest.fixture
def store(memory: Path) -> Iterator[LiteStore]:
    with LiteStore(memory.parent / ".recall" / "memory.db", dim=DIM) as opened:
        first = _refresh(opened, memory)
        assert first.proposals == [], "the first build proposed a supersession"
        yield opened


def _refresh(store: LiteStore, memory: Path) -> RefreshReport:
    return refresh(store, [memory], ContentWordEmbedder(), key_root=memory)


def test_a_memo_restating_an_older_subject_is_proposed(store: LiteStore, memory: Path) -> None:
    """P1: a memo on the subject of an older one is proposed as its successor. red_proofs.toml#supersession-proposal-subject-rule-never-matches"""
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    report = _refresh(store, memory)
    assert [(p["stale"], p["replacing"], p["rule"]) for p in report.proposals] == [("pool.md", "raised.md", "same_subject")]
    proposal = report.proposals[0]
    assert proposal["stale_quote"] == "The database connection pool size is 20."
    assert proposal["current_quote"] == "The database connection pool size was raised to 50."
    assert [p.claim for p in pending(memory)] == [proposal["claim"]]
    assert (memory / "raised.md").read_text(encoding="utf-8") == RAISED, "a proposal wrote into the newer memo"
    assert store_supersession_graph(store).edges == {}


def test_a_memo_on_another_subject_is_proposed_nothing(store: LiteStore, memory: Path) -> None:
    """P2: the negative control. red_proofs.toml#supersession-proposal-subject-rule-always-matches"""
    (memory / "deploy.md").write_text(DEPLOY, encoding="utf-8")
    assert _refresh(store, memory).proposals == []
    assert pending(memory) == []


def test_the_first_build_proposes_nothing(memory: Path) -> None:
    """P3: a first build has no older memo to propose."""
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    with LiteStore(memory.parent / ".recall" / "memory.db", dim=DIM) as opened:
        assert _refresh(opened, memory).proposals == []
    assert pending(memory) == []


def test_the_switch_turns_proposals_off(store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P4. red_proofs.toml#supersession-proposal-switch-ignored"""
    monkeypatch.setenv("RECALL_SUPERSESSION_PROPOSALS", "off")
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    report = _refresh(store, memory)
    assert report.proposals == [] and report.proposal_error == ""
    monkeypatch.setenv("RECALL_SUPERSESSION_PROPOSALS", "maybe")
    (memory / "raised-again.md").write_text(RAISED.replace("50", "60"), encoding="utf-8")
    report = _refresh(store, memory)
    assert report.outcome.value == "refreshed" and report.proposal_error == "ValueError"
    assert pending(memory) == []


def test_a_memo_that_declares_supersedes_is_left_alone(store: LiteStore, memory: Path) -> None:
    """P5. red_proofs.toml#supersession-proposal-ignores-declared-supersedes"""
    (memory / "raised.md").write_text("---\nsupersedes: lunch.md\n---\n" + RAISED, encoding="utf-8")
    assert _refresh(store, memory).proposals == []


def test_an_accepted_claim_supersedes_the_older_memo(store: LiteStore, memory: Path) -> None:
    """P6. red_proofs.toml#supersession-decision-inverted"""
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    claim = _refresh(store, memory).proposals[0]["claim"]
    result = decide(memory, claim, accept=True, decided_by="tester", note="50 replaced 20")
    assert result == {"decision": "accepted", "claim": claim, "edited": "raised.md", "supersedes": "pool.md"}
    assert "supersedes: pool.md" in (memory / "raised.md").read_text(encoding="utf-8")
    _refresh(store, memory)
    assert store_supersession_graph(store).edges == {"pool.md": "raised.md"}
    assert pending(memory) == []


def test_a_rejected_claim_is_never_proposed_again(store: LiteStore, memory: Path) -> None:
    """P7. red_proofs.toml#supersession-reject-records-nothing and red_proofs.toml#supersession-decision-inverted"""
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    claim = _refresh(store, memory).proposals[0]["claim"]
    assert decide(memory, claim, accept=False, decided_by="tester", note="both hold") == {"decision": "rejected", "claim": claim}
    (memory / "raised.md").unlink()
    _refresh(store, memory)
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    assert _refresh(store, memory).proposals == []
    assert "supersedes" not in (memory / "raised.md").read_text(encoding="utf-8")


def _stating(value: str, start: str, prose: str) -> str:
    fact = AtomicFact.from_payload({"subject": "office", "predicate": "city", "object": value})
    graph = {"facts": [fact.to_payload()]}
    return f"---\nvalid_from: {start}\nrecall_graph: {json.dumps(graph)}\n---\n{prose}\n"


def test_a_stated_fact_key_pairs_memos_without_shared_words(store: LiteStore, memory: Path) -> None:
    """P8. red_proofs.toml#supersession-proposal-stated-key-rule-off"""
    (memory / "call.md").write_text(_stating("Lyon", "2026-01-01", "Reach me on the landline at home."), encoding="utf-8")
    _refresh(store, memory)
    (memory / "mobile.md").write_text(_stating("Paris", "2026-03-01", "New mobile carrier contract signed."), encoding="utf-8")
    report = _refresh(store, memory)
    assert [(p["stale"], p["replacing"], p["rule"]) for p in report.proposals] == [("call.md", "mobile.md", "stated_key")]


def test_a_validity_2_0_start_drives_a_stated_key_proposal(store: LiteStore, memory: Path) -> None:
    """See red_proofs.toml#supersession-proposal-uses-parallel-date-parser."""
    (memory / "call.md").write_text(_stating("Lyon", "2026-01-01", "Reach me on the landline at home."), encoding="utf-8")
    _refresh(store, memory)
    (memory / "mobile.md").write_text(_stating("Paris", "2026-3-1T00:00:00z", "New mobile carrier contract signed."), encoding="utf-8")
    report = _refresh(store, memory)
    assert [(p["stale"], p["replacing"], p["rule"]) for p in report.proposals] == [("call.md", "mobile.md", "stated_key")]


def test_the_prompt_hook_lists_pending_proposals(store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P9. red_proofs.toml#supersession-hook-reads-decided-claims"""
    from recall.lite.setup import lite_dsn

    assert PROPOSAL_CLIENT == CLIENT
    monkeypatch.setenv("RECALL_SERVING_DSN", lite_dsn(store.path))
    assert pending_proposals(memory) == ""
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    claim = _refresh(store, memory).proposals[0]["claim"]
    text = pending_proposals(memory)
    assert claim in text
    assert "The database connection pool size is 20." not in text
    assert "recall_decide_supersession" in text
    monkeypatch.setenv("RECALL_SUPERSESSION_PROPOSALS", "off")
    assert pending_proposals(memory) == ""
    monkeypatch.setenv("RECALL_SUPERSESSION_PROPOSALS", "unexpected")
    assert pending_proposals(memory) == ""


def test_the_review_command(store: LiteStore, memory: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """P10. red_proofs.toml#supersession-review-list-empty"""
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    claim = _refresh(store, memory).proposals[0]["claim"]
    db = str(memory.parent / ".recall" / "memory.db")
    cli_main(["lite", "review", "list", "--store", db, "--memory", str(memory)])
    assert claim in capsys.readouterr().out
    with pytest.raises(SystemExit) as refused:
        cli_main(["lite", "review", "accept", "claim_unknown", "--store", db, "--memory", str(memory)])
    assert "no pending supersession claim" in str(refused.value)
    cli_main(["lite", "review", "accept", claim, "--store", db, "--memory", str(memory)])
    assert "raised.md now declares supersedes: pool.md" in capsys.readouterr().out
    assert "supersedes: pool.md" in (memory / "raised.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("decision", "action", "expected_exit"),
    [
        pytest.param("reconciliation_required", "accept", 1, id="needs-reconciliation"),
        pytest.param("accepted", "accept", 0, id="accepted"),
        pytest.param("rejected", "reject", 0, id="rejected"),
    ],
)
def test_lite_review_reports_decision_exit(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    decision: str, action: str, expected_exit: int,
) -> None:
    """The process status reports completion (red_proofs.toml#lite-review-reconciliation-exits-nonzero)."""
    from recall.application import supersession_proposals

    monkeypatch.delenv("RECALL_SOURCE_POLICY_FILE", raising=False)
    memo = memory / "raised.md"
    memo.write_text(RAISED, encoding="utf-8")
    claim = _refresh(store, memory).proposals[0]["claim"]

    def decide_stub(*_args: object, **_kwargs: object) -> dict[str, str]:
        return {"decision": decision, "edited": "raised.md", "supersedes": "pool.md", "warning": "review notice"}

    monkeypatch.setattr(supersession_proposals, "decide", decide_stub)
    argv = ["lite", "review", action, claim, "--store", str(store.path), "--memory", str(memory)]
    exit_code: object = 0
    try:
        cli_main(argv)
    except SystemExit as exc:
        exit_code = exc.code

    captured = capsys.readouterr()
    assert exit_code == expected_exit, captured
    assert "review notice" in captured.out + captured.err
    assert memo.read_text(encoding="utf-8") == RAISED


def _decide_tool(
    memory: Path, monkeypatch: pytest.MonkeyPatch, answer: Any, *, dialogs: bool = True,
    during_dialog: Callable[[], None] | None = None, review_root: Path | None = None,
) -> tuple[str, list[str]]:
    """Call `recall_decide_supersession` on a lite server whose client answers the dialog with `answer`."""
    from recall_mcp import server as srv
    from recall_mcp.settings import bootstrap_settings
    from tests.server_modules import setattr_on_server
    from tests.test_lite_mcp import _env

    db = (memory.parent / ".recall" / "memory.db").as_posix()
    env = _env(memory.parent) | {"RECALL_INDEX_ROOT": str(review_root or memory), "RECALL_DSN": f"sqlite:///{db}"}
    for name in ("RECALL_SERVING_DSN", "RECALL_MCP_TOOLS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    setattr_on_server(monkeypatch, "make_embedder", lambda *a, **k: ContentWordEmbedder())
    settings = bootstrap_settings(env)
    mcp = srv.build_server(settings)
    tool = {t.name: t for t in mcp._tool_manager.list_tools()}["recall_decide_supersession"]
    asked: list[str] = []

    async def elicit(message: str, schema: Any) -> Any:
        asked.append(message)
        if during_dialog is not None:
            during_dialog()
        return answer

    async def run() -> str:
        async with srv._make_lifespan(None, None, settings)(mcp) as state:
            ctx = SimpleNamespace(
                request_context=SimpleNamespace(lifespan_context=state),
                client_capabilities=SimpleNamespace(elicitation=object() if dialogs else None),
                elicit=elicit,
                session=SimpleNamespace(client_params=None),
            )
            claim = pending(memory)[0].claim
            return str(await tool.fn(ctx=ctx, claim=claim))

    return asyncio.run(run()), asked


def test_the_decide_tool_writes_only_what_the_person_answers(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P11: the decision is the dialog's answer, never the agent's call. red_proofs.toml#supersession-dialog-answer-inverted"""
    from recall_mcp.server_reasoning import SupersessionDecision

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    _refresh(store, memory)
    store.close()
    out, asked = _decide_tool(memory, monkeypatch, SimpleNamespace(action="decline", data=None))
    assert json.loads(out)["decision"] == "not_decided" and len(asked) == 1
    assert "\n> The database connection pool size is 20." in asked[0]
    assert "supersedes" not in (memory / "raised.md").read_text(encoding="utf-8")
    out, asked = _decide_tool(memory, monkeypatch, None, dialogs=False)
    fallback = json.loads(out)
    assert fallback["person_runs"].startswith("recall lite review accept ") and asked == []
    assert "--store" in fallback["store_selection"] and "--memory" in fallback["store_selection"]
    accepted = SimpleNamespace(action="accept", data=SupersessionDecision(accept=True, note=""))
    out, _ = _decide_tool(memory, monkeypatch, accepted)
    assert json.loads(out)["decision"] == "accepted", out
    assert "supersedes: pool.md" in (memory / "raised.md").read_text(encoding="utf-8")


def test_the_decision_dialog_marks_every_line_of_the_memos() -> None:
    """red_proofs.toml#supersession-decision-dialog-line-marks"""
    from recall_mcp.server_reasoning import _decision_question

    question = _decision_question("alpha\nnew.md", "alpha one\u2028alpha two", "alpha\nold.md", "alpha three\n\nalpha four")

    ours = [line for line in question.splitlines() if not line.startswith("> ")]
    assert not [line for line in ours if "alpha" in line], question
    assert question.index("Accept writes") < question.index("> "), question
    assert question.endswith("> alpha three\n> alpha four"), question


def test_the_decide_tool_keeps_the_reviewed_directory_through_the_dialog(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#supersession-dialog-reopens-configured-root"""
    from mcp.server.mcpserver.exceptions import ToolError

    from recall_mcp.server_reasoning import SupersessionDecision

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    assert _refresh(store, memory).proposals
    store.close()
    alias = memory.parent / "configured-memos"
    different = memory.parent / "different-memos"
    different.mkdir()
    target = memory.resolve()
    resolve = Path.resolve

    def resolve_alias(path: Path, *args: Any, **kwargs: Any) -> Path:
        return target if path == alias else resolve(path, *args, **kwargs)

    def switch_directory() -> None:
        nonlocal target
        target = different

    monkeypatch.setattr(Path, "resolve", resolve_alias)
    accepted = SimpleNamespace(action="accept", data=SupersessionDecision(accept=True, note=""))
    try:
        out, _ = _decide_tool(memory, monkeypatch, accepted, during_dialog=switch_directory, review_root=alias)
    except ToolError as exc:
        out = str(exc)
    assert json.loads(out).get("decision") == "accepted", out
    assert "supersedes: pool.md" in (memory / "raised.md").read_text(encoding="utf-8")
    assert list(different.iterdir()) == []


def test_the_decide_tool_explains_that_the_dialog_shows_evidence() -> None:
    from recall_mcp import server as srv
    from recall_mcp.settings import bootstrap_settings

    settings = bootstrap_settings({"RECALL_DSN": "sqlite:///memory.db", "RECALL_ENV": "development"})
    mcp = srv.build_server(settings)
    tool = next(t for t in mcp._tool_manager.list_tools() if t.name == "recall_decide_supersession")
    assert "prompt hook" in tool.description
    assert "form shows both evidence excerpts" in tool.description


def test_a_postgres_server_does_not_offer_the_decide_tool() -> None:
    """P11. red_proofs.toml#supersession-decide-tool-offered-on-postgres"""
    from recall_mcp import server as srv
    from recall_mcp.settings import bootstrap_settings

    settings = bootstrap_settings({"RECALL_SERVING_DSN": "postgresql://u@127.0.0.1:1/x", "RECALL_ENV": "development"})
    tools = {t.name for t in srv.build_server(settings)._tool_manager.list_tools()}
    assert "recall_search" in tools
    assert "recall_decide_supersession" not in tools


def _serve_with_new_memo(base: dict[str, str], **extra: str) -> dict[str, Any]:
    """A lite server over pool.md and lunch.md, searched after the agent writes raised.md."""
    from tests.test_lite_mcp import _serve

    root = Path(base["RECALL_INDEX_ROOT"])
    (root / "pool.md").write_text(POOL, encoding="utf-8")
    (root / "lunch.md").write_text(LUNCH, encoding="utf-8")
    env = {**base, "RECALL_LITE_AUTO_REFRESH": "1", "RECALL_LITE_REFRESH_INTERVAL": "0",
           "RECALL_LITE_REFRESH_WAIT": "30", **extra}

    async def body(state: dict[str, Any], call: Any) -> dict[str, Any]:
        refresher = state["lite_refresher"]
        if refresher._thread is not None:
            refresher._thread.join(30)
        (root / "raised.md").write_text(RAISED, encoding="utf-8")
        out = await call("recall_search", query="database connection pool size")
        if out.startswith("RAISED ToolError: "):
            return {"refused": True, **json.loads(out.removeprefix("RAISED ToolError: "))}
        return {"refused": False, **json.loads(out)}

    return _serve(env, body)


def test_a_refused_search_carries_the_pending_proposal(lite_env: dict[str, str]) -> None:  # noqa: F811 (pytest injects the imported fixture by this name)
    """P12: a store too small to certify refuses the search, and the proposal rides on the refusal. red_proofs.toml#supersession-refusal-drops-pending"""
    answer = _serve_with_new_memo(lite_env)
    assert answer["refused"] and answer["error"] == "trust_refusal", answer
    assert [(p["stale"], p["replacing"]) for p in answer.get("pending_supersessions", [])] == [("pool.md", "raised.md")]


def test_an_answered_search_carries_the_pending_proposal(lite_env: dict[str, str]) -> None:  # noqa: F811 (pytest injects the imported fixture by this name)
    """P12. red_proofs.toml#supersession-answer-drops-pending"""
    answer = _serve_with_new_memo(lite_env, RECALL_TRUST_MODE="development")
    assert not answer["refused"], answer
    assert [(p["stale"], p["replacing"]) for p in answer["pending_supersessions"]] == [("pool.md", "raised.md")]


def test_policy_refresh_skips_local_proposal_generation(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#supersession-policy-refresh-runs-local-proposals"""
    from recall.application import supersession_proposals
    from recall.lite.refresh import Outcome, refresh_access_context
    from recall.security_policy import SourceRule, SourceSecurityPolicy

    seen: list[object] = []

    def observe(*args: object) -> list[object]:
        seen.append(args)
        return []

    monkeypatch.setattr(supersession_proposals, "propose", observe)
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    policy = SourceSecurityPolicy((SourceRule("raised.md"), SourceRule("pool.md"), SourceRule("lunch.md")))
    report = refresh(
        store, [memory], ContentWordEmbedder(), key_root=memory, security_policy=policy,
        security_context=refresh_access_context(store.tenant),
    )
    assert report.outcome is Outcome.REFRESHED
    assert not seen


def test_policy_search_skips_local_proposal_projection(
    lite_env: dict[str, str],  # noqa: F811 (pytest injects the imported fixture by this name)
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#supersession-policy-search-reads-local-proposals"""
    from recall.application import supersession_proposals

    seen: list[object] = []

    def observe(*args: object, **kwargs: object) -> list[object]:
        seen.append((args, kwargs))
        return []

    monkeypatch.setattr(supersession_proposals, "pending", observe)
    policy = tmp_path / "policy.json"
    rules = [
        {"prefix": name, "principals": [], "purposes": ["retrieval"], "redactions": []}
        for name in ("pool.md", "lunch.md", "raised.md")
    ]
    policy.write_text(json.dumps({"rules": rules}), encoding="utf-8")
    result = _serve_with_new_memo(lite_env, RECALL_SOURCE_POLICY_FILE=str(policy))
    assert result["error"] == "trust_refusal", result
    assert not seen


@pytest.mark.parametrize(("filename", "reindex"), [
    pytest.param("pool.md", False, id="pool-unindexed"),
    pytest.param("raised.md", False, id="raised-unindexed"),
    pytest.param("pool.md", True, id="pool-reindexed"),
    pytest.param("raised.md", True, id="raised-reindexed"),
])
def test_dialog_refuses_a_memo_edited_while_reviewing(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch, filename: str, reindex: bool,
) -> None:
    """red_proofs.toml#supersession-dialog-uses-fresh-digests-after-approval"""
    from mcp.server.mcpserver.exceptions import ToolError

    from recall.application.supersession_proposals import prepare
    from recall_mcp.server_reasoning import SupersessionDecision

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    (proposal,) = _refresh(store, memory).proposals
    database = store.path
    store.close()
    changed = memory / filename
    answer = SimpleNamespace(action="accept", data=SupersessionDecision(accept=True, note="Reviewed the displayed proposal"))

    def edit() -> None:
        changed.write_text(changed.read_text(encoding="utf-8") + "\nAdded a section.\n", encoding="utf-8")
        if reindex:
            with LiteStore(database, dim=DIM) as opened:
                _refresh(opened, memory)
                assert prepare(memory, proposal["claim"], store=opened) is not None

    refused = False
    try:
        _decide_tool(memory, monkeypatch, answer, during_dialog=edit)
    except ToolError as exc:
        refused = json.loads(str(exc))["error"] == "decision_refused"
    assert refused, "approval should be specific to the displayed memo versions"
    assert "supersedes:" not in (memory / "raised.md").read_text(encoding="utf-8")


def test_proposal_render_uses_the_terminal_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#supersession-render-skips-terminal-filter"""
    from recall import trust_verdicts
    from recall.application.supersession_proposals import SupersessionProposal, render

    monkeypatch.setattr(trust_verdicts, "terminal_safe", lambda value: f"[{value}]")
    proposal = SupersessionProposal("claim", "older.md", "newer.md", "Older text", "Newer text", "same_subject")
    (line,) = render([proposal])
    assert "[older.md]" in line and "[newer.md]" in line
    assert "[Older text]" in line and "[Newer text]" in line


@pytest.mark.parametrize("location", ["queue", "refresh_state"])
def test_automatic_proposal_persistence_excludes_verbatim_excerpts(
    store: LiteStore, memory: Path, location: str,
) -> None:
    """red_proofs.toml#supersession-persists-automatic-excerpts-queue and red_proofs.toml#supersession-persists-automatic-excerpts-state"""
    import sqlite3
    from contextlib import closing

    from recall.lite.refresh import state_path
    from recall.stale_reports import default_queue_path

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    report = _refresh(store, memory)
    if location == "queue":
        path = default_queue_path(memory)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
            rows = connection.execute(
                "SELECT stale_quote, current_quote FROM stale_reports WHERE client = ?",
                (CLIENT,),
            ).fetchall()
        assert len(rows) == 1
        saved = "".join(rows[0])
        older, newer = POOL.splitlines()[-1], RAISED.splitlines()[-1]
    else:
        (shown,) = report.proposals
        older, newer = shown["stale_quote"], shown["current_quote"]
        saved = state_path(store.path).read_text(encoding="utf-8")
    assert older not in saved
    assert newer not in saved


def test_explicit_empty_declaration_is_not_proposed(store: LiteStore, memory: Path) -> None:
    """red_proofs.toml#supersession-proposes-explicit-empty"""
    (memory / "raised.md").write_text("---\nsupersedes: []\n---\n" + RAISED, encoding="utf-8")
    assert _refresh(store, memory).proposals == []
    assert pending(memory) == []


def test_manual_proposals_are_visible_without_auto_refresh(
    lite_env: dict[str, str],  # noqa: F811 (pytest injects the imported fixture by this name)
) -> None:
    """red_proofs.toml#supersession-search-depends-on-auto-refresh"""
    from recall.lite import lite_dsn_path
    from tests.test_lite_mcp import _serve

    root = Path(lite_env["RECALL_INDEX_ROOT"])
    (root / "pool.md").write_text(POOL, encoding="utf-8")
    with LiteStore(lite_dsn_path(lite_env["RECALL_DSN"]), dim=DIM) as opened:
        _refresh(opened, root)
        (root / "raised.md").write_text(RAISED, encoding="utf-8")
        (queued,) = _refresh(opened, root).proposals

    async def body(state: dict[str, Any], call: Any) -> None:
        assert state["lite_refresher"] is None
        raw = await call("recall_search", query="database connection pool")
        result = json.loads(raw)
        assert [p["claim"] for p in result["pending_supersessions"]] == [queued["claim"]]

    _serve(lite_env | {"RECALL_TRUST_MODE": "development"}, body)


def test_refresh_queue_uses_the_second_memo_root(memory: Path) -> None:
    """red_proofs.toml#supersession-refresh-ignores-second-root"""
    second = memory.parent / "other"
    second.mkdir()
    (second / "pool.md").write_text(POOL, encoding="utf-8")
    with LiteStore(memory.parent / "two-roots.db", dim=DIM) as opened:
        assert refresh(opened, [memory, second], ContentWordEmbedder()).proposals == []
        (second / "raised.md").write_text(RAISED, encoding="utf-8")
        report = refresh(opened, [memory, second], ContentWordEmbedder())
        assert [(p["stale"], p["replacing"]) for p in report.proposals] == [("pool.md", "raised.md")]
    assert pending(memory) == []
    assert pending(second)[0].replacing == "raised.md"


def test_upkeep_failure_preserves_the_committed_proposal(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#supersession-upkeep-failure-drops-proposal"""
    from recall.lite import upkeep
    from recall.lite.refresh import Outcome

    monkeypatch.setattr(upkeep, "after_write", lambda *_args, **_kwargs: upkeep.Upkeep(
        failure=(upkeep.CALIBRATION, RuntimeError("calibration unavailable")),
    ))
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    report = _refresh(store, memory)
    assert report.outcome is Outcome.FAILED
    assert [proposal.replacing for proposal in pending(memory)] == ["raised.md"]


@pytest.mark.parametrize("reader", ["hook", "mcp"])
def test_locked_proposal_sidecar_is_optional(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch, reader: str,
) -> None:
    """red_proofs.toml#supersession-hook-unbounded-sqlite-wait and red_proofs.toml#supersession-mcp-unbounded-sqlite-wait"""
    import sqlite3
    from contextlib import closing

    from recall.stale_reports import default_queue_path
    from recall_mcp.lite_refresh import pending_supersessions

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    assert _refresh(store, memory).proposals
    path = default_queue_path(memory)
    connect = sqlite3.connect
    seen: list[float] = []

    def observe(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        if args[0] == path.as_uri() + "?mode=ro":
            seen.append(kwargs["timeout"])
            assert 0 <= kwargs["timeout"] <= 0.1
        return connect(*args, **kwargs)

    with closing(connect(path)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        monkeypatch.setattr(sqlite3, "connect", observe)
        if reader == "hook":
            assert pending_proposals(memory) == ""
        else:
            assert pending_supersessions(store, memory) == []
        assert len(seen) == 1


@pytest.mark.parametrize("interruption", ["busy", "offline", "mountpoint", "scheduler"])
def test_legacy_queue_migration_retries_after_busy(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch, interruption: str,
) -> None:
    """red_proofs.toml#supersession-upgrade-drops-unavailable-mount and red_proofs.toml#supersession-retrieval-ignores-ready-upgrade"""
    import sqlite3
    from contextlib import closing

    from recall.lite.refresh import state_path
    from recall.stale_reports import StaleReportQueue, default_queue_path

    if interruption == "mountpoint":
        for number in range(4):
            (memory / f"calendar-{number}.md").write_text(f"Calendar entry {number} was filed.\n", encoding="utf-8")
        refresh(store, [memory], ContentWordEmbedder(), key_root=memory,
                proposal_env={"RECALL_SUPERSESSION_PROPOSALS": "off"})

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    (proposal,) = _refresh(store, memory).proposals
    path = default_queue_path(memory)
    state_file = state_path(store.path)
    state = json.loads(state_file.read_text(encoding="utf-8"))
    state["last"]["proposals"] = [proposal]
    state_file.write_text(json.dumps(state), encoding="utf-8")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("PRAGMA user_version = 0")
        connection.execute("UPDATE stale_reports SET stale_quote = ?, current_quote = ?",
                           (proposal["stale_quote"], proposal["current_quote"]))

    def busy(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    if interruption == "busy":
        with monkeypatch.context() as locked:
            locked.setattr(StaleReportQueue, "__init__", busy)
            assert _refresh(store, memory).proposal_error == "OperationalError"
    elif interruption == "scheduler":
        from recall_mcp.lite_refresh import LiteAutoRefresher

        refresher = LiteAutoRefresher(store, ContentWordEmbedder(), [memory], interval_s=0, wait_s=15, env={})
        monkeypatch.setattr(refresher, "_rescue_stale", lambda: False)
        unavailable = path.with_suffix(".offline")
        path.rename(unavailable)
        try:
            refresher.before_retrieval()
        finally:
            unavailable.rename(path)
        try:
            refresher.before_retrieval()
        finally:
            refresher.stop()
    else:
        offline = memory.with_name("offline-memory")
        memory.rename(offline)
        if interruption == "mountpoint":
            memory.mkdir()
        try:
            report = _refresh(store, memory)
            assert report.outcome.value == "failed"
        finally:
            if interruption == "mountpoint":
                memory.rmdir()
            offline.rename(memory)
    assert proposal["current_quote"] not in state_file.read_text(encoding="utf-8")
    if interruption != "scheduler":
        _refresh(store, memory)
    with closing(sqlite3.connect(path)) as connection:
        (saved,) = connection.execute("SELECT current_quote FROM stale_reports").fetchone()
    assert saved != proposal["current_quote"]
    assert [item.to_dict() for item in pending(memory)] == [proposal]


def test_queue_hashes_every_automatic_excerpt(memory: Path) -> None:
    from datetime import UTC, datetime

    from recall.stale_reports import StaleReportQueue, default_queue_path

    older = "sha256: a written description of the previous revision"
    newer = "sha256: a written description of the current revision"
    (memory / "pool.md").write_text(older, encoding="utf-8")
    (memory / "raised.md").write_text(newer, encoding="utf-8")
    with StaleReportQueue(default_queue_path(memory)) as queue:
        report = queue.submit(memory, stale_source="pool.md", replacing_source="raised.md",
                              stale_quote=older, current_quote=newer, client=CLIENT, task=None,
                              reported_at=datetime.now(UTC))
    assert report.stale_quote != older
    assert report.current_quote != newer
    assert pending(memory)[0].current_quote == newer


def test_stated_proposal_omits_unrelated_header(store: LiteStore, memory: Path) -> None:
    extra = "annotation: this unrelated header is outside the graph declaration"
    older = _stating("Lyon", "2026-01-01", "Reach me on the landline at home.")
    newer = _stating("Paris", "2026-03-01", "New mobile carrier contract signed.")
    (memory / "call.md").write_text(older.replace("valid_from:", extra + "\nvalid_from:"), encoding="utf-8")
    _refresh(store, memory)
    (memory / "mobile.md").write_text(newer.replace("valid_from:", extra + "\nvalid_from:"), encoding="utf-8")
    (shown,) = _refresh(store, memory).proposals
    assert all(quote.startswith("recall_graph:") and extra not in quote
               for quote in (shown["stale_quote"], shown["current_quote"]))
    assert [item.to_dict() for item in pending(memory)] == [shown]


def test_cli_hides_proposals_for_memos_removed_from_index(
    store: LiteStore, memory: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    (proposal,) = _refresh(store, memory).proposals
    store.delete_sources([str(memory / "pool.md")])
    args = ["--store", str(store.path), "--memory", str(memory)]
    cli_main(["lite", "review", "list", *args])
    assert proposal["claim"] not in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no pending supersession claim"):
        cli_main(["lite", "review", "accept", proposal["claim"], *args])


def test_review_hides_a_recorded_rejection_even_if_the_queue_did_not_close(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sqlite3

    from recall.stale_reports import StaleReportQueue
    from recall.application.supersession_proposals import prepare

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    (proposal,) = _refresh(store, memory).proposals

    def unavailable(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("database is busy")

    monkeypatch.setattr(StaleReportQueue, "mark_reviewed", unavailable)
    response = decide(memory, proposal["claim"], accept=False, decided_by="reviewer", note="Keep both.")
    assert response["decision"] == "rejected" and "warning" in response
    assert pending(memory) == []
    assert prepare(memory, proposal["claim"]) is None


def test_hook_does_not_list_a_proposal_with_missing_evidence(store: LiteStore, memory: Path) -> None:
    memo = memory / "raised.md"
    memo.write_text(RAISED, encoding="utf-8")
    assert _refresh(store, memory).proposals
    from recall.lite.setup import lite_dsn

    memo.write_text("The evidence was revised after the previous refresh.\n", encoding="utf-8")
    assert pending_proposals(memory, {"RECALL_SERVING_DSN": lite_dsn(store.path)}) == ""


def test_pending_proposal_iterator_releases_reader_before_yielding(memory: Path) -> None:
    import sqlite3
    from contextlib import closing
    from datetime import UTC, datetime

    from recall.stale_reports import StaleReportQueue, default_queue_path, pending_proposal_reports

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    (memory / "later.md").write_text(RAISED, encoding="utf-8")
    path = default_queue_path(memory)
    with StaleReportQueue(path) as queue:
        for name in ("raised.md", "later.md"):
            queue.submit(memory, stale_source="pool.md", replacing_source=name,
                         stale_quote="The database connection pool size is 20.",
                         current_quote="The database connection pool size was raised to 50.",
                         client=CLIENT, task=None, reported_at=datetime.now(UTC))
    with closing(pending_proposal_reports(path)) as reports:
        assert next(reports) is not None
        with closing(sqlite3.connect(path, timeout=0)) as writer:
            writer.execute("BEGIN EXCLUSIVE")
            writer.rollback()
        assert next(reports) is not None


def test_pending_checks_index_before_resolving_quotes(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recall.application import supersession_proposals

    memo = memory / "raised.md"
    memo.write_text(RAISED, encoding="utf-8")
    assert _refresh(store, memory).proposals
    memo.write_text(RAISED + "An unindexed follow-up was added.\n", encoding="utf-8")

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("attempted to reconstruct a quote from unindexed evidence")

    monkeypatch.setattr(supersession_proposals, "resolve_quote", unexpected)
    assert pending(memory, store=store) == []


def test_refresh_reads_proposal_inventory_only_for_a_changed_root(
    memory: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recall.application import supersession_proposals

    second = memory.parent / "second"
    second.mkdir()
    (second / "lunch.md").write_text(LUNCH, encoding="utf-8")
    other = supersession_proposals._root_memos
    visited: list[Path] = []

    def track(store: LiteStore, root: Path) -> dict[str, Any]:
        visited.append(root)
        return other(store, root)

    monkeypatch.setattr(supersession_proposals, "_root_memos", track)
    with LiteStore(memory.parent / ".recall" / "memory.db", dim=DIM) as opened:
        refresh(opened, [memory, second], ContentWordEmbedder())
        (memory / "raised.md").write_text(RAISED, encoding="utf-8")
        (proposal,) = refresh(opened, [memory, second], ContentWordEmbedder()).proposals
    assert proposal["replacing"] == "raised.md"
    assert visited == [memory]



def test_hook_checks_selected_store_before_listing_a_claim(store: LiteStore, memory: Path) -> None:
    from recall.lite.setup import lite_dsn

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    (proposal,) = _refresh(store, memory).proposals
    env = {"RECALL_SERVING_DSN": lite_dsn(store.path)}
    assert proposal["claim"] in pending_proposals(memory, env)
    assert proposal["claim"] not in pending_proposals(memory, {})
    assert "recall lite review list" in pending_proposals(memory, {})
    store.delete_sources([str(memory / "pool.md")])
    assert pending_proposals(memory, env) == ""


def test_unrelated_rejection_does_not_scan_memo_names(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime

    from recall.application import supersession_proposals
    from recall.rewrite import RejectionLedger, default_ledger_path

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    (proposal,) = _refresh(store, memory).proposals
    with RejectionLedger(default_ledger_path(memory)) as ledger:
        ledger.reject("unrelated", reviewer_id="reviewer", reason="Keep both", rejected_at=datetime.now(UTC))

    def unexpected(*args: object) -> None:
        pytest.fail("walked every memo for a rejection unrelated to the report")

    monkeypatch.setattr(supersession_proposals, "shared_stems", unexpected)
    assert [item.to_dict() for item in pending(memory)] == [proposal]
    assert supersession_proposals.prepare(memory, proposal["claim"]) is not None


def test_pending_iterator_reads_one_snapshot_with_legacy_queue(memory: Path) -> None:
    import sqlite3
    from contextlib import closing

    from recall.stale_reports import StaleReportQueue, default_queue_path, pending_proposal_reports

    path = default_queue_path(memory)
    with StaleReportQueue(path):
        pass

    def insert(connection: sqlite3.Connection, number: int) -> None:
        connection.execute(
            "INSERT INTO stale_reports (claim_key, stale_source, replacing_source, stale_quote, current_quote, "
            "client, first_reported_at, last_reported_at, report_count, status) "
            "VALUES (?, 'old.md', 'current.md', 'Previous edition quote', 'Current edition quote', "
            "?, '2026-01-01', '2026-01-01', 1, 'pending')", (f"claim_{number:02}", CLIENT),
        )

    with closing(sqlite3.connect(path)) as writer:
        with writer:
            writer.execute("DROP INDEX stale_reports_pending_by_client")
            writer.execute("PRAGMA user_version = 0")
            for i in range(16):
                insert(writer, i)
        with closing(pending_proposal_reports(path)) as reports:
            assert next(reports).claim_key == "claim_00"
            with writer:
                insert(writer, 16)
            assert [report.claim_key for report in reports] == [f"claim_{i:02}" for i in range(1, 16)]


def test_review_refuses_while_an_index_write_holds_the_lane(store: LiteStore, memory: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from recall.lite.writer_lock import lite_lane

    memo = memory / "raised.md"
    memo.write_text(RAISED, encoding="utf-8")
    (proposal,) = _refresh(store, memory).proposals
    acquired, release = Event(), Event()

    def writer() -> None:
        with lite_lane(store.path, purpose="test index maintenance", wait_s=0):
            acquired.set()
            assert release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as threads:
        future = threads.submit(writer)
        try:
            assert acquired.wait(5)
            with pytest.raises(SystemExit, match="busy"):
                cli_main(["lite", "review", "accept", proposal["claim"], "--store", str(store.path),
                          "--memory", str(memory)])
            assert memo.read_text(encoding="utf-8") == RAISED
        finally:
            release.set()
        future.result(timeout=5)


@pytest.mark.parametrize("phase", ["projection", "queue_close"])
def test_proposal_decision_leaves_lite_lane_free_during_sidecar_work(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    """red_proofs.toml#supersession-projection-holds-lite-lane and red_proofs.toml#supersession-queue-close-holds-lite-lane"""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from recall.application import memo_review as review
    from recall.lite.writer_lock import lite_lane
    from recall.stale_reports import StaleReportQueue

    memo = memory / "raised.md"
    memo.write_text(RAISED, encoding="utf-8")
    (proposal,) = _refresh(store, memory).proposals
    reached, release = Event(), Event()
    owner, method = (review, "build_queue") if phase == "projection" else (StaleReportQueue, "mark_reviewed")
    original = getattr(owner, method)

    def pause(*args: Any, **kwargs: Any) -> Any:
        reached.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, method, pause)
    with ThreadPoolExecutor(max_workers=1) as threads:
        result = threads.submit(decide, memory, proposal["claim"], accept=True, decided_by="reviewer",
                                note="Review confirmed", store=store)
        try:
            assert reached.wait(5)
            with lite_lane(store.path, purpose="test refresh", wait_s=0, on_busy="skip") as ticket:
                assert ticket is not None, f"the decision held the writer lane during {phase}"
        finally:
            release.set()
        assert result.result(timeout=5)["decision"] == "accepted"
    assert "supersedes: pool.md" in memo.read_text(encoding="utf-8")


def test_proposal_upgrade_readiness_checks_past_an_inaccessible_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#supersession-upgrade-probe-stops-at-inaccessible-root"""
    import os

    from recall.lite.refresh import proposal_upgrade_ready
    from recall.stale_reports import default_queue_path

    unavailable = tmp_path / "offline"
    ready = tmp_path / "ready"
    path = default_queue_path(ready)
    path.parent.mkdir(parents=True)
    path.touch()
    blocked = default_queue_path(unavailable)
    original_stat = os.stat
    original_is_file = Path.is_file

    def guarded_stat(candidate: Any, *args: Any, **kwargs: Any) -> Any:
        if candidate == blocked:
            raise PermissionError("sidecar access is unavailable")
        return original_stat(candidate, *args, **kwargs)

    def is_file_on_older_python(candidate: Path) -> bool:
        if candidate == blocked:
            guarded_stat(candidate)
        return original_is_file(candidate)

    monkeypatch.setattr(os, "stat", guarded_stat)
    monkeypatch.setattr(Path, "is_file", is_file_on_older_python)
    try:
        readiness: tuple[bool | None, bool | None] = (
            proposal_upgrade_ready({"proposal_upgrade_roots": [str(unavailable)]}),
            proposal_upgrade_ready({"proposal_upgrade_roots": [str(unavailable), str(ready)]}),
        )
    except PermissionError:
        readiness = (None, None)
    assert readiness == (False, True), "an inaccessible queue prevented checking the next root"


def test_refresh_renders_the_original_proposal_records(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#supersession-refresh-rebuilds-typed-proposals"""
    from recall.application import supersession_proposals as feature

    generated: list[feature.SupersessionProposal] = []
    rendered: list[feature.SupersessionProposal] = []
    original_propose, original_render = feature.propose, feature.render

    def generate(*args: Any, **kwargs: Any) -> list[feature.SupersessionProposal]:
        found = original_propose(*args, **kwargs)
        generated.extend(found)
        return found

    def render(records: Sequence[feature.SupersessionProposal]) -> list[str]:
        rendered.extend(records)
        return original_render(records)

    monkeypatch.setattr(feature, "propose", generate)
    monkeypatch.setattr(feature, "render", render)
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    report = _refresh(store, memory)
    assert "supersedes?" in report.render()
    assert report.proposals == report.to_dict()["proposals"] == [record.to_dict() for record in generated]
    assert len(rendered) == len(generated) == 1
    assert rendered[0] is generated[0]


def test_subject_shortlist_keeps_best_source_scores_and_breaks_ties_without_a_full_sort(
    store: LiteStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#supersession-shortlist-fully-sorts-candidates"""
    import numpy as np

    from recall.lite import store_query

    sources = ["query", "zeta", "alpha", "alpha", "overall", "excluded"]
    vectors = np.array([[1.0, 0.0], [0.8, 0.6], [0.2, 0.98], [0.8, 0.6], [0.9, 0.44], [1.0, 0.0]])
    matrix = SimpleNamespace(by_id={"query": 0}, rows=[SimpleNamespace(source=s) for s in sources], vectors=vectors)
    monkeypatch.setattr(store, "_load", lambda: matrix)

    def reject_full_sort(values: Any, **kwargs: Any) -> list[str]:
        assert not isinstance(values, dict), "sorted every eligible source maximum"
        return sorted(values, **kwargs)

    monkeypatch.setattr(store_query, "sorted", reject_full_sort, raising=False)
    assert store.similar_sources("query", {"alpha", "zeta", "overall"}, 2) == ["overall", "alpha"]


def test_a_proposal_batch_scores_all_new_memos_in_one_matrix_pass(
    store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#supersession-proposals-rank-new-memos-in-one-batch"""
    from recall.application.supersession_proposals import propose
    from recall.scope import Scope

    monkeypatch.setenv("RECALL_SUPERSESSION_PROPOSALS", "off")
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    (memory / "raised-again.md").write_text(RAISED.replace("50", "60"), encoding="utf-8")
    _refresh(store, memory)
    new_sources = {
        chunk.source
        for chunk in store.iter_scoped_chunks(Scope(), include_text=False)
        if chunk.metadata.get("file") in {"raised.md", "raised-again.md"}
    }
    assert len(new_sources) == 2

    matrix = store._load()

    class CountedVectors:
        def __init__(self, values: Any, matrix_passes: list[int]) -> None:
            self.values = values
            self.matrix_passes = matrix_passes

        def __matmul__(self, other: Any) -> Any:
            self.matrix_passes[0] += 1
            return self.values @ other

        def __getitem__(self, index: Any) -> Any:
            value = self.values[index]
            return CountedVectors(value, self.matrix_passes) if value.ndim == 2 else value

        def __getattr__(self, name: str) -> Any:
            return getattr(self.values, name)

    matrix_passes = [0]
    vectors = CountedVectors(matrix.vectors, matrix_passes)
    tracked = SimpleNamespace(by_id=matrix.by_id, rows=matrix.rows, vectors=vectors, version=matrix.version)
    monkeypatch.setattr(store, "_load", lambda: tracked)

    proposals = propose(store, memory, new_sources)

    assert [(item.stale, item.replacing) for item in proposals] == [
        ("pool.md", "raised-again.md"),
        ("pool.md", "raised.md"),
    ]
    assert matrix_passes[0] == 1, "each new memo rescanned the full existing embedding matrix"

    from recall.lite import store_query

    query_ids = [f"batch-{index}" for index in range(store_query.SIMILARITY_QUERY_BATCH_SIZE + 1)]
    query_position = next(iter(matrix.by_id.values()))
    tracked.by_id = {chunk_id: query_position for chunk_id in query_ids}
    matrix_passes[0] = 0
    rankings = store.similar_sources_many(query_ids, {row.source for row in matrix.rows}, 2)
    assert len(rankings) == len(query_ids)
    assert matrix_passes[0] == 2, "the score matrix exceeded the query batch bound"


@pytest.mark.parametrize("mode", ["strict", "development"])
def test_search_does_not_dispatch_disabled_proposal_projection(
    lite_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, mode: str,  # noqa: F811 (pytest injects the imported fixture by this name)
) -> None:
    """red_proofs.toml#supersession-search-dispatches-ineligible-worker"""
    from recall_mcp import server_search

    dispatched: list[Callable[[], object]] = []
    to_thread = server_search._to_thread

    async def observe(work: Callable[[], object]) -> object:
        dispatched.append(work)
        return await to_thread(work)

    monkeypatch.setattr(server_search, "_to_thread", observe)
    answer = _serve_with_new_memo(lite_env, RECALL_TRUST_MODE=mode, RECALL_SUPERSESSION_PROPOSALS="off")
    assert answer["refused"] is (mode == "strict"), answer
    assert not answer.get("pending_supersessions")
    assert len(dispatched) == 2  # retrieval planning and execution only


def test_stated_proposal_counts_unicode_separators_as_part_of_a_frontmatter_line(store: LiteStore, memory: Path) -> None:
    """red_proofs.toml#supersession-excerpt-uses-unicode-line-splitting"""
    annotation = "annotation: first part\u2028second part\n"
    older = _stating("Lyon", "2026-01-01", "Reach me on the landline at home.")
    newer = _stating("Paris", "2026-03-01", "New mobile carrier contract signed.")
    (memory / "call.md").write_text(older.replace("recall_graph:", annotation + "recall_graph:"), encoding="utf-8")
    _refresh(store, memory)
    (memory / "mobile.md").write_text(newer.replace("recall_graph:", annotation + "recall_graph:"), encoding="utf-8")
    report = _refresh(store, memory)
    assert [(p["stale"], p["replacing"], p["rule"]) for p in report.proposals] == [("call.md", "mobile.md", "stated_key")]
    assert [item.to_dict() for item in pending(memory)] == report.proposals


def test_hook_suppresses_lite_review_hints_for_explicit_postgres(store: LiteStore, memory: Path) -> None:
    """red_proofs.toml#supersession-hook-hints-for-explicit-postgres"""
    from recall.lite.setup import lite_dsn

    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    assert _refresh(store, memory).proposals
    env = {"RECALL_SERVING_DSN": "postgresql://localhost/memory", "RECALL_DSN": lite_dsn(store.path)}
    assert pending_proposals(memory, env) == ""
