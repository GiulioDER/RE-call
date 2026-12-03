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
- P9 the prompt hook lists pending proposals without importing RE-call, under the same client name.
- P10 `recall lite review` lists, accepts and refuses an unknown claim.
- P11 `recall_decide_supersession` writes only what the person answers in the dialog, and a client
  without dialogs gets the command instead; a PostgreSQL server does not register it.
- P12 the search answer, and a trust refusal on a store too small to certify, list the pending proposals.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall.cli import main as cli_main
from recall.lite import LiteStore
from recall.lite.refresh import RefreshReport, refresh
from recall.supersession import store_supersession_graph
from recall.supersession_proposals import CLIENT, decide, pending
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
    return refresh(store, [memory], ContentWordEmbedder(), key_root=memory)  # type: ignore[arg-type]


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


def test_the_prompt_hook_lists_pending_proposals(store: LiteStore, memory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P9. red_proofs.toml#supersession-hook-reads-decided-claims"""
    assert PROPOSAL_CLIENT == CLIENT
    assert pending_proposals(memory) == ""
    (memory / "raised.md").write_text(RAISED, encoding="utf-8")
    claim = _refresh(store, memory).proposals[0]["claim"]
    text = pending_proposals(memory)
    assert claim in text and "older: The database connection pool size is 20." in text
    assert "recall_decide_supersession" in text
    monkeypatch.setenv("RECALL_SUPERSESSION_PROPOSALS", "off")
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


def _decide_tool(memory: Path, monkeypatch: pytest.MonkeyPatch, answer: Any, *, dialogs: bool = True) -> tuple[str, list[str]]:
    """Call `recall_decide_supersession` on a lite server whose client answers the dialog with `answer`."""
    from recall_mcp import server as srv
    from recall_mcp.settings import bootstrap_settings
    from tests.server_modules import setattr_on_server
    from tests.test_lite_mcp import _env

    db = (memory.parent / ".recall" / "memory.db").as_posix()
    env = _env(memory.parent) | {"RECALL_INDEX_ROOT": str(memory), "RECALL_DSN": f"sqlite:///{db}"}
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
    assert "The database connection pool size is 20." in asked[0]
    assert "supersedes" not in (memory / "raised.md").read_text(encoding="utf-8")
    out, asked = _decide_tool(memory, monkeypatch, None, dialogs=False)
    assert json.loads(out)["person_runs"].startswith("recall lite review accept ") and asked == []
    accepted = SimpleNamespace(action="accept", data=SupersessionDecision(accept=True, note=""))
    out, _ = _decide_tool(memory, monkeypatch, accepted)
    assert json.loads(out)["decision"] == "accepted", out
    assert "supersedes: pool.md" in (memory / "raised.md").read_text(encoding="utf-8")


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
