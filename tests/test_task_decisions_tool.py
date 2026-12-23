"""`recall_task_decisions` as a registered tool: when it is offered, what it reads, what it sends.

The model is always a fake, so no test reaches a network. Most tests replace the retrieval with a
fixed trusted result and read sources from a small fake store; one runs the real server on a
certified lite store, and one reads a PostgreSQL store while the decision ledger writes.
"""
from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

import recall.task_decisions as task_decisions
import recall_mcp.server as server
import recall_mcp.server_task_decisions as tool
from recall.application.retrieval import MAX_QUERY_CHARS
from recall.decision_ledger import DecisionLedger
from recall.security_policy import SourceRule, SourceSecurityPolicy
from recall.trust_policy import TrustFailureCode, TrustRefusal
from recall.types import (
    Chunk, Provenance, RetrievalDiagnostics, StalenessReport, TrustedHit, TrustedResult, Validity,
)
from recall_mcp.auth import SCOPE_READ
from recall_mcp.settings import bootstrap_settings
from recall_mcp.tool_surface import ToolSurfaceError
from tests.conftest import requires_db
from tests.server_modules import setattr_on_server
from tests.test_lite_calibration import _write_memos
from tests.test_lite_mcp import QUESTION, _env, _serve
from tests.test_lite_mcp import lite_env as lite_env
from tests.test_mcp_tool_authorization import _ALL_SCOPES, _CALLER, _Limiter, _Registry, _state, _Token

ON = {"RECALL_TASK_DECISIONS": "1", "OPENROUTER_API_KEY": "test-key-never-sent"}
POLICY = SourceSecurityPolicy((SourceRule("notes"),))
NONE = '{"decisions": []}'


def _reply(session: int, rule: str = "Use tabs.") -> str:
    return json.dumps({"decisions": [{"session": session, "rule": rule, "why_it_covers_this_task": "It does."}]})


class _Model:
    """Stands in for OpenRouter: records each user message, then replies or raises."""

    def __init__(self, reply: str | Exception = NONE) -> None:
        self.reply = reply
        self.messages: list[str] = []

    def __call__(self, body: dict[str, Any], timeout: float) -> str:
        self.messages.append(body["messages"][1]["content"])
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _chunk(cid: str, source: str, text: str, ordinal: int, **metadata: object) -> Chunk:
    return Chunk(cid, source, text, {"ord": ordinal, "file": source, "security_policy_digest": POLICY.digest, **metadata})


CHUNKS = [
    _chunk("b1", "notes/b.md", "B says second.", 1),
    _chunk("b0", "notes/b.md", "B says first.", 0),
    _chunk("a0", "notes/a.md", "A says tabs.", 0),
    _chunk("c0", "notes/c.md", "C was replaced.", 0),
    _chunk("d0", "notes/d.md", "D is a weak match.", 0),
]


def _result(*hits: tuple[str, str], abstained: bool = False, trust_state: str = "trusted") -> TrustedResult:
    by_id = {chunk.id: chunk for chunk in CHUNKS}
    return TrustedResult(
        query="q",
        hits=[
            TrustedHit(by_id[cid], 0.9, 0.9, verdict, Provenance(by_id[cid].source, by_id[cid].source, 0, None),  # type: ignore[arg-type]  # the test names verdicts as plain strings
                       Validity(None, None, None))
            for cid, verdict in hits
        ],
        abstained=abstained,
        reason="nothing" if abstained else "",
        gap_warning=False,
        staleness=StalenessReport(False, None, None, timedelta(days=1)),
        diagnostics=RetrievalDiagnostics(index_generation="gen-1"),
        trust_state=trust_state,
    )


class _Tool:
    """Calls the registered tool against a fixed retrieval, a fake store and a fake model."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._monkeypatch = monkeypatch
        self.model = _Model()
        self.result: TrustedResult | Exception = _result(("b1", "ok"), ("a0", "ok"))
        self.chunks = list(CHUNKS)
        self.policy: SourceSecurityPolicy | None = None
        self.token = _Token([SCOPE_READ], {"tenant": _CALLER, "egress_allowed": True})
        self.read: list[str] = []
        self.pinned: set[str] = set()
        self.events: list[tuple[str, frozenset[str]]] = []
        self.registry = self._registry()

    def _registry(self) -> _Registry:
        outer = self

        @contextmanager
        def pin(name: str) -> Iterator[None]:
            outer.pinned.add(name)
            try:
                yield
            finally:
                outer.pinned.remove(name)

        def rows(scope: object, *, sources: Sequence[str]) -> list[Chunk]:
            outer.events.append(("read", frozenset(outer.pinned)))
            outer.read.extend(sources)
            return [chunk for chunk in outer.chunks if chunk.source in sources]

        class Registry(_Registry):
            def get(self, tenant: str) -> Any:
                store: Any = super().get(tenant)
                store.snapshot = lambda: pin("generation")
                store.iter_scoped_chunks = rows
                return store

        return Registry()

    def _retrieve(self, *args: object) -> SimpleNamespace:
        self.events.append(("retrieve", frozenset(self.pinned)))
        if isinstance(self.result, Exception):
            raise self.result
        return SimpleNamespace(result=self.result, effective_k=10)

    def _transport(self, body: dict[str, Any], timeout: float) -> str:
        self.events.append(("model", frozenset(self.pinned)))
        return self.model(body, timeout)

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        for name, value in ON.items():
            self._monkeypatch.setenv(name, value)
        self._monkeypatch.delenv("RECALL_MCP_TOOLS", raising=False)
        self._monkeypatch.setattr("recall.task_decisions.RETRY_WAIT_SECONDS", 0.0)
        self._monkeypatch.setattr(task_decisions, "openrouter_transport", lambda api_key: self._transport)
        self._monkeypatch.setattr(task_decisions, "configure_call_rate", lambda *args, **kwargs: None)
        self._monkeypatch.setattr(tool, "_retrieve_trusted", self._retrieve)
        setattr_on_server(self._monkeypatch, "get_access_token", lambda: self.token)
        tools = {t.name: t for t in server.build_server()._tool_manager.list_tools()}
        state = {**_state(self.registry, _Limiter()), "source_security_policy": self.policy}
        ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=state))
        return json.loads(asyncio.run(tools["recall_task_decisions"].fn(ctx=ctx, **{"task": "Edit b.", **kwargs})))


@pytest.fixture
def call(monkeypatch: pytest.MonkeyPatch) -> _Tool:
    return _Tool(monkeypatch)


def _offered(env: dict[str, str]) -> set[str]:
    return {t.name for t in asyncio.run(server.build_server(bootstrap_settings(env)).list_tools())}


def test_the_tool_is_offered_only_when_turned_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#task-decisions-tool-default-off and red_proofs.toml#task-decisions-startup-unchecked."""
    for name in ("RECALL_SERVING_DSN", "RECALL_MCP_TOOLS", "RECALL_TRUST_MODE", "RECALL_INDEX_MODE", *ON):
        monkeypatch.delenv(name, raising=False)
    env = _env(tmp_path)
    assert "recall_task_decisions" not in _offered({**env, "OPENROUTER_API_KEY": "test-key-never-sent"})
    assert "recall_task_decisions" in _offered({**env, **ON})
    assert "recall_task_decisions" not in _offered({**env, **ON, "RECALL_MCP_TOOLS": "search"})
    with pytest.raises(ToolSurfaceError, match="keeps no tool"):
        _offered({**env, "RECALL_MCP_TOOLS": "recall_task_decisions"})
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        bootstrap_settings({**env, "RECALL_TASK_DECISIONS": "1"})


def test_registration_uses_the_validated_task_decisions_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#task-decisions-registration-rechecks-enablement."""
    served_tool_surface = server._served_tool_surface
    strict_bool = task_decisions.strict_bool
    surface_validated = False
    checks_after_selection: list[str] = []

    def observe_surface(*args: Any, **kwargs: Any) -> frozenset[str]:
        nonlocal surface_validated
        surface = served_tool_surface(*args, **kwargs)
        surface_validated = True
        return surface

    def observe_flag(raw: str | None, *, name: str) -> bool:
        if surface_validated and name == task_decisions.ENABLE_VARIABLE:
            checks_after_selection.append(name)
        return strict_bool(raw, name=name)

    monkeypatch.setattr(server, "_served_tool_surface", observe_surface)
    monkeypatch.setattr(task_decisions, "strict_bool", observe_flag)

    env = {**_env(tmp_path), **ON, "RECALL_MCP_TOOLS": "recall_task_decisions"}
    assert _offered(env) == {"recall_task_decisions"}
    assert checks_after_selection == [], "registration checked enablement again after validating the surface"


@pytest.mark.parametrize(
    ("first_surface", "first_tools"),
    [
        pytest.param("search", {"recall_search", "recall_evidence"}, id="excluded"),
        pytest.param("recall_calibration_publish", None, id="invalid"),
    ],
)
def test_a_server_without_task_decisions_cannot_freeze_its_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_surface: str, first_tools: set[str] | None,
) -> None:
    """red_proofs.toml#task-decisions-unused-server-freezes-rate."""
    rate = task_decisions.RATE_VARIABLE
    gate = task_decisions.CallRateGate(rate, "task decisions", task_decisions.TaskDecisionsRateLimited)
    monkeypatch.setattr(task_decisions, "_RATE_GATE", gate)
    env = {**_env(tmp_path), **ON}
    first = {**env, rate: "2", "RECALL_MCP_TOOLS": first_surface}
    if first_tools is None:
        with pytest.raises(ToolSurfaceError, match="keeps no tool"):
            _offered(first)
    else:
        assert _offered(first) == first_tools

    offered = None
    try:
        offered = _offered({**env, rate: "1", "RECALL_MCP_TOOLS": "recall_task_decisions"})
    except ValueError as exc:
        assert str(exc) == f"{rate} must use one rate per process"

    assert offered == {"recall_task_decisions"}, "a server without the tool froze its live rate"
    gate.take()
    assert not gate.has_room(1)


def test_decisions_carry_their_source_and_citable_ids(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-cites-every-source."""
    call.result = _result(("b1", "ok"), ("a0", "ok"), ("b0", "ok"))
    call.model.reply = _reply(1)
    assert call() == {
        "status": "found",
        "reason_code": None,
        "decisions": [{"rule": "Use tabs.", "why": "It does.", "source": "notes/b.md", "chunk_ids": ["b1", "b0"]}],
        "lines": "Decisions from past sessions that govern this task:\n- Use tabs. (session notes/b.md)\n\n",
        "evidence": [
            {"chunk_id": "b1", "source": "notes/b.md", "text": "B says second."},
            {"chunk_id": "a0", "source": "notes/a.md", "text": "A says tabs."},
            {"chunk_id": "b0", "source": "notes/b.md", "text": "B says first."},
        ],
        "omitted_sources": [],
        "index_generation": "gen-1",
    }


def test_decision_cites_only_its_numbered_source_with_a_shared_label(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-citations-join-display-label."""
    result = _result(("b1", "ok"), ("a0", "ok"))
    call.chunks = [
        replace(hit.chunk, metadata={**hit.chunk.metadata, "file": "shared.md"})
        for hit in result.hits
    ]
    call.result = replace(
        result,
        hits=[
            replace(hit, chunk=chunk, provenance=replace(hit.provenance, file="shared.md"))
            for hit, chunk in zip(result.hits, call.chunks, strict=True)
        ],
    )
    call.model.reply = _reply(2)

    decisions = call()["decisions"]
    assert [(decision["source"], decision["chunk_ids"]) for decision in decisions] == [
        ("shared.md", ["a0"]),
    ]


def test_whole_source_is_read_in_order(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-overlap-repeated."""
    overlap = "the shared words at the end of a piece"
    first = f"First, {overlap}"
    middle = f"{overlap} go on to the data"
    last = "data tables."
    middle_start = len(first) - len(overlap)
    last_start = middle_start + len(middle) + 2
    call.chunks = [
        _chunk("b2", "notes/b.md", last, 10, text_start=last_start, text_end=last_start + len(last)),
        _chunk("b1", "notes/b.md", middle, 2, text_start=middle_start, text_end=middle_start + len(middle)),
        _chunk("b0", "notes/b.md", first, 0, text_start=0, text_end=len(first)),
    ]
    call.result = _result(("b1", "ok"))
    call()
    assert call.model.messages == [
        "<task>\nEdit b.\n</task>\n\n<session number=\"1\">\n"
        f"First, {overlap} go on to the data\n\ndata tables."
        "\n</session>\n\n<task>\nEdit b.\n</task>"
    ]


def test_source_reconstruction_uses_discontiguous_placements(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-source-order."""
    header = "Header."
    middle = "Middle section."
    footer = "Footer."
    body = "\n\n".join((header, middle, footer))
    middle_start = len(header) + 2
    footer_start = middle_start + len(middle) + 2
    call.chunks = [
        _chunk(
            "b0", "notes/b.md", f"{header}\n\n{footer}", 0,
            text_spans=[[0, len(header), 0], [footer_start, len(body), middle_start]],
        ),
        _chunk("b1", "notes/b.md", middle, 1, text_spans=[[middle_start, middle_start + len(middle), 0]]),
    ]
    call.result = _result(("b1", "ok"))
    call()
    assert f'<session number="1">\n{body}\n</session>' in call.model.messages[0]


def test_source_reconstruction_preserves_repetition_at_distinct_positions(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-source-repetition-dropped."""
    repeat = "This phrase appears in both sections."
    first = f"Before. {repeat}"
    second = f"{repeat} After."
    body = f"{first}\n\n{second}"
    call.chunks = [
        _chunk("b0", "notes/b.md", first, 0, text_start=0, text_end=len(first)),
        _chunk("b1", "notes/b.md", second, 1, text_start=len(first) + 2, text_end=len(body)),
    ]
    call.result = _result(("b1", "ok"))
    call()
    assert f'<session number="1">\n{body}\n</session>' in call.model.messages[0]


def test_one_snapshot_covers_the_reads_and_not_the_model(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-reads-unpinned."""
    call()
    pinned = frozenset({"generation"})
    assert call.events == [("retrieve", pinned), ("read", pinned), ("model", frozenset())]


def test_only_sources_with_an_ok_hit_are_read(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-reads-refused-sources."""
    call.result = _result(("a0", "ok"), ("c0", "superseded"), ("d0", "low_confidence"))
    call()
    assert call.read == ["notes/a.md"]
    assert "A says tabs." in call.model.messages[0]
    assert not any(text in call.model.messages[0] for text in ("C was replaced", "D is a weak match"))


def test_a_missing_cited_source_is_unavailable(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-missing-source-reads-as-egress-refusal."""
    call.result = _result(("b1", "ok"))
    call.chunks = []

    reply = call()

    assert call.read == ["notes/b.md"]
    assert call.model.messages == []
    assert reply["evidence"] == [{"chunk_id": "b1", "source": "notes/b.md", "text": "B says second."}]
    assert reply["status"] == "unavailable"
    assert reply["omitted_sources"] == ["notes/b.md"]


def test_source_reconstruction_drops_a_source_before_joining_over_budget(
    call: _Tool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#task-decisions-source-budget-after-materialization."""
    monkeypatch.setattr(tool, "MAX_SOURCE_READ_CHARS", 12, raising=False)
    call.chunks = [
        _chunk("b0", "notes/b.md", "First.", 0),
        _chunk("b1", "notes/b.md", "Second.", 1),
        _chunk("a0", "notes/a.md", "Keep.", 0),
        _chunk("b2", "notes/b.md", "Tail.", 2),
    ]
    joined = tool._joined
    reassembled: list[list[str]] = []

    def track_join(chunks: Sequence[Chunk]) -> str:
        reassembled.append([chunk.id for chunk in chunks])
        return joined(chunks)

    monkeypatch.setattr(tool, "_joined", track_join)

    reply = call()

    assert reassembled == [["a0"]]
    assert reply["status"] == "none"
    assert reply["omitted_sources"] == ["notes/b.md"]
    assert '<session number="1">\nKeep.\n</session>' in call.model.messages[0]


def test_refusal_and_abstention_never_reach_the_model(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-degraded-trust-is-sent and red_proofs.toml#task-decisions-refusal-reads-as-empty."""
    call.result = _result(abstained=True)
    abstained = call()
    assert (abstained["status"], abstained["evidence"]) == ("no_evidence", [])
    assert abstained["reason_code"], "an abstention gave no reason"

    call.result = _result(("a0", "ok"), trust_state="degraded")
    degraded = call()
    assert (degraded["status"], degraded["evidence"]) == ("no_evidence", [])

    call.result = TrustRefusal(
        code=TrustFailureCode.CALIBRATION_MISSING, calibration_status="missing", tenant_id=_CALLER, generation_id="gen-1",
    )
    with pytest.raises(ToolError, match="trust_refusal"):
        call()
    assert call.model.messages == [] and call.read == []


def test_no_egress_means_no_call(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-ignores-egress."""
    call.policy = POLICY
    call.model.reply = _reply(1)
    for claims in ({"tenant": _CALLER}, {"tenant": _CALLER, "egress_allowed": False}):
        call.token = _Token([SCOPE_READ], claims)
        reply = call()
        assert (reply["status"], reply["decisions"]) == ("egress_not_allowed", [])
        assert [item["chunk_id"] for item in reply["evidence"]] == ["b1", "a0"]
    assert call.model.messages == [] and call.read == []


def test_hosted_admission_requires_egress_before_retrieval(
    call: _Tool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#task-decisions-hosted-admission-before-egress."""
    runtime_env = {
        **ON, "RECALL_ANSWERABILITY_JUDGE": "1", "RECALL_ANSWERABILITY_JUDGE_MODE": "gate",
    }
    monkeypatch.setattr(tool, "_runtime_env_for", lambda state: runtime_env)
    call.policy = POLICY
    call.token = _Token([SCOPE_READ], {"tenant": _CALLER, "egress_allowed": False})

    assert (call()["status"], call.events) == ("egress_not_allowed", [])


def test_a_chunk_the_policy_rejects_is_never_sent(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-sends-rejected-chunks and red_proofs.toml#task-decisions-unread-source-hidden."""
    call.policy = POLICY
    call.chunks = [
        _chunk("b1", "notes/b.md", "B says second.", 1),
        _chunk("b0", "notes/b.md", "B from an older policy.", 0, security_policy_digest="old"),
        _chunk("a0", "notes/a.md", "A from an older policy.", 0, security_policy_digest="old"),
    ]
    reply = call()
    assert "B says second." in call.model.messages[0] and "older policy" not in call.model.messages[0]
    assert (reply["status"], reply["omitted_sources"]) == ("none", ["notes/a.md"])

    call.chunks = call.chunks[1:]
    assert call()["status"] == "egress_not_allowed"
    assert len(call.model.messages) == 1


def test_a_failed_call_still_returns_the_evidence(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-failure-drops-evidence."""
    call.model.reply = OSError("no route")
    reply = call()
    assert (reply["status"], reply["decisions"], reply["lines"]) == ("unavailable", [], "")
    assert [item["text"] for item in reply["evidence"]] == ["B says second.", "A says tabs."]


def test_an_empty_task_is_refused(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-empty-task-reads-as-none."""
    with pytest.raises(ToolError, match="task is empty"):
        call(task=" \n", query="q")
    assert call.events == []


def test_a_long_task_needs_a_query_and_says_so(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-long-task-unexplained."""
    task = "x" * (MAX_QUERY_CHARS + 1)
    with pytest.raises(ToolError, match="pass a short `query`"):
        call(task=task)
    assert call.events == []
    call(task=task, query="q")
    assert task in call.model.messages[0]


def test_a_short_query_does_not_bypass_the_task_limit(
    call: _Tool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#task-decisions-task-size-unchecked."""
    monkeypatch.setattr(tool, "MAX_TASK_CHARS", 8, raising=False)

    with pytest.raises(ToolError, match="invalid_arguments"):
        call(task="Edit the note.", query="note")
    assert call.events == []


@requires_db
def test_the_decision_ledger_can_write_during_the_read(make_store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#task-decisions-ledger-in-read-only-transaction."""
    store = make_store(3)
    store.upsert(CHUNKS, [[1.0, 0.0, 0.0]] * len(CHUNKS))

    def retrieve(*args: object) -> SimpleNamespace:
        result = _result(("b1", "ok"))
        assert DecisionLedger(store).record_decision(result, k=10), "the search left no audit row"
        return SimpleNamespace(result=result, effective_k=10)

    monkeypatch.setattr(tool, "_retrieve_trusted", retrieve)
    memory = tool._read_memory(_state(_Registry(), _Limiter()), store, None, "q", None, 10)
    assert [source.text for source in memory.sources] == ["B says first.\n\nB says second."]


def test_the_tool_needs_read_scope(call: _Tool) -> None:
    """red_proofs.toml#task-decisions-tool-unauthorised."""
    call.token = _Token(sorted(_ALL_SCOPES - {SCOPE_READ}), {"tenant": _CALLER})
    with pytest.raises(PermissionError, match=SCOPE_READ):
        call()
    assert call.registry.requested == [] and call.events == []


def test_a_certified_store_answers_and_an_uncertified_one_refuses(
    lite_env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#task-decisions-reads-by-display-name."""
    memos = tmp_path / "mem"
    _write_memos(memos, 48)
    with (memos / "memo-007.md").open("a", encoding="utf-8") as memo:
        memo.write("\n" + "Unrelated filler sentence. " * 60 + "\n\nThe closing rule is never to ship on Friday.\n")
    model = _Model(_reply(1, "Never ship on Friday."))
    monkeypatch.setattr(task_decisions, "openrouter_transport", lambda api_key: model)
    monkeypatch.setattr(task_decisions, "configure_call_rate", lambda *args, **kwargs: None)

    async def body(state: dict[str, Any], tool_call: Callable[..., Any]) -> None:
        refused = await tool_call("recall_task_decisions", task=QUESTION)
        assert "trust_refusal" in refused and model.messages == [], refused
        await tool_call("recall_index", path=str(memos))
        reply = json.loads(await tool_call("recall_task_decisions", task=QUESTION))
        assert reply["status"] == "found", reply
        decision = reply["decisions"][0]
        assert decision["source"].endswith("memo-007.md") and decision["chunk_ids"], reply
        assert "never to ship on Friday" in model.messages[0], "the source was not read whole"

    _serve({**lite_env, **ON}, body)


GOLDEN = Path(__file__).resolve().parent / "fixtures" / "mcp_task_decisions_tool_schema.json"


def test_the_tool_matches_its_golden_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#task-decisions-tool-schema-drift.

    Regenerate with `RECALL_REGENERATE_TOOL_GOLDEN=1`, as for `tests/fixtures/mcp_tool_schemas.json`.
    """
    from tests.test_mcp_tool_schema_golden import REGENERATE, _published_tools, _render

    monkeypatch.delenv("RECALL_MCP_TOOLS", raising=False)
    for name, value in ON.items():
        monkeypatch.setenv(name, value)
    rendered = _render([t for t in _published_tools() if t["name"] == "recall_task_decisions"])
    if os.environ.get(REGENERATE) == "1":
        GOLDEN.write_text(rendered, encoding="utf-8", newline="\n")
        pytest.skip(f"regenerated {GOLDEN.name}; review its diff before committing")
    assert json.loads(rendered) == json.loads(GOLDEN.read_text(encoding="utf-8")), "the tool's schema changed"
