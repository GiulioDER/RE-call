"""The command line, the MCP tool and the prompt hook of `recall.forget_requests`.

Each is driven as its user drives it: argv, the registered tool with a person answering the dialog,
and the hook's own payload. The rules behind them are in `tests/test_forget_requests.py`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall.cli import main as cli_main
from recall.cli_commands import forget_requests_cmd
from recall.forget_requests import ENABLE_VARIABLE, MAX_HIDDEN_PER_REQUEST, dismiss_request, open_requests
from recall.memory_lifecycle_results import ForgetResult
from recall_hooks import prompt_time
from recall_mcp.server import build_server
from recall_mcp.server_forget_requests import FORGET_REQUEST_TOOL, ErasureApproval
from recall_mcp import server_forget_requests
from recall_mcp.settings import Settings
from recall_rules.forget_requests import FORGET_REQUEST_EVENT
from tests.test_forget_requests import ASK, DETAIL, EMBEDDER, Memory, refusal
from tests.test_forget_requests import memory as memory  # noqa: PLC0414  # a fixture

YES = SimpleNamespace(action="accept", data=ErasureApproval(erase=True))
NO = SimpleNamespace(action="accept", data=ErasureApproval(erase=False))
CLOSED = SimpleNamespace(action="cancel", data=None)


@pytest.fixture
def cli(memory: Memory, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Any:
    monkeypatch.setenv(ENABLE_VARIABLE, "1")
    monkeypatch.setattr(forget_requests_cmd, "_make_embedder", lambda _name: EMBEDDER)

    def run(*argv: str) -> str:
        cli_main(["--dsn", f"sqlite:///{memory.store.path}", "forget-requests", *argv])
        return capsys.readouterr().out

    return run


def _conversation(memory: Memory, tmp_path: Path) -> str:
    """The stored conversation as a file that names each memory as a search hit shows it."""
    memory.say(("a.md", "user", DETAIL), ("c.md", "user", ASK))
    path = tmp_path / "conversation.json"
    path.write_text(json.dumps([
        {"role": "user", "text": DETAIL, "source": "a.md", "session": "s1"},
        {"role": "user", "text": ASK, "source": "c.md", "session": "s1"},
    ]), encoding="utf-8")
    return str(path)


def test_the_command_previews_hides_and_erases(memory: Memory, cli: Any, tmp_path: Path) -> None:
    """`red_proofs.toml#forget-request-preview-records`,
    `red_proofs.toml#forget-request-confirm-without-yes`."""
    conversation = _conversation(memory, tmp_path)

    assert "would hide 2 memories" in cli("scan", conversation)
    assert open_requests(memory.store) == [] and "a.md" in memory.finds()

    assert "hides 2 memories" in cli("scan", conversation, "--yes")
    assert "a.md" not in memory.finds()
    (request,) = open_requests(memory.store)
    assert request.id in cli("list")

    shown = cli("confirm", request.id)
    assert DETAIL in shown and "DRY RUN" in shown
    assert len(memory.store.texts_for_sources(memory.name("a.md", "c.md"))) == 2

    cli("confirm", request.id, "--yes")
    assert memory.store.texts_for_sources(memory.name("a.md", "c.md")) == []
    assert "0 request(s) wait" in cli("list")


def test_the_command_dismisses(memory: Memory, cli: Any, tmp_path: Path) -> None:
    cli("scan", _conversation(memory, tmp_path), "--yes")
    (request,) = open_requests(memory.store)
    assert "DRY RUN" in cli("dismiss", request.id)
    assert "a.md" not in memory.finds()
    cli("dismiss", request.id, "--yes")
    assert "a.md" in memory.finds()


def test_the_command_refuses_in_words(
    memory: Memory, cli: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="no forget request 'fr_none'"):
        cli("confirm", "fr_none", "--yes")
    broken = tmp_path / "broken.json"
    for content, reason in (("{", "cannot read"), ("{}", "must be a JSON list"), ('[{"role": "user"}]', "text must be")):
        broken.write_text(content, encoding="utf-8")
        with pytest.raises(SystemExit, match=reason):
            cli("scan", str(broken))
    monkeypatch.delenv(ENABLE_VARIABLE)
    with pytest.raises(SystemExit, match=ENABLE_VARIABLE):
        cli("scan", str(broken))


class Tool:
    """The registered MCP tool over a store, with a person who answers the dialog."""

    def __init__(self, memory: Memory, **state: object) -> None:
        settings = Settings.from_env({"RECALL_TRANSPORT": "stdio", ENABLE_VARIABLE: "1"})
        self.state = {"embedder": EMBEDDER, "store": memory.store, "stores": None, "settings": settings, **state}
        self.tool = {tool.name: tool for tool in build_server(settings)._tool_manager.list_tools()}[FORGET_REQUEST_TOOL]
        self.asked: list[str] = []
        self.meanwhile: Callable[[], object] = lambda: None

    def __call__(self, answer: Any, *, dialog: bool = True, **arguments: str) -> dict[str, Any]:
        async def elicit(message: str, _schema: Any) -> Any:
            self.asked.append(message)
            self.meanwhile()
            return answer

        ctx = SimpleNamespace(
            request_context=SimpleNamespace(lifespan_context=self.state),
            client_capabilities=SimpleNamespace(elicitation=object() if dialog else None),
            elicit=elicit, session=SimpleNamespace(client_params=None),
        )
        reply: dict[str, Any] = json.loads(asyncio.run(self.tool.fn(ctx=ctx, **arguments)))
        return reply


def test_the_tool_is_offered_only_when_the_feature_is_on() -> None:
    """`red_proofs.toml#forget-request-tool-always-offered`."""
    names = {tool.name for tool in build_server(Settings.from_env({"RECALL_TRANSPORT": "stdio"}))._tool_manager.list_tools()}
    assert "recall_forget" in names and FORGET_REQUEST_TOOL not in names


@pytest.mark.parametrize("answer", [NO, CLOSED])
def test_the_tool_erases_nothing_without_the_persons_yes(memory: Memory, answer: Any) -> None:
    """`red_proofs.toml#forget-request-tool-ignores-a-no`."""
    memory.say(("a.md", "user", DETAIL))
    tool = Tool(memory)
    assert tool(answer, words=ASK) == {"decision": "not_approved"}
    assert DETAIL in tool.asked[0]
    assert "a.md" in memory.finds()


def test_the_tool_erases_on_a_yes(memory: Memory) -> None:
    memory.say(("a.md", "user", DETAIL))
    assert Tool(memory)(YES, words=ASK) == {"decision": "erased", "memories": 1}
    assert memory.store.texts_for_sources(memory.name("a.md")) == []


def test_without_a_dialog_the_tool_changes_nothing(memory: Memory) -> None:
    memory.say(("a.md", "user", DETAIL))
    reply = Tool(memory)(YES, dialog=False, words=ASK)
    assert (reply["decision"], reply["person_runs"]) == ("not_asked", "recall forget <memory>")
    assert "a.md" in memory.finds()


def test_the_tool_does_not_erase_many_at_once(memory: Memory) -> None:
    """`red_proofs.toml#forget-request-tool-erases-many`."""
    memory.say(*[(f"m{i}.md", "user", f"Walnut allergy note {'x' * (i + 3)}.") for i in range(MAX_HIDDEN_PER_REQUEST + 1)])
    tool = Tool(memory)
    assert tool(YES, words=ASK)["decision"] == "too_many"
    assert tool.asked == []


@pytest.mark.parametrize(
    ("words", "decision"),
    [("Forget it.", "not_a_request"), ("I like walnuts.", "not_a_request"), ("Forget what I said about my violin teacher.", "no_match")],
)
def test_the_tool_says_when_there_is_nothing_to_ask(memory: Memory, words: str, decision: str) -> None:
    tool = Tool(memory)
    assert tool(YES, words=words) == {"decision": decision}
    assert tool.asked == []


def test_the_tool_decides_a_recorded_request(memory: Memory) -> None:
    memory.one(memory.say(("a.md", "user", DETAIL), ("c.md", "user", ASK)))
    tool = Tool(memory)
    refused = tool(NO)
    assert refused == {"decision": "not_approved", "waiting": 1}
    assert ASK in tool.asked[0] and DETAIL in tool.asked[0]
    assert "a.md" not in memory.finds() and len(open_requests(memory.store)) == 1

    assert tool(YES) == {"decision": "erased", "memories": 2, "waiting": 0}
    assert memory.store.texts_for_sources(memory.name("a.md", "c.md")) == []
    assert tool(YES) == {"decision": "nothing_waits"}


def test_the_tool_never_names_a_hidden_memory_to_the_agent(memory: Memory) -> None:
    """`red_proofs.toml#forget-request-tool-names-a-hidden-memory`."""
    memory.one(memory.say(("a.md", "user", DETAIL), ("c.md", "user", ASK)))
    tool = Tool(memory)
    for reply in (tool(NO), tool(NO, dialog=False), tool(NO, words=ASK), tool(NO, dialog=False, words=ASK)):
        assert "a.md" not in json.dumps(reply)


def test_the_tool_is_refused_under_a_source_policy(memory: Memory) -> None:
    """`red_proofs.toml#forget-request-tool-ignores-a-source-policy`."""
    assert "under_source_policy" in refusal(lambda: Tool(memory, source_security_policy=object())(YES))


@pytest.mark.parametrize(
    ("switch", "prompt", "points"),
    [
        ("1", ASK, True), ("1", "Forget it.", True), ("0", ASK, False),
        ("1", "Do not forget what I told you about my allergy.", False),
        ("1", "Summarise this:\n> " + ASK, False),
    ],
)
def test_the_prompt_hook_points_at_the_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    switch: str, prompt: str, points: bool,
) -> None:
    """`red_proofs.toml#forget-request-hook-ignores-the-switch`."""
    monkeypatch.setattr(prompt_time, "load_config", dict)
    monkeypatch.setattr(prompt_time, "find_store", lambda _cwd, _override: None)
    monkeypatch.setenv(ENABLE_VARIABLE, switch)
    assert prompt_time.user_prompt_submit({"prompt": prompt, "cwd": str(tmp_path)}) == 0
    out = capsys.readouterr().out
    assert (FORGET_REQUEST_TOOL in out) is points
    if points:
        said = json.loads(out)["hookSpecificOutput"]["additionalContext"]
        assert "walnut" not in said, "the hook repeats what the user wants forgotten"


GOLDEN = Path(__file__).resolve().parent / "fixtures" / "mcp_forget_requests_tool_schema.json"


def test_the_tool_matches_its_golden_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """`red_proofs.toml#forget-request-tool-schema-drift`.

    Regenerate with `RECALL_REGENERATE_TOOL_GOLDEN=1`, as for `tests/fixtures/mcp_tool_schemas.json`.
    """
    from tests.test_mcp_tool_schema_golden import REGENERATE, _published_tools, _render

    monkeypatch.delenv("RECALL_MCP_TOOLS", raising=False)
    monkeypatch.setenv(ENABLE_VARIABLE, "1")
    rendered = _render([tool for tool in _published_tools() if tool["name"] == FORGET_REQUEST_TOOL])
    if os.environ.get(REGENERATE) == "1":
        GOLDEN.write_text(rendered, encoding="utf-8", newline="\n")
        pytest.skip(f"regenerated {GOLDEN.name}; review its diff before committing")
    assert json.loads(rendered) == json.loads(GOLDEN.read_text(encoding="utf-8")), "the tool's schema changed"


@pytest.mark.parametrize("recorded", [True, False])
def test_the_tool_does_not_erase_what_changed_while_it_asked(memory: Memory, recorded: bool) -> None:
    """`red_proofs.toml#forget-request-tool-erases-the-unseen`."""
    turns = [("a.md", "user", DETAIL), ("c.md", "user", ASK)]
    if recorded:
        memory.one(memory.say(*turns))
    else:
        memory.say(turns[0])
    tool = Tool(memory)
    tool.meanwhile = lambda: memory.say(("a.md", "user", "The spare key is under the blue pot."))
    said = refusal(lambda: tool(YES, **({} if recorded else {"words": ASK})))
    assert said.startswith("ToolError") and "changed_since_shown" in said and "a.md" not in said
    assert "blue pot" in memory.store.texts_for_sources(memory.name("a.md"))[0][0]


def test_the_tool_does_not_erase_a_request_dismissed_while_it_asked(memory: Memory) -> None:
    """`red_proofs.toml#forget-request-tool-erases-a-decided-request`."""
    outcome = memory.one(memory.say(("a.md", "user", DETAIL), ("c.md", "user", ASK)))
    assert outcome.id is not None
    request_id = outcome.id
    tool = Tool(memory)
    tool.meanwhile = lambda: dismiss_request(memory.store, request_id)
    assert "changed_since_shown" in refusal(lambda: tool(YES))
    assert "a.md" in memory.finds()


def test_the_tool_says_when_a_trace_is_left(memory: Memory, monkeypatch: pytest.MonkeyPatch) -> None:
    """`red_proofs.toml#forget-request-tool-drops-the-warning`."""
    memory.one(memory.say(("a.md", "user", DETAIL), ("c.md", "user", ASK)))
    monkeypatch.setattr(server_forget_requests, "forget_memory", lambda *_args, **_options: ForgetResult(
        chunks_removed=2, sources_removed=[],
        message=f"Forgot 2. WARNING: delete the cache file, then name {memory.name('a.md')[0]}",
    ))
    reply = Tool(memory)(YES)
    assert reply["decision"] == "erased_in_part"
    assert "delete the cache file" in reply["message"] and "a.md" not in reply["message"]
    assert len(open_requests(memory.store)) == 1


@pytest.fixture
def prompted(memory: Memory, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Callable[..., str]:
    """What the prompt hook tells the agent for a question about the allergy, over the memory's folder."""
    monkeypatch.setattr(prompt_time, "find_store", lambda _cwd, _override: memory.folder)

    def ask(config: dict[str, Any] | None = None) -> str:
        named = {"dsn": f"sqlite:///{memory.store.path}"} if config is None else config
        monkeypatch.setattr(prompt_time, "load_config", lambda: named)
        prompt = "Which injection does my walnut allergy need, and where is it kept?"
        assert prompt_time.user_prompt_submit({"prompt": prompt, "cwd": str(memory.folder)}) == 0
        return capsys.readouterr().out

    return ask


@pytest.mark.parametrize("named_by", ["dsn", "server_env", "project"])
def test_the_prompt_hook_leaves_a_hidden_memo_out(memory: Memory, prompted: Callable[..., str], named_by: str) -> None:
    """It reads the files themselves, and finds the request wherever the store is named.
    `red_proofs.toml#forget-request-hook-shows-hidden-files`,
    `red_proofs.toml#forget-request-hook-misses-the-configured-store`,
    `red_proofs.toml#forget-request-hook-misses-the-server-store`,
    `red_proofs.toml#forget-request-hook-misses-the-project-store`."""
    dsn = f"sqlite:///{memory.store.path}"
    configs: dict[str, dict[str, Any]] = {
        "dsn": {"dsn": dsn}, "server_env": {"server_env": {"RECALL_DSN": dsn}}, "project": {},
    }
    config = configs[named_by]
    messages = memory.say(
        ("a.md", "user", DETAIL), ("old.md", "user", "My walnut allergy needs an old injection."), ("c.md", "user", ASK)
    )
    assert "a.md" in prompted(config)
    memory.one([messages[0], messages[2]])
    if named_by == "project":
        made = memory.folder / ".recall" / "memory.db"
        made.parent.mkdir()
        with closing(sqlite3.connect(memory.store.path)) as held, closing(sqlite3.connect(made)) as copy:
            held.backup(copy)
    said = prompted(config)
    assert "old.md" in said and "a.md" not in said


def test_the_prompt_hook_does_not_name_a_hidden_successor(memory: Memory, prompted: Callable[..., str]) -> None:
    """The replaced memo stays marked. `red_proofs.toml#forget-request-hook-names-a-hidden-successor`."""
    memory.say(
        ("old.md", "user", "The walnut allergy injection is kept in the kitchen drawer."),
        ("new.md", "user", "---\nsupersedes: old.md\n---\nThe walnut allergy injection is kept in the red bag."),
    )
    assert "new.md" in prompted()
    memory.store.append_audit_event(
        FORGET_REQUEST_EVENT, {"hidden": list(memory.name("new.md")), "scope": ""}, event_id="fr_hidden_successor"
    )
    said = prompted()
    assert "old.md" in said and "SUPERSEDED by a memo that is withheld" in said
    assert "new.md" not in said


def test_the_prompt_hook_is_silent_when_requests_cannot_be_read(
    memory: Memory, prompted: Callable[..., str], tmp_path: Path
) -> None:
    """`red_proofs.toml#forget-request-hook-ignores-a-broken-store`."""
    memory.say(("a.md", "user", DETAIL))
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"not a database" * 100)
    assert "a.md" in prompted()
    assert prompted({"dsn": f"sqlite:///{broken}"}) == ""
