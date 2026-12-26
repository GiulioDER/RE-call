"""The MCP server must not do its work on the event loop.

MCPServer executes async tool bodies on the event loop, so a sync tool would run its blocking body
there too:

    if fn_is_async:
        return await fn(**arguments_parsed_dict)
    else:
        return fn(**arguments_parsed_dict)

There is no implicit thread offload. So a sync tool that embeds a query, makes two database round trips
and optionally runs a cross-encoder blocks the entire loop for its whole duration: effective
concurrency is one, and the server cannot even answer a ping meanwhile. `recall_index` blocks it
for the length of a corpus index.

These tests pin the fix — the tools are coroutines that hand their blocking work to a worker
thread — rather than the symptom, which only shows up under load.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import secrets
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import httpx2
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.transport_security import TransportSecuritySettings

from recall import memory_lifecycle, stated_facts
from recall.embeddings import HashingEmbedder
from recall_mcp import server
from recall_mcp.auth import SCOPE_READ, SCOPE_WRITE
from recall_mcp.server import build_server
from recall_mcp.settings import Settings


def _tools(server):
    return {t.name: t for t in server._tool_manager.list_tools()}


#: The four tools that predate the evidence boundary. Kept as their own name so the additive claim
#: — "a tool was ADDED, none was changed or removed" — is a control this test asserts rather than
#: something a reader has to infer from a rewritten set literal.
ORIGINAL_TOOLS = {"recall_search", "recall_index", "recall_forget", "recall_stats"}
ALL_TOOLS = ORIGINAL_TOOLS | {
    "recall_evidence",
    "recall_related",
    # Exact-key lookup of audit records; reads only, no embedding.
    "recall_records",
    "recall_current_state",
    "recall_reasoning_audit",
    "recall_reasoning_projection",
    "recall_reasoning_proposals",
    "recall_reasoning_query",
    "recall_query_construction_challenge",
    # Read only, and deliberately unaccompanied: there is no `recall_rewrite_apply`, because
    # the MCP client is the model and a reviewer id it can type is a field, not a person.
    "recall_rewrite_plan",
    # Queues a report for a person; it never edits a memo either.
    "recall_report_stale",
    # Appends an agent's account of one task to the audit ledger; changes no memo either.
    "recall_report_use",
    "recall_tenants",
    "recall_ingest",
    "recall_job_status",
    "recall_calibration_status",
    "recall_calibration_run",
    "recall_calibration_publish",
    # Erases as recall_forget does, then gives back what the memo superseded.
    "recall_withdraw",
    "recall_current_facts",
    "recall_apply_fact",
    "recall_observe_fact",
    "recall_approve_supersession",
    "recall_source_status",
    "recall_inventory",
    "recall_resolve_reference",
}


def test_every_tool_is_async():
    """A sync tool would block the event loop — the whole point of the change.

    The set is asserted EXACTLY, not as a superset, so a tool added later still trips this and has
    to be shown async on purpose. `recall_evidence` did trip it, which is the test working:
    adding it was deliberate, so the expectation moves and the control below records that the four
    it joined are all still there.
    """
    tools = _tools(build_server())
    assert ORIGINAL_TOOLS <= set(tools), "an existing tool disappeared from the server"
    assert set(tools) == ALL_TOOLS
    for name, tool in tools.items():
        assert tool.is_async, f"{name} is sync and would block the event loop"
        assert inspect.iscoroutinefunction(tool.fn), name


def test_the_event_loop_stays_responsive_while_a_tool_blocks():
    """The behavioural check: a blocking tool body must not stall other loop work.

    The worker can finish only after another event-loop task releases it. The bounded wait
    makes an inline implementation return False instead of hanging the test.

    Red: recall_mcp.threads._to_thread returning fn() blocks the release task, so the final
    assertion observes False. The wait limit bounds broken code, not runner performance.
    """
    from recall_mcp import server as srv

    release = threading.Event()

    async def scenario() -> bool:
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()

        def worker() -> bool:
            loop.call_soon_threadsafe(entered.set)
            return release.wait(10)

        async def release_from_loop() -> None:
            await entered.wait()
            release.set()

        releaser = asyncio.create_task(release_from_loop())
        try:
            return await srv._to_thread(worker)
        finally:
            release.set()
            await releaser

    assert asyncio.run(scenario()), "the worker blocked the event loop that must release it"


def test_concurrent_tool_bodies_overlap():
    """All four bodies must enter before any can finish, independent of runner speed.

    Red proof: replace recall_mcp.server._to_thread's run_sync offload with
    ``return fn()``. The first body breaks the barrier and the arrival assertion
    fails. The ten-second timeout only bounds a broken implementation's wait;
    elapsed time is not evidence of concurrent execution.
    """
    from recall_mcp import server as srv

    barrier = threading.Barrier(4, timeout=10)

    def body() -> int | None:
        try:
            return barrier.wait()
        except threading.BrokenBarrierError:
            return None

    async def scenario() -> list[int | None]:
        return await asyncio.gather(*(srv._to_thread(body) for _ in range(4)))

    arrivals = asyncio.run(scenario())
    assert set(arrivals) == set(range(4)), "all four tool bodies must overlap at the barrier"


@pytest.mark.parametrize("name", sorted(ALL_TOOLS))
def test_tools_still_declare_their_schema(name):
    """Async-ifying must not change the wire contract clients depend on.

    Driven off `ALL_TOOLS` rather than a second hand-written list: a new tool that was added to one
    list and forgotten in the other would be held to the async rule and exempted from the schema
    rule, which is the quieter half of the same omission.
    """
    tool = _tools(build_server())[name]
    assert tool.description
    assert tool.parameters["type"] == "object"


@pytest.fixture
def index_receipt_call(tmp_path, monkeypatch):
    source = tmp_path / "memo.md"
    source.write_text("Synthetic receipt test.", encoding="utf-8")
    scopes = {
        "receipt-writer": [SCOPE_WRITE],
        "receipt-owner": [SCOPE_READ, SCOPE_WRITE],
    }
    tokens = {actor: secrets.token_urlsafe(24) for actor in scopes}
    token_file = tmp_path / "tokens.json"
    token_file.write_text(json.dumps({
        "principals": [
            {"name": actor, "token": tokens[actor], "tenant": "fixture", "scopes": actor_scopes}
            for actor, actor_scopes in scopes.items()
        ],
    }), encoding="utf-8")
    token_file.chmod(0o600)
    settings = Settings.from_env({
        "RECALL_ENV": "development",
        "RECALL_TRANSPORT": "streamable-http",
        "RECALL_AUTH_MODE": "static",
        "RECALL_AUTH_TOKENS_FILE": str(token_file),
        "RECALL_AUTH_ISSUER_URL": "http://127.0.0.1",
        "RECALL_AUTH_RESOURCE_URL": "http://127.0.0.1",
        "RECALL_INDEX_ROOT": str(tmp_path),
    })
    ambiguous = Mock(return_value=[])
    store = SimpleNamespace(
        tenant="fixture",
        source_content_hashes=lambda: {},
        replace_sources=Mock(),
        analyze_if_stale=Mock(),
        held_supersessions=Mock(return_value=[]),
    )
    registry = SimpleNamespace(get=lambda tenant: store, get_shadow=lambda tenant: None, control_plane=None)
    state = {"stores": registry, "embedder": HashingEmbedder(dim=64), "settings": settings}
    monkeypatch.setattr(memory_lifecycle, "ambiguous_references", ambiguous)
    monkeypatch.setattr(
        stated_facts, "reconcile_stated_facts",
        Mock(return_value=stated_facts.StatedFactsReport(False, "disabled in fixture")),
    )

    @asynccontextmanager
    async def lifespan(_server):
        yield state

    monkeypatch.setattr(server, "_make_lifespan", lambda *_args: lifespan)
    app = build_server(settings).streamable_http_app(
        stateless_http=False,
        transport_security=TransportSecuritySettings(allowed_hosts=["127.0.0.1"]),
    )

    async def call(route, actor, *, stored_replay=None):
        arguments = {"path": str(source)}
        if stored_replay is not None:
            arguments["idempotency_key"] = "fixture-replay"
            store.get_operation_receipt = Mock(return_value=stored_replay)
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                headers={"Authorization": f"Bearer {tokens[actor]}"},
            ) as client,
            streamable_http_client("http://127.0.0.1/mcp", http_client=client) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            result = await session.call_tool(route, arguments)
        if stored_replay is not None:
            store.get_operation_receipt.assert_called_once()
            store.replace_sources.assert_not_called()
        assert not result.is_error, result.content
        if stored_replay is not None:
            return result.content[0].text
        receipt = json.loads(result.content[0].text)
        assert receipt["files"] == receipt["chunks"] == 1
        store.replace_sources.assert_called_once()
        return ambiguous.call_count, store.held_supersessions.call_count

    return call


def test_recall_index_writer_skips_optional_corpus_diagnostics(index_receipt_call):
    """Write access permits indexing. red_proofs.toml#index-receipt-diagnostics-require-read."""
    diagnostics = asyncio.run(index_receipt_call("recall_index", "receipt-writer"))
    assert diagnostics == (0, 0)


def test_recall_index_owner_checks_optional_corpus_diagnostics(index_receipt_call):
    """Both diagnostics reach the owner (`red_proofs.toml#index-receipt-owner-loses-diagnostics`)."""
    diagnostics = asyncio.run(index_receipt_call("recall_index", "receipt-owner"))
    assert all(diagnostics)


def test_recall_index_replays_stored_json_array(index_receipt_call):
    """A stored JSON array can be replayed. red_proofs.toml#index-receipt-replays-json-array."""
    stored = '["Saved index status."]'
    replayed = asyncio.run(
        index_receipt_call("recall_index", "receipt-writer", stored_replay=stored)
    )
    assert replayed == stored


def test_recall_index_replays_stored_non_string_message(index_receipt_call):
    """Only a string message is shaped. red_proofs.toml#index-receipt-replays-non-string-message."""
    stored = '{"files": 1, "chunks": 1, "message": null}'
    replayed = asyncio.run(
        index_receipt_call("recall_index", "receipt-writer", stored_replay=stored)
    )
    assert replayed == stored
