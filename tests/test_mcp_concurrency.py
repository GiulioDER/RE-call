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
import threading

import pytest

from recall_mcp.server import build_server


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
