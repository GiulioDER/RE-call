"""`PreToolUse`: search project memory with the text the agent is about to write, and inject it.

**What this is for.** An agent that has to decide to search will mostly not search: measured in this
project, an explicit instruction to search before writing produced an adoption rate of 0.067. This
hook removes the decision. It fires on every write and injects what the corpus returns, so a memo
reaches the agent without the agent having to know the memo exists.

## The evidence, stated exactly, because it is weaker than a default usually deserves

Paired A/B, both arms identical except this hook, executed checker endpoints, 2026-08-27:

| | control | with the hook |
|---|---:|---:|
| task failures | 17 of 34 | **12 of 34** |

6 rescues, 1 regression, net +5, **McNemar exact two-sided p = 0.125**. The registered n was 48
pairs and the run stopped at 34 when its budget ran out.

⚠️ **That is not significant, and the pre-registration committed that nothing ships on a
non-significant positive.** It ships anyway, as an explicit owner decision recorded in
`docs/preregistrations/2026-08-27-write-time-hook.md`. Anyone reading this later should treat the
benefit as *plausible and unproven*, not as measured. What IS measured:

- **Cost is negligible in tokens**: -1% aggregate input tokens, median ratio 1.01, because the hook
  fires a median of 3 times a session rather than the 10 the design assumed.
- **It rescues nothing on the hardest family**: `ts-lf-rewrite` failed 6 of 6 in BOTH arms, with its
  governing memo in the corpus and in front of the agent on every write. Some failures are
  downstream of the memo arriving.

## Cost is latency, not tokens, and that is what the guards here are about

In `connection_mode: cold` this runs as one PROCESS PER TOOL CALL, so every cost is paid on every
`Write`, `Edit` and `Bash`. (`connection_mode: relay`, which the installer writes for new
installs, keeps one connection open in a per-session helper, `recall_hooks/relay.py`, so the
import and handshake rows below are paid once per session instead.) Measured on this machine,
2026-08-27, cold:

| condition | wall clock |
|---|---|
| payload below `min_chars` (no `psycopg` import) | **0.14s** |
| corpus reachable on the same machine | ~1.0s |
| corpus reachable on ANOTHER host, over an ssh tunnel | **2.21s median** |
| corpus UNREACHABLE | **2.9s** |

⚠️ The remote row is the honest one and it is expensive. `search` makes exactly ONE round trip
because at three it measured **2.54s median, 3.93s max** against the same corpus; folding them
gained only ~0.3s, which is the useful finding: the cost is the `psycopg` import (~0.9s) and the
connection handshake, not the queries. A remote corpus therefore costs roughly 2s on every
qualifying tool call, and whether that is worth 6 rescues in 34 tasks is a deployment decision, not
a default. `write_time.enabled: false` is the answer where it is not.

The third row is why `_cooldown` exists. An offline laptop would otherwise pay ~3s on every tool
call, silently, because a failing hook returns nothing and merely makes the session drag. After a
connection failure the hook stands down for `cooldown_seconds` and returns before importing
anything.

⛔ **Three properties this must never lose**, each of which is a way to break a session that is not
asking for memory:

1. **It never denies a tool call.** It emits `additionalContext` only. A memory layer that can veto
   a write is a memory layer that can wedge a session.
2. **It never raises.** Every failure path returns 0. A hook that raises is charged to the client.
3. **It never loads an embedder.** The lexical `ts_rank` leg needs no vector, and a fastembed ONNX
   load measured ~11 seconds in this project, which per tool call is not a feature.

Prior work: searched `recall_search("write-time memo injection hook PreToolUse")` against the
`memory` tenant on 2026-08-27; returns `write-time-memo-injection-result-2026-08-27` (this result),
`a-string-test-beat-the-llm-gate-at-deciding-when-to-search` and `search-with-the-draft-not-the-goal`,
which is why the query is the DRAFT TEXT rather than a goal description.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .legacy_search import (
    COOLDOWN_SECONDS as COOLDOWN_SECONDS,
    LEGACY_TENANT_GUC as LEGACY_TENANT_GUC,
    MAX_COOLDOWN_SECONDS as MAX_COOLDOWN_SECONDS,
    MAX_K as MAX_K,
    MAX_QUERY_CHARS as MAX_QUERY_CHARS,
    MIN_QUERY_CHARS as MIN_QUERY_CHARS,
    SNIPPET_CHARS as SNIPPET_CHARS,
    TOP_K as TOP_K,
    TOKEN_RE as TOKEN_RE,
    _bounded as _bounded,
    _search_connection as _search_connection,
    _search_legacy_table as _search_legacy_table,
    settings as settings,
    stated_scope as stated_scope,
    tenant_option as tenant_option,
)

from .config import claude_config_home, load_config
from .note_text import QUOTED_NOTES_ARE_DATA, one_line

WRITE_TOOLS = ("Write", "Edit", "MultiEdit", "NotebookEdit")
COMMAND_TOOLS = ("Bash", "BashOutput")

#: Beside the hook config rather than inside it: `SessionEnd` rewrites that file asynchronously,
#: and a cooldown stamp written from a PreToolUse hook has no business racing it.
COOLDOWN_NAME = "recall-hook-write-time-cooldown"
#: A cold query in flight, as `inflight:<start epoch>:<cooldown seconds>` in the cooldown file.
INFLIGHT_PREFIX = "inflight:"
#: Longer than any live PreToolUse hook (the client kills it at 5 s), so an older mark is a kill.
INFLIGHT_SECONDS = 6.0


def _cooldown_path() -> Path:
    return claude_config_home() / COOLDOWN_NAME


def _in_cooldown() -> bool:
    """True while a recent connection failure says the corpus is unreachable.

    Read before anything is imported, because the whole point is to not pay the timeout again.
    A missing or unreadable stamp means "not in cooldown": the failure mode of this file must be
    to try the database, never to suppress the feature permanently.
    """

    try:
        raw = _cooldown_path().read_text(encoding="utf-8").strip()
    except OSError:
        return False
    try:
        if raw.startswith(INFLIGHT_PREFIX):
            # A cold query that started at `begun`. While it can still be running, other calls
            # proceed; once it is older than any live hook can be, its process was killed before
            # it could record the failure, and that counts as one.
            begun_text, _sep, seconds_text = raw[len(INFLIGHT_PREFIX):].partition(":")
            begun, seconds = float(begun_text), float(seconds_text)
            now = time.time()
            return now - begun > INFLIGHT_SECONDS and now < begun + min(seconds, MAX_COOLDOWN_SECONDS)
        # A stamp further ahead than any cooldown can reach was written by a clock that ran
        # ahead (or by hand); honouring it would silence the hook for as long as it says.
        stamp = float(raw)
        return time.time() < stamp <= time.time() + MAX_COOLDOWN_SECONDS
    except ValueError:
        return False


def _mark_inflight(seconds: float) -> None:
    try:
        _cooldown_path().write_text(
            f"{INFLIGHT_PREFIX}{time.time()}:{seconds}", encoding="utf-8", newline="\n"
        )
    except OSError:
        pass


def _start_cooldown(seconds: float) -> None:
    try:
        _cooldown_path().write_text(str(time.time() + seconds), encoding="utf-8", newline="\n")
    except OSError:
        # A hook that cannot write its own cooldown still has to run. The cost is that the next
        # call pays the timeout again, which is the behaviour without this file at all.
        pass


def _clear_cooldown() -> None:
    try:
        _cooldown_path().unlink()
    except OSError:
        pass


def _event_is_in_configured_project(config: dict[str, Any], payload: dict[str, Any]) -> bool:
    """Keep a user-level hook from applying one project's corpus to another project's event."""

    configured = config.get("project_root")
    event_cwd = payload.get("cwd")
    if not isinstance(configured, str) or not configured.strip():
        return False
    if not isinstance(event_cwd, str) or not event_cwd.strip():
        return False
    try:
        root = Path(configured).expanduser().resolve()
        cwd = Path(event_cwd).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return cwd == root or root in cwd.parents


def payload_of(tool_name: str, tool_input: dict[str, Any]) -> str:
    """The text the agent is about to write, which is the query.

    Not a description of the goal: measured in this project, goal-shaped queries surface the
    governing memo for 1 of 14 sessions where the draft text surfaces it for 11 of 11. The draft
    carries the hazard's own vocabulary; a goal statement does not.
    """

    if tool_name == "MultiEdit":
        edits = tool_input.get("edits")
        if not isinstance(edits, list):
            return ""
        return "\n".join(
            edit["new_string"]
            for edit in edits
            if isinstance(edit, dict) and isinstance(edit.get("new_string"), str)
        )
    if tool_name in WRITE_TOOLS:
        return str(
            tool_input.get("content")
            or tool_input.get("new_string")
            or tool_input.get("new_source")
            or ""
        )
    if tool_name in COMMAND_TOOLS:
        return str(tool_input.get("command") or "")
    return ""


def search(query: str, config: dict[str, Any], options: dict[str, Any]) -> list[tuple[str, str, float, str | None]]:
    """`(source name, chunk text, ts_rank, memo scope)` for the lexical leg, by SQL. No model is loaded.

    ⛔ Do NOT route this through `HybridRetriever`: it requires an embedder, and this runs once per
    tool call. The dense leg is deliberately absent as well, and not only for cost: measured on
    draft queries it reaches 7 of 14 against lexical's 14 of 14, so it would pay a model load to
    make retrieval worse.
    """

    import psycopg

    # ⚠️ ONE round trip for a tenant with an active generation, deliberately. Measured against a
    # corpus on another host: three round trips cost a median of 2.54s per tool call, against
    # ~1.0s for a corpus on the same machine, and the difference is almost entirely latency rather
    # than work. The statement timeout and the tenant ride on the connection's options instead of
    # a `SET LOCAL`, and the generation lookup is a scalar subquery instead of a separate SELECT.
    # A tenant with no active generation pays a second transaction: `_search_connection` then
    # searches the legacy table (issue 1425).
    #
    # ⛔ Binding to the ACTIVE generation is NOT relaxed by folding it in. `recall_chunks_v1`
    # holds every generation ever built, retired ones included, and `GenerationStore` is what
    # normally applies this filter; raw SQL does not inherit it. A subquery that matches no row
    # yields NULL, `generation_id = NULL` matches nothing, so the generation leg finds nothing.
    with psycopg.connect(
        str(config["dsn"]),
        connect_timeout=options["connect_timeout"],
        options=f"-c statement_timeout=5s {tenant_option(str(config.get('tenant', 'default')))}",
    ) as conn:
        return _search_connection(conn, query, config, options)


def render(hits: list[tuple[str, str, float, str | None]]) -> str:
    """The injected text.

    It says most searches return nothing that applies, because they do: measured, this fires on 29
    of 36 sessions that did not need a memo. Telling the agent that up front is what makes an
    irrelevant hit cheap to dismiss rather than a distraction to be reconciled.

    A scope is printed on one line whatever was stored: only a markdown memo's scope is checked for
    line breaks when it is indexed, and one holding them could imitate another memo's header.
    """

    scopes = [" ".join((scope or "").split()) for *_, scope in hits]
    lines = [
        "Project memory was searched with the text you are about to write. "
        f"{len(hits)} note(s) came back; most searches return nothing that applies, so read the "
        "first and move on if it is about a different operation."
    ]
    if any(scopes):
        lines[0] += (
            " A `Scope:` line is the author's statement of where that memo applies: check it before "
            "applying the memo elsewhere."
        )
    lines.append(QUOTED_NOTES_ARE_DATA)
    for (name, text, score, _), scope in zip(hits, scopes):
        stem = one_line(name[:-3] if name.endswith(".md") else name)
        stated = f"Scope: {scope}\n" if scope else ""
        lines.append(f"\n--- {stem} (score {score:.3f}) ---\n{stated}{text.strip()[:SNIPPET_CHARS]}")
    return "\n".join(lines)


def context_for(payload: dict[str, Any]) -> str | None:
    """The text this hook would inject for `payload`, or None when it declines to speak.

    Split out of :func:`pre_tool_use` so the dispatcher can combine this text with another
    `PreToolUse` source (general knowledge) into ONE JSON object: two printed objects on stdout
    are not a document a client can parse. Every gate (configuration, project scope, `enabled`,
    `min_chars`, cooldown) and the relay path live here unchanged, and none of them can stop the
    other source, because the dispatcher asks that one first.
    """

    tool_name = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None

    config = load_config()
    if not config.get("dsn"):
        # Unconfigured is silent BY DESIGN: a checkout that has not run the installer must behave
        # exactly as it would without this hook.
        return None
    if not _event_is_in_configured_project(config, payload):
        return None
    options = settings(config)
    if not options["enabled"]:
        return None

    query = payload_of(tool_name, tool_input).strip()
    if len(query) < options["min_chars"]:
        return None
    if _in_cooldown():
        return None

    try:
        session_id = str(payload.get("session_id") or "")
        if options["connection_mode"] == "relay" and session_id:
            from .relay import search as relay_search

            hits = relay_search(session_id, query[:MAX_QUERY_CHARS], config, options)
        else:
            # Interpreter start, the psycopg import, the connect and the 5 s statement timeout
            # together outlast the client's 5 s hook timeout, and a killed process never reaches
            # the except below. So mark the cold query in flight first: concurrent calls still
            # run while it is young, and a mark its process never cleared becomes the cooldown.
            _mark_inflight(options["cooldown_seconds"])
            hits = search(query, config, options)
    except Exception:  # noqa: BLE001 - a retrieval failure must never break the session  # BROAD-CATCH: fail-open
        # Any failure to reach the corpus starts the cooldown, not only a timeout: a wrong DSN, a
        # revoked role and a stopped container all cost the same wall clock on every tool call,
        # and all of them are things the user fixes elsewhere rather than mid-session.
        _start_cooldown(options["cooldown_seconds"])
        return None
    _clear_cooldown()
    if not hits:
        return None
    return render(hits)


def pre_tool_use(payload: dict[str, Any]) -> int:
    """Entry point. Returns 0 always: this hook cannot fail a tool call, only decline to speak."""

    text = context_for(payload)
    if text:
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "additionalContext": text,
            }
        }))
    return 0


__all__ = [
    "MIN_QUERY_CHARS",
    "context_for",
    "payload_of",
    "pre_tool_use",
    "render",
    "search",
    "settings",
]
