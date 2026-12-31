"""Wire this machine's Claude Code into recall, so the next session uses it without being asked.

`recall setup` already scaffolds `CLAUDE.md` and `memory/`, which tells Claude *how* to use the
tools. It does not give Claude the tools. Everything between "the user installed recall" and
"Claude called `recall_search`" is currently a page of hand-edited JSON in
`docs/USING_WITH_CLAUDE.md`, and a step a user performs by hand is a step most users skip.

Two decisions here are load-bearing and were verified against the Claude Code documentation and
the 2.1.220 CLI rather than assumed:

**Local scope, and the reason is the corpus boundary rather than the approval gate.** A recall
server carries one `RECALL_TENANT` and one DSN. Registered at user scope it would load in every
project on the machine, so opening any unrelated checkout would put a server there that answers
about a corpus belonging to somewhere else. This project documents that as the worst failure
available here, precisely because it is not an error: it is a confident, well-formed answer about
the wrong repository. Local scope lives in the same `~/.claude.json` under
``projects[<dir>].mcpServers``, loads only in the project it was added to, and so matches the
boundary the tenant already implies.

Project scope is the one to avoid. It lives in `.mcp.json` inside the repository, which puts a DSN
somewhere it can be committed, and it is the only scope the approval prompt covers: "Claude Code
prompts for approval in interactive sessions before using project-scoped servers from `.mcp.json`
files."

⚠️ **Two things here are documentary rather than measured, and are recorded as such.** That local
scope sits outside the approval gate follows from the gate being about `.mcp.json` specifically,
and from the keys being named ``enabledMcpjsonServers``; no project on this machine carried a
local-scope entry to watch it work.

And what approval gates at all is unsettled. `docs/preregistrations/
2026-08-16-sessionstart-hook-mcp-ordering.md` established (#429, narrowed by #432) that **approval
is not necessary**: a session in a never-approved project received a full recall tool set. The
companion claim, that `resume` versus fresh `startup` is what separates the outcome, was
**withdrawn** by #432 once its two supporting rows turned out to be sessions that died on a 401
with empty tool deltas, which is an uninterpretable null rather than a measurement. So the state of
the art is one positive observation and an open question.

Nothing in this module depends on any of it having an answer, which is the point of choosing the
scope that raises neither question.

⚠️ A local entry is keyed by the project's path, so moving or renaming the project orphans it in
silence. Same shape as the memory store this project has already lost once to a directory rename.

**The hooks are what make it used rather than merely available.** Registering tools makes them
callable; a `SessionStart` hook that injects context makes them present in the first turn without
the user changing any habit. `SessionEnd` closes the loop by indexing what the session learned,
which is the difference between memory that compounds and memory that decays.

This module is the **installer** half only. The hooks it installs run out of `recall_hooks`, a
separate top-level package, because `recall/__init__.py` eagerly imports the calibration, evidence
and lineage modules and `python -m recall.anything` therefore costs about a second before any hook
code runs. That second would be charged to opening Claude, every time. The measurement and the
re-measure command are in `recall_hooks/__init__.py`.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

from recall.db_constants import DEFAULT_TABLE
from recall.dsn_security import redacted_dsn
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Callable, Mapping

from recall.atomic_write import atomic_write_bytes
from recall_hooks import (
    WRITE_TIME_CONNECTION_MODES,
    claude_config_home,
    config_path as hook_config_path,
    refresh_stats,
)

#: The MCP server name registered with the client. Also the name `claude mcp get` is probed with.
SERVER_NAME = "recall"

#: Hook handlers are identified for upgrade and uninstall by this string appearing in their
#: `args`. JSON has no comments, so the delimited-block trick used for `.env` and `CLAUDE.md` is
#: unavailable; matching on the module we invoke is both stable across versions and impossible to
#: collide with a hand-written hook that is not ours.
HOOK_MODULE = "recall_hooks"

#: A PreToolUse hook is on the critical path of EVERY tool call, so its timeout is a latency
#: budget rather than a safety net. Measured 2026-08-27: 0.14s when the payload is too short to
#: query, ~1.0s against a reachable corpus, 2.9s against an unreachable one. Five seconds leaves
#: room for a slow first connection without letting a wedged database stall a session; the
#: handler's own cooldown is what stops the unreachable case repeating on every call.
PRE_TOOL_USE_TIMEOUT_SECONDS = 5

#: A PostToolUseFailure hook runs only after a shell command failed, and the agent waits on it.
#: Measured 2026-10-23: 300.8 ms median for the whole process against a 30-entry index, of which
#: about 285 ms is interpreter and package import. Five seconds matches PreToolUse and leaves a
#: wide margin for a larger index without letting a stuck hook hold the session.
POST_TOOL_USE_FAILURE_TIMEOUT_SECONDS = 5

#: A session-start hook runs before the user's first turn, so its cost is felt every single time
#: Claude opens. The documented default timeout is 600 seconds, which for this event is a way to
#: make a broken database look like a hung client.
SESSION_START_TIMEOUT_SECONDS = 15

#: A UserPromptSubmit hook runs before every turn, between the user pressing enter and anything
#: happening. Measured 2026-08-31 against a 329-memo store: 320ms for a prompt too short to rank
#: and 754ms to read and rank the whole store, against a 305ms bare-interpreter floor. Ten seconds
#: is roughly thirteen times the measured cost, which leaves room for a much larger store while
#: still failing fast; the handler reads only local files, so there is no network to hang on.
USER_PROMPT_SUBMIT_TIMEOUT_SECONDS = 10

#: The commands that install the Claude Code plugin, exactly as `plugin/README.md` states them.
#: They are typed into Claude Code itself, not a shell, which is why the wizard prints them
#: rather than running them: there is nothing on this machine they could be executed against.
#: The plugin's id in Claude Code's plugin records.
PLUGIN_ID = "recall@re-call"

PLUGIN_INSTALL_LINES = (
    "/plugin marketplace add GiulioDER/RE-call",
    f"/plugin install {PLUGIN_ID}",
)

#: Where skills live in each of the two layouts this package is used from. A checkout has
#: `plugin/skills/` beside the package; a wheel carries a copy at `recall/_skills/`, force-included
#: by `[tool.hatch.build.targets.wheel.force-include]`.
#:
#: ⛔ Both, not one. `plugin/skills/` is where Claude Code's plugin loader looks and cannot move,
#: and a wheel does not ship `plugin/`, so a pip install used to reach NO skills at all and the
#: wizard could only print install lines. Discovering rather than naming is the other half: this
#: was a single hard-coded `SKILL_NAME` and adding a second skill silently installed neither it
#: nor any future one.
_SKILL_ROOTS = (
    Path(__file__).resolve().parent.parent / "plugin" / "skills",
    Path(__file__).resolve().parent / "_skills",
)

#: Written into every skill directory this installer fills, so a later install can tell its own
#: copy from a user's skill of the same name (`recall.wizard.wiring.install_client_extras`).
SKILL_MARKER = ".installed-by-recall"

#: Kept as the name of the first skill for callers and messages that predate there being two.
SKILL_NAME = "check-memory-before-acting"


def client_config_path() -> Path:
    """Where Claude Code keeps `.claude.json`, honouring `CLAUDE_CONFIG_DIR`.

    ⚠️ `recall.wizard.wiring.claude_config_path` returns `Path.home() / ".claude.json"`
    unconditionally, so on a machine where the user has set `CLAUDE_CONFIG_DIR` it names a file the
    client does not read. Registration would report success and write somewhere nothing looks.
    Reported to the wizard session, which owns that function; until it moves, the path is resolved
    here and passed in explicitly rather than left to the default.

    The unset case delegates, so there is still one definition of "the usual place".
    """
    raw = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if raw:
        return Path(raw).expanduser() / ".claude.json"
    from recall.wizard.client_config import claude_config_path

    return claude_config_path()


def settings_path() -> Path:
    return claude_config_home() / "settings.json"


def _redacted(dsn: str) -> str:
    """Use the shared safe presentation for URI and keyword connection strings."""
    return redacted_dsn(dsn)


# --------------------------------------------------------------------------------------------
# MCP registration
# --------------------------------------------------------------------------------------------


def _claude_cli() -> str | None:
    """The `claude` executable, or None. `shutil.which` honours PATHEXT, so `.cmd` is found."""
    return shutil.which("claude")


def claude_code_detected() -> bool:
    """Is there a Claude Code on this machine worth wiring up?

    Either signal alone is enough. The CLI can be absent while the desktop app is installed, and
    the config directory exists as soon as the client has run once, which on Windows is the common
    shape: an app that was installed without ever putting `claude` on PATH.
    """
    return _claude_cli() is not None or claude_config_home().is_dir()


def claude_plugin_installed(project_root: Path) -> bool:
    """Whether the RE-call plugin (`recall@re-call`) supplies hooks and skills in `project_root`.

    Only when an install of it covers this project (user scope, or a project or local scope whose
    `projectPath` is this project), `enabledPlugins` does not switch it off, and the bare
    `recall-hooks` its hooks run resolves. Otherwise the caller installs its own: a plugin that is
    off here, or whose command is not on PATH, runs no hook at all.
    """
    home = claude_config_home()
    try:
        document = json.loads((home / "plugins" / "installed_plugins.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    plugins = document.get("plugins") if isinstance(document, dict) else None
    entries = plugins.get(PLUGIN_ID) if isinstance(plugins, dict) else None
    if not isinstance(entries, list):
        return False
    root = project_root.resolve()

    for path in (root / ".claude" / "settings.local.json", root / ".claude" / "settings.json", settings_path()):
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            return False
        enabled = settings.get("enabledPlugins") if isinstance(settings, dict) else None
        value = enabled.get(PLUGIN_ID) if isinstance(enabled, dict) else None
        if isinstance(value, bool):
            if not value:
                return False
            break

    def covers(entry: object) -> bool:
        if not isinstance(entry, dict):
            return False
        if entry.get("scope") == "user":
            return True
        where = entry.get("projectPath")
        try:
            return isinstance(where, str) and Path(where).resolve() == root
        except (OSError, ValueError):
            return False

    return any(covers(entry) for entry in entries) and shutil.which("recall-hooks") is not None


def server_env(
    *,
    dsn: str,
    tenant: str,
    trust_mode: str,
    table: str = DEFAULT_TABLE,
    embedder: str = "",
    settings: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The environment the MCP server is launched with.

    `settings` carries the other choices `recall setup` made for this server (reranking, the
    reasoning arm, a cloud embedder's API key). The server never reads `.env`, so a choice left
    only there is a choice the server never sees (issues 1393, 1394). The DSN, tenant, trust mode
    and table are set after it, and so is the embedder when one is given, so a setting cannot
    redirect them.

    `RECALL_TRUST_MODE` is not optional at install time and leaving it out is the single most
    likely way for a correct installation to look broken. A client merges this block over its own
    environment, so the selected table and trust mode must be explicit. A fresh corpus is
    uncalibrated and bound to no generation, which a strict server correctly refuses with
    `INDEX_NOT_READY`. The
    user's first search would return nothing and they would conclude the product does not work.
    Set it, and say so in the UI: an uncalibrated corpus is the honest starting state and
    calibration is the upgrade, not a footnote.
    """
    env = {
        **(settings or {}),
        "RECALL_SERVING_DSN": dsn,
        "RECALL_TENANT": tenant,
        "RECALL_TRUST_MODE": trust_mode,
        "RECALL_TABLE": table or DEFAULT_TABLE,
        "RECALL_TRANSPORT": "stdio",
    }
    # ⚠️ **Emitted because three writers of this one server's env disagreed, and none was a
    # superset.** `recall/wizard/wiring.py` wrote DSN/EMBEDDER/TENANT, this function wrote
    # DSN/TENANT/TRUST_MODE, and `plugin.json` writes those three plus RECALL_TABLE. The measured
    # consequence: `recall setup` asks which embedder, writes it to `.env`, and registers a server
    # that carries none — and `recall_mcp.server` never calls `load_dotenv`, so it silently falls
    # back to fastembed. A width mismatch raises into a log the client does not show; a same-width
    # different model does not raise at all, which is this project's documented worst case.
    if embedder:
        env["RECALL_EMBEDDER"] = embedder
    return env


def register_mcp_server(
    *,
    dsn: str,
    tenant: str = "default",
    trust_mode: str = "development",
    table: str = DEFAULT_TABLE,
    embedder: str = "",
    settings: Mapping[str, str] | None = None,
    project_root: Path | None = None,
    python_executable: str | None = None,
    print_fn: Callable[..., None] = print,
) -> str:
    """Register the recall MCP server at local scope. Returns a short status for the caller.

    **This delegates. It used to carry its own writer and no longer does.** The mechanism is
    `recall.wizard.wiring.register_local_scope`, which the wizard already owned; this module kept a
    parallel implementation only for as long as that one was unmerged. Two implementations of a
    write into a user's client configuration is exactly the duplication this repository has paid
    for before, so the moment there was one to call, the copy went.

    What stays here is the decision and the reporting, which is all this layer ever had to
    contribute: one logical server for this project's tenant, and a printed record of the keys it
    landed under.

    Local scope, because a recall server carries one `RECALL_TENANT` and one DSN. At user scope it
    would follow the user into every unrelated checkout and answer about a corpus belonging to
    somewhere else, which is this project's documented worst case precisely because it never raises
    an error.
    """
    from recall.wizard.client_config import register_local_scope
    from recall.wizard.wiring_blocks import ServerBlock

    root = Path(project_root or Path.cwd()).resolve()
    # A one-element tuple rather than a scalar path into the mechanism. `register_local_scope`
    # takes blocks because a wizard run configures one server per servable tenant, and adding a
    # single-server door would be a second shape to keep working for one caller's convenience.
    blocks = (
        ServerBlock(
            name=SERVER_NAME,
            tenant=tenant,
            env=server_env(
                dsn=dsn,
                tenant=tenant,
                trust_mode=trust_mode,
                table=table,
                embedder=embedder,
                settings=settings,
            ),
            rationale=(
                "registered by `recall setup` for this project, at local scope so the tenant's "
                "corpus cannot be served into an unrelated checkout"
            ),
        ),
    )

    result = register_local_scope(
        blocks,
        project_root=root,
        config_path=client_config_path(),
        interpreter=python_executable or sys.executable,
    )

    if result.skipped_reason:
        print_fn(f"MCP server '{SERVER_NAME}' not registered: {result.skipped_reason}")
        return "skipped"
    if not result.registered:
        # Names already present that this install refused to overwrite. Repointing a working
        # install at another corpus silently is worse than declining to.
        for name, points_at in result.conflicts:
            print_fn(f"MCP server '{name}' already exists, left pointing at {points_at}.")
        return "already-registered"

    keys = ", ".join(result.project_keys) or str(root)
    print_fn(
        f"Registered MCP server '{SERVER_NAME}' at local scope, DSN {_redacted(dsn)}, "
        f"in {result.config_path} keyed to {keys}"
    )
    return "registered"


# --------------------------------------------------------------------------------------------
# The plugin, and the user-level skill
# --------------------------------------------------------------------------------------------


def plugin_skill_sources() -> dict[str, Path]:
    """``{skill name: its SKILL.md}``, from whichever layout this install has.

    Discovered, never enumerated. A hard-coded name installs exactly the skills somebody
    remembered to add to a list, and the failure is silent: the new skill simply never arrives and
    nothing reports it.

    The first root that yields anything wins, so a checkout's `plugin/skills/` shadows the packaged
    copy and an editable install tests what it is editing. An empty mapping is a legitimate state,
    not an error: it means neither layout is present, and the caller falls back to printing the
    plugin install lines.
    """
    for root in _SKILL_ROOTS:
        found = skills_under(root)
        if found:
            return found
    return {}


def skills_under(root: Path) -> dict[str, Path]:
    """``{skill name: its SKILL.md}`` for each skill folder directly under `root`."""
    return {path.parent.name: path for path in sorted(root.glob("*/SKILL.md")) if path.is_file()}


def plugin_skill_source() -> Path | None:
    """The first skill's `SKILL.md`, or None when no layout carries one.

    Retained for callers written when there was exactly one skill. New code should use
    `plugin_skill_sources`, which cannot silently install a subset.
    """
    return plugin_skill_sources().get(SKILL_NAME)


def user_skill_dir() -> Path:
    """Where Claude Code loads user-level skills from, honouring `CLAUDE_CONFIG_DIR`."""
    return claude_config_home() / "skills"


def install_user_skill(
    source: Path,
    *,
    name: str | None = None,
    root: Path | None = None,
    print_fn: Callable[..., None] = print,
) -> None:
    """Copy one skill into the user's skills directory, saying what actually happened.

    `root` is the skills directory to copy into: Claude Code's by default, Codex's for its own.

    The source argument identifies `SKILL.md`, but the installed artifact is the whole skill
    directory so relative references such as `references/tool-routing.md` remain loadable.

    `name` defaults to the source's own directory name rather than to a constant. Defaulting it to
    `SKILL_NAME` was safe while there was one skill and would silently write every skill over the
    first one now that there are two.

    User level rather than project level on purpose: the caller offered this as the alternative
    to installing the plugin, and a user-level skill is the only form that follows the user into
    projects where `recall setup` was never run.
    """
    skill_name = name or source.parent.name
    # Preserve the old failure contract: a missing or unreadable SKILL.md must report a failed
    # install rather than looking like an empty skill directory was installed successfully.
    source.read_bytes()
    source_dir = source.parent
    dest_dir = (root or user_skill_dir()) / skill_name
    dest = dest_dir / "SKILL.md"
    source_files = sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        # Skips the copy's own destination inside the source tree; not an access decision.
        # ast-grep-ignore: containment-via-confined
        and not path.is_relative_to(dest_dir)
    )
    if source_files and all(
        (dest_dir / path.relative_to(source_dir)).is_file()
        and (dest_dir / path.relative_to(source_dir)).read_bytes() == path.read_bytes()
        for path in source_files
    ):
        atomic_write_bytes(dest_dir / SKILL_MARKER, b"Installed by RE-call.\n")
        print_fn(f"The {skill_name} skill at {dest} is already current, left unchanged.")
        return
    replaced = dest.exists()
    for path in source_files:
        destination = dest_dir / path.relative_to(source_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(destination, path.read_bytes())
    atomic_write_bytes(dest_dir / SKILL_MARKER, b"Installed by RE-call.\n")
    verb = "Replaced" if replaced else "Installed"
    print_fn(f"{verb} the {skill_name} skill at {dest}. It loads in every project's sessions.")


def install_user_skills(
    sources: dict[str, Path] | None = None,
    *,
    root: Path | None = None,
    print_fn: Callable[..., None] = print,
) -> list[str]:
    """Install every discovered skill, and return the names that landed.

    One failing skill does not stop the others: each is independent, and a partial install where
    the caller is TOLD which part failed is better than none where the first error decides. The
    return value is what the caller reports, so a silent zero cannot read as success.
    """
    resolved = plugin_skill_sources() if sources is None else sources
    installed: list[str] = []
    for skill_name, source in sorted(resolved.items()):
        try:
            install_user_skill(source, name=skill_name, root=root, print_fn=print_fn)
        except Exception as exc:  # noqa: BLE001 - reported per skill, never fatal to the rest  # BROAD-CATCH: fail-open
            print_fn(f"Could not install the {skill_name} skill from {source}: {exc}")
            continue
        installed.append(skill_name)
    return installed


# --------------------------------------------------------------------------------------------
# Hooks
# --------------------------------------------------------------------------------------------


def hook_entries(python_executable: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """The hook groups this installer owns, keyed by event name.

    `args` rather than a single command string: an absolute interpreter path on Windows routinely
    contains a space, and passing it as `command` with the module appended would hand the client a
    string that a shell re-splits in the wrong place.
    """
    python_executable = python_executable or sys.executable
    return {
        "SessionStart": [_session_start_group(python_executable)],
        "PreCompact": [_pre_compact_group(python_executable)],
        "PreToolUse": [_pre_tool_use_group(python_executable)],
        "PostToolUseFailure": [_post_tool_use_failure_group(python_executable)],
        "UserPromptSubmit": [_user_prompt_submit_group(python_executable)],
        "SessionEnd": [_session_end_group(python_executable)],
    }


def _session_start_group(python_executable: str) -> dict[str, Any]:
    return {
        # Valid values: startup, resume, clear, compact, fork. `fork` is excluded: a fork
        # inherits its parent's context, so the digest is already in it.
        #
        # `compact` was excluded here too, on the reasoning that a compaction is
        # mid-conversation so re-injecting would "spend context to say what was already
        # said". That was wrong, and in the direction that matters: a compaction is
        # precisely the event that may have discarded the standing instruction, so after
        # one it has NOT already been said. This is the only moment the client offers to
        # put it back, since `PreCompact` and `PostCompact` support no `additionalContext`
        # of their own. Inference from the documented matcher, not a measurement: what a
        # compaction actually keeps has not been observed here.
        #
        # A matcher containing only letters, digits, `_`, `-`, spaces, `,` and `|` is read
        # as a list of exact strings, NOT as a regular expression. That is why these stay
        # alphabetic: adding a `.` or a `*` would silently move the whole matcher onto the
        # regex path, where it is tested unanchored and would match more events than named.
        "matcher": "startup|resume|clear|compact",
        "hooks": [
            {
                "type": "command",
                "command": python_executable,
                "args": ["-P", "-m", HOOK_MODULE, "session-start"],
                "timeout": SESSION_START_TIMEOUT_SECONDS,
                "statusMessage": "Recalling project memory",
            }
        ],
    }


# Compaction is the failure this product was built for: the moment a long session loses
# the detail behind its conclusions. Anything already written to `memory/` survives it, so
# this closes the write-to-searchable gap here rather than at `SessionEnd`, which can be
# hours away and is the wrong side of the turn that most needs the memo.
def _pre_compact_group(python_executable: str) -> dict[str, Any]:
    return {
        # Valid values: manual, auto. Both, because an auto compaction is the one the user
        # did not ask for and therefore the one whose context loss is unanticipated.
        "matcher": "manual|auto",
        "hooks": [
            {
                "type": "command",
                "command": python_executable,
                "args": ["-P", "-m", HOOK_MODULE, "pre-compact"],
                # Async, and never blocking. Exit code 2 on this event BLOCKS compaction,
                # which would let a memory tool wedge a session whose context window is
                # already full. Async also means a cold embedder cannot delay the
                # compaction the user is waiting on.
                "async": True,
                "statusMessage": "Saving memory before compaction",
            }
        ],
    }


# Injects the memos that match what the agent is ABOUT to write, on every write. It
# exists because an agent that must decide to search mostly does not: an explicit
# instruction to search first measured an adoption rate of 0.067, against 1.00 here.
#
# ⚠️ Its measured benefit is 6 rescues against 1 regression at p = 0.125 on a partial n,
# which is NOT significant. See `recall_hooks/write_time.py` and
# `docs/preregistrations/2026-08-27-write-time-hook.md`. It is a default by owner decision,
# not because the evidence reached the bar the pre-registration set.
#
# Synchronous, and it must be: `additionalContext` that arrives after the tool call has
# run is context the model never saw. That is why the handler's own guards (a cooldown
# after a failed connection, an early return below `min_chars`) matter more here than on
# any other event: this one is on the critical path of every tool call.
def _pre_tool_use_group(python_executable: str) -> dict[str, Any]:
    return {
        # Alphabetic, `|`-separated: a matcher of only letters, digits, `_`, `-`, spaces,
        # `,` and `|` is read as exact strings rather than as a regular expression, and
        # adding a `.` or `*` would silently move it onto the regex path.
        #
        # `PowerShell` is the shell tool on Windows without Git Bash, and a hook matching
        # only `Bash` never fires there. Write time ignores it (it reads `Bash` commands
        # only); general knowledge matches its command like any other shell's.
        "matcher": "Write|Edit|MultiEdit|NotebookEdit|Bash|BashOutput|PowerShell",
        "hooks": [
            {
                "type": "command",
                "command": python_executable,
                "args": ["-P", "-m", HOOK_MODULE, "pre-tool-use"],
                "timeout": PRE_TOOL_USE_TIMEOUT_SECONDS,
            }
        ],
    }


# General knowledge after a shell command FAILED: the error text is ranked against the
# operator's entries (see `recall_hooks/general_knowledge.py`). Without an index it injects
# no context, but still logs the signature when enabled. It fires only on a failure, so
# a command that succeeds never
# starts this interpreter. Synchronous, because `additionalContext` that arrives after the
# next turn has started is context the model never saw.
def _post_tool_use_failure_group(python_executable: str) -> dict[str, Any]:
    return {
        "matcher": "Bash|PowerShell",
        "hooks": [
            {
                "type": "command",
                "command": python_executable,
                "args": ["-P", "-m", HOOK_MODULE, "post-tool-use-failure"],
                "timeout": POST_TOOL_USE_FAILURE_TIMEOUT_SECONDS,
            }
        ],
    }


# Retrieval at the moment the user asks, which is the only event that carries a query AND
# still precedes every proposal in the turn. The write-time hook above fires on Write,
# Edit, Bash and BashOutput, by which point the plan is already drafted, so it cannot reach
# the failure this one targets: re-opening a decision the project already settled.
#
# ⚠️ Its benefit is UNMEASURED. No pre-registration and no A/B, and the write-time hook's
# numbers are not evidence for it: different event, different query shape, different
# mechanism. It ships on the argument that it reads local files for ~430ms of marginal
# cost once per turn, not on a result. See `recall_hooks/prompt_time.py`.
#
# ⛔ No matcher. UserPromptSubmit has no matchable dimension, and giving it one would move
# the whole entry onto a path the client evaluates differently.
def _user_prompt_submit_group(python_executable: str) -> dict[str, Any]:
    return {
        "hooks": [
            {
                "type": "command",
                "command": python_executable,
                "args": ["-P", "-m", HOOK_MODULE, "user-prompt-submit"],
                # Synchronous, like PreToolUse and for the same reason: additionalContext
                # that arrives after the turn has started is context the model never saw.
                "timeout": USER_PROMPT_SUBMIT_TIMEOUT_SECONDS,
                "statusMessage": "Searching project memory",
            }
        ],
    }


def _session_end_group(python_executable: str) -> dict[str, Any]:
    return {
        "matcher": "clear|resume|logout|prompt_input_exit|other",
        "hooks": [
            {
                "type": "command",
                "command": python_executable,
                "args": ["-P", "-m", HOOK_MODULE, "session-end"],
                # SessionEnd cannot block termination, so a synchronous index is a promise
                # the client is not obliged to keep. Async says so honestly, and the next
                # session's start reconciles anything that was cut short.
                "async": True,
                "statusMessage": "Indexing session into recall",
            }
        ],
    }


def _is_recall_handler(handler: dict[str, Any]) -> bool:
    if HOOK_MODULE in str(handler.get("command", "")):
        return True
    return any(HOOK_MODULE in str(arg) for arg in handler.get("args", []) or [])


def _strip_recall_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove our handlers from a user's hook list, preserving everything else.

    Handler-level rather than group-level, because a user may have added their own handler to the
    group we wrote. Dropping the whole group would delete their work; dropping our handler and
    leaving an empty group behind would accumulate noise, so empty groups go too.
    """
    kept: list[dict[str, Any]] = []
    for group in groups:
        handlers = [h for h in group.get("hooks", []) if not _is_recall_handler(h)]
        if not handlers:
            continue
        if len(handlers) == len(group.get("hooks", [])):
            kept.append(group)
        else:
            kept.append({**group, "hooks": handlers})
    return kept


def merge_hooks(
    settings: dict[str, Any],
    entries: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Merge our hook groups into a settings document, idempotently.

    Pure and side-effect free so the merge can be tested without a filesystem, and so a caller can
    diff the result before committing to it.
    """
    # Deep copy: the input is the caller's live config document, not ours to mutate.
    merged: dict[str, Any] = json.loads(json.dumps(settings))
    hooks: dict[str, Any] = merged.setdefault("hooks", {})
    for event, groups in entries.items():
        hooks[event] = [*_strip_recall_groups(list(hooks.get(event, []))), *groups]
    return merged


def install_hooks(
    *,
    dsn: str,
    tenant: str = "default",
    table: str = DEFAULT_TABLE,
    embedder: str = "fastembed",
    write_time: bool = True,
    write_time_connection_mode: str = "relay",
    project_root: Path | None = None,
    prompt_time: bool = True,
    python_executable: str | None = None,
    path: Path | None = None,
    memory_root: Path | None = None,
    server_env: Mapping[str, str] | None = None,
    print_fn: Callable[..., None] = print,
) -> None:
    """Write the hook config, then merge the hook entries into the client's settings.

    `write_time` controls the `PreToolUse` memo injection. It defaults to on, and the ENTRY is
    installed either way: the handler reads `write_time.enabled` from its own config, so turning
    it off is a config edit rather than a settings-file surgery the user has to repeat. That also
    means a user who disables it keeps a working `recall hooks upgrade`.

    Args:
        write_time_connection_mode: `relay` (the default) keeps one database connection per
            session. `cold` preserves the process-per-call path. Any other value is rejected so
            an installation cannot silently select a different latency and lifecycle contract.
        project_root: Project directory allowed to use this hook configuration. It defaults to
            the current working directory and is stored as an absolute path. ⛔ There is ONE hook
            config per machine, so this is not a per-project setting: installing in a second
            project rewrites it, and write-time retrieval then returns nothing in the first. The
            install prints the root for that reason.
    `write_time` controls the `PreToolUse` memo injection and `prompt_time` the `UserPromptSubmit`
    one. Both default to on, and both ENTRIES are installed either way: each handler reads its own
    `enabled` flag from the hook config, so turning one off is a config edit rather than a
    settings-file surgery the user has to repeat. That also means a user who disables one keeps a
    working `recall hooks upgrade`.
    """
    if write_time_connection_mode not in WRITE_TIME_CONNECTION_MODES:
        raise ValueError("write_time_connection_mode must be 'cold' or 'relay'")
    root = (project_root or Path.cwd()).resolve()
    target = path or settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    _write_hook_config(
        dsn=dsn,
        tenant=tenant,
        table=table,
        embedder=embedder,
        write_time=write_time,
        write_time_connection_mode=write_time_connection_mode,
        project_root=root,
        prompt_time=prompt_time,
        memory_root=memory_root,
        server_env=server_env,
    )

    settings: dict[str, Any] = {}
    if target.exists():
        raw = target.read_text(encoding="utf-8")
        settings = json.loads(raw) if raw.strip() else {}
        _backup(target)

    entries = hook_entries(python_executable)
    _write_json(target, merge_hooks(settings, entries))
    print_fn(f"Installed {', '.join(entries)} hooks in {target}")
    if write_time:
        # ⛔ Say which project the write-time hook is bound to, because there is exactly ONE hook
        # config for the machine and installing in a second project MOVES this root. The hook then
        # returns nothing for every event in the first project, silently and by design: it must
        # never speak up during a tool call. The install is the only moment where the change can be
        # stated, so it is stated here rather than left to be discovered.
        print_fn(
            f"Write-time memory search is bound to {root}. It is the only project it answers in, "
            "and installing in another one moves it."
        )


def _hook_lifecycle_lock(path: Path) -> AbstractContextManager[None]:
    from recall.wizard.config_lock import configuration_lock

    path.parent.mkdir(parents=True, exist_ok=True)
    # The lock name must survive removing or replacing the config, including a symlink.
    return configuration_lock(path.with_name(f".{path.name}.lifecycle"))


def uninstall(
    *,
    path: Path | None = None,
    project_root: Path | None = None,
    print_fn: Callable[..., None] = print,
) -> None:
    """Remove exactly what was added, and nothing else.

    An installer that writes into files shared with every project on the machine owes the user a
    removal that is precise rather than approximate.

    The server is removed by editing the client's configuration rather than by shelling out to
    `claude mcp remove`. Two reasons, both measured: the CLI's output cannot be decoded under the
    console codec on Windows and the failure is silent (see the wizard's notes and `#428`), and
    `--scope local` resolves which project it means from the working directory, so a removal run
    from the wrong place would report success and remove nothing.

    `recall.wizard.wiring` owns registration and exports `claude_config_path`, so the file is
    located the same way it was written. It has no inverse operation to call, which is why this one
    is written out rather than delegated.

    Raise `SystemExit` if relay shutdown could not be confirmed.
    """
    target = path or settings_path()
    if target.exists():
        raw = target.read_text(encoding="utf-8")
        settings: dict[str, Any] = json.loads(raw) if raw.strip() else {}
        hooks = settings.get("hooks", {})
        hooks_changed = False
        for event in list(hooks):
            groups = hooks.get(event, [])
            remaining: list[dict[str, Any]] = []
            for group in groups:
                if group.get("hooks"):
                    remaining.extend(_strip_recall_groups([group]))
                else:
                    remaining.append(group)
            if remaining == groups:
                continue
            hooks_changed = True
            if remaining:
                hooks[event] = remaining
            else:
                del hooks[event]
        if hooks_changed:
            if not hooks:
                settings.pop("hooks", None)
            _backup(target)
            _write_json(target, settings)
            print_fn(f"Removed recall hooks from {target}")

    try:
        from recall_hooks.relay import close_launch_admission, stop_all

        hook_config = hook_config_path()
        with _hook_lifecycle_lock(hook_config):
            relays_stopped = close_launch_admission(hook_config) and stop_all()
    except Exception:  # BROAD-CATCH: error-translation
        relays_stopped = False

    config_file = client_config_path()
    raw = config_file.read_text(encoding="utf-8") if config_file.exists() else ""
    document: dict[str, Any] = json.loads(raw) if raw.strip() else {}
    root = Path(project_root or Path.cwd()).resolve()
    removed: list[str] = []
    for key, entry in document.get("projects", {}).items():
        servers = entry.get("mcpServers") if isinstance(entry, dict) else None
        if not isinstance(servers, dict) or SERVER_NAME not in servers:
            continue
        # Resolved `Path` equality rather than a string compare, so every spelling of this project
        # that the client happens to hold is cleaned up, and a differently-cased directory on POSIX
        # is left alone.
        try:
            if Path(key).resolve() != root:
                continue
        except (OSError, ValueError):
            continue
        del servers[SERVER_NAME]
        if not servers:
            del entry["mcpServers"]
        removed.append(key)
    if removed:
        _backup(config_file)
        _write_json(config_file, document)
        print_fn(f"Removed MCP server '{SERVER_NAME}' from {len(removed)} key(s): " + ", ".join(removed))
    if not relays_stopped:
        raise SystemExit("recall: could not confirm all write-time relays stopped. Retry uninstall to check again.")


def hook_config_document(
    path: Path,
    *,
    dsn: str,
    tenant: str,
    embedder: str,
    table: str = "chunks",
    write_time: bool = True,
    write_time_connection_mode: str = "relay",
    project_root: Path | None = None,
    prompt_time: bool = True,
    memory_root: Path | None = None,
    server_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The hook config an installer writes to `path`, with the operator's switch carried forward.

    `memory_root` is the memo folder prompt-time search reads in this project, for an install whose
    memos are not in the client's own project memory directory (`recall setup --lite --memory`).
    `server_env` is the server's own settings (embedding profile, keys, route): the Codex launcher
    starts the plugin's server with them, and the session-end indexer embeds with them.

    Shared by the Claude Code and Codex installers, which feed the same `recall_hooks` readers:
    a key one of them leaves out (the Codex writer once omitted `project_root`) silently switches
    a feature off for that client, because the readers refuse a config without it.
    """
    config: dict[str, Any] = {
        "dsn": dsn,
        "tenant": tenant,
        "embedder": embedder,
        "table": table,
        "chunks": 0,
        "project_root": str((project_root or Path.cwd()).resolve()),
        # Written explicitly even when true, so the file SAYS what the session will do. An absent
        # block also means enabled (an upgraded config predating the feature should get it), and
        # the difference between "absent" and "absent because someone chose it" is exactly what a
        # user reads this file to find out.
        "write_time": {
            "enabled": bool(write_time),
            "connection_mode": (
                write_time_connection_mode
                if write_time_connection_mode in WRITE_TIME_CONNECTION_MODES
                else "cold"
            ),
        },
        # Same contract as `write_time`, and it is worth stating why both blocks exist rather than
        # one switch: they answer different questions from different text, so a user who finds one
        # useful and the other noisy needs to be able to say so. `write_time` queries the corpus
        # over the network with the draft; `prompt_time` reads local memo files with the prompt.
        "prompt_time": {"enabled": bool(prompt_time)},
    }
    if memory_root is not None:
        config["memory_root"] = str(memory_root.resolve())
    if server_env:
        config["server_env"] = dict(server_env)
    # The `general_knowledge` block is the operator's, not the installer's: no install option sets
    # it, and an absent block means ENABLED, so rewriting the file without it would turn an explicit
    # `enabled: false` back on at the next install or upgrade. Carry it forward exactly as found
    # (even malformed, since a malformed block also means off). A missing file carries nothing.
    #
    # A file that EXISTS but cannot be read or parsed, or is not an object, is read by the hook as
    # general knowledge OFF (only a missing file means the enabled default). Rewriting it clean
    # without a block would switch injection on, so that state is written down explicitly instead.
    previous: Any = None
    unreadable = False
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        previous = None
    except (OSError, ValueError, RecursionError):
        unreadable = True
    tuning = previous.get("prompt_time") if isinstance(previous, dict) else None
    if isinstance(tuning, dict):
        config["prompt_time"] = {**tuning, "enabled": bool(prompt_time)}
    if isinstance(previous, dict) and "general_knowledge" in previous:
        config["general_knowledge"] = previous["general_knowledge"]
    elif unreadable or (previous is not None and not isinstance(previous, dict)):
        config["general_knowledge"] = {"enabled": False}
    return config


def _write_hook_config(
    *,
    dsn: str,
    tenant: str,
    embedder: str,
    table: str = "chunks",
    write_time: bool = True,
    write_time_connection_mode: str = "relay",
    project_root: Path | None = None,
    prompt_time: bool = True,
    memory_root: Path | None = None,
    server_env: Mapping[str, str] | None = None,
) -> None:
    from recall.file_lock import DEFAULT_LOCK_WAIT_S
    from recall_hooks.config import config_write_lock

    path = hook_config_path()
    with _hook_lifecycle_lock(path), config_write_lock(path, timeout_s=DEFAULT_LOCK_WAIT_S) as acquired:
        if not acquired:
            raise OSError(f"hook configuration is busy: {path}")
        config = hook_config_document(
            path,
            dsn=dsn,
            tenant=tenant,
            embedder=embedder,
            table=table,
            write_time=write_time,
            write_time_connection_mode=write_time_connection_mode,
            project_root=project_root,
            prompt_time=prompt_time,
            memory_root=memory_root,
            server_env=server_env,
        )
        _write_json(path, config, private=True)
    # Seed the cached count now, so the very first session start has a real number to report
    # rather than staying silent until a session has ended. Failure here is a zero, not an error:
    # `refresh_stats` swallows an unreachable database on purpose.
    refresh_stats(config)


def _backup(path: Path) -> Path:
    """Copy a file the client owns before editing it, into a file this call creates.

    The name comes from the uninstaller's `_backup_path`, so the timestamped backups share one
    scheme; a same-second name used to be skipped, leaving a second edit with no backup.

    ⛔ Created with `O_EXCL | O_NOFOLLOW` at 0600, as the uninstaller writes its backup of the same
    `~/.claude.json`: that file carries the client's bearer tokens, and `copy2` followed a symlink
    planted at the predictable name, overwrote `_backup_path`'s reusable `.last` fallback and
    created the copy at the umask default. A name already taken raises, so the edit it protects
    does not go ahead without a backup.
    """
    from recall.wizard.client_config import _backup_path

    backup = _backup_path(path)
    content = path.read_bytes()
    flags = (
        os.O_WRONLY | os.O_CREAT | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    )
    descriptor = os.open(backup, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
    except BaseException:
        backup.unlink(missing_ok=True)
        raise
    return backup


def _write_json(path: Path, document: dict[str, Any], *, private: bool = False) -> None:
    payload = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    atomic_write_bytes(path, payload.encode("utf-8"), private=private)
