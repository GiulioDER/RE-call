"""Turn a finished install into the three MCP servers that serve it, and refuse to lie about them.

The MCP registration is the artifact that decides whether any of the preceding work is reachable.
Every variable below is set in the server's OWN `env` block rather than left to the operator's
shell, because the client's environment is not that shell: a corpus that searches correctly from
the terminal answered `INDEX_NOT_READY` through the client for exactly that reason. That per-block
isolation is also what lets one machine serve `docs` in production mode and `memory` in development
mode at the same time.

🔁 Corrected 2026-10-08: this said "a stdio server launched with an explicit `env` inherits
nothing". Measured that day, Claude Code 2.1.238 and 2.1.293 lay the block OVER the client's own
environment, in local scope, with `--mcp-config` and with `--bare`. A launch that does replace it is
still possible (another client, an older build, a `subprocess` with `env=`), which is what
`server_os_env` is for.

**The rule this module exists to enforce: a server block is only written for a tenant that can
actually answer.** Three cases, and they are not interchangeable:

* **Certified and promoted** → `RECALL_ENV=production` with strict trust. The runtime route is what
  selects `GenerationStore`: `RECALL_INDEX_MODE=generation`, which the block pins, or the
  `RECALL_ENV=production` default when that is unset (`recall.runtime_route.resolve_runtime_route`,
  read by the `generation_mode` branch in `recall_mcp.server`). So a calibrated generation is only
  reached through that route, and the published calibration is what makes strict trust answerable.

* **Degraded with a predecessor still serving** → production, but development trust, and the block
  carries a note saying the generation just built is NOT the one serving. Relaxing trust here is a
  judgement about a calibration that no longer matches the corpus on disk, not about the older
  generation being broken.

* **Degraded with nothing serving** → **no block at all.** This is the case worth stating, because
  it is the one a wizard gets wrong. The generation was deliberately not promoted, so under
  `RECALL_ENV=production` the tenant has no active generation and `GenerationStore.snapshot` raises
  `NoActiveGeneration` from OUTSIDE `trusted_search`'s try block: the caller gets a raw exception
  with no failure code and no advice. Writing `RECALL_TRUST_MODE=development` does not fix it, and
  it is tempting to think it would, because the failure is upstream of the trust gate entirely.
  A configured server that raises on every query is worse than an absent one, which at least says
  what is missing.

An uncalibrated corpus (`memory`) gets development trust and `RECALL_ENV=development`, because its rows live
in the legacy `chunks` table that only `PgVectorStore` reads, and production mode routes past it.

⚠️ **Docker autostart is deliberately not done here.** Making a container start on login is a change
to the machine, not to the project: on Windows it is a Docker Desktop setting, and a driver that
silently edits it would be modifying system configuration the operator did not ask about. The report
names the container instead.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from recall.db_constants import DEFAULT_TABLE
from recall.wizard.config_lock import configuration_lock

from .wiring_blocks import (
    ServerBlock as ServerBlock,
    UnservableTenant as UnservableTenant,
    _generation_block as _generation_block,
    _legacy_block as _legacy_block,
    server_blocks as server_blocks,
)
from .wiring_ownership import (
    _describe_owner as _describe_owner,
    _project_keys as _project_keys,
    _resolves_to as _resolves_to,
    _written_by_this_project as _written_by_this_project,
    registered_server_dsn as registered_server_dsn,
)

__all__ = [
    "ServerBlock",
    "SmokeResult",
    "UnservableTenant",
    "LocalScopeRegistration",
    "SERVER_OS_ENV",
    "claude_config_path",
    "install_client_extras",
    "mcp_config",
    "register_local_scope",
    "server_blocks",
    "server_os_env",
    "write_project_files",
    "write_runtime_profile",
]


@dataclass(frozen=True)
class SmokeResult:
    """One query put through one configured server, and what came back.

    **A raise is the failure; an abstention is not.** That distinction is the whole design. Abstaining
    is a trust decision the gate is entitled to make, and a smoke test that treated it as broken
    would fail on a server behaving correctly. What must never happen is an exception, because that
    means the block cannot serve at all: a wrong `RECALL_ENV` reads a table the build never wrote to,
    and a tenant with no active generation raises `NoActiveGeneration` from outside the trust gate.

    So this exists to check the reasoning in `server_blocks` against the database rather than trust
    it. If that reasoning is ever wrong about which tenants are servable, `error` is where it shows.
    """

    tenant: str
    #: The query actually used, drawn from the tenant's own indexed text so a hit is possible at all.
    query: str
    hits: int
    abstained: bool
    trust_state: str
    failure_code: str | None
    #: Set only when the search RAISED. Non-None means this server cannot answer.
    error: str | None = None
    #: True when the tenant has no rows to draw a query from. Expected for a fresh `memory`.
    empty: bool = False

    @property
    def answered(self) -> bool:
        """Reached the trust gate without raising. Abstaining still counts as answering."""
        return self.error is None and not self.empty


#: What a server needs from the OS when a client starts it with ONLY its registered `env`.
#:
#: Measured 2026-10-08 on Windows by starting `python -m recall_mcp.server` with the `RECALL_*`
#: variables alone: without APPDATA, Python cannot find the user site-packages and the server dies on
#: `No module named 'anyio'`; with APPDATA but without SystemRoot, Windows sockets fail with
#: `WinError 10106`. Both messages read as a broken install. The temp, cache and home variables are
#: where a local embedding model and the embedding cache live.
#:
#: Current Claude Code MERGES the block over its own environment (measured the same day, 2.1.238 and
#: 2.1.293), so there these are the values the server would have inherited anyway, frozen at install
#: time. They are written for a launch that does replace: another client, an older build, or a
#: harness that copies the entry into a `subprocess` with `env=`.
#:
#: PATH is deliberately NOT here: the server runs no programs, and a PATH frozen at install time
#: goes stale when the user installs or upgrades anything.
SERVER_OS_ENV: tuple[str, ...] = (
    "APPDATA",
    "LOCALAPPDATA",
    "SystemRoot",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
)


def server_os_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The variables in `SERVER_OS_ENV` that are set, plus `PYTHONSAFEPATH=1`.

    `PYTHONSAFEPATH=1` keeps the working directory off `sys.path`. A client starts the server in the
    SESSION's directory rather than the entry's `cwd`, and a project that holds its own `recall/`
    package would otherwise shadow the installed one (measured 2026-08-22 in a benchmark sandbox:
    `No module named 'recall.calibration'`).

    The one list for every installer that registers a server, the wizard here and `recall setup
    --lite` alike, so the two cannot drift apart.
    """
    source = os.environ if environ is None else environ
    found = {name: source[name] for name in SERVER_OS_ENV if source.get(name)}
    return {**found, "PYTHONSAFEPATH": "1"}


def mcp_config(
    blocks: tuple[ServerBlock, ...], *, project_root: Path, interpreter: str | None = None
) -> dict[str, object]:
    """The `.mcp.json` document, in the shape a working configuration already uses.

    ⚠️ **The interpreter is an ABSOLUTE path, not the word `python`.** A bare `python` resolves
    against whatever PATH the CLIENT has, which is not the environment recall was installed into.
    On Windows it routinely resolves to the Microsoft Store stub, which opens the Store instead of
    running anything, and the user sees a server that will not start with no cause named. Captured
    from `sys.executable` at install time, which is the executable that has `recall_mcp` available.
    The frozen installer exposes its own stdio mode because it cannot interpret Python's `-m`.

    `args` stays a list so a path containing spaces — `C:\\Program Files\\...` — is never re-split
    by a shell.

    The OS passthrough from `server_os_env` is added HERE, the one place that renders a host
    launch, and not to `ServerBlock.env`: that dict also becomes the environment of the Docker
    stack's Linux containers (`headless.py` hands it to `StackSpec`), where a Windows APPDATA means
    nothing, and the install report prints it. A block's own value wins a collision, except that
    the host launch pins the transport to match its declared stdio type.
    """
    # PYTHONSAFEPATH=1 in `server_os_env()` keeps the session's directory off sys.path.
    # ast-grep-ignore: python-module-run-with-safe-path
    args = ["-m", "recall_mcp.server"]
    if not interpreter and getattr(sys, "frozen", False):
        args = ["--mcp-stdio"]
    return {
        "mcpServers": {
            block.name: {
                "type": "stdio",
                "command": interpreter or sys.executable,
                "args": args.copy(),
                "cwd": str(project_root),
                "env": {**server_os_env(), **block.env, "RECALL_TRANSPORT": "stdio"},
            }
            for block in blocks
        }
    }


def _managed_env_values(path: Path) -> dict[str, str]:
    """The `KEY=VALUE` pairs inside `path`'s managed `recall setup` block, in file order."""
    from recall._env import _unquote
    from recall.setup import SETUP_BEGIN, SETUP_END

    if not path.exists():
        return {}
    values: dict[str, str] = {}
    inside = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line == SETUP_BEGIN:
            inside = True
        elif line == SETUP_END:
            break
        elif inside:
            key, sep, value = line.partition("=")
            if sep and key.strip() and not key.lstrip().startswith("#"):
                values[key.strip()] = _unquote(value)
    return values


def is_frozen_mcp_launcher(command: str, args: object) -> bool:
    """Recognize the stdio command emitted by the first-party Windows bundle."""
    name = PureWindowsPath(command.strip('"')).stem.casefold()
    return name == "recall-install" and isinstance(args, (list, tuple)) and tuple(args) == ("--mcp-stdio",)


def _protect_project_env(path: Path) -> Path | None:
    """Refuse unsafe Git destinations before writing machine-local settings."""
    from recall._env import refuse_current_directory_executables
    from recall.codex import _git, _git_tracked

    root = path.parent.resolve()
    if not any((folder / ".git").exists() for folder in (root, *root.parents)):
        return None

    refuse_current_directory_executables()
    tracked = _git_tracked(root, path.name)
    if tracked == 0:
        raise ValueError(f"{path} is tracked by Git; project settings were not written")
    if tracked != 1:
        raise ValueError(f"Git could not verify the tracking status of {path}")

    ignored = _git(root, "check-ignore", "-q", "--", path.name)
    if ignored == 0:
        return None
    if ignored != 1:
        raise ValueError(f"Git could not verify the ignore status of {path}")

    ignore = root / ".gitignore"
    if ignore.is_symlink():
        raise ValueError(f"{ignore} is a symbolic link; project settings were not written")
    existing = ignore.read_bytes() if ignore.exists() else b""
    separator = b"" if not existing or existing.endswith(b"\n") else b"\n"
    with ignore.open("ab") as handle:
        handle.write(separator + path.name.encode("utf-8") + b"\n")
    if _git(root, "check-ignore", "-q", "--", path.name) != 0:
        raise ValueError(f"{path} is still visible to Git; project settings were not written")
    return ignore


def _private_client_config_problem(target: Path, backup: Path) -> str | None:
    """Check user-selected Claude configuration paths that resolve inside a worktree."""
    from recall._env import refuse_current_directory_executables
    from recall.codex import _git, _git_tracked

    root = target.parent.resolve()
    if not any((folder / ".git").exists() for folder in (root, *root.parents)):
        return None
    refuse_current_directory_executables()
    for path in (target, backup):
        if _git_tracked(root, path.name) != 1 or _git(root, "check-ignore", "-q", "--", path.name) != 0:
            return f"Git could not confirm that {path} is untracked and ignored; left Claude Code config untouched"
    return None


def write_project_files(
    *,
    project_root: Path,
    dsn: str,
    embedder: str,
    memory_dir: Path,
    rescue_env: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    """Write `.env`, the `CLAUDE.md` block and, when absent, `MEMORY.md`, returning what was touched.

    Every one of these reuses `recall.setup`'s writers rather than reimplementing them, and that
    matters for a specific reason: `.env` and `CLAUDE.md` are BLOCK-scoped, delimited by begin/end
    markers, so they update an operator's existing file instead of replacing it. A wizard that
    overwrote a project's `CLAUDE.md` would destroy work no installer has any business touching.
    `MEMORY.md` has no markers: it is created in `memory_dir`, the memory folder, only when it is
    absent, and an existing one is never rewritten.

    `.env` can hold credentials. Inside a Git work tree the shared writer checks its tracked
    and effective ignore status before updating it.

    `.env` carries the serving DSN and embedder for the CLI, not for the MCP servers. The servers get
    their variables in their own `env` blocks, because the client's environment is not the shell
    that read `.env`, so `.env` alone would leave them on defaults. `rescue_env` is the exception
    that proves it: the atomic rescue settings go into `.env` as well, so a `recall generation
    promote` run in the project builds the artifact its server will need (`recall.generation_rescue`).
    They are replaced on every run, so a tenant this run left off does not stay on from an earlier one.

    **`project_root` is created if it is absent, and exactly one level of it.** Nothing else creates
    it: the directory used to appear as a side effect of the deleted `write_mcp_config`, which did
    `path.parent.mkdir(parents=True, exist_ok=True)` on its way to writing `project_root/.mcp.json`,
    and when `03456359` moved registration to local scope in `~/.claude.json` that incidental mkdir
    went with it. What was left is this function opening `.env` for writing inside a directory that
    may not exist, at the END of an install, after every corpus is built, calibrated, promoted and
    registered. In CI that read as `could not write .../project/.env: No such file or directory`
    with the whole install already paid for.

    `parents=False` is the deliberate half. A missing LEAF is an ordinary first install: the user
    named a project directory and this is the thing that makes it. A missing PARENT is a mistyped
    path, and `recall.wizard.headless.load_config` refuses that by name before anything is built,
    which is where a cheap check belongs. Passing `parents=True` here would quietly manufacture the
    tree the reader already decided not to, and would do it thirty minutes too late to be useful.
    """
    from recall.rescue_build import CLI_RESCUE_KEYS
    from recall.setup import _update_env_block, scaffold_claude_md, scaffold_memory_index

    # `exist_ok=True` covers the re-run and the ordinary case of an existing project. It does NOT
    # swallow a file sitting at this path: `mkdir` only suppresses `FileExistsError` for a
    # directory, so a root that is a file still raises here rather than being written into.
    project_root.mkdir(exist_ok=True)

    written: list[Path] = []

    env_path = project_root / ".env"
    # `_update_env_block` rebuilds the whole managed block from the keys it is given, and
    # `recall setup` keeps provider API keys, RECALL_RERANK and more in that same block (setups
    # before 0.16.0 also wrote RECALL_CALIBRATION there). Passing only the two keys the wizard
    # owns deleted all of them without a backup.
    managed = _managed_env_values(env_path)
    for key in CLI_RESCUE_KEYS:
        managed.pop(key, None)
    ignore = _update_env_block(
        env_path,
        {**managed, **(rescue_env or {}), "RECALL_DSN": dsn, "RECALL_EMBEDDER": embedder},
    )
    written.append(env_path)
    if ignore is not None:
        written.append(ignore)

    claude_md = project_root / "CLAUDE.md"
    scaffold_claude_md(claude_md)
    written.append(claude_md)

    if scaffold_memory_index(memory_dir):
        written.append(memory_dir / "MEMORY.md")

    return tuple(written)


def write_runtime_profile(
    *,
    compose_path: Path,
    project: str,
    compose_project: str,
    shared_profile: str = "user",
    path: Path | None = None,
) -> Path:
    """Write `runtime.json`, the handoff from the wizard to the desktop UI.

    **`recall.desktop.profiles.save_profile` existed with ZERO callers.** `main.py` reads the file
    and, finding none, falls back to `RuntimeProfile(mode=DOCKER, compose_file=
    "docker-compose.desktop.yml")` — a RELATIVE path resolved against the process working directory,
    so Docker mode worked only when the app happened to be launched from the repository root. The
    wizard is the missing writer, and it writes an ABSOLUTE path.

    This is also what decides which projects the UI offers. Verified by constructing the real
    window offscreen: it makes no runtime calls at all on startup, and its scope selector is built
    from the PROFILE rather than from `list_tenants`. So what is written here is what the user sees.

    `default_tenant` is the project SCOPE (`myapp`), not a full tenant (`myapp-docs`). The UI
    appends the corpus kind itself in `SourceSelection.physical_tenant`, and handing it a complete
    tenant would produce `myapp-docs-docs`.

    Imported lazily, and reachable without PySide6: the desktop extra may not be installed at the
    moment the wizard runs, and refusing to record the configuration because the GUI is absent
    would make the install order matter for no reason.
    """
    from recall.desktop.models import RuntimeMode, RuntimeProfile
    from recall.desktop.profiles import load_profile, save_profile

    previous = load_profile(path)
    profile = RuntimeProfile(
        mode=RuntimeMode.DOCKER,
        compose_file=str(compose_path),
        compose_project=compose_project,
        default_tenant=project,
        shared_profile=shared_profile,
        update_enabled=previous.update_enabled if previous is not None else True,
    )
    return save_profile(profile, path)


#: The environment variable Claude Code uses to relocate the directory it writes config into.
#:
#: ⚠️ **Undocumented, and real.** It appears in neither `code.claude.com/docs/en/settings` nor the
#: CLI reference (both checked 2026-08-20). The installed client binary contains it beside its own
#: advice, "Use `CLAUDE_CONFIG_DIR=/tmp` for ephemeral local writes with external mirroring", and
#: the client demonstrably honours it: see `claude_config_path` for the measurement.
CLAUDE_CONFIG_DIR = "CLAUDE_CONFIG_DIR"


def claude_config_path() -> Path:
    """Claude Code's own configuration. Not recall's, which is why it is touched so carefully.

    ⛔ **This used to be `Path.home() / ".claude.json"` unconditionally**, which on a machine where
    the user has relocated the config names a file the client never reads. Registration would write
    it, return a populated `LocalScopeRegistration`, and report success, while nothing the client
    loads had changed — the silent-nothing failure this whole change exists to remove, reintroduced
    at its own default. Reported by the user-acquisition session, which hit it end to end after
    swapping onto this function; six of their tests passed through the bug, because every one of
    them substitutes this collaborator and so can only assert that it was called, not that it was
    called correctly.

    **The variable is undocumented; the layout is MEASURED.** Those are separate claims and the
    first version of this note ran them together as "inferred".

    Undocumented: it appears in neither `code.claude.com/docs/en/settings` nor the CLI reference
    (2026-08-20), and the settings page says `.claude.json` lives at `~/.claude.json`, a SIBLING of
    `~/.claude/`, with nothing about relocation. So the documented layout argues AGAINST what this
    function does, which is why it is worth writing down.

    Measured: seed both candidate layouts with distinctly named user-scope servers, point
    `CLAUDE_CONFIG_DIR` at a temporary directory, and ask the client what it can see.

        saw INSIDE probe  : True     <- .claude.json inside the configured directory
        saw SIBLING probe : False    <- .claude.json beside it, the documented home layout

    Run twice on 2026-08-20, once by the user-acquisition session and once here, independently. That
    is the client's own behaviour rather than a reading of a help string, and it is what a claim
    with a silent failure mode needs. ⚠️ Filter such a probe by the PROBE NAMES: a project-scoped
    `.mcp.json` in the working directory is read whatever the config dir is, and would otherwise
    look like a positive.
    """
    configured = os.environ.get(CLAUDE_CONFIG_DIR, "").strip()
    if configured:
        return Path(configured).expanduser() / ".claude.json"
    return Path.home() / ".claude.json"


@dataclass(frozen=True)
class LocalScopeRegistration:
    """What was written into the client's LOCAL-scope server list, and what was refused."""

    config_path: Path
    #: The `projects` keys the servers were written under. Usually one. Reported because the entry
    #: is keyed by PATH, so moving or renaming the project orphans it with no error: the same shape
    #: as the memory-store forking this project has already been bitten by.
    project_keys: tuple[str, ...] = ()
    registered: tuple[str, ...] = ()
    #: Names already present that this install did NOT overwrite, with what they point at. A second
    #: install under the same project name is the reachable case, and silently replacing the first
    #: one's servers would repoint a working install at another corpus.
    conflicts: tuple[tuple[str, str], ...] = ()
    skipped_reason: str = ""

    @property
    def recorded(self) -> bool:
        return bool(self.registered)


def register_local_scope(
    blocks: tuple[ServerBlock, ...],
    *,
    project_root: Path,
    config_path: Path | None = None,
    interpreter: str | None = None,
) -> LocalScopeRegistration:
    """Register the servers at LOCAL scope: this project only, and no approval prompt.

    **Why not project scope, which is what this wrote first.** Claude Code gates project-scoped
    `.mcp.json`: it prompts for approval in an interactive session, and until the user answers, the
    tools are silently absent — no error, nothing naming the cause. Measured on this machine, 2 of
    310 tracked projects had any approval recorded, neither created by the wizard. For the audience
    this installer exists for, a first-run user who is not a Claude Code expert, an invisible gate
    between "the installer said it worked" and "the tools are there" is the whole product failing.

    **And why not USER scope, which is what this wrote second.** User scope also skips the prompt,
    but it is the only scope that loads in EVERY project on the machine, and `server_blocks` emits
    one server per tenant with `RECALL_TENANT` baked into each. All three would then load in every
    unrelated checkout the user opens and answer confidently about a corpus that is not the
    repository they are in. That is the corpus-boundary failure this project documents as the worst
    kind available: not an error, a well-formed answer about the wrong repository. Local scope is
    per-project by construction, which matches how the blocks are already built: one `project_root`,
    one DSN, one tenant each.

    ⚠️ **The wizard must therefore NOT also write `.mcp.json`.** Precedence is local, then project,
    then user, and entries are NOT merged: local wins over a project file in the same directory, so
    a `.mcp.json` would be dead weight that still has to be trusted, explained and kept in step.

    ⚠️ **The approval sentence is about `.mcp.json` specifically**, which is also why the client's
    keys are named `enabledMcpjsonServers` / `disabledMcpjsonServers`. Local scope is not that file
    and is outside the gate. That reading is documentary rather than measured: no project on this
    machine carried a local-scope entry to observe, and an interactive session is the only place the
    difference shows.

    **Collisions are refused, not overwritten.** Server names are `{project}-{kind}`, so a second
    install using the same project name would silently repoint the first install's servers at a
    different corpus. That is a data-visibility change the user never asked for, so a name already
    present and not ours is reported and left alone; the remedy is a distinct `project` in the
    config.

    Written by merging directly rather than shelling out to `claude mcp add`. The CLI is the
    schema's owner and would be preferable, but it is frequently absent from PATH on Windows (the
    app installs without it), and its output does not decode under the console's default codec
    there — measured: `UnicodeDecodeError: 'charmap' codec can't decode byte 0x8f`. Depending on it
    would make the install fail on the platform this wizard is for. The merge touches one key, backs
    up first, and writes atomically.
    """
    target = config_path or claude_config_path()
    if not blocks:
        return LocalScopeRegistration(config_path=target, skipped_reason="no servers to register")

    target = target.resolve()
    if not target.parent.is_dir():
        return LocalScopeRegistration(
            config_path=target, skipped_reason=f"no Claude Code config at {target}"
        )
    with ExitStack() as locks:
        try:
            locks.enter_context(configuration_lock(target))
        except OSError as exc:
            return LocalScopeRegistration(
                config_path=target, skipped_reason=f"cannot lock Claude Code config at {target}: {exc}"
            )
        return _register_local_scope_locked(
            blocks, project_root=project_root, target=target, interpreter=interpreter
        )


def _register_local_scope_locked(
    blocks: tuple[ServerBlock, ...], *, project_root: Path, target: Path,
    interpreter: str | None,
) -> LocalScopeRegistration:
    try:
        raw = target.read_text(encoding="utf-8")
        document = json.loads(raw)
    except OSError as exc:
        return LocalScopeRegistration(
            config_path=target,
            skipped_reason=f"no Claude Code config at {target} ({exc.strerror or exc})",
        )
    except ValueError as exc:
        return LocalScopeRegistration(
            config_path=target,
            skipped_reason=f"{target} is not readable JSON ({exc}); left untouched",
        )
    if not isinstance(document, dict):
        return LocalScopeRegistration(
            config_path=target, skipped_reason=f"{target} is not a JSON object"
        )

    projects = document.get("projects")
    if not isinstance(projects, dict):
        projects = {}
        document["projects"] = projects
    keys = _project_keys(projects, project_root)

    incoming = mcp_config(blocks, project_root=project_root, interpreter=interpreter)["mcpServers"]
    assert isinstance(incoming, dict)

    registered: list[str] = []
    conflicts: list[tuple[str, str]] = []
    for key in keys:
        entry = projects.get(key)
        if not isinstance(entry, dict):
            entry = {}
            projects[key] = entry
        servers = entry.get("mcpServers")
        merged = dict(servers) if isinstance(servers, dict) else {}
        for name, definition in incoming.items():
            existing = merged.get(name)
            if existing is not None and not _written_by_this_project(existing, project_root):
                if (name, _describe_owner(existing)) not in conflicts:
                    conflicts.append((name, _describe_owner(existing)))
                continue
            merged[name] = definition
            if name not in registered:
                registered.append(name)
        entry["mcpServers"] = merged

    if not registered:
        return LocalScopeRegistration(
            config_path=target,
            project_keys=tuple(keys),
            conflicts=tuple(conflicts),
            skipped_reason="every server name is already taken by something else in this project",
        )

    backup = target.with_name(target.name + ".recall-backup")
    if backup.is_symlink():
        return LocalScopeRegistration(
            config_path=target,
            project_keys=tuple(keys),
            conflicts=tuple(conflicts),
            skipped_reason="cannot write private Claude Code configuration: the backup is a symlink",
        )
    # ⛔ The fixed name is the copy from BEFORE recall was ever registered, which is what uninstall
    # documents it to be, so it is written once. A re-run, or a second project's registration, gets
    # a backup of its own under a name never reused, the one uninstall uses for its own backups.
    if backup.exists():
        from recall.wizard.uninstall import _backup_path

        backup = _backup_path(target)
    if problem := _private_client_config_problem(target, backup):
        return LocalScopeRegistration(config_path=target, skipped_reason=problem)
    # Preserve the protected body's I/O exception contract; only lock acquisition
    # failures and the explicit unsafe-backup refusal produce skip results.
    _write_private_configuration(backup, raw)
    _write_private_configuration(target, json.dumps(document, indent=2) + "\n")
    return LocalScopeRegistration(
        config_path=target,
        project_keys=tuple(keys),
        registered=tuple(registered),
        conflicts=tuple(conflicts),
    )


def _hooks_left_alone(path: Path, project_root: Path) -> str | None:
    """Why the hook config at `path` must not be rewritten for this project; None when it may be.

    There is one hook config per client per machine. An install that rewrote another project's
    would switch that project's hooks off with no message there, so it is left alone and reported.
    """
    from recall_hooks import hosted_mode

    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return f"hooks left alone: {path} cannot be read"
    if not isinstance(document, dict) or not (document.get("dsn") or document.get("endpoint")):
        return None
    configured = document.get("project_root")
    if not isinstance(configured, str) or not configured:
        # The owner's rule (2026-11-19): a local one is bound here, and the report says so
        # (`_unbound_hook_config`), since prompt-time search read it in every project until then.
        # The Codex plugin's server reads Codex's in every project whether bound or not, so from now
        # on it serves this project's store everywhere. A hosted one is left alone: rebinding it
        # would turn its sync into a local install.
        if hosted_mode(document):
            return f"hooks left alone: {path} is a hosted config that names no project"
        return None
    try:
        if Path(configured).resolve() == project_root.resolve():
            return None
    except (OSError, ValueError):
        pass
    return f"hooks left bound to {configured}; {path} serves that project"


def _unbound_hook_config(path: Path) -> bool:
    """Whether `path` is a hook config with a store and no project, which an install takes over."""
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    configured = document.get("project_root") if isinstance(document, dict) else None
    stored = isinstance(document, dict) and bool(document.get("dsn") or document.get("endpoint"))
    return stored and not (isinstance(configured, str) and configured)


def _quiet(*_args: object, **_kwargs: object) -> None:
    """A `print_fn` for installer steps whose outcome the report line states instead."""


#: The keys `recall_mcp.codex_server` sets itself from the hook config; `server_env` carries the rest.
_CODEX_LAUNCHER_KEYS = frozenset(
    {"RECALL_SERVING_DSN", "RECALL_TENANT", "RECALL_EMBEDDER", "RECALL_TABLE", "RECALL_TRANSPORT"}
)


def _operator_choices(path: Path) -> tuple[bool, bool, str]:
    """`(prompt-time on, write-time allowed, connection mode)` from this project's hook config.

    A rewrite by Lite or the wizard must not switch back on what the operator turned off by
    editing the file, which is how these hooks are documented to be turned off.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        document = {}
    if not isinstance(document, dict):
        document = {}
    prompt = document.get("prompt_time")
    write = document.get("write_time")
    mode = write.get("connection_mode") if isinstance(write, dict) else None
    return (
        not (isinstance(prompt, dict) and prompt.get("enabled") is False),
        not (isinstance(write, dict) and write.get("enabled") is False),
        mode if mode in ("relay", "cold") else "relay",
    )


def _foreign_skills(sources: Mapping[str, Path], root: Path) -> list[str]:
    """Skills in `root` named like one of `sources` that this installer did not put there."""
    from recall.claude_code import SKILL_MARKER

    foreign = []
    for name, source in sources.items():
        dest = root / name
        if not dest.exists() or (dest / SKILL_MARKER).exists():
            continue
        try:
            same = (dest / "SKILL.md").read_bytes() == source.read_bytes()
        except OSError:
            same = False
        if not same:
            foreign.append(name)
    return foreign


def install_client_extras(
    blocks: tuple[ServerBlock, ...],
    *,
    project_root: Path,
    hook_block: ServerBlock | None,
    write_time: bool,
    memory_root: Path | None = None,
    interpreter: str | None = None,
) -> tuple[tuple[str, str], ...]:
    """Give each client on this machine its hooks and skills, beside the MCP servers.

    Claude Code was offered the servers by `register_local_scope`; it gets the hooks and the skills
    whatever that registration's outcome, so its report line is the one that says whether its
    servers landed. Codex gets all three: the same servers in this project's `.codex/config.toml`,
    the same hooks, and the skills its plugin bundle carries. Returns `(client, line)` pairs for
    the report.

    `hook_block` is the server whose store the hooks read (None: no hooks). `write_time` is False
    for a Lite store, because the write-time search reads PostgreSQL only. A switch the operator
    turned off in this project's hook config stays off, and a skill of the same name the user
    wrote is left alone. Every step is reported rather than raised: the corpora are built by now,
    and losing that to a skill copy would be the expensive half of the trade.
    """
    from recall.claude_code import claude_code_detected
    from recall.codex import codex_code_detected

    lines: list[tuple[str, str]] = []
    env = hook_block.env if hook_block is not None else {}
    dsn = env.get("RECALL_DSN", "")
    # A frozen installer cannot run `-m recall_hooks`, so it has no command to register.
    hookless = "" if dsn else "no store for them to read"
    if not hookless and not interpreter and getattr(sys, "frozen", False):
        hookless = "this installer is a frozen executable, which cannot run the hook module"
    extras = _ClientExtras(
        project_root=project_root,
        hook_block=hook_block,
        write_time=write_time,
        memory_root=memory_root,
        interpreter=interpreter,
        env=env,
        dsn=dsn,
        # The rest of the block's settings (trust, route, index root, embedding profile, rescue):
        # the Codex plugin's server launches with them, and the session-end indexer embeds with them.
        server_env={key: value for key, value in env.items() if key not in _CODEX_LAUNCHER_KEYS},
        hookless=hookless,
    )

    def step(client: str, action: Callable[[], str]) -> None:
        try:
            lines.append((client, action()))
        except Exception as exc:  # noqa: BLE001 - reported per step, see the docstring  # BROAD-CATCH: fail-open
            lines.append((client, f"failed: {exc}"))

    if claude_code_detected():
        step("claude code", lambda: _claude_hooks(extras))
        step("claude code", lambda: _claude_skills(extras))
    if codex_code_detected():
        step("codex", lambda: _codex_servers(blocks, extras))
        step("codex", lambda: _codex_hooks(extras))
        step("codex", lambda: _codex_skills(extras))
    return tuple(lines)


@dataclass(frozen=True)
class _ClientExtras:
    """What every client step of `install_client_extras` reads, computed once per install."""

    project_root: Path
    hook_block: ServerBlock | None
    write_time: bool
    memory_root: Path | None
    interpreter: str | None
    env: Mapping[str, str]
    dsn: str
    server_env: dict[str, str]
    #: Why no hooks can be installed at all, or "" when they can.
    hookless: str


def _hooks_refused(extras: _ClientExtras, config: Path) -> str | None:
    if extras.hookless:
        return f"hooks not installed: {extras.hookless}"
    return _hooks_left_alone(config, extras.project_root)


def _hook_args(extras: _ClientExtras, config: Path) -> dict[str, Any]:
    """The one set of hook-config values both clients get, with the operator's switches."""
    prompt_on, write_on, mode = _operator_choices(config)
    return {
        "dsn": extras.dsn,
        "tenant": extras.hook_block.tenant if extras.hook_block is not None else "default",
        "embedder": extras.env.get("RECALL_EMBEDDER", "fastembed"),
        "table": extras.env.get("RECALL_TABLE", DEFAULT_TABLE),
        "write_time": extras.write_time and write_on,
        "write_time_connection_mode": mode,
        "prompt_time": prompt_on,
        "project_root": extras.project_root,
        "memory_root": extras.memory_root,
        "server_env": extras.server_env,
    }


def _hook_scope(extras: _ClientExtras, args: dict[str, Any]) -> str:
    if not extras.write_time:
        return f"write-time search off: it reads PostgreSQL only; bound to {extras.project_root}"
    return f"{'' if args['write_time'] else 'write-time search left off, as set; '}bound to {extras.project_root}"


def _taken_over(config: Path) -> str:
    if not _unbound_hook_config(config):
        return ""
    return f"; {config} named no project, so it served every project until now; it is bound to this one now"


def _claude_hooks(extras: _ClientExtras) -> str:
    from recall.claude_code import (
        _write_hook_config,
        claude_plugin_installed,
        hook_config_path,
        install_hooks,
        settings_path,
    )

    left = _hooks_refused(extras, hook_config_path())
    if left:
        return left
    args = _hook_args(extras, hook_config_path())
    note = _taken_over(hook_config_path())
    if claude_plugin_installed(extras.project_root):
        # The plugin registers the same hooks; they need only the config to read.
        _write_hook_config(**args)
        return f"hooks: the RE-call plugin's, configured in {hook_config_path()} ({_hook_scope(extras, args)}){note}"
    install_hooks(**args, python_executable=extras.interpreter, print_fn=_quiet)
    return f"hooks installed in {settings_path()} ({_hook_scope(extras, args)}){note}"


def _install_skills(sources: Mapping[str, Path], root: Path) -> str:
    from recall.claude_code import install_user_skills

    foreign = _foreign_skills(sources, root)
    wanted = {name: path for name, path in sources.items() if name not in foreign}
    installed = install_user_skills(wanted, root=root, print_fn=_quiet)
    text = f"skills {', '.join(installed) or 'none'} in {root}"
    missing = sorted(set(wanted) - set(installed))
    if missing:
        text += f"; NOT installed: {', '.join(missing)}, which could not be copied there"
    if foreign:
        text += (
            f"; left {', '.join(foreign)} alone: a skill of that name carries no RE-call marker, so "
            "it is yours or a copy from before 0.16.0; delete it and re-run to install RE-call's"
        )
    return text


def _claude_skills(extras: _ClientExtras) -> str:
    from recall.claude_code import claude_plugin_installed, plugin_skill_sources, user_skill_dir

    if claude_plugin_installed(extras.project_root):
        return "skills: the RE-call plugin's"
    return _install_skills(plugin_skill_sources(), user_skill_dir())


def _codex_servers(blocks: tuple[ServerBlock, ...], extras: _ClientExtras) -> str:
    from recall.codex import register_project_servers

    servers = mcp_config(blocks, project_root=extras.project_root, interpreter=extras.interpreter)["mcpServers"]
    assert isinstance(servers, dict)
    reg = register_project_servers(servers, project_root=extras.project_root)
    if not reg.registered:
        taken = f" ({', '.join(reg.conflicts)} already defined)" if reg.conflicts else ""
        return f"servers NOT registered: {reg.skipped_reason}{taken}"
    text = f"registered {', '.join(reg.registered)} for this project in {reg.config_path}"
    if reg.conflicts:
        text += f"; left {', '.join(reg.conflicts)} alone, already defined there"
    if reg.kept:
        text += f"; kept {', '.join(reg.kept)}, registered there by an earlier run"
    if reg.dropped:
        text += (
            f"; removed {', '.join(reg.dropped)} from RE-call's block: this machine has no record "
            "of writing them as they stand"
        )
    if reg.backup is not None:
        text += f"; backed up the file as it was to {reg.backup}"
    if reg.gitignore is not None:
        text += f"; added `.codex/config.toml*` to {reg.gitignore}: it holds this machine's store settings"
    if not reg.trusted:
        text += "; Codex loads them once you trust this project (open it in Codex and accept)"
        if reg.others:
            text += f", which also enables {', '.join(reg.others)}, already defined there"
    return text


def _codex_hooks(extras: _ClientExtras) -> str:
    from recall.codex import codex_hook_config_path, install_codex_hooks

    left = _hooks_refused(extras, codex_hook_config_path())
    if left:
        return left
    args = _hook_args(extras, codex_hook_config_path())
    note = _taken_over(codex_hook_config_path())
    if note:
        note += "; the RE-call Codex plugin's server, when enabled, reads its store in every Codex project"
    target = install_codex_hooks(**args, python_executable=extras.interpreter)
    return (
        f"hooks installed in {target} ({_hook_scope(extras, args)}); "
        f"Codex asks you to review and trust them before they run{note}"
    )


def _codex_skills(extras: _ClientExtras) -> str:
    from recall.codex import codex_plugin_installed, codex_skill_sources, codex_user_skill_dir

    if codex_plugin_installed():
        return "skills: the RE-call plugin's"
    return _install_skills(codex_skill_sources(), codex_user_skill_dir())


def _write_private_configuration(
    path: Path, content: str, *, prepare_staging: Callable[[Path], None] | None = None,
) -> None:
    """Stage credentials in an exclusively created 0600 file, then replace without following links."""
    # Codex places staging within its existing config.toml* exclusion rule.
    prefix = f"{path.name}." if prepare_staging is not None else f".{path.name}."
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=prefix, suffix=".tmp")
    temporary = Path(name)
    try:
        try:
            if prepare_staging is not None:
                prepare_staging(temporary)
            handle = os.fdopen(descriptor, "w", encoding="utf-8", newline="\n")
        except BaseException:
            os.close(descriptor)
            raise
        with handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
