"""Claude local MCP registration and private client configuration writes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from recall.wizard.config_lock import configuration_lock
from recall.wizard.wiring_ownership import _describe_owner, _project_keys, _written_by_this_project

if TYPE_CHECKING:
    from recall.wizard.wiring_blocks import ServerBlock


CLAUDE_CONFIG_DIR = "CLAUDE_CONFIG_DIR"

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


def _git(project_root: Path, *args: str) -> int | None:
    """The exit status of a read-only git query, or None where git cannot answer."""
    try:
        return subprocess.run(
            ["git", "-C", str(project_root), *args],
            capture_output=True,
            timeout=10,
            check=False,
        ).returncode
    except (OSError, subprocess.SubprocessError):
        return None


def _git_tracked(project_root: Path, relative_path: str) -> int | None:
    pathspec = f":(icase,literal){relative_path}" if os.name == "nt" else relative_path
    return _git(project_root, "ls-files", "--error-unmatch", "--", pathspec)


def _protect_project_env(path: Path) -> Path | None:
    """Refuse unsafe Git destinations before writing machine-local settings."""
    from recall._env import refuse_current_directory_executables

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

    root = target.parent.resolve()
    if not any((folder / ".git").exists() for folder in (root, *root.parents)):
        return None
    refuse_current_directory_executables()
    for path in (target, backup):
        if _git_tracked(root, path.name) != 1 or _git(root, "check-ignore", "-q", "--", path.name) != 0:
            return f"Git could not confirm that {path} is untracked and ignored; left Claude Code config untouched"
    return None


def _backup_path(config_path: Path) -> Path:
    """A backup name that is never reused, so an earlier backup is never overwritten.

    ⛔ The fixed `<name>.recall-backup` that `register_local_scope` writes is the copy of the file
    from BEFORE recall was ever registered. Reusing that name here destroyed it, at the exact moment
    somebody undoing an install would want it. The counter, rather than a timestamp alone, is
    because two uninstalls inside the same second are a thing that happens in tests and in scripts.
    """
    import time

    stamp = int(time.time())
    for suffix in range(64):
        tail = f".recall-backup-{stamp}" + (f".{suffix}" if suffix else "")
        candidate = config_path.with_name(config_path.name + tail)
        if not candidate.exists():
            return candidate
    return config_path.with_name(f"{config_path.name}.recall-backup-{stamp}.last")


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
            config_path=target, skipped_reason=_missing_config_reason(target)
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


def _missing_config_reason(target: Path) -> str:
    """Why nothing was registered when Claude Code has never run, and what to do about it."""
    return (
        f"no Claude Code config at {target}; to use recall in Claude Code, open Claude Code once "
        "so it creates that file, then run this setup again"
    )


def _register_local_scope_locked(
    blocks: tuple[ServerBlock, ...], *, project_root: Path, target: Path,
    interpreter: str | None,
) -> LocalScopeRegistration:
    try:
        raw = target.read_text(encoding="utf-8")
        document = json.loads(raw)
    except FileNotFoundError:
        return LocalScopeRegistration(
            config_path=target, skipped_reason=_missing_config_reason(target)
        )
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
