"""Shared hook configuration, project identity and cached corpus size."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .config_paths import claude_config_home as claude_config_home

# SessionEnd is synchronous in Codex, and Codex clamps its timeout to 1 to 3 s whatever this file
# asks for (`SESSION_END_MAX_TIMEOUT_SEC = 3` in codex-rs/hooks/src/events/session_end.rs, there
# since SessionEnd hooks were added on 2026-07-17). The 15 s written here until #1454 was never
# honoured. The hook fits by doing only MCP cleanup and starting the detached memory index.
SESSION_END_TIMEOUT_SECONDS = 3

#: Written by `recall.claude_code.install_hooks`, beside the client's own config rather than
#: inside it: `settings.json` is shared with every project and is a file people paste into issues.
HOOK_CONFIG_NAME = "recall-hook.json"

# Keep the installer contract and the hook's malformed-config fallback in one place.  This
# package is already imported by both callers, so the shared tuple adds no import to the hot path.
WRITE_TIME_CONNECTION_MODES = ("cold", "relay")

#: `[user@]host:path`; the host needs two characters, so a Windows drive path is not read as one.
SCP_REMOTE_RE = re.compile(r"^(?:[\w.-]+@)?[\w.-]{2,}:(?!//)(.+)$")


def repo_identity(url: str) -> str | None:
    """`owner/name` from a remote URL (https, ssh, or scp-like with or without a user), or None,
    also when it does not parse."""
    url = url.strip().rstrip("/")
    url = url.removesuffix(".git")
    scp = SCP_REMOTE_RE.match(url)
    if "://" in url:
        try:
            path = urlsplit(url).path
        except ValueError:
            return None
    elif scp:
        path = scp.group(1)
    else:
        path = url
    parts = [part for part in path.replace("\\", "/").split("/") if part]
    return "/".join(parts[-2:]) if len(parts) >= 2 else None


def project_config_home() -> Path:
    """Return the Claude project-memory home, independent of hook config storage."""
    raw = os.environ.get("RECALL_PROJECT_CONFIG_HOME", "").strip()
    if raw:
        return Path(raw).expanduser()
    raw = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".claude"


def config_path() -> Path:
    return claude_config_home() / HOOK_CONFIG_NAME


@contextmanager
def config_write_lock(path: Path, timeout_s: float = 0.0, *, deadline: float | None = None) -> Iterator[bool]:
    """Serialize hook config writes and removal with relay launch admission."""

    from recall.file_lock import wait_for_lock

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.relay-launch.lock")
    with lock_path.open("a+b") as lock, wait_for_lock(lock, timeout_s, absolute_deadline=deadline) as acquired:
        yield acquired


def load_config() -> dict[str, Any]:
    path = config_path()
    if not path.exists():
        return {}
    try:
        # `utf-8-sig`: a BOM written by a Windows editor must not silently switch the integration
        # off. ValueError covers bytes that are not UTF-8 at all, which would otherwise raise out
        # of SessionStart, whose contract is to fail open.
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return {}
    return document if isinstance(document, dict) else {}


def refresh_stats(config: dict[str, Any] | None = None) -> int:
    """Count this tenant's chunks and cache the number in the hook config. Returns the count.

    Called by the installer once, and by `SessionEnd` after every session. Never by
    `SessionStart`: see the module docstring.

    Not `PgVectorStore.count()`, which is this same SQL behind a constructor that requires the
    embedding dimension, and supplying that means resolving an embedder, and resolving an embedder
    can download a model.
    """
    config = load_config() if config is None else config
    dsn = config.get("dsn")
    if not dsn:
        return 0
    if str(dsn).startswith(LITE_DSN_PREFIX):
        lite = _lite_chunk_count(str(dsn))
        return _cached_count(config) if lite is None else _save_count(config, lite)
    try:
        import psycopg
        from psycopg import sql

        # The table name cannot be a bound parameter, so it is quoted as an identifier. The
        # tenant is bound normally.
        statement = sql.SQL("SELECT count(*) FROM {} WHERE tenant_id = %s").format(
            sql.Identifier(str(config.get("table", "chunks")))
        )
        try:
            connection = psycopg.connect(dsn, connect_timeout=3)
        except Exception:  # BROAD-CATCH: fail-open
            # CONNECT failed: the database is down or unreachable, which is transient by
            # nature. Fail open with the cached count — the documented behaviour.
            return _cached_count(config)
        with connection as conn:
            row = conn.execute(statement, (str(config.get("tenant", "default")),)).fetchone()
        count = int(row[0]) if row else 0
    except Exception as exc:  # BROAD-CATCH: fail-open
        # The QUERY was refused on a live connection: a dropped table, a revoked role, a
        # renamed tenant column. That is configuration rot, not an outage, and serving the
        # cached count forever would advertise a corpus this hook can never reach again.
        # Still fail open for this session, but say so once, to stderr, where hook output
        # goes; a silent stale number was the audited defect here. The print itself is
        # guarded: on a daemonised host stderr may be closed, and a fail-open path must not
        # turn into a crash because it tried to warn.
        try:
            print(
                f"recall-hooks: chunk count query refused ({type(exc).__name__}); "
                f"the cached figure may be stale until the config is fixed",
                file=sys.stderr,
            )
        except Exception:  # BROAD-CATCH: fail-open
            pass
        return _cached_count(config)

    return _save_count(config, count)


#: `recall.lite.store.LITE_DSN_PREFIX`, repeated so a hook does not import the Lite store to compare.
LITE_DSN_PREFIX = "sqlite:///"


def _lite_chunk_count(dsn: str) -> int | None:
    """The chunk count of a Lite store, read only; None when the file cannot be read."""
    import sqlite3
    from contextlib import closing

    try:
        uri = Path(dsn[len(LITE_DSN_PREFIX):]).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=3)) as conn:
            row = conn.execute("SELECT count(*) FROM chunks").fetchone()
    except (sqlite3.Error, ValueError, OSError):
        return None
    return int(row[0]) if row else 0


def _save_count(config: dict[str, Any], count: int) -> int:
    # Re-read rather than write back the snapshot: indexing can take minutes, and an install or
    # a hand edit made meanwhile must survive. A count taken against another corpus is dropped.
    try:
        with config_write_lock(config_path()) as acquired:
            if not acquired:
                return count
            current = load_config()
            if current.get("dsn") and all(current.get(key) == config.get(key) for key in ("dsn", "tenant", "table")):
                _save_config({**current, "chunks": count})
    except OSError:
        pass
    return count


def _save_config(config: dict[str, Any]) -> None:
    """Replace the hook config atomically.

    `SessionEnd` runs asynchronously, so this write can land while a session that is *starting*
    reads the same file. `write_text` truncates at open, and the window between the truncation and
    the last byte is a torn read: the starting session sees invalid JSON, `load_config` returns an
    empty dict, and the digest silently vanishes for that session.

    `recall.atomic_write` exists and is the audited copy of this sequence. It is deliberately not
    imported: it lives in the `recall` package, whose `__init__` costs about a second, and this
    module is on the critical path of every session launch. That trade is the whole reason this
    package exists, so the duplication is intentional rather than an oversight to be tidied away.

    `mkstemp`, not a fixed temp name. The fixed `.recall-hook.json.tmp` this used was shared by
    every concurrent writer — `SessionEnd` runs async and `PreCompact` writes the same file — so
    writer A could promote writer B's half-written bytes over the real config. Because a corrupt
    config loads as `{}` and `refresh_stats` then returns early with no dsn, that corruption was
    PERMANENT and silent: the one shape of loss this function exists to prevent.
    """
    path = config_path()
    try:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    except OSError:
        # Missing directory or unwritable parent — nothing to clean up, and this hook must not
        # raise into a session launch. The config simply is not updated this run.
        return
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(config, indent=2) + "\n")
        os.replace(tmp, path)  # atomic on POSIX and on Windows for a same-directory target
    except Exception:  # BROAD-CATCH: fail-open
        # `Exception`, not just `OSError`: a non-serialisable config raises TypeError from
        # json.dumps, which under `except OSError` would leak the temp file AND crash the hook.
        # Fail open (leave the old config in place) and clean the temp; a session launch must
        # not die because a stats write went wrong.
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _cached_count(config: dict[str, Any]) -> int:
    """The cached chunk count, or 0 for any value that is not a whole number.

    SessionStart runs with no guard and promises to fail open, and `chunks` can be hand-edited.
    """
    try:
        return int(config.get("chunks", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def hosted_mode(config: dict[str, Any]) -> bool:
    """Is this a hosted config?

    Explicit `mode` wins; otherwise an endpoint with no dsn means hosted. Every config on disk
    today has a dsn and no endpoint, so it resolves local and nothing changes for anyone.

    An EMPTY dsn is not a dsn, so an endpoint beside one still resolves hosted. Writing a real
    one into a hosted config is the thing that breaks: both `_index_and_refresh` and
    `write_time.pre_tool_use` guard on `config.get("dsn")` being truthy, so a real dsn would send
    an older `recall_hooks` at a database while a newer one syncs — two writers, one corpus. With
    the key absent or empty, an older client degrades to silence, which is this package's
    established failure mode.
    """
    mode = str(config.get("mode", "")).strip().lower()
    if mode in {"hosted", "local"}:
        return mode == "hosted"
    return bool(config.get("endpoint")) and not config.get("dsn")


def _project_memory_dir(config: dict[str, Any], cwd: object) -> Path | None:
    """The memo folder to index when `cwd` lies inside the configured `project_root`, else None.

    The configured `memory_root` when one is set (absolute), otherwise `<cwd>/memory`, resolved.
    """
    configured = config.get("project_root")
    if not isinstance(configured, str) or not isinstance(cwd, str):
        return None
    from recall.confinement import within

    try:
        root_path = Path(configured).expanduser()
        event_path = Path(cwd).expanduser()
        if not root_path.is_absolute() or not event_path.is_absolute():
            return None
        root = root_path.resolve(strict=True)
        event_root = event_path.resolve(strict=True)
        if not root.is_dir() or not event_root.is_dir() or within(root, event_root) is None:
            return None
        override = config.get("memory_root")
        if isinstance(override, str) and override.strip():
            # The folder the installer pointed the agent and prompt-time search at, which need not
            # sit inside the project (the wizard's default is under its data root). A relative one
            # indexes nothing, as a missing `<cwd>/memory` does.
            candidate = Path(override).expanduser()
            return candidate.resolve() if candidate.is_absolute() else None
        return within(root, event_root / "memory")
    except (OSError, RuntimeError, ValueError):
        return None
