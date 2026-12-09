"""Read and write local hosted-sync status for an endpoint and tenant."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .config_paths import claude_config_home


def manifest_path(config: dict[str, Any]) -> Path:
    """Per (endpoint, tenant), so a machine pointed at a different server does not inherit that
    server's pending list, withheld set or last error.

    ⚠️ This is NOT a sync cursor: see rule 1 below. Nothing here records what has been uploaded,
    deliberately.

    The directory comes from the shared `claude_config_home`, never from a local copy. Two
    private re-derivations of it existed and neither stripped nor expanded `CLAUDE_CONFIG_DIR`, so
    with `CLAUDE_CONFIG_DIR=~/.claude-alt` the config was read from the real home while the
    manifest and the token cache were written into a literal `~` directory beside the process cwd,
    which for a hook is somebody's checkout. Measured, not theorised.
    """
    key = f"{config.get('endpoint', '')}|{config.get('tenant', '')}".encode()
    return claude_config_home() / f"recall-sync-{hashlib.sha256(key).hexdigest()[:12]}.json"


def read_manifest(config: dict[str, Any]) -> dict[str, Any]:
    """The manifest, coerced into a shape its readers can survive.

    ⛔ **`ValueError`, not `JSONDecodeError`.** A manifest whose bytes are not valid UTF-8 raises
    `UnicodeDecodeError`, which is a `ValueError` and NOT a `JSONDecodeError`, so it used to
    propagate. `session_start` reaches this through `_unsynced_notice` with no guard of its own,
    so one bad byte in a file under `~/.claude` raised out of the hook that runs before every
    session — the exact failure `session_start`'s "fails open, always" docstring promises cannot
    happen. Reproduced before the fix.

    ⛔ **Every value is coerced, not just the outer type.** The old version guaranteed the KEY
    existed and nothing about its type, and `_unsynced_notice` then called `len()` on `pending`
    and `sorted()` on `withheld`. `{"pending": 3}` is valid JSON.
    """
    import json as _json  # noqa: PLC0415 - stdlib, kept off the SessionStart import path

    empty: dict[str, Any] = {"pending": {}, "withheld": {}}
    try:
        data = _json.loads(manifest_path(config).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(empty)
    if not isinstance(data, dict):
        return dict(empty)
    for key in ("pending", "withheld", "last_error"):
        if key in data and not isinstance(data[key], dict):
            del data[key]
    for key in ("screen_error", "blocked"):
        if key in data and not isinstance(data[key], str):
            del data[key]
    for key in ("skipped", "oversize"):
        if key in data and not isinstance(data[key], (dict, list)):
            del data[key]
    data.setdefault("pending", {})
    data.setdefault("withheld", {})
    return data


def write_manifest(config: dict[str, Any], data: dict[str, Any]) -> None:
    """Atomically, and best effort. A manifest that cannot be written costs a re-upload next time,
    which is wasteful and safe; raising here would cost a session.

    ⚠️ `Exception`, not just `OSError`, matching `_save_config` in `__init__.py`, whose comment
    spells out why: a non-serialisable value raises `TypeError` from `json.dump`, which under an
    `OSError`-only handler would leak the temp file into `~/.claude` AND raise out of a function
    documented never to raise. The two copies of this sequence must not drift.
    """
    import json as _json  # noqa: PLC0415 - stdlib, kept off the SessionStart import path
    import os
    import tempfile

    path = manifest_path(config)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    except OSError:
        return
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            _json.dump(data, handle, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - see the docstring; a manifest may never cost a session  # BROAD-CATCH: cleanup-only
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
