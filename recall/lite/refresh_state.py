"""Read the last refresh's state and the embedding settings it applies to."""

import json
from pathlib import Path
from typing import Any

STATE_SCHEMA = 1


def profile_mismatch(recorded: str | None, current: str) -> str | None:
    """How to put RECALL_EMBED_PROFILE back when `current` differs from the `recorded` one, else
    None; a store that recorded none is not compared. The one rule every guard applies (CCA
    CODE-001)."""
    if recorded is None or current == recorded:
        return None
    return f"set RECALL_EMBED_PROFILE={recorded!r}" if recorded else "unset RECALL_EMBED_PROFILE"


def state_path(db: str | Path) -> Path:
    path = Path(db).resolve()
    return path.with_name(path.stem + ".refresh.json")


def read_state(db: str | Path) -> dict[str, Any]:
    """The state file, or `{}` when it is absent, unreadable, of another schema or another store's.

    Two stores whose names differ only by extension share a state file name; the store it records
    keeps one from reading the other's `last_success` as its own.
    """
    try:
        document = json.loads(state_path(db).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(document, dict) or document.get("schema") != STATE_SCHEMA:
        return {}
    recorded = document.get("store")
    if isinstance(recorded, str) and Path(recorded).resolve() != Path(db).resolve():
        return {}
    return document
