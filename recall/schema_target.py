"""Resolve the database target of a schema command without loading a store."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from argparse import Namespace


def schema_cli_dsn(args: Namespace) -> str | None:
    """The database a schema command will open, if it has a target."""
    command = getattr(args, "schema_cmd", None)
    if command == "grants":
        return None
    migration = getattr(args, "migration_dsn", None)
    if command in {"apply", "compact"}:
        return migration or None
    return migration or getattr(args, "dsn", None)
