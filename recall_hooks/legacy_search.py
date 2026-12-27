"""Search and connection settings shared by cold hooks and the resident relay."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from recall_rules.forget_requests import CLOSED_SUFFIX, FORGET_REQUEST_EVENT, HIDDEN_SOURCES_SQL

from .config import WRITE_TIME_CONNECTION_MODES, load_config


#: Matches `recall_mcp.service.MAX_QUERY_CHARS`. The server refuses a longer query rather than
#: truncating it, so truncating here is the difference between a hit and a refusal.
MAX_QUERY_CHARS = 4096
#: Below this a payload is `ls` or `cd ..`: no useful query, and the early return avoids the
#: `psycopg` import entirely, which is the difference between 0.14s and 1.0s on that call.
MIN_QUERY_CHARS = 12
#: How many memos to inject. Five was what the A/B measured; the hook has no relevance threshold,
#: so this is also the noise budget.
TOP_K = 5
#: Characters of each memo. Enough for the hazard sentence, not the whole document.
SNIPPET_CHARS = 1200
#: Seconds to stand down after a connection failure. See the latency table above.
COOLDOWN_SECONDS = 300
#: Upper bounds on hand-edited settings: an hour of stand-down, and 20 hits of up to
#: SNIPPET_CHARS of text each, which already exceeds what one tool call should inject.
MAX_COOLDOWN_SECONDS = 3600.0
MAX_K = 20

#: The setting the legacy table's row-level security isolates tenants by. Spelled out rather than
#: imported from `recall.db_constants.TENANT_GUC`, because importing `recall` costs this hook its
#: start-up budget; `tests/test_write_time_legacy_store.py` pins the two together.
LEGACY_TENANT_GUC = "recall.tenant_id"


def tenant_option(tenant: str) -> str:
    """The libpq `options` entry every hook connection opens with, setting the tenant.

    The tenant rides on the connection because `recall_generations` and `recall_chunks_v1` are
    row-level-security forced too, and the first query asks whether the tenant has an active
    generation. Without the setting, a role that does not bypass RLS saw no generation and was sent
    to the legacy table, rows the generation route never serves. It costs no round trip.
    """
    # libpq splits `options` on every whitespace character and reads a backslash as an escape.
    escaped = "".join(f"\\{c}" if c.isspace() or c == "\\" else c for c in tenant)
    return f"-c {LEGACY_TENANT_GUC}={escaped}"


def settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """The `write_time` block of the hook config, with defaults.

    Absent means ENABLED for a project-bound configuration, because the installer writes the block
    and an older config that predates it should still get the feature it was upgraded for.
    `enabled: false` is the way to turn it off, and it is honoured everywhere. A legacy config
    without ``project_root`` is rejected by the write-time boundary until it is reinstalled, since
    there is no safe way to identify which project owns its DSN and tenant.
    """

    config = load_config() if config is None else config
    block = config.get("write_time")
    block = block if isinstance(block, dict) else {}
    # psycopg truncates connect_timeout to whole seconds and turns 0 or less into its 130 s
    # default, which the 5 s hook timeout kills before any cooldown is written; it also floors
    # the wait at 2 s. So anything below 1 s, non-numeric or non-finite is the 2 s default.
    try:
        connect_timeout = float(block.get("connect_timeout", 2.0))
    except (TypeError, ValueError):
        connect_timeout = 2.0
    if not math.isfinite(connect_timeout) or connect_timeout < 1.0:
        connect_timeout = 2.0
    return {
        # Only a real bool: `bool("false")` is True, so a hand-written string would turn the
        # hook ON. Anything else present fails closed, as general_knowledge.settings does.
        "enabled": block.get("enabled", True) is True,
        # Older configs retain the measured process-per-call behavior. The installer writes
        # ``relay`` explicitly for new installs, making the rollout reversible by editing one
        # config value rather than changing the client hook again.
        "connection_mode": block.get("connection_mode", "cold")
        if block.get("connection_mode") in WRITE_TIME_CONNECTION_MODES
        else "cold",
        # Each bounded, and a wrong type keeps the default, rather than a bare int()/float(): a
        # null raised out of this hook, a negative k failed every query in SQL and so started
        # the cooldown, and an infinite cooldown_seconds silenced the hook for good.
        "k": int(_bounded(block, "k", TOP_K, 1, MAX_K)),
        "min_chars": int(_bounded(block, "min_chars", MIN_QUERY_CHARS, 1, MAX_QUERY_CHARS)),
        "connect_timeout": connect_timeout,
        "cooldown_seconds": _bounded(block, "cooldown_seconds", COOLDOWN_SECONDS, 0, MAX_COOLDOWN_SECONDS),
    }


def _bounded(block: dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    """`block[key]` as a finite number clamped to `[low, high]`, else `default`."""
    value = block.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return min(max(value, low), high)


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def stated_scope(value: object) -> str | None:
    """A stored or relayed `rule_scope` when it is text, else None, as the MCP answer serves it."""
    return value if isinstance(value, str) and value else None


def _search_connection(
    connection: Any,
    query: str,
    config: dict[str, Any],
    options: dict[str, Any],
) -> list[tuple[str, str, float, str | None]]:
    """Run the lexical query on an already-open connection.

    This is kept separate from :func:`search` so the write-time relay (`recall_hooks/relay.py`,
    the default for new installs) and its benchmark can amortize connection setup
    without creating a second SQL implementation. The caller owns the connection lifecycle.
    """

    terms = " | ".join(sorted({t.lower() for t in TOKEN_RE.findall(query[:MAX_QUERY_CHARS])})[:200])
    if not terms:
        return []
    tenant = str(config.get("tenant", "default"))
    k = int(options["k"])
    # Still one round trip for a generation install: the first column says whether the tenant
    # has an active generation, and the LEFT JOIN keeps that row when there are no hits.
    rows = connection.execute(
        "SELECT g.has_active, h.source_uri, h.text, h.rank, h.metadata -> 'rule_scope' "  # noqa: S608  # a constant, values bound
        "FROM (SELECT EXISTS ("
        "        SELECT 1 FROM recall_generations "
        "        WHERE tenant_id = %s AND state = 'active') AS has_active) g "
        "LEFT JOIN LATERAL ("
        "    SELECT source_uri, text, metadata, ts_rank(tsv, to_tsquery('english', %s)) AS rank "
        "    FROM recall_chunks_v1 "
        "    WHERE tenant_id = %s "
        "      AND generation_id = ("
        "            SELECT generation_id FROM recall_generations "
        "            WHERE tenant_id = %s AND state = 'active' "
        "            ORDER BY created_at DESC LIMIT 1) "
        "      AND tsv @@ to_tsquery('english', %s) "
        f"      AND source_uri <> ALL(ARRAY({HIDDEN_SOURCES_SQL})) "
        "    ORDER BY rank DESC LIMIT %s) h ON true",
        (tenant, terms, tenant, tenant, terms, *_hidden_in(tenant, "recall_chunks_v1"), k),
    ).fetchall()
    if rows and rows[0][0]:
        return [
            (Path(str(uri)).name, str(text), float(rank), stated_scope(scope))
            for _, uri, text, rank, scope in rows
            if uri is not None
        ]
    return _search_legacy_table(connection, terms, tenant, str(config.get("table", "chunks")), k)


def _hidden_in(tenant: str, scope: str) -> tuple[str, str, str, str]:
    """The parameters of `HIDDEN_SOURCES_SQL` for one corpus of `tenant`."""
    return (tenant, FORGET_REQUEST_EVENT, scope, CLOSED_SUFFIX)


def _search_legacy_table(
    connection: Any, terms: str, tenant: str, table: str, k: int
) -> list[tuple[str, str, float, str | None]]:
    """Search the legacy table plain `recall setup` indexes into (issue 1425).

    Reached only when the tenant has no active generation, which is every install `recall setup`
    made without the wizard: it writes memos to the legacy table (`recall.memory_index`), so
    searching generations alone found nothing there. The table is row-level-security forced, so
    the tenant is set for this transaction first.
    """
    import psycopg
    from psycopg import sql

    statement = sql.SQL(
        "SELECT source, text, ts_rank(tsv, to_tsquery('english', %s)) AS rank, metadata -> 'rule_scope' "
        "FROM {} WHERE tenant_id = %s AND tsv @@ to_tsquery('english', %s){} "
        "ORDER BY rank DESC LIMIT %s"
    )
    try:
        with connection.transaction():
            connection.execute("SELECT set_config(%s, %s, true)", (LEGACY_TENANT_GUC, tenant))
            # A schema from before migration 0008 has nowhere to record a forget request.
            audited = connection.execute("SELECT to_regclass('recall_audit_events')").fetchone()[0] is not None
            shown = f" AND source <> ALL(ARRAY({HIDDEN_SOURCES_SQL}))" if audited else ""
            rows = connection.execute(
                statement.format(sql.Identifier(table), sql.SQL(shown)),
                (terms, tenant, terms, *(_hidden_in(tenant, table) if audited else ()), k),
            ).fetchall()
    except psycopg.errors.UndefinedTable:
        # A wizard install whose generation is not active yet has no legacy table: nothing to
        # find, and not a failure that should start the hook's cooldown.
        return []
    return [
        (Path(str(source)).name, str(text), float(rank), stated_scope(scope))
        for source, text, rank, scope in rows
    ]
