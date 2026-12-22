"""Settings, error types and the search outcome of the compiled graph.

Whether a tenant uses the compiled graph is decided here, so a process where it is off never
imports the artifact code or numpy.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from recall._env import modes_by_tenant
from recall.errors import RecallError


ENV_PREFIX = "RECALL_COMPILED_GRAPH"
MODE_ENV = f"{ENV_PREFIX}_MODE"
MODE_BY_TENANT_ENV = f"{ENV_PREFIX}_MODE_BY_TENANT"
ROOT_ENV = f"{ENV_PREFIX}_ARTIFACT_ROOT"
MODES = ("off", "shadow", "active")

Mode = Literal["off", "shadow", "active"]


class CompiledGraphConfigError(RecallError, ValueError):
    """A required ``RECALL_COMPILED_GRAPH_*`` variable is missing or invalid."""


@dataclass
class GraphOutcome:
    """What the step did on this search, as the ``compiled_graph`` diagnostics field reports it."""

    note: str = ""


def _parse_mode(value: str, variable: str) -> Mode:
    mode = value.strip().lower() or "off"
    if mode not in MODES:
        raise ValueError(f"{variable} must be one of {', '.join(MODES)}, not {value!r}")
    return mode  # type: ignore[return-value]  # narrowed by the membership check above


def compiled_graph_mode(env: Mapping[str, str], tenant: str | None) -> Mode:
    """The mode for ``tenant``: its entry in the per-tenant map, else the global mode.

    The whole map is parsed, so a malformed entry (``memory=off``) raises instead of leaving that
    tenant on the global mode, which may be ``active``. The MCP server refuses such a value at
    startup (``recall_mcp.settings``).
    """
    by_tenant = modes_by_tenant(env, MODE_BY_TENANT_ENV, MODES)
    chosen = by_tenant.get(tenant) if tenant is not None else None
    return _parse_mode(chosen if chosen is not None else env.get(MODE_ENV, ""), MODE_ENV)


def artifact_root(env: Mapping[str, str]) -> Path | None:
    """The configured root; refuses a relative one, which each process would resolve differently."""
    value = env.get(ROOT_ENV, "").strip()
    if not value:
        return None
    root = Path(value).expanduser()
    if not root.is_absolute():
        raise CompiledGraphConfigError(f"{ROOT_ENV} must be an absolute path, not {value!r}")
    return root
