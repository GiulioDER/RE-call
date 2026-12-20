"""Configuration names and error types shared by compiled graph serving and builds."""
from __future__ import annotations

from recall.errors import RecallError


ENV_PREFIX = "RECALL_COMPILED_GRAPH"


class CompiledGraphConfigError(RecallError, ValueError):
    """A required ``RECALL_COMPILED_GRAPH_*`` variable is missing or invalid."""
