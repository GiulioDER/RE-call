"""Shared artifact types for atomic rescue storage and ranking."""

from __future__ import annotations

from dataclasses import dataclass

from recall.errors import RecallError

RESCUE_PROTECTED_TOP = 5


class AtomicRescueArtifactError(ValueError, RecallError):
    """The configured atomic rescue artifact is absent, malformed, or stale."""


@dataclass(frozen=True)
class AtomicRescueView:
    """The nontext identity of one embedded atomic view."""

    chunk_id: str
    source: str
    parent_ordinal: int
    view_ordinal: int
