"""Exact-source erasure status for the tenant's local or generation store."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from recall.generation_repository import GenerationRepository
from recall.generation_store import GenerationStore
from recall.generation_types import NoActiveGeneration
from recall.lite import LiteStore

if TYPE_CHECKING:
    from recall.security_policy import SourceSecurityPolicy
    from recall.store import PgVectorStore


def source_status(
    store: PgVectorStore, source: str, *, security_policy: SourceSecurityPolicy | None = None,
) -> Literal["remembered", "erased", "unknown"]:
    """Return one status for the exact stored source identifier, without reading its contents."""
    if security_policy is not None:
        raise PermissionError("source status is unavailable with a source security policy")
    if not source.strip() or "\x00" in source:
        raise ValueError("source must be a non-empty source identifier")
    if isinstance(store, LiteStore):
        with store.snapshot():
            if store.forgotten_sources([source]):
                return "erased"
            return "remembered" if store.sources_present([source]) else "unknown"
    if isinstance(store, GenerationStore):
        try:
            present = bool(store.sources_present([source]))
        except NoActiveGeneration:
            present = False
        # A concurrent forget can commit between queries. The durable marker wins over presence.
        if GenerationRepository(store.dsn, store.tenant).tombstoned_sources([source]):
            return "erased"
        return "remembered" if present else "unknown"
    raise ValueError("source status requires a Lite or PostgreSQL generation store")
