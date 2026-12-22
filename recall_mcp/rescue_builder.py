"""The host MCP server builds a missing atomic rescue artifact in the background.

On a desktop install (the Docker stack) the app's uploads and recalibrations run in containers
that cannot reach the host artifact root, so they promote a generation, or publish a calibration,
with no rescue artifact. The host servers run with RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip, so a
search then answers without the rescue (`recall.trust`); this builds what is missing so the next
searches have it again (docs/DESKTOP_ATOMIC_RESCUE_DESIGN.md).

After retrieval, at most once per CHECK_INTERVAL_S, it schedules one daemon thread to check
whether an artifact serves the active generation beside its published calibration. The same
thread builds a missing artifact (`recall.generation_rescue.build_artifact`) and removes
superseded artifacts. A lock file under the root, taken without waiting,
lets one process build at a time: several servers of one tenant (Claude Code, Codex, each open
session) see the same gap, and the others leave it to the holder. A failed build is retried after
a backoff, MIN_BACKOFF_S doubling to MAX_BACKOFF_S, so a broken build does not run on every search.
The backoff is recorded beside the lock (`recall.generation_rescue.build_backoff`), on the wall
clock, so every server of the tenant waits it out rather than each retrying on its own.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from recall.generation_rescue_store import (
    artifact_manifest,
    artifact_serves,
    build_artifact,
    build_backoff,
    build_lock,
    prune_superseded,
    set_build_backoff,
)
from recall.observability import get_logger

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.generation_store import GenerationStore
    from recall.rescue_build import Lineage

__all__ = ["RescueBuilder"]

_log = get_logger("mcp.rescue_builder")

CHECK_INTERVAL_S = 30.0
MIN_BACKOFF_S = 60.0
MAX_BACKOFF_S = 600.0
_BUILD_UNDER_LOCK = partial(build_artifact, _build_lock_held=True)


def _artifact_serves(root: Path, binding: Mapping[str, str], calibration_id: str, embedder: Embedder) -> bool:
    """Whether an artifact under `root` serves this generation beside `calibration_id`, verified by
    the serving loader (its cache makes a repeated check cheap)."""
    lineage: Lineage = {
        "generation_id": binding.get("generation_id"),
        "calibration_id": calibration_id,
        "pipeline_fingerprint": binding.get("pipeline_fingerprint"),
        "corpus_fingerprint": binding.get("corpus_fingerprint"),
    }
    return artifact_serves(artifact_manifest(root, str(binding["generation_id"]), calibration_id), lineage, embedder)


class RescueBuilder:
    """Builds the atomic rescue artifact one host server's searches are missing."""

    def __init__(
        self,
        store: GenerationStore,
        embedder: Embedder,
        root: Path,
        *,
        build: Callable[..., str] = _BUILD_UNDER_LOCK,
        prune: Callable[[str, str, Path], int] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._store, self._embedder, self._root = store, embedder, root
        self._build, self._prune, self._clock = build, prune, clock
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._last_check = -math.inf
        self._stopped = False

    @classmethod
    def from_env(
        cls, store: object, embedder: Embedder, env: Mapping[str, str]
    ) -> RescueBuilder | None:
        """A builder for a PostgreSQL store whose rescue is active with `skip` and a root; else None.

        The settings are the tenant's, resolved as its searches resolve them, so the builder and the
        search agree. A Lite store builds its artifact after each write instead (`recall.lite.atomic`).
        """
        from recall._env import tenant_retrieval_environment
        from recall.generation_store import GenerationStore
        from recall.atomic_artifact import atomic_rescue_when_missing
        from recall.rescue_build import configured_root

        if not isinstance(store, GenerationStore):
            return None
        root = configured_root(store.tenant, env)
        # A relative root is refused by the search gate and the builders; built here, it would
        # land under whatever directory the server started in (CCA CODE-001).
        if (
            root is None
            or not root.is_absolute()
            or atomic_rescue_when_missing(tenant_retrieval_environment(env, store.tenant)) != "skip"
        ):
            return None
        return cls(store, embedder, root, prune=prune_superseded)  # a desktop install runs no gc

    def after_retrieval(self) -> None:
        """Schedule the eligibility check without reading the store or artifact on the request."""
        try:
            with self._lock:
                now = self._clock()
                # `0 <=`: the clock is the wall clock, which can go back, and checks must not stop
                # until it catches up.
                if self._stopped or 0 <= now - self._last_check < CHECK_INTERVAL_S:
                    return
                self._last_check = now
                if self._thread is not None and self._thread.is_alive():
                    return
                worker = threading.Thread(
                    target=self._check_and_build, args=(now,), name="recall-rescue-build", daemon=True
                )
                worker.start()
                self._thread = worker
        except Exception as exc:  # BROAD-CATCH: fail-open  # a rescue problem must never fail a search
            _log.warning("atomic rescue build check failed: %s", type(exc).__name__)

    def _check_and_build(self, now: float) -> None:
        try:
            with self._store.snapshot() as generation_id:
                resolution = self._store.resolve_calibration()
                if resolution.artifact is None:
                    return  # strict search refuses an uncalibrated generation before the rescue
                binding = self._store.generation_binding()
            key = (generation_id, str(resolution.artifact.calibration_id))
            if self._backing_off(key, now):
                return
            if _artifact_serves(self._root, binding, key[1], self._embedder):
                return
            with self._lock:
                if self._stopped:
                    return
            self._run(key)
        except Exception as exc:  # BROAD-CATCH: fail-open  # a rescue problem must never fail a search
            _log.warning("atomic rescue build check failed: %s", type(exc).__name__)

    def stop(self, timeout_s: float = 10.0) -> None:
        """Start no more builds, and let a running one finish before the store closes."""
        with self._lock:
            self._stopped = True
            thread = self._thread
        if thread is not None:
            thread.join(timeout_s)

    def _backing_off(self, key: tuple[str, str], now: float) -> bool:
        """Whether a failed build of `key`, by any server, is inside its backoff."""
        recorded = build_backoff(self._root, *key)
        if recorded is None:
            return False
        retry_at, backoff = recorded
        # A retry further off than the backoff itself means the wall clock went back; waiting it
        # out could hold the build off for as long as the clock moved.
        return now < retry_at <= now + backoff

    def _run(self, key: tuple[str, str]) -> None:
        generation_id, calibration_id = key
        try:
            with build_lock(self._root, generation_id) as held:
                if not held:
                    return  # another process builds it; its artifact serves this server too
                if self._backing_off(key, self._clock()):
                    return  # a server that failed it since this one checked has recorded its backoff
                try:
                    report = self._build(
                        self._store.dsn, self._store.tenant, generation_id, self._embedder, self._root
                    )
                except Exception as exc:  # BROAD-CATCH: fail-open  # logged and retried after the backoff
                    _log.warning("atomic rescue build for %s failed: %s", generation_id, type(exc).__name__)
                    previous = build_backoff(self._root, generation_id, calibration_id)
                    backoff = MIN_BACKOFF_S if previous is None else min(previous[1] * 2, MAX_BACKOFF_S)
                    # Under the build lock, so servers failing one after another double one record.
                    set_build_backoff(self._root, generation_id, calibration_id, (self._clock() + backoff, backoff))
                    return
                set_build_backoff(self._root, generation_id, calibration_id, None)
                _log.info("atomic rescue for %s: %s", generation_id, report)
                if self._prune is not None:
                    self._prune(self._store.dsn, self._store.tenant, self._root)
        except Exception as exc:  # BROAD-CATCH: fail-open  # a rescue problem must never fail a search
            _log.warning("atomic rescue build for %s failed: %s", generation_id, type(exc).__name__)
