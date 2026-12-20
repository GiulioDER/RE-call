"""The MCP server keeps a lite store current with its memo folder: the automatic half of `recall lite refresh`.

Why the server and not an OS scheduler or a file watcher: it is the only process that reads the
store, it runs exactly when somebody may search, and every client (Claude Code, Codex, an agent's
memory provider) starts the same server. A scheduled task fires when nobody searches and needs an
installer per platform; a watcher needs a new dependency. The design record (2026-10-12) is
private.

Two triggers:

1. **start**: one catch-up refresh in a daemon thread, for whatever was written while no client ran;
2. **before retrieval**: a stat walk of the folder, debounced in development mode by
   `RECALL_LITE_REFRESH_INTERVAL` (30 seconds). When it differs from the last snapshot this server saw refreshed, or, with
   the atomic rescue on, no artifact is in force for the memory as it is now (a forget, or a
   person's `recall index`, changed it without its folder; a store that is not certified asks only
   once its memory has changed since this server's last refresh), a refresh starts (one thread per
   server). Strict retrieval waits up to `RECALL_LITE_REFRESH_WAIT` seconds (3) for the worker,
   then refuses unless the checked folder matches a successful refresh. Development retrieval
   only waits for a worker it started and can use the existing index.

Several servers on one file take turns through the store's write lane, which coalesces: N servers
seeing one change cause one refresh. `RECALL_LITE_AUTO_REFRESH=0` turns both triggers off.
"""

from __future__ import annotations

import logging
import sqlite3
import math
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from recall.calibration_v2 import CalibrationStatus
from recall.index_budget import IndexBudget, budget_from_env
from recall.lite import LiteStore
from recall.lite.atomic import artifact_in_force, configured_root
from recall.lite.refresh import (
    Outcome,
    Snapshot,
    client_reason,
    embedder_refusal,
    proposal_upgrade_ready,
    proposals_enabled,
    read_state,
    refresh,
    snapshot,
)
from recall.trust_policy import TrustFailureCode, TrustRefusal

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.security_policy import AccessContext, SourceSecurityPolicy

__all__ = ["LiteAutoRefresher"]

_log = logging.getLogger(__name__)

DEFAULT_INTERVAL_S = 30.0
DEFAULT_WAIT_S = 3.0
#: The retry backoff after a failed refresh of an unchanged folder: from twice the interval (at
#: least this) doubling to `MAX_BACKOFF_S`. A changed folder is retried at once.
MIN_BACKOFF_S = 60.0
MAX_BACKOFF_S = 600.0
_OFF = frozenset({"0", "false", "off", "no"})
_ON = frozenset({"", "1", "true", "on", "yes"})


def _enabled(env: Mapping[str, str]) -> bool:
    """RECALL_LITE_AUTO_REFRESH: on unless switched off; an unrecognised value is off, said so.

    Off rather than on for a value it cannot read (CCA ENV-003): somebody who wrote "disable"
    meant to change the default, and the default is on.
    """
    raw = env.get("RECALL_LITE_AUTO_REFRESH", "").strip().lower()
    if raw in _ON:
        return True
    if raw not in _OFF:
        _log.warning("RECALL_LITE_AUTO_REFRESH=%r is not a boolean (1/0, on/off); the automatic refresh is off", raw)
    return False


def _seconds(env: Mapping[str, str], name: str, default: float) -> float:
    """A number of seconds from `name`; the default for anything that is not a finite number.

    Capped at `threading.TIMEOUT_MAX`: a longer wait makes `Thread.join` raise OverflowError, which
    the fail-open check would swallow, so the search would not wait at all (CCA NUM-001).
    """
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        _log.warning("%s=%r is not a finite number of seconds; using %s", name, raw, default)
        return default
    return min(max(0.0, value), threading.TIMEOUT_MAX)


def proposal_review_root(store: object, env: Mapping[str, str], policy: object) -> Path | None:
    """Return an eligible local root without resolving it on the event loop."""
    root = env.get("RECALL_INDEX_ROOT", "").strip()
    if not isinstance(store, LiteStore) or policy is not None or not root:
        return None
    if "\0" in root:
        return None
    try:
        return Path(root) if proposals_enabled(env) else None
    except ValueError as exc:
        _log.warning("local supersession review refused: %s", exc)
        return None


def pending_supersessions(store: object, root: Path) -> list[dict[str, str]]:
    """Project currently indexed local proposals independently of automatic refresh."""
    from recall.application.supersession_proposals import pending

    if not isinstance(store, LiteStore):
        return []
    try:
        return [proposal.to_dict() for proposal in pending(root, store=store)]
    except (OSError, sqlite3.Error) as exc:
        _log.warning("pending supersession proposals unreadable: %s", exc)
        return []


class LiteAutoRefresher:
    """Refreshes one lite store from one memo folder, in the background, for one server."""

    def __init__(
        self,
        store: LiteStore,
        embedder: Embedder,
        roots: list[Path],
        *,
        interval_s: float = DEFAULT_INTERVAL_S,
        wait_s: float = DEFAULT_WAIT_S,
        security_policy: SourceSecurityPolicy | None = None,
        security_context: AccessContext | None = None,
        budget: IndexBudget | None = None,
        clock: Callable[[], float] = time.monotonic,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._store, self._embedder, self._roots = store, embedder, roots
        self._interval_s, self._wait_s, self._clock = interval_s, wait_s, clock
        self._policy, self._context = security_policy, security_context
        self._budget = budget
        # The embedder settings this server was started with, which the guard compares with the
        # ones the store recorded before every refresh.
        self._env = dict(env or {})
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._last_check = -math.inf
        self._refreshed: str | None = None  # the snapshot fingerprint this server last saw current
        self._rescue_revision: int | None = None  # the corpus revision the last refresh left (CCA BUG-001)
        # The snapshot whose refresh last FAILED, and when it may be tried again. A failure that
        # repeats (embedder down, prune guard tripped) is retried after a doubling backoff, not
        # on every interval, each time stalling a search (CCA PERF-002).
        self._failed: str | None = None
        self._retry_at = -math.inf
        self._backoff_s = 0.0
        self._failure: str | None = None  # why this server's last refresh failed; None once one succeeds
        self._pending: Snapshot | None = None  # the check's snapshot, handed to the refresh it starts
        self._stopped = False

    @classmethod
    def from_env(
        cls,
        store: object,
        embedder: Embedder,
        env: Mapping[str, str],
        *,
        security_policy: SourceSecurityPolicy | None = None,
        security_context: AccessContext | None = None,
    ) -> LiteAutoRefresher | None:
        """A refresher for a lite store with `RECALL_INDEX_ROOT` set, unless switched off; else None.

        `security_policy` and `security_context` are the server's source policy and the context its
        own `recall_index` uses; the refresh applies them as that tool does (CCA SEC-001).
        """
        if not isinstance(store, LiteStore):
            return None
        if not _enabled(env):
            return None
        root = env.get("RECALL_INDEX_ROOT", "").strip()
        if not root:
            return None
        try:
            budget = budget_from_env(env)
        except ValueError as exc:
            # Unattended: a bad limit falls back to the defaults rather than to no limit at all.
            _log.warning("%s; the automatic refresh uses the default index budget", exc)
            budget = IndexBudget()
        return cls(
            store,
            embedder,
            [Path(root)],
            interval_s=_seconds(env, "RECALL_LITE_REFRESH_INTERVAL", DEFAULT_INTERVAL_S),
            wait_s=_seconds(env, "RECALL_LITE_REFRESH_WAIT", DEFAULT_WAIT_S),
            security_policy=security_policy,
            security_context=security_context,
            budget=budget,
            env=env,
        )

    def start(self) -> None:
        """The catch-up refresh. Returns at once; the refresh runs in a daemon thread."""
        self._kick()

    def before_retrieval(self, *, require_current: bool = False) -> None:
        """Check automatic refresh off the event loop, and refuse an unverified strict read."""
        try:
            current = self._check_before_retrieval(require_current)
            if not require_current:
                return
            with self._lock:
                if current is not None and not current.missing and (
                    current.fingerprint == self._refreshed and self._failure is None
                ):
                    return
        except Exception as exc:  # BROAD-CATCH: fail-closed in strict mode. Development keeps the existing index.
            _log.warning("lite auto refresh check failed: %s", exc)
        if require_current:
            raise TrustRefusal(
                code=TrustFailureCode.LITE_REFRESH_NOT_READY,
                calibration_status="not_checked",
                tenant_id=self._store.tenant,
                generation_id=None,
            )

    def _check_before_retrieval(self, require_current: bool) -> Snapshot | None:
        with self._lock:
            now = self._clock()
            if not require_current and now - self._last_check < self._interval_s:
                return None
            self._last_check = now
        current = snapshot(self._roots)
        fingerprint = current.fingerprint
        if fingerprint == self._refreshed:
            # A switch made while no memo changed starts no refresh, so it is asked here, a
            # meta read (CCA ENV-002).
            refusal = embedder_refusal(self._store, self._embedder, self._env)
            # The memory changed without its folder (a forget, or a person's `recall index`)
            # and no artifact was built for it, so every unscoped search refuses until a
            # refresh builds one. While that refresh is failing, its failure is kept.
            needs_refresh = refusal is None and (
                self._rescue_stale() or proposal_upgrade_ready(read_state(self._store.path))
            )
            with self._lock:
                if not needs_refresh:
                    self._failure = refusal
                    return current
                if now < self._retry_at:
                    return current
                self._pending = current
        else:
            if fingerprint == self._failed and self._refreshed_elsewhere(fingerprint):
                return current
            with self._lock:
                if fingerprint == self._failed and now < self._retry_at:
                    return current
                self._pending = current
        thread, started = self._kick()
        if thread is not None and (started or require_current):
            thread.join(self._wait_s)
            if require_current and not thread.is_alive():
                # A writer may have changed the folder while the refresh held the write lane.
                return snapshot(self._roots)
        return current

    def _rescue_stale(self) -> bool:
        """With the atomic rescue on, whether no artifact is in force for the memory as it is now.

        The current root and calibration also cover an artifact built by an index
        operation that never updated the refresh state file.
        """
        root = configured_root(self._store.tenant, self._env)
        if root is None:
            return False
        if (
            self._store.resolve_calibration().status is not CalibrationStatus.CERTIFIED
            and self._store.corpus_revision() == self._rescue_revision
        ):
            # No artifact is built without a certified calibration, and a refresh of the memory its
            # last refresh already calibrated cannot certify it (too little memory, a fit that did
            # not separate), so one started here would change nothing and start again every
            # interval, indefinitely (CCA BUG-001). A memory changed since (a forget, a person's
            # `recall index`) may refit and certify, so it still asks for one.
            return False
        return not artifact_in_force(self._store, root)

    def _refreshed_elsewhere(self, fingerprint: str) -> bool:
        """Did another refresher (a person's CLI run) bring this failing snapshot current? Then adopt it."""
        from recall.index_fingerprint import METADATA_RULE_VERSION

        state = read_state(self._store.path)
        if proposal_upgrade_ready(state):
            return False
        last = state.get("last_success") or {}
        if last.get("fingerprint") != fingerprint or last.get("stated") is None:
            return False
        if last.get("metadata_rule") != METADATA_RULE_VERSION:
            return False
        with self._lock:
            self._refreshed, self._failed, self._failure, self._backoff_s = fingerprint, None, None, 0.0
            self._retry_at = -math.inf  # see `_run`'s success
        return True

    def warning(self) -> str | None:
        """What a retrieval should tell the agent while refreshing fails, or None."""
        with self._lock:
            failure = self._failure
        if failure is None:
            return None
        # A failure `client_reason` withheld already names the command (CCA CODE-004).
        pointer = "recall lite refresh --check"
        tail = "" if pointer in failure else f" Run `{pointer}` for details."
        stop = "" if failure.endswith((".", "!", "?")) else "."
        return (
            "Memory refresh is failing, so memos changed since the last successful refresh are not "
            f"searchable yet: {failure}{stop}{tail}"
        )

    def stop(self, timeout_s: float = 10.0) -> None:
        """Start no more refreshes, and let a running one finish before the store closes.

        Called by the server's lifespan before it closes the store (CCA BUG-006): a refresh cut
        off by the close would record a closed-database FAILED as the last refresh.
        """
        with self._lock:
            self._stopped = True
            thread = self._thread
        if thread is not None:
            thread.join(timeout_s)

    def _kick(self) -> tuple[threading.Thread | None, bool]:
        """The refresh thread, started if none is running; and whether this call started it."""
        with self._lock:
            if self._stopped:
                return None, False
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="recall-lite-refresh", daemon=True)
                self._thread.start()
                return self._thread, True
            return self._thread, False

    def _run(self) -> None:
        with self._lock:
            before, self._pending = self._pending, None
        # Read before the refresh, so a write that lands after it (a forget from a shell) is not
        # taken for memory this refresh calibrated; a refresh that writes costs one more check.
        revision = self._store.corpus_revision()
        try:
            # In the background: a server is long-lived, so a refit can outlast this refresh.
            report = refresh(
                self._store,
                self._roots,
                self._embedder,
                background_calibration=True,
                security_policy=self._policy,
                security_context=self._context,
                budget=self._budget,
                before=before,
                key_root=self._roots[0],  # RECALL_INDEX_ROOT: the server's single root names files
                # The guard `recall lite refresh` applies, asked under the write lane; a server
                # cannot answer it with --force or --embedder (owner decision 2026-11-06), so a
                # refusal is a failed refresh whose reason retrievals carry.
                refusal_env=self._env,
            )
        except Exception as exc:  # BROAD-CATCH: fail-open  # logged; the next check retries
            _log.warning("lite auto refresh failed: %s", exc)
            with self._lock:
                self._failure = client_reason(str(exc), type(exc).__name__)
            return
        _log.info("lite auto refresh: %s (%s)", report.outcome.value, report.reason)
        with self._lock:
            if report.outcome in (Outcome.REFRESHED, Outcome.UNCHANGED) and report.facts_stated >= 0:
                self._refreshed, self._failed, self._backoff_s = report.fingerprint, None, 0.0
                # The retry time goes with the failure it was set for: the rescue rebuild a later
                # forget asks for gates on it alone, and waited out a cleared backoff (up to
                # MAX_BACKOFF_S) while every unscoped search refused.
                self._retry_at = -math.inf
                self._rescue_revision = revision
                self._failure = None
            elif report.outcome is Outcome.FAILED or report.facts_stated < 0:
                self._failure = report.stated if report.facts_stated < 0 else client_reason(report.reason, report.error_type)
                repeated = report.fingerprint == self._failed
                self._backoff_s = (
                    min(self._backoff_s * 2, MAX_BACKOFF_S) if repeated else max(2 * self._interval_s, MIN_BACKOFF_S)
                )
                self._failed = report.fingerprint
                self._retry_at = self._clock() + self._backoff_s
