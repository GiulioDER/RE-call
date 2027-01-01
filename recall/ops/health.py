"""Small, dependency safe health controllers for ECS and load balancers."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from recall.observability import get_logger

_log = get_logger("ops.health")
_STARTING_READINESS = {"status": "starting", "database": "not_checked"}


def _generation_readiness(probe: object, *, review_profile: bool) -> str:
    if review_profile:
        project_enabled = getattr(probe, "team_decisions_enabled", None)
        if not callable(project_enabled) or not project_enabled():
            return "unconfigured"
        generation_available = getattr(probe, "has_active_generation", None)
        if not callable(generation_available):
            return "failed"
        # Review must be reachable to create or recover the first readable generation.
        return "ok" if generation_available() else "review_only"
    read_active = getattr(probe, "active_generation_id", None)
    return "ok" if callable(read_active) and read_active() else "failed"


@dataclass(frozen=True)
class _ReadinessObservation:
    order: int
    checked_at: float
    code: int
    detail: dict[str, object]


@dataclass
class HealthController:
    """Own startup and cached readiness state without exposing corpus data or secrets."""

    cache_seconds: float = 5.0
    started: bool = False
    startup_error: str | None = None
    runtime_state: dict[str, object] | None = None
    _state_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)
    _probe_order: int = field(default=0, init=False, repr=False)
    _startup_order: int = field(default=0, init=False, repr=False)
    _readiness_cache: _ReadinessObservation | None = field(default=None, init=False, repr=False)

    def mark_starting(self) -> None:
        with self._state_lock:
            self.started = False
            self.startup_error = None

    def mark_started(self, state: dict[str, object]) -> None:
        with self._state_lock:
            self.runtime_state = state
            self.started = True
            self.startup_error = None
            self._startup_order = self._probe_order
            self._readiness_cache = None

    def mark_failed(self, exc: BaseException) -> None:
        with self._state_lock:
            self.started = False
            self.startup_error = type(exc).__name__
            self.runtime_state = None

    def mark_stopped(self) -> None:
        with self._state_lock:
            self.started = False
            self.runtime_state = None

    def liveness(self) -> tuple[int, dict[str, object]]:
        return 200, {"status": "ok"}

    def startup(self) -> tuple[int, dict[str, object]]:
        with self._state_lock:
            if self.started:
                return 200, {"status": "started"}
            if self.startup_error is not None:
                return 503, {"status": "failed", "error": self.startup_error}
            return 503, {"status": "starting"}

    def readiness(self) -> tuple[int, dict[str, object]]:
        with self._state_lock:
            state = self.runtime_state
            if not self.started or state is None:
                return 503, dict(_STARTING_READINESS)
            now = time.monotonic()
            cached = self._readiness_cache
            if cached is not None and now - cached.checked_at < self.cache_seconds:
                return cached.code, dict(cached.detail)
            self._probe_order += 1
            order = self._probe_order

        probes = state.get("health_probes")
        if not isinstance(probes, (list, tuple)) or not probes:
            probes = [state.get("health_probe")]
        checks: dict[str, str] = {"database": "ok", "schema": "ok", "rls": "ok"}
        failures: list[str] = []
        control_plane = state.get("control_plane")
        if control_plane is not None:
            try:
                check_control_plane = getattr(control_plane, "check_readiness")
                check_control_plane()
                checks["control_plane"] = "ok"
            except Exception as exc:  # BROAD-CATCH: fail-closed
                checks["control_plane"] = "failed"
                failures.append("control_plane")
                _log.warning("control plane readiness failed: %s", type(exc).__name__)
        try:
            if any(probe is None for probe in probes):
                raise RuntimeError("no database probe")
            for index, probe in enumerate(probes):
                check_schema = getattr(probe, "check_schema")
                check_schema()
                check_rls = getattr(probe, "check_rls_effective")
                if not check_rls():
                    checks["rls"] = "failed"
                    failures.append(f"rls:{index}")
                if state.get("generation_mode"):
                    review_profile = state.get("team_decision_review_profile") is True
                    status = _generation_readiness(probe, review_profile=review_profile)
                    if status == "review_only":
                        checks.setdefault("active_generation", status)
                    elif status != "ok":
                        checks["active_generation"] = status
                        failures.append(f"active_generation:{index}")
            # /readyz is unauthenticated, so expose only the bounded probe count. The configured
            # tenant inventory remains in startup logs and runtime state, not a public endpoint.
            # `tenants` is a deprecated alias of `tenant_probes`: the probe count, not the tenant count.
            checks["tenants"] = str(len(probes))
            checks["tenant_probes"] = str(len(probes))
            if state.get("enterprise_readiness_ok") is False:
                checks["calibration"] = "failed"
                failures.append("calibration")
            else:
                checks["calibration"] = "ok"
        except Exception as exc:  # BROAD-CATCH: fail-closed
            checks["database"] = "failed"
            checks["schema"] = "unknown"
            failures.append("database")
            _log.warning("readiness probe failed: %s", type(exc).__name__)

        # Redis is deliberately reported but never gates database readiness. Reads have a bounded
        # fallback budget and writes fail closed when the shared limiter is unavailable.
        limiter = state.get("limiter")
        checks["rate_limiter"] = "configured" if limiter is not None else "disabled"
        detail: dict[str, object] = {
            "status": "ok" if not failures else "failed",
            "checks": checks,
            "failures": failures,
        }
        code = 503 if failures else 200
        with self._state_lock:
            if not self.started or order <= self._startup_order:
                return 503, dict(_STARTING_READINESS)
            cached = self._readiness_cache
            if cached is not None and cached.order > order:
                return cached.code, dict(cached.detail)
            self._readiness_cache = _ReadinessObservation(order, now, code, detail)
        return code, dict(detail)


def route_response(controller: HealthController, name: str) -> tuple[int, dict[str, object]]:
    """Return a route result for tests and the MCP custom route adapter."""
    if name == "livez":
        return controller.liveness()
    if name == "startupz":
        return controller.startup()
    if name == "readyz":
        return controller.readiness()
    raise ValueError(f"unknown health route: {name}")
