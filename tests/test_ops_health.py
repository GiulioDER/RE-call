from concurrent.futures import ThreadPoolExecutor
from threading import Event

from recall.generation_types import NoActiveGeneration
from recall.ops.health import HealthController, route_response


class _ReadinessProbe:
    def __init__(self) -> None:
        self.first_probe_started = Event()
        self.finish_first_probe = Event()

    def check_schema(self) -> None:
        if self.first_probe_started.is_set():
            raise RuntimeError("database unavailable")
        self.first_probe_started.set()
        if not self.finish_first_probe.wait(timeout=10):
            raise RuntimeError("test did not release first probe")

    def check_rls_effective(self) -> bool:
        return True


def test_slow_readiness_result_keeps_newer_failure_cached() -> None:
    """See red_proofs.toml#readiness-older-probe-overwrites-cache."""
    probe = _ReadinessProbe()
    controller = HealthController(cache_seconds=60)
    controller.mark_started({"health_probe": probe})
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(route_response, controller, "readyz")
        try:
            assert probe.first_probe_started.wait(timeout=10)
            latest = route_response(controller, "readyz")
            assert latest[0] == 503
        finally:
            probe.finish_first_probe.set()
        earlier = first.result(timeout=10)

    assert route_response(controller, "readyz") == latest
    assert earlier == latest


def test_in_flight_readiness_does_not_publish_across_restart() -> None:
    """See red_proofs.toml#readiness-pre-restart-probe-overwrites-cache."""
    probe = _ReadinessProbe()
    controller = HealthController(cache_seconds=60)
    state = {"health_probe": probe}
    controller.mark_started(state)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(route_response, controller, "readyz")
        try:
            assert probe.first_probe_started.wait(timeout=10)
            controller.mark_stopped()
            controller.mark_started(state)
        finally:
            probe.finish_first_probe.set()
        earlier = first.result(timeout=10)

    assert route_response(controller, "readyz")[0] == 503
    assert earlier[0] == 503



def test_empty_reviewed_project_can_receive_first_approval() -> None:
    class Probe:
        enabled = True

        def check_schema(self) -> None:
            pass

        def check_rls_effective(self) -> bool:
            return True

        def team_decisions_enabled(self) -> bool:
            return self.enabled

        def has_active_generation(self) -> bool:
            return False

        def active_generation_id(self) -> str:
            raise NoActiveGeneration("no approved generation is readable")

    probe = Probe()
    state = {"health_probe": probe, "generation_mode": True}
    controller = HealthController(cache_seconds=0)
    controller.mark_started(state)
    assert controller.readiness()[0] == 503

    controller.mark_started({**state, "team_decision_review_profile": True})
    code, detail = controller.readiness()
    assert code == 200
    assert detail["checks"] == {
        "database": "ok", "schema": "ok", "rls": "ok", "active_generation": "review_only",
        "tenants": "1", "tenant_probes": "1", "calibration": "ok", "rate_limiter": "disabled",
    }

    probe.enabled = False
    assert controller.readiness()[0] == 503
