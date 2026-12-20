"""`recall.generation_promotion`: what a promotion builds before the transaction makes it serve.

No database: the manager is a double and both builds are replaced by recorders. The transaction's
own check of the artifact is tested against PostgreSQL in `tests/test_generation_rescue.py`.
"""

from __future__ import annotations

import pytest


class _Manager:
    tenant_id = "t"
    dsn = "postgresql://fake"
    rescue_env: dict[str, str] = {}

    def __init__(self, *, certification_required: bool, calibration: str) -> None:
        self.certification_required = certification_required
        self._calibration = calibration
        self.calibration_reads: list[str] = []
        self.promoted: list[tuple[str, bool]] = []

    def calibration_status_for(self, generation_id: str) -> str:
        self.calibration_reads.append(generation_id)
        return self._calibration

    def promote(self, generation_id: str, *, unsafe_development: bool) -> None:
        self.promoted.append((generation_id, unsafe_development))


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import recall.compiled_graph.service as graph_service
    from recall.application import generation_artifacts as generation_rescue

    seen: list[str] = []
    monkeypatch.setattr(
        generation_rescue, "ensure_for_promotion", lambda *args, **kwargs: seen.append("rescue") or "built"
    )
    monkeypatch.setattr(graph_service, "ensure_for_generation", lambda *args: seen.append("graph") or "")
    return seen


@pytest.mark.parametrize(
    ("calibration", "expected_builds", "expected_report"),
    [("certified", ["rescue"], "built"), ("missing", ["graph"], "")],
)
def test_a_development_promotion_builds_the_rescue_only_for_a_certified_generation(
    builds: list[str], calibration: str, expected_builds: list[str], expected_report: str
) -> None:
    """An artifact serves only beside a certified calibration: a development promotion of such a
    generation builds it, as the CLI always did, and one without builds the compiled graph alone,
    as a development desktop upload always did.
    Red proof: red_proofs.toml#development-promotion-skips-a-buildable-rescue.
    """
    from recall import generation_promotion

    manager = _Manager(certification_required=False, calibration=calibration)
    manager.rescue_env = {"RECALL_ATOMIC_RESCUE_MODE": "active"}

    report = generation_promotion.promote(manager, "gen_1", lambda: None)  # type: ignore[arg-type]  # a double with the attributes promote reads

    assert builds == expected_builds
    assert report == expected_report
    assert manager.promoted == [("gen_1", True)], "a development promotion passes the development flag"


@pytest.mark.parametrize(
    "rescue_env",
    [
        pytest.param({}, id="off"),
        pytest.param(
            {"RECALL_ATOMIC_RESCUE_MODE": "active", "RECALL_ATOMIC_RESCUE_MODE_BY_TENANT": "t:off"},
            id="tenant-off",
        ),
    ],
)
def test_development_preparation_skips_calibration_when_rescue_is_off(
    monkeypatch: pytest.MonkeyPatch, rescue_env: dict[str, str]
) -> None:
    """Red proof: red_proofs.toml#development-preparation-reads-calibration-with-rescue-off."""
    from recall import generation_promotion
    from recall.compiled_graph import service as graph_service

    builds: list[str] = []
    monkeypatch.setattr(graph_service, "ensure_for_generation", lambda *args: builds.append("graph"))
    manager = _Manager(certification_required=False, calibration="certified")
    manager.rescue_env = rescue_env

    report = generation_promotion.promote(manager, "gen_1", lambda: None)  # type: ignore[arg-type]  # manager and embedder are doubles

    assert manager.calibration_reads == []
    assert builds == ["graph"]
    assert report == ""
    assert manager.promoted == [("gen_1", True)]


def test_development_preparation_reports_graph_diagnostics_with_rescue_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Red proof: red_proofs.toml#inactive-rescue-preparation-drops-graph-diagnostics."""
    from recall import generation_promotion
    from recall.compiled_graph import service as graph_service

    diagnostic = "compiled graph preparation requires a configured root"
    monkeypatch.setattr(graph_service, "ensure_for_generation", lambda *args: diagnostic)
    manager = _Manager(certification_required=False, calibration="certified")

    with caplog.at_level("INFO"):
        generation_promotion.promote(manager, "gen_1", lambda: None)  # type: ignore[arg-type]  # manager and embedder are doubles

    assert diagnostic in caplog.text


def test_a_certified_promotion_builds_the_rescue_before_it_promotes(builds: list[str]) -> None:
    """The build runs before the transaction, and a certified promotion asks for no development flag."""
    from recall import generation_promotion

    manager = _Manager(certification_required=True, calibration="missing")
    steps: list[str] = []

    generation_promotion.promote(
        manager, "gen_1", lambda: None, on_step=lambda step, generation_id: steps.append(step)  # type: ignore[arg-type]  # a double
    )

    assert builds == ["rescue"]
    assert steps == ["rescue", "promote"]
    assert manager.promoted == [("gen_1", False)]
