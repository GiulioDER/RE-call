"""Ordinary malformed CLI inputs should produce actionable diagnostics."""

from pathlib import Path
from typing import Any

import pytest

from recall.cli import main
from recall.cli_commands import dashboard_cmd
from tests.conftest import requires_db
from tests.test_calibration_carry_forward import carry_tenant as carry_tenant

DSN = "postgresql://cli-double@127.0.0.1:1/none"


@pytest.mark.parametrize("fraction", ["1.5", "nan", "abc"], ids=["out-of-range", "nonfinite", "nonnumeric"])
def test_drift_reports_invalid_screen_delta(fraction: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Red proof: red_proofs.toml#calibration-drift-reports-invalid-screen-delta

    Also: red_proofs.toml#calibration-drift-reports-nonnumeric-screen-delta.
    """
    argv = ["--serving-dsn", DSN, "calibration", "drift", "--generation", "gen_demo", "--screen-delta", fraction]
    with pytest.raises((SystemExit, ValueError)) as outcome:
        main(argv)

    assert isinstance(outcome.value, SystemExit), "invalid screen delta escaped the CLI"
    assert outcome.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "--screen-delta" in diagnostic
    assert "between 0 and 1" in diagnostic


@pytest.mark.parametrize(("payload", "detail"), [
    ("{", "invalid manifest JSON"),
    ('{"schema_version":null,"objects":[]}', "int() argument"),
    ('{"schema_version":1e309,"objects":[]}', "cannot convert float infinity"),
], ids=["syntax", "field", "overflow"])
def test_generation_build_reports_invalid_manifest_json(
    payload: str, detail: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red proof: red_proofs.toml#generation-build-reports-invalid-manifest

    Also: red_proofs.toml#generation-manifest-reports-numeric-overflow.
    """
    monkeypatch.setenv("RECALL_ENV", "development")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(payload, encoding="utf-8")

    with pytest.raises((SystemExit, OverflowError, TypeError, ValueError)) as outcome:
        main(["--serving-dsn", DSN, "generation", "build", str(manifest)])

    assert isinstance(outcome.value, SystemExit), "invalid manifest escaped the CLI"
    assert "recall generation build" in str(outcome.value)
    assert detail in str(outcome.value)


@pytest.mark.parametrize("spec", ["\N{SUPERSCRIPT TWO}:5432", "5432:\N{SUPERSCRIPT TWO}"],
                         ids=["local", "remote"])
def test_dashboard_reports_invalid_tunnel_ports(
    spec: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Red proof: red_proofs.toml#dashboard-reports-invalid-tunnel-ports."""
    monkeypatch.setattr(dashboard_cmd, "_database", lambda *_args, **_kwargs: None)

    def unexpected_io(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("dashboard performed network or process I/O before rejecting malformed ports")

    monkeypatch.setattr(dashboard_cmd, "_port_open", unexpected_io)
    monkeypatch.setattr(dashboard_cmd.subprocess, "Popen", unexpected_io)

    with pytest.raises((SystemExit, ValueError)) as outcome:
        main(["dashboard", "--root", str(tmp_path), "--no-browser", "--tunnel", "test-host", "--tunnel-ports", spec])

    assert isinstance(outcome.value, SystemExit), "invalid tunnel port escaped the CLI"
    assert outcome.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "--tunnel-ports" in diagnostic
    assert "LOCAL:REMOTE" in diagnostic



def test_generation_auto_recalibrates_a_stable_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red proof: red_proofs.toml#generation-auto-recalibrates-stable-child."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    import recall.calibration_v2 as calibration
    import recall.drift as drift
    from recall.cli_commands import generation_cmd
    from recall.generations import GenerationManager

    monkeypatch.setenv("RECALL_AUTO_CALIBRATE", "auto")
    monkeypatch.setattr(GenerationManager, "validate", lambda _, generation_id: SimpleNamespace(
        generation_id=generation_id, sources=100, chunks=100,
    ))
    monkeypatch.setattr(GenerationManager, "_connect", lambda _: nullcontext())
    monkeypatch.setattr(GenerationManager, "_load_identity", lambda *_: (None, None))
    monkeypatch.setattr(calibration, "_require_runtime_embedder", lambda *_: None)
    monkeypatch.setattr(generation_cmd, "_make_embedder", lambda _: SimpleNamespace(name="fixture", dim=64))
    monkeypatch.setattr(drift, "evaluate_drift", lambda *_args, **_kwargs: SimpleNamespace(
        needs_action=False, format=lambda: "STABLE",
    ))
    recalibrated: list[str] = []

    def recalibrate(_repo: object, generation_id: str, _embedder: object) -> SimpleNamespace:
        recalibrated.append(generation_id)
        return SimpleNamespace(action="carried_forward", reason="fixture")

    monkeypatch.setattr(drift, "auto_recalibrate", recalibrate)
    main(["--serving-dsn", DSN, "generation", "validate", "stable_child"])
    assert recalibrated == ["stable_child"]


def test_failed_calibration_export_preserves_previous_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red proof: red_proofs.toml#calibration-export-preserves-previous-bundle."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from recall import atomic_write
    from recall.calibration_v2_bundle import write_calibration_bundle

    target = tmp_path / "bundle.json"
    previous = b'{"value":"previous"}\n'
    target.write_bytes(previous)
    real_open = open

    @contextmanager
    def interrupted_write(path: Path, *args: Any, **kwargs: Any):
        with real_open(path, *args, **kwargs) as stream:
            def write(_data: bytes) -> None:
                stream.write(b"{")
                raise OSError("simulated disk full")

            yield SimpleNamespace(write=write)

    def open_path(path: Path, mode: str = "r", *args: Any, **kwargs: Any):
        if mode == "wb" and path.is_relative_to(tmp_path):
            return interrupted_write(path, mode, *args, **kwargs)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)
    monkeypatch.setattr(atomic_write, "open", open_path, raising=False)
    with pytest.raises(OSError, match="simulated disk full"):
        write_calibration_bundle({"value": "updated"}, target)
    assert target.read_bytes() == previous


@requires_db
def test_manual_drift_reports_a_same_width_embedder_mismatch(
    carry_tenant: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Red proof: red_proofs.toml#calibration-drift-rejects-mismatched-embedder."""
    import json

    from recall.calibration_v2 import CalibrationRepository
    from recall.cli_commands import calibration_cmd
    from tests.conftest import TEST_DSN
    from tests.test_calibration_carry_forward import _bodies, _CarryEmbedder, _labels, _ready

    tenant, manager = carry_tenant
    repository = CalibrationRepository(TEST_DSN, tenant)
    right_model = _CarryEmbedder()
    parent = _ready(manager, right_model, _bodies(), "v1")
    repository.publish(repository.calibrate(parent, _labels(), right_model).calibration_id)
    child = _ready(manager, right_model, _bodies(added=2), "v2")

    monkeypatch.setattr(calibration_cmd, "_make_embedder", lambda _: _CarryEmbedder(model="different-model"))
    argv = ["--serving-dsn", TEST_DSN, "--tenant", tenant, "calibration", "drift",
            "--generation", child, "--screen-delta", "0", "--json"]
    main(argv)
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "recalibrate_recommended", "wrong-model scores entered the drift verdict"
    assert "pipeline identity" in report["reason"]

    monkeypatch.setattr(calibration_cmd, "_make_embedder", lambda _: right_model)
    main(argv)
    matching_report = json.loads(capsys.readouterr().out)
    assert matching_report["verdict"] == "stable"
    assert matching_report["probe"] is not None




def test_manifest_verify_reports_invalid_json(tmp_path: Path) -> None:
    """Red proof: red_proofs.toml#generation-build-reports-invalid-manifest."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{", encoding="utf-8")

    with pytest.raises((SystemExit, ValueError)) as outcome:
        main(["--serving-dsn", DSN, "manifest", "verify", str(manifest)])

    assert isinstance(outcome.value, SystemExit), "invalid manifest escaped the CLI"
    assert "recall manifest verify" in str(outcome.value)
    assert "invalid manifest JSON" in str(outcome.value)



def test_calibration_export_reports_atomic_output_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red proof: red_proofs.toml#calibration-export-reports-output-refusal."""
    import os
    from contextlib import contextmanager
    from types import SimpleNamespace

    from recall import calibration_admin
    from recall.calibration_v2_bundle import write_calibration_bundle

    target = tmp_path / "bundle.json"
    previous = b'{"value":"previous"}\n'
    target.write_bytes(previous)
    alias = tmp_path / "alias.json"
    os.link(target, alias)

    @contextmanager
    def open_admin(*_args: Any, **_kwargs: Any):
        yield SimpleNamespace(export=lambda _, output: write_calibration_bundle({"value": "updated"}, output))

    monkeypatch.setattr(calibration_admin, "open_calibration_admin", open_admin)
    with pytest.raises((SystemExit, OSError)) as outcome:
        main(["--serving-dsn", DSN, "calibration", "export", "cal_demo", "--output", str(target)])

    assert isinstance(outcome.value, SystemExit), "atomic output refusal escaped the CLI"
    assert "cannot export calibration" in str(outcome.value)
    assert "hard links" in str(outcome.value)
    assert target.read_bytes() == alias.read_bytes() == previous
