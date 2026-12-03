from __future__ import annotations

import hashlib
import json
import sys

import pytest

from scripts import run_query_construction_batch as batch
from scripts.run_query_construction_batch import _assert_generation, _server_command
from scripts.run_live_tty_graph_precision import SSH_HOST_ENV


PINNED = "gen_clean"


def test_pinned_generation_accepts_construction_and_retrieval_shapes():
    _assert_generation({"generation": {"generation_id": PINNED}}, PINNED)
    _assert_generation({"generation_id": PINNED}, PINNED)
    _assert_generation({"retrieval": {"generation_id": PINNED}}, PINNED)


def test_pinned_generation_rejects_missing_or_different_binding():
    with pytest.raises(RuntimeError, match="generation mismatch"):
        _assert_generation({"generation": {"generation_id": "gen_other"}}, PINNED)
    with pytest.raises(RuntimeError, match="generation mismatch"):
        _assert_generation({"status": "complete"}, PINNED)


def test_server_command_only_sets_a_pin_when_requested():
    """Red proof: ``red_proofs.toml#benchmark-query-host-ignores-config``."""
    _, unpinned = _server_command(
        "memory", "voyage:voyage-4", "/srv/memory", "fast", None, ssh_host="benchmark-one"
    )
    _, pinned = _server_command(
        "memory", "voyage:voyage-4", "/srv/memory", "fast", PINNED, ssh_host="benchmark-two"
    )

    assert unpinned[-2] == "benchmark-one"
    assert pinned[-2] == "benchmark-two"
    assert "RECALL_BENCHMARK_PIN=1" in unpinned[-1]
    assert "RECALL_PINNED_GENERATION_ID=" not in unpinned[-1]
    assert "RECALL_PINNED_GENERATION_ID=gen_clean" in pinned[-1]


def test_resume_rejects_checkpoint_from_another_benchmark_host(monkeypatch, tmp_path):
    """Red proof: ``red_proofs.toml#benchmark-resume-ignores-destination``."""
    source = tmp_path / "input.json"
    source.write_text("[{}]", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint.jsonl"
    argv = [
        "run_query_construction_batch",
        str(source),
        str(tmp_path / "output.json"),
        "--checkpoint", str(checkpoint),
        "--index-root", "/srv/memory",
        "--api-key-env", "BENCHMARK_TEST_API_KEY",
    ]
    monkeypatch.delenv("BENCHMARK_TEST_API_KEY", raising=False)
    monkeypatch.setenv(SSH_HOST_ENV, "benchmark-one")

    def save_metadata(*, path, expected_settings, resume):
        assert not resume
        path.write_text(json.dumps({"type": "meta", "settings": expected_settings}), encoding="utf-8")
        return {}

    with monkeypatch.context() as first_run:
        first_run.setattr(sys, "argv", argv)
        first_run.setattr(batch, "_load_checkpoint", save_metadata)
        with pytest.raises(SystemExit, match="BENCHMARK_TEST_API_KEY is required"):
            batch.main()

    assert "benchmark-one" not in checkpoint.read_text(encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    with pytest.raises(SystemExit, match="BENCHMARK_TEST_API_KEY is required"):
        batch.main()

    monkeypatch.setenv(SSH_HOST_ENV, "benchmark-two")
    with pytest.raises(SystemExit, match="checkpoint settings do not match"):
        batch.main()


def test_query_launch_and_checkpoint_share_configured_alias(monkeypatch, tmp_path):
    """Red proof: ``red_proofs.toml#benchmark-query-launch-drifts-from-checkpoint``."""
    alias = "benchmark-one"
    source = tmp_path / "input.json"
    source.write_text("[{}]", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint.jsonl"
    monkeypatch.setenv(SSH_HOST_ENV, alias)
    monkeypatch.setenv("BENCHMARK_TEST_API_KEY", "synthetic")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_query_construction_batch",
            str(source),
            str(tmp_path / "output.json"),
            "--checkpoint", str(checkpoint),
            "--index-root", "/srv/memory",
            "--api-key-env", "BENCHMARK_TEST_API_KEY",
        ],
    )

    def stop_ssh(_executable, command, **_kwargs):
        destination = command[-2]
        assert destination == alias
        meta = json.loads(checkpoint.read_text(encoding="utf-8"))
        assert meta["settings"]["ssh_host_sha256"] == hashlib.sha256(destination.encode("utf-8")).hexdigest()
        raise SystemExit("transport stopped")

    monkeypatch.setattr(batch, "_ssh_stdio_client", stop_ssh)
    with pytest.raises(SystemExit, match="transport stopped"):
        batch.main()
