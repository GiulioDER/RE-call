"""Lite review binds its selectors before consulting the proposal queue."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from recall.application import supersession_proposals
from recall.lite import LiteStore
from recall.security_policy import SOURCE_POLICY_ENV
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # pytest registers the autouse fixture by import


@pytest.mark.parametrize(
    ("selector", "value"),
    [
        pytest.param("--tenant", "unmatched-label", id="tenant"),
        pytest.param("--table", "scratch_chunks", id="table"),
    ],
)
@pytest.mark.parametrize("action", ["list", "reject"])
def test_lite_review_refuses_target_before_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selector: str, value: str, action: str,
) -> None:
    """red_proofs.toml#lite-review-validates-target-before-work"""
    monkeypatch.delenv(SOURCE_POLICY_ENV, raising=False)
    db = tmp_path / "memory.db"
    with LiteStore(db, dim=8, tenant="fixture-tenant"):
        pass

    pending = Mock(return_value=())
    prepare = Mock(return_value=object())
    decide = Mock(return_value={"decision": "rejected"})
    monkeypatch.setattr(supersession_proposals, "pending", pending)
    monkeypatch.setattr(supersession_proposals, "prepare", prepare)
    monkeypatch.setattr(supersession_proposals, "decide", decide)

    command = ["lite", "review", action]
    if action == "reject":
        command.append("fixture-claim")
    command.extend(("--store", str(db), "--memory", str(tmp_path)))
    matching = ["--tenant", "fixture-tenant", "--table", "chunks"]
    for accepted in (command, [*matching, *command]):
        output = run_cli(accepted)
        assert "EXIT:" not in output and "RAISED:" not in output, output
    expected = (2, 0, 0) if action == "list" else (0, 2, 2)
    assert (pending.call_count, prepare.call_count, decide.call_count) == expected
    for handler in (pending, prepare, decide):
        handler.reset_mock()

    output = run_cli([selector, value, *command])

    assert (pending.call_count, prepare.call_count, decide.call_count) == (0, 0, 0), output
    assert "EXIT:" in output and selector in output and value in output, output
