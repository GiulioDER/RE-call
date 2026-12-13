"""Exercise the broken dotenv guard before Lite commands resolve their store."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from recall import cli
from recall.lite import setup as lite_setup


@pytest.mark.parametrize(
    "command",
    [("refresh",), ("refresh", "--check"), ("review", "list"), ("review", "accept", "claim-1")],
    ids=["refresh", "refresh-check", "review-list", "review-accept"],
)
def test_lite_commands_refuse_broken_dotenv_before_resolving_store(
    command: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#lite-commands-refuse-broken-dotenv"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_DOTENV_ERROR", ValueError("invalid setting"))
    monkeypatch.setattr(cli, "DEFAULT_DSN", "postgresql://localhost/unused")
    monkeypatch.delenv("RECALL_IGNORE_BROKEN_DOTENV", raising=False)
    monkeypatch.delenv("RECALL_SOURCE_POLICY_FILE", raising=False)
    fallback = Mock(side_effect=SystemExit("default Lite store resolution reached"))
    monkeypatch.setattr(lite_setup, "default_store_path", fallback)
    credential_guard = Mock()
    monkeypatch.setattr(cli, "_require_secure", credential_guard)

    with pytest.raises(SystemExit) as refused:
        cli.main(["lite", *command])

    fallback.assert_not_called()
    assert ".env exists but could not be applied" in str(refused.value)
    assert "RECALL_IGNORE_BROKEN_DOTENV=1" in str(refused.value)

    monkeypatch.setenv("RECALL_IGNORE_BROKEN_DOTENV", "1")
    with pytest.raises(SystemExit, match="default Lite store resolution reached"):
        cli.main(["lite", *command])

    fallback.assert_called_once_with(tmp_path)
    credential_guard.assert_not_called()
