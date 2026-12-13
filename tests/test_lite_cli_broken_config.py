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


def test_dashboard_refuses_broken_dotenv_before_using_its_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """red_proofs.toml#dashboard-refuses-broken-dotenv-root-fallback"""
    from recall.dashboard import server

    monkeypatch.chdir(tmp_path)
    memo_root = tmp_path / "memos"
    memo_root.mkdir()
    monkeypatch.setattr(cli, "_DOTENV_ERROR", ValueError("invalid setting"))
    monkeypatch.setattr(cli, "DEFAULT_DSN", "postgresql://localhost/unused")
    for key in (
        "RECALL_INDEX_ROOT", "RECALL_IGNORE_BROKEN_DOTENV", "RECALL_SERVING_DSN", "RECALL_DSN",
        "RECALL_DASHBOARD_DSN_FILE", "RECALL_DASHBOARD_TUNNEL", "RECALL_DASHBOARD_CONFIG_HOST",
        "RECALL_DASHBOARD_TENANTS",
    ):
        monkeypatch.delenv(key, raising=False)
    serve = Mock()
    monkeypatch.setattr(server, "serve", serve)
    argv = ["dashboard", "--no-browser"]

    refusal = None
    try:
        cli.main(argv)
    except SystemExit as exc:
        refusal = str(exc)
    capsys.readouterr()
    serve.assert_not_called()
    assert refusal is not None
    assert ".env exists but could not be applied" in refusal
    assert "RECALL_INDEX_ROOT" in refusal
    assert "RECALL_IGNORE_BROKEN_DOTENV=1" in refusal

    cli.main([*argv, "--root", str(memo_root)])
    serve.assert_called_once()
    assert serve.call_args.args[0].root == memo_root.resolve()

    monkeypatch.setenv("RECALL_INDEX_ROOT", str(memo_root))
    serve.reset_mock()
    cli.main(argv)
    serve.assert_called_once()
    assert serve.call_args.args[0].root == memo_root.resolve()

    monkeypatch.delenv("RECALL_INDEX_ROOT")
    monkeypatch.setenv("RECALL_IGNORE_BROKEN_DOTENV", "1")
    serve.reset_mock()
    cli.main(argv)
    serve.assert_called_once()
    assert serve.call_args.args[0].root == tmp_path.resolve()

    monkeypatch.delenv("RECALL_IGNORE_BROKEN_DOTENV")
    monkeypatch.setattr(cli, "_DOTENV_ERROR", None)
    serve.reset_mock()
    cli.main(argv)
    serve.assert_called_once()
    assert serve.call_args.args[0].root == tmp_path.resolve()
