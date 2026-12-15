"""Offline coverage for the controller DSN checks on provenance commands."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from recall import cli, dsn_security, fact_current, fact_redaction, store
from recall.fact_retraction import FACT_WRITE_DSN_ENV


_SERVING_DSN = "postgresql:///serving-fixture"
_CONTROLLER_DSN = "controller-fixture"
_TENANT = "tenant-fixture"


@pytest.mark.parametrize(
    "command",
    [("rebuild",), ("rebuild", "--reconcile"), ("erase", "--yes")],
    ids=["rebuild", "reconcile", "erase"],
)
def test_provenance_checks_the_controller_dsn_before_opening_an_adapter(
    monkeypatch: pytest.MonkeyPatch, command: tuple[str, ...],
) -> None:
    """red_proofs.toml#provenance-checks-controller-dsn"""
    status = fact_current.CurrentFactsStatus(_TENANT, 0, 0, 0, "table", None)
    materializer = Mock()
    materializer.return_value.status.return_value = status
    materializer.return_value.rebuild.return_value = status
    materializer.return_value.reconcile.return_value = 0
    redactor = Mock()
    redactor.return_value.redact.return_value = fact_redaction.RedactionReport()
    checked: list[str] = []

    def require_secure_dsn(dsn: str) -> None:
        checked.append(dsn)
        if dsn == _CONTROLLER_DSN:
            raise PermissionError("fixture controller rejected")

    monkeypatch.setattr(cli, "_DOTENV_ERROR", None)
    monkeypatch.setenv(FACT_WRITE_DSN_ENV, _CONTROLLER_DSN)
    monkeypatch.setattr(cli, "require_secure_dsn", require_secure_dsn)
    monkeypatch.setattr(dsn_security, "require_secure_dsn", require_secure_dsn)
    monkeypatch.setattr(store, "require_secure_dsn", require_secure_dsn)
    monkeypatch.setattr(fact_current, "PostgresCurrentFacts", materializer)
    monkeypatch.setattr(fact_redaction, "PostgresFactRedactor", redactor)
    prefix = ["--serving-dsn", _SERVING_DSN, "--tenant", _TENANT, "provenance"]

    cli.main([*prefix, "rebuild", "--check"])
    assert checked == [_SERVING_DSN]
    materializer.assert_called_once_with(_SERVING_DSN, tenant_id=_TENANT)
    materializer.reset_mock()
    checked.clear()

    refusal = None
    try:
        cli.main([*prefix, *command])
    except (PermissionError, SystemExit) as exc:
        refusal = str(exc)

    assert checked == [_SERVING_DSN, _CONTROLLER_DSN]
    assert refusal is not None and "fixture controller rejected" in refusal
    materializer.assert_not_called()
    redactor.assert_not_called()
