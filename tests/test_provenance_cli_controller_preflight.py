"""Offline coverage for the controller DSN checks: provenance commands and the fact writer."""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import Mock

import pytest
from psycopg.conninfo import conninfo_to_dict

from recall import cli, dsn_security, fact_current, fact_redaction, fact_retraction, store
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


_PUBLISHED_REMOTE_DSN = "postgresql://recall:recall@db.example.com:5432/facts"


def _fact_store(dsn: str) -> Mock:
    return Mock(spec=store.PgVectorStore, dsn=dsn, tenant=_TENANT, _statement_timeout_ms=0)


@pytest.fixture
def relations_checked(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The DSNs the writer check connected with; the connection itself is replaced."""
    checked: list[str] = []

    def in_public(dsn: str, *, operation: str) -> bool:
        checked.append(dsn)
        return True

    for name in ("PGSERVICE", "PGHOSTADDR", dsn_security.INSECURE_DSN_OPT_OUT):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(fact_retraction, "_fact_relations_in_public", in_public)
    return checked


@pytest.mark.parametrize(
    "select",
    [
        lambda serving, env: fact_retraction.fact_write_targets(serving, env),
        lambda serving, env: fact_retraction.fact_ledger_for(_fact_store(serving), env),
        lambda serving, env: fact_redaction.fact_redactor_for(_fact_store(serving), env),
    ],
    ids=["targets", "ledger", "redactor"],
)
def test_the_fact_writer_refuses_published_credentials_on_a_remote_host(
    relations_checked: list[str], select: Callable[[str, dict[str, str]], object],
) -> None:
    """red_proofs.toml#fact-writer-refuses-published-credentials"""
    serving = "postgresql://reader:fixture-reader-password@db.example.com:5432/facts"

    with pytest.raises(PermissionError, match=FACT_WRITE_DSN_ENV) as refused:
        select(serving, {FACT_WRITE_DSN_ENV: _PUBLISHED_REMOTE_DSN})

    assert relations_checked == []
    message = str(refused.value)
    assert dsn_security.INSECURE_DSN_OPT_OUT in message
    for private in ("recall:recall", "db.example.com", "fixture-reader-password"):
        assert private not in message


@pytest.mark.parametrize(
    ("host", "opt_out"), [("db.example.com", "1"), ("localhost", None)], ids=["opt-out", "local"],
)
def test_the_fact_writer_accepts_published_credentials_when_allowed(
    monkeypatch: pytest.MonkeyPatch, relations_checked: list[str], host: str, opt_out: str | None,
) -> None:
    """Control for the refusal above: it passes without the check too, so no ledger row names it."""
    if opt_out is not None:
        monkeypatch.setenv(dsn_security.INSECURE_DSN_OPT_OUT, opt_out)
    serving = f"postgresql://reader:fixture-reader-password@{host}:5432/facts"
    controller = f"postgresql://recall:recall@{host}:5432/facts"

    writer, reader = fact_retraction.fact_write_targets(serving, {FACT_WRITE_DSN_ENV: controller})

    assert relations_checked == [serving, controller]
    assert conninfo_to_dict(writer)["user"] == "recall"
    assert conninfo_to_dict(reader)["user"] == "reader"
