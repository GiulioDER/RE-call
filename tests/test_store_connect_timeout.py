"""The connection timeout every PostgreSQL client hands libpq is never zero and never shortened."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from recall.calibration_v2 import CalibrationRepository
from recall.control_plane import ControlPlane
from recall.pool import SharedPool
from recall.store import PgVectorStore


class _Dialled(Exception):
    """Raised by the fake `psycopg.connect`, so no test opens a connection."""


def _pool(seconds: Any) -> None:
    SharedPool("dsn", connect_timeout_s=seconds)._connect_dedicated()


def _pool_override(seconds: Any) -> None:
    SharedPool("dsn", connect_kwargs={"connect_timeout": seconds})._connect_dedicated()


def _store(seconds: Any) -> None:
    PgVectorStore("dsn", dim=8, connect_timeout_s=seconds)._connect()


def _calibrations(seconds: Any) -> None:
    CalibrationRepository("dsn", "tenant", connect_timeout_s=seconds).list_records()


def _control_plane(seconds: Any) -> None:
    ControlPlane("dsn", connect_timeout_s=seconds)._connect()


CLIENTS = pytest.mark.parametrize(
    "client",
    [_pool, _pool_override, _store, _calibrations, _control_plane],
    ids=["pool", "pool-override", "store", "calibrations", "control-plane"],
)


@pytest.fixture
def dialled(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: list[Any] = []

    def connect(*_args: Any, **kwargs: Any) -> None:
        seen.append(kwargs.get("connect_timeout"))
        raise _Dialled

    monkeypatch.setattr("psycopg.connect", connect)
    return seen


@CLIENTS
def test_a_fractional_timeout_reaches_libpq_rounded_up(
    client: Callable[[Any], None], dialled: list[Any]
) -> None:
    """red_proofs.toml#connect-timeout-truncated"""
    for seconds in (0.001, 0.5, 1, 2.5, 7):
        with pytest.raises(_Dialled):
            client(seconds)
    assert dialled == [1, 1, 1, 3, 7]
    assert all(type(value) is int for value in dialled)


@CLIENTS
@pytest.mark.parametrize("seconds", [0, -1, -0.5, math.nan, math.inf, True, "5"])
def test_a_timeout_libpq_would_read_as_no_limit_is_refused(
    client: Callable[[Any], None], seconds: Any, dialled: list[Any]
) -> None:
    """red_proofs.toml#connect-timeout-zero-accepted"""
    raised: Exception | None = None
    try:
        client(seconds)
    except Exception as error:
        raised = error
    assert isinstance(raised, ValueError), raised
    assert "connect_timeout_s must be a positive, finite number of seconds" in str(raised)
    assert dialled == []


def test_a_store_without_a_timeout_still_sends_none(dialled: list[Any]) -> None:
    """A control that passes on the old code too: `None` stays the caller's explicit choice."""
    with pytest.raises(_Dialled):
        _store(None)
    assert dialled == [None]
