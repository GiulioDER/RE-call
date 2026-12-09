"""The MCP lifespan's refusals, and what it closes on each, in the order it closes them.

Characterisation of `recall_mcp.server_lifespan._make_lifespan` with no database: every name the
lifespan opens a resource through is replaced by a recorder that appends to one event list, so a
test reads the whole startup and teardown sequence as data. The real schema check, store, registry,
limiter, evaluation clock and settings activation are all stand-ins; what is under test is the
order the lifespan calls them in and what it releases when a phase refuses.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, cast

import pytest

import recall.schema
from recall_mcp import server_lifespan
from recall_mcp.settings import Settings
from tests.server_modules import setattr_on_server

_DSN = "postgresql://reader:secret@127.0.0.1:1/recall"


class _Health:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def mark_starting(self) -> None:
        self.events.append("health.starting")

    def mark_failed(self, exc: BaseException) -> None:
        self.events.append(f"health.failed:{type(exc).__name__}")

    def mark_started(self, _state: object) -> None:
        self.events.append("health.started")

    def mark_stopped(self) -> None:
        self.events.append("health.stopped")


class _Store:
    tenant = "default"

    def __init__(self, events: list[str], name: str = "store", *, schema_error: bool = False,
                 rls_error: bool = False) -> None:
        self.events = events
        self.name = name
        self.schema_error = schema_error
        self.rls_error = rls_error

    def check_schema(self) -> None:
        self.events.append(f"{self.name}.check_schema")
        if self.schema_error:
            raise RuntimeError("schema drift")

    def check_rls_effective(self) -> bool:
        self.events.append(f"{self.name}.check_rls")
        if self.rls_error:
            raise RuntimeError("rls probe failed")
        return True

    def close(self) -> None:
        self.events.append(f"{self.name}.close")


class _Registry:
    def __init__(self, events: list[str], **kwargs: object) -> None:
        self.events = events
        self.allowed_tenants = kwargs["allowed_tenants"]
        self.connection_budget = kwargs["connection_budget"]
        self.control_plane = None

    def get(self, tenant: str) -> _Store:
        self.events.append(f"registry.get:{tenant}")
        return _Store(self.events, f"probe[{tenant}]")

    def max_connections(self) -> int:
        return 4

    def close(self) -> None:
        self.events.append("registry.close")


class _Limiter:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    @property
    def limits(self) -> dict[str, object]:
        self.events.append("limiter.limits")
        raise RuntimeError("limits unreadable")

    async def close(self) -> None:
        self.events.append("limiter.close")


class _Worker:
    def __init__(self, events: list[str], name: str) -> None:
        self.events = events
        self.name = name

    def start(self) -> None:
        self.events.append(f"{self.name}.start")

    def stop(self) -> None:
        self.events.append(f"{self.name}.stop")


def _install_recorders(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    *,
    store: _Store | None = None,
    open_error: bool = False,
    compatible: bool = True,
    limiter: bool = False,
) -> None:
    """Replace every resource the lifespan opens with a recorder writing to `events`."""
    from recall.embeddings import HashingEmbedder

    setattr_on_server(monkeypatch, "make_embedder", lambda *_a, **_k: HashingEmbedder(dim=8))

    def _schema_status(*_args: object, **_kwargs: object) -> SimpleNamespace:
        events.append("schema_status")
        pending = [] if compatible else [SimpleNamespace(version="0042")]
        return SimpleNamespace(compatible=compatible, pending=pending)

    monkeypatch.setattr(recall.schema, "schema_status", _schema_status)

    def _open_legacy_store(*_args: object, **_kwargs: object) -> _Store:
        events.append("open_legacy_store")
        if open_error:
            raise ConnectionError("database unreachable")
        assert store is not None
        return store

    setattr_on_server(monkeypatch, "open_legacy_store", _open_legacy_store)
    setattr_on_server(
        monkeypatch, "StoreRegistry", lambda **kwargs: (events.append("StoreRegistry"), _Registry(events, **kwargs))[1]
    )
    clock = SimpleNamespace(
        from_env=lambda _env, *, lite: (lambda: datetime(2026, 1, 1, tzinfo=timezone.utc)),
        install=lambda _source: events.append("clock.install"),
        uninstall=lambda: events.append("clock.uninstall"),
    )
    setattr_on_server(monkeypatch, "eval_clock", clock)
    setattr_on_server(
        monkeypatch,
        "async_limiter_from_env",
        lambda _env: _Limiter(events) if limiter else None,
    )
    setattr_on_server(
        monkeypatch,
        "LiteAutoRefresher",
        SimpleNamespace(from_env=lambda *_a, **_k: _Worker(events, "refresher")),
    )
    setattr_on_server(
        monkeypatch,
        "RescueBuilder",
        SimpleNamespace(from_env=lambda *_a, **_k: _Worker(events, "rescue_builder")),
    )
    setattr_on_server(
        monkeypatch, "activate_runtime_settings", lambda _settings: events.append("settings.activate") or "token"
    )
    setattr_on_server(
        monkeypatch, "reset_runtime_settings", lambda token: events.append(f"settings.reset:{token}")
    )


def _settings() -> Settings:
    return Settings.from_env(
        {"RECALL_DSN": _DSN, "RECALL_EMBEDDER": "hashing", "RECALL_EMBED_CACHE": "off"}
    )


def _start(events: list[str], token_registry: object | None = None) -> BaseException | None:
    """Run the lifespan to its yield and back out; return what it raised, or None."""

    async def _drive() -> None:
        lifespan = server_lifespan._make_lifespan(
            cast(Any, token_registry), cast(Any, _Health(events)), _settings()
        )
        async with lifespan(cast(Any, None)):
            events.append("yield")

    try:
        asyncio.run(_drive())
    except Exception as exc:  # BROAD-CATCH: the test reads the refusal as data
        return exc
    return None


def test_a_served_lifespan_tears_down_in_its_fixed_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invariant: workers stop before the store closes, and the clock and settings go last.

    Cites red_proofs.toml#lifespan-teardown-stops-the-refresher.
    """
    events: list[str] = []
    _install_recorders(monkeypatch, events, store=_Store(events))

    error = _start(events)

    assert error is None
    assert events == [
        "health.starting",
        "clock.install",
        "schema_status",
        "open_legacy_store",
        "store.check_schema",
        "store.check_rls",
        "refresher.start",
        "settings.activate",
        "health.started",
        "yield",
        "refresher.stop",
        "rescue_builder.stop",
        "store.close",
        "health.stopped",
        "clock.uninstall",
        "settings.reset:token",
    ]


def test_a_migration_gap_refuses_before_any_store_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invariant: pending migrations refuse startup by name, and no store is opened.

    Cites red_proofs.toml#lifespan-migration-gap-is-not-refused.
    """
    events: list[str] = []
    _install_recorders(monkeypatch, events, store=_Store(events), compatible=False)

    error = _start(events)

    assert type(error).__name__ == "SchemaTooOld"
    assert str(error) == "database migrations pending: ['0042']; run `recall schema apply`"
    assert events == ["health.starting", "clock.install", "schema_status", "health.failed:SchemaTooOld"]


def test_a_store_that_cannot_open_leaves_the_clock_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invariant: a failure opening the backend marks health failed and closes nothing.

    The evaluation clock installed before it is left installed, as it was before the lifespan was
    split into phases. Cites red_proofs.toml#lifespan-open-failure-is-not-reported.
    """
    events: list[str] = []
    _install_recorders(monkeypatch, events, open_error=True)

    error = _start(events)

    assert isinstance(error, ConnectionError)
    assert events == [
        "health.starting",
        "clock.install",
        "schema_status",
        "open_legacy_store",
        "health.failed:ConnectionError",
    ]


def test_a_schema_check_failure_closes_the_store_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invariant: a store whose schema check fails is closed; the clock stays installed.

    Cites red_proofs.toml#lifespan-schema-failure-leaks-the-store.
    """
    events: list[str] = []
    _install_recorders(monkeypatch, events, store=_Store(events, schema_error=True))

    error = _start(events)

    assert isinstance(error, RuntimeError)
    assert events == [
        "health.starting",
        "clock.install",
        "schema_status",
        "open_legacy_store",
        "store.check_schema",
        "health.failed:RuntimeError",
        "store.close",
    ]


def test_a_readiness_failure_closes_the_store_and_then_the_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invariant: a refusal in the readiness gate closes the store, then uninstalls the clock.

    Cites red_proofs.toml#lifespan-readiness-failure-keeps-the-clock.
    """
    events: list[str] = []
    _install_recorders(monkeypatch, events, store=_Store(events, rls_error=True))

    error = _start(events)

    assert isinstance(error, RuntimeError)
    assert events == [
        "health.starting",
        "clock.install",
        "schema_status",
        "open_legacy_store",
        "store.check_schema",
        "store.check_rls",
        "health.failed:RuntimeError",
        "store.close",
        "clock.uninstall",
    ]


def test_a_readiness_failure_closes_the_limiter_before_the_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invariant: on an authenticated server, a gate failure after the limiter is built closes the
    limiter first and then the registry.

    Cites red_proofs.toml#lifespan-readiness-failure-leaks-the-limiter.
    """
    events: list[str] = []
    _install_recorders(monkeypatch, events, limiter=True)

    error = _start(events, SimpleNamespace(tenants=frozenset({"beta", "acme"})))

    assert isinstance(error, RuntimeError)
    assert events == [
        "health.starting",
        "clock.install",
        "schema_status",
        "StoreRegistry",
        "registry.get:acme",
        "registry.get:beta",
        "probe[acme].check_rls",
        "limiter.limits",
        "health.failed:RuntimeError",
        "limiter.close",
        "registry.close",
        "clock.uninstall",
    ]
