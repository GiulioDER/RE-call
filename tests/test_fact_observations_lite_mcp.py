"""`recall_observe_fact` end to end on a lite server: a registered probe refutes an applied fact,
`recall_current_facts` serves it under `refuted` beside the observation, a contradicting write is
refused, and the measured value is applied with no link."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Iterator
from contextvars import Context
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from recall import eval_clock, fact_probes
from recall.lite import LiteStore
from recall.lite.writer_lock import LiteWriterBusy
from recall.application import provenance
from recall_mcp.settings import runtime_environment
from tests.test_lite_calibration import _write_memos
from tests.test_fact_probes import BACKTRACKS_OUTPUT, searches_here
from tests.test_lite_mcp import _card_ids, _fact_memo, _serve
from tests.test_lite_mcp import lite_env  # noqa: F401 (the fixture is used by name)
from tests.test_lite_writer_lock import _hold_in_thread

TEA = {"namespace": "memory", "subject": "user", "predicate": "drink", "object": "tea"}
COFFEE = {"namespace": "memory", "subject": "user", "predicate": "drink", "object": "coffee"}


def _registry(tmp_path: Path, reading: Path, tenant: str = "default") -> Path:
    path = tmp_path / "probes.toml"
    path.write_text(
        "[[probe]]\n"
        'id = "drink"\n'
        f'tenant = "{tenant}"\n'
        'namespace = "memory"\nsubject = "user"\npredicate = "drink"\n'
        'kind = "file"\n'
        f"path = {json.dumps(str(reading))}\n"
        'parser = "exact"\n',
        encoding="utf-8",
    )
    return path


def test_a_probe_refutes_a_fact_and_gates_the_next_write(
    lite_env: dict[str, str], tmp_path: Path  # noqa: F811 (the imported fixture, by name)
) -> None:
    """red_proofs.toml#observation-listing-ignores-refutation"""
    _write_memos(tmp_path / "mem", 48)
    _fact_memo(tmp_path / "mem" / "user-drink.md", TEA)
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    env = {**lite_env, "RECALL_PROBE_REGISTRY": str(_registry(tmp_path, reading))}

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        await call("recall_index", path=str(tmp_path / "mem"))
        tea_ids = _card_ids(await call("recall_evidence", query="user drink tea"))
        applied = json.loads(await call("recall_apply_fact", request_id="r1", evidence_card_ids=tea_ids, **TEA))
        assert applied["decision_code"] == "APPLIED", applied

        observed = json.loads(await call("recall_observe_fact", probe="drink"))
        assert observed["recorded"] is True, observed
        assert observed["observation"]["value"] == "coffee"
        assert observed["fits"] == [] and [r["fact"]["object"] for r in observed["refuted"]] == ["tea"]

        current = json.loads(await call("recall_current_facts"))
        assert current["facts"] == [], current
        assert current["refuted"][0]["refuted_by"][0]["value"] == "coffee"

        again = json.loads(await call("recall_observe_fact", probe="drink"))
        assert again["recorded"] is False and "less than 60 s" in again["error"], again
        unknown = json.loads(await call("recall_observe_fact", probe="nope"))
        assert unknown["recorded"] is False and "not registered" in unknown["error"], unknown

        refused = json.loads(await call("recall_apply_fact", request_id="r2", evidence_card_ids=tea_ids, **TEA))
        assert refused["decision_code"] == "CONTRADICTS_OBSERVATION", refused

        _fact_memo(tmp_path / "mem" / "user-drink-now.md", COFFEE)
        await call("recall_index", path=str(tmp_path / "mem"))
        coffee_ids = _card_ids(await call("recall_evidence", query="user drink coffee"))
        coffee = json.loads(await call("recall_apply_fact", request_id="r3", evidence_card_ids=coffee_ids, **COFFEE))
        assert coffee["decision_code"] == "APPLIED", coffee
        current = json.loads(await call("recall_current_facts"))
        assert [f["fact"]["object"] for f in current["facts"]] == ["coffee"], current
        assert current["contested"] == [], current

    _serve(env, body)


def test_a_probe_of_another_tenant_records_nothing(
    lite_env: dict[str, str], tmp_path: Path  # noqa: F811 (the imported fixture, by name)
) -> None:
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    env = {**lite_env, "RECALL_PROBE_REGISTRY": str(_registry(tmp_path, reading, tenant="other"))}

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        answer = json.loads(await call("recall_observe_fact", probe="drink"))
        assert answer == {
            "recorded": False, "probe": "drink",
            "error": "probe 'drink' is not registered for tenant 'default'",
        }
        assert provenance._fact_backends(state["store"])[2].rows() == ()

    _serve(env, body)


def test_a_probe_pattern_that_backtracks_records_nothing(
    lite_env: dict[str, str],  # noqa: F811 (the imported fixture, by name)
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`(a+)+$` on this reading is matched only in the pattern's own process, which is stopped at
    the limit; a match in the server's process shows in `searches_here`.

    Red proof: red_proofs.toml#probe-pattern-matched-in-process
    """
    reading = tmp_path / "drink.txt"
    reading.write_bytes(BACKTRACKS_OUTPUT)
    registry = _registry(tmp_path, reading)
    registry.write_text(
        registry.read_text(encoding="utf-8").replace(
            'parser = "exact"', 'parser = "regex"\npattern = "(a+)+$"'
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(fact_probes, "PROBE_PATTERN_TIMEOUT_S", 1)
    searched = searches_here(monkeypatch, "(a+)+$")
    env = {**lite_env, "RECALL_PROBE_REGISTRY": str(registry)}

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        started = time.monotonic()
        answer = json.loads(await call("recall_observe_fact", probe="drink"))
        assert time.monotonic() - started < 1 + 3
        assert answer == {"recorded": False, "probe": "drink", "error": "probe measurement failed"}
        assert provenance._fact_backends(state["store"])[2].rows() == ()
        assert searched == []

    _serve(env, body)


def test_a_failed_probe_reserves_the_lite_cooldown_across_server_restarts(
    lite_env: dict[str, str],  # noqa: F811 (the imported fixture, by name)
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#observation-server-probe-reservation-bypassed"""
    reading = tmp_path / "drink.txt"
    clock = tmp_path / "clock.txt"
    start = datetime(2026, 12, 13, tzinfo=UTC)
    clock.write_text(start.isoformat(), encoding="utf-8")
    env = {
        **lite_env, "RECALL_PROBE_REGISTRY": str(_registry(tmp_path, reading)),
        "RECALL_EVAL_CLOCK": str(clock),
    }
    measure = fact_probes.measure
    captures: list[str] = []

    def count_measure(probe: fact_probes.Probe) -> bytes:
        captures.append(probe.id)
        return measure(probe)

    monkeypatch.setattr(fact_probes, "measure", count_measure)

    async def first_attempt(state: dict[str, Any], call: Callable[..., Any]) -> None:
        result = json.loads(await call("recall_observe_fact", probe="drink"))
        assert result["recorded"] is False, result
        assert captures == ["drink"]
        assert provenance._fact_backends(state["store"])[2].rows() == ()

    async def after_restart(state: dict[str, Any], call: Callable[..., Any]) -> None:
        observations = provenance._fact_backends(state["store"])[2]
        retry = json.loads(await call("recall_observe_fact", probe="drink"))
        assert captures == ["drink"], retry
        assert retry["recorded"] is False and "less than 60 s" in retry["error"], retry
        assert observations.rows() == ()

        clock.write_text((start + timedelta(seconds=60)).isoformat(), encoding="utf-8")
        admitted = json.loads(await call("recall_observe_fact", probe="drink"))
        assert admitted["recorded"] is True, admitted
        assert captures == ["drink", "drink"]
        assert [row.value for row in observations.rows()] == ["coffee"]

    _serve(env, first_attempt)
    reading.write_text("coffee\n", encoding="utf-8")
    _serve(env, after_restart)


@pytest.fixture
def probe_clock(tmp_path: Path) -> Iterator[tuple[Path, datetime]]:
    clock = tmp_path / "clock.txt"
    start = datetime(2026, 12, 13, tzinfo=UTC)
    clock.write_text(start.isoformat(), encoding="utf-8")
    eval_clock.install(eval_clock.file_clock(clock))
    try:
        yield clock, start
    finally:
        eval_clock.uninstall()


def test_a_server_probe_defers_to_a_signed_observation_recorded_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe_clock: tuple[Path, datetime],
) -> None:
    """red_proofs.toml#observation-server-probe-rechecks-captured-history"""
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    registry = _registry(tmp_path, reading)
    clock, start = probe_clock
    key = tmp_path / "probe.key"
    key.write_bytes(b"k" * 32)
    monkeypatch.setenv("RECALL_PROBE_REGISTRY", str(registry))
    monkeypatch.setenv("RECALL_LOCAL_PROBE_KEY_FILE", str(key))
    local = fact_probes.capture(
        fact_probes.load_registry(registry)["drink"], now=start, writer="recall observe",
        session_id="pid_1", provenance="captured-local",
    )
    signed = fact_probes.sign(local, key.read_bytes())
    measure = fact_probes.measure

    store_path = tmp_path / "memory.db"
    with LiteStore(store_path, dim=64) as server_store, LiteStore(store_path, dim=64) as local_store:
        def measure_after_signed_write(probe: fact_probes.Probe) -> bytes:
            clock.write_text((start + timedelta(seconds=1)).isoformat(), encoding="utf-8")
            recorded = provenance.observe_fact_memory(local_store, signed=signed, writer="client")
            assert recorded["recorded"] is True, recorded
            return measure(probe)

        monkeypatch.setattr(fact_probes, "measure", measure_after_signed_write)
        server = provenance.observe_fact_memory(server_store, probe_id="drink", writer="server")
        assert server["recorded"] is False and "less than 60 s" in server["error"], server
        rows = provenance._fact_backends(server_store)[2].rows()
        assert [row.observation_id for row in rows] == [local.observation_id]


def test_an_observation_is_recorded_while_an_index_run_holds_the_write_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#observation-lite-append-waits-for-the-write-lane"""
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    monkeypatch.setenv("RECALL_PROBE_REGISTRY", str(_registry(tmp_path, reading)))
    monkeypatch.setenv("RECALL_LITE_WRITE_WAIT", "0.2")
    with LiteStore(tmp_path / "memory.db", dim=64) as store:
        release, holder = _hold_in_thread(tmp_path / "memory.db")
        answer: object
        try:
            answer = provenance.observe_fact_memory(store, probe_id="drink", writer="server")["recorded"]
        except LiteWriterBusy as exc:
            answer = exc
        finally:
            release.set()
            holder.join()
        assert answer is True, f"the observation was lost behind the index run: {answer}"
        assert [row.value for row in provenance._fact_backends(store)[2].rows()] == ["coffee"]


def test_a_probe_cooldown_starts_at_admission_after_registry_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe_clock: tuple[Path, datetime],
) -> None:
    """red_proofs.toml#observation-probe-cooldown-uses-admission-time"""
    reading = tmp_path / "drink.txt"
    clock, start = probe_clock
    monkeypatch.setenv("RECALL_PROBE_REGISTRY", str(_registry(tmp_path, reading)))
    load_registry = provenance.load_registry

    def delayed_registry(path: str | Path) -> dict[str, fact_probes.Probe]:
        probes = load_registry(path)
        clock.write_text((start + timedelta(seconds=30)).isoformat(), encoding="utf-8")
        return probes

    with LiteStore(tmp_path / "memory.db", dim=64) as store:
        with monkeypatch.context() as patch:
            patch.setattr(provenance, "load_registry", delayed_registry)
            first = provenance.observe_fact_memory(store, probe_id="drink", writer="server")
        assert first["recorded"] is False and first["error"] == "probe measurement failed", first

        reading.write_text("coffee\n", encoding="utf-8")
        clock.write_text((start + timedelta(seconds=60)).isoformat(), encoding="utf-8")
        retry = provenance.observe_fact_memory(store, probe_id="drink", writer="server")
        assert retry["recorded"] is False and "less than 60 s" in retry["error"], retry

        clock.write_text((start + timedelta(seconds=90)).isoformat(), encoding="utf-8")
        admitted = provenance.observe_fact_memory(store, probe_id="drink", writer="server")
        assert admitted["recorded"] is True, admitted


def test_a_fact_probe_uses_the_settings_from_request_state(
    lite_env: dict[str, str],  # noqa: F811 (the imported fixture, by name)
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#fact-tools-bind-request-settings-before-worker"""
    registry_key = "RECALL_PROBE_REGISTRY"
    monkeypatch.delenv(registry_key, raising=False)
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    registry = str(_registry(tmp_path, reading))
    env = {**lite_env, registry_key: registry}

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        assert state["settings"].env[registry_key] == registry

        async def request() -> str:
            assert registry_key not in runtime_environment()
            return await call("recall_observe_fact", probe="drink")

        raw = await asyncio.create_task(request(), context=Context())
        assert not raw.startswith("RAISED "), raw
        observed = json.loads(raw)
        assert observed["recorded"] is True, observed
        assert observed["observation"]["value"] == "coffee", observed

    _serve(env, body)


def test_an_invalid_probe_registry_is_refused_without_recording(
    lite_env: dict[str, str], tmp_path: Path  # noqa: F811 (the imported fixture, by name)
) -> None:
    """red_proofs.toml#probe-registry-validates-before-coercion"""
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    registry = _registry(tmp_path, reading)
    valid_registry = registry.read_bytes()
    env = {**lite_env, "RECALL_PROBE_REGISTRY": str(registry)}

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        invalid_registries = (
            (valid_registry + b"context = 1\n", "malformed"),
            (b"\xff", "cannot be read"),
        )
        for contents, error in invalid_registries:
            registry.write_bytes(contents)
            raw = await call("recall_observe_fact", probe="drink")
            assert not raw.startswith("RAISED "), raw
            answer = json.loads(raw)
            assert answer["recorded"] is False and answer["probe"] == "drink", answer
            assert error in answer["error"], answer
            assert provenance._fact_backends(state["store"])[2].rows() == ()

    _serve(env, body)


def test_a_probe_context_with_unsupported_values_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#observation-probe-context-requires-canonical-values"""
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    registry = _registry(tmp_path, reading)
    with registry.open("a", encoding="utf-8") as file:
        file.write("context = { nested = { day = 2000-01-01 } }\n")
    monkeypatch.setenv("RECALL_PROBE_REGISTRY", str(registry))

    with pytest.raises(fact_probes.ProbeError, match="context must contain canonical provenance data"):
        fact_probes.load_registry(registry)
    with LiteStore(tmp_path / "memory.db", dim=64) as store:
        assert provenance.observe_fact_memory(store, probe_id="drink", writer="server") == {
            "recorded": False,
            "probe": "drink",
            "error": "probe registry is malformed; the server's log names the entry",
        }
        assert provenance._fact_backends(store)[2].rows() == ()


def test_a_probe_context_with_a_date_time_is_recorded_and_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The date-time becomes its canonical text, which leaves the fact key and the digest as they were.

    Red proof: red_proofs.toml#observation-probe-context-date-time-kept
    """
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    registry = _registry(tmp_path, reading)
    with registry.open("a", encoding="utf-8") as file:
        file.write("context = { since = 2026-01-01T00:00:00Z }\n")
    monkeypatch.setenv("RECALL_PROBE_REGISTRY", str(registry))
    registered = {"since": datetime(2026, 1, 1, tzinfo=UTC)}

    with LiteStore(tmp_path / "memory.db", dim=64) as store:
        answer = provenance.observe_fact_memory(store, probe_id="drink", writer="server")
        assert answer["recorded"] is True, answer
        refusal = ""
        try:
            json.dumps(answer)
        except TypeError as exc:
            refusal = str(exc)
        assert refusal == ""
        assert answer["observation"]["context"] == {"since": "2026-01-01T00:00:00Z"}
        (row,) = provenance._fact_backends(store)[2].rows()
    assert row.key == replace(row, context=registered).key
    probe = fact_probes.load_registry(registry)["drink"]
    assert row.probe_sha256 == replace(probe, context=registered).definition_sha256


@pytest.mark.parametrize(
    "reading",
    ['{"caf\\u00e9": 1, "cafe\\u0301": 2}', '{"city": NaN}', '{"city": 1e999}', '"\\ud800"'],
    ids=["twin-keys", "nan", "infinity", "lone-surrogate"],
)
def test_a_probe_value_the_store_cannot_hold_is_refused_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reading: str,
) -> None:
    """The tool answers `recorded: false` for such a reading, as it does for one it cannot parse.

    Red proof: red_proofs.toml#observation-probe-value-raises-from-the-tool
    """
    output = tmp_path / "drink.json"
    output.write_text(f'{{"drink": {reading}}}', encoding="utf-8")
    registry = _registry(tmp_path, output)
    text = registry.read_text(encoding="utf-8")
    registry.write_text(
        text.replace('parser = "exact"', 'parser = "json_pointer"\npointer = "/drink"'), encoding="utf-8",
    )
    monkeypatch.setenv("RECALL_PROBE_REGISTRY", str(registry))

    with LiteStore(tmp_path / "memory.db", dim=64) as store:
        answer: object
        try:
            answer = provenance.observe_fact_memory(store, probe_id="drink", writer="server")
        except ValueError as exc:
            answer = exc
        assert answer == {"recorded": False, "probe": "drink", "error": "probe measurement failed"}
        assert provenance._fact_backends(store)[2].rows() == ()


def test_a_malformed_entry_of_another_tenant_is_named_in_the_log_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One registry holds every tenant's probes, and one bad entry refuses it whole.

    Red proof: red_proofs.toml#observation-registry-refusal-names-another-tenants-probe and
    red_proofs.toml#observation-registry-refusal-not-logged
    """
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    registry = _registry(tmp_path, reading)
    entry = registry.read_text(encoding="utf-8")
    other = entry.replace('"drink"', '"acme-merger"', 1).replace('"default"', '"acme"') + "ttl_seconds = 0\n"
    registry.write_text(entry + other, encoding="utf-8")
    monkeypatch.setenv("RECALL_PROBE_REGISTRY", str(registry))
    logged: list[str] = []
    monkeypatch.setattr(provenance._log, "warning", lambda message, *args: logged.append(message % args))

    with LiteStore(tmp_path / "memory.db", dim=64) as store:
        answer = provenance.observe_fact_memory(store, probe_id="drink", writer="server")

    assert answer == {
        "recorded": False,
        "probe": "drink",
        "error": "probe registry is malformed; the server's log names the entry",
    }
    assert logged == ["probe registry refused: probe 'acme-merger': ttl_seconds must be a positive integer"]


def test_an_unreadable_probe_registry_has_a_stable_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#observation-probe-registry-read-refusal-is-stable"""
    registry = tmp_path / "probes.toml"
    registry.write_bytes(b"\xff")
    monkeypatch.setenv("RECALL_PROBE_REGISTRY", str(registry))

    with LiteStore(tmp_path / "memory.db", dim=64) as store:
        assert provenance.observe_fact_memory(store, probe_id="drink", writer="server") == {
            "recorded": False,
            "probe": "drink",
            "error": "probe registry cannot be read",
        }
        assert provenance._fact_backends(store)[2].rows() == ()


def test_a_fact_probe_refusal_sanitizes_internal_diagnostics(
    lite_env: dict[str, str],  # noqa: F811 (the imported fixture, by name)
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#fact-probe-refusal-sanitizes-internal-diagnostics"""
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    env = {**lite_env, "RECALL_PROBE_REGISTRY": str(_registry(tmp_path, reading))}

    def fail_capture(*args: Any, **kwargs: Any) -> None:
        raise provenance.ProbeError("synthetic backend diagnostic")

    monkeypatch.setattr(provenance, "capture", fail_capture)

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        raw = await call("recall_observe_fact", probe="drink")
        assert not raw.startswith("RAISED "), raw
        assert json.loads(raw) == {
            "recorded": False,
            "probe": "drink",
            "error": "probe measurement failed",
        }
        assert provenance._fact_backends(state["store"])[2].rows() == ()

    _serve(env, body)


@pytest.mark.parametrize("signed", ["e30é.0a", "e30.0aé"], ids=["payload", "hmac"])
def test_signed_text_that_is_not_ascii_is_refused_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signed: str,
) -> None:
    """Red proof: red_proofs.toml#observation-signed-text-not-ascii-raises"""
    key = tmp_path / "probe.key"
    key.write_bytes(b"k" * 32)
    monkeypatch.setenv("RECALL_LOCAL_PROBE_KEY_FILE", str(key))

    with LiteStore(tmp_path / "memory.db", dim=64) as store:
        answer: object
        try:
            answer = provenance.observe_fact_memory(store, signed=signed, writer="client")
        except (TypeError, ValueError) as exc:
            answer = exc
        assert answer == {
            "recorded": False,
            "probe": None,
            "error": "the signed observation does not verify under this server's probe key",
        }
        assert provenance._fact_backends(store)[2].rows() == ()


@pytest.mark.parametrize("contents", [None, b"k" * 31], ids=["absent", "short"])
def test_an_unusable_local_probe_key_has_a_refusal_without_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contents: bytes | None,
) -> None:
    """Red proof: red_proofs.toml#observation-local-probe-key-refusal-names-its-path"""
    key = tmp_path / "probe.key"
    if contents is not None:
        key.write_bytes(contents)
    monkeypatch.setenv("RECALL_LOCAL_PROBE_KEY_FILE", str(key))

    with LiteStore(tmp_path / "memory.db", dim=64) as store:
        assert provenance.observe_fact_memory(store, signed="e30.0a", writer="client") == {
            "recorded": False,
            "probe": None,
            "error": "local probe key cannot be used",
        }
        assert provenance._fact_backends(store)[2].rows() == ()


def test_a_signed_local_observation_is_recorded_once_and_only_as_signed(
    lite_env: dict[str, str], tmp_path: Path  # noqa: F811 (the imported fixture, by name)
) -> None:
    """red_proofs.toml#observation-signed-tenant-unchecked"""
    from datetime import UTC, datetime

    from recall.fact_probes import Probe, capture, sign

    _write_memos(tmp_path / "mem", 48)
    _fact_memo(tmp_path / "mem" / "user-drink.md", TEA)
    reading = tmp_path / "drink.txt"
    reading.write_text("coffee\n", encoding="utf-8")
    key = tmp_path / "probe.key"
    key.write_bytes(b"k" * 32)
    env = {**lite_env, "RECALL_LOCAL_PROBE_KEY_FILE": str(key)}

    def signed(tenant: str) -> str:
        probe = Probe(id="drink", tenant=tenant, namespace="memory", subject="user",
                      predicate="drink", kind="file", path=str(reading), parser="exact")
        return sign(capture(probe, now=datetime.now(UTC), writer="recall observe",
                            session_id="pid_1", provenance="captured-local"), b"k" * 32)

    async def body(state: dict[str, Any], call: Callable[..., Any]) -> None:
        await call("recall_index", path=str(tmp_path / "mem"))
        tea_ids = _card_ids(await call("recall_evidence", query="user drink tea"))
        applied = json.loads(await call("recall_apply_fact", request_id="r1", evidence_card_ids=tea_ids, **TEA))
        assert applied["decision_code"] == "APPLIED", applied

        other = await call("recall_observe_fact", signed=signed("other"))
        assert "the signed observation is for tenant 'other'" in other, other
        assert json.loads(other)["recorded"] is False
        text = signed("default")
        observed = json.loads(await call("recall_observe_fact", signed=text))
        assert observed["recorded"] is True, observed
        assert observed["observation"]["provenance"] == "captured-local"
        assert [r["fact"]["object"] for r in observed["refuted"]] == ["tea"]
        again = json.loads(await call("recall_observe_fact", signed=text))
        assert again["recorded"] is False and "already recorded" in again["error"], again
        both = json.loads(await call("recall_observe_fact", probe="drink", signed=text))
        assert both["recorded"] is False and "exactly one" in both["error"], both

        refused = json.loads(await call("recall_apply_fact", request_id="r2", evidence_card_ids=tea_ids, **TEA))
        assert refused["decision_code"] == "CONTRADICTS_OBSERVATION", refused

    _serve(env, body)
