"""`recall_observe_fact` end to end on a lite server: a registered probe refutes an applied fact,
`recall_current_facts` serves it under `refuted` beside the observation, a contradicting write is
refused, and the measured value is applied with no link."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from recall_mcp import provenance
from tests.test_lite_calibration import _write_memos
from tests.test_lite_mcp import _card_ids, _fact_memo, _serve
from tests.test_lite_mcp import lite_env  # noqa: F401 (the fixture is used by name)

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
