from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from recall.embeddings import resolve_embedder
from recall.evidence import EvidenceCard, cards_from_trusted_result
from recall.fact_ledger import PostgresFactLedger
from recall.lite.facts import LiteFactLedger
from recall.application import provenance
from recall.application.evidence_cards import register_evidence_cards
from recall.application.retrieval import _retrieve_trusted
from tests.conftest import requires_db
from tests.test_lite_calibration import ContentWordEmbedder
from tests.test_lite_cli import _run
from tests.test_lite_cli_provenance import TEA_CLAIM, _calibrated_store, _dsn
from tests.test_lite_fact_parity import TEA, card


@pytest.fixture(autouse=True)
def _isolated_access_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "RECALL_ENV", "RECALL_INDEX_MODE", "RECALL_SERVING_DSN", "RECALL_DSN",
        "RECALL_TRUST_MODE", "RECALL_FACT_WRITE_DSN", "RECALL_SOURCE_POLICY_FILE",
        "RECALL_PRINCIPAL", "RECALL_CLEARANCE", "RECALL_EGRESS_ALLOWED",
        "RECALL_TABLE", "RECALL_TENANT", "RECALL_MIGRATION_DSN",
    ):
        monkeypatch.delenv(name, raising=False)


def _apply_args(
    location: list[str], folder: Path, generation: str, evidence: EvidenceCard,
) -> list[str]:
    claim_file = folder / "claim.json"
    card_file = folder / "cards.json"
    claim_file.write_text(json.dumps(TEA_CLAIM), encoding="utf-8")
    card_file.write_text(json.dumps([evidence.to_payload()]), encoding="utf-8")
    return [
        *location, "provenance", "apply", "--claim", str(claim_file),
        "--cards", str(card_file), "--generation", generation,
    ]


@pytest.mark.parametrize("backend", ["lite", pytest.param("postgres", marks=requires_db)])
def test_managed_apply_enforces_source_policy(
    backend: str, request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _calibrated_store(tmp_path) as lite:
        embedder = ContentWordEmbedder()
        retrieval = _retrieve_trusted(
            lite, embedder, "user drink tea", source=None, k=5, calibration=None, policy=None,
        )
        evidence = next(
            item for item in cards_from_trusted_result(retrieval.result) if item.source == "user-drink.md"
        )
        if backend == "lite":
            store = lite
            options = ["--serving-dsn", _dsn(tmp_path / "memory.db")]
            ledger = LiteFactLedger(lite)
        else:
            store = request.getfixturevalue("make_store")(64)
            embedder = resolve_embedder("hashing", env={})
            chunk = lite.chunk_by_id(evidence.chunk_id)
            assert chunk is not None
            store.upsert([chunk], embedder.embed([chunk.text]))
            evidence = replace(evidence, card_id="", generation_id=store.generation_id)
            options = ["--serving-dsn", store.dsn, "--table", store.table]
            ledger = PostgresFactLedger(store.dsn, tenant_id=store.tenant)

        monkeypatch.setattr("recall.cli_commands._shared._make_embedder", lambda *_a, **_kw: embedder)
        register_evidence_cards([evidence], store=store)
        policy_file = tmp_path / "policy.json"
        policy_file.write_text(json.dumps({"default_deny": True, "rules": [{
            "prefix": evidence.source, "classification": "internal", "principals": ["owner"],
            "purposes": ["retrieval"], "redactions": [],
        }]}), encoding="utf-8")
        monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(policy_file))
        argv = _apply_args(options, tmp_path, store.generation_id, evidence)

        apply_fact_memory = provenance.apply_fact_memory
        readable_whole = provenance._readable_whole
        policy_checks = []

        def require_policy_then_apply(*args, **kwargs):
            # Exercise the real controller only when the CLI supplied both access inputs.
            assert kwargs.get("security_policy") is not None
            assert kwargs.get("access_context") is not None
            return apply_fact_memory(*args, **kwargs)

        def observe_policy(policy, context, source):
            allowed = readable_whole(policy, context, source)
            policy_checks.append((context.principal, source, allowed))
            return allowed

        monkeypatch.setattr(provenance, "apply_fact_memory", require_policy_then_apply)
        monkeypatch.setattr(provenance, "_readable_whole", observe_policy)
        before = tuple(event for event in ledger.events if event.event_type == "asserted")

        monkeypatch.setenv("RECALL_PRINCIPAL", "denied")
        denied = json.loads(_run([*argv, "--request-id", "denied"]))
        assert ("denied", evidence.source, False) in policy_checks
        assert not denied["allowed"] and denied["evidence_card_ids"] == [], denied
        # The PostgreSQL fixture lacks calibration, so fallback may refuse on trust.
        refusal_codes = {"FRESH_SEARCH_INSUFFICIENT"}
        if backend == "postgres":
            refusal_codes.add("FRESH_SEARCH_UNAVAILABLE")
        assert denied["decision_code"] in refusal_codes, denied
        receipt = next(event for event in ledger.events if event.event_id == denied["event_id"])
        expected_type = "abstained" if denied["decision_code"] == "FRESH_SEARCH_INSUFFICIENT" else "rejected"
        assert receipt.event_type == expected_type
        assert receipt.request_id == "denied" and not receipt.evidence_cards
        assert tuple(event for event in ledger.events if event.event_type == "asserted") == before

        monkeypatch.setenv("RECALL_PRINCIPAL", "owner")
        owner = json.loads(_run([*argv, "--request-id", "owner"]))
        assert ("owner", evidence.source, True) in policy_checks
        assert owner["allowed"] and owner["decision_code"] == "APPLIED", owner
        asserted = [event for event in ledger.events if event.event_type == "asserted"]
        assert len(asserted) == len(before) + 1
        assert asserted[-1].event_id == owner["event_id"]
        current = json.loads(_run([*options, "provenance", "current"]))
        assert any(row["fact_id"] == owner["fact_id"] for row in current["facts"])


@pytest.mark.parametrize("backend", ["lite", "postgres"])
@pytest.mark.parametrize("invalid", ["file", "schema", "context"])
def test_managed_apply_refuses_invalid_access_configuration(
    invalid: str, backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy_file = tmp_path / "policy.json"
    if invalid == "schema":
        policy_file.write_text(json.dumps({"rules": [{
            "prefix": "synthetic.md", "classification": {}, "principals": [],
            "purposes": [], "redactions": [],
        }]}), encoding="utf-8")
    elif invalid == "context":
        policy_file.write_text('{"rules":[]}', encoding="utf-8")
        monkeypatch.setenv("RECALL_CLEARANCE", "invalid")
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(policy_file))

    def unexpected_backend(*_args, **_kwargs):
        pytest.fail("invalid authorization configuration reached backend setup")

    monkeypatch.setattr("recall.cli_commands._shared._make_embedder", unexpected_backend)
    dsn = _dsn(tmp_path / "absent.db") if backend == "lite" else "postgresql://test@localhost:1/test"
    evidence = card("default", TEA, "synthetic-chunk", "synthetic.md")
    argv = _apply_args(["--serving-dsn", dsn], tmp_path, "synthetic", evidence)
    result = _run([*argv, "--request-id", "invalid"])
    assert "EXIT: provenance apply: invalid source policy or access context" in result
    assert str(policy_file) not in result
