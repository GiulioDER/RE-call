"""Contract and serving checks for repair-rule shadow selection."""

from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
import logging
import time
from types import SimpleNamespace

from recall.types import Chunk, Provenance, StalenessReport, TrustedHit, TrustedResult, Validity
from recall.application import trusted_retrieval
from recall.application import retrieval
from recall.application.repair_rules import repair_rule_shadow_warnings, select_repair_rule


_QUERY = "Fix export manifest ordering"
_RULE = "Sort export manifest entries by stable identifier. Keep missing identifiers at the end."
_OLD = "Sort export manifest entries by display name."


def _hit(identity: str, text: str) -> TrustedHit:
    return TrustedHit(
        Chunk(identity, "policies.md", text), 0.9, 0.9, "ok",
        Provenance("policies.md", None, None, None), Validity(None, None, None),
    )


def _result(*hits: TrustedHit) -> TrustedResult:
    return TrustedResult(
        _QUERY, list(hits), False, "", False, StalenessReport(False, None, None, timedelta(days=1)),
        calibration_status="certified", calibration_id="cal-test",
        tenant_id="test-tenant", generation_id="test-generation",
    )


def test_source_reference_keeps_complete_current_rule() -> None:
    """Red proof in red_proofs.toml#repair-rule-includes-the-full-source-paragraph."""
    current = _hit("current", f"Release notes\n\n**Decision:** {_RULE}\n\n## Next")
    superseded = replace(_hit("old", f"Decision: {_OLD}"), verdict="superseded")
    status, reference = select_repair_rule(_result(superseded, current))
    assert status == "selected"
    assert reference is not None
    assert reference.chunk_id == current.chunk.id
    assert current.chunk.text[reference.start:reference.end] == _RULE
    assert reference.digest == sha256(_RULE.encode()).hexdigest()


def test_conflicting_current_rules_do_not_produce_a_reference() -> None:
    """Red proof in red_proofs.toml#repair-rule-abstains-on-current-conflict."""
    result = _result(_hit("first", f"Decision: {_RULE}"), _hit("second", f"Decision: {_OLD}"))
    assert select_repair_rule(result) == ("ambiguous", None)
    assert select_repair_rule(replace(result, trust_state="degraded")) == ("ineligible", None)


def test_source_filename_anchors_a_rule_when_the_query_omits_its_conditions() -> None:
    """Red proof in red_proofs.toml#repair-rule-exact-filename-anchor."""
    clause = "In settlement.py, hold outgoing transfers for seven hours after approval."
    current = _hit("current", f"Decision: {clause}")
    result = replace(_result(current), query="Fix billing regressions in settlement.py")
    status, reference = select_repair_rule(result)
    assert status == "selected"
    assert reference is not None
    assert current.chunk.text[reference.start:reference.end] == clause


def test_rule_marker_scan_stays_linear_after_a_padded_sentence_end() -> None:
    """Red proof in red_proofs.toml#repair-rule-marker-scan-is-linear-in-whitespace."""
    padded = _hit("padded", "Export manifest." + " " * 8000 + "x")
    started = time.perf_counter()
    assert select_repair_rule(_result(padded)) == ("no_rule", None)
    assert time.perf_counter() - started < 1.0
    current = _hit("current", "Export manifest." + " " * 20 + f"Rule: {_RULE}")
    status, reference = select_repair_rule(_result(current))
    assert status == "selected"
    assert reference is not None
    assert current.chunk.text[reference.start:reference.end] == _RULE


def test_startup_names_an_unserved_shadow_tenant() -> None:
    """Red proof in red_proofs.toml#repair-rule-startup-misses-unserved-tenant."""
    env = {"RECALL_REPAIR_RULES": "shadow", "RECALL_REPAIR_RULES_TENANT": "Test-Tenant"}
    assert repair_rule_shadow_warnings(env, ("test-tenant",)) == [
        "RECALL_REPAIR_RULES_TENANT names 'Test-Tenant', which this server does not serve, "
        "so repair rule shadow selection never runs"
    ]
    matching = env | {"RECALL_REPAIR_RULES_TENANT": "test-tenant"}
    assert repair_rule_shadow_warnings(matching, ("test-tenant",)) == []
    assert repair_rule_shadow_warnings({"RECALL_REPAIR_RULES": "off"}, ()) == []


def test_startup_names_federation_that_disables_shadow_selection() -> None:
    """Red proof in red_proofs.toml#repair-rule-startup-misses-federation."""
    env = {
        "RECALL_REPAIR_RULES": "shadow",
        "RECALL_REPAIR_RULES_TENANT": "test-tenant",
        "RECALL_FEDERATION_MODE": "shadow",
    }
    assert repair_rule_shadow_warnings(env, ("test-tenant",)) == [
        "RECALL_FEDERATION_MODE is 'shadow', so repair rule shadow selection never runs; "
        "it runs only with federation off"
    ]
    assert repair_rule_shadow_warnings(env | {"RECALL_FEDERATION_MODE": "off"}, ("test-tenant",)) == []
    off = {"RECALL_REPAIR_RULES": "off", "RECALL_FEDERATION_MODE": "shadow"}
    assert repair_rule_shadow_warnings(off, ()) == []


def test_search_observes_prepacking_rule_without_changing_client_evidence(monkeypatch, caplog) -> None:
    """Red proof in red_proofs.toml#repair-rule-shadow-uses-the-full-trusted-pool."""
    returned = _hit("returned", "Export manifests also include a release timestamp.")
    candidate = _hit("trace-only", f"Decision: {_RULE}")
    served, candidates = _result(returned), _result(returned, candidate)
    capture_calls = []
    events = []

    def trusted_search(*args, candidate_trace_callback=None, **kwargs):
        capture_calls.append(candidate_trace_callback is not None)
        if candidate_trace_callback is not None:
            candidate_trace_callback(None, candidates, None)
        return served

    monkeypatch.setattr(trusted_retrieval, "trusted_search", trusted_search)

    def record(metric, **labels):
        if metric == "recall_repair_rule_shadow_total":
            events.append(labels)

    monkeypatch.setattr(trusted_retrieval.METRICS, "increment", record)
    store = SimpleNamespace(tenant="test-tenant", generation_id="test-generation")
    embedder = SimpleNamespace(dim=1, name="stub")
    shadow = {"RECALL_REPAIR_RULES": "shadow", "RECALL_REPAIR_RULES_TENANT": "test-tenant"}

    with caplog.at_level(logging.INFO):
        baseline = retrieval.search_memory(store, embedder, _QUERY, k=1, env={})
        observed = retrieval.search_memory(store, embedder, _QUERY, k=1, env=shadow)
        other_tenant = retrieval.search_memory(
            store, embedder, _QUERY, k=1, env=shadow | {"RECALL_REPAIR_RULES_TENANT": "other"},
        )

    assert capture_calls == [False, True, False]
    assert events == [{"decision": "selected", "in_returned_hits": "false"}]
    assert baseline.evidence == observed.evidence == other_tenant.evidence
    assert baseline.hits == observed.hits == other_tenant.hits
    assert sha256(_RULE.encode()).hexdigest() in caplog.text
    assert _QUERY not in caplog.text
    assert _RULE not in caplog.text
