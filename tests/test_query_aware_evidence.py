"""Regression coverage for opt-in query-aware MCP evidence packing."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

from recall.evidence import build_query_aware_evidence_bundle
from recall.related import RelatedEvidenceResult
from recall.types import Chunk, Provenance, StalenessReport, TrustedHit, TrustedResult, Validity, Verdict
from recall_mcp import retrieval


class _BodyWords:
    def count_tokens(self, text: str) -> int:
        return sum(len(item["text"].split()) for item in json.loads(text))


class _Characters:
    def count_tokens(self, text: str) -> int:
        return len(text)


def _hit(
    chunk_id: str, text: str, *, ordinal: int = 0, source: str = "guitars", verdict: Verdict = "ok"
) -> TrustedHit:
    return TrustedHit(
        Chunk(chunk_id, source, text, {"ord": ordinal}),
        cosine=0.8,
        confidence=0.9,
        verdict=verdict,
        provenance=Provenance(source, source, ordinal, None),
        validity=Validity(None, None, None),
    )


def _result(hits: list[TrustedHit]) -> TrustedResult:
    return TrustedResult(
        query="guitar",
        hits=hits,
        abstained=False,
        reason="",
        gap_warning=False,
        staleness=StalenessReport(False, None, None, timedelta(days=1)),
        generation_id="g1",
    )


def test_query_aware_backfill_keeps_protected_ranks_and_immediate_trusted_neighbours() -> None:
    """red_proofs.toml#query-aware-backfill-reverts-to-rank"""
    ranked = [
        _hit("anchor", "guitar acoustic " + "tool " * 3698, ordinal=2),
        _hit("protected", "other " * 2800, source="other"),
        _hit("repeat", "guitar acoustic " + "tool " * 398, ordinal=7),
        _hit("novel", "guitar electric " + "tool " * 398, ordinal=8),
    ]
    near = _hit("near", "details " * 900, ordinal=3)
    candidates = [
        _hit("stale", "expired", ordinal=1, verdict="expired"),
        _hit("foreign", "different source", ordinal=3, source="other"),
        _hit("far", "two turns away", ordinal=4),
        near,
    ]
    seeds: list[str] = []

    def neighbours(anchor: TrustedHit) -> list[TrustedHit]:
        seeds.append(anchor.chunk.id)
        return candidates

    bundle, added = build_query_aware_evidence_bundle(
        _result(ranked), max_items=8, tokenizer=_BodyWords(), neighbours=neighbours,
    )
    assert [item.chunk_id for item in bundle.items] == ["anchor", "protected", "near", "novel"]
    assert added == (near,) and seeds == ["anchor"]


def test_query_aware_budget_counts_escaped_json_and_keeps_a_whole_ranked_fallback() -> None:
    """red_proofs.toml#query-aware-budget-ignores-serialization"""
    oversized = _hit("oversized", "\U0001f642" * 1500)
    small = _hit("small", "guitar details")
    bundle, added = build_query_aware_evidence_bundle(
        _result([oversized, small]),
        max_items=5,
        tokenizer=_Characters(),
        neighbours=lambda _: (_hit("extra", "body", ordinal=1),),
    )
    assert [item.chunk_id for item in bundle.items] == ["small"]
    assert not added
    empty, _ = build_query_aware_evidence_bundle(
        _result([oversized]), max_items=5, tokenizer=_Characters(), neighbours=lambda _: (),
    )
    assert empty.decision == "abstain" and empty.reason_code == "evidence_budget_exhausted"


def test_query_aware_reports_demoted_hits_like_the_ranked_prefix() -> None:
    """BUG-001: hits that are all demoted are reported as no supporting evidence, not a corpus gap.

    Red proof: against the pre-fix `build_query_aware_evidence_bundle` (no early return when no
    hit is trusted) the packer hands the stock builder an empty hit list, so the bundle reports
    `corpus_gap` and the reason-code assertion fails.
    """
    from recall.evidence import EvidencePolicy, build_evidence_bundle

    demoted = _result([
        _hit("old", "guitar", verdict="superseded"),
        _hit("gone", "guitar", ordinal=1, verdict="expired"),
    ])
    bundle, added = build_query_aware_evidence_bundle(
        demoted, max_items=5, tokenizer=_Characters(), neighbours=lambda _: (),
    )
    stock = build_evidence_bundle(demoted, EvidencePolicy(max_items=5))
    assert (bundle.reason_code, bundle.decision_state) == (stock.reason_code, stock.decision_state)
    assert bundle.reason_code == "no_supporting_evidence" and not added


def test_query_aware_switch_reads_blank_as_off_and_refuses_other_words() -> None:
    """BUG-003: the switch follows its on/off siblings: blank is off, true or yes is refused.

    Red proof: the pre-fix parser (`_bool`) raises on a blank value and accepts `yes`, so the
    blank assertion errors with "is not a boolean" and the `yes` refusal is never raised.
    """
    import pytest

    from recall_mcp.settings import query_aware_evidence_enabled

    assert query_aware_evidence_enabled({"RECALL_QUERY_AWARE_EVIDENCE": "  "}) is False
    assert query_aware_evidence_enabled({"RECALL_QUERY_AWARE_EVIDENCE": " ON "}) is True
    with pytest.raises(ValueError, match="must be off or on"):
        query_aware_evidence_enabled({"RECALL_QUERY_AWARE_EVIDENCE": "yes"})


def test_tokenizer_download_failure_is_a_configuration_refusal(monkeypatch) -> None:
    """DEPLOY-002: a tokenizer that cannot be fetched refuses startup with a ValueError.

    Red proof: the pre-fix `_query_aware_tokenizer` lets the download's OSError escape, so
    `pytest.raises(ValueError)` fails with the ConnectionError itself.
    """
    import sys

    import pytest

    def offline(_name: str):
        raise ConnectionError("network unreachable")

    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=offline))
    retrieval._query_aware_tokenizer.cache_clear()
    try:
        with pytest.raises(ValueError, match="TIKTOKEN_CACHE_DIR"):
            retrieval._query_aware_tokenizer()
    finally:
        retrieval._query_aware_tokenizer.cache_clear()


def test_query_aware_audit_counts_only_the_pool_it_packed(monkeypatch) -> None:
    """BUG-002: the memory audit counts the hits query-aware packing selected from.

    Red proof: against the pre-fix `evidence_memory`, which merged neighbours onto the
    related-expanded `result`, the related expansion hit stays in the audited pool and
    `retrieved_count` is 2, not 1.
    """
    anchor = _hit("anchor", "guitar recommendations")
    expanded = _hit("expanded", "guitar shop", source="shops")
    profile = SimpleNamespace(enforced_budget_ms=None)
    monkeypatch.setattr(retrieval, "_query_aware_tokenizer", _Characters)

    def related(_store, seed, *, relation, **_kwargs):
        items = (expanded,) if relation == "source" else ()
        return RelatedEvidenceResult(seed, relation, items, 0, "g1")

    response = retrieval.evidence_memory(
        object(), object(), "guitar",
        env={"RECALL_QUERY_AWARE_EVIDENCE": "on"}, explain=True, include_related=True,
        _retrieve_trusted_fn=lambda *_args, **_kwargs: SimpleNamespace(
            result=_result([anchor]), profile=profile, effective_k=5,
            related_seed_in_store=True, native_jira_items=(), paged_depth=None,
        ),
        trusted_related_fn=related,
        _cost_surface_fn=lambda *_args: ({}, 0.0, False),
        register_evidence_cards_fn=lambda *_args, **_kwargs: None,
    )
    assert [item.chunk_id for item in response.items] == ["anchor"]
    assert [item.chunk_id for item in response.related_items] == ["expanded"]
    assert response.explanation["details"]["memory_audit"]["retrieved_count"] == 1


def test_mcp_opt_in_never_uses_a_neighbour_from_a_different_generation(monkeypatch) -> None:
    """red_proofs.toml#query-aware-neighbour-ignores-generation"""
    anchor = _hit("anchor", "guitar recommendations")
    near = _hit("near", "guitar setup", ordinal=1)
    profile = SimpleNamespace(enforced_budget_ms=None)
    result = _result([anchor])
    monkeypatch.setattr(retrieval, "_query_aware_tokenizer", _Characters)
    security_policy, context = object(), object()
    issued: list[tuple[str, object, object]] = []

    def read_neighbours(_store, seed, *, relation, security_policy, access_context, **kwargs):
        issued.append((seed, security_policy, access_context))
        return RelatedEvidenceResult(seed, relation, (near,), 0, "g2")

    def run(env):
        return retrieval.evidence_memory(
            object(), object(), "guitar",
            env=env, explain=True, security_policy=security_policy, access_context=context,
            _retrieve_trusted_fn=lambda *_args, **_kwargs: SimpleNamespace(
                result=result, profile=profile, effective_k=5, related_seed_in_store=True,
                native_jira_items=(), paged_depth=None,
            ),
            trusted_related_fn=read_neighbours,
            _cost_surface_fn=lambda *_args: ({}, 0.0, False),
            register_evidence_cards_fn=lambda *_args, **_kwargs: None,
        )

    assert [item.chunk_id for item in run({}).items] == ["anchor"]
    assert not issued
    on = {"RECALL_QUERY_AWARE_EVIDENCE": "on"}
    response = run(on)
    assert [item.chunk_id for item in response.items] == ["anchor"]
    assert issued == [("anchor", security_policy, context)]
    assert response.explanation["selection_reason"] == "query_aware_evidence"
    assert "related_generation_mismatch" in response.related_diagnostics

    result = replace(result, generation_id="g2")
    response = run(on)
    assert [item.chunk_id for item in response.items] == ["anchor", "near"]
    assert response.items[1].cosine is None and response.items[1].confidence is None
