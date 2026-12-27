"""Regression coverage for opt-in query-aware MCP evidence packing."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
import threading
from types import SimpleNamespace

from recall.evidence import build_query_aware_evidence_bundle
from recall.related import RelatedEvidenceResult
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.types import Chunk, Provenance, StalenessReport, TrustedHit, TrustedResult, Validity, Verdict
from recall.application import retrieval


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


def _patch_evidence_calls(monkeypatch, related) -> None:
    """Replace the related read, card registration and cost surface `evidence_memory` makes."""
    monkeypatch.setattr(retrieval, "trusted_related", related)
    monkeypatch.setattr(retrieval, "register_evidence_cards", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(retrieval, "_cost_surface", lambda *_args: ({}, 0.0, False))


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

    from recall.evidence import _encode, _evidence_item, _item_payload

    def serialized(hits: list[TrustedHit]) -> int:
        return len("[" + ",".join(_encode(_item_payload(_evidence_item(h))) for h in hits) + "]")

    big, filler = _hit("big", "a" * 4100), _hit("filler", "b" * 100)
    edge = _hit("edge", "")
    over_cap_by = 4
    edge = _hit("edge", "c" * (8000 + over_cap_by - serialized([big, filler, edge])))
    assert serialized([big, filler, edge]) == 8000 + over_cap_by
    near_cap, _ = build_query_aware_evidence_bundle(
        _result([big, filler, edge]), max_items=5, tokenizer=_Characters(), neighbours=lambda _: (),
    )
    assert [item.chunk_id for item in near_cap.items] == ["big", "filler"]


def test_precheck_does_not_count_array_overhead_twice() -> None:
    """red_proofs.toml#query-aware-precheck-counts-array-overhead-twice"""

    def count_tokens(text: str) -> int:
        return 16 + _BodyWords().count_tokens(text)

    anchor = _hit("anchor", "guitar " * 3900)
    boundary = _hit("boundary", "details " * 4084)
    bundle, _ = build_query_aware_evidence_bundle(
        _result([anchor, boundary]),
        max_items=2,
        tokenizer=SimpleNamespace(count_tokens=count_tokens),
        neighbours=lambda _: (),
    )
    assert [item.chunk_id for item in bundle.items] == ["anchor", "boundary"]


def test_query_aware_reports_demoted_hits_like_the_ranked_prefix() -> None:
    """BUG-001: hits that are all demoted are reported as no supporting evidence, not a corpus gap.

    red_proofs.toml#query-aware-demoted-hits-read-as-corpus-gap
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

    red_proofs.toml#query-aware-switch-accepts-boolean-synonyms
    """
    import pytest

    from recall_mcp.settings import query_aware_evidence_enabled

    assert query_aware_evidence_enabled({"RECALL_QUERY_AWARE_EVIDENCE": "  "}) is False
    assert query_aware_evidence_enabled({"RECALL_QUERY_AWARE_EVIDENCE": " ON "}) is True
    with pytest.raises(ValueError, match="must be off or on"):
        query_aware_evidence_enabled({"RECALL_QUERY_AWARE_EVIDENCE": "yes"})


def test_cold_tokenizer_cache_refuses_startup_without_a_request(monkeypatch, tmp_path) -> None:
    """A cold tokenizer cache refuses startup at once, naming TIKTOKEN_CACHE_DIR, and sends nothing.

    Invariant: loading the query-aware tokenizer never reaches the network. tiktoken downloads
    o200k_base on a cache miss through ``requests.get`` with no timeout, so a proxy that accepts and
    never answers blocked startup past a 300 s cap (measured 2026-12-01). Only that transport is
    replaced here; tiktoken's registry, cache lookup and loader are real.

    red_proofs.toml#query-aware-tokenizer-downloads-on-cache-miss
    red_proofs.toml#query-aware-tokenizer-download-error-escapes
    """
    import pytest
    import requests
    import tiktoken.load
    import tiktoken.registry

    requested: list[str] = []

    def stalled(url: str, *args, **kwargs):
        requested.append(url)
        raise requests.exceptions.ConnectTimeout(f"stand-in for a stalled proxy: {url}")

    monkeypatch.setattr(requests, "get", stalled)
    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    read_file = tiktoken.load.read_file
    retrieval._query_aware_tokenizer.cache_clear()
    try:
        with pytest.raises(Exception) as caught:
            retrieval._query_aware_tokenizer()
    finally:
        retrieval._query_aware_tokenizer.cache_clear()
    assert requested == []
    assert isinstance(caught.value, ValueError) and "TIKTOKEN_CACHE_DIR" in str(caught.value)
    assert tiktoken.load.read_file is read_file


def test_offline_tokenizer_guard_survives_concurrent_loads() -> None:
    """red_proofs.toml#query-aware-tokenizer-guard-is-thread-safe"""
    from recall.application.retrieval import _tiktoken_cache_only

    reads: list[str] = []

    def read_file(path: str) -> bytes:
        reads.append(path)
        return b"remote"

    load = SimpleNamespace(read_file=read_file)
    first_entered = threading.Event()
    release_first = threading.Event()
    second_entered = threading.Event()
    allow_second_read = threading.Event()
    failures: list[BaseException] = []

    def first_load() -> None:
        try:
            with _tiktoken_cache_only(load):
                first_entered.set()
                release_first.wait(5)
        except BaseException as exc:
            failures.append(exc)

    def second_load() -> None:
        try:
            first_entered.wait(5)
            with _tiktoken_cache_only(load):
                second_entered.set()
                allow_second_read.wait(5)
                try:
                    load.read_file("https://example.invalid/encoding")
                except FileNotFoundError:
                    pass
        except BaseException as exc:
            failures.append(exc)

    first = threading.Thread(target=first_load)
    second = threading.Thread(target=second_load)
    first.start()
    assert first_entered.wait(5)
    second.start()
    second_entered.wait(1)
    release_first.set()
    try:
        assert second_entered.wait(5)
        allow_second_read.set()
    finally:
        release_first.set()
        allow_second_read.set()
        first.join(5)
        second.join(5)

    assert not first.is_alive() and not second.is_alive()
    assert failures == []
    assert reads == []
    assert load.read_file is read_file


def test_query_aware_audit_counts_only_the_pool_it_packed(monkeypatch) -> None:
    """BUG-002: the memory audit counts the hits query-aware packing selected from.

    red_proofs.toml#query-aware-audit-counts-related-expansion
    """
    anchor = _hit("anchor", "guitar recommendations")
    expanded = _hit("expanded", "guitar shop", source="shops")
    profile = SimpleNamespace(enforced_budget_ms=None)
    monkeypatch.setattr(retrieval, "_query_aware_tokenizer", _Characters)

    def related(_store, seed, *, relation, **_kwargs):
        items = (expanded,) if relation == "source" else ()
        return RelatedEvidenceResult(seed, relation, items, 0, "g1")

    _patch_evidence_calls(monkeypatch, related)
    response = retrieval.evidence_memory(
        object(), object(), "guitar",
        env={"RECALL_QUERY_AWARE_EVIDENCE": "on"}, explain=True, include_related=True,
        retrieve=lambda *_args, **_kwargs: SimpleNamespace(
            result=_result([anchor]), profile=profile, effective_k=5,
            related_seed_in_store=True, native_jira_items=(), paged_depth=None,
        ),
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
    security_policy, context = SourceSecurityPolicy(()), AccessContext("alice", "t")
    issued: list[tuple[str, object, object]] = []

    def read_neighbours(_store, seed, *, relation, security_policy, access_context, **kwargs):
        issued.append((seed, security_policy, access_context))
        return RelatedEvidenceResult(seed, relation, (near,), 0, "g2")

    _patch_evidence_calls(monkeypatch, read_neighbours)
    def run(env):
        return retrieval.evidence_memory(
            object(), object(), "guitar",
            env=env, explain=True, security_policy=security_policy, access_context=context,
            retrieve=lambda *_args, **_kwargs: SimpleNamespace(
                result=result, profile=profile, effective_k=5, related_seed_in_store=True,
                native_jira_items=(), paged_depth=None,
            ),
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


def test_a_refused_neighbour_read_is_named_and_packs_the_ranked_hits(monkeypatch) -> None:
    """red_proofs.toml#query-aware-neighbour-refusal-unnamed"""
    anchor = _hit("anchor", "guitar recommendations")
    profile = SimpleNamespace(enforced_budget_ms=None)
    monkeypatch.setattr(retrieval, "_query_aware_tokenizer", _Characters)

    def refuse(_store, seed, *, relation, **_kwargs):
        raise PermissionError(seed)

    _patch_evidence_calls(monkeypatch, refuse)
    response = retrieval.evidence_memory(
        object(), object(), "guitar", env={"RECALL_QUERY_AWARE_EVIDENCE": "on"}, explain=True,
        retrieve=lambda *_args, **_kwargs: SimpleNamespace(
            result=_result([anchor]), profile=profile, effective_k=5,
            related_seed_in_store=True, native_jira_items=(), paged_depth=None,
        ),
    )
    assert [item.chunk_id for item in response.items] == ["anchor"]
    assert response.related_diagnostics == ["related_refused:PermissionError"]
    assert response.explanation["selection_reason"] == "query_aware_evidence"


def test_a_candidate_that_cannot_fit_is_refused_without_pricing_the_whole_packet() -> None:
    """PERF-001: a candidate over the remaining budget never re-tokenizes the joined packet.

    red_proofs.toml#query-aware-prices-every-refused-candidate
    """
    whole_packets: list[int] = []

    class _CountingWords(_BodyWords):
        def count_tokens(self, text: str) -> int:
            if len(json.loads(text)) > 1:
                whole_packets.append(1)
            return super().count_tokens(text)

    oversized = [_hit(f"big{rank}", "tool " * 5000) for rank in range(8)]
    bundle, _ = build_query_aware_evidence_bundle(
        _result([_hit("anchor", "guitar " * 3990), *oversized]),
        max_items=10, tokenizer=_CountingWords(), neighbours=lambda _: (),
    )
    assert [item.chunk_id for item in bundle.items] == ["anchor"]
    assert whole_packets == []


def test_a_neighbour_is_priced_as_itself_not_as_a_refused_ranked_hit_with_its_id() -> None:
    """FIX-009 repair: a neighbour sharing a chunk id with a refused ranked hit is priced as itself.

    red_proofs.toml#query-aware-neighbour-priced-as-ranked-hit
    """
    from recall.evidence import _encode, _evidence_item, _item_payload

    def serialized(hits: list[TrustedHit]) -> int:
        return len("[" + ",".join(_encode(_item_payload(_evidence_item(h))) for h in hits) + "]")

    anchor = _hit("anchor", "guitar", ordinal=2)
    protected_limit = serialized([anchor]) + 3_000
    filler = _hit("filler", "", source="other")
    filler = _hit("filler", "f" * (protected_limit - 900 - serialized([anchor, filler])), source="other")
    near = _hit("near", "", ordinal=3)
    neighbour = replace(near, cosine=0.5, confidence=0.4)
    room = 1_000 - (serialized([anchor, filler, neighbour]) - serialized([anchor, filler]))
    near = _hit("near", "n" * room, ordinal=3)
    ranked = replace(near, cosine=0.123456789, confidence=0.987654321)
    neighbour = replace(near, cosine=0.5, confidence=0.4)
    assert serialized([anchor, filler, neighbour]) - serialized([anchor, filler]) == 1_000
    assert serialized([anchor, filler, ranked]) - serialized([anchor, filler]) > 1_000

    blocker = _hit("blocker", "b" * 5_000, source="other")
    bundle, added = build_query_aware_evidence_bundle(
        _result([anchor, blocker, filler, ranked]),
        max_items=8,
        tokenizer=_Characters(),
        neighbours=lambda _: [neighbour],
    )
    assert added == (neighbour,)
    assert [item.chunk_id for item in bundle.items] == ["anchor", "filler", "near"]
    assert bundle.items[2].cosine == 0.5


def test_backfill_reranks_a_source_after_it_contributes_a_passage() -> None:
    """PERF-003: cached backfill priorities are refreshed for the source a passage came from.

    red_proofs.toml#query-aware-backfill-keeps-stale-priorities
    """
    filler = ". " + "zz " * 997
    hits = [
        _hit("anchor", "x " * 3990, source="other"),
        _hit("protected", "y " * 2000, source="other"),
        _hit("first", "guitar alpha beta" + filler + "zz", source="s1"),
        _hit("repeat", "guitar alpha beta" + filler + "zz zz", source="s1"),
        _hit("novel", "guitar gamma delta" + filler + "zz zz zz", source="s2"),
    ]
    bundle, _ = build_query_aware_evidence_bundle(
        _result(hits), max_items=8, tokenizer=_BodyWords(), neighbours=lambda _: (),
    )
    assert [item.chunk_id for item in bundle.items] == ["anchor", "protected", "first", "novel"]


def test_neighbour_lookups_stop_once_the_neighbour_allowance_is_spent() -> None:
    """SEC-001: no anchor's neighbours are read after the neighbour allowance is used up.

    red_proofs.toml#query-aware-reads-neighbours-past-the-allowance
    """
    first = _hit("first", "guitar " * 100, ordinal=2)
    second = _hit("second", "guitar " * 100, ordinal=7)
    near = _hit("near", "details " * 1000, ordinal=3)
    seeds: list[str] = []

    def neighbours(anchor: TrustedHit) -> list[TrustedHit]:
        seeds.append(anchor.chunk.id)
        return [near] if anchor is first else [_hit("far", "more", ordinal=8)]

    bundle, added = build_query_aware_evidence_bundle(
        _result([first, second]), max_items=8, tokenizer=_BodyWords(), neighbours=neighbours,
    )
    assert [item.chunk_id for item in bundle.items] == ["first", "second", "near"]
    assert added == (near,) and seeds == ["first"]


def test_neighbour_reads_ask_for_exactly_the_two_adjacent_ordinals(monkeypatch) -> None:
    """Each anchor's neighbour read asks for two ordinal neighbours, the chunks at plus and minus one.

    red_proofs.toml#query-aware-neighbour-read-fetches-past-the-adjacent-pair
    """
    anchor = _hit("anchor", "guitar recommendations", ordinal=5)
    profile = SimpleNamespace(enforced_budget_ms=None)
    monkeypatch.setattr(retrieval, "_query_aware_tokenizer", _Characters)
    reads: list[tuple[str, int]] = []

    def read_neighbours(_store, seed, *, relation, max_items, **_kwargs):
        reads.append((relation, max_items))
        return RelatedEvidenceResult(seed, relation, (), 0, "g1")

    _patch_evidence_calls(monkeypatch, read_neighbours)
    retrieval.evidence_memory(
        object(), object(), "guitar",
        env={"RECALL_QUERY_AWARE_EVIDENCE": "on"},
        retrieve=lambda *_args, **_kwargs: SimpleNamespace(
            result=_result([anchor]), profile=profile, effective_k=5,
            related_seed_in_store=True, native_jira_items=(), paged_depth=None,
        ),
    )
    assert reads == [("ordinal", 2)]


def test_mcp_stops_neighbour_reads_with_one_token_left(monkeypatch) -> None:
    """red_proofs.toml#query-aware-reads-neighbours-with-unusable-remainder"""
    from recall import evidence

    first = _hit("first", "guitar", ordinal=2)
    second = _hit("second", "guitar", ordinal=7)
    near = _hit("near", "details", ordinal=3)
    fragment = evidence._encode(evidence._item_payload(evidence._evidence_item(near)))
    monkeypatch.setattr(evidence, "_NEIGHBOUR_TOKENS", len(fragment) + 2)
    monkeypatch.setattr(retrieval, "_query_aware_tokenizer", _Characters)
    seeds: list[str] = []

    def related(_store, seed, *, relation, **_kwargs):
        seeds.append(seed)
        return RelatedEvidenceResult(seed, relation, (near,) if seed == "first" else (), 0, "g1")

    _patch_evidence_calls(monkeypatch, related)
    response = retrieval.evidence_memory(
        object(), object(), "guitar", env={"RECALL_QUERY_AWARE_EVIDENCE": "on"},
        retrieve=lambda *_args, **_kwargs: SimpleNamespace(
            result=_result([first, second]), profile=SimpleNamespace(enforced_budget_ms=None),
            effective_k=5, related_seed_in_store=True, native_jira_items=(), paged_depth=None,
        ),
    )
    assert [item.chunk_id for item in response.items] == ["first", "second", "near"]
    assert seeds == ["first"]


def test_startup_refuses_query_aware_packing_without_its_extra(monkeypatch) -> None:
    """DEPLOY-003: startup, not the first request, refuses the switch when tiktoken is absent.

    red_proofs.toml#query-aware-startup-skips-the-tokenizer
    """
    import sys

    import pytest

    monkeypatch.setitem(sys.modules, "tiktoken", None)
    retrieval._query_aware_tokenizer.cache_clear()
    try:
        with pytest.raises(ValueError, match="evidence-packing"):
            retrieval.startup_retrieval_profile({"RECALL_QUERY_AWARE_EVIDENCE": "on"})
    finally:
        retrieval._query_aware_tokenizer.cache_clear()
