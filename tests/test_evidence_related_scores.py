"""`recall_evidence` nulls the scores of related items only.

It never nulls those of a trusted ranked hit the expansion also returned.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from recall import evidence
from recall.related import RelatedEvidenceResult
from recall.application import retrieval
from tests.test_query_aware_evidence import _Characters, _hit, _patch_evidence_calls, _result


def _evidence(monkeypatch, ranked, related, env):
    _patch_evidence_calls(monkeypatch, related)
    return retrieval.evidence_memory(
        object(), object(), "guitar", env=env,
        include_related="RECALL_QUERY_AWARE_EVIDENCE" not in env,
        retrieve=lambda *_args, **_kwargs: SimpleNamespace(
            result=_result(ranked), profile=SimpleNamespace(enforced_budget_ms=None), effective_k=5,
            related_seed_in_store=True, native_jira_items=(), paged_depth=None,
        ),
    )


def _scores(response) -> dict[str, tuple[float | None, float | None]]:
    return {item.chunk_id: (item.cosine, item.confidence) for item in response.items}


def test_a_ranked_hit_the_related_expansion_also_returns_keeps_its_scores(monkeypatch) -> None:
    """A ranked hit keeps its cosine and confidence; only an item the expansion added has None.

    red_proofs.toml#retrieval-related-ids-include-ranked-hits
    """
    anchor = _hit("anchor", "guitar recommendations")
    ranked = _hit("ranked", "guitar strings", ordinal=1)
    near = _hit("near", "guitar setup", ordinal=2)

    def related(_store, seed, *, relation, **_kwargs):
        return RelatedEvidenceResult(seed, relation, (replace(ranked, cosine=0.0), near), 0, "g1")

    response = _evidence(monkeypatch, [anchor, ranked], related, {})
    assert _scores(response) == {
        "anchor": (0.8, 0.9), "ranked": (0.8, 0.9), "near": (None, None),
    }


def test_a_ranked_hit_packed_as_a_neighbour_keeps_its_ranked_scores(monkeypatch) -> None:
    """A ranked hit that query-aware packing admits as a neighbour carries its ranked scores.

    red_proofs.toml#retrieval-related-ids-include-ranked-neighbours
    red_proofs.toml#retrieval-related-ids-neighbour-keeps-related-scores
    """
    anchor = _hit("anchor", "guitar recommendations", ordinal=2)
    ranked = _hit("ranked", "guitar strings", ordinal=3)
    monkeypatch.setattr(retrieval, "_query_aware_tokenizer", _Characters)
    anchor_item = evidence._item_payload(evidence._evidence_item(anchor))
    anchor_only = "[" + evidence._encode(anchor_item) + "]"
    monkeypatch.setattr(evidence, "_ANCHOR_TOKENS", len(anchor_only))
    monkeypatch.setattr(evidence, "_PROTECTED_TOKENS", 0)

    def related(_store, seed, *, relation, **_kwargs):
        read = (replace(ranked, cosine=0.1, confidence=0.2),)
        return RelatedEvidenceResult(seed, relation, read, 0, "g1")

    env = {"RECALL_QUERY_AWARE_EVIDENCE": "on"}
    response = _evidence(monkeypatch, [anchor, ranked], related, env)
    assert [item.chunk_id for item in response.items] == ["anchor", "ranked"]
    assert _scores(response) == {"anchor": (0.8, 0.9), "ranked": (0.8, 0.9)}


def test_a_demoted_ranked_hit_the_ordinal_read_trusts_is_still_packed(monkeypatch) -> None:
    """An ordinal neighbour the related read trusts stays packed when the ranked result demoted it.

    It is reported as related, and the pool keeps one entry for its id.

    red_proofs.toml#retrieval-query-aware-neighbours-keep-trusted-demoted-hit
    red_proofs.toml#retrieval-query-aware-neighbours-pool-keeps-one-copy
    """
    anchor = _hit("anchor", "guitar recommendations", ordinal=2)
    low = _hit("low", "the next paragraph", ordinal=3, verdict="low_confidence")
    monkeypatch.setattr(retrieval, "_query_aware_tokenizer", _Characters)

    def related(_store, seed, *, relation, **_kwargs):
        return RelatedEvidenceResult(seed, relation, (replace(low, verdict="ok"),), 0, "g1")

    pools = []
    build = retrieval._evidence_bundle

    def spy(*args, **kwargs):
        bundle, pool, related_ids = build(*args, **kwargs)
        pools.append([hit.chunk.id for hit in pool.hits])
        return bundle, pool, related_ids

    monkeypatch.setattr(retrieval, "_evidence_bundle", spy)
    response = _evidence(monkeypatch, [anchor, low], related, {"RECALL_QUERY_AWARE_EVIDENCE": "on"})
    assert _scores(response) == {"anchor": (0.8, 0.9), "low": (None, None)}
    assert pools == [["anchor", "low"]]
