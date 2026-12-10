"""`recall.eval.locomo.run` pools per-conversation results into the published report.

These tests replace the store, the embedder and `run_conversation` with fixed doubles, so they
pin what `run` itself does with the results: the pooling across conversations, the depth curve,
the coherence check between the headline and the curve, the workspace lifecycle, and the exact
keys, key order and rounding of the report a published LOCOMO number cites. No database, no
network and no paid API.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from recall.embeddings import HashingEmbedder
from recall.eval import locomo


class _Store:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.tenant = kwargs["tenant"]

    def __enter__(self) -> _Store:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _Clock:
    def __init__(self) -> None:
        self.ticks = iter([100.0, 102.34])

    def time(self) -> float:
        return next(self.ticks)


class _NamedReranker:
    name = "fake-reranker"


class _UnnamedReranker:
    pass


def _q(cat: int, hit_by_k: dict[int, bool], hit: bool | None = None) -> dict[str, Any]:
    return {
        "question": f"q{cat}",
        "category": cat,
        "evidence": ["D1:1"],
        "retrieved": ["D1:1"],
        "hit": hit_by_k[1] if hit is None else hit,
        "hit_by_k": hit_by_k,
    }


_RESULTS: dict[str, dict[str, Any]] = {
    "convA": {
        "sample_id": "convA",
        "turns": 7,
        "retrieval": {"cat3": {"n": 1}},
        "abstention": {"n": 1},
        "questions": [
            _q(3, {1: False, 5: True}),
            _q(1, {1: True, 5: True}),
            {"question": "adv", "category": 5, "abstained": True, "reason": "r", "top_cosine": 0.1},
        ],
    },
    "convB": {
        "sample_id": "convB",
        "turns": 4,
        "retrieval": {"cat1": {"n": 1}},
        "abstention": {"n": 1},
        "questions": [
            _q(1, {1: False, 5: False}),
            _q(2, {1: True, 5: True}),
            {"question": "adv", "category": 5, "abstained": False, "reason": "r", "top_cosine": 0.2},
        ],
    },
}


def _install(monkeypatch, results: dict[str, dict[str, Any]], seen: list[Path]) -> None:
    def fake_run_conversation(conversation, qa, *, store, corpus_dir, **kwargs):
        seen.append(corpus_dir)
        return results[store.tenant.removeprefix("locomo-")]

    monkeypatch.setattr(locomo, "_make_embedder", lambda _name: HashingEmbedder(dim=8))
    monkeypatch.setattr(locomo, "PgVectorStore", _Store)
    monkeypatch.setattr(locomo, "run_conversation", fake_run_conversation)
    monkeypatch.setattr(locomo, "model_stack", lambda: {"stack": "fixed"})
    monkeypatch.setattr(locomo, "generated_at", lambda: "2026-12-10T00:00:00Z")
    monkeypatch.setattr(locomo, "time", _Clock())


def _dataset(tmp_path: Path, ids: list[str]) -> Path:
    data = tmp_path / "locomo.json"
    data.write_text(
        json.dumps([{"sample_id": s, "conversation": {}, "qa": []} for s in ids]),
        encoding="utf-8",
    )
    return data


_EXPECTED_REPORT = (
    '{"benchmark": "LOCOMO", "metric": "evidence-turn hit@1 (retrieval only, no LLM judge)", '
    '"embedder": "hashing", "k": 1, "candidate_k": 20, "reranker": "fake-reranker", '
    '"depth_curve": {"1": {"overall": {"n": 4, "rate": 0.5, "ci95": [0.15, 0.85]}, '
    '"by_category": {"cat1": {"n": 2, "rate": 0.5, "ci95": [0.0945, 0.9055]}, '
    '"cat2-temporal": {"n": 1, "rate": 1.0, "ci95": [0.2065, 1.0]}, '
    '"cat3": {"n": 1, "rate": 0.0, "ci95": [0.0, 0.7935]}}}, '
    '"5": {"overall": {"n": 4, "rate": 0.75, "ci95": [0.3006, 0.9544]}, '
    '"by_category": {"cat1": {"n": 2, "rate": 0.5, "ci95": [0.0945, 0.9055]}, '
    '"cat2-temporal": {"n": 1, "rate": 1.0, "ci95": [0.2065, 1.0]}, '
    '"cat3": {"n": 1, "rate": 1.0, "ci95": [0.2065, 1.0]}}}}, '
    '"conversations": 2, "elapsed_s": 2.3, "stack": {"stack": "fixed"}, '
    '"generated_at": "2026-12-10T00:00:00Z", '
    '"retrieval_by_category": {"cat1": {"n": 2, "rate": 0.5, "ci95": [0.0945, 0.9055]}, '
    '"cat2-temporal": {"n": 1, "rate": 1.0, "ci95": [0.2065, 1.0]}, '
    '"cat3": {"n": 1, "rate": 0.0, "ci95": [0.0, 0.7935]}}, '
    '"retrieval_overall": {"n": 4, "rate": 0.5, "ci95": [0.15, 0.85]}, '
    '"abstention_adversarial": {"n": 2, "rate": 0.5, "ci95": [0.0945, 0.9055]}, '
    '"per_conversation": [{"sample_id": "convA", "turns": 7, "retrieval": {"cat3": {"n": 1}}, '
    '"abstention": {"n": 1}}, {"sample_id": "convB", "turns": 4, '
    '"retrieval": {"cat1": {"n": 1}}, "abstention": {"n": 1}}]}'
)


def test_run_report_is_byte_identical_for_fixed_conversation_results(tmp_path, monkeypatch):
    """The whole report, serialised, for two conversations whose categories arrive unsorted.

    red_proofs.toml#locomo-run-depth-curve-category-order
    """
    seen: list[Path] = []
    _install(monkeypatch, _RESULTS, seen)
    report = locomo.run(
        _dataset(tmp_path, ["convA", "convB"]), dsn="unused", embedder_name="hashing", k=1,
        limit=None, keep_corpus=tmp_path / "kept", table="unused", ks=[5],
        reranker=_NamedReranker(),
    )
    assert json.dumps(report) == _EXPECTED_REPORT
    assert seen == [tmp_path / "kept" / "convA", tmp_path / "kept" / "convB"]


def test_run_limit_and_unnamed_reranker_and_temporary_workspace(tmp_path, monkeypatch):
    """`limit` drops later conversations, the reranker falls back to its class name, and a run
    without `keep_corpus` removes the temporary workspace it scored in.

    red_proofs.toml#locomo-run-temporary-workspace-removed
    """
    seen: list[Path] = []
    _install(monkeypatch, _RESULTS, seen)
    report = locomo.run(
        _dataset(tmp_path, ["convA", "convB"]), dsn="unused", embedder_name="hashing", k=1,
        limit=1, keep_corpus=None, table="unused", reranker=_UnnamedReranker(),
    )
    assert report["reranker"] == "_UnnamedReranker"
    assert report["conversations"] == 1
    assert list(report["depth_curve"]) == ["1"]
    assert report["retrieval_overall"] == {"n": 2, "rate": 0.5, "ci95": [0.0945, 0.9055]}
    assert len(seen) == 1 and seen[0].name == "convA"
    assert seen[0].parent.name.startswith("locomo-")
    assert not seen[0].parent.exists()


def test_run_refuses_a_headline_scored_at_another_depth(tmp_path, monkeypatch):
    """A question whose `hit` disagrees with its `hit_by_k[k]` stops the run with the message.

    red_proofs.toml#locomo-run-coherence-check
    """
    drifted = {
        "convA": {
            "sample_id": "convA", "turns": 1, "retrieval": {}, "abstention": {"n": 0},
            "questions": [_q(1, {1: False, 5: True}, hit=True)],
        },
    }
    _install(monkeypatch, drifted, [])
    try:
        locomo.run(
            _dataset(tmp_path, ["convA"]), dsn="unused", embedder_name="hashing", k=1,
            limit=None, keep_corpus=tmp_path / "kept", table="unused", ks=[5],
        )
    except AssertionError as exc:
        message = str(exc)
    else:
        message = "no refusal"
    assert message == (
        "depth curve at k=1 reads 0.0 but the pooled headline hit@k reads 1.0: "
        "q['hit'] is not scored at k"
    )
