import json
import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from recall.embeddings import HashingEmbedder
from recall.eval import harness
from recall.eval.harness import AblationResult, _mean_or_nan, results_to_markdown, run_ablations

from tests.conftest import TEST_DSN, requires_db


@pytest.mark.parametrize("evaluate", [harness.run_nearmiss_eval, harness.run_trust_eval])
def test_threshold_evaluations_refuse_nonboolean_labels(tmp_path, monkeypatch, evaluate):
    """red_proofs.toml#threshold-evaluations-accept-malformed-labels"""
    queries = tmp_path / "queries.json"
    rows = [
        {"query": "What is the current limit?", "answerable": "false", "relevant_ids": []},
        {"query": "What is the delay?", "answerable": False, "relevant_ids": []},
        {"query": "Which note is current?", "trust": True, "expect": "abstain", "stale_ids": []},
    ]
    queries.write_text(json.dumps(rows), encoding="utf-8")
    measured = []

    def measure(_store, _embedder, plain):
        measured.extend(plain)
        return [0.8], [0.2]

    empty_result = SimpleNamespace(hits=[], abstained=True)
    monkeypatch.setattr(harness, "measure_top_cosines", measure)
    monkeypatch.setattr(harness, "research_search", lambda *args, **kwargs: empty_result)
    monkeypatch.setattr(harness, "HybridRetriever", lambda *args: SimpleNamespace(
        search=lambda *args, **kwargs: empty_result,
    ))

    def run_evaluation():
        return evaluate(
            "unused",
            [HashingEmbedder(dim=8)],
            queries_path=queries,
            store_factory=lambda _: nullcontext(SimpleNamespace(touch_files=lambda _: None)),
        )

    with pytest.raises(ValueError, match="boolean 'answerable' labels"):
        run_evaluation()
    assert not measured

    rows[0]["answerable"] = True
    queries.write_text(json.dumps(rows), encoding="utf-8")
    results = run_evaluation()
    assert measured == rows[:2]
    if evaluate is harness.run_trust_eval:
        assert results[0].n_trust_queries == 1


@requires_db
def test_run_ablations_hashing():
    # dense + hybrid only (skip rerank to avoid the model download in the test)
    results = run_ablations(TEST_DSN, [HashingEmbedder(dim=64)], fusions=["dense", "hybrid"])
    assert len(results) == 2
    for r in results:
        assert 0.0 <= r.p_at_5 <= 1.0
        assert 0.0 <= r.ndcg_at_10 <= 1.0
        assert r.fcr_no_guard == 1.0
        assert 0.0 <= r.fcr_with_guard <= 1.0
    # sanity: retrieval actually finds some relevant docs
    assert any(r.mrr > 0 for r in results)


def test_mean_or_nan_returns_nan_on_empty():
    # A rate with no data is not a score: see recall/eval/metrics.py's `fraction_true`
    # docstring. 0.0 would read as a real measurement of zero quality.
    assert math.isnan(_mean_or_nan([]))


def test_mean_or_nan_returns_the_mean_when_non_empty():
    assert _mean_or_nan([0.0, 0.5, 1.0]) == 0.5


def test_results_to_markdown_renders_n_a_for_a_nan_metric_not_the_string_nan():
    # A config with no answerable queries: p_at_5/r_at_5/mrr/ndcg_at_10 are all NaN.
    # `f"{float('nan'):.3f}"` renders the literal string "nan", which is exactly the bug this
    # test guards: the table must go through `_fmt_rate` and print "n/a" instead.
    result = AblationResult(
        embedder="hashing-64", fusion="dense",
        p_at_5=float("nan"), r_at_5=float("nan"), mrr=float("nan"), ndcg_at_10=float("nan"),
        fcr_no_guard=1.0, fcr_with_guard=0.0,
    )
    table = results_to_markdown([result])
    row = next(line for line in table.splitlines() if line.startswith("| hashing-64 |"))
    # Scoped to the data row, not the whole table: the footnote prose below it legitimately
    # contains "unanswerable", which itself contains the substring "nan".
    assert "nan" not in row.lower()
    assert row.count("n/a") == 4


@requires_db
def test_run_trust_eval_baseline_trusts_stale_and_trust_layer_does_not(tmp_path):
    import json

    from recall.embeddings import HashingEmbedder
    from recall.eval.harness import run_trust_eval

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "limit_v1.md").write_text(
        "the api request limit is one hundred requests per second per key", encoding="utf-8"
    )
    (corpus / "limit_v2.md").write_text(
        "---\nsupersedes: limit_v1.md\n---\nthrottling revision: twenty requests per second "
        "enforced at the gateway",
        encoding="utf-8",
    )
    (corpus / "freeze.md").write_text(
        "---\nvalid_until: 2020-01-01\n---\na deploy freeze is in effect for the winter release",
        encoding="utf-8",
    )
    (corpus / "filler.md").write_text("unrelated observability notes about tracing", encoding="utf-8")
    (corpus / "metrics_doc.md").write_text(
        "dashboards display latency percentiles for every deployed service", encoding="utf-8"
    )
    queries = tmp_path / "queries.json"
    queries.write_text(
        json.dumps(
            [
                # two answerable + one unanswerable query give the in-run calibration a
                # sane threshold below the trust queries' stale-hit cosines
                {"id": "q1", "query": "notes about tracing observability", "answerable": True,
                 "relevant_ids": ["filler.md:0"]},
                {"id": "q2", "query": "latency percentiles dashboards", "answerable": True,
                 "relevant_ids": ["metrics_doc.md:0"]},
                {"id": "u1", "query": "zebra migration patterns in the serengeti",
                 "answerable": False, "relevant_ids": []},
                {"id": "t1", "query": "api request limit one hundred requests per second per key",
                 "trust": True, "expect": "successor", "stale_ids": ["limit_v1.md:0"],
                 "successor_ids": ["limit_v2.md:0"]},
                {"id": "t2", "query": "a deploy freeze is in effect", "trust": True,
                 "expect": "abstain", "stale_ids": ["freeze.md:0"], "successor_ids": []},
            ]
        ),
        encoding="utf-8",
    )
    results = run_trust_eval(
        TEST_DSN, [HashingEmbedder(dim=64)], corpus_dir=corpus, queries_path=queries
    )
    assert len(results) == 1
    r = results[0]
    # the stale memory is worded closest to the query: plain search returns it as the answer
    assert r.str_baseline > 0.0
    # the trust layer never presents a stale memory as trustworthy
    assert r.str_trust == 0.0
    assert r.successor_acc == 1.0
    assert r.abstain_acc == 1.0
    # trust evaluation must not damage ordinary answerable retrieval
    assert r.mrr_answerable_trust == r.mrr_answerable_baseline
    # RECENCY baseline ("trust the newest indexed memory"): the stale docs are re-indexed after
    # the successor — a re-sync/edit any living corpus performs constantly — so the newest
    # timestamp IS the stale memory. A per-document timestamp cannot see the supersession
    # relation; the heuristic picks the stale doc on every trust query here.
    assert r.str_recency == 1.0
    # while the trust layer, reading the declared relation, still never trusts it (same run)
    assert r.str_trust == 0.0


def test_report_qualifies_the_single_gold_precision_ceiling():
    """DOC-002: a multi-gold result can exceed the bundled dataset's P@5 ceiling.

    Red proof: e5f7892b8 results_to_markdown() emits an unconditional cap and
    fails the bundled-dataset qualification assertion below.
    """
    from recall.eval.metrics import precision_at_k

    precision = precision_at_k(["a", "b", "c", "d", "e"], {"a", "b"}, k=5)
    result = AblationResult(
        embedder="custom", fusion="dense", p_at_5=precision, r_at_5=1.0,
        mrr=1.0, ndcg_at_10=1.0, fcr_no_guard=1.0, fcr_with_guard=0.0,
    )

    report = results_to_markdown([result])

    assert "| custom | dense | 0.400 |" in report
    assert "bundled evaluation dataset" in report
    assert "custom query sets" in report
