"""`recall.eval.longmemeval_perq.evaluate` writes the report a published LongMemEval number cites.

The other perq tests pin denominators and visit order. This one pins the whole report on a fixed
master, deterministic embedder and fixed question set: every key, the key order, the rounding,
the miss list and the per-type partition, with a deliberate miss and question types that arrive
unsorted. Only `latency_ms` is a wall clock, so it is pinned by its keys, in place.
"""
from __future__ import annotations

import json
import uuid

import pytest

from recall.embeddings import HashingEmbedder
from recall.eval.longmemeval_perq import evaluate
from recall.index import Indexer
from recall.store import PgVectorStore

from .conftest import TEST_DSN, requires_db

pytestmark = requires_db

#: Fit = idx 0, 2, 4, 6; held = idx 1, 3, 5. q4 asks about one session and names another as its
#: answer, so it is a miss at k=1 on the held half.
_QUESTIONS = [
    {"id": "q1", "query": "deploy target", "haystack_files": ["s1.md", "s2.md"],
     "relevant_files": ["s1.md"], "answerable": True, "question_type": "zeta"},
    {"id": "q2", "query": "database backup", "haystack_files": ["s2.md", "s3.md"],
     "relevant_files": ["s2.md"], "answerable": True, "question_type": "zeta"},
    {"id": "q3", "query": "oncall rotation", "haystack_files": ["s3.md", "s4.md"],
     "relevant_files": ["s3.md"], "answerable": True, "question_type": "alpha"},
    {"id": "q4", "query": "incident review", "haystack_files": ["s4.md", "s5.md"],
     "relevant_files": ["s5.md"], "answerable": True, "question_type": "alpha"},
    {"id": "q5", "query": "release freeze", "haystack_files": ["s5.md", "s1.md"],
     "relevant_files": ["s5.md"], "answerable": True},
    {"id": "q6", "query": "airspeed of a swallow", "haystack_files": ["s1.md", "s3.md"],
     "relevant_files": [], "answerable": False},
    {"id": "q7", "query": "unrelated nonsense xyzzy", "haystack_files": ["s2.md", "s4.md"],
     "relevant_files": [], "answerable": False},
]


@pytest.fixture()
def master(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in (
        ("s1.md", "the deploy target is staging"),
        ("s2.md", "the database backup runs nightly"),
        ("s3.md", "the oncall rotation is weekly"),
        ("s4.md", "the incident review is on friday"),
        ("s5.md", "the release freeze starts in december"),
    ):
        (corpus / name).write_text(text, encoding="utf-8")
    emb = HashingEmbedder(dim=64)
    table = "pqr_" + uuid.uuid4().hex[:8]
    store = PgVectorStore(TEST_DSN, dim=emb.dim, table=table)
    try:
        store.ensure_schema()
        Indexer(store, emb).index_path(corpus)
        yield emb, table
    finally:
        store.drop_table()
        store.close()


_EXPECTED_HELD = (
    '{"protocol": "per-question haystack", "master_table": "<master>", '
    '"master_coverage": {"sessions_required": 5, "sessions_present": 5}, '
    '"haystack_chunks": {"n": 3, "mean": 2, "min": 2, "max": 2}, "questions": {"total": '
    '7, "held_out": 3, "score_retrieval_on": "held", "retrieval_scored_on": 2, '
    '"false_abstain_scored_on": 2, "abstention_accuracy_scored_on": 1}, "threshold": '
    '0.288, "hit_at_1": {"rate": 0.5, "ci": [0.0945, 0.9055], "n": 2}, "mrr": 0.5, '
    '"by_type": {"alpha": {"rate": 0.0, "ci": [0.0, 0.7935], "n": 1}, "zeta": {"rate": '
    '1.0, "ci": [0.2065, 1.0], "n": 1}}, "latency_ms": ["p50", "p95"], '
    '"abstention_accuracy": {"rate": 1.0, "ci": [0.2065, 1.0], "n": 1}, "false_abstain": '
    '{"rate": 0.0, "ci": [0.0, 0.6576], "n": 2}, "misses": [{"id": "q4", "query": '
    '"incident review", "expected": ["s5.md"], "got": ["s4.md"]}]}'
)
_EXPECTED_ALL = (
    '{"protocol": "per-question haystack", "master_table": "<master>", '
    '"master_coverage": {"sessions_required": 5, "sessions_present": 5}, '
    '"haystack_chunks": {"n": 6, "mean": 2, "min": 2, "max": 2}, "questions": {"total": '
    '7, "held_out": 3, "score_retrieval_on": "all", "retrieval_scored_on": 5, '
    '"false_abstain_scored_on": 2, "abstention_accuracy_scored_on": 1}, "threshold": '
    '0.288, "hit_at_1": {"rate": 0.8, "ci": [0.3755, 0.9638], "n": 5}, "mrr": 0.8, '
    '"by_type": {"?": {"rate": 1.0, "ci": [0.2065, 1.0], "n": 1}, "alpha": {"rate": 0.5, '
    '"ci": [0.0945, 0.9055], "n": 2}, "zeta": {"rate": 1.0, "ci": [0.3424, 1.0], "n": '
    '2}}, "latency_ms": ["p50", "p95"], "abstention_accuracy": {"rate": 1.0, "ci": '
    '[0.2065, 1.0], "n": 1}, "false_abstain": {"rate": 0.0, "ci": [0.0, 0.6576], "n": '
    '2}, "misses": [{"id": "q4", "query": "incident review", "expected": ["s5.md"], '
    '"got": ["s4.md"]}]}'
)


def _without_latency(rep: dict) -> str:
    return json.dumps(
        {key: value if key != "latency_ms" else sorted(value) for key, value in rep.items()}
    )


@pytest.mark.parametrize("mode", ["held", "all"])
def test_evaluate_report_is_byte_identical_on_a_fixed_master(master, mode) -> None:
    """The serialised report, less the wall clock, for each retrieval population.

    red_proofs.toml#perq-evaluate-type-order
    """
    emb, table = master
    rep = evaluate(TEST_DSN, table, _QUESTIONS, emb, k=1, score_retrieval_on=mode)
    got = _without_latency(rep).replace(table, "<master>")
    assert got == (_EXPECTED_HELD if mode == "held" else _EXPECTED_ALL)


def test_a_session_split_into_chunks_counts_once_in_the_miss_report(tmp_path) -> None:
    """Two chunks of one session file name that file once in the ranked file list.

    red_proofs.toml#perq-score-answerable-dedupes-files
    """
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    paragraph = "the release freeze starts in december and covers every service. "
    (corpus / "long.md").write_text(
        paragraph * 8 + "\n\n" + paragraph.replace("release", "deploy") * 8, encoding="utf-8"
    )
    (corpus / "other.md").write_text("the oncall rotation is weekly", encoding="utf-8")
    emb = HashingEmbedder(dim=64)
    table = "pqd_" + uuid.uuid4().hex[:8]
    store = PgVectorStore(TEST_DSN, dim=emb.dim, table=table)
    haystack = ["long.md", "other.md"]
    questions = [
        {"id": "f1", "query": "oncall rotation", "haystack_files": haystack,
         "relevant_files": ["other.md"], "answerable": True},
        {"id": "h1", "query": "release freeze", "haystack_files": haystack,
         "relevant_files": ["absent.md"], "answerable": True},
        {"id": "f2", "query": "airspeed of a swallow", "haystack_files": haystack,
         "relevant_files": [], "answerable": False},
        {"id": "h2", "query": "unrelated nonsense xyzzy", "haystack_files": haystack,
         "relevant_files": [], "answerable": False},
    ]
    try:
        store.ensure_schema()
        Indexer(store, emb).index_path(corpus)
        assert store.count() == 3, "long.md must index as two chunks for this test to mean anything"
        rep = evaluate(TEST_DSN, table, questions, emb, k=3)
    finally:
        store.drop_table()
        store.close()
    assert [m["id"] for m in rep["misses"]] == ["h1"]
    got = rep["misses"][0]["got"]
    assert sorted(got) == ["long.md", "other.md"] and len(got) == 2
    assert rep["misses"][0]["expected"] == ["absent.md"]
