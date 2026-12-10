"""Characterization of `recall.eval.labelled.evaluate`: the whole report each of its steps writes.

The labelled harness produces published numbers, so its report is pinned whole rather than field
by field: every arm's hit rate, interval, MRR, latency and misses, the abstention rates, the
threshold, the question counts and the corpus completeness pair. The clock is the paired fake of
`tests/test_eval_latency_percentiles.py`, so latency is exact too. A fake reranker stands in for
the cross encoder, so the optional arm runs without a model download. The expected values were
taken from `evaluate` before it was split into its steps, so the split is held to the same report.
"""
from __future__ import annotations

import logging
import uuid

from recall.eval import labelled as labelled_mod
from recall.eval.labelled import evaluate
from recall.embeddings import HashingEmbedder
from recall.store import PgVectorStore
from recall.types import ScoredChunk

from .conftest import TEST_DSN, requires_db
from .test_eval_latency_percentiles import _DELTAS, _PairedClock

_FILES = {
    "a.md": "the deploy target is staging",
    "b.md": "the database backup review runs nightly",
    "c.md": "the oncall rotation is weekly",
    "d.md": "the incident review is on friday",
    "e.md": "the cache warmup runs at dawn",
    "f.md": "the release train leaves on tuesday",
}

#: Indexes 0, 2, 4, 6 fit the threshold; 1, 3, 5, 7 are held. `q4` is labelled with a file that
#: does not answer it, so the lexical arms record a miss. `b.md` shares one of its words so that
#: BM25's second result is ranked by score: every other file scores zero, and BM25 orders a tie by
#: chunk id, a hash of the file's path, which changes with the temporary directory.
_QUESTIONS = [
    {"id": "q1", "query": "deploy target", "relevant_files": ["a.md"], "answerable": True},
    {"id": "q2", "query": "database backup", "relevant_files": ["b.md"], "answerable": True},
    {"id": "q3", "query": "oncall rotation", "relevant_files": ["c.md"], "answerable": True},
    {"id": "q4", "query": "incident review", "relevant_files": ["f.md"], "answerable": True},
    {"id": "q5", "query": "cache warmup", "relevant_files": ["e.md"], "answerable": True},
    {"id": "q6", "query": "airspeed of a swallow", "relevant_files": [], "answerable": False},
    {"id": "q7", "query": "unrelated nonsense xyzzy", "relevant_files": [], "answerable": False},
    {"id": "q8", "query": "release train", "relevant_files": ["f.md"], "answerable": True},
]


class _ReversingReranker:
    """Stands in for the cross encoder: the pool in reverse, so the arm differs from `hybrid`."""

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        return list(reversed(hits))


def _corpus(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in _FILES.items():
        (corpus / name).write_text(text, encoding="utf-8")
    return corpus


@requires_db
def test_every_step_reports_what_it_reported_before_the_split(tmp_path, monkeypatch) -> None:
    """red_proofs.toml#labelled-evaluate-step-mrr-rounding"""
    import recall.rerank

    monkeypatch.setattr(recall.rerank, "CrossEncoderReranker", _ReversingReranker)
    monkeypatch.setattr(labelled_mod, "time", _PairedClock(_DELTAS))
    corpus = _corpus(tmp_path)
    emb = HashingEmbedder(dim=64)
    table = "labsteps_" + uuid.uuid4().hex[:8]
    store = PgVectorStore(TEST_DSN, dim=emb.dim, table=table)
    try:
        rep = evaluate(TEST_DSN, corpus, _QUESTIONS, emb, k=2, rerank=True, table=table,
                       score_retrieval_on="all", candidate_k=4)
        assert rep["corpus"].pop("table") == table
        assert rep == _EXPECTED_ALL, f"observed {rep!r}"
    finally:
        store.drop_table()
        store.close()


@requires_db
def test_the_default_run_reports_the_held_half_and_drops_its_table(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(labelled_mod, "time", _PairedClock(_DELTAS))
    corpus = _corpus(tmp_path)
    rep = evaluate(TEST_DSN, corpus, _QUESTIONS, HashingEmbedder(dim=64), k=2)
    assert rep == _EXPECTED_HELD, f"observed {rep!r}"


@requires_db
def test_an_incomplete_index_is_reported_and_warned_about(tmp_path, monkeypatch, caplog) -> None:
    class _OneSourceShort(PgVectorStore):
        def source_content_hashes(self):
            hashes = super().source_content_hashes()
            return dict(sorted(hashes.items())[1:])

    monkeypatch.setattr(labelled_mod, "PgVectorStore", _OneSourceShort)
    monkeypatch.setattr(labelled_mod, "time", _PairedClock(_DELTAS))
    corpus = _corpus(tmp_path)
    table = "labshort_" + uuid.uuid4().hex[:8]
    store = PgVectorStore(TEST_DSN, dim=64, table=table)
    try:
        with caplog.at_level(logging.WARNING, logger=labelled_mod.__name__):
            rep = evaluate(TEST_DSN, corpus, _QUESTIONS, HashingEmbedder(dim=64), k=2, table=table)
        assert rep["corpus"] == {
            "files": 6, "chunks": 6, "sources_expected": 6, "sources_indexed": 5,
            "index_seconds": 0.0, "table": table,
        }
        assert [r.getMessage() for r in caplog.records if r.name == labelled_mod.__name__] == [
            f"index incomplete: 5 source(s) in {table}, expected 6 — re-run to repair "
            "(indexing skips by content hash, so only the missing files are embedded)"
        ]
    finally:
        store.drop_table()
        store.close()


#: The report of `evaluate` before the split, for `score_retrieval_on="all"` with the reranker
#: arm, observed on the remote test host.
_EXPECTED_ALL: dict = {'corpus': {'files': 6,
            'chunks': 6,
            'sources_expected': 6,
            'sources_indexed': 6,
            'index_seconds': 0.0},
 'questions': {'total': 8,
               'answerable': 6,
               'unanswerable': 2,
               'held_out': 4,
               'score_retrieval_on': 'all',
               'retrieval_scored_on': 6,
               'false_abstain_scored_on': 3,
               'abstention_accuracy_scored_on': 1},
 'candidate_k': 4,
 'threshold': 0.288,
 'arms': {'bm25': {'hit_at_2': {'rate': 0.8333, 'ci': (0.4365, 0.9699), 'n': 6},
                   'mrr': 0.8333,
                   'latency_ms': {'p50': 10.0, 'p95': 30.0},
                   'misses': [{'id': 'q4',
                               'query': 'incident review',
                               'expected': ['f.md'],
                               'got': ['d.md', 'b.md']}]},
          'dense': {'hit_at_2': {'rate': 0.8333, 'ci': (0.4365, 0.9699), 'n': 6},
                    'mrr': 0.8333,
                    'latency_ms': {'p50': 10.0, 'p95': 30.0},
                    'misses': [{'id': 'q4',
                                'query': 'incident review',
                                'expected': ['f.md'],
                                'got': ['d.md', 'b.md']}]},
          'sparse': {'hit_at_2': {'rate': 0.8333, 'ci': (0.4365, 0.9699), 'n': 6},
                     'mrr': 0.8333,
                     'latency_ms': {'p50': 10.0, 'p95': 30.0},
                     'misses': [{'id': 'q4',
                                 'query': 'incident review',
                                 'expected': ['f.md'],
                                 'got': ['d.md', 'b.md']}]},
          'hybrid': {'hit_at_2': {'rate': 0.8333, 'ci': (0.4365, 0.9699), 'n': 6},
                     'mrr': 0.8333,
                     'latency_ms': {'p50': 10.0, 'p95': 30.0},
                     'misses': [{'id': 'q4',
                                 'query': 'incident review',
                                 'expected': ['f.md'],
                                 'got': ['d.md', 'b.md']}]},
          'hybrid+rerank': {'hit_at_2': {'rate': 0.1667, 'ci': (0.0301, 0.5635), 'n': 6},
                            'mrr': 0.0833,
                            'latency_ms': {'p50': 10.0, 'p95': 30.0},
                            'misses': [{'id': 'q1',
                                        'query': 'deploy target',
                                        'expected': ['a.md'],
                                        'got': ['d.md', 'b.md']},
                                       {'id': 'q2',
                                        'query': 'database backup',
                                        'expected': ['b.md'],
                                        'got': ['c.md', 'a.md']},
                                       {'id': 'q3',
                                        'query': 'oncall rotation',
                                        'expected': ['c.md'],
                                        'got': ['d.md', 'b.md']},
                                       {'id': 'q5',
                                        'query': 'cache warmup',
                                        'expected': ['e.md'],
                                        'got': ['c.md', 'b.md']},
                                       {'id': 'q8',
                                        'query': 'release train',
                                        'expected': ['f.md'],
                                        'got': ['b.md', 'a.md']}]}},
 'abstention_accuracy': {'rate': 1.0, 'ci': (0.2065, 1.0), 'n': 1},
 'false_abstain': {'rate': 0.0, 'ci': (0.0, 0.5615), 'n': 3}}

#: The same, for the default run (`"held"`, no reranker, anonymous table).
_EXPECTED_HELD: dict = {'corpus': {'files': 6,
            'chunks': 6,
            'sources_expected': 6,
            'sources_indexed': 6,
            'index_seconds': 0.0},
 'questions': {'total': 8,
               'answerable': 6,
               'unanswerable': 2,
               'held_out': 4,
               'score_retrieval_on': 'held',
               'retrieval_scored_on': 3,
               'false_abstain_scored_on': 3,
               'abstention_accuracy_scored_on': 1},
 'candidate_k': 20,
 'threshold': 0.288,
 'arms': {'bm25': {'hit_at_2': {'rate': 0.6667, 'ci': (0.2077, 0.9385), 'n': 3},
                   'mrr': 0.6667,
                   'latency_ms': {'p50': 10.0, 'p95': 30.0},
                   'misses': [{'id': 'q4',
                               'query': 'incident review',
                               'expected': ['f.md'],
                               'got': ['d.md', 'b.md']}]},
          'dense': {'hit_at_2': {'rate': 0.6667, 'ci': (0.2077, 0.9385), 'n': 3},
                    'mrr': 0.6667,
                    'latency_ms': {'p50': 30.0, 'p95': 30.0},
                    'misses': [{'id': 'q4',
                                'query': 'incident review',
                                'expected': ['f.md'],
                                'got': ['d.md', 'b.md']}]},
          'sparse': {'hit_at_2': {'rate': 0.6667, 'ci': (0.2077, 0.9385), 'n': 3},
                     'mrr': 0.6667,
                     'latency_ms': {'p50': 10.0, 'p95': 30.0},
                     'misses': [{'id': 'q4',
                                 'query': 'incident review',
                                 'expected': ['f.md'],
                                 'got': ['d.md', 'b.md']}]},
          'hybrid': {'hit_at_2': {'rate': 0.6667, 'ci': (0.2077, 0.9385), 'n': 3},
                     'mrr': 0.6667,
                     'latency_ms': {'p50': 30.0, 'p95': 30.0},
                     'misses': [{'id': 'q4',
                                 'query': 'incident review',
                                 'expected': ['f.md'],
                                 'got': ['d.md', 'b.md']}]}},
 'abstention_accuracy': {'rate': 1.0, 'ci': (0.2065, 1.0), 'n': 1},
 'false_abstain': {'rate': 0.0, 'ci': (0.0, 0.5615), 'n': 3}}
