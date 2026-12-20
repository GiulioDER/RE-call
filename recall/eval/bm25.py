"""Okapi BM25 over the indexed chunks — the anchor every retrieval number needs.

A hit@5 of 0.705 means nothing on its own. It is only a result relative to what a *boring*
baseline scores on the same corpus, the same chunks and the same questions, and BM25 is the
baseline the IR literature has used for thirty years. Without it, "hybrid dense+sparse reaches
0.705" is unfalsifiable: the reader cannot tell whether the embedding stack earned that number
or whether keyword matching would have got there alone.

**Dependency-free on purpose.** `rank_bm25` would be one line, but the baseline that anchors
every published number in this repo should not be a package that can silently change its
scoring between releases. The formula is 40 lines and is written out below.

Scoring, the Lucene/Robertson variant (S. Robertson and H. Zaragoza, "The Probabilistic
Relevance Framework: BM25 and Beyond", Foundations and Trends in Information Retrieval, 2009)::

    score(D, Q) = Σ  IDF(q) · f(q,D) · (k1 + 1) / (f(q,D) + k1 · (1 − b + b · |D| / avgdl))
                 q∈Q

    IDF(q) = ln(1 + (N − n(q) + 0.5) / (n(q) + 0.5))

`k1=1.5`, `b=0.75` are the standard defaults, and are deliberately NOT tuned here: a baseline
tuned on the same questions it is scored against stops being a baseline and becomes a second
system with an unfair advantage. The `+1` inside the IDF log is what keeps a term appearing in
more than half the corpus at a small positive weight rather than a negative one.

**Two asymmetries against this baseline, stated because they cut in opposite directions.**

- Tokenisation here is lowercase-and-split-on-non-alphanumeric with **no stemming**, while the
  Postgres sparse leg (`store.query_sparse`) runs a full `english` text-search configuration
  with stemming and stopword removal. So the two lexical arms are *not* the same algorithm with
  a different score, and BM25 is handicapped on morphology ("indexes" vs "indexing").
- BM25 sees the whole corpus for every query, while the fused arms rerank a `candidate_k`-sized
  pool. That favours BM25.

Reporting both lexical arms is how those cancel out into something readable: if BM25 and the
Postgres leg land close, neither asymmetry mattered much on this corpus.
"""
from __future__ import annotations

from datetime import timedelta

from recall.bm25 import B, K1, BM25Index
from recall.bm25 import tokenize as tokenize
from recall.store import PgVectorStore
from recall.types import Chunk, RetrievalResult, ScoredChunk, StalenessReport

class BM25Retriever:
    """Lexical-only retrieval over an in-memory index of the store's chunks.

    Exposes the same `search(query, k)` signature as `HybridRetriever` so the evaluation
    harness can score it as one more arm with nothing special-cased.

    Built from `store.iter_chunks()`, i.e. the SAME chunks the dense and sparse legs search —
    identical text, identical chunk boundaries. A baseline that chunked differently would be
    measuring the chunker as well as the ranker.
    """

    def __init__(self, store: PgVectorStore, k1: float = K1, b: float = B) -> None:
        self._chunks: list[Chunk] = list(store.iter_chunks())
        # One formula and one ranking, two callers: the index is keyed by chunk id, so `search`
        # breaks a tie by id as `BM25Index.rank` does, whatever order the store yielded the rows.
        self._by_id: dict[str, Chunk] = {chunk.id: chunk for chunk in self._chunks}
        if len(self._by_id) != len(self._chunks):
            raise ValueError("chunk ids must be unique: the BM25 ranking breaks ties by id")
        self._index = BM25Index(((chunk.id, chunk.text) for chunk in self._chunks), k1=k1, b=b)

    def __len__(self) -> int:
        return len(self._chunks)

    def score(self, query: str) -> list[float]:
        """Per-chunk BM25 score for `query`, in corpus order."""
        return self._index.score(query)

    def search(self, query: str, k: int = 5, source: str | None = None) -> RetrievalResult:
        """Top-`k` chunks by BM25, in `BM25Index.rank` order: ties by chunk id ascending.

        `source` filters after scoring — this is a benchmark baseline, not a serving path, so
        it optimises for being obviously correct rather than for latency.

        The returned `RetrievalResult` carries `gap_warning=False` and a non-stale report.
        Both fields are **meaningless for this arm** and are present only because the harness
        takes one result type: gap detection is defined on dense cosine, which a lexical
        ranker does not produce, and there is no "I don't know" story here at all. That is
        precisely the difference this baseline exists to make visible — BM25 always returns
        its top k, however irrelevant.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        ranked = [(self._by_id[doc_id], s) for doc_id, s in self._index.rank(query)]
        if source is not None:
            ranked = [(c, s) for c, s in ranked if c.source == source]
        ranked = ranked[:k]
        return RetrievalResult(
            query=query,
            # `score` here is a BM25 score, NOT a cosine. It is unbounded above and not
            # comparable across queries, so it must never be fed to a calibrated threshold.
            hits=[ScoredChunk(chunk=c, score=s) for c, s in ranked],
            gap_warning=False,
            staleness=StalenessReport(
                stale=False, newest_indexed_at=None, age=None, max_age=timedelta(days=2)
            ),
        )
