"""`search_fused` pinned on literal values, for the paths `tests/test_search_fused.py` leaves open.

These tests characterise the method as it is: the refusal of a history with no usable text, the
refusal of a bare `bytes` history, and one whole result over a scripted store (the order the
reranker receives, the hits it returns, the rank cut, the rescore call and the stage order).
"""

from __future__ import annotations

from typing import Any

from recall.retriever import HybridRetriever
from tests.fakes import FakeEmbedder, FakeStore


class _ReversingReranker:
    """Records what it is given and returns it reversed, so the cut below k is visible."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[tuple[str, float]]]] = []

    def rerank(self, query, hits):
        self.calls.append((query, [(hit.chunk.id, hit.score) for hit in hits]))
        return list(reversed(hits))


def _retriever(store: FakeStore, reranker: _ReversingReranker) -> HybridRetriever:
    return HybridRetriever(store, FakeEmbedder(), reranker=reranker, sparse_backend="lexical")


def _refusal(retriever: HybridRetriever, history: Any) -> str | None:
    """The refusal's message, or None when `search_fused` returned a result instead.

    Caught here rather than with `pytest.raises` so that a refusal that no longer fires fails in
    the test's own assertion.
    """
    try:
        retriever.search_fused("q", history)
    except ValueError as exc:
        return str(exc)
    return None


def test_a_history_with_no_usable_text_is_refused() -> None:
    """A history of blank turns is non-empty but builds an empty query; it is refused.

    red_proofs.toml#retriever-fused-blank-history-accepted
    """
    store = FakeStore(dense=[("a", 0.9)], sparse=[("b", 0.4)])
    message = _refusal(_retriever(store, _ReversingReranker()), ["   ", "|user|:  "])
    assert message == (
        "history contained no usable text after stripping speaker tags and blank turns"
    )


def test_a_bare_bytes_history_is_refused_and_named() -> None:
    """`bytes` is refused alongside `str`, and the message names the type it got.

    red_proofs.toml#retriever-fused-bytes-history-accepted
    """
    store = FakeStore(dense=[("a", 0.9)], sparse=[("b", 0.4)])
    history: Any = b"turn"
    message = _refusal(_retriever(store, _ReversingReranker()), history)
    assert message == (
        "history must be a list or other sequence of turns, not a bare bytes; "
        "wrap a single turn as [history] to pass it"
    )


def test_one_fused_result_end_to_end() -> None:
    """The reranker's input order, the returned hits, the cut, the rescore and the stage order.

    red_proofs.toml#retriever-fused-outer-ranking-reversed
    """
    store = FakeStore(dense=[("a", 0.9), ("b", 0.8)], sparse=[("c", 0.4), ("a", 0.3)])
    reranker = _ReversingReranker()

    result = _retriever(store, reranker).search_fused("q", ["user: earlier", "  "], k=2)

    assert reranker.calls == [("q", [("a", 0.9), ("c", 0.4), ("b", 0.8)])]
    assert [(hit.chunk.id, hit.score) for hit in result.hits] == [("b", 0.77), ("c", 0.77)]
    assert [ids for ids, _vec in store.cosines_calls] == [("b", "c")]
    assert result.query == "q"
    assert result.gap_warning is False
    diagnostics = result.diagnostics
    assert diagnostics.rank_cut_ids == ("a",)
    assert diagnostics.candidate_pool_size == 3
    assert diagnostics.max_dense_score == 0.9
    assert diagnostics.reranking_ran is True
    assert diagnostics.embedding_profile == "FakeEmbedder"
    assert list(diagnostics.stage_ms) == [
        "query_embedding",
        "dense_retrieval",
        "sparse_retrieval",
        "learned_sparse_retrieval",
        "history_retrieval",
        "outer_fusion",
        "reranking",
        "rescore",
    ]
