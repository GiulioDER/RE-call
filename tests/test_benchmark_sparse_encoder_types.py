"""The benchmarks hand the retriever an encoder typed the way the retriever declares it.

``HybridRetriever`` takes ``sparse_encoder: SparseEncoderProtocol | None``, and mypy checks the
benchmarks. A benchmark function that types the encoder it forwards as ``object | None`` is a type
error at the call, so the typecheck gate fails for a change to the retriever alone.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, get_type_hints

import pytest

from benchmarks import enterprise_rag, enterprise_rag_corpus, enterprise_rag_retrieval, store_latency_share
from recall.retriever import HybridRetriever
from recall.sparse import SparseEncoderProtocol

ENCODER = SparseEncoderProtocol | None


@pytest.mark.parametrize(
    "function",
    [
        enterprise_rag._answers,
        enterprise_rag.retrieval_calibration,
        enterprise_rag_retrieval.retrieve_docs_with_diagnostics,
        enterprise_rag_retrieval.retrieve_docs,
        enterprise_rag_retrieval.expand_retrieval_hits,
        store_latency_share.measure,
    ],
    ids=lambda function: f"{function.__module__}.{function.__name__}",
)
def test_a_benchmark_forwards_the_encoder_type_the_retriever_declares(function: Callable[..., Any]) -> None:
    """red_proofs.toml#benchmark-sparse-encoder-typed-as-object"""
    assert get_type_hints(HybridRetriever.__init__)["sparse_encoder"] == ENCODER
    assert get_type_hints(function)["sparse_encoder"] == ENCODER


def test_the_benchmark_encoder_factory_returns_the_retriever_type() -> None:
    """red_proofs.toml#benchmark-sparse-encoder-factory-typed-as-object"""
    assert get_type_hints(enterprise_rag_corpus.build_sparse_encoder)["return"] == ENCODER
