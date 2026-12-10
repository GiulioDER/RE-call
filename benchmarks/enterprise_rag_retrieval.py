"""Document retrieval, query caching, and reasoning expansion for EnterpriseRAG."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, cast

from benchmarks.enterprise_rag_corpus import EnterpriseQuestion as EnterpriseQuestion
from recall.cache import EmbeddingCache, embed_query_with_cache
from recall.embeddings import Embedder
from recall.reasoning_expansion import (
    EXPANSION_PROMPT_DIGEST,
    MAX_EXPANSION_EVIDENCE_CHARS,
    MAX_EXPANSION_EVIDENCE_ITEMS,
    MAX_EXPANSION_QUERIES,
    ExpansionProposal,
    ExpansionReport,
    ExpansionRequest,
    OpenAIExpansionProvider,
)
from recall.retriever import HybridRetriever
from recall.sparse import SparseEncoderProtocol
from recall.store import PgVectorStore
from recall.types import RetrievalDiagnostics, ScoredChunk


def retrieve_docs_with_diagnostics(
    store: PgVectorStore,
    embedder: Embedder,
    question: str,
    *,
    k: int,
    candidate_k: int,
    sparse_backend: str,
    sparse_encoder: SparseEncoderProtocol | None,
    reranker: object | None,
    gap_threshold: float,
) -> tuple[list[str], list[ScoredChunk], bool, RetrievalDiagnostics]:
    retriever = HybridRetriever(
        store,
        embedder,
        candidate_k=candidate_k,
        # The benchmark accepts duck-typed rerankers, including test doubles.
        reranker=reranker,  # type: ignore[arg-type]  # HybridRetriever declares Reranker.
        gap_threshold=gap_threshold,
        sparse_backend=sparse_backend,
        sparse_encoder=sparse_encoder,
        retrieval_profile=f"enterprise-rag:{sparse_backend}",
    )
    result = retriever.search(question, k=k)
    ids: list[str] = []
    seen: set[str] = set()
    for hit in result.hits:
        doc_id = str(hit.chunk.metadata.get("doc_id") or hit.chunk.source).strip()
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            ids.append(doc_id)
    return ids, result.hits, result.gap_warning, result.diagnostics


def retrieve_docs(
    store: PgVectorStore,
    embedder: Embedder,
    question: str,
    *,
    k: int,
    candidate_k: int,
    sparse_backend: str,
    sparse_encoder: SparseEncoderProtocol | None,
    reranker: object | None,
    gap_threshold: float,
) -> tuple[list[str], list[ScoredChunk], bool]:
    ids, hits, gap_warning, _diagnostics = retrieve_docs_with_diagnostics(
        store,
        embedder,
        question,
        k=k,
        candidate_k=candidate_k,
        sparse_backend=sparse_backend,
        sparse_encoder=sparse_encoder,
        reranker=reranker,
        gap_threshold=gap_threshold,
    )
    return ids, hits, gap_warning


class QueryCachedEmbedder:
    """Preserve passage embedding behavior while caching repeated query vectors."""

    def __init__(self, inner: Embedder, cache: EmbeddingCache) -> None:
        self._inner = inner
        self._cache = cache

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def name(self) -> str:
        return self._inner.name

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return embed_query_with_cache(self._inner, text, self._cache)


def _merge_scored_hits(initial: Sequence[ScoredChunk], additions: Sequence[ScoredChunk]) -> list[ScoredChunk]:
    merged: dict[str, ScoredChunk] = {}
    for hit in (*initial, *additions):
        previous = merged.get(hit.chunk.id)
        if previous is None or hit.score > previous.score:
            merged[hit.chunk.id] = hit
    # Expansion is useful only if a strong newly found hit can displace a weak original hit
    # before the document-level k cutoff. Ties retain the first-pass ordering for stability.
    return sorted(merged.values(), key=lambda hit: hit.score, reverse=True)


def _expansion_evidence(hits: Sequence[ScoredChunk]) -> tuple[Mapping[str, object], ...]:
    evidence: list[Mapping[str, object]] = []
    used_chars = 0
    for hit in hits:
        if len(evidence) >= MAX_EXPANSION_EVIDENCE_ITEMS:
            break
        remaining = MAX_EXPANSION_EVIDENCE_CHARS - used_chars
        if remaining <= 0:
            break
        text = hit.chunk.text[:remaining]
        evidence.append(
            {"chunk_id": hit.chunk.id, "source": hit.chunk.source, "text": text}
        )
        used_chars += len(text)
    return tuple(evidence)


def _expansion_report_to_cache(
    report: ExpansionReport,
    *,
    context: Mapping[str, object],
    provider_metadata: Mapping[str, object],
) -> dict[str, object]:
    return {
        "context": dict(context),
        "provider_metadata": dict(provider_metadata),
        "proposals": [
            {
                "id": proposal.id,
                "mode": proposal.mode,
                "query": proposal.query,
                "rationale": proposal.rationale,
                "parent_chunk_ids": list(proposal.parent_chunk_ids),
            }
            for proposal in report.proposals
        ]
    }


def _expansion_report_from_cache(payload: Mapping[str, Any]) -> ExpansionReport:
    raw = payload.get("proposals", [])
    if not isinstance(raw, list):
        raise ValueError("reasoning cache proposals must be an array")
    if len(raw) > MAX_EXPANSION_QUERIES:
        raise ValueError("reasoning cache exceeds the expansion query limit")
    return ExpansionReport(
        proposals=tuple(
            ExpansionProposal(
                id=str(item["id"]),
                mode=cast(Any, item["mode"]),
                query=str(item["query"]),
                rationale=str(item.get("rationale", "")),
                parent_chunk_ids=tuple(str(value) for value in item.get("parent_chunk_ids", [])),
            )
            for item in raw
            if isinstance(item, Mapping)
        )
    )


def _expansion_cache_context(
    question: EnterpriseQuestion,
    store: PgVectorStore,
    *,
    k: int,
    candidate_k: int,
    sparse_backend: str,
    gap_threshold: float,
    arm: str,
    provider: OpenAIExpansionProvider,
) -> dict[str, object]:
    provider_identity = provider.provider_metadata().to_dict()
    return {
        "question_sha256": hashlib.sha256(question.question.encode("utf-8")).hexdigest(),
        "tenant": store.tenant,
        "table": store.table,
        "generation_id": store.generation_id,
        "k": k,
        "candidate_k": candidate_k,
        "sparse_backend": sparse_backend,
        "gap_threshold": gap_threshold,
        "arm": arm,
        "provider_id": provider_identity["provider_id"],
        "model_id": provider_identity["model_id"],
        "model_revision": provider_identity["model_revision"],
        "prompt_digest": EXPANSION_PROMPT_DIGEST,
    }


def _expansion_cache_matches(
    payload: Mapping[str, Any], context: Mapping[str, object]
) -> bool:
    cached_context = payload.get("context")
    return isinstance(cached_context, Mapping) and dict(cached_context) == dict(context)


def expand_retrieval_hits(
    question: EnterpriseQuestion,
    store: PgVectorStore,
    embedder: Embedder,
    *,
    initial_hits: Sequence[ScoredChunk],
    initial_gap_warning: bool,
    k: int,
    candidate_k: int,
    sparse_backend: str,
    sparse_encoder: SparseEncoderProtocol | None,
    reranker: object | None,
    gap_threshold: float,
    arm: str,
    provider: OpenAIExpansionProvider | None,
    expansion_cache: dict[str, Any] | None,
) -> tuple[list[str], list[ScoredChunk], dict[str, Any]]:
    """Run one of the preregistered retrieval expansion arms."""

    if arm == "none":
        return _doc_ids_from_hits(initial_hits, k=k), list(initial_hits), {
            "arm": arm,
            "passes": 1,
            "expanded": False,
        }

    hits = list(initial_hits)
    retrieval_runs: list[RetrievalDiagnostics] = []
    queries: list[str] = []
    fallback_reason: str | None = None
    model_metadata: dict[str, object] | None = None
    passes = 1
    depth_gap_warning: bool | None = None
    cache_context = (
        _expansion_cache_context(
            question,
            store,
            k=k,
            candidate_k=candidate_k,
            sparse_backend=sparse_backend,
            gap_threshold=gap_threshold,
            arm=arm,
            provider=provider,
        )
        if provider is not None
        else None
    )

    if arm in {"depth", "closed_loop"}:
        _, depth_hits, depth_gap_warning, depth_diagnostics = retrieve_docs_with_diagnostics(
            store,
            embedder,
            question.question,
            k=min(candidate_k, max(k + 1, k * 2)),
            candidate_k=candidate_k,
            sparse_backend=sparse_backend,
            sparse_encoder=sparse_encoder,
            reranker=reranker,
            gap_threshold=gap_threshold,
        )
        retrieval_runs.append(depth_diagnostics)
        hits = _merge_scored_hits(hits, depth_hits)
        passes = 2
        queries.append(question.question)

    if arm == "closed_loop" and not depth_gap_warning and depth_hits:
        return _doc_ids_from_hits(hits, k=k), hits, {
            "arm": arm,
            "passes": passes,
            "expanded": len(hits) > len(initial_hits),
            "queries": queries,
            "fallback_reason": None,
            "provider_skipped_reason": "depth_resolved",
            "_retrieval_runs": retrieval_runs,
            "model": None,
        }

    if arm in {"cheap", "closed_loop"}:
        if provider is None:
            fallback_reason = "cheap_expansion_provider_unavailable"
        else:
            expansion_request = ExpansionRequest(
                query=question.question,
                tenant_id="enterprise-rag",
                generation_id=None,
                evidence=_expansion_evidence(hits),
                gap_reason=(
                    "retrieval_gap"
                    if initial_gap_warning or not initial_hits
                    else "assess_evidence_completeness"
                ),
            )
            try:
                cached = expansion_cache.get(question.question_id) if expansion_cache else None
                if cache_context is not None and isinstance(cached, Mapping) and _expansion_cache_matches(
                    cached, cache_context
                ):
                    report = _expansion_report_from_cache(cached)
                else:
                    report = provider(expansion_request)
                    if expansion_cache is not None:
                        expansion_cache[question.question_id] = _expansion_report_to_cache(
                            report,
                            context=cache_context or {},
                            provider_metadata=provider.provider_metadata().to_dict(),
                        )
                if not isinstance(report, ExpansionReport):
                    raise TypeError("cheap provider returned an invalid report")
                proposals = sorted(
                    report.proposals,
                    key=lambda proposal: {"depth": 0, "rewrite": 1, "decompose": 2}[proposal.mode],
                )
                for proposal in proposals:
                    if proposal.mode == "depth" and arm == "closed_loop":
                        continue
                    _, proposal_hits, _, proposal_diagnostics = retrieve_docs_with_diagnostics(
                        store,
                        embedder,
                        proposal.query,
                        k=k,
                        candidate_k=candidate_k,
                        sparse_backend=sparse_backend,
                        sparse_encoder=sparse_encoder,
                        reranker=reranker,
                        gap_threshold=gap_threshold,
                    )
                    retrieval_runs.append(proposal_diagnostics)
                    hits = _merge_scored_hits(hits, proposal_hits)
                    queries.append(proposal.query)
                passes += int(bool(proposals))
                model_metadata = provider.provider_metadata().to_dict()
            except Exception as exc:
                fallback_reason = type(exc).__name__

    return _doc_ids_from_hits(hits, k=k), hits, {
        "arm": arm,
        "passes": passes,
        "expanded": len(hits) > len(initial_hits),
        "queries": queries,
        "fallback_reason": fallback_reason,
        "model": model_metadata,
        "_retrieval_runs": retrieval_runs,
    }


def _doc_ids_from_hits(hits: Sequence[ScoredChunk], *, k: int) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        doc_id = str(hit.chunk.metadata.get("doc_id") or hit.chunk.source).strip()
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            ids.append(doc_id)
        if len(ids) >= k:
            break
    return ids
