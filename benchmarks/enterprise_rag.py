"""Run RE-call on EnterpriseRAG-Bench and write the leaderboard answer JSONL.

EnterpriseRAG-Bench expects one JSON object per question:

    {"question_id": "qst_0001", "answer": "...", "document_ids": ["dsid_..."]}

This runner is deliberately lightweight. It reads local release files, indexes documents into
RE-call with the original EnterpriseRAG document id preserved in metadata, retrieves document ids
per question, then writes an answer file plus a run manifest. Generation is optional: the default
`extractive` mode spends no model calls and is useful for validating ingestion, retrieval, and file
format before paying for a full answer run.


Prior work: RE-call project memory and the existing release-file loaders in this module
and scripts/enterprise_rag_build_eval_cache.py were checked. This maintenance change
preserves the dataset schema and repairs object parsing; it adds no new experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast

from benchmarks.enterprise_rag_contract import (
    POPULATION,
    summarize,
    write_dense_floor_artifact,
)
from benchmarks.enterprise_rag_corpus import (
    DEFAULT_BATCH_CHUNKS as DEFAULT_BATCH_CHUNKS,
    DEFAULT_CHUNK_CHARS as DEFAULT_CHUNK_CHARS,
    DEFAULT_CHUNK_OVERLAP as DEFAULT_CHUNK_OVERLAP,
    DOC_ID_RE as DOC_ID_RE,
    RUNTIME_EXCLUDED_QUESTION_FIELDS as RUNTIME_EXCLUDED_QUESTION_FIELDS,
    EnterpriseDoc as EnterpriseDoc,
    EnterpriseQuestion as EnterpriseQuestion,
    _json_rows as _json_rows,
    _json_text_rows as _json_text_rows,
    load_documents as load_documents,
    _document_rows as _document_rows,
    _doc_from_text_file as _doc_from_text_file,
    _doc_from_row as _doc_from_row,
    load_questions as load_questions,
    _required_text as _required_text,
    _text as _text,
    doc_chunks as doc_chunks,
    index_documents as index_documents,
    backfill_sparse as backfill_sparse,
    build_sparse_encoder as build_sparse_encoder,
    build_reranker as build_reranker,
    _write_batch as _write_batch,
)
from benchmarks.enterprise_rag_answers import (
    extractive_answer as extractive_answer,
    generated_answer as generated_answer,
    category_answer_policy as category_answer_policy,
    answer_hits as answer_hits,
    write_answers as write_answers,
    read_answer_rows as read_answer_rows,
    write_answers_stream as write_answers_stream,
    public_answer_rows as public_answer_rows,
)
from benchmarks.enterprise_rag_reporting import (
    retrieval_capture_summary as retrieval_capture_summary,
    runtime_telemetry as runtime_telemetry,
    _combine_retrieval_diagnostics as _combine_retrieval_diagnostics,
    retrieval_summary as retrieval_summary,
    reasoning_summary as reasoning_summary,
    reasoning_promotion_gate as reasoning_promotion_gate,
    _optional_number as _optional_number,
    load_promotion_metrics as load_promotion_metrics,
)
from benchmarks.enterprise_rag_options import (
    DEFAULT_TABLE as DEFAULT_TABLE,
    DEFAULT_TENANT as DEFAULT_TENANT,
    DEFAULT_K as DEFAULT_K,
    DEFAULT_CANDIDATE_K as DEFAULT_CANDIDATE_K,
    DEFAULT_MAX_CHARS as DEFAULT_MAX_CHARS,
    DEFAULT_RERANK_DOCUMENT_CHARS as DEFAULT_RERANK_DOCUMENT_CHARS,
    DEFAULT_MODEL as DEFAULT_MODEL,
    DEFAULT_SPLADE_MODEL as DEFAULT_SPLADE_MODEL,
    DEFAULT_VOYAGE_RERANKER as DEFAULT_VOYAGE_RERANKER,
    TOP_CONFIG_K as TOP_CONFIG_K,
    TOP_CONFIG_CANDIDATE_K as TOP_CONFIG_CANDIDATE_K,
    TOP_CONFIG_BATCH_CHUNKS as TOP_CONFIG_BATCH_CHUNKS,
    TOP_CONFIG_MAX_CHARS as TOP_CONFIG_MAX_CHARS,
    TOP_CONFIG_CHUNK_CHARS as TOP_CONFIG_CHUNK_CHARS,
    TOP_CONFIG_CHUNK_OVERLAP as TOP_CONFIG_CHUNK_OVERLAP,
    TOP_CONFIG_EMBEDDER as TOP_CONFIG_EMBEDDER,
    TOP_CONFIG_SPARSE_BACKEND as TOP_CONFIG_SPARSE_BACKEND,
    TOP_CONFIG_RERANKER as TOP_CONFIG_RERANKER,
    ADAPTIVE_DEPTH_FEATURES as ADAPTIVE_DEPTH_FEATURES,
    build_parser as build_parser,
    apply_top_config as apply_top_config,
)
from benchmarks.enterprise_rag_sample import sampling_provenance, strata_of, stratify
from recall._env import load_dotenv
from recall.eval.provenance import model_stack
from recall.cache import EmbeddingCache, embed_query_with_cache
from recall.embeddings import Embedder, embed_query, embedding_profile_id, resolve_embedder
from recall.guards import DEFAULT_GAP_THRESHOLD
from recall.retriever import HybridRetriever
from recall.reasoning_expansion import (
    ExpansionProposal,
    ExpansionReport,
    ExpansionRequest,
    EXPANSION_PROMPT_DIGEST,
    MAX_EXPANSION_EVIDENCE_CHARS,
    MAX_EXPANSION_EVIDENCE_ITEMS,
    MAX_EXPANSION_QUERIES,
    OpenAIExpansionProvider,
    resolve_expansion_provider,
)
from recall.store import PgVectorStore
from recall.types import RetrievalDiagnostics, ScoredChunk

MAX_RETRIEVAL_CAPTURES = 10
DEFAULT_DSN = "postgresql://recall:recall@localhost:5432/recall"
def retrieve_docs_with_diagnostics(
    store: PgVectorStore,
    embedder: Embedder,
    question: str,
    *,
    k: int,
    candidate_k: int,
    sparse_backend: str,
    sparse_encoder: object | None,
    reranker: object | None,
    gap_threshold: float,
) -> tuple[list[str], list[ScoredChunk], bool, RetrievalDiagnostics]:
    retriever = HybridRetriever(
        store,
        embedder,
        candidate_k=candidate_k,
        reranker=reranker,  # type: ignore[arg-type]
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
    sparse_encoder: object | None,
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


def load_reasoning_cache(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("reasoning cache must be a JSON object")
    return payload


def write_reasoning_cache(path: Path | None, cache: Mapping[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")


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
    sparse_encoder: object | None,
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


def _answers(
    questions: Sequence[EnterpriseQuestion],
    store: PgVectorStore,
    embedder: Embedder,
    *,
    k: int,
    candidate_k: int,
    mode: str,
    model: str,
    api_key: str | None,
    max_chars: int,
    sparse_backend: str,
    sparse_encoder: object | None,
    reranker: object | None,
    gap_threshold: float,
    reasoning_arm: str,
    expansion_provider: OpenAIExpansionProvider | None,
    expansion_cache: dict[str, Any] | None,
    answer_policy: str = "baseline",
    retrieval_captures: int = 1,
    adaptive_depth_feature: str | None = None,
    adaptive_depth_threshold: float | None = None,
    adaptive_depth_k: int | None = None,
) -> Iterator[Mapping[str, Any]]:
    if retrieval_captures < 1 or retrieval_captures > MAX_RETRIEVAL_CAPTURES:
        raise ValueError(
            f"retrieval_captures must be between 1 and {MAX_RETRIEVAL_CAPTURES}"
        )
    for question in questions:
        retrieval_k = max(k, adaptive_depth_k or k)
        capture_rows: list[dict[str, Any]] = []
        first_answer: tuple[
            list[str], list[ScoredChunk], bool, dict[str, Any], list[str], int,
            RetrievalDiagnostics,
    ] | None = None
        for capture in range(retrieval_captures):
            capture_started = time.perf_counter()
            doc_ids, hits, gap_warning, retrieval_diagnostics = retrieve_docs_with_diagnostics(
                store,
                embedder,
                question.question,
                k=k,
                candidate_k=candidate_k,
                sparse_backend=sparse_backend,
                sparse_encoder=sparse_encoder,
                reranker=reranker,
                gap_threshold=gap_threshold,
            )
            retrieval_runs = [retrieval_diagnostics]
            document_k, confidence_value, depth_expanded = adaptive_depth_choice(
                hits,
                base_k=k,
                expanded_k=retrieval_k,
                feature=adaptive_depth_feature,
                threshold=adaptive_depth_threshold,
            )
            if depth_expanded:
                doc_ids, hits, gap_warning, expanded_diagnostics = retrieve_docs_with_diagnostics(
                    store,
                    embedder,
                    question.question,
                    k=retrieval_k,
                    candidate_k=candidate_k,
                    sparse_backend=sparse_backend,
                    sparse_encoder=sparse_encoder,
                    reranker=reranker,
                    gap_threshold=gap_threshold,
                )
                retrieval_runs.append(expanded_diagnostics)
            selected_document_ids = _doc_ids_from_hits(hits, k=document_k)
            reasoning_doc_ids, reasoning_hits, reasoning_diagnostics = expand_retrieval_hits(
                question,
                store,
                embedder,
                initial_hits=hits,
                initial_gap_warning=gap_warning,
                k=document_k,
                candidate_k=candidate_k,
                sparse_backend=sparse_backend,
                sparse_encoder=sparse_encoder,
                reranker=reranker,
                gap_threshold=gap_threshold,
                arm=reasoning_arm,
                provider=expansion_provider,
                expansion_cache=expansion_cache,
            )
            retrieval_runs.extend(reasoning_diagnostics.pop("_retrieval_runs", []))
            for diagnostics in retrieval_runs[1:]:
                retrieval_diagnostics = _combine_retrieval_diagnostics(
                    retrieval_diagnostics, diagnostics,
                )
            if first_answer is None:
                first_answer = (
                    reasoning_doc_ids,
                    reasoning_hits,
                    gap_warning,
                    reasoning_diagnostics,
                    selected_document_ids,
                    len(hits),
                    retrieval_diagnostics,
                )
            stage_ms = dict(retrieval_diagnostics.stage_ms)
            retrieval_passes = len(retrieval_runs)
            calls = {
                "embedding": retrieval_passes,
                "lexical": retrieval_passes * int(sparse_backend in ("lexical", "both")),
                "splade": retrieval_passes * int(sparse_backend in ("splade", "both")),
                "reranker": sum(int(run.reranking_ran) for run in retrieval_runs),
            }
            capture_rows.append(
                {
                    "capture": capture + 1,
                    "initial_document_ids": selected_document_ids,
                    "initial_hit_count": len(hits),
                    "document_ids": reasoning_doc_ids,
                    "adaptive_depth": {
                        "feature": adaptive_depth_feature,
                        "threshold": adaptive_depth_threshold,
                        "value": confidence_value,
                        "expanded": depth_expanded,
                        "selected_k": document_k,
                    },
                    "expanded": bool(reasoning_diagnostics.get("expanded")),
                    "latency_ms": round((time.perf_counter() - capture_started) * 1000.0, 3),
                    "stage_ms": stage_ms,
                    "calls": calls,
                }
            )
        assert first_answer is not None
        (
            reasoning_doc_ids,
            reasoning_hits,
            gap_warning,
            reasoning_diagnostics,
            initial_document_ids,
            initial_hit_count,
            retrieval_diagnostics,
        ) = first_answer
        capture_diagnostics = retrieval_capture_summary(capture_rows)
        if mode == "openrouter":
            if not api_key:
                raise RuntimeError("OPENROUTER_API_KEY is required for --answer-mode openrouter")
            answer_hits_for_model = answer_hits(
                reasoning_hits,
                reasoning_doc_ids,
                question_type=_question_type(question),
                answer_policy=answer_policy,
            )
            answer = generated_answer(
                question.question,
                answer_hits_for_model,
                model=model,
                api_key=api_key,
                max_chars=max_chars,
                question_type=_text(question.raw.get("question_type")),
                answer_policy=answer_policy,
            )
        else:
            answer = extractive_answer(question.question, reasoning_hits, max_chars=max_chars)
        yield {
            "question_id": question.question_id,
            "answer": answer,
            "document_ids": reasoning_doc_ids,
            "_diagnostics": {
                "gap_warning": gap_warning,
                "initial_document_ids": initial_document_ids,
                "initial_hit_count": initial_hit_count,
                "adaptive_depth": {
                    "feature": adaptive_depth_feature,
                    "threshold": adaptive_depth_threshold,
                    "k": adaptive_depth_k,
                },
                "reasoning": reasoning_diagnostics,
                "answer_policy": answer_policy,
                "answer_context_document_ids": [
                    str(hit.chunk.metadata.get("doc_id") or hit.chunk.source)
                    for hit in answer_hits_for_model
                ] if mode == "openrouter" else reasoning_doc_ids,
                "captures": capture_diagnostics,
                "retrieval_diagnostics": {
                    "embedding_profile": retrieval_diagnostics.embedding_profile,
                    "retrieval_profile": retrieval_diagnostics.retrieval_profile,
                    "index_generation": retrieval_diagnostics.index_generation,
                    "candidate_pool_size": retrieval_diagnostics.candidate_pool_size,
                    "reranking_ran": retrieval_diagnostics.reranking_ran,
                    "stage_ms": dict(retrieval_diagnostics.stage_ms),
                },
            },
        }


def _parse_int_list(value: str) -> list[int]:
    items = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not items:
        raise ValueError("expected at least one integer")
    if any(item < 1 for item in items):
        raise ValueError("k values must be >= 1")
    return sorted(set(items))


def _parse_float_list(value: str) -> list[float]:
    items = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not items:
        raise ValueError("expected at least one float")
    return sorted(set(items))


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


def adaptive_depth_choice(
    hits: Sequence[ScoredChunk],
    *,
    base_k: int,
    expanded_k: int,
    feature: str | None,
    threshold: float | None,
) -> tuple[int, float | None, bool]:
    """Choose a document depth from non-gold dense-score confidence."""

    if feature is None or threshold is None:
        return base_k, None, False
    if feature not in ADAPTIVE_DEPTH_FEATURES:
        raise ValueError(f"unknown adaptive depth feature: {feature}")
    scores = [float(hit.score) for hit in hits if isinstance(hit.score, (int, float))]
    if feature == "max_dense_score":
        value = max(scores) if scores else None
    else:
        value = float(hits[7].score) if len(hits) >= 8 else None
    expanded = expanded_k > base_k and value is not None and value < threshold
    return (expanded_k if expanded else base_k), value, expanded


def _expected_docs(question: EnterpriseQuestion) -> set[str]:
    expected_raw = question.raw.get("expected_doc_ids")
    if not isinstance(expected_raw, list):
        return set()
    return {str(value) for value in expected_raw if str(value).strip()}


def _question_type(question: EnterpriseQuestion) -> str:
    return _text(question.raw.get("question_type")).lower()


#: Probe depth for the corpus-wide dense top-1.
#:
#: ⚠️ NOT 1, and the reason is not politeness about recall. `PgVectorStore._query_dense` widens
#: `hnsw.ef_search` only when `k * multiplier` exceeds pgvector's default of 40, so a `k=1` probe
#: runs the graph walk at ef_search=40 while the retrieval leg it is compared against runs at
#: k=200 and therefore ef_search=800. `recall/store.py` records ef_search=40 at 0.385 recall
#: against 0.942 at 200. An approximate walk can only UNDER-report the top score, and under-
#: reporting moves questions below a floor they do not really fall below, which is the direction
#: that silently breaks a claim phrased as "at least". Measured at k=1 this repo has seen a top
#: cosine 0.047 below the true one, with no error and a plausible value.
CORPUS_TOP1_PROBE_K = 200


def best_dense_score(store: PgVectorStore, embedder: Embedder, question: str) -> float | None:
    """The corpus-wide best dense cosine for `question`, or None if the tenant returned nothing.

    `max` over the returned hits rather than `hits[0].score`: the ordering is the store's, and
    taking the maximum states the quantity being asked for instead of trusting a sort.
    """
    qvec = embed_query(embedder, question)
    hits = store.query_dense(qvec, k=CORPUS_TOP1_PROBE_K)
    return max((hit.score for hit in hits), default=None)


def retrieval_calibration(
    questions: Sequence[EnterpriseQuestion],
    store: PgVectorStore,
    embedder: Embedder,
    *,
    k_values: Sequence[int],
    threshold_values: Sequence[float],
    candidate_k: int,
    sparse_backend: str,
    sparse_encoder: object | None,
    reranker: object | None,
) -> dict[str, Any]:
    max_k = max(k_values)
    rows: list[dict[str, Any]] = []
    for question in questions:
        _, hits, _ = retrieve_docs(
            store,
            embedder,
            question.question,
            k=max_k,
            candidate_k=candidate_k,
            sparse_backend=sparse_backend,
            sparse_encoder=sparse_encoder,
            reranker=reranker,
            gap_threshold=DEFAULT_GAP_THRESHOLD,
        )
        # 🔑 The quantity the trust floor actually decides on. The floor is applied per RETURNED
        # hit, so a question loses all of its evidence exactly when every returned hit is below
        # it, i.e. when this maximum is. It is an equality, not a bound, and it costs nothing:
        # these hits are already in hand.
        max_returned = max((hit.score for hit in hits), default=None)
        best = best_dense_score(store, embedder, question.question)
        if best is None:
            # ⚠️ This is NOT evidence that the tenant is empty, and an earlier version of this
            # message said it was. `query_dense` filters on tenant as a POST-filter over an HNSW
            # index built across the whole table, so on a multi-tenant table the walk can return
            # only other tenants' rows for one query and not another: emptiness is per-QUERY.
            # This repo has measured 10 of 26 queries coming back empty on one tenant while the
            # rest returned hits. Raising early is still right, because every later number would
            # be meaningless, but the operator must be sent to the right knob.
            raise RuntimeError(
                f"no dense hit for {question.question_id!r} at k={CORPUS_TOP1_PROBE_K} in tenant "
                f"{store.tenant!r}. The tenant filter is applied AFTER the HNSW walk, so this can "
                f"be a per-query miss on a multi-tenant table rather than an empty tenant. Check "
                f"hnsw.ef_search and the tenant's share of {store.table!r} before concluding the "
                f"index is absent."
            )
        if max_returned is not None and max_returned > best:
            # The corpus top-1 must dominate every returned hit, since the returned hits are drawn
            # from the same table. A violation means the two are not on one basis: a different
            # query vector (this benchmark embeds twice unless a query cache is wired, and Voyage
            # query embeddings are not deterministic), or a probe still too narrow to find the
            # true nearest neighbour. Either way no number below can be interpreted.
            raise RuntimeError(
                f"{question.question_id!r}: a returned hit scores {max_returned!r}, above the "
                f"corpus top-1 probe {best!r}. These cannot both be dense cosines of one query "
                f"against one table. Wire --embedding-cache so both sides share a query vector, "
                f"and check CORPUS_TOP1_PROBE_K is wide enough for this index."
            )
        rows.append(
            {
                "question_id": question.question_id,
                "question_type": _question_type(question),
                "expected_docs": sorted(_expected_docs(question)),
                # The corpus-wide top-1. Kept because it is what the previous artifact measured,
                # so the two instruments can be compared rather than argued about.
                "best_dense_score": best,
                # What the floor is actually applied to. This is the one the summary reads.
                "max_returned_dense_score": max_returned,
                "doc_ids_by_k": {str(k): _doc_ids_from_hits(hits, k=k) for k in k_values},
            }
        )

    k_metrics: dict[str, Any] = {}
    for k in k_values:
        scored = 0
        total_expected = 0
        total_hit = 0
        exact = 0
        extra = 0
        no_doc_questions = 0
        no_doc_returned_docs = 0
        for row in rows:
            expected = set(row["expected_docs"])
            predicted = set(row["doc_ids_by_k"][str(k)])
            if expected:
                scored += 1
                total_expected += len(expected)
                hit_count = len(expected & predicted)
                total_hit += hit_count
                exact += int(hit_count == len(expected))
                extra += len(predicted - expected)
            elif row["question_type"] == "info_not_found":
                no_doc_questions += 1
                no_doc_returned_docs += len(predicted)
        k_metrics[str(k)] = {
            "questions_with_expected_docs": scored,
            "document_recall": (total_hit / total_expected) if total_expected else None,
            "exact_doc_set_coverage": (exact / scored) if scored else None,
            "invalid_extra_doc_upper_bound": extra,
            "mean_extra_docs_per_scored_question": (extra / scored) if scored else None,
            "info_not_found_questions": no_doc_questions,
            "mean_docs_returned_for_info_not_found": (
                no_doc_returned_docs / no_doc_questions if no_doc_questions else None
            ),
        }

    threshold_metrics: dict[str, Any] = {}
    answerable = [row for row in rows if row["expected_docs"]]
    unanswerable = [row for row in rows if row["question_type"] == "info_not_found"]
    for threshold in threshold_values:
        answerable_gaps = [
            row for row in answerable if row["best_dense_score"] is None or row["best_dense_score"] < threshold
        ]
        unanswerable_confident = [
            row
            for row in unanswerable
            if row["best_dense_score"] is not None and row["best_dense_score"] >= threshold
        ]
        threshold_metrics[str(threshold)] = {
            "answerable_questions": len(answerable),
            "false_gap_rate_on_answerable": (
                len(answerable_gaps) / len(answerable) if answerable else None
            ),
            "info_not_found_questions": len(unanswerable),
            "false_confident_rate_on_info_not_found": (
                len(unanswerable_confident) / len(unanswerable) if unanswerable else None
            ),
        }

    return {
        "k_values": list(k_values),
        "threshold_values": list(threshold_values),
        "candidate_k": candidate_k,
        "sparse_backend": sparse_backend,
        "reranker": type(reranker).__name__ if reranker is not None else None,
        "k_metrics": k_metrics,
        "threshold_metrics": threshold_metrics,
        # Derived here rather than by hand later. A summary written beside the rows by a human is
        # the same fact twice, and the first one that was drifted silently: every median was
        # `median_high`. `summarize` is the single definition and the write below refuses a
        # mismatch, so this cannot be stale relative to `rows`.
        # ⚠️ The scored quantity is arm-dependent, unlike the corpus top-1 it replaced. It is the
        # max dense cosine over the RETURNED hits, so which hits come back decides it: a reranker
        # reorders without rescoring and can push the highest-cosine chunk out of the returned k,
        # which can only move a question BELOW the floor. A wider k can only move it above. So the
        # arm and the k travel with the number rather than living in a paragraph someone may not
        # read, and a reader comparing two runs can see immediately whether they are comparable.
        "dense_floor_summary": {
            **summarize(rows),
            "scored_over_top_k": max_k,
            "scored_arm": {
                "sparse_backend": sparse_backend,
                "reranker": type(reranker).__name__ if reranker is not None else None,
            },
        },
        "rows": rows,
    }


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _dsn(args: argparse.Namespace) -> str:
    dsn = (
        args.dsn
        or os.environ.get("RECALL_DSN")
        or os.environ.get("RECALL_SERVING_DSN")
        or DEFAULT_DSN
    )
    return str(dsn)


def main(argv: Iterable[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    apply_top_config(args)
    if args.retrieval_captures < 1 or args.retrieval_captures > MAX_RETRIEVAL_CAPTURES:
        raise ValueError(
            f"--retrieval-captures must be between 1 and {MAX_RETRIEVAL_CAPTURES}"
        )
    started = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()
    embedder = resolve_embedder(args.embedder)
    embedding_cache = EmbeddingCache(args.embedding_cache) if args.embedding_cache else None
    retrieval_embedder: Embedder = (
        QueryCachedEmbedder(embedder, embedding_cache) if embedding_cache is not None else embedder
    )
    if not 0.0 <= args.reranker_rank_weight <= 1.0:
        raise ValueError("--reranker-rank-weight must be between 0 and 1")
    if (args.adaptive_depth_feature is None) != (args.adaptive_depth_threshold is None):
        raise ValueError(
            "--adaptive-depth-feature and --adaptive-depth-threshold must be provided together"
        )
    if args.adaptive_depth_threshold is not None and not 0.0 <= args.adaptive_depth_threshold <= 1.0:
        raise ValueError("--adaptive-depth-threshold must be between 0 and 1")
    if args.adaptive_depth_feature is not None and args.adaptive_depth_k < args.k:
        raise ValueError("--adaptive-depth-k must be at least --k")
    reranker = build_reranker(
        args.reranker,
        max_document_chars=args.rerank_document_chars,
        rank_weight=args.reranker_rank_weight,
    )
    expansion_provider = (
        resolve_expansion_provider()
        if args.reasoning_arm in ("cheap", "closed_loop")
        else None
    )
    expansion_cache = load_reasoning_cache(args.reasoning_cache)
    if args.retrieval_captures > 1 and args.reasoning_arm in ("cheap", "closed_loop"):
        expansion_cache = expansion_cache or {}
    promotion_metrics = load_promotion_metrics(args.promotion_metrics)
    sparse_encoder: object | None = None
    question_types = (
        {item.strip().lower() for item in args.question_types.split(",") if item.strip()}
        if args.question_types
        else None
    )
    question_ids = (
        {
            line.strip()
            for line in args.question_ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        if args.question_ids_file
        else None
    )
    questions = load_questions(
        args.questions,
        limit=args.limit_questions,
        question_types=question_types,
        question_ids=question_ids,
    )
    all_questions = list(questions)
    existing_answer_rows: list[dict[str, Any]] = []
    if args.resume:
        existing_answer_rows = read_answer_rows(args.out)
        existing_question_ids = {
            str(row.get("question_id")) for row in existing_answer_rows if row.get("question_id")
        }
        questions = [question for question in questions if question.question_id not in existing_question_ids]
        print(
            f"resume loaded existing_rows={len(existing_answer_rows)} "
            f"remaining_questions={len(questions)}",
            flush=True,
        )
    dsn = _dsn(args)
    stats = {"documents": 0, "chunks": 0}
    sparse_stats: dict[str, Any] | None = None
    retrieval_metrics: dict[str, Any] | None = None
    reasoning_metrics: dict[str, Any] | None = None
    calibration: dict[str, Any] | None = None
    new_answer_rows: list[Mapping[str, Any]] = []
    with PgVectorStore(
        dsn,
        dim=embedder.dim,
        table=args.table,
        tenant=args.tenant,
        pool_size=args.pool_size,
    ) as store:
        store.ensure_schema()
        if not args.skip_index:
            docs = load_documents(args.documents, limit=args.limit_docs)
            stats = index_documents(
                store,
                embedder,
                docs,
                batch_chunks=args.batch_chunks,
                chunk_chars=args.chunk_chars,
                chunk_overlap=args.chunk_overlap,
                reset=args.reset_index,
                skip_indexed_sources=args.skip_indexed_sources,
            )
        if args.backfill_splade:
            sparse_stats = backfill_sparse(
                store,
                model=args.splade_model,
                accept_noncommercial_license=args.accept_noncommercial_splade_license,
                batch_size=args.splade_batch_size,
                device=args.sparse_device,
            )
        if args.index_only:
            written = 0
        elif args.calibrate_retrieval_out:
            sparse_encoder = build_sparse_encoder(
                args.sparse_backend,
                model=args.splade_model,
                accept_noncommercial_license=args.accept_noncommercial_splade_license,
                device=args.sparse_device,
            )
            # ⚠️ Both sides of the corpus-top-1 invariant must come from ONE query vector.
            # Without a query cache this benchmark embeds each question twice, and this project
            # has measured 42.5% of repeat Voyage query embeddings as different, so the two
            # sides would be cosines of two slightly different queries and the invariant would
            # fail for a reason that has nothing to do with the index.
            # Checked BEFORE the run, not after it. This file's own comment says "Fail on
            # question 1, not after the bill", and the first version of this check sat below
            # `retrieval_calibration`, so a forgotten flag cost a full 100-question run.
            if not args.calibrate_note or not args.calibrate_backs:
                raise SystemExit(
                    "--calibrate-retrieval-out needs --calibrate-note and at least one "
                    "--calibrate-backs: the repository refuses a committed artifact that explains "
                    "neither what it measured nor what cites it."
                )
            if not isinstance(retrieval_embedder, QueryCachedEmbedder):
                raise SystemExit(
                    "--calibrate-retrieval-out needs --embedding-cache: the corpus probe and the "
                    "retrieval leg embed the same question separately, and this embedder is not "
                    "deterministic, so without a shared vector the two are not comparable."
                )
            # ⛔ The population weights are hard-coded, so a questions file whose per-type counts
            # differ from the benchmark this module was written against produces a silently wrong
            # estimate. Checked before a single embedding is spent, which is the only reason
            # `strata_of` exists.
            observed = strata_of(questions, type_of=_question_type)
            if observed != POPULATION:
                raise SystemExit(
                    f"the questions file's strata {sorted(observed.items())} do not match the "
                    f"population weights {sorted(POPULATION.items())} that summarize() applies. "
                    f"Every population figure from this run would be a rate over the wrong base."
                )
            calibrate_questions = questions
            sampling: dict[str, Any] | None = None
            if args.calibrate_sample_per_stratum:
                calibrate_questions = stratify(
                    questions,
                    per_stratum=args.calibrate_sample_per_stratum,
                    seed=args.calibrate_sample_seed,
                    type_of=_question_type,
                    expect=POPULATION,
                )
                sampling = sampling_provenance(
                    questions,
                    calibrate_questions,
                    per_stratum=args.calibrate_sample_per_stratum,
                    seed=args.calibrate_sample_seed,
                )
            # Gold labels belong to this evaluation branch, never the generation objects.
            gold_rows = {
                _required_text(row, "question_id", "id"): row for row in _json_rows(args.questions)
            }
            calibrate_questions = [
                EnterpriseQuestion(q.question_id, q.question, gold_rows[q.question_id])
                for q in calibrate_questions
            ]
            calibration = retrieval_calibration(
                calibrate_questions,
                store,
                retrieval_embedder,
                k_values=_parse_int_list(args.calibrate_k_values),
                threshold_values=_parse_float_list(args.calibrate_thresholds),
                candidate_k=args.candidate_k,
                sparse_backend=args.sparse_backend,
                sparse_encoder=sparse_encoder,
                reranker=reranker,
            )
            # Emitted by the RUNNER, not assembled by hand afterwards. The previous artifact's
            # block credited a revision predating the module that supposedly wrote it, and a
            # re-run produced a file with no block at all.
            calibration["_provenance"] = {
                "generation": args.calibrate_generation,
                "status": "current",
                "superseded_by": None,
                "note": args.calibrate_note,
                "backs": list(args.calibrate_backs or []),
                "generated_at": datetime.now(UTC).isoformat(),
                "recall_revision": git_revision(Path(__file__).resolve().parents[1]),
                "recall_version": package_version("recall-rag"),
                "embedder": args.embedder,
                "embedding_profile": embedding_profile_id(embedder),
                "index": {"table": args.table, "tenant": args.tenant},
                # ⛔ NAME and digest, never the absolute path. This artifact is committed to a
                # public repository, and an absolute path names a user and a directory layout on
                # an internal host, which this project treats as disclosure in its own right. No
                # committed artifact here carried a /home/ path before, and the digest is the half
                # that makes provenance verifiable anyway.
                "questions": {
                    "name": args.questions.name,
                    "sha256": sha256_file(args.questions),
                },
                "sampling": sampling,
                # Every number here passes through an embedder, so the versions that produced
                # it are part of the result. The repo's artifact suite refuses a file without it.
                "stack": model_stack(),
                "corpus_top1_probe_k": CORPUS_TOP1_PROBE_K,
                "candidate_k": args.candidate_k,
                "sparse_backend": args.sparse_backend,
                "reranker": args.reranker,
            }
            # Validate, then write: a payload whose summary disagrees with its rows leaves no
            # file behind. `write_text` here was the hole that let a hand-written summary drift.
            write_dense_floor_artifact(args.calibrate_retrieval_out, calibration)
            written = 0
        else:
            sparse_encoder = build_sparse_encoder(
                args.sparse_backend,
                model=args.splade_model,
                accept_noncommercial_license=args.accept_noncommercial_splade_license,
                device=args.sparse_device,
            )
            written, new_answer_rows = write_answers_stream(
                args.out,
                _answers(
                    questions,
                    store,
                    retrieval_embedder,
                    k=args.k,
                    candidate_k=args.candidate_k,
                    mode=args.answer_mode,
                    model=args.model,
                    api_key=os.environ.get("OPENROUTER_API_KEY"),
                    max_chars=args.max_context_chars,
                    sparse_backend=args.sparse_backend,
                    sparse_encoder=sparse_encoder,
                    reranker=reranker,
                    gap_threshold=args.gap_threshold,
                    reasoning_arm=args.reasoning_arm,
                    expansion_provider=expansion_provider,
                    expansion_cache=expansion_cache,
                    answer_policy=args.answer_policy,
                    retrieval_captures=args.retrieval_captures,
                    adaptive_depth_feature=args.adaptive_depth_feature,
                    adaptive_depth_threshold=args.adaptive_depth_threshold,
                    adaptive_depth_k=(
                        args.adaptive_depth_k if args.adaptive_depth_feature is not None else None
                    ),
                ),
                overwrite=args.overwrite,
                resume=args.resume,
            )
            answer_rows = [*existing_answer_rows, *new_answer_rows]
            # Gold document ids are intentionally excluded from the runtime object. Retrieval
            # quality is scored only after this answer file exists, by the posthoc evaluator.
            retrieval_metrics = None
            reasoning_metrics = reasoning_summary(answer_rows)
            write_reasoning_cache(args.reasoning_cache, expansion_cache)
    if embedding_cache is not None:
        embedding_cache.close()
    manifest = {
        "benchmark": "EnterpriseRAG-Bench",
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "recall_revision": git_revision(Path(__file__).resolve().parents[1]),
        "recall_version": package_version("recall-rag"),
        "questions": {
            "path": str(args.questions),
            "sha256": sha256_file(args.questions),
            "selected_count": len(all_questions),
            "question_types": sorted(question_types) if question_types else None,
            "question_ids_file": (
                str(args.question_ids_file) if args.question_ids_file else None
            ),
            "question_ids_file_sha256": (
                sha256_file(args.question_ids_file) if args.question_ids_file else None
            ),
        },
        "documents": [{"path": str(path), "sha256": sha256_file(path)} for path in args.documents],
        "index": {
            "table": args.table,
            "tenant": args.tenant,
            "pool_size": args.pool_size,
            "reset": args.reset_index,
            "skipped": args.skip_index,
            **stats,
        },
        "retrieval": {
            "embedder": args.embedder,
            "embedding_profile": embedding_profile_id(embedder),
            "embedding_cache": str(args.embedding_cache) if args.embedding_cache else None,
            "k": args.k,
            "candidate_k": args.candidate_k,
            "gap_threshold": args.gap_threshold,
            "sparse_backend": args.sparse_backend,
            "splade_model": args.splade_model if args.sparse_backend in ("splade", "both") else None,
            "splade_backfill": sparse_stats,
            "reranker": args.reranker,
            "reranker_rank_weight": args.reranker_rank_weight,
            "adaptive_depth_feature": args.adaptive_depth_feature,
            "adaptive_depth_threshold": args.adaptive_depth_threshold,
            "adaptive_depth_k": (
                args.adaptive_depth_k if args.adaptive_depth_feature is not None else None
            ),
            "retrieval_captures": args.retrieval_captures,
            "gold_fields_used_at_runtime": False,
            "posthoc_metrics": "scripts/enterprise_rag_posthoc_metrics.py",
        },
        "answering": {
            "mode": args.answer_mode,
            "model": args.model if args.answer_mode == "openrouter" else None,
            "max_context_chars": args.max_context_chars,
            "answer_policy": args.answer_policy,
        },
        "reasoning": {
            "arm": args.reasoning_arm,
            "provider": (
                expansion_provider.provider_metadata().to_dict()
                if expansion_provider is not None
                else None
            ),
            "summary": reasoning_metrics,
            "cache": str(args.reasoning_cache) if args.reasoning_cache else None,
            "promotion": reasoning_promotion_gate(promotion_metrics),
        },
        "outputs": {
            "answers": str(args.out),
            "rows": len(existing_answer_rows) + written,
            "new_rows": written,
            "resumed_rows": len(existing_answer_rows),
        },
        "retrieval_metrics": retrieval_metrics,
        "runtime_telemetry": runtime_telemetry(
            [*existing_answer_rows, *new_answer_rows], answer_mode=args.answer_mode
        ),
        "calibration": {"path": str(args.calibrate_retrieval_out)} if calibration else None,
    }
    manifest_path = args.out.with_suffix(args.out.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {written} answer row(s) to {args.out}")
    if args.calibrate_retrieval_out:
        print(f"wrote retrieval calibration to {args.calibrate_retrieval_out}")
    print(f"wrote manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
