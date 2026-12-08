"""Define the EnterpriseRAG command line and its run presets."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from recall.guards import DEFAULT_GAP_THRESHOLD
from recall.retriever import SPARSE_BACKENDS
from benchmarks.enterprise_rag_corpus import DEFAULT_BATCH_CHUNKS, DEFAULT_CHUNK_CHARS, DEFAULT_CHUNK_OVERLAP


DEFAULT_TABLE = "bench_enterprise_rag_chunks"

DEFAULT_TENANT = "enterprise-rag"

DEFAULT_K = 8

DEFAULT_CANDIDATE_K = 80

DEFAULT_MAX_CHARS = 3500

DEFAULT_RERANK_DOCUMENT_CHARS = 4_000

DEFAULT_MODEL = "openai/gpt-4o"

DEFAULT_SPLADE_MODEL = "prithivida/Splade_PP_en_v1"

DEFAULT_VOYAGE_RERANKER = "rerank-2.5"

TOP_CONFIG_K = 8

TOP_CONFIG_CANDIDATE_K = 200

TOP_CONFIG_BATCH_CHUNKS = 32

TOP_CONFIG_MAX_CHARS = 12_000

TOP_CONFIG_CHUNK_CHARS = 12_000

TOP_CONFIG_CHUNK_OVERLAP = 200

TOP_CONFIG_EMBEDDER = "voyage:voyage-4-large"

TOP_CONFIG_SPARSE_BACKEND = "both"

TOP_CONFIG_RERANKER = f"voyage:{DEFAULT_VOYAGE_RERANKER}"

ADAPTIVE_DEPTH_FEATURES = frozenset({"max_dense_score", "eighth_hit_dense_score"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.enterprise_rag")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--documents", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dsn")
    parser.add_argument("--pool-size", type=int)
    parser.add_argument("--table", default=DEFAULT_TABLE)
    parser.add_argument("--tenant", default=DEFAULT_TENANT)
    parser.add_argument("--embedder", default="fastembed")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--gap-threshold", type=float, default=DEFAULT_GAP_THRESHOLD)
    parser.add_argument("--batch-chunks", type=int, default=DEFAULT_BATCH_CHUNKS)
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=DEFAULT_CHUNK_CHARS,
        help=(
            "target characters per indexed chunk. EnterpriseRAG scores document ids, so the "
            "launch preset uses near-document chunks to avoid turning a 512k document corpus "
            "into millions of tiny vectors."
        ),
    )
    parser.add_argument(
        "--reasoning-cache",
        type=Path,
        help="JSON cache for cheap model expansion proposals, enabling replay without model calls",
    )
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        help="SQLite cache for query embeddings, enabling repeated retrieval captures without re-embedding",
    )
    parser.add_argument(
        "--promotion-metrics",
        type=Path,
        help="JSON metrics from the independent judge used to evaluate cheap model promotion",
    )
    parser.add_argument(
        "--retrieval-captures",
        type=int,
        default=1,
        help="repeat each retrieval capture to quantify embedding and ranking variance",
    )
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--sparse-backend", choices=sorted(SPARSE_BACKENDS), default="lexical")
    parser.add_argument("--splade-model", default=DEFAULT_SPLADE_MODEL)
    parser.add_argument("--splade-batch-size", type=int, default=32)
    parser.add_argument("--sparse-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backfill-splade", action="store_true")
    parser.add_argument("--accept-noncommercial-splade-license", action="store_true")
    parser.add_argument("--reranker", default="none")
    parser.add_argument(
        "--rerank-document-chars",
        type=int,
        default=DEFAULT_RERANK_DOCUMENT_CHARS,
        help="maximum characters per candidate document sent to the reranker",
    )
    parser.add_argument(
        "--reranker-rank-weight",
        type=float,
        default=1.0,
        help="Voyage rank contribution; 1.0 preserves pure reranking, lower values blend hybrid rank",
    )
    parser.add_argument(
        "--adaptive-depth-feature",
        choices=sorted(ADAPTIVE_DEPTH_FEATURES),
        help="non-gold confidence feature used to widen the submitted document depth",
    )
    parser.add_argument(
        "--adaptive-depth-threshold",
        type=float,
        help="expand to --adaptive-depth-k when the selected feature is below this value",
    )
    parser.add_argument(
        "--adaptive-depth-k",
        type=int,
        default=12,
        help="expanded document depth for the selective-depth arm",
    )
    parser.add_argument("--limit-docs", type=int)
    parser.add_argument("--limit-questions", type=int)
    parser.add_argument(
        "--question-types",
        help="comma-separated official question_type values to run, preserving release order",
    )
    parser.add_argument(
        "--question-ids-file",
        type=Path,
        help="newline-delimited question ids to run, preserving the file order from the release",
    )
    parser.add_argument("--reset-index", action="store_true")
    parser.add_argument(
        "--skip-indexed-sources",
        action="store_true",
        help="resume indexing by skipping documents whose source ids already exist in the table",
    )
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--answer-mode", choices=("extractive", "openrouter"), default="extractive")
    parser.add_argument(
        "--answer-policy",
        choices=("baseline", "category_aware"),
        default="baseline",
        help="answer-side evidence policy; category_aware is an opt-in experiment",
    )
    parser.add_argument(
        "--reasoning-arm",
        choices=("none", "depth", "cheap", "closed_loop"),
        default="none",
        help=(
            "retrieval expansion arm. cheap and closed_loop require "
            "RECALL_REASONING_EXPANSION=1, RECALL_REASONING_EXPANSION_MODEL, and "
            "RECALL_REASONING_API_KEY; the answer model remains --model"
        ),
    )
    parser.add_argument("--model", default=os.environ.get("ENTERPRISE_RAG_MODEL", DEFAULT_MODEL))
    parser.add_argument("--max-context-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--calibrate-retrieval-out", type=Path)
    parser.add_argument(
        "--calibrate-sample-per-stratum", type=int, default=0,
        help="draw this many questions per question_type with --calibrate-sample-seed; 0 uses "
             "every question passed in. The published artifact took the first ten ids of each "
             "category block, which is head bias and was reproducible by nothing in the tree.",
    )
    parser.add_argument("--calibrate-sample-seed", type=int, default=0)
    parser.add_argument(
        "--calibrate-note", default="",
        help="the _provenance note. Required, because an artifact nobody can explain is not "
             "evidence, and the repo's artifact suite refuses a file without one.",
    )
    parser.add_argument(
        "--calibrate-backs", action="append", default=None,
        help="a claim this artifact supports; repeatable. Required for the same reason.",
    )
    parser.add_argument("--calibrate-generation", default="post-#81/#84")
    parser.add_argument("--calibrate-k-values", default="3,5,8,10,12,15")
    parser.add_argument("--calibrate-thresholds", default="0.35,0.4,0.45,0.5,0.55,0.6")
    parser.add_argument(
        "--top-config",
        action="store_true",
        help=(
            "Apply the EnterpriseRAG launch preset: Voyage embeddings, lexical plus SPLADE, "
            "SPLADE backfill, Voyage reranker, gpt-4o answering, k=8, candidate_k=200, "
            "and a larger answer context."
        ),
    )
    return parser

def apply_top_config(args: argparse.Namespace) -> None:
    if not args.top_config:
        return
    args.embedder = TOP_CONFIG_EMBEDDER
    args.k = TOP_CONFIG_K
    args.candidate_k = TOP_CONFIG_CANDIDATE_K
    args.batch_chunks = TOP_CONFIG_BATCH_CHUNKS
    args.sparse_backend = TOP_CONFIG_SPARSE_BACKEND
    args.backfill_splade = True
    args.reranker = TOP_CONFIG_RERANKER
    args.answer_mode = "openrouter"
    args.model = DEFAULT_MODEL
    args.max_context_chars = TOP_CONFIG_MAX_CHARS
    args.chunk_chars = TOP_CONFIG_CHUNK_CHARS
    args.chunk_overlap = TOP_CONFIG_CHUNK_OVERLAP
