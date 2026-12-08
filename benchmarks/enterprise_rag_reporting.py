"""Summarize EnterpriseRAG retrieval, reasoning, and runtime measurements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.artifact_contract import load_published_artifact
from benchmarks.enterprise_rag_corpus import EnterpriseQuestion
from recall.types import RetrievalDiagnostics


def retrieval_capture_summary(captures: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not captures:
        return {
            "count": 0,
            "stable": None,
            "mean_document_jaccard": None,
            "mean_latency_ms": None,
            "p95_latency_ms": None,
            "mean_stage_ms": {},
            "calls": {},
        }
    document_sets = [
        {str(value) for value in capture.get("document_ids", ())}
        for capture in captures
    ]
    jaccard_sum = 0.0
    pair_count = 0
    for index, left in enumerate(document_sets):
        for right in document_sets[index + 1 :]:
            union = left | right
            jaccard_sum += len(left & right) / len(union) if union else 1.0
            pair_count += 1
    latencies = sorted(
        float(capture["latency_ms"])
        for capture in captures
        if isinstance(capture.get("latency_ms"), (int, float))
    )
    stage_totals: dict[str, float] = {}
    call_totals: dict[str, int] = {}
    for capture in captures:
        stage_ms = capture.get("stage_ms")
        if isinstance(stage_ms, Mapping):
            for name, value in stage_ms.items():
                if isinstance(value, (int, float)):
                    stage_totals[str(name)] = stage_totals.get(str(name), 0.0) + float(value)
        calls = capture.get("calls")
        if isinstance(calls, Mapping):
            for name, value in calls.items():
                if isinstance(value, int):
                    call_totals[str(name)] = call_totals.get(str(name), 0) + value
    p95_index = min(len(latencies) - 1, max(0, int(len(latencies) * 0.95 + 0.999) - 1))
    return {
        "count": len(captures),
        "stable": len({tuple(sorted(values)) for values in document_sets}) == 1,
        "mean_document_jaccard": jaccard_sum / pair_count if pair_count else 1.0,
        "mean_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "p95_latency_ms": latencies[p95_index] if latencies else None,
        "mean_stage_ms": (
            {name: value / len(captures) for name, value in sorted(stage_totals.items())}
            if stage_totals
            else {}
        ),
        "calls": call_totals,
    }

def runtime_telemetry(rows: Sequence[Mapping[str, Any]], *, answer_mode: str) -> dict[str, Any]:
    """Summarize non gold runtime measurements for the run manifest."""

    captures = [
        row.get("_diagnostics", {}).get("captures")
        for row in rows
        if isinstance(row.get("_diagnostics"), Mapping)
    ]
    summaries = [item for item in captures if isinstance(item, Mapping)]
    latencies = [
        float(item["mean_latency_ms"])
        for item in summaries
        if isinstance(item.get("mean_latency_ms"), (int, float))
    ]
    calls: dict[str, int] = {}
    for item in summaries:
        raw_calls = item.get("calls")
        if isinstance(raw_calls, Mapping):
            for name, value in raw_calls.items():
                if isinstance(value, int):
                    calls[str(name)] = calls.get(str(name), 0) + value
    calls["answer_model"] = len(rows) if answer_mode == "openrouter" else 0
    return {
        "questions_with_telemetry": len(summaries),
        "mean_question_retrieval_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "p95_question_retrieval_latency_ms": (
            sorted(latencies)[min(len(latencies) - 1, max(0, int(len(latencies) * 0.95 + 0.999) - 1))]
            if latencies
            else None
        ),
        "calls": calls,
        "cost_usd": None,
        "cost_status": "not_available_for_retrieval_providers",
    }

def _combine_retrieval_diagnostics(
    first: RetrievalDiagnostics,
    second: RetrievalDiagnostics,
) -> RetrievalDiagnostics:
    """Combine diagnostics from successive retrieval passes."""

    stage_ms: dict[str, float] = {}
    for diagnostics in (first, second):
        for name, value in diagnostics.stage_ms.items():
            stage_ms[name] = stage_ms.get(name, 0.0) + float(value)
    return RetrievalDiagnostics(
        embedding_profile=second.embedding_profile,
        retrieval_profile=second.retrieval_profile,
        index_generation=second.index_generation,
        candidate_pool_size=max(first.candidate_pool_size, second.candidate_pool_size),
        reranking_ran=first.reranking_ran or second.reranking_ran,
        stage_ms=stage_ms,
    )

def retrieval_summary(
    questions: Sequence[EnterpriseQuestion], answer_rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    by_id = {str(row["question_id"]): row for row in answer_rows}
    scored = 0
    total_expected = 0
    total_hit = 0
    exact = 0
    for question in questions:
        expected_raw = question.raw.get("expected_doc_ids")
        if not isinstance(expected_raw, list) or not expected_raw:
            continue
        row = by_id.get(question.question_id)
        if row is None:
            continue
        predicted_raw = row.get("document_ids")
        if not isinstance(predicted_raw, list):
            predicted_raw = []
        expected = {str(value) for value in expected_raw}
        predicted = {str(value) for value in predicted_raw}
        hits = len(expected & predicted)
        scored += 1
        total_expected += len(expected)
        total_hit += hits
        exact += int(hits == len(expected))
    return {
        "questions_with_expected_docs": scored,
        "document_recall": (total_hit / total_expected) if total_expected else None,
        "exact_doc_set_coverage": (exact / scored) if scored else None,
        "expected_docs": total_expected,
        "hit_expected_docs": total_hit,
    }

def reasoning_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    diagnostics = [
        row.get("_diagnostics", {}).get("reasoning", {})
        for row in rows
        if isinstance(row.get("_diagnostics"), Mapping)
        and isinstance(row.get("_diagnostics", {}).get("reasoning"), Mapping)
    ]
    if not diagnostics:
        return None
    expanded = sum(bool(item.get("expanded")) for item in diagnostics)
    fallbacks = sum(bool(item.get("fallback_reason")) for item in diagnostics)
    capture_blocks = [
        row.get("_diagnostics", {}).get("captures")
        for row in rows
        if isinstance(row.get("_diagnostics"), Mapping)
        and isinstance(row.get("_diagnostics", {}).get("captures"), Mapping)
    ]
    stable_captures = [
        bool(block.get("stable")) for block in capture_blocks if isinstance(block, Mapping)
    ]
    return {
        "rows": len(diagnostics),
        "expanded_rows": expanded,
        "expanded_rate": expanded / len(diagnostics),
        "fallback_rows": fallbacks,
        "fallback_rate": fallbacks / len(diagnostics),
        "passes_total": sum(int(item.get("passes", 1)) for item in diagnostics),
        "queries_total": sum(len(item.get("queries", ())) for item in diagnostics),
        "capture_stability_rate": (
            sum(stable_captures) / len(stable_captures) if stable_captures else None
        ),
        "model": next(
            (item.get("model") for item in diagnostics if item.get("model") is not None), None
        ),
    }

def reasoning_promotion_gate(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
    """Evaluate the cheap model promotion gate from independent judge metrics.

    The benchmark runner does not act as the answer judge. Missing judge signals therefore keep
    the gate pending, and no expensive reasoning model can be selected by omission.
    """

    if metrics is None:
        return {
            "status": "pending",
            "expensive_model_allowed": False,
            "missing": [
                "baseline_correctness",
                "candidate_correctness",
                "useful_expansion_precision",
                "stable_repeated_captures",
                "validation_failure_rate",
                "no_material_false_abstention",
                "info_not_found_correctness",
            ],
            "failed": [],
        }
    checks: dict[str, bool | None] = {}
    missing: list[str] = []
    failed: list[str] = []

    baseline = _optional_number(metrics.get("baseline_correctness"))
    candidate = _optional_number(metrics.get("candidate_correctness"))
    if baseline is None:
        missing.append("baseline_correctness")
    if candidate is None:
        missing.append("candidate_correctness")
    checks["correctness_delta_at_least_3_points"] = (
        None if baseline is None or candidate is None else candidate - baseline >= 0.03
    )

    for name in ("useful_expansion_precision", "stable_repeated_captures"):
        value = metrics.get(name)
        checks[name] = value if isinstance(value, bool) else None
        if checks[name] is None:
            missing.append(name)

    validation_failure_rate = _optional_number(metrics.get("validation_failure_rate"))
    checks["validation_failure_rate_at_most_5_percent"] = (
        None if validation_failure_rate is None else validation_failure_rate <= 0.05
    )
    if validation_failure_rate is None:
        missing.append("validation_failure_rate")

    false_abstention = metrics.get("no_material_false_abstention")
    checks["false_abstention_regression_absent"] = (
        false_abstention if isinstance(false_abstention, bool) else None
    )
    if checks["false_abstention_regression_absent"] is None:
        missing.append("no_material_false_abstention")

    info_not_found_correctness = _optional_number(metrics.get("info_not_found_correctness"))
    checks["info_not_found_correctness_at_least_90_percent"] = (
        None if info_not_found_correctness is None else info_not_found_correctness >= 0.90
    )
    if info_not_found_correctness is None:
        missing.append("info_not_found_correctness")

    failed.extend(name for name, passed in checks.items() if passed is False)
    status = "eligible" if not missing and not failed else "blocked" if failed else "pending"
    return {
        "status": status,
        "expensive_model_allowed": status == "eligible",
        "checks": checks,
        "missing": missing,
        "failed": failed,
        "thresholds": {
            "correctness_delta": 0.03,
            "validation_failure_rate": 0.05,
            "false_abstention_regression": "independent_judge_decision",
            "info_not_found_correctness": 0.90,
        },
    }

def _optional_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        return None
    return float(value)

def load_promotion_metrics(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return load_published_artifact(path)
