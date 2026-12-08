"""Generate EnterpriseRAG answers and read and write the answer JSONL."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from recall.types import ScoredChunk


def extractive_answer(question: str, hits: Sequence[ScoredChunk], *, max_chars: int) -> str:
    if not hits:
        return "I could not find enough information in the retrieved enterprise documents to answer."
    parts = [f"Question: {question}", "Retrieved evidence:"]
    used = 0
    for hit in hits:
        doc_id = str(hit.chunk.metadata.get("doc_id") or hit.chunk.source)
        title = str(hit.chunk.metadata.get("title") or doc_id)
        snippet = " ".join(hit.chunk.text.split())
        remaining = max_chars - used
        if remaining <= 0:
            break
        snippet = snippet[:remaining]
        used += len(snippet)
        parts.append(f"[{doc_id}] {title}: {snippet}")
    parts.append(
        "Answer: The retrieved documents above contain the relevant evidence. "
        "Use the cited document_ids for evaluation."
    )
    return "\n\n".join(parts)

def generated_answer(
    question: str,
    hits: Sequence[ScoredChunk],
    *,
    model: str,
    api_key: str,
    max_chars: int,
    question_type: str | None = None,
    answer_policy: str = "baseline",
) -> str:
    from benchmarks.llm import OpenRouterLLM

    evidence: list[str] = []
    used = 0
    for hit in hits:
        doc_id = str(hit.chunk.metadata.get("doc_id") or hit.chunk.source)
        title = str(hit.chunk.metadata.get("title") or doc_id)
        source_type = str(hit.chunk.metadata.get("source_type") or "unknown")
        text = " ".join(hit.chunk.text.split())
        remaining = max_chars - used
        if remaining <= 0:
            break
        text = text[:remaining]
        used += len(text)
        evidence.append(f"Document {doc_id}\nSource type: {source_type}\nTitle: {title}\n{text}")
    system = (
        "Answer the enterprise question using only the provided documents. "
        "Return the shortest complete answer that preserves exact facts, quantities, dates, names, "
        "identifiers, and conditions. If multiple documents conflict, prefer the most specific and "
        "direct evidence; mention a conflict only when it changes the answer. If the documents do "
        "not support an answer, say that the available documents do not contain the answer. Do not "
        "invent facts. Do not include inline citations, because document_ids are submitted "
        "separately. Reason through conflicts, completeness, and missing evidence before giving "
        "the final answer, but return only the final answer."
    )
    if answer_policy == "category_aware":
        system += "\n\n" + category_answer_policy(question_type)
    elif answer_policy != "baseline":
        raise ValueError(f"unknown answer policy: {answer_policy}")
    type_line = f"Question type: {question_type}\n" if question_type else ""
    user = f"{type_line}Question:\n{question}\n\nDocuments:\n\n" + "\n\n".join(evidence)
    return OpenRouterLLM(model=model, api_key=api_key).complete(system, user)

def category_answer_policy(question_type: str | None) -> str:
    """Return the bounded reader policy for an official benchmark category.

    This is deliberately an answer-side policy. It does not use gold document ids or answer
    facts, and it is therefore safe to evaluate as a system behavior rather than as an oracle.
    """

    policies = {
        "project_related": (
            "This is a project-related multi-document question. Build one coherent answer from "
            "all relevant documents. Track each requested entity, decision, dependency, and "
            "causal step separately, then merge them without dropping a supported detail. "
            "Distinguish facts from different source systems and do not fill gaps from general "
            "knowledge."
        ),
        "completeness": (
            "This is a completeness question. Treat the requested result as a checklist or set. "
            "Search the provided documents for every distinct item, count, comparison, or fact "
            "needed by the question. Before answering, verify that every part of the checklist "
            "is supported and do not stop after finding only the most salient document."
        ),
        "conflicting_info": (
            "This is a conflicting-information question. Compare the relevant documents before "
            "answering. Use explicit dates, version markers, status, and source specificity to "
            "separate superseded information from the current answer. Mention the older or "
            "contradictory value when it is necessary to explain the change, and never silently "
            "blend incompatible values."
        ),
        "constrained": (
            "This is a constrained question. Treat every qualifier in the question as mandatory. "
            "Filter out documents that match the topic but fail even one condition, and report "
            "only facts supported after all constraints are applied."
        ),
        "intra_document_reasoning": (
            "This question requires joining evidence from different parts of a document. Check "
            "the whole supplied evidence for exceptions, conditions, and later qualifications "
            "before deciding what the document supports."
        ),
        "high_level": (
            "This is a high-level synthesis question. Separate directly supported company-wide "
            "patterns from individual examples, and state the scope of the evidence instead of "
            "inventing a precise number or universal conclusion."
        ),
    }
    return policies.get(
        (question_type or "").strip().lower(),
        "First identify the exact facts requested, then verify each fact against the supplied evidence before answering.",
    )

def answer_hits(
    hits: Sequence[ScoredChunk],
    document_ids: Sequence[str],
    *,
    question_type: str | None,
    answer_policy: str = "baseline",
) -> list[ScoredChunk]:
    """Keep answer context and submitted document ids aligned for the experimental policy."""

    if answer_policy == "baseline":
        return list(hits)
    if answer_policy != "category_aware":
        raise ValueError(f"unknown answer policy: {answer_policy}")

    allowed = {str(value) for value in document_ids}
    if not allowed:
        return list(hits)
    selected: list[ScoredChunk] = []
    seen_documents: set[str] = set()
    # Conflict questions benefit from one representative chunk per submitted document so the
    # reader compares distinct sources instead of repeating the same stale/current claim. The
    # other multi-evidence categories need all available chunks: completeness and project answers
    # often distribute separate requested facts across several chunks of one document.
    deduplicate_by_document = question_type == "conflicting_info"
    for hit in hits:
        doc_id = str(hit.chunk.metadata.get("doc_id") or hit.chunk.source)
        if doc_id not in allowed:
            continue
        if deduplicate_by_document and doc_id in seen_documents:
            continue
        seen_documents.add(doc_id)
        selected.append(hit)
    return selected or list(hits)

def write_answers(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    overwrite: bool,
) -> int:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count

def read_answer_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for i, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{i}: expected a JSON object")
            rows.append(payload)
    return rows

def write_answers_stream(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    overwrite: bool,
    resume: bool,
) -> tuple[int, list[Mapping[str, Any]]]:
    if overwrite and resume:
        raise ValueError("--overwrite and --resume are mutually exclusive")
    if path.exists() and not overwrite and not resume:
        raise FileExistsError(f"{path} exists. Pass --overwrite or --resume.")
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume else "w"
    written_rows: list[Mapping[str, Any]] = []
    with path.open(mode, encoding="utf-8", newline="\n") as handle:
        for row in rows:
            public_row = {key: value for key, value in row.items() if not key.startswith("_")}
            handle.write(json.dumps(public_row, ensure_ascii=False) + "\n")
            handle.flush()
            written_rows.append(row)
            print(f"answered {public_row.get('question_id')}", flush=True)
    return len(written_rows), written_rows

def public_answer_rows(rows: Iterable[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    for row in rows:
        yield {key: value for key, value in row.items() if not key.startswith("_")}
