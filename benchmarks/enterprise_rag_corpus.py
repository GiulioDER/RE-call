"""Load and index EnterpriseRAG documents and questions."""

from __future__ import annotations

import json
import re
import zipfile
from io import TextIOWrapper
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from recall.embeddings import Embedder
from recall.index import chunk_text
from recall.sparse import SparseEncoderProtocol
from recall.store import PgVectorStore
from recall.types import Chunk


DEFAULT_BATCH_CHUNKS = 256

DEFAULT_CHUNK_CHARS = 800

DEFAULT_CHUNK_OVERLAP = 80

DOC_ID_RE = re.compile(r"(dsid_[A-Za-z0-9]+)")

RUNTIME_EXCLUDED_QUESTION_FIELDS = frozenset(
    {
        "expected_doc_ids",
        "answer_facts",
        "answer",
        "answers",
        "gold_answer",
        "expected_answer",
        "competitor_answers",
    }
)


@dataclass(frozen=True)
class EnterpriseDoc:
    doc_id: str
    source_type: str
    title: str
    content: str

@dataclass(frozen=True)
class EnterpriseQuestion:
    question_id: str
    question: str
    raw: Mapping[str, Any]

def _json_rows(path: Path) -> Iterator[Mapping[str, Any]]:
    """Yield JSON objects from a `.json`, `.jsonl`, or `.zip` release artifact."""
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.suffix.lower() in {".json", ".jsonl", ".zip"}:
                yield from _json_rows(child)
        return
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in sorted(zf.namelist()):
                if name.endswith("/") or Path(name).suffix.lower() not in {".json", ".jsonl"}:
                    continue
                with zf.open(name) as handle:
                    if name.endswith(".jsonl"):
                        for i, line in enumerate(
                            TextIOWrapper(handle, encoding="utf-8"), start=1
                        ):
                            if not line.strip():
                                continue
                            payload = json.loads(line)
                            if not isinstance(payload, Mapping):
                                raise ValueError(
                                    f"{path}!{name}:{i}: expected a JSON object"
                                )
                            yield payload
                    else:
                        text = handle.read().decode("utf-8")
                        yield from _json_text_rows(text, label=f"{path}!{name}")
        return
    yield from _json_text_rows(path.read_text(encoding="utf-8"), label=str(path))

def _json_text_rows(text: str, *, label: str) -> Iterator[Mapping[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return
    if stripped.startswith("["):
        payload = json.loads(stripped)
        if not isinstance(payload, list):
            raise ValueError(f"{label}: expected a JSON array")
        for item in payload:
            if isinstance(item, Mapping):
                yield item
        return
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            if "\n" not in stripped:
                raise
        else:
            if isinstance(payload, Mapping):
                yield payload
                return
            raise ValueError(f"{label}: expected a JSON object")
    for i, line in enumerate(stripped.splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, Mapping):
            raise ValueError(f"{label}:{i}: expected a JSON object")
        yield payload

def load_documents(paths: Sequence[Path], *, limit: int | None = None) -> Iterator[EnterpriseDoc]:
    seen: set[str] = set()
    yielded = 0
    for path in paths:
        for doc in _document_rows(path):
            if doc.doc_id in seen:
                continue
            seen.add(doc.doc_id)
            yield doc
            yielded += 1
            if limit is not None and yielded >= limit:
                return

def _document_rows(path: Path) -> Iterator[EnterpriseDoc]:
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.suffix.lower() in {".txt", ".json", ".jsonl", ".zip"}:
                yield from _document_rows(child)
        return
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = sorted(name for name in zf.namelist() if not name.endswith("/"))
            txt_names = [name for name in names if Path(name).suffix.lower() == ".txt"]
            if txt_names:
                for name in txt_names:
                    with zf.open(name) as handle:
                        content = handle.read().decode("utf-8", errors="replace")
                    yield _doc_from_text_file(name, content)
                return
        for row in _json_rows(path):
            yield _doc_from_row(row)
        return
    if path.suffix.lower() == ".txt":
        yield _doc_from_text_file(str(path), path.read_text(encoding="utf-8", errors="replace"))
        return
    for row in _json_rows(path):
        yield _doc_from_row(row)

def _doc_from_text_file(name: str, content: str) -> EnterpriseDoc:
    path = Path(name)
    match = DOC_ID_RE.search(path.name)
    if not match:
        raise ValueError(f"{name}: expected EnterpriseRAG document filename containing dsid_...")
    doc_id = match.group(1)
    source_type = path.parts[0] if len(path.parts) > 1 else "unknown"
    stem = path.stem
    title = stem.split("__", 1)[1] if "__" in stem else stem
    title = title.replace("-", " ").replace("_", " ").strip() or doc_id
    return EnterpriseDoc(
        doc_id=doc_id,
        source_type=source_type,
        title=title,
        content=content.replace("\x00", ""),
    )

def _doc_from_row(row: Mapping[str, Any]) -> EnterpriseDoc:
    doc_id = _required_text(row, "doc_id", "document_id", "id")
    source_type = _text(row.get("source_type") or row.get("source") or "unknown")
    title = _text(row.get("title") or row.get("name") or doc_id)
    content = _required_text(row, "content", "text", "body")
    return EnterpriseDoc(doc_id=doc_id, source_type=source_type, title=title, content=content)

def load_questions(
    path: Path,
    *,
    limit: int | None = None,
    question_types: Collection[str] | None = None,
    question_ids: Collection[str] | None = None,
) -> list[EnterpriseQuestion]:
    selected_types = {str(value).strip().lower() for value in (question_types or ()) if str(value).strip()}
    selected_ids = {str(value).strip() for value in (question_ids or ()) if str(value).strip()}
    questions: list[EnterpriseQuestion] = []
    for row in _json_rows(path):
        runtime_raw = {
            key: value
            for key, value in row.items()
            if key not in RUNTIME_EXCLUDED_QUESTION_FIELDS
        }
        question = EnterpriseQuestion(
            question_id=_required_text(row, "question_id", "id"),
            question=_required_text(row, "question", "query"),
            raw=runtime_raw,
        )
        if selected_types and _text(row.get("question_type")).lower() not in selected_types:
            continue
        if question_ids is not None and question.question_id not in selected_ids:
            continue
        questions.append(question)
        if limit is not None and len(questions) >= limit:
            break
    return questions

def _required_text(row: Mapping[str, Any], *names: str) -> str:
    for name in names:
        value = row.get(name)
        text = _text(value)
        if text:
            return text
    raise ValueError(f"row lacks required field among {names}: {row}")

def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()

def doc_chunks(
    doc: EnterpriseDoc,
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    body = f"Title: {doc.title}\nSource type: {doc.source_type}\n\n{doc.content}"
    parts = chunk_text(body, max_chars=chunk_chars, overlap=chunk_overlap)
    return [
        Chunk(
            id=f"{doc.doc_id}#{i:04d}",
            source=doc.doc_id,
            text=part,
            metadata={
                "doc_id": doc.doc_id,
                "source_type": doc.source_type,
                "title": doc.title,
                "file": doc.doc_id,
            },
        )
        for i, part in enumerate(parts)
    ]

def index_documents(
    store: PgVectorStore,
    embedder: Embedder,
    docs: Iterable[EnterpriseDoc],
    *,
    batch_chunks: int = DEFAULT_BATCH_CHUNKS,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    reset: bool = False,
    skip_indexed_sources: bool = False,
) -> dict[str, int]:
    if chunk_chars < 1:
        raise ValueError("chunk_chars must be >= 1")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if reset:
        sources = sorted({chunk.source for chunk in store.iter_chunks()})
        if sources:
            store.delete_sources(sources)
    existing_sources: set[str] = set()
    if skip_indexed_sources:
        existing_sources = {chunk.source for chunk in store.iter_chunks()}
        print(f"index resume existing_sources={len(existing_sources)}", flush=True)
    batch: list[Chunk] = []
    indexed_docs = 0
    skipped_docs = 0
    indexed_chunks = 0
    for doc in docs:
        if doc.doc_id in existing_sources:
            skipped_docs += 1
            continue
        indexed_docs += 1
        batch.extend(doc_chunks(doc, chunk_chars=chunk_chars, chunk_overlap=chunk_overlap))
        if len(batch) >= batch_chunks:
            indexed_chunks += _write_batch(store, embedder, batch)
            batch = []
    if batch:
        indexed_chunks += _write_batch(store, embedder, batch)
    store.analyze_if_stale(indexed_chunks)
    return {"documents": indexed_docs, "chunks": indexed_chunks, "skipped_documents": skipped_docs}

def backfill_sparse(
    store: PgVectorStore,
    *,
    model: str,
    accept_noncommercial_license: bool,
    batch_size: int,
    device: str,
) -> dict[str, Any]:
    from recall.sparse import (
        SpladeEncoder,
        assert_sparse_coverage,
        attribution_notice,
        backfill_learned_sparse,
        inspect_sparse_device,
        resolve_sparse_device,
    )

    device_report = inspect_sparse_device(device)
    resolved_device = resolve_sparse_device(device, report=device_report)
    print(
        "sparse device "
        f"requested={device_report.requested} resolved={resolved_device} "
        f"name={device_report.device_name or 'none'} "
        f"cuda={device_report.torch_cuda_build or 'none'}",
        flush=True,
    )
    encoder = SpladeEncoder.from_pretrained(
        model, accept_noncommercial_license=accept_noncommercial_license, device=resolved_device
    )
    last_reported = -1

    def progress(written: int) -> None:
        nonlocal last_reported
        if written == last_reported:
            return
        last_reported = written
        print(f"splade backfill written={written}", flush=True)

    result = backfill_learned_sparse(store, encoder, batch_size=batch_size, progress=progress)
    assert_sparse_coverage(store, encoder.profile.profile_id, empty_ids=result.empty_ids)
    return {
        "model": model,
        "profile_id": encoder.profile.profile_id,
        "device": resolved_device,
        "device_report": asdict(device_report),
        "written": result.written,
        "empty_ids": result.empty_ids,
        "attribution": attribution_notice(model),
    }

def build_sparse_encoder(
    sparse_backend: str,
    *,
    model: str,
    accept_noncommercial_license: bool,
    device: str,
) -> SparseEncoderProtocol | None:
    if sparse_backend not in ("splade", "both"):
        return None
    from recall.sparse import SpladeEncoder, resolve_sparse_device

    return SpladeEncoder.from_pretrained(
        model,
        accept_noncommercial_license=accept_noncommercial_license,
        device=resolve_sparse_device(device),
    )

def build_reranker(
    name: str,
    *,
    max_document_chars: int | None = None,
    rank_weight: float = 1.0,
) -> object | None:
    if not name or name == "none":
        return None
    if name.startswith("voyage:"):
        from benchmarks.voyage_rerank import BlendedVoyageReranker, VoyageReranker

        if not 0.0 <= rank_weight <= 1.0:
            raise ValueError("rank_weight must be between 0 and 1")
        if rank_weight == 1.0:
            return VoyageReranker(
                model=name[len("voyage:"):],
                max_document_chars=max_document_chars,
            )
        return BlendedVoyageReranker(
            model=name[len("voyage:"):],
            rank_weight=rank_weight,
            max_document_chars=max_document_chars,
        )
    if name == "local" or name.startswith("local:"):
        from benchmarks.systems import resolve_reranker
        from recall.rerank import Reranker

        return cast(Reranker | None, resolve_reranker(name))
    raise ValueError("unknown reranker; use none, local, local:<model>, or voyage:<model>")

def _write_batch(store: PgVectorStore, embedder: Embedder, chunks: list[Chunk]) -> int:
    embeddings = embedder.embed([chunk.text for chunk in chunks])
    return store.upsert(chunks, embeddings)
