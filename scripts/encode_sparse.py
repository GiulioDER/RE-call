#!/usr/bin/env python
"""Encode passages to pruned SPLADE vectors. Runs anywhere with a GPU; touches no database.

    python scripts/encode_sparse.py --input passages.jsonl --output vectors.jsonl \
        --model prithivida/Splade_PP_en_v1 --batch-size 64

Input is JSONL with `id` and `text` per line. Output is JSONL with `id`, `text_sha256` (of the
text encoded), `weights` ({term_id: weight}, already pruned) and `nnz`, plus a header line carrying
the encoder identity.

NOTE: this script takes NO DSN and reads NO credentials, deliberately. The encode is the only part
of the pipeline that wants rented hardware, and rented hardware is the last place a database
credential should be. `scripts/load_sparse.py` does the writing, from a host you trust.

(This docstring is printed by argparse and is kept ASCII-only on purpose: a non-ASCII character
here crashes `--help` outright under a cp1252 console, which is the default on Windows. Found by
running it, not by reading it.)

The split also bounds the blast radius of a reclaimed instance: `--resume` skips ids already in the
output, so a spot instance dying at 80% costs the remaining 20% and not the run.

`--limit` exists for the throughput measurement that must precede a full run. Encode 1000, read the
reported rate, and decide from a measured number rather than an estimate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    from recall.sparse import SparseProfile


def passage_id(item: dict) -> str:
    """The chunk id, using the SAME precedence the indexer uses.

    `benchmarks/mtrag/run.py` keys chunks on `str(item.get("_id") or item.get("id"))`. In the
    MTRAG corpora those two fields are equal, so picking the other one works by luck. If a corpus
    ever disagreed, the sparse rows would key on one id and the chunk rows on the other, the JOIN
    would match nothing, and the leg would return an empty result indistinguishable from a query
    that genuinely had no match.
    """
    value = str(item.get("_id") or item.get("id") or "")
    if not value:
        raise ValueError(f"passage has neither _id nor id: {sorted(item)}")
    return value


def passage_text(item: dict) -> str:
    """The passage text, normalised the way the indexer normalises it.

    The dense indexer strips NUL bytes before storing. Encoding the unstripped string would mean
    the two legs describe different text, which is a difference no test of either leg alone can
    see.
    """
    return str(item.get("text") or "").replace("\x00", "")


def prepare_output(path: Path) -> None:
    """Ensure `path`'s directory exists. The script owns its output path, directory included.

    This failed on rented hardware for want of one line: the caller created the output directory
    on only one of its two code paths, so the run died on FileNotFoundError AFTER loading the
    model and reading the passages. The worst place to discover a missing mkdir is on a metered
    GPU, so the encoder no longer depends on its caller for it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)


def read_passages(path: Path, limit: int | None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def already_done(path: Path, profile: SparseProfile, max_length: int) -> set[str]:
    """Ids present in an existing output file, so `--resume` can skip them.

    Validate identity before changing bytes. Remove only an interrupted final record; interior
    corruption is refused so a resume cannot silently discard completed work.
    """
    if not path.exists():
        return set()
    done: set[str] = set()
    header = None
    valid_end = 0
    truncated = False
    needs_separator = False
    expected = {
        "fingerprint": profile.fingerprint(), "model_name": profile.model_name,
        "profile_id": profile.profile_id, "artifact_digest": profile.artifact_digest,
        "top_k": profile.top_k, "dimension": profile.dimension,
        "max_length": max_length,
    }
    with path.open("rb") as handle:
        while line := handle.readline():
            if not line.strip():
                valid_end = handle.tell()
                needs_separator = not line.endswith(b"\n")
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if handle.read(1):
                    raise ValueError(f"{path}: malformed interior record") from exc
                truncated = True
                break
            if not isinstance(row, dict):
                raise ValueError(f"{path}: artifact records must be objects")
            if header is None:
                if not row.get("_header") or any(row.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"{path}: missing header or encoder identity mismatch")
                header = row
            elif row.get("_header"):
                raise ValueError(f"{path}: multiple artifact headers")
            elif "id" in row:
                if "text_sha256" not in row:
                    raise ValueError(
                        f"{path}: vector {row['id']!r} has no text_sha256, so this artifact "
                        f"cannot be loaded or resumed. Encode it again without --resume."
                    )
                done.add(str(row["id"]))
            valid_end = handle.tell()
            needs_separator = not line.endswith(b"\n")
    if header is None:
        raise ValueError(f"{path}: no valid artifact header")
    if truncated or needs_separator:
        with path.open("r+b") as handle:
            handle.truncate(valid_end)
            if needs_separator:
                handle.seek(valid_end)
                handle.write(b"\n")
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL with id + text")
    parser.add_argument("--output", type=Path, required=True, help="JSONL of sparse vectors")
    parser.add_argument("--model", default=None, help="defaults to the apache-2.0 encoder")
    parser.add_argument("--revision", default=None, help="pin the model revision (reproducibility)")
    parser.add_argument("--top-k", type=int, default=1000, help="prune budget; pgvector caps at 1000")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None, help="encode only the first N passages")
    parser.add_argument("--resume", action="store_true", help="skip ids already in --output")
    parser.add_argument(
        "--accept-noncommercial-license", action="store_true",
        help="required for naver/splade-v3 (cc-by-nc-sa-4.0); the checkpoint license, not RE-call's, restricts use",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    from recall.sparse import DEFAULT_MODEL, SpladeEncoder
    from recall.types import source_content_digest

    encoder = SpladeEncoder.from_pretrained(
        args.model or DEFAULT_MODEL,
        top_k=args.top_k,
        revision=args.revision,
        accept_noncommercial_license=args.accept_noncommercial_license,
        max_length=args.max_length,
    )

    prepare_output(args.output)
    passages = read_passages(args.input, args.limit)
    done = already_done(args.output, encoder.profile, args.max_length) if args.resume else set()
    pending = [p for p in passages if passage_id(p) not in done]
    print(
        json.dumps({
            "event": "start", "passages": len(passages), "skipped": len(passages) - len(pending),
            "profile": encoder.profile.profile_id, "fingerprint": encoder.profile.fingerprint(),
        }),
        flush=True,
    )

    mode = "a" if (args.resume and args.output.exists()) else "w"
    written = 0
    empty = 0
    started = time.perf_counter()
    with args.output.open(mode, encoding="utf-8") as out:
        if mode == "w":
            # The identity travels WITH the vectors. A bare file of term weights cannot say which
            # model produced it, and vectors from two encoders are silently mixable.
            out.write(json.dumps({
                "_header": True,
                "model_name": encoder.profile.model_name,
                "profile_id": encoder.profile.profile_id,
                "artifact_digest": encoder.profile.artifact_digest,
                "top_k": encoder.profile.top_k,
                "dimension": encoder.profile.dimension,
                "max_length": args.max_length,
                "fingerprint": encoder.profile.fingerprint(),
            }) + "\n")
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            vectors = encoder.encode([passage_text(p) for p in batch])
            for passage, weights in zip(batch, vectors, strict=True):
                if not weights:
                    # Recorded, not silently dropped: an all-empty run means a broken encoder, and
                    # the count is what makes that visible instead of a mysteriously small index.
                    empty += 1
                    continue
                out.write(json.dumps({
                    "id": passage_id(passage),
                    "text_sha256": source_content_digest(passage_text(passage)),
                    "weights": {str(term): round(float(w), 5) for term, w in weights.items()},
                    "nnz": len(weights),
                }) + "\n")
                written += 1
            elapsed = time.perf_counter() - started
            print(
                json.dumps({
                    "event": "progress", "written": written, "empty": empty,
                    "elapsed_s": round(elapsed, 1),
                    "rate_per_s": round(written / elapsed, 2) if elapsed > 0 else None,
                }),
                flush=True,
            )

    elapsed = time.perf_counter() - started
    rate = written / elapsed if elapsed > 0 else 0.0
    print(
        json.dumps({
            "event": "done", "written": written, "empty": empty,
            "elapsed_s": round(elapsed, 1), "rate_per_s": round(rate, 2),
            # The whole reason --limit exists: turn a measured rate into a defensible projection
            # for the full corpus, instead of quoting an estimate as if it were a plan.
            "projected_hours_for_366479": round(366479 / rate / 3600, 2) if rate else None,
        }),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
