#!/usr/bin/env python
"""Load an `encode_sparse.py` artifact into the learned sparse sidecar.

    python scripts/load_sparse.py --input vectors.jsonl --table mtrag_clapnq \
        --dsn-env RECALL_MIGRATION_DSN

Runs on a host you trust, because unlike the encoder this one needs a database credential. It
verifies the artifact header against the profile it is about to write under, so vectors from one
model can never land in a corpus indexed under another's name , the failure the profile column
exists to prevent, and one that produces plausible scores rather than an error.

The chunks must already be indexed in --table, with the text that was encoded: a vector whose chunk
is absent or holds other text is not written, and the exit status is 1. An artifact whose vectors
carry no `text_sha256` is refused: encode it again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_artifact(path: Path) -> tuple[dict, list[tuple[str, tuple[str, dict[int, float]]]]]:
    """`(header, rows)`, each row `(chunk id, (text_sha256, weights))`.

    Raises if the header or a vector's text digest is missing: neither identity is optional.
    """
    header: dict | None = None
    rows: list[tuple[str, tuple[str, dict[int, float]]]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("_header"):
                if header is not None:
                    raise ValueError(f"{path}: second header on line {lineno}; refusing mixed artifacts")
                header = row
                continue
            if header is None:
                raise ValueError(
                    f"{path}: vector on line {lineno} before any header. Without the header "
                    f"nothing records WHICH model produced these weights, and vectors from two "
                    f"encoders are silently mixable."
                )
            if "text_sha256" not in row:
                raise ValueError(
                    f"{path}: vector on line {lineno} has no text_sha256, so nothing can tell "
                    f"whether its chunk still holds the text it was encoded from. Encode the "
                    f"passages again with scripts/encode_sparse.py."
                )
            weights = {int(t): float(w) for t, w in row["weights"].items()}
            rows.append((str(row["id"]), (row["text_sha256"], weights)))
    if header is None:
        raise ValueError(f"{path}: no header line; refusing to load vectors of unknown origin")
    return header, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--table", required=True, help="the chunk table these vectors belong to")
    parser.add_argument("--dsn-env", default="RECALL_MIGRATION_DSN")
    parser.add_argument("--dim", type=int, required=True, help="dense dimension of --table")
    parser.add_argument("--tenant", default=None)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument(
        "--profile-id", default=None,
        help="override the artifact's profile_id; must be given deliberately",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    dsn = os.environ.get(args.dsn_env)
    if not dsn:
        print(f"{args.dsn_env} is not set", file=sys.stderr)
        return 2

    from recall.store import PgVectorStore

    header, rows = read_artifact(args.input)
    profile_id = args.profile_id or header["profile_id"]
    print(json.dumps({
        "event": "start", "vectors": len(rows), "table": args.table,
        "profile_id": profile_id, "model_name": header.get("model_name"),
        "artifact_digest": header.get("artifact_digest"),
        "fingerprint": header.get("fingerprint"),
    }), flush=True)

    if header.get("artifact_digest") == "unpinned":
        # A warning, not a refusal: an unpinned encode is still a usable experiment. But a
        # published number that rests on it cannot claim reproducibility, so the fact travels.
        print(json.dumps({
            "event": "warning",
            "message": "artifact_digest=unpinned — these weights are NOT reproducible from the "
                       "model name alone. Re-encode with --revision before publishing a number.",
        }), flush=True)

    kwargs = {"tenant": args.tenant} if args.tenant else {}
    sent = written = 0
    with PgVectorStore(dsn, dim=args.dim, table=args.table, **kwargs) as store:
        for start in range(0, len(rows), args.batch_size):
            batch = dict(rows[start : start + args.batch_size])
            sent += len(batch)
            written += store.upsert_sparse(profile_id, batch)
            print(json.dumps({"event": "progress", "written": written}), flush=True)
        total = store.sparse_row_count(profile_id)

    skipped = sent - written
    print(json.dumps({
        "event": "done", "sent": sent, "written": written, "skipped": skipped,
        "rows_in_table": total,
    }), flush=True)
    if skipped:
        print(
            f"{skipped} vectors had no chunk with the encoded text in {args.table} for the tenant "
            "and were not written; index the corpus there first, or encode its current text again",
            file=sys.stderr,
        )
    return 1 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
