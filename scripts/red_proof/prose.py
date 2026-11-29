"""Ratchet the red proof prose in test files: the count per file may fall and never rise.

A red proof recorded as prose in a test docstring is replaced by a ledger row. A line that names a
row (`red_proofs.toml#<id>`) is not prose and is not counted.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1] / "red_proof_prose_baseline.json"
PROSE = re.compile(r"red proof", re.IGNORECASE)
LEDGER_REFERENCE = "red_proofs.toml#"


def prose_counts(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in sorted((root / "tests").rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        n = sum(1 for line in text.splitlines() if PROSE.search(line) and LEDGER_REFERENCE not in line)
        if n:
            counts[path.relative_to(root).as_posix()] = n
    return counts


def check_ratchet(counts: dict[str, int], baseline: dict[str, int]) -> list[str]:
    return [
        f"{path}: {n} red proof prose line(s), baseline {baseline.get(path, 0)}; "
        "record the proof as a row in tests/red_proofs.toml, or, if no row can express it, raise "
        "this file's count in scripts/red_proof_prose_baseline.json and give the reason in the PR"
        for path, n in sorted(counts.items())
        if n > baseline.get(path, 0)
    ]


def update_baseline(counts: dict[str, int], baseline: dict[str, int]) -> dict[str, int]:
    lowered = {path: min(recorded, counts.get(path, 0)) for path, recorded in baseline.items()}
    return {path: n for path, n in lowered.items() if n > 0}


def write_baseline(path: Path, data: dict[str, int]) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
