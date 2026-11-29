#!/usr/bin/env python3
"""Check and run the red proof ledger, `tests/red_proofs.toml`. See `--help`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.red_proof.cli import main  # noqa: E402 (the repository root must be on sys.path first)

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
