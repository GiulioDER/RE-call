"""The repository ledger, `tests/red_proofs.toml`, loads and passes static validation.

Proof: red_proofs.toml#ledger-valid-sees-the-anchor-count.
"""

from __future__ import annotations

from pathlib import Path

from scripts.red_proof.rows import load_ledger, validate

ROOT = Path(__file__).resolve().parent.parent


def test_the_repository_ledger_is_valid() -> None:
    assert validate(load_ledger(ROOT / "tests/red_proofs.toml"), ROOT) == []
