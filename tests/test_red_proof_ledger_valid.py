"""The repository ledger, `tests/red_proofs.toml`, loads and passes static validation.

Proof: red_proofs.toml#ledger-valid-sees-the-anchor-count.
"""

from __future__ import annotations

from pathlib import Path

from scripts.red_proof.rows import citation_problems, load_ledger, order_problems, validate

ROOT = Path(__file__).resolve().parent.parent


def test_the_repository_ledger_is_valid() -> None:
    rows = load_ledger(ROOT / "tests/red_proofs.toml")
    assert validate(rows, ROOT) == []
    assert order_problems(rows) == []
    assert citation_problems(rows, ROOT) == []
