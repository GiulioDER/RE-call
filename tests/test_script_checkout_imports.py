"""A script run as `python scripts/<name>.py` imports `recall` from the checkout it sits in."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE = "import runpy, sys; runpy.run_path(sys.argv[1]); import recall; print(recall.__file__)"


@pytest.mark.parametrize(
    "name",
    [
        "attest_corpus",
        "audit_atomic_fact_auxiliary_view",
        "check_hnsw_recall",
        "contract_new",
        "encode_sparse",
        "fact_identity_normalisation_check",
        "load_sparse",
        "run_production_atomic_fact_fresh_audit",
    ],
)
def test_a_script_imports_its_own_checkout(name: str, tmp_path: Path) -> None:
    """Another checkout's `recall` is importable, as an editable install makes it, and the script
    still gets its own. `upgrade_smoke` and `desktop_image_smoke` are not here: they check the
    installed package. red_proofs.toml#script-imports-another-checkout-attest-corpus and the seven
    rows after it, one per script."""
    other = tmp_path / "recall"
    other.mkdir()
    (other / "__init__.py").touch()

    probe = subprocess.run(
        [sys.executable, "-c", PROBE, str(ROOT / "scripts" / f"{name}.py")],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert probe.stdout.strip() == str(ROOT / "recall" / "__init__.py"), probe.stderr
