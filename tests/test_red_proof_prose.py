"""The count of red proof prose lines per test file may fall and never rise unreviewed.

Red proof, recorded 2026-11-29 on the branch that adds `scripts/red_proof/prose.py`:

* `test_update_lowers_but_never_raises`: mutate `update_baseline` to take the new count
  unconditionally (`lowered = dict(counts)`). The test fails at its final assertion: `tests/b.py`
  comes back as 5 where the baseline held 2.
* `test_a_new_file_with_prose_fails`: mutate `check_ratchet` to default an absent baseline entry to
  the file's own count (`baseline.get(path, n)`). The test fails at `assert len(messages) == 1`
  with 0 messages.
* `test_a_line_naming_a_ledger_row_is_not_counted`: mutate `prose_counts` to drop the
  `red_proofs.toml#` exclusion. The test fails at its final assertion: `tests/test_row.py` counts 2 where 1 is expected.
"""

from __future__ import annotations

from pathlib import Path

from scripts.red_proof.prose import check_ratchet, prose_counts, update_baseline


def test_a_new_file_with_prose_fails(tmp_path: Path) -> None:
    tests = tmp_path / "tests" / "sub"
    tests.mkdir(parents=True)
    (tests / "test_new.py").write_text('"""Red proof: it failed."""\n', encoding="utf-8")
    counts = prose_counts(tmp_path)
    assert counts == {"tests/sub/test_new.py": 1}
    messages = check_ratchet(counts, {})
    assert len(messages) == 1
    assert "tests/sub/test_new.py" in messages[0]
    assert check_ratchet(counts, {"tests/sub/test_new.py": 1}) == []


def test_a_line_naming_a_ledger_row_is_not_counted(tmp_path: Path) -> None:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_row.py").write_text(
        "# RED PROOF in prose\n# red proof: see red_proofs.toml#row-1\nx = 1\n", encoding="utf-8"
    )
    (tests / "test_none.py").write_text("x = 1\n", encoding="utf-8")
    assert prose_counts(tmp_path) == {"tests/test_row.py": 1}


def test_update_lowers_but_never_raises() -> None:
    baseline = {"tests/a.py": 3, "tests/b.py": 2, "tests/c.py": 1}
    counts = {"tests/a.py": 1, "tests/b.py": 5, "tests/d.py": 4}
    assert update_baseline(counts, baseline) == {"tests/a.py": 1, "tests/b.py": 2}
