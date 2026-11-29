"""The count of red proof prose lines per test file may fall and never rise unreviewed.

Proofs: red_proofs.toml#prose-update-takes-the-new-count,
red_proofs.toml#prose-new-file-defaults-to-its-own-count, red_proofs.toml#prose-ledger-reference-counted,
red_proofs.toml#prose-refusal-names-both-routes.

Red proof left as prose, recorded 2026-11-29, because text mode writes CRLF only on Windows, so the
row would survive on CI's Linux runner: `test_write_baseline_writes_lf_line_endings` failed on the
pre-fix `write_baseline` (no `newline` argument) at `assert b'\\r' not in b'{\\r\\n "tests/a.py": 1,...'`,
then passed with `newline="\\n"`.
"""

from __future__ import annotations

from pathlib import Path

from scripts.red_proof.prose import check_ratchet, prose_counts, update_baseline, write_baseline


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


def test_the_refusal_names_a_ledger_row_and_a_reasoned_baseline_rise() -> None:
    [message] = check_ratchet({"tests/a.py": 2}, {"tests/a.py": 1})
    assert "tests/red_proofs.toml" in message
    assert "scripts/red_proof_prose_baseline.json" in message and "in the PR" in message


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


def test_write_baseline_writes_lf_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "baseline.json"
    write_baseline(path, {"tests/a.py": 1, "tests/b.py": 2})
    assert b"\r" not in path.read_bytes()
