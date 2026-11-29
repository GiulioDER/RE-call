"""Ledger rows load, and static validation refuses rows that cannot be a proof.

Red proof, recorded 2026-11-28 (before the ledger exists, so recorded here):
`tests/test_red_proof_rows.py::test_an_anchor_found_twice_is_a_problem`, mutation: the anchor count
check in `scripts.red_proof.rows._anchor_problems` changed from `count != 1` to `count < 1`. The
test failed in its assertion (`"found 2 times"` absent from the problem list). Restored, it passes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.red_proof.rows import LedgerError, Row, load_ledger, symbol_span, validate

MODULE = """\
import functools


def first(x):
    marker_one = 1
    return x + marker_one


@functools.cache
def second(x):
    marker_two = 2
    return x + marker_two


class Thing:
    def method(self):
        marker_three = 3
        return marker_three
"""

ROW_TEXT = """\
[[proof]]
id = "{id}"
label = "first adds one"
target = "pkg/mod.py"
symbol = "{symbol}"
find = '''{find}'''
replace = '''{replace}'''
tests = {tests}
expect = "{expect}"
recorded = "2026-11-28"
"""


def _write_ledger(root: Path, **overrides: str) -> Path:
    values = {
        "id": "first-adds-one",
        "symbol": "first",
        "find": "    marker_one = 1",
        "replace": "    marker_one = 0",
        "tests": '["tests/test_a.py::test_one"]',
        "expect": "assertion",
    }
    values.update(overrides)
    ledger = root / "red_proofs.toml"
    ledger.write_text(ROW_TEXT.format(**values), encoding="utf-8", newline="\n")
    return ledger


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text(MODULE, encoding="utf-8", newline="\n")
    return tmp_path


def _problems(root: Path, **overrides: str) -> list[str]:
    return validate(load_ledger(_write_ledger(root, **overrides)), root)


def test_a_valid_row_has_no_problems(root: Path) -> None:
    rows = load_ledger(_write_ledger(root))
    assert rows[0] == Row(
        id="first-adds-one",
        label="first adds one",
        target="pkg/mod.py",
        symbol="first",
        find="    marker_one = 1",
        replace="    marker_one = 0",
        tests=("tests/test_a.py::test_one",),
        expect="assertion",
        db=False,
        timeout_seconds=240,
        recorded="2026-11-28",
    )
    assert validate(rows, root) == []


def test_an_anchor_found_twice_is_a_problem(root: Path) -> None:
    (root / "pkg" / "mod.py").write_text(MODULE + "\n\n" + MODULE, encoding="utf-8", newline="\n")
    problems = _problems(root)
    assert any("found 2 times" in p and p.startswith("first-adds-one") for p in problems)


def test_an_anchor_found_zero_times_is_a_problem(root: Path) -> None:
    problems = _problems(root, find="    marker_absent = 1")
    assert any("found 0 times" in p for p in problems)


def test_an_anchor_outside_its_symbol_is_a_problem(root: Path) -> None:
    problems = _problems(root, find="    marker_two = 2", replace="    marker_two = 0")
    assert any("outside symbol first" in p for p in problems)


def test_an_anchor_running_past_its_symbol_is_a_problem(root: Path) -> None:
    """Red proof: dropping the `last_line not in span` check in `_anchor_problems` fails this."""
    problems = _problems(
        root,
        find="    return x + marker_one\n\n\n@functools.cache",
        replace="    return x\n\n\n@functools.cache",
    )
    assert any("outside symbol first" in p for p in problems)


def test_an_anchor_ending_in_a_newline_on_the_last_line_of_its_symbol_is_valid(root: Path) -> None:
    """Red proof: `last_line` counting `needle.count` without `rstrip` in `_anchor_problems`
    reports the anchor as outside `first` (line 7 against span 4 to 6)."""
    assert _problems(root, find="    return x + marker_one\n", replace="    return x\n") == []


@pytest.mark.parametrize("content", [b"def first(x):\n    marker_one = 1\n\xff\n", b"def first(x):\n    marker_one = 1\n\x00\n"])
def test_an_undecodable_or_null_byte_target_is_a_problem(root: Path, content: bytes) -> None:
    """Red proof: narrowing the except in `_anchor_problems` to SyntaxError fails the first case."""
    (root / "pkg" / "mod.py").write_bytes(content)
    problems = _problems(root, find="    marker_one = 1")
    assert any("cannot be parsed" in p and p.startswith("first-adds-one") for p in problems)


def test_an_unparsable_target_is_a_problem(root: Path) -> None:
    """Red proof: removing the `except` around `symbol_span` in `_anchor_problems` fails this."""
    (root / "pkg" / "mod.py").write_text("def first(:\n    marker_one = 1\n", encoding="utf-8")
    problems = _problems(root)
    assert any("cannot be parsed" in p and p.startswith("first-adds-one") for p in problems)


def test_a_bare_test_file_is_refused(root: Path) -> None:
    problems = _problems(root, tests='["tests/test_a.py"]')
    assert any("node ID" in p for p in problems)


def test_a_test_node_with_a_backslash_in_its_file_is_refused(root: Path) -> None:
    """Red proof: in `validate`, the backslash check `"\\\\" in ...` replaced by `False`; fails at
    the `any(...)` assertion because no problem names the row."""
    problems = _problems(root, tests='["tests\\\\test_a.py::test_one"]')
    assert any("first-adds-one" in p and "use / separators" in p for p in problems)


def test_a_backslash_after_the_node_separator_is_allowed(root: Path) -> None:
    assert _problems(root, tests='["tests/test_a.py::test_one[a\\\\b]"]') == []


def test_allow_files_accepts_a_bare_test_file(root: Path) -> None:
    rows = load_ledger(_write_ledger(root, tests='["tests/test_a.py"]'))
    assert validate(rows, root, allow_files=True) == []


def test_duplicate_and_non_kebab_ids_are_refused(root: Path) -> None:
    ledger = _write_ledger(root)
    text = ledger.read_text(encoding="utf-8")
    ledger.write_text(text + "\n" + text, encoding="utf-8", newline="\n")
    assert any("duplicate" in p for p in validate(load_ledger(ledger), root))
    assert any("kebab" in p for p in _problems(root, id="Not_Kebab"))


def test_replace_equal_to_find_is_refused(root: Path) -> None:
    problems = _problems(root, replace="    marker_one = 1")
    assert any("replace" in p and "differ" in p for p in problems)


def test_unknown_expect_is_refused(root: Path) -> None:
    problems = _problems(root, expect="explodes")
    assert any("expect" in p for p in problems)


def test_a_missing_target_is_a_problem(root: Path) -> None:
    (root / "pkg" / "mod.py").unlink()
    assert any("target" in p for p in _problems(root))


def test_an_unknown_key_or_wrong_type_fails_loading(root: Path) -> None:
    ledger = _write_ledger(root)
    text = ledger.read_text(encoding="utf-8")
    ledger.write_text(text + 'surprise = "x"\n', encoding="utf-8", newline="\n")
    with pytest.raises(LedgerError) as unknown:
        load_ledger(ledger)
    assert any("surprise" in p for p in unknown.value.problems)
    wrong = text.replace('tests = ["tests/test_a.py::test_one"]', "tests = 5")
    ledger.write_text(wrong, encoding="utf-8", newline="\n")
    with pytest.raises(LedgerError) as wrong_type:
        load_ledger(ledger)
    assert any("tests" in p for p in wrong_type.value.problems)


def test_a_missing_required_key_fails_loading(root: Path) -> None:
    ledger = _write_ledger(root)
    text = ledger.read_text(encoding="utf-8").replace('recorded = "2026-11-28"\n', "")
    ledger.write_text(text, encoding="utf-8", newline="\n")
    with pytest.raises(LedgerError) as missing:
        load_ledger(ledger)
    assert any("recorded" in p for p in missing.value.problems)


def test_symbol_span_finds_a_method_and_a_decorated_function() -> None:
    method = symbol_span(MODULE, "Thing.method")
    assert method is not None and 16 in method and 18 in method and 19 not in method
    decorated = symbol_span(MODULE, "second")
    assert decorated is not None and 9 in decorated
    assert symbol_span(MODULE, "missing") is None
    assert symbol_span(MODULE, "Thing.missing") is None
