"""Ledger rows load, and static validation refuses rows that cannot be a proof.

Proofs: red_proofs.toml#rows-anchor-found-twice, red_proofs.toml#rows-anchor-running-past-its-symbol,
red_proofs.toml#rows-anchor-trailing-newline, red_proofs.toml#rows-backslash-node-accepted,
red_proofs.toml#rows-unparsable-target-reported-valid, red_proofs.toml#rows-out-of-order-accepted,
red_proofs.toml#rows-bare-parametrized-node-accepted,
red_proofs.toml#rows-module-assignment-unresolved, red_proofs.toml#rows-annotated-assignment-unresolved,
red_proofs.toml#red-proof-citation-names-a-row, red_proofs.toml#red-proof-citation-covers-integrations.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from scripts.red_proof import rows as rows_module
from scripts.red_proof.rows import LedgerError, Row, citation_problems, load_ledger, order_problems, symbol_span, validate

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


TABLE = {
    "one": 1,
    "two": 2,
}
LIMIT: int = (
    30
)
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


def test_a_source_shared_by_two_rows_is_parsed_once(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The check reads thousands of rows over a few hundred files, and parsing was most of its time.
    red_proofs.toml#rows-parse-each-source-once"""
    (root / "tests").mkdir()
    (root / "tests" / "test_a.py").write_text("def test_one():\n    pass\n", encoding="utf-8")
    first = load_ledger(_write_ledger(root))
    second = load_ledger(_write_ledger(
        root, id="second-adds-two", symbol="second", find="    marker_two = 2", replace="    marker_two = 0"))
    parsed: list[str] = []
    parse = ast.parse

    def counting(source: str) -> ast.Module:
        parsed.append(source)
        return parse(source)

    rows_module._tree.cache_clear()
    with monkeypatch.context() as patch:
        patch.setattr(rows_module.ast, "parse", counting)
        problems = validate([*first, *second], root)
    assert problems == []
    assert len(parsed) == 2
    assert rows_module._tree.cache_info().currsize == 0, "the trees must not outlive the check"


def test_a_test_that_cites_a_missing_row_is_a_problem(root: Path) -> None:
    """red_proofs.toml#red-proof-citation-names-a-row"""
    rows = load_ledger(_write_ledger(root))
    (root / "tests").mkdir()
    cited = "red_proofs.toml#"
    (root / "tests" / "test_a.py").write_text(
        f'"""{cited}first-adds-one, {cited}gone. Families: {cited}first-*, {cited}first-..., {cited}<id>"""\n',
        encoding="utf-8",
    )
    assert citation_problems(rows, root) == [f"tests/test_a.py: cites {cited}gone, which is no row of the ledger"]


def test_an_integration_test_that_cites_a_missing_row_is_a_problem(root: Path) -> None:
    """red_proofs.toml#red-proof-citation-covers-integrations"""
    rows = load_ledger(_write_ledger(root))
    tests = root / "integrations" / "hermes" / "tests"
    tests.mkdir(parents=True)
    cited = "red_proofs.toml#"
    (tests / "test_b.py").write_text(f'"""{cited}first-adds-one, {cited}gone"""\n', encoding="utf-8")
    assert citation_problems(rows, root) == [
        f"integrations/hermes/tests/test_b.py: cites {cited}gone, which is no row of the ledger"
    ]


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
    problems = _problems(
        root,
        find="    return x + marker_one\n\n\n@functools.cache",
        replace="    return x\n\n\n@functools.cache",
    )
    assert any("outside symbol first" in p for p in problems)


def test_an_anchor_ending_in_a_newline_on_the_last_line_of_its_symbol_is_valid(root: Path) -> None:
    assert _problems(root, find="    return x + marker_one\n", replace="    return x\n") == []


@pytest.mark.parametrize("content", [b"def first(x):\n    marker_one = 1\n\xff\n", b"def first(x):\n    marker_one = 1\n\x00\n"], ids=["undecodable", "null-byte"])
def test_an_undecodable_or_null_byte_target_is_a_problem(root: Path, content: bytes) -> None:
    """Proof: red_proofs.toml#rows-unparsable-target-reported-valid."""
    (root / "pkg" / "mod.py").write_bytes(content)
    problems = _problems(root, find="    marker_one = 1")
    assert any("cannot be parsed" in p and p.startswith("first-adds-one") for p in problems)


def test_an_unparsable_target_is_a_problem(root: Path) -> None:
    """Proof: red_proofs.toml#rows-unparsable-target-reported-valid."""
    (root / "pkg" / "mod.py").write_text("def first(:\n    marker_one = 1\n", encoding="utf-8")
    problems = _problems(root)
    assert any("cannot be parsed" in p and p.startswith("first-adds-one") for p in problems)


def test_a_bare_test_file_is_refused(root: Path) -> None:
    problems = _problems(root, tests='["tests/test_a.py"]')
    assert any("node ID" in p for p in problems)


def test_a_test_node_with_a_backslash_in_its_file_is_refused(root: Path) -> None:
    problems = _problems(root, tests='["tests\\\\test_a.py::test_one"]')
    assert any("first-adds-one" in p and "use / separators" in p for p in problems)


def test_a_backslash_after_the_node_separator_is_allowed(root: Path) -> None:
    assert _problems(root, tests='["tests/test_a.py::test_one[a\\\\b]"]') == []


PARAMETRIZED = """\
import pytest


@pytest.mark.parametrize("n", [1, 2])
def test_each(n):
    assert n


@pytest.mark.parametrize("n", [1, 2])
class TestGroup:
    def test_member(self, n):
        assert n


def test_plain():
    assert True
"""


@pytest.mark.parametrize("node", ["test_each", "TestGroup::test_member"], ids=["function", "class"])
def test_a_parametrized_test_named_without_its_parameter_id_is_refused(root: Path, node: str) -> None:
    (root / "tests").mkdir()
    (root / "tests" / "test_a.py").write_text(PARAMETRIZED, encoding="utf-8", newline="\n")
    problems = _problems(root, tests=f'["tests/test_a.py::{node}"]')
    assert len(problems) == 1
    assert problems[0].startswith(f"first-adds-one: tests/test_a.py::{node} is a parametrized test")
    assert f"fix: list the node ids the mutation fails, from `python -m pytest --collect-only -q tests/test_a.py::{node}`" in problems[0]
    for valid in (f"{node}[1]", "test_plain"):
        assert _problems(root, tests=f'["tests/test_a.py::{valid}"]') == []


def test_duplicate_and_non_kebab_ids_are_refused(root: Path) -> None:
    ledger = _write_ledger(root)
    text = ledger.read_text(encoding="utf-8")
    ledger.write_text(text + "\n" + text, encoding="utf-8", newline="\n")
    assert any("duplicate" in p for p in validate(load_ledger(ledger), root))
    assert any("kebab" in p for p in _problems(root, id="Not_Kebab"))


def test_rows_out_of_id_order_are_refused(root: Path) -> None:
    def ledger_of(*ids: str) -> Path:
        texts = [_write_ledger(root, id=row_id).read_text(encoding="utf-8") for row_id in ids]
        ledger = root / "red_proofs.toml"
        ledger.write_text("\n".join(texts), encoding="utf-8", newline="\n")
        return ledger

    assert order_problems(load_ledger(ledger_of("first-adds-one", "first-adds-two"))) == []
    problems = order_problems(load_ledger(ledger_of("first-adds-two", "first-adds-one")))
    assert problems == ["first-adds-one: out of id order, after first-adds-two; move the row to its sorted place"]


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


def test_an_anchor_inside_a_module_level_assignment_is_valid(root: Path) -> None:
    assert _problems(root, symbol="TABLE", find='    "two": 2,', replace='    "two": 3,') == []
    assert any("outside symbol TABLE" in p for p in _problems(root, symbol="TABLE"))


def test_an_anchor_inside_an_annotated_module_level_assignment_is_valid(root: Path) -> None:
    assert _problems(root, symbol="LIMIT", find="    30", replace="    31") == []
    assert any("outside symbol LIMIT" in p for p in _problems(root, symbol="LIMIT"))
