"""Characterization of `lint_corpus`: every issue each of its checks reports, in order.

One corpus carries every code the lint can report, so a single call walks each step of the
per-file loop (reading, the derived block, dates, authority, dependencies, `supersedes:`) and each
pass after it (both cycle searches, version siblings, closure markers). The expected values were
taken from `lint_corpus` before it was split into its steps, so the split is held to the same
issues, messages and order.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from recall.lint import LintIssue, lint_corpus


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _corpus(root: Path) -> None:
    (root / "bad.md").write_bytes(b"\xff\xfe not utf-8 \xff")
    _write(root, "derived.md", "# d\n\nprose.\n\n<!-- recall:derived v1 -->\nstatus: adopted\n")
    _write(root, "dates.md", "---\nvalid_from: notadate\nvalid_until:\n---\nbody\n")
    _write(root, "auth.md", '---\nrecall_graph: {"authority": "boss"}\n---\nbody\n')
    _write(root, "deps_bad.md", '---\nrecall_graph: {"depends_on": "x"}\n---\nbody\n')
    _write(
        root, "deps.md",
        '---\nrecall_graph: {"depends_on": ["deps.md", "ghost.md", "cyc_a.md", " cyc_a.md"]}'
        "\n---\nbody\n",
    )
    _write(root, "cyc_a.md", '---\nrecall_graph: {"depends_on": ["cyc_b.md"]}\n---\nbody\n')
    _write(root, "cyc_b.md", '---\nrecall_graph: {"depends_on": ["cyc_a.md"]}\n---\nbody\n')
    _write(root, "loop.md", "---\nsupersedes: loop.md\n---\nbody\n")
    _write(root, "new.md", "---\nsupersedes: ghost.md\n---\nbody\n")
    _write(root, "a/notes.md", "body\n")
    _write(root, "b/notes.md", "body\n")
    _write(root, "amb.md", "---\nsupersedes: notes\n---\nbody\n")
    _write(root, "folder.md", "---\nsupersedes: a/notes.md\n---\nbody\n")
    _write(root, "s1.md", "---\nsupersedes: [[s2]]\n---\nbody\n")
    _write(root, "s2.md", "---\nsupersedes: s1.md\n---\nbody\n")
    _write(root, "x_v1.md", "old\n")
    _write(root, "x_v2.md", "new\n")
    _write(root, "y_v01.md", "old\n")
    _write(root, "y_v03.md", "---\nsupersedes: y_v01.md\n---\nnew\n")
    _write(root, "closing.md", "# c\n\nThis is superseded by other_memo.md today.\n")
    _write(root, "closing_dated.md",
           "---\nvalid_until: 2030-01-01\n---\nThis is superseded by other_memo.md today.\n")
    _write(root, "fenced.md", "# f\n\n```\nThis is superseded by other_memo.md today.\n```\n")


#: `lint_corpus` over `_corpus`, as (file, level, code, message), taken before the split.
_EXPECTED: list[tuple[str, str, str, str]] = [
    (
        'amb.md',
        'error',
        'ambiguous-supersedes-target',
        (
            "supersedes 'notes', but 2 files share that basename \u2014 the "
            'reference cannot be resolved unambiguously; write it with '
            'the folder of the one meant'
        ),
    ),
    (
        'auth.md',
        'error',
        'invalid-authority',
        (
            'recall_graph.authority must be one of: policy, '
            'user_confirmed_decision, tool_observation, model_inference'
        ),
    ),
    (
        'bad.md',
        'error',
        'unreadable-file',
        "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
    ),
    (
        'cyc_a.md',
        'error',
        'dependency-cycle',
        'dependency graph forms a cycle: cyc_a.md -> cyc_b.md',
    ),
    (
        'dates.md',
        'error',
        'invalid-date',
        (
            "bad valid_from date 'notadate' (expected a date such as "
            '2026-12-05, or a date-time with its offset)'
        ),
    ),
    (
        'dates.md',
        'error',
        'invalid-date',
        'valid_until is present but empty',
    ),
    (
        'deps.md',
        'error',
        'dangling-dependency',
        "dependency 'ghost.md' does not match an exact canonical source",
    ),
    (
        'deps.md',
        'error',
        'dependency-cycle',
        'dependency graph forms a cycle: deps.md',
    ),
    (
        'deps.md',
        'error',
        'duplicate-dependency',
        'recall_graph.depends_on contains duplicate source references',
    ),
    (
        'deps.md',
        'error',
        'self-dependency',
        'a source cannot depend on itself',
    ),
    (
        'deps_bad.md',
        'error',
        'malformed-dependency',
        'recall_graph.depends_on must be a JSON array of source strings',
    ),
    (
        'derived.md',
        'error',
        'derived-block-malformed',
        'unclosed block: no close fence line',
    ),
    (
        'loop.md',
        'error',
        'self-supersedes',
        'a document cannot supersede itself',
    ),
    (
        'new.md',
        'error',
        'dangling-supersedes',
        "supersedes 'ghost.md', which does not exist in the corpus \u2014 the chain breaks here",
    ),
    (
        's1',
        'error',
        'supersession-cycle',
        'supersession chain forms a cycle: s1 -> s2',
    ),
    (
        'closing.md',
        'warning',
        'closure-marker-unlinked',
        (
            "body says 'superseded by' in a sentence that names another "
            'memo, but the frontmatter declares no supersession edge or '
            'validity window \u2014 the relation exists only in prose, where '
            'retrieval cannot act on it'
        ),
    ),
    (
        'x_v2.md',
        'warning',
        'version-sibling-unlinked',
        (
            'x_v2.md looks like the successor of x_v1.md but no file '
            'declares `supersedes: x_v1.md` \u2014 retrieval will keep serving '
            'both as valid'
        ),
    ),
]

#: `lint_corpus` over `closing.md` alone, the root that is a file rather than a folder.
_EXPECTED_SINGLE_FILE: list[tuple[str, str, str, str]] = [
    (
        'closing.md',
        'warning',
        'closure-marker-unlinked',
        (
            "body says 'superseded by' in a sentence that names another "
            'memo, but the frontmatter declares no supersession edge or '
            'validity window \u2014 the relation exists only in prose, where '
            'retrieval cannot act on it'
        ),
    ),
]


def _rows(issues: list[LintIssue]) -> list[tuple[str, str, str, str]]:
    return [(i.file, i.level, i.code, i.message) for i in issues]


def test_every_check_reports_its_issues_in_the_published_order(tmp_path) -> None:
    """red_proofs.toml#lint-corpus-step-dangling-dependency"""
    _corpus(tmp_path)
    assert _rows(lint_corpus(tmp_path)) == _EXPECTED


def test_a_root_that_is_a_file_is_linted_alone(tmp_path) -> None:
    _corpus(tmp_path)
    assert _rows(lint_corpus(tmp_path / "closing.md")) == _EXPECTED_SINGLE_FILE


def test_a_missing_root_is_refused_before_anything_is_read(tmp_path) -> None:
    with pytest.raises(FileNotFoundError) as caught:
        lint_corpus(tmp_path / "absent")
    assert str(caught.value) == f"corpus path does not exist: {tmp_path / 'absent'}"
