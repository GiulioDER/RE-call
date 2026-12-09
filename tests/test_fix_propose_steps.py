"""Characterization of `propose_fixes`: what each step of its scan proposes or refuses, in order.

One corpus drives every branch the scan takes for an edge: an index skipped, an unreadable memo
skipped, a reference that names no file or several, a self reference, the active and the passive
direction, a writer that declares `supersedes:` with no reference, an edge already declared, an
edge stated twice, and a value with a line break parked until the end. The expected values were
taken from `propose_fixes` before it was split into its steps, so the split is held to the same
proposals, refusals and order.
"""
from __future__ import annotations

from pathlib import Path

from recall.fix import propose_fixes
from tests.test_fix import _crafted_name


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _corpus(root: Path) -> None:
    _write(root, "older_memo.md", "# o\n\nthe old one\n")
    _write(root, "newer_memo.md",
           "# n\n\nThis supersedes [[older_memo]]. Later this supersedes older_memo.md again.\n")
    _write(root, "successor.md", "# s\n\nthe new one\n")
    _write(root, "live_memo.md", "# l\n\nThis is superseded by [[successor]].\n")
    _write(root, "ghostref.md", "# g\n\nThis replaces [[nowhere_at_all]].\n")
    _write(root, "a/dupname.md", "# a\n\nbody\n")
    _write(root, "b/dupname.md", "# b\n\nbody\n")
    _write(root, "ambref.md", "# r\n\nThis replaces [[dupname]].\n")
    _write(root, "selfish.md", "# s\n\nThis replaces [[selfish]].\n")
    _write(root, "emptydecl.md", "---\nsupersedes:\n---\nbody\n")
    _write(root, "pointer.md", "# p\n\nThis is superseded by [[emptydecl]].\n")
    _write(root, "already.md", "---\nsupersedes: older_memo\n---\nThis supersedes [[older_memo]].\n")
    _write(root, "closed_index.md", "# i\n\nThis supersedes [[older_memo]].\n")
    _write(root, "hedged.md", "# h\n\nThis partially supersedes [[older_memo]].\n")
    (root / "broken.md").write_bytes(b"\xff\xfe This supersedes [[older_memo]]. \xff")
    evil = _crafted_name(root, "evil{sep}src_2026")
    _write(root, "victim_2026.md", "# v\n\nbody\n")
    _write(root, f"{evil}.md", "# e\n\nThis is superseded by [[victim_2026]].\n")


#: `propose_fixes` over `_corpus`, taken before the split: (edit_file, target, evidence_file,
#: evidence, id) per proposal, then (file, reason) per refusal.
_EXPECTED_PROPOSALS: list[tuple[str, str, str, str, str]] = [
    (
        'successor.md',
        'live_memo.md',
        'live_memo.md',
        'This is superseded by [[successor]].',
        '0ced457f98',
    ),
    (
        'newer_memo.md',
        'older_memo',
        'newer_memo.md',
        'This supersedes [[older_memo]]',
        '4ac4f8e3dd',
    ),
]
_EXPECTED_UNFIXABLE: list[tuple[str, str]] = [
    (
        'already.md',
        "already declares supersedes: 'older_memo'",
    ),
    (
        'ambref.md',
        "names 'dupname', which matches 2 files in the corpus",
    ),
    (
        'ghostref.md',
        "names 'nowhere_at_all', which is not a file in the corpus",
    ),
    (
        'emptydecl.md',
        (
            'declares `supersedes:` with no reference, which says it '
            'supersedes nothing \u2014 refusing to overwrite'
        ),
    ),
    (
        'evil\u2028src_2026.md',
        (
            "names 'evil\\u2028src_2026.md', which contains a line break; "
            'it would be written into victim_2026.md'
        ),
    ),
]


def test_each_edge_is_proposed_or_refused_by_the_step_that_owns_it(tmp_path) -> None:
    """red_proofs.toml#propose-fixes-step-declares-nothing"""
    _corpus(tmp_path)
    proposals, unfixable = propose_fixes(tmp_path)
    assert [
        (p.edit_file, p.target, p.evidence_file, p.evidence, p.id) for p in proposals
    ] == _EXPECTED_PROPOSALS
    assert [(u.file, u.reason) for u in unfixable] == _EXPECTED_UNFIXABLE


def test_a_root_that_is_a_file_reads_only_that_file(tmp_path) -> None:
    _corpus(tmp_path)
    proposals, unfixable = propose_fixes(tmp_path / "newer_memo.md")
    assert proposals == []
    assert [(u.file, u.reason) for u in unfixable] == [
        ("newer_memo.md", "names 'older_memo', which is not a file in the corpus"),
        ("newer_memo.md", "names 'older_memo.md', which is not a file in the corpus"),
    ]
