"""Admission contracts for supersession repair on a normal corpus."""

from pathlib import Path

import pytest

from recall import confinement
from recall.fix import UnreadableMemo, apply_proposal, propose_fixes
from recall.lint import corpus_frontmatter


def _corpus(root: Path) -> Path:
    older = root / "older.md"
    older.write_text("# Older decision\n", encoding="utf-8")
    newer = root / "newer.md"
    newer.write_text("# Newer decision\n\nThis supersedes [[older]].\n", encoding="utf-8")
    return newer


@pytest.mark.parametrize("reader", ["proposals", "graph"])
def test_corpus_readers_exclude_a_memo_denied_admission(tmp_path, monkeypatch, reader):
    """Cites red_proofs.toml#supersession-corpus-admission."""
    newer = _corpus(tmp_path)
    admit = confinement.within

    def reject_one(root, path):
        return None if path == newer else admit(root, path)

    monkeypatch.setattr(confinement, "within", reject_one)

    if reader == "proposals":
        assert propose_fixes(tmp_path)[0] == []
    else:
        assert [path.name for path, _ in corpus_frontmatter(tmp_path)] == ["older.md"]


def test_apply_honors_the_write_admission_decision(tmp_path, monkeypatch):
    """Cites red_proofs.toml#supersession-write-admission."""
    newer = _corpus(tmp_path)
    before = newer.read_bytes()
    proposals, _ = propose_fixes(tmp_path)
    assert [proposal.edit_file for proposal in proposals] == [newer.name]

    monkeypatch.setattr(confinement, "confined", lambda _root, _name: None)

    with pytest.raises(UnreadableMemo, match="cannot be resolved within the corpus"):
        apply_proposal(tmp_path, proposals[0])
    assert newer.read_bytes() == before
