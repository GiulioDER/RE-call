"""Regression tests for corpus advisory identity and dependency membership."""

from collections.abc import Set
from pathlib import Path, PurePosixPath

import pytest

from recall import lint


def _memo(root: Path, name: str, text: str = "Existing memo.") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_advisory_uses_the_declared_namesakes_identity(tmp_path):
    for folder in ("a", "b"):
        _memo(tmp_path, f"{folder}/notes.md", "This supersedes [[preceding]].")
    _memo(tmp_path, "preceding.md")
    _memo(tmp_path, "writer.md", "---\nsupersedes: a/notes.md\n---\nNew memo.")

    issues = lint.lint_corpus(tmp_path)
    assert [issue.file for issue in issues if issue.code == "closure-marker-unlinked"] == ["b/notes.md"]


@pytest.mark.parametrize("target", ["a/notes_v1.MD", "b/notes_v1.md"])
def test_version_advisory_checks_the_resolved_predecessor(tmp_path, target):
    _memo(tmp_path, "a/notes_v1.MD")
    _memo(tmp_path, "b/notes_v1.md")
    _memo(tmp_path, "notes_v2.md", f"---\nsupersedes: {target}\n---\nNew memo.")

    v2_warnings = [
        issue for issue in lint.lint_corpus(tmp_path, glob="**/*.[mM][dD]")
        if issue.code == "version-sibling-unlinked" and issue.file == "notes_v2.md"
    ]
    assert len(v2_warnings) == (1 if target.startswith("a/") else 0)


def test_version_advisory_survives_case_distinct_graph_keys(monkeypatch):
    # Model coexisting extension spellings on hosts with case-insensitive file systems.
    corpus = {
        "a/notes_v1.md": "---\nsupersedes: a/notes_v1.MD\n---\nLowercase memo.",
        "a/notes_v1.MD": "Uppercase memo.",
        "a/notes_v2.md": "Next lowercase version.",
    }

    class CorpusPath(PurePosixPath):
        def exists(self):
            return self.is_dir()

        def is_dir(self):
            return self.as_posix() == "/corpus"

        def glob(self, pattern):
            assert pattern == "**/*.[mM][dD]"
            return (self / name for name in corpus)

        def read_text(self, *, encoding):
            assert encoding == "utf-8-sig"
            return corpus[self.relative_to("/corpus").as_posix()]

    monkeypatch.setattr(lint, "Path", CorpusPath)
    issues = lint.lint_corpus("/corpus", glob="**/*.[mM][dD]")
    assert [issue.file for issue in issues if issue.code == "version-sibling-unlinked"] == ["notes_v2.md"]


def test_equal_version_spellings_do_not_imply_succession(tmp_path):
    """Cites red_proofs.toml#deferred-lint-version-siblings-must-increase."""
    _memo(tmp_path, "notes_v1.md")
    _memo(tmp_path, "notes_v01.md")

    assert not [issue for issue in lint.lint_corpus(tmp_path) if issue.code == "version-sibling-unlinked"]


def test_lint_reuses_a_membership_index_across_memos(tmp_path, monkeypatch):
    """Audit mutation: deferred-lint-reuses-dependency-source-index."""
    _memo(tmp_path, "a.md", '---\nrecall_graph: {"depends_on": ["folder/b.md", "b.md"]}\n---\nMemo.')
    _memo(tmp_path, "folder/b.md")
    seen = []
    original = lint._lint_dependencies

    def observe(name, metadata, sources, issues):
        assert isinstance(sources, Set)
        seen.append(sources)
        return original(name, metadata, sources, issues)

    monkeypatch.setattr(lint, "_lint_dependencies", observe)
    assert [(issue.file, issue.code, issue.message) for issue in lint.lint_corpus(tmp_path)] == [
        ("a.md", "dangling-dependency", "dependency 'b.md' does not match an exact canonical source")
    ]
    assert seen[0] is seen[1]
