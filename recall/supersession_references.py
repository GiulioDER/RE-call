"""Resolve authored supersession references to indexed memo identities.

The same matching rules serve graph construction and the file tools that inspect a reference
before it is written. The index knows the source roots, retained identities and upload staging.
"""

from __future__ import annotations

import posixpath
import unicodedata
from collections.abc import Iterable

from recall.frontmatter import MARKDOWN_SUFFIXES
from recall.source_identity import source_identity

#: Extensions a reference may omit, compared case-insensitively. Only the markdown family the
#: indexer reads as documents: stripping every extension would make `foo` name both `foo.md` and
#: `foo.py` in a code corpus, and `release-1.2` would lose its `.2`.
#: Longest first, so `foo.markdown` is not read as `foo.markdown` minus `.md`.
_DOCUMENT_EXTENSIONS = tuple(sorted(MARKDOWN_SUFFIXES, key=len, reverse=True))


def _fold(value: str) -> str:
    """How two spellings of one name are compared: NFC, then case-folded."""
    return unicodedata.normalize("NFC", value).casefold()


def _strip_document_extension(value: str) -> str:
    lowered = value.lower()
    for extension in _DOCUMENT_EXTENSIONS:
        if lowered.endswith(extension) and len(value) > len(extension):
            return value[: -len(extension)]
    return value


def reference_path_key(value: str) -> str:
    """A reference or a root-relative file as a folded path, for the exact-path match.

    Wikilink brackets and surrounding space are stripped, a backslash is read as a separator, a
    leading ``./`` or ``/`` is dropped and so is a markdown-family extension, so `[[a/Notes]]`,
    `a\\notes.md` and `./a/notes.MD` all name `a/notes.md`.
    """
    v = value.strip()
    while len(v) >= 2 and v[0] == "[" and v[-1] == "]":
        v = v[1:-1].strip()
    v = v.replace("\\", "/")
    while v.startswith("./"):
        v = v[2:]
    v = v.lstrip("/")
    normalised = posixpath.normpath(v) if v else v
    return _fold(_strip_document_extension(normalised if normalised != "." else ""))


def reference_stem_key(value: str) -> str:
    """The folded stem of a reference or file: its last path segment without the extension."""
    return reference_path_key(value).rsplit("/", 1)[-1]


class ReferenceIndex:
    """The matching half of the resolver: every file keyed by root and path, and the rule that
    finds the file a `supersedes:` reference names (`_resolve_rows` states it).

    Built from ``(file, source)`` pairs. A root-relative `file` that two roots hold is in
    `collided`, and each of those is keyed by its `source`; every other file by its path.

    `ghosts` are pairs of memos that are no longer indexed and stand in through a
    `SupersessionRecord`. A reference that matches an indexed document and a ghost names the
    indexed one: a memo moved to another folder leaves a ghost under its old path, and its stem
    must keep naming the moved file rather than turn ambiguous. An upload (`staged`, pairs under
    an upload staging root) never displaces a ghost, for the reason a record ignores one.
    """

    def __init__(
        self,
        files: Iterable[tuple[str, str | None]],
        ghosts: Iterable[tuple[str, str | None]] = (),
        staged: Iterable[tuple[str, str | None]] = (),
    ) -> None:
        ghost_pairs = set(ghosts)
        files = [*files, *ghost_pairs]
        # Each distinct pair is rooted once and each file folded once: a store's scan has a row
        # per chunk, and doing both per row made a cache miss several times slower (2026-10-21
        # audit, PERF-004).
        pairs = {(file, source): source_identity(source, file).root for file, source in files}
        roots: dict[str, set[str]] = {}
        for (file, _source), root in pairs.items():
            members = roots.setdefault(file, set())
            if root is not None:
                members.add(root)
        self.collided = frozenset(f for f, members in roots.items() if len(members) > 1)
        #: key -> (root-relative file, root, first source seen)
        self.nodes: dict[str, tuple[str, str | None, str | None]] = {}
        for (file, source), root in pairs.items():
            self.nodes.setdefault(self.key(file, source), (file, root, source))
        #: The keys that stand for a removed memo (`ghosts`) rather than an indexed one.
        self.ghosts = frozenset(self.key(file, source) for file, source in ghost_pairs)
        #: The keys of uploads, which never displace a ghost (`_indexed_first`).
        self.staged = frozenset(self.key(file, source) for file, source in staged)
        self._by_path: dict[str, list[str]] = {}
        self._by_stem: dict[str, list[str]] = {}
        folded: dict[str, str] = {}
        for key, (file, _root, _source) in self.nodes.items():
            path = folded.get(file)
            if path is None:
                path = folded[file] = reference_path_key(file)
            self._by_path.setdefault(path, []).append(key)
            self._by_stem.setdefault(path.rsplit("/", 1)[-1], []).append(key)

    def key(self, file: str, source: str | None) -> str:
        return source if file in self.collided and source else file

    def match(self, reference: str, claimant: str) -> tuple[str, list[str]]:
        """``("resolved" | "ambiguous" | "dangling" | "self", candidate keys)``."""
        claimant_file, claimant_root, _source = self.nodes.get(claimant, (None, None, None))
        path = reference_path_key(reference)
        # Only a reference that names a folder is matched by path. A bare name matched by path
        # let a planted root-level `notes.md` capture `supersedes: notes` meant for
        # `archive/notes.md`, which then read `ok` (2026-10-21 supersession audit, SEC-001).
        if "/" in path:
            found = self._by_path.get(path, [])
            others = self._indexed_first([key for key in found if key != claimant])
            if others:
                return self._pick(others, claimant_root)
            if found:
                return "self", []
        stem = path.rsplit("/", 1)[-1]
        if not stem:
            return "dangling", []
        found = self._by_stem.get(stem, [])
        others = self._indexed_first([key for key in found if key != claimant])
        if others:
            return self._pick(others, claimant_root)
        if found and claimant_file is not None and path == reference_path_key(claimant_file):
            return "self", []
        return "dangling", []

    def _indexed_first(self, keys: list[str]) -> list[str]:
        """Keep same-path ghosts for root selection; prefer indexed copies of moved files."""
        if not self.ghosts:
            return keys
        indexed = [key for key in keys if key not in self.ghosts]
        if len(indexed) == len(keys):
            return keys
        honest = [key for key in indexed if key not in self.staged]
        ghosts = [key for key in keys if key in self.ghosts]
        if not honest:
            return ghosts
        files = {self.nodes[key][0] for key in honest}
        return honest + [key for key in ghosts if self.nodes[key][0] in files]

    def _pick(self, others: list[str], claimant_root: str | None) -> tuple[str, list[str]]:
        """One candidate, or the claimant's own root's copy of one path; else ambiguous."""
        if len(others) == 1:
            return "resolved", others
        if len({self.nodes[key][0] for key in others}) == 1:
            same_root = [key for key in others if self.nodes[key][1] == claimant_root]
            if len(same_root) == 1:
                return "resolved", same_root
        return "ambiguous", others
