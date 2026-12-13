"""Write-time completeness lint for the supersession graph.

Supersession is a RELATION between two memories, captured at write time (`supersedes:`
frontmatter). Its residual failure mode is authorial: a new memo that replaces an old one but
never declares the edge leaves an orphan that looks valid forever. Read-time code cannot catch
that — both memos look fine in isolation — but the omission IS lintable. Run `recall lint`
before indexing (or in CI over a memory corpus) to catch:

errors (break the trust layer's correctness):
- ``dangling-supersedes``  — the edge names a file that does not exist in the corpus
- ``self-supersedes``      — a document claims to supersede itself
- ``supersession-cycle``   — following the chain revisits a document
- ``invalid-date``         — malformed ``valid_from``/``valid_until`` (the Indexer would refuse it)
- ``ambiguous-supersedes-target`` — the edge names a basename carried by MORE than one document,
  so which one is superseded cannot be resolved. An error, not a smell: read-time acts on it —
  `recall.trust` returns the ``ambiguous_supersession`` verdict and abstains rather than guess,
  so a corpus that lints clean must be one the engine will actually answer from.
- ``derived-block-duplicated``  — more than one machine-owned derived block in one file
- ``derived-block-not-last``    — prose follows the close fence, and is therefore excluded from
  retrieval; the message names the byte count it costs
- ``derived-block-tampered``    — the block parses and its structure does not hash to the digest
  it carries; the write path refuses the file
- ``derived-block-malformed``   — anything else the block grammar refuses. Kept separate from
  ``tampered`` on purpose: an unclosed fence has no digest to disagree with, and reporting a
  half-written file as an integrity breach sends the reader looking for an attacker

warnings (smells that usually mean a missing or ambiguous edge):
- ``version-sibling-unlinked``     — ``x_v1.md`` / ``x_v2.md`` naming with no edge into the older one
- ``closure-marker-unlinked``      — body prose (fenced code blocks excluded, see `prose_only`)
  says superseded/replaced/deprecated IN A SENTENCE THAT NAMES ANOTHER MEMO, but the
  frontmatter declares no relation and no validity window (the relation lives only in prose,
  where retrieval cannot act on it); see `closure_marker_naming_a_memo`
"""
from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from recall.derived_block import diagnose_derived_block
from recall.dependency_invalidation import (
    authority_from_metadata,
    dependencies_from_metadata,
)
from recall.document import parse_document
from recall.frontmatter import supersedes_key, supersedes_targets, validity_bounds
from recall import confinement
from recall import supersession as _supersession

#: Prose that usually accompanies a closure/replacement decision. Deliberately short and
#: high-precision: a chatty list would drown real omissions in noise.
CLOSURE_MARKERS = re.compile(
    r"\b(superseded by|supersedes|replaced by|replaces|deprecated|obsolete)\b", re.IGNORECASE
)

#: A reference to another memo: a ``[[wikilink]]``, a markdown link to a ``.md`` file, or a bare
#: ``name.md``. Not `recall.fix`'s grammar, which reads no markdown link and also takes a bare stem
#: carrying a 20xx year (`recall.fix._REF_FORMS`).
MEMO_REFERENCE = re.compile(r"\[\[[^\]\n]+\]\]|\]\([^)\s]+\.md\)|\b[\w.-]+\.md\b")

#: Where a sentence ends: terminal punctuation then whitespace, a blank line, a list item or a
#: heading. A single newline is NOT a boundary, because memos wrap their prose at about 100 columns.
_SENTENCE_END = re.compile(r"[.!?][\"')\]*]*\s+|\n\s*\n|\n\s*(?:[-*]|\d+\.)\s+|\n#+\s")

#: An opening fence: three or more backticks or tildes, indented no more than three spaces (past
#: that it is an indented code block), with an optional info string. A closing fence is the same
#: character, at least as long, and carries nothing else.
_FENCE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_VERSION_STEM = re.compile(r"^(?P<stem>.+)_v(?P<num>\d+)$")

Level = Literal["error", "warning"]


#: How far before a position a reader looks first for the boundary or clause end behind it. Past
#: it, each reader falls back to reading from the start, so the window bounds the cost and never
#: the result.
SENTENCE_LOOKBACK = 2000
#: A character no `_SENTENCE_END` match can contain. A scan that starts just after one finds the
#: same boundaries from there as a scan from the start of the text: none of them can begin before
#: it and end after it, and the pattern never looks behind where it starts.
_OUTSIDE_SENTENCE_END = re.compile(r"[^\s\d.!?\"')\]*#-]")


def sentence_around(text: str, start: int, end: int) -> str:
    """The sentence of `text` that holds `text[start:end]`, as this module bounds a sentence.

    The boundary before `start` is looked for in the `SENTENCE_LOOKBACK` characters behind it
    first, from a point where a scan from the start of the text would be in step, so a text of
    many short sentences costs time linear in its length and the sentence is the one a full scan
    finds. A text with no boundary in that window is still scanned from its start.
    """
    left = 0
    first = 0
    if start > SENTENCE_LOOKBACK:
        inert = _OUTSIDE_SENTENCE_END.search(text, start - SENTENCE_LOOKBACK, start)
        first = inert.end() if inert else 0
    for boundary in _SENTENCE_END.finditer(text, first, start):
        left = boundary.end()
    if first and not left:
        for boundary in _SENTENCE_END.finditer(text, 0, start):
            left = boundary.end()
    following = _SENTENCE_END.search(text, end)
    return text[left: following.start() if following else len(text)]


def closure_marker_naming_a_memo(prose: str) -> re.Match[str] | None:
    """The first closure marker that shares a sentence with a reference to another memo, else None.

    A marker alone is mostly ordinary English. Measured 2026-10-07 on one author's 770-memo store,
    45 memos carried a marker with no declared edge, and hand labels (made before this rule was
    computed) found 3 that stated a supersession between two memos; the other 42 were things like
    "an env block replaces the environment", a field named ``supersedes``, or a claim replacing
    only PART of another memo, where a whole-memo edge would be wrong. Requiring the marker and a
    memo reference in ONE sentence kept 2 of the 3 and removed 33 of the 42; also skipping a
    marker that sits INSIDE a reference (a link to ``an-mcp-env-block-replaces-the-environment``
    says "replaces") removed 35. The sentence is the unit for the same reason `recall.fix` uses
    it: a window across sentences pairs a marker with an unrelated link (a 200-character window
    removed only 26 of the 42 and kept no more of the 3).

    What this gives up, deliberately: a memo that says only "this is deprecated" or names its
    successor by description rather than by name is no longer warned about. The miss in the
    sample was of the second kind. Re-measure by counting ``recall lint`` warnings on a store
    before and after.
    """
    references = [(ref.start(), ref.end()) for ref in MEMO_REFERENCE.finditer(prose)]
    if not references:
        return None
    for marker in CLOSURE_MARKERS.finditer(prose):
        if any(a <= marker.start() < b for a, b in references):
            continue
        if MEMO_REFERENCE.search(sentence_around(prose, marker.start(), marker.end())):
            return marker
    return None


def prose_only(body: str) -> str:
    """`body` with fenced code blocks removed, for heuristics that judge what the AUTHOR asserts.

    `closure-marker-unlinked` reads a body for words like "supersedes" and reports that the
    relation "exists only in prose". A fenced block is not prose: it is a sample. The two cases
    this separates are both real and both in this repository as of 2026-08-19:

    - `docs/ENVIRONMENT.md` carries ``# RECALL_DSN=...  # deprecated serving fallback`` inside a
      shell fence. Nothing is being superseded; a commented-out variable is being shown.
    - `recall/setup.py`'s scaffolded `memory/MEMORY.md` shows a frontmatter template that TEACHES
      the ``supersedes:`` key. Without this, `recall setup` writes a file that `recall lint`
      immediately warns about, which is the fastest way to teach a user to ignore the linter.

    Blast radius, measured 2026-08-19 over both corpora this repository has to hand: of 152 memos
    in recall's own memory store, **zero** carry a marker only inside a fence, so no existing
    warning there is silenced. Of 60 files in `docs/`, exactly one does, and it is the false
    positive above. (`recall/setup.py` cites 59 for the same tree: its count was taken earlier the
    same day, before this change's own document was added. Neither is stale.) Re-measure by
    diffing `recall lint` output across this change.

    An UNCLOSED fence runs to the end of the document, which is what CommonMark specifies and
    therefore what a reader renders. The consequence is a real if narrow coverage loss: a stray
    fence suppresses every marker below it. That is accepted rather than worked around, because
    the alternative (treating an unclosed fence as literal text) disagrees with every renderer the
    author sees, and a warning is advisory while a wrong one is corrosive.
    """
    return "\n".join(prose_sections(body))


def prose_sections(body: str) -> Iterable[str]:
    """Yield the prose on each side of a fence as separate searchable sections."""
    out: list[str] = []
    opener: str | None = None
    for line in body.split("\n"):
        m = _FENCE.match(line)
        if opener is None:
            if m is not None:
                if out:
                    yield "\n".join(out)
                    out.clear()
                opener = m["fence"]
            else:
                out.append(line)
            continue
        # A closing fence: same character, at least as long, and nothing after it.
        if (
            m is not None
            and m["fence"][0] == opener[0]
            and len(m["fence"]) >= len(opener)
            and not m["info"].strip()
        ):
            opener = None
    if out:
        yield "\n".join(out)


@dataclass(frozen=True)
class LintIssue:
    file: str
    level: Level
    code: str
    message: str


def _find_cycles(graph: dict[str, list[str]]) -> list[frozenset[str]]:
    """Distinct cycles in a directed multigraph (iterative colored DFS, O(V+E))."""
    color: dict[str, int] = {}  # absent=white, 1=grey (on path), 2=black (done)
    cycles: list[frozenset[str]] = []
    seen_cycles: set[frozenset[str]] = set()
    for start in graph:
        if color.get(start):
            continue
        color[start] = 1
        stack = [(start, iter(graph.get(start, ())))]
        path = [start]
        while stack:
            node, edges = stack[-1]
            advanced = False
            for nxt in edges:
                c = color.get(nxt, 0)
                if c == 0:
                    color[nxt] = 1
                    stack.append((nxt, iter(graph.get(nxt, ()))))
                    path.append(nxt)
                    advanced = True
                    break
                if c == 1:  # back edge onto the current path: a cycle
                    members = frozenset(path[path.index(nxt):])
                    if members not in seen_cycles:
                        seen_cycles.add(members)
                        cycles.append(members)
            if not advanced:
                stack.pop()
                path.pop()
                color[node] = 2
    return cycles


#: Default file pattern — shared with the CLI so the two defaults cannot drift.
DEFAULT_GLOB = "**/*.md"


def _cycle_name(value: str) -> str:
    """A name in the cycle graph as given: a bare name by its stem, a path with its folder."""
    v = value.strip()
    while len(v) >= 2 and v[0] == "[" and v[-1] == "]":
        v = v[1:-1].strip()
    if v.lower().endswith(".md"):
        v = v[:-3]
    return v if "/" in v else supersedes_key(v)


def cycle_keys(names: Iterable[str]) -> dict[str, str]:
    """Each root-relative file's key in the cycle graph: its stem, or its path when another file
    shares the stem, so `a/notes.md` and `b/notes.md` are two nodes while a flat corpus keys and
    names every memo by its stem, as it always has."""
    names = list(names)
    count: dict[str, int] = {}
    for name in names:
        count[supersedes_key(name)] = count.get(supersedes_key(name), 0) + 1
    return {name: supersedes_key(name) if count[supersedes_key(name)] == 1 else _cycle_name(name) for name in names}


def supersession_graph_of(documents: Iterable[tuple[str, Mapping[str, object]]]) -> dict[str, list[str]]:
    """The `supersedes:` edges `lint_corpus` checks for cycles: superseded key -> superseding keys.

    ``documents`` are (root-relative file, frontmatter) pairs, and each node is keyed by
    `cycle_keys`. A reference counts only when it resolves to one other document of the set, by
    search's rule (`recall.supersession.resolve_reference`), as `lint_corpus` reads it.
    """
    docs = list(documents)
    names = [name for name, _meta in docs]
    keys = cycle_keys(names)
    # One index for the whole corpus: building one per reference made a 1,000-memo lint 16x
    # slower (measured 2026-11-06, 0.44 s to 6.8 s).
    index = _reference_index(names)
    graph: dict[str, list[str]] = {}
    for own, meta in docs:
        for predecessor in _predecessor_keys(index, keys, own, meta):
            graph.setdefault(predecessor, []).append(keys[own])
    return graph


def _predecessor_keys(
    index: _supersession.ReferenceIndex,
    keys: Mapping[str, str],
    own: str,
    meta: Mapping[str, object],
) -> Iterable[str]:
    for written in supersedes_targets(meta.get("supersedes")):
        status, found = index.match(written, own)
        if status == "resolved":
            yield keys[found[0]]


def _reference_index(names: Iterable[str]) -> _supersession.ReferenceIndex:
    """Search's resolver over a folder of root-relative files (`supersession.resolve_reference`)."""
    return _supersession.ReferenceIndex((name, None) for name in names)


def _cycle_key(index: _supersession.ReferenceIndex, keys: Mapping[str, str], value: str, claimant: str = "") -> str:
    """The cycle-graph key of the memo `value` names, written in `claimant`."""
    status, found = index.match(value, claimant)
    if status == "resolved":
        return keys[found[0]]
    if status == "self":
        return keys.get(claimant, _cycle_name(claimant))
    return _cycle_name(value)


def cycle_refusal(documents: Sequence[tuple[str, Mapping[str, object]]], superseder: str, target: str) -> str | None:
    """`describe_cycle`'s sentence when `superseder supersedes target` would close a cycle, else None.

    ``documents`` are the corpus as (root-relative file, frontmatter), ``superseder`` a file of
    it and ``target`` the reference as it will be written. The one call every writer makes, so
    each keys both ends as the graph does.
    """
    return SupersessionCycleGraph(documents).refusal(superseder, target)


class SupersessionCycleGraph:
    """A cycle check for a fixed set of memo names whose declarations can change."""

    def __init__(self, documents: Sequence[tuple[str, Mapping[str, object]]]) -> None:
        self._documents = dict(documents)
        self._keys = cycle_keys(self._documents)
        self.index = _reference_index(self._documents)
        self._graph = supersession_graph_of(documents)
        self._order = {key: position for position, key in enumerate(self._keys.values())}

    def refusal(self, superseder: str, target: str) -> str | None:
        start = _cycle_key(self.index, self._keys, superseder)
        goal = _cycle_key(self.index, self._keys, target, superseder)
        # Re-normalising a final key such as the key of y.md.md can miss a cycle.
        chain = _closed_by(self._graph, start, goal)
        return None if chain is None else _describe(start, goal, chain)

    def replace_declarations(self, own: str, meta: Mapping[str, object]) -> None:
        """Refresh one claim's edges using the same resolution as the initial corpus."""
        previous = self._documents[own]
        writer = self._keys[own]
        for predecessor in _predecessor_keys(self.index, self._keys, own, previous):
            writers = self._graph[predecessor]
            writers.remove(writer)
            if not writers:
                del self._graph[predecessor]
        for predecessor in _predecessor_keys(self.index, self._keys, own, meta):
            writers = self._graph.setdefault(predecessor, [])
            writers.append(writer)
            writers.sort(key=self._order.__getitem__)
        self._documents[own] = meta


def _glob_memos(root: Path, glob: str) -> Iterable[Path]:
    """Skip directories and leave unreadable matches for the caller to handle."""
    for path in root.glob(glob):
        try:
            directory = path.is_dir()
        except OSError:
            directory = False
        if not directory:
            yield path


def corpus_files(root: Path, glob: str | tuple[str, ...]) -> Iterable[tuple[Path, Path]]:
    """Yield each admitted memo's logical path and the path to use for I/O."""
    if not root.is_dir():
        yield root, root
        return
    patterns = (glob,) if isinstance(glob, str) else glob
    for path in sorted({path for pattern in patterns for path in _glob_memos(root, pattern)}):
        resolved = confinement.within(root, path)
        if resolved is not None:
            yield path, resolved


def corpus_frontmatter(
    path: str | Path,
    glob: str | tuple[str, ...] = DEFAULT_GLOB,
    *,
    include_unreadable: bool = False,
    on_unreadable: Callable[[Path], None] | None = None,
) -> list[tuple[Path, dict[str, object]]]:
    """Read admitted frontmatter, optionally reporting and retaining unreadable names."""
    found: list[tuple[Path, dict[str, object]]] = []
    for f, resolved in corpus_files(Path(path), glob):
        try:
            text = resolved.read_text(encoding="utf-8-sig")
        except (UnicodeDecodeError, OSError):
            if on_unreadable is not None:
                on_unreadable(f)
            if include_unreadable:
                found.append((f, {}))
            continue
        found.append((f, dict(parse_document(text).meta)))
    return found


def corpus_documents(path: str | Path, glob: str = DEFAULT_GLOB) -> list[tuple[str, dict[str, object]]]:
    """`corpus_frontmatter` as (root-relative file, frontmatter), the shape the cycle graph reads."""
    root = Path(path)
    return [
        (f.relative_to(root).as_posix() if root.is_dir() else f.name, meta)
        for f, meta in corpus_frontmatter(path, glob)
    ]


def supersession_graph(path: str | Path, glob: str = DEFAULT_GLOB) -> dict[str, list[str]]:
    """`supersession_graph_of` for the corpus on disk, read as `lint_corpus` reads it."""
    return supersession_graph_of(corpus_documents(path, glob))


def supersession_cycle_closed_by(
    graph: Mapping[str, Sequence[str]], superseder: str, target: str
) -> tuple[str, ...] | None:
    """The chain that declaring ``superseder supersedes target`` would close into a cycle, else None.

    The chain runs from ``target`` to ``superseder``, each key superseding the next, so the new
    edge is what would make it loop; a self-edge is the chain ``(superseder,)``. ``graph`` is in
    `supersession_graph_of`'s shape and may already hold the new edge.

    Every writer of a `supersedes:` edge asks this before it writes, so an edit cannot leave the
    corpus with a cycle `lint_corpus` reports afterwards, which search answers by abstaining for
    every member. It is reachability on the same graph rather than `_find_cycles` over the graph
    after the edit: `_find_cycles` reports one member set per back edge its search meets, which
    need not be the cycle through the new edge, so "which cycles are new" cannot be read off it.
    A new cycle passes through the new edge, and one exists exactly when ``target`` already
    supersedes ``superseder``, directly or through others.
    """
    return _closed_by(graph, _cycle_name(superseder), _cycle_name(target))


def _closed_by(graph: Mapping[str, Sequence[str]], start: str, goal: str) -> tuple[str, ...] | None:
    """`supersession_cycle_closed_by` over keys already in the graph's form."""
    if start == goal:
        return (start,)
    parent: dict[str, str] = {}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in graph.get(node, ()):
            if nxt == start or nxt in parent:
                continue
            parent[nxt] = node
            if nxt == goal:
                chain = [goal]
                while chain[-1] != start:
                    chain.append(parent[chain[-1]])
                return tuple(chain)
            queue.append(nxt)
    return None


def describe_cycle(superseder: str, target: str, chain: Sequence[str]) -> str:
    """The sentence a writer refuses a cycle with, naming the chain it would close.

    ``superseder`` and ``target`` are the names `supersession_cycle_closed_by` was given; they are
    keyed here as the chain is, so a writer passes the same two values to both.
    """
    return _describe(_cycle_name(superseder), _cycle_name(target), chain)


def _describe(superseder: str, target: str, chain: Sequence[str]) -> str:
    """`describe_cycle` over keys already in the graph's form."""
    if len(chain) == 1:
        return "a memo cannot supersede itself"
    # A chain longer than two is transitive: `target` reaches the superseder through the memos
    # between, and declares no edge to it itself.
    through = f" through {' -> '.join(chain[1:-1])}" if len(chain) > 2 else ""
    return (
        f"declaring that {superseder} supersedes {target} would close a supersession cycle, "
        f"because {target} already supersedes it{through} ({' -> '.join(chain)}), and search "
        f"abstains on every memo in a cycle"
    )


def lint_corpus(path: str | Path, glob: str = DEFAULT_GLOB) -> list[LintIssue]:
    """Lint a markdown corpus; returns issues sorted by (level, file). Empty list = clean.

    Raises FileNotFoundError on a nonexistent root. An individual unreadable file (bad UTF-8,
    permissions) becomes an ``unreadable-file`` error and the REST of the corpus is still
    linted — one broken file must not abort a CI run with zero issues reported.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"corpus path does not exist: {root}")
    files = sorted(_glob_memos(root, glob)) if root.is_dir() else [root]
    # keys are root-relative paths so same-named files in different directories cannot shadow
    # each other; `supersedes:` targets stay basenames (the frontmatter convention)
    rel = {f: (f.relative_to(root).as_posix() if root.is_dir() else f.name) for f in files}
    name_count: dict[str, int] = {}
    for f in files:
        key = supersedes_key(f.name)
        name_count[key] = name_count.get(key, 0) + 1
    every_file = list(rel.values())
    dependency_sources = frozenset(every_file)
    edges = _SupersedesEdges(name_count, cycle_keys(every_file), _reference_index(every_file))
    dependency_graph: dict[str, list[str]] = {}
    issues: list[LintIssue] = []

    metas: dict[str, dict[str, object]] = {}
    bodies: dict[str, str] = {}
    readable: list[Path] = []
    for f in files:
        try:
            text = f.read_text(encoding="utf-8-sig")
        except (UnicodeDecodeError, OSError) as exc:
            issues.append(LintIssue(rel[f], "error", "unreadable-file", str(exc)))
            continue
        readable.append(f)
        document = parse_document(text)
        meta, body = document.meta, document.human_body
        metas[rel[f]], bodies[rel[f]] = meta, body
        _lint_fields(rel[f], document.derived_text, meta, issues)
        dependency_graph[rel[f]] = _lint_dependencies(rel[f], meta, dependency_sources, issues)
        edges.lint(f, rel[f], meta, issues)

    issues.extend(_cycle_issues(edges.superseders, dependency_graph))
    superseded_files = {f for f in readable if rel[f] in edges.superseded_names}
    issues.extend(_version_sibling_issues(readable, superseded_files))
    issues.extend(_closure_marker_issues(readable, rel, metas, bodies, superseded_files))

    order = {"error": 0, "warning": 1}
    return sorted(issues, key=lambda i: (order[i.level], i.file, i.code))


def _lint_fields(name: str, derived_text: str, meta: dict[str, object], issues: list[LintIssue]) -> None:
    """The checks on one file's own fields: its derived block, its dates and its authority."""
    # The derived block is machine-owned and regenerable, so a malformed one is a defect in a
    # tool rather than in the author's prose — but it is still an ERROR, because a block the
    # library cannot parse is a block the write path must refuse to overwrite.
    for code, message in diagnose_derived_block(derived_text):
        issues.append(LintIssue(name, "error", code, message))
    try:
        validity_bounds(meta)
    except ValueError as exc:
        issues.append(LintIssue(name, "error", "invalid-date", str(exc)))
    # `validity_bounds` reads an empty value as "no bound", so a date written on the next
    # indented line (which this parser does not read) would silently never expire.
    for key in ("valid_from", "valid_until"):
        if key in meta and not str(meta[key]).strip():
            issues.append(
                LintIssue(name, "error", "invalid-date", f"{key} is present but empty")
            )
    try:
        authority_from_metadata(meta)
    except ValueError as exc:
        issues.append(LintIssue(name, "error", "invalid-authority", str(exc)))


def _lint_dependencies(
    name: str, meta: Mapping[str, object], sources: frozenset[str], issues: list[LintIssue]
) -> list[str]:
    """One file's `recall_graph.depends_on` checks; returns its edges for the cycle search."""
    try:
        graph_dependencies = dependencies_from_metadata(meta)
    except ValueError as exc:
        graph_dependencies = ()
        issues.append(LintIssue(name, "error", "malformed-dependency", str(exc)))
    raw_graph = meta.get("recall_graph")
    if isinstance(raw_graph, dict) and isinstance(raw_graph.get("depends_on"), list):
        raw_dependencies = [
            item.strip()
            for item in raw_graph["depends_on"]
            if isinstance(item, str) and item.strip()
        ]
        if len(raw_dependencies) != len(set(raw_dependencies)):
            issues.append(
                LintIssue(
                    name,
                    "error",
                    "duplicate-dependency",
                    "recall_graph.depends_on contains duplicate source references",
                )
            )
    for dependency in graph_dependencies:
        if dependency == name:
            issues.append(
                LintIssue(name, "error", "self-dependency", "a source cannot depend on itself")
            )
        elif dependency not in sources:
            issues.append(
                LintIssue(
                    name,
                    "error",
                    "dangling-dependency",
                    f"dependency {dependency!r} does not match an exact canonical source",
                )
            )
    return list(graph_dependencies)


class _SupersedesEdges:
    """The `supersedes:` checks, and the edges they resolve for the cycle search."""

    def __init__(
        self, name_count: Mapping[str, int], keys: Mapping[str, str],
        index: _supersession.ReferenceIndex,
    ) -> None:
        self.name_count = name_count
        self.keys = keys
        self.index = index
        self.superseded_names: set[str] = set()
        # superseded basename -> ALL files claiming to supersede it (a single-valued map would
        # drop edges on fan-in and could hide a declared cycle behind a third superseder)
        self.superseders: dict[str, list[str]] = {}

    def lint(self, f: Path, name: str, meta: Mapping[str, object], issues: list[LintIssue]) -> None:
        """Check every reference `f` declares, and record the ones that resolve."""
        # Every declared reference is checked: the key may hold several, and a reader that
        # took only a str skipped every check, the cycle search included, for a memo that
        # declared two.
        for written in supersedes_targets(meta.get("supersedes")):
            # Normalise before MATCHING, but keep what the author wrote for the MESSAGE: a
            # diagnostic that echoes a normalised form the user never typed is harder to act
            # on. The real corpus writes wikilink brackets and omits the extension, and
            # comparing verbatim reported every one of its edges as dangling.
            target = supersedes_key(written)
            status, found = self.index.match(written, name)
            # A reference to this very file, by search's rule: `notes` written in `a/notes.md`
            # names `b/notes.md` when that is the only other memo so named, never itself.
            if status == "self" or (target == supersedes_key(f.name) and not found):
                issues.append(
                    LintIssue(name, "error", "self-supersedes",
                              "a document cannot supersede itself")
                )
            elif target not in self.name_count:
                issues.append(
                    LintIssue(name, "error", "dangling-supersedes",
                              f"supersedes {written!r}, which does not exist in the corpus — "
                              f"the chain breaks here")
                )
            else:
                # A shared basename is ambiguous only when the reference does not name the
                # folder: `a/notes.md` names one file to search (`index.match`), and
                # calling it an error made "lint clean" and "what search does" disagree.
                if self.name_count[target] > 1 and status == "ambiguous":
                    issues.append(
                        LintIssue(name, "error", "ambiguous-supersedes-target",
                                  f"supersedes {written!r}, but {self.name_count[target]} files "
                                  f"share that basename — the reference cannot be resolved "
                                  f"unambiguously; write it with the folder of the one meant")
                    )
                if status == "resolved":
                    predecessor = found[0]
                    self.superseded_names.add(predecessor)
                    self.superseders.setdefault(self.keys[predecessor], []).append(self.keys[name])


def _cycle_issues(
    superseders: dict[str, list[str]], dependency_graph: dict[str, list[str]]
) -> list[LintIssue]:
    """A supersession cycle, then a dependency cycle, each reported on its first member."""
    issues: list[LintIssue] = []
    for members in _find_cycles(superseders):
        issues.append(
            LintIssue(min(members), "error", "supersession-cycle",
                      "supersession chain forms a cycle: " + " -> ".join(sorted(members)))
        )

    for members in _find_cycles(dependency_graph):
        issues.append(
            LintIssue(
                min(members),
                "error",
                "dependency-cycle",
                "dependency graph forms a cycle: " + " -> ".join(sorted(members)),
            )
        )
    return issues


def _version_sibling_issues(readable: list[Path], superseded_files: set[Path]) -> list[LintIssue]:
    """`x_v1.md` and `x_v2.md` with no edge into the older one."""
    issues: list[LintIssue] = []
    # group version siblings by (stem, parsed int) — reconstructing "stem_v{n+1}" as a string
    # missed zero-padded series (x_v01/x_v02) and non-contiguous ones (x_v1/x_v3) entirely
    by_stem: dict[tuple[str, str], list[tuple[int, Path]]] = {}
    for f in readable:
        m = _VERSION_STEM.match(f.stem)
        if m:
            by_stem.setdefault((m["stem"], f.suffix), []).append((int(m["num"]), f))
    for versions in by_stem.values():
        versions.sort(key=lambda t: t[0])
        for (older_version, older), (newer_version, newer) in zip(versions, versions[1:]):
            if older_version < newer_version and older not in superseded_files:
                issues.append(
                    LintIssue(newer.name, "warning", "version-sibling-unlinked",
                              f"{newer.name} looks like the successor of {older.name} but no "
                              f"file declares `supersedes: {older.name}` — retrieval will "
                              f"keep serving both as valid")
                )
    return issues


def _closure_marker_issues(
    readable: list[Path], rel: Mapping[Path, str], metas: Mapping[str, Mapping[str, object]],
    bodies: Mapping[str, str], superseded_files: set[Path],
) -> list[LintIssue]:
    """A body that states a supersession in prose while its frontmatter declares none."""
    issues: list[LintIssue] = []
    for f in readable:
        meta = metas[rel[f]]
        declares_relation = (
            "supersedes" in meta or "valid_until" in meta
            or f in superseded_files
        )
        if declares_relation:
            continue
        hit = closure_marker_naming_a_memo(prose_only(bodies[rel[f]]))
        if hit:
            issues.append(
                LintIssue(rel[f], "warning", "closure-marker-unlinked",
                          f"body says {hit.group(0)!r} in a sentence that names another memo, "
                          f"but the frontmatter declares no supersession edge or validity "
                          f"window — the relation exists only in prose, where retrieval cannot "
                          f"act on it")
            )
    return issues
