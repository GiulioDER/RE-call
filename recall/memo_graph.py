"""Read authored memo relationships and check edits for cycles."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

from recall import confinement
from recall import supersession as _supersession
from recall.document import parse_document
from recall.frontmatter import supersedes_key, supersedes_targets
from recall.index_discovery import DEFAULT_MEMO_GLOB as DEFAULT_GLOB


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
