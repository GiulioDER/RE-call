"""The memory graph behind the dashboard: every readable memo a node, every link an edge.

Nodes and links come from the files alone, so the picture is of the memos a person edits, not of a
database generation. Pending edges come from the review queue, which also reads agent reports from
the corpus database when one is connected (`database_reports`); each of those is mapped onto, and
quote-checked against, these files first. A reference of any kind to a memo that cannot be read
draws nothing. Three kinds of edge:

* `supersedes`: the frontmatter declaration, resolved the way `recall rewrite` resolves it (a name
  that matches no memo, or more than one, draws nothing);
* `link`: a `[[wiki link]]` or a relative markdown link to another memo in the corpus;
* `pending`: a claim waiting in the review queue (an agent report or a cached arbiter proposal).

A node's state: `invalid_metadata` when search cannot read its validity dates (ahead of
everything, as the trust gate ranks it), `superseded` when a memo declares it replaced, `expired`
when its `valid_until` has passed, `not_yet_valid` before its `valid_from`, `pending` when a queued
claim would supersede it, else `current`. Titles and
descriptions are read for display only and never decide anything.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recall.confinement import anchored, within
from recall.application.memo_review import QueueItem, build_queue, memo_files
from recall.document import parse_document
from recall.frontmatter import encodable_name, supersedes_key, supersedes_targets, validity_bounds
from recall.lint import LintIssue, lint_corpus

#: A memo linking to at least this many others is an index page. It is kept, but flagged so the
#: page can hide it: one hub joined to every memo pulls the whole picture into a single knot.
HUB_OUT_LINKS = 40
MAX_DESCRIPTION = 280

_WIKI = re.compile(r"\[\[([^\[\]|#]+)(?:[#|][^\[\]]*)?\]\]")
_MD_LINK = re.compile(r"\]\(([^\[\])\s]+?\.md)(?:#[^\[\])\n]*)?\)")
_HEADING = re.compile(r"^#[ \t]+([^\r\n]*)$", re.M)
_FRONT = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*\n", re.S)
_DESCRIPTION = re.compile(r"^description:[ \t]*([^\r\n]*)$", re.M)
_MODIFIED = re.compile(r"^[ \t]*modified:[ \t]*['\"]?(\d{4}-\d{2}-\d{2})", re.M)
_FILE_DAY = re.compile(r"(?:^|/)(\d{4}-\d{2}-\d{2})")
MAX_ISSUE_MESSAGE = 240


def _born(text: str, name: str, path: Path) -> str:
    """The day a memo is dated, for time travel: its `modified:` stamp, else a date in its file name,
    else the file's own modification day. Display and filtering only; nothing is decided by it."""
    front = _FRONT.match(text.replace("\r\n", "\n"))
    if front:
        stamp = _MODIFIED.search(front.group(1))
        if stamp:
            return stamp.group(1)
    day = _FILE_DAY.search(name)
    if day:
        return day.group(1)
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).date().isoformat()


def _display(text: str, stem: str) -> tuple[str, str]:
    """Title and description for display only: a top-level heading, else the file stem."""
    front = _FRONT.match(text)
    description = ""
    if front:
        found = _DESCRIPTION.search(front.group(1))
        if found:
            description = found.group(1).strip().strip("\"'")
    body = text[front.end() :] if front else text
    heading = _HEADING.search(body)
    title = heading.group(1).strip() if heading else stem
    return title[:160], description[:MAX_DESCRIPTION]


def _validity_state(meta: dict[str, object], now: datetime) -> tuple[str, datetime | None, datetime | None]:
    """A memo's state from its validity dates alone, with the bounds it was read from."""
    state = "current"
    start = end = None
    try:
        start, end = validity_bounds(meta)
        if end is not None and end < now:
            state = "expired"
        elif start is not None and start > now:
            state = "not_yet_valid"  # as search and the corpus graph say: not in force yet
    except ValueError:
        # Search refuses a memo whose dates it cannot read, ahead of supersession
        # (`recall.trust_gate`), and so does the corpus graph; this graph says the same.
        state = "invalid_metadata"
    return state, start, end


def _mark_degree_hubs_and_isolated(nodes: dict[str, dict[str, Any]], edges: list[dict[str, str]]) -> None:
    """Set each node's `degree`, `hub` and `isolated` from the edges."""
    out_links: dict[str, int] = {}
    degree: dict[str, int] = {}
    for edge in edges:
        degree[edge["source"]] = degree.get(edge["source"], 0) + 1
        degree[edge["target"]] = degree.get(edge["target"], 0) + 1
        if edge["kind"] == "link":
            out_links[edge["source"]] = out_links.get(edge["source"], 0) + 1
    for name, node in nodes.items():
        node["degree"] = degree.get(name, 0)
        node["hub"] = out_links.get(name, 0) >= HUB_OUT_LINKS
    # Isolated: nothing but index pages connects to it. A memo only an index lists is one nobody
    # links to while working, which is the orphan worth showing.
    connected: set[str] = set()
    for edge in edges:
        if not nodes[edge["source"]]["hub"] and not nodes[edge["target"]]["hub"]:
            connected.update((edge["source"], edge["target"]))
    for name, node in nodes.items():
        node["isolated"] = not node["hub"] and name not in connected


def _graph_counts(
    nodes: dict[str, dict[str, Any]], edges: list[dict[str, str]], unreadable: list[dict[str, str]]
) -> dict[str, int]:
    """The page's counts, in the order it receives them."""
    counts: dict[str, int] = {"memos": len(nodes), "edges": len(edges)}
    counts["issues"] = sum(len(node["issues"]) for node in nodes.values()) + len(unreadable)
    counts["isolated"] = sum(1 for node in nodes.values() if node["isolated"])
    for state_name in ("current", "superseded", "expired", "not_yet_valid", "pending", "invalid_metadata"):
        counts[state_name] = sum(1 for node in nodes.values() if node["state"] == state_name)
    for kind in ("supersedes", "link", "pending"):
        counts[kind] = sum(1 for edge in edges if edge["kind"] == kind)
    counts["hubs"] = sum(1 for node in nodes.values() if node["hub"])
    return counts


class _Edges:
    """The edges drawn so far: each one once, and none from a memo to itself."""

    def __init__(self) -> None:
        self.drawn: list[dict[str, str]] = []
        self._seen: set[tuple[str, str, str]] = set()

    def add(self, source: str, target: str, kind: str) -> None:
        key = (source, target, kind)
        if source != target and key not in self._seen:
            self._seen.add(key)
            self.drawn.append({"source": source, "target": target, "kind": kind})


def _memo_node(name: str, text: str, meta: dict[str, object], *, stem: str, born: str, now: datetime) -> dict[str, Any]:
    title, description = _display(text, stem)
    state, start, end = _validity_state(meta, now)
    return {
        "id": name,
        "title": title,
        "description": description,
        "type": str(meta.get("type") or ""),
        "state": state,
        "born": born,
        "valid_from": start.date().isoformat() if start else None,
        "valid_until": end.date().isoformat() if end else None,
        "folder": name.split("/", 1)[0] if "/" in name else "",
        "issues": [],
    }


def _memo_references(
    root: Path, path: Path, text: str, meta: dict[str, object], names: Collection[str], resolve: Callable[[str], str | None]
) -> Iterator[tuple[str, str]]:
    """The memos the one at `path` names, each with the kind of edge to it."""
    for target in supersedes_targets(meta.get("supersedes")):
        resolved = resolve(target)
        if resolved is not None:
            yield resolved, "supersedes"
    for match in _WIKI.finditer(text):
        resolved = resolve(match.group(1))
        if resolved is not None:
            yield resolved, "link"
    for match in _MD_LINK.finditer(text):
        if anchored(match.group(1)):
            continue  # never resolve a UNC or absolute target: see `anchored`
        candidate = within(root, path.parent / match.group(1))
        if candidate is not None:
            relative = candidate.relative_to(root).as_posix()
            if relative in names:
                yield relative, "link"


def _read_memos(root: Path, now: datetime, edges: _Edges) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    """A node for every readable memo under `root`, and an issue for every one that is there but cannot be read.

    Draws the readable memos each one names into `edges`.
    """
    files = memo_files(root)
    # Stand-ins for names that are not UTF-8, as the editor uses: a raw surrogate breaks the page encode.
    names = [encodable_name(path.relative_to(root).as_posix()) for path in files]
    by_key: dict[str, list[str]] = {}
    for name in names:
        by_key.setdefault(supersedes_key(Path(name).name), []).append(name)

    def resolve(reference: str) -> str | None:
        matches = by_key.get(supersedes_key(reference.strip()), [])
        return matches[0] if len(matches) == 1 else None

    known = frozenset(names)
    nodes: dict[str, dict[str, Any]] = {}
    unreadable: list[dict[str, str]] = []
    references: list[tuple[str, str, str]] = []
    for path, name in zip(files, names, strict=True):
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            born = _born(text, name, path)
        except FileNotFoundError:
            continue  # gone since the listing
        except OSError as exc:
            message = str(exc)[:MAX_ISSUE_MESSAGE]
            unreadable.append({"file": name, "code": "unreadable-file", "level": "error", "message": message})
            continue
        meta = parse_document(text).meta
        nodes[name] = _memo_node(name, text, meta, stem=path.stem, born=born, now=now)
        references += ((name, target, kind) for target, kind in _memo_references(root, path, text, meta, known, resolve))
    for source, target, kind in references:
        if target in nodes:
            edges.add(source, target, kind)
    return nodes, unreadable


def _draw_queued_claims(items: Iterable[QueueItem], nodes: Mapping[str, object], edges: _Edges) -> list[QueueItem]:
    """Draw the queued claims whose two memos are both here, and return them."""
    drawn = [item for item in items if item.stale in nodes and item.replacing in nodes]
    for item in drawn:
        edges.add(item.replacing, item.stale, "pending")
    return drawn


def _mark_replaced(nodes: dict[str, dict[str, Any]], edges: list[dict[str, str]], claims: Iterable[QueueItem]) -> None:
    """Set the state of each memo another one supersedes, then of each a queued claim would."""
    for edge in edges:
        if edge["kind"] == "supersedes" and nodes[edge["target"]]["state"] != "invalid_metadata":
            nodes[edge["target"]]["state"] = "superseded"
    for claim in claims:
        if nodes[claim.stale]["state"] == "current":
            nodes[claim.stale]["state"] = "pending"
            nodes[claim.stale]["claim"] = claim.claim


def _attach_issues(root: Path, nodes: dict[str, dict[str, Any]], issues: list[LintIssue], *, lint: bool) -> None:
    """Attach issues to graph nodes, omitting dismissed closure findings when lint is enabled."""
    from recall.dashboard.triage import CODE as CLOSURE_CODE, closure_findings

    silenced = {f.file for f in closure_findings(root, issues) if f.dismissed} if lint else set()
    for issue in issues:
        if issue.code == CLOSURE_CODE and issue.file in silenced:
            continue
        flagged = nodes.get(issue.file)
        if flagged is not None:
            flagged["issues"].append(
                {"code": issue.code, "level": issue.level, "message": issue.message[:MAX_ISSUE_MESSAGE]}
            )


def build_graph(
    root: Path,
    *,
    today: datetime | None = None,
    include_queue: bool = True,
    database_reports: Callable[[], Sequence[Mapping[str, object]]] | None = None,
    lint: bool = True,
    issues: list[LintIssue] | None = None,
) -> dict[str, Any]:
    """Nodes, edges and counts for the page, as plain JSON-ready data.

    `lint=False` skips `recall lint`, the slow part, for a caller that needs only nodes and edges
    (the memo reader); every node's `issues` is then empty. `unreadable` holds an issue for
    each memo that is there but cannot be read, which has no node; `counts["issues"]` includes them.
    """
    root = root.resolve()
    drawing = _Edges()
    nodes, unreadable = _read_memos(root, today or datetime.now(UTC), drawing)
    queue_notes: tuple[str, ...] = ()
    claims: list[QueueItem] = []
    if include_queue:
        queue = build_queue(root, database_reports=database_reports)
        queue_notes = queue.notes
        claims = _draw_queued_claims(queue.items, nodes, drawing)
    edges = drawing.drawn
    _mark_replaced(nodes, edges, claims)
    _mark_degree_hubs_and_isolated(nodes, edges)
    if issues is None:  # a caller that also needs the issues lints once and passes them
        issues = lint_corpus(root) if lint else []
    _attach_issues(root, nodes, issues, lint=lint)
    return {
        "nodes": list(nodes.values()), "edges": edges, "counts": _graph_counts(nodes, edges, unreadable),
        "unreadable": unreadable, "notes": list(queue_notes),
    }
