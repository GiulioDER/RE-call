"""Compare the checker’s runtime import graph at two committed revisions."""

from __future__ import annotations

import os
import subprocess
import tomllib
from collections import defaultdict, deque
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

from architecture_map import (
    ROOT_PACKAGES,
    _build_graph,
    layer_problems,
    lazy_facade_uses,
    load_layer_policy,
    module_source,
    runtime_cycle,
)
from feature_map import which
from grimp.exceptions import SourceSyntaxError

POLICY = "docs/architecture_layers.toml"
FEATURES = "docs/feature_map.toml"
SNAPSHOT_PATHS = (*ROOT_PACKAGES, POLICY, FEATURES)
WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", *(f"{prefix}{n}" for prefix in ("COM", "LPT") for n in "123456789¹²³")}

Edge = tuple[str, str]
ImportPath = tuple[str, ...]


class ComparisonError(ValueError):
    """A comparison could not be completed from the local Git objects."""


@dataclass(frozen=True)
class Revision:
    sources: dict[str, str]
    imports: dict[Edge, set[int]]
    ranks: dict[str, float]
    violations: dict[Edge, str]
    cycle: str | None
    features: list[dict[str, Any]]

    def evidence(self, edge: Edge) -> str:
        path = self.sources[edge[0]]
        return ", ".join(f"`{path}:{line}`" for line in sorted(self.imports[edge]))


def _git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0"}
    result = subprocess.run(
        ["git", *args], cwd=repo, input=stdin, capture_output=True, env=env, check=False,
    )
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        raise ComparisonError(detail or f"git {args[0]} failed. Check that the local history is available.")
    return result.stdout


def _snapshot_files(repo: Path, commit: str) -> dict[str, bytes]:
    listing = _git(repo, "ls-tree", "-r", "-z", commit, "--", *SNAPSHOT_PATHS)
    entries: list[tuple[str, bytes]] = []
    for row in listing.split(b"\0")[:-1]:
        metadata, raw_path = row.split(b"\t", 1)
        path = os.fsdecode(raw_path)
        if path not in (POLICY, FEATURES) and not path.endswith(".py"):
            continue
        mode, kind, oid = metadata.split()
        parts = PurePosixPath(path).with_suffix("").parts
        if (
            kind != b"blob" or mode not in {b"100644", b"100755"}
            or any(not part.isidentifier() or part.upper() in WINDOWS_DEVICES for part in parts)
        ):
            raise ComparisonError(f"Unsupported source path in {commit}: {path!r}")
        entries.append((path, oid))

    batch = b"".join(oid + b"\n" for _, oid in entries)
    blobs = BytesIO(_git(repo, "cat-file", "--batch", stdin=batch))
    files = {}
    for path, oid in entries:
        header = blobs.readline().split()
        if len(header) != 3 or header[:2] != [oid, b"blob"]:
            raise ComparisonError(f"Git blob unavailable in {commit}: {path!r}")
        size = int(header[2])
        content = blobs.read(size)
        if len(content) != size or blobs.read(1) != b"\n":
            raise ComparisonError(f"Incomplete Git blob in {commit}: {path!r}")
        files[path] = content
    return files


def _revision(repo: Path, commit: str) -> Revision:
    files = _snapshot_files(repo, commit)
    required = {f"{package}/__init__.py" for package in ROOT_PACKAGES} | {POLICY, FEATURES}
    if missing := sorted(required - files.keys()):
        raise ComparisonError(f"{commit} lacks the architecture inputs: {', '.join(missing)}")
    try:
        with TemporaryDirectory(prefix="recall-architecture-") as directory:
            root = Path(directory)
            for name, content in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            return _scan(root)
    except (OSError, KeyError, ValueError, SyntaxError, SourceSyntaxError) as exc:
        raise ComparisonError(f"Could not analyze {commit}: {exc}") from exc


def _scan(root: Path) -> Revision:
    graph = _build_graph(ROOT_PACKAGES, runtime_only=True, root=root)
    policy = load_layer_policy(root / POLICY)
    sources = {module: module_source(root, module).relative_to(root).as_posix() for module in graph.modules}
    imports: dict[Edge, set[int]] = {}
    for source in sorted(graph.modules):
        for target in sorted(graph.find_modules_directly_imported_by(source)):
            imports[source, target] = {
                detail["line_number"] for detail in graph.get_import_details(importer=source, imported=target)
            }
    for source, target, line in lazy_facade_uses(graph, root):
        imports.setdefault((source, target), set()).add(line)
    violations = {}
    for edge in imports:
        if problems := layer_problems(set(), (edge,), policy):
            violations[edge] = problems[0]
    with (root / FEATURES).open("rb") as feature_map:
        features = tomllib.load(feature_map)["feature"]
    return Revision(sources, imports, policy.ranks, violations, runtime_cycle(imports), features)


def _reverse_paths(snapshot: Revision, starts: set[str]) -> dict[str, ImportPath]:
    callers: dict[str, list[str]] = defaultdict(list)
    for source, target in sorted(snapshot.imports):
        callers[target].append(source)
    paths = {module: (module,) for module in sorted(starts)}
    queue = deque(paths)
    while queue:
        target = queue.popleft()
        for source in callers[target]:
            if source not in paths:
                paths[source] = (source, *paths[target])
                queue.append(source)
    return paths


def _impact(snapshot: Revision, changed: set[str], importers: set[str]) -> dict[tuple[str, bool], str]:
    starts = {module for module, path in snapshot.sources.items() if path in changed or module in importers}
    features = {}
    for module, path in _reverse_paths(snapshot, starts).items():
        for feature in which(snapshot.features, snapshot.sources[module]):
            key = feature["id"], len(path) > 1
            if key not in features:
                name = feature["name"]
                recipe = feature["verify"]
                chain = " -> ".join(path)
                features[key] = f"- {name}, `{chain}`. Verify with `{recipe}`."
    return features


def _changes(before: Revision, after: Revision) -> list[str]:
    added = after.imports.keys() - before.imports.keys()
    removed = before.imports.keys() - after.imports.keys()
    lines = ["## Runtime imports", ""]
    for title, snapshot, edges in (("Added", after, added), ("Removed", before, removed)):
        lines += [
            f"- {title} `{source} -> {target}` ({snapshot.evidence((source, target))})"
            for source, target in sorted(edges)
        ]
    return lines if added or removed else [*lines, "No runtime import changes."]


def _policy_changes(before: Revision, after: Revision) -> list[str]:
    lines = []
    for module in sorted(before.sources.keys() & after.sources.keys()):
        old, new = before.ranks.get(module), after.ranks.get(module)
        if old != new:
            lines.append(f"- Layer for `{module}` changed from {old!s} to {new!s}.")
    for edge in sorted(before.violations.keys() | after.violations.keys()):
        old_violation, new_violation = before.violations.get(edge), after.violations.get(edge)
        if old_violation == new_violation:
            continue
        cause = "policy change" if edge in before.imports and edge in after.imports else "import change"
        if old_violation:
            lines.append(f"- Previous violation ({cause}): {old_violation} ({before.evidence(edge)})")
        if new_violation:
            lines.append(f"- Head violation ({cause}): {new_violation} ({after.evidence(edge)})")
    for module in sorted((after.sources.keys() - after.ranks.keys()) - (before.sources.keys() - before.ranks.keys())):
        lines.append(f"- Head module `{module}` has no architecture layer (`{after.sources[module]}`).")
    if before.cycle != after.cycle:
        if before.cycle:
            lines.append(f"- Base cycle check: {before.cycle}")
        if after.cycle:
            lines.append(f"- Head cycle check: {after.cycle}")
    return ["## Layer and cycle changes", "", *(lines or ["No layer or cycle changes."])]


def _feature_changes(before: Revision, after: Revision, changed: set[str]) -> list[str]:
    edge_changes = before.imports.keys() ^ after.imports.keys()
    importers = {source for source, _ in edge_changes}
    head_impact = _impact(after, changed, importers)
    base_impact = _impact(before, changed, importers)
    lines = ["## Affected features", ""]
    keys = sorted(base_impact.keys() | head_impact.keys())
    if not keys:
        return [*lines, "No affected features found in the static graph."]
    for indirect, heading in ((False, "Changed modules"), (True, "Reverse import paths")):
        paths = [
            head_impact[key] if key in head_impact else f"{base_impact[key]} Base path."
            for key in keys if key[1] == indirect
        ]
        if paths:
            lines.extend([f"### {heading}", "", *paths, ""])
    return lines


def compare(repo: Path, base: str, head: str, *, direct: bool) -> str:
    base_commit = _git(repo, "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").decode().strip()
    head_commit = _git(repo, "rev-parse", "--verify", "--end-of-options", f"{head}^{{commit}}").decode().strip()
    start = base_commit if direct else _git(repo, "merge-base", base_commit, head_commit).decode().strip()
    before = _revision(repo, start)
    after = before if start == head_commit else _revision(repo, head_commit)
    paths = _git(repo, "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", start, head_commit, "--", *ROOT_PACKAGES)
    changed = {os.fsdecode(path) for path in paths.split(b"\0") if path}
    baseline = "Base" if direct else "Merge base"
    return "\n".join([
        "# Architecture comparison", "",
        f"- {baseline} `{start}`" + (f" (requested base `{base_commit}`)" if start != base_commit else ""),
        f"- Head `{head_commit}`", "",
        "Impact paths show static runtime imports, from the importer to the changed module.",
        "Verification recipes are suggestions.", "",
        *_changes(before, after), "",
        *_policy_changes(before, after), "",
        *_feature_changes(before, after, changed),
    ])
