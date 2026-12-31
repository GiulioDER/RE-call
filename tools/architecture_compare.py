"""Compare the checker’s runtime import graph at two committed revisions."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from unicodedata import normalize

from architecture_map import (
    ROOT_PACKAGES,
    _build_graph,
    layer_problems,
    lazy_facade_uses,
    load_layer_policy,
    module_source,
    package_root,
    runtime_cycle,
)
from feature_map import CLAIMS, which
from grimp.exceptions import SourceSyntaxError

POLICY = "docs/architecture_layers.toml"
FEATURES = "docs/feature_map.toml"
SNAPSHOT_PATHS = (*ROOT_PACKAGES, POLICY, FEATURES)
WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", *(f"{prefix}{n}" for prefix in ("COM", "LPT") for n in "123456789¹²³")}

REPORT_TEXT_ESCAPES = str.maketrans({
    "&": "&amp;",
    "<": "&lt;",
    **{char: f"\\{char}" for char in "\\`*_[]~"},
})

Edge = tuple[str, str]
ImportPath = tuple[str, ...]


class ComparisonError(ValueError):
    """A comparison could not be completed from the local Git objects."""


class _GitCommandError(ComparisonError):
    def __init__(self, message: str, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode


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


def _windows_git_executable(repo: Path) -> str:
    checkout = repo.resolve()
    current_directory = Path.cwd().resolve()
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        directory = Path(entry)
        if not directory.is_absolute() or directory == current_directory or directory.is_relative_to(checkout):
            continue
        executable = directory / "git.exe"
        try:
            if not executable.is_file():
                continue
            resolved_directory = directory.resolve()
            if resolved_directory == current_directory or resolved_directory.is_relative_to(checkout):
                continue
            executable = executable.resolve()
        except PermissionError:
            continue
        if executable.parent != current_directory and not executable.is_relative_to(checkout):
            return str(executable)
    raise ComparisonError("Cannot find Git. Install Git or add the Git installation directory to PATH.")


def _git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    executable = _windows_git_executable(repo) if sys.platform == "win32" else "git"
    env = {
        **os.environ,
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_ALLOW_PROTOCOL": "",
    }
    result = subprocess.run(
        [executable, *args], cwd=repo, input=stdin, capture_output=True, env=env, check=False,
    )
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        message = detail or f"git {args[0]} failed. Check that the local history is available."
        raise _GitCommandError(message, result.returncode)
    return result.stdout


def _resolve_commit(repo: Path, role: str, revision: str) -> str:
    try:
        return _git(repo, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()
    except _GitCommandError as exc:
        detail = " ".join(str(exc).splitlines())
        raise ComparisonError(f"Cannot resolve {role} revision {revision!r}: {detail}") from exc


def _merge_base(repo: Path, base: str, head: str, base_commit: str, head_commit: str) -> str:
    try:
        return _git(repo, "merge-base", base_commit, head_commit).decode().strip()
    except _GitCommandError as exc:
        if exc.returncode != 1:
            detail = " ".join(str(exc).splitlines())
            raise ComparisonError(f"Cannot find a merge base for {base!r} and {head!r}: {detail}") from exc

    message = f"No common ancestor for {base!r} and {head!r}"
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == b"true":
        raise ComparisonError(f"{message} in the available shallow history. Deepen the local history or use --direct.")
    raise ComparisonError(f"{message}. Use --direct to compare unrelated revisions.")


def _snapshot_files(repo: Path, commit: str) -> dict[str, memoryview]:
    listing = _git(repo, "ls-tree", "-r", "-z", commit, "--", *SNAPSHOT_PATHS)
    entries: list[tuple[str, bytes]] = []
    prefixes: dict[tuple[str, ...], tuple[tuple[str, ...], str]] = {}
    for row in listing.split(b"\0")[:-1]:
        metadata, raw_path = row.split(b"\t", 1)
        path = os.fsdecode(raw_path)
        if path in ROOT_PACKAGES:
            raise ComparisonError(f"Unsupported package root in {commit}: {path!r}")
        if path not in (POLICY, FEATURES) and not path.endswith(".py"):
            continue
        mode, kind, oid = metadata.split()
        source = PurePosixPath(path)
        parts = source.with_suffix("").parts
        if (
            kind != b"blob" or mode not in {b"100644", b"100755"}
            or any(not part.isidentifier() or part.upper() in WINDOWS_DEVICES for part in parts)
        ):
            raise ComparisonError(f"Unsupported source path in {commit}: {path!r}")
        names = source.parts
        folded = tuple(normalize("NFD", normalize("NFD", name).casefold()) for name in names)
        for end in range(1, len(names) + 1):
            prefix = names[:end]
            previous, previous_path = prefixes.setdefault(folded[:end], (prefix, path))
            if previous != prefix:
                raise ComparisonError(
                    f"Conflicting snapshot paths in {commit}: {previous_path!a} and {path!a}",
                )
        entries.append((path, oid))

    batch = b"".join(oid + b"\n" for _, oid in entries)
    output = _git(repo, "cat-file", "--batch", stdin=batch)
    blobs = memoryview(output)
    max_size_digits = len(str(len(output)))
    files: dict[str, memoryview] = {}
    offset = 0
    for path, oid in entries:
        header_limit = offset + len(oid) + len(b" blob ") + max_size_digits + 1
        header_end = output.find(b"\n", offset, header_limit)
        if header_end == -1:
            raise ComparisonError(f"Incomplete Git blob in {commit}: {path!r}")
        header = output[offset:header_end].split()
        if len(header) != 3 or header[:2] != [oid, b"blob"] or not header[2].isdigit():
            raise ComparisonError(f"Git blob unavailable in {commit}: {path!r}")
        start = header_end + 1
        end = start + int(header[2])
        if not output.startswith(b"\n", end):
            raise ComparisonError(f"Incomplete Git blob in {commit}: {path!r}")
        content = blobs[start:end]
        files[path] = content
        offset = end + 1
    if offset != len(output):
        raise ComparisonError(f"Unexpected data after Git blobs in {commit}")
    return files


def _revision(repo: Path, commit: str) -> Revision:
    files = _snapshot_files(repo, commit)
    expected_sources = {path for path in files if path.endswith(".py")}
    python_roots = {path.partition("/")[0] for path in expected_sources}
    packages = tuple(package for package in ROOT_PACKAGES if package in python_roots)
    required = {f"{package}/__init__.py" for package in packages} | {POLICY, FEATURES}
    if missing := sorted(required - files.keys()):
        raise ComparisonError(f"{commit} lacks the architecture inputs: {', '.join(missing)}")
    if not packages:
        raise ComparisonError(f"{commit} has no maintained Python package roots")
    try:
        with TemporaryDirectory(prefix="recall-architecture-") as directory:
            root = Path(directory)
            for name, content in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            revision = _scan(root, packages)
        if missing_sources := sorted(expected_sources.difference(revision.sources.values())):
            source_names = ", ".join(ascii(source) for source in missing_sources)
            raise ComparisonError(f"Python sources missing from the scanned revision graph: {source_names}")
        return revision
    except (OSError, KeyError, ValueError, SyntaxError, SourceSyntaxError) as exc:
        raise ComparisonError(f"Could not analyze {commit}: {exc}") from exc


def _validate_historical_features(features: object) -> list[dict[str, Any]]:
    if not isinstance(features, list):
        raise ValueError(f"{FEATURES} feature field must be a list of tables")
    for number, feature in enumerate(features, 1):
        entry = f"{FEATURES} feature entry {number}"
        if not isinstance(feature, dict):
            raise ValueError(f"{entry} must be a table")
        for field in ("id", "name", "verify"):
            value = feature.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{entry} requires a nonempty string for {field!r}")
        for field in CLAIMS:
            claims = feature.get(field, [])
            if not isinstance(claims, list) or not all(isinstance(claim, str) for claim in claims):
                raise ValueError(f"{entry} requires a list of strings for {field!r}")
    return features


def _scan(root: Path, packages: tuple[str, ...]) -> Revision:
    graph = _build_graph(packages, runtime_only=True, root=root)
    policy = load_layer_policy(root / POLICY)
    sources = {module: module_source(root, module).relative_to(root).as_posix() for module in graph.modules}
    imports: dict[Edge, set[int]] = {}
    for source in sorted(graph.modules):
        for target in sorted(graph.find_modules_directly_imported_by(source)):
            imports[source, target] = {
                detail["line_number"] for detail in graph.get_import_details(importer=source, imported=target)
            }
    if "recall" in packages:
        for source, target, line in sorted(lazy_facade_uses(graph, root)):
            if package_root(target) in ROOT_PACKAGES and target not in sources:
                raise ComparisonError(
                    f"Lazy target {target!a} is absent from the scanned revision graph at {sources[source]}:{line}",
                )
            imports.setdefault((source, target), set()).add(line)
    violations = {}
    for edge in imports:
        if problems := layer_problems(set(), (edge,), policy):
            violations[edge] = problems[0]
    with (root / FEATURES).open("rb") as feature_map:
        features = _validate_historical_features(tomllib.load(feature_map).get("feature"))
    return Revision(sources, imports, policy.ranks, violations, runtime_cycle(imports), features)


def _reverse_paths(snapshot: Revision, starts: set[str]) -> dict[str, ImportPath]:
    callers: dict[str, list[str]] = defaultdict(list)
    for source, target in sorted(snapshot.imports):
        callers[target].append(source)
    paths: dict[str, ImportPath] = {module: (module,) for module in sorted(starts)}
    queue = deque(paths)
    while queue:
        target = queue.popleft()
        for source in callers[target]:
            if source not in paths:
                paths[source] = (source, *paths[target])
                queue.append(source)
    return paths


def _single_line(value: str) -> str:
    text = " ".join(value.splitlines())
    return "".join(char if char.isprintable() else repr(char)[1:-1] for char in text)


def _report_text(value: str) -> str:
    text = _single_line(value).strip().translate(REPORT_TEXT_ESCAPES)
    if text.startswith(("#", ">", "+", "-")):
        return f"\\{text}"
    return re.sub(r"^([0-9]{1,9})([.)])(?= |$)", r"\1\\\2", text)


def _report_code(value: str) -> str:
    text = _single_line(value)
    if "`" not in text:
        return f"`{text}`"
    fence = "`" * (1 + max(map(len, re.findall(r"`+", text))))
    return f"{fence} {text} {fence}"


def _impact(snapshot: Revision, changed: set[str], importers: set[str]) -> dict[tuple[str, bool], str]:
    starts = {module for module, path in snapshot.sources.items() if path in changed or module in importers}
    features = {}
    for module, path in _reverse_paths(snapshot, starts).items():
        for feature in which(snapshot.features, snapshot.sources[module]):
            key = feature["id"], len(path) > 1
            if key not in features:
                name = _report_text(str(feature["name"]))
                recipe = _report_code(str(feature["verify"]))
                chain = " -> ".join(path)
                features[key] = f"- {name}, `{chain}`. Verify with {recipe}."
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
            lines.append(f"- Previous violation ({cause}): {_report_text(old_violation)} ({before.evidence(edge)})")
        if new_violation:
            lines.append(f"- Head violation ({cause}): {_report_text(new_violation)} ({after.evidence(edge)})")
    for module in sorted((after.sources.keys() - after.ranks.keys()) - (before.sources.keys() - before.ranks.keys())):
        lines.append(f"- Head module `{module}` has no architecture layer (`{after.sources[module]}`).")
    if before.cycle != after.cycle:
        if before.cycle:
            lines.append(f"- Base cycle check: {before.cycle}")
        if after.cycle:
            lines.append(f"- Head cycle check: {after.cycle}")
    return [
        "## Layer and cycle diagnostics", "",
        *(lines or ["No changes in layers or in the detected cycle diagnostic."]),
    ]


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
    base_commit = _resolve_commit(repo, "base", base)
    head_commit = _resolve_commit(repo, "head", head)
    start = base_commit if direct else _merge_base(repo, base, head, base_commit, head_commit)
    before = _revision(repo, start)
    paths = _git(
        repo, "diff", "--no-ext-diff", "--no-renames", "--ignore-submodules=none", "--name-only", "-z",
        start, head_commit, "--", *SNAPSHOT_PATHS,
    )
    changed_paths = {os.fsdecode(path) for path in paths.split(b"\0") if path}
    inputs_changed = any(path in SNAPSHOT_PATHS or path.endswith(".py") for path in changed_paths)
    after = _revision(repo, head_commit) if inputs_changed else before
    changed = {path for path in changed_paths if path.partition("/")[0] in ROOT_PACKAGES}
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
