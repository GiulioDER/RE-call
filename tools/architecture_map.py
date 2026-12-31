"""Generate a repeatable import map for the maintained RE-call packages."""

from __future__ import annotations

import argparse
import ast
import sys
import tomllib
from collections.abc import Iterable, Set
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from io import TextIOWrapper
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from grimp import ImportGraph

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

ROOT_PACKAGES = (
    "recall",
    "recall_mcp",
    "recall_agent",
    "recall_hooks",
    "recall_rules",
    "recall_interop",
    "recall_consistency",
)


def package_root(module: str) -> str:
    return module.split(".", 1)[0]


def _build_graph(
    packages: tuple[str, ...], *, runtime_only: bool = False, root: Path | None = None,
) -> ImportGraph:
    import grimp

    sys.path.insert(0, str(root or REPOSITORY_ROOT))
    try:
        # A persistent Grimp cache can retain modules removed from a checkout.
        return grimp.build_graph(*packages, cache_dir=None, exclude_type_checking_imports=runtime_only)
    finally:
        sys.path.pop(0)


def _facade_exports(root: Path) -> tuple[dict[str, str], list[str]]:
    path = root / "recall" / "__init__.py"
    lazy = public = None
    for node in ast.parse(path.read_bytes(), filename=str(path)).body:
        match node:
            case ast.AnnAssign(target=ast.Name(id="_LAZY_EXPORTS"), value=ast.Dict() as value):
                lazy = ast.literal_eval(value)
            case ast.Assign(
                targets=[ast.Name(id="__all__")],
                value=ast.Call(func=ast.Name(id="sorted"), args=[ast.List() as value]),
            ):
                public = ast.literal_eval(value)
    if lazy is None or public is None:
        raise ValueError(f"Cannot read the lazy exports or __all__ from {path}")
    return lazy, public


def module_source(root: Path, module: str) -> Path:
    path = root.joinpath(*module.split("."))
    package = path / "__init__.py"
    return package if package.is_file() else path.with_suffix(".py")


def lazy_facade_uses(runtime: ImportGraph, root: Path) -> Iterable[tuple[str, str, int]]:
    """Resolve named facade imports against the checkout without importing its package."""
    lazy, public = _facade_exports(root)
    for importer in runtime.find_modules_that_directly_import("recall"):
        path = module_source(root, importer)
        package = importer if path.name == "__init__.py" else importer.rpartition(".")[0]
        # Grimp has already left type-checking imports out of the runtime graph.
        lines = {
            entry["line_number"] for entry in runtime.get_import_details(importer=importer, imported="recall")
        }
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if not isinstance(node, ast.ImportFrom) or node.lineno not in lines:
                continue
            if resolve_name("." * node.level + (node.module or ""), package) != "recall":
                continue
            for alias in node.names:
                names = public if alias.name == "*" else [alias.name]
                yield from ((importer, lazy[name], node.lineno) for name in names if name in lazy)


def _lazy_facade_edges(runtime: ImportGraph) -> Iterable[tuple[str, str]]:
    return ((source, target) for source, target, _ in lazy_facade_uses(runtime, REPOSITORY_ROOT))


CHOOSE_A_RANK = (
    "To choose a rank: it must be at or above the rank of every module the new one imports, and at"
    " or below the rank of every module that imports it. Of the ranks that fit, take the one whose"
    " description in [layer_names] matches what the module does. If none fits, move the import, not"
    " the rank of an existing module. The ranks are:"
)


@dataclass(frozen=True)
class LayerPolicy:
    ranks: dict[str, float]
    names: dict[float, str]
    reviewed_imports: frozenset[tuple[str, str]]

    def label(self, rank: float) -> str:
        return f"{rank:g} {self.names[rank]}"


def _layer_names(raw: dict[str, dict[str, str]], used: Set[float]) -> dict[float, str]:
    names: dict[float, str] = {}
    for level, entry in raw.items():
        for field in ("name", "description"):
            if not entry.get(field, "").strip():
                raise ValueError(f"Architecture layer {level} has no {field}; fix: write it in [layer_names]")
        names[float(level)] = entry["name"]
    if unnamed := used - names.keys():
        ranks = ", ".join(f"{rank:g}" for rank in sorted(unnamed))
        raise ValueError(f"Architecture layers in use without a name: {ranks}; fix: add them to [layer_names]")
    if unused := names.keys() - used:
        ranks = ", ".join(f"{rank:g}" for rank in sorted(unused))
        raise ValueError(f"Named architecture layers that hold no module: {ranks}; fix: remove them from [layer_names]")
    return names


def load_layer_policy(path: Path) -> LayerPolicy:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    ranks: dict[str, float] = {}
    for level, modules in raw["layers"].items():
        for module in modules:
            if module in ranks:
                raise ValueError(f"{module} is assigned to more than one architecture layer")
            ranks[module] = float(level)
    return LayerPolicy(
        ranks=ranks,
        names=_layer_names(raw.get("layer_names", {}), set(ranks.values())),
        reviewed_imports=frozenset(
            (source, target)
            for source, target in (edge.split(" -> ") for edge in raw["reviewed_imports"])
        ),
    )


def layer_problems(
    modules: Set[str], edges: Iterable[tuple[str, str]], policy: LayerPolicy,
) -> list[str]:
    """Report unknown layers and imports that cross a checked boundary."""
    problems = [
        f"{module} has no architecture layer; fix: classify it in docs/architecture_layers.toml"
        for module in sorted(modules - policy.ranks.keys())
    ]
    if problems:
        problems.append(CHOOSE_A_RANK)
        problems.extend(f"  {policy.label(rank)}" for rank in sorted(policy.names))
    for source, target in sorted(edges):
        if (source, target) in policy.reviewed_imports:
            problems.append(f"Reviewed upward import restored: {source} -> {target}")
            continue
        source_rank = policy.ranks.get(source)
        target_rank = policy.ranks.get(target)
        if source_rank is not None and target_rank is not None and source_rank < target_rank:
            problems.append(
                f"Upward import: {source} ({policy.label(source_rank)})"
                f" imports {target} ({policy.label(target_rank)})"
            )
    return problems


def runtime_cycle(edges: Iterable[tuple[str, str]]) -> str | None:
    graph: TopologicalSorter[str] = TopologicalSorter()
    for importer, imported in sorted(edges):
        graph.add(imported, importer)
    try:
        graph.prepare()
    except CycleError as exc:
        cycle = " -> ".join(exc.args[1])
        return f"Runtime import cycle: {cycle}"
    return None


def build_map(packages: tuple[str, ...] = ROOT_PACKAGES) -> str:
    """Render the import map of ``packages``.

    The output depends only on the import graph, never on source bytes. A hash of the source used
    to be rendered here, which made every code change stale the committed map and made any two
    open code PRs conflict on that one line. Only a change to the graph should need a regenerate.
    """
    graph = _build_graph(packages)
    modules = sorted(graph.modules)

    fan_in = sorted(
        (
            (len(graph.find_upstream_modules(module)), module)
            for module in modules
        ),
        key=lambda item: (-item[0], item[1]),
    )
    direct_importers = sorted(
        (
            (len(graph.find_modules_directly_imported_by(module)), module)
            for module in modules
        ),
        key=lambda item: (-item[0], item[1]),
    )
    cross_edges = sorted(
        (
            module,
            imported,
        )
        for module in modules
        for imported in graph.find_modules_directly_imported_by(module)
        if package_root(module) != package_root(imported)
    )

    lines = [
        "# Generated Architecture Map",
        "",
        "This file is generated by `scripts/check`.",
        "It records static import evidence. Runtime plugin loading, reflection, and configuration",
        "driven edges may not appear here. Review the source and tests before treating an edge as a",
        "design violation.",
        "",
        "## Scope",
        "",
        f"Packages: {', '.join(f'`{name}`' for name in packages)}",
        f"Modules: {len(modules)}",
        f"Cross package edges: {len(cross_edges)}",
        "",
        "## Highest fan in modules",
        "",
        "| Upstream modules | Module |",
        "|---:|---|",
    ]
    lines.extend(
        f"| {count} | `{module}` |"
        for count, module in fan_in[:40]
    )

    lines.extend(
        [
            "",
            "## Modules with the most direct imports",
            "",
            "| Direct imports | Module |",
            "|---:|---|",
        ]
    )
    lines.extend(
        f"| {count} | `{module}` |"
        for count, module in direct_importers[:40]
    )

    lines.extend(
        [
            "",
            "## Cross package edges",
            "",
            "These edges are the first review queue for ownership and dependency direction.",
            "They are observations, not automatic failures.",
            "",
            "| Importer | Imported module |",
            "|---|---|",
        ]
    )
    lines.extend(f"| `{source}` | `{target}` |" for source, target in cross_edges)

    lines.extend(
        [
            "",
            "## Module inventory",
            "",
            "| Module | Direct imports | Upstream modules |",
            "|---|---:|---:|",
        ]
    )
    lines.extend(
        "| `{module}` | {direct} | {upstream} |".format(
            module=module,
            direct=len(graph.find_modules_directly_imported_by(module)),
            upstream=len(graph.find_upstream_modules(module)),
        )
        for module in modules
    )
    return "\n".join(lines) + "\n"


def _argument_parser(*, include_comparison: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group() if include_comparison else parser
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify the committed map is current without modifying it.",
    )
    if include_comparison:
        mode.add_argument(
            "--compare", nargs=2, metavar=("BASE", "HEAD"),
            help="Print a read-only architecture report from the merge base to HEAD.",
        )
        parser.add_argument(
            "--direct", action="store_true",
            help="With --compare, compare the two commits directly.",
        )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output Markdown path.",
    )
    return parser


def main() -> int:
    parser = _argument_parser(include_comparison=True)
    args = parser.parse_args()
    if args.compare:
        if args.output is not None:
            parser.error("--compare writes to stdout and cannot be used with --output")
        sys.dont_write_bytecode = True
        try:
            from architecture_compare import ComparisonError, compare
        except ModuleNotFoundError as exc:
            if exc.name != "grimp":
                raise
            print(
                'Architecture comparison requires Grimp. Run python -m pip install -e ".[analysis]"',
                file=sys.stderr,
            )
            return 2

        try:
            report = compare(REPOSITORY_ROOT, *args.compare, direct=args.direct)
        except ComparisonError as exc:
            parser.error(str(exc))
        if isinstance(sys.stdout, TextIOWrapper):
            sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        print(report)
        return 0
    if args.direct:
        parser.error("--direct requires --compare")
    args.output = args.output or Path("docs/ARCHITECTURE_MAP_GENERATED.md")
    runtime = _build_graph(ROOT_PACKAGES, runtime_only=True)
    edges = {
        (source, target)
        for source in runtime.modules
        for target in runtime.find_modules_directly_imported_by(source)
    }
    edges.update(_lazy_facade_edges(runtime))
    policy = load_layer_policy(REPOSITORY_ROOT / "docs" / "architecture_layers.toml")
    problems = layer_problems(runtime.modules, edges, policy)
    if cycle := runtime_cycle(edges):
        problems.append(cycle)
    if problems:
        print("\n".join(problems))
        return 1
    rendered = build_map()
    if args.check:
        try:
            with args.output.open("r", encoding="utf-8", newline="") as handle:
                committed = handle.read()
        except FileNotFoundError:
            _argument_parser(include_comparison=False).error(f"architecture map does not exist: {args.output}")
        if committed != rendered:
            print(
                f"Architecture map is stale; fix: run scripts/check, which rewrites {args.output.as_posix()}",
            )
            raise SystemExit(1)
        print(f"Architecture map is current: {args.output}")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(rendered)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
