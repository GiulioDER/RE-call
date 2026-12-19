"""Generate docs/FEATURE_MAP.md from docs/feature_map.toml, and refuse a map that has drifted.

The map tells a reader, human or agent, where each feature lives (its entry points, files, tests and
docs), how to change it (its kind's `change` recipe plus its own) and how to prove it works (its
`verify` recipe), and it marks one feature per kind as the example to copy. Its value depends on
being true, so this tool checks it against the code rather than trusting it:

* every console script in ``pyproject.toml``, every ``recall`` command in
  ``recall.cli._COMMAND_REGISTRATIONS`` and every MCP tool in
  ``recall_mcp.tool_surface.ALL_TOOL_NAMES`` is named by some feature;
* every file git tracks, and every untracked file it does not ignore, is claimed by some feature's
  ``modules``, ``tests``, ``docs`` or ``verify``; every module of a package in ``PACKAGES`` by a
  feature's ``modules``;
* no file is claimed whole by the ``modules`` of two features (a path written exactly wins over
  another feature's glob, and ``path#text`` claims only a part);
* every name exists, every glob matches a file, every ``path#text`` finds its text, every
  ``verify`` file is one the walker (``.claude/skills/verify-recall/walk.py``) reads, in
  ``verify_dir``, and holds a block its rule matches;
* every kind has exactly one ``exemplar``, and that example has tests, docs, a recipe, a verify
  block, and no escape note or reason-less suppression in its files.

Commands and tools are read from the source with ``ast``, never imported, so this runs with the
standard library alone (the escape-comment rules are loaded from ``scripts/check_comment_ratchet.py``,
and the verify block rule from the walker, by path). The page renders the globs as written, so a new file under an existing glob needs no
regeneration; only a change to the TOML, or a surface or file no feature claims, does.

    python tools/feature_map.py                 # check, then write docs/FEATURE_MAP.md
    python tools/feature_map.py --check         # check, and compare with the committed page
    python tools/feature_map.py --which PATH    # the features a file belongs to
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import re
import sys
import tokenize
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "docs/feature_map.toml"
OUTPUT = "docs/FEATURE_MAP.md"
PACKAGES = (
    "recall", "recall_mcp", "recall_agent", "recall_hooks", "recall_rules", "recall_interop",
    "recall_consistency",
)
CLAIMS = ("modules", "tests", "docs")
KEYS = ("scripts", "cli", "mcp", *CLAIMS, "change", "exemplar")
REQUIRED = ("id", "area", "name", "summary", "kind", "modules", "change", "verify")
KIND_KEYS = ("summary", "change")
GLOB_CHARS = frozenset("*?[")
VERIFY_FENCE = "```verify"
WALKER = ".claude/skills/verify-recall/walk.py"
#: What ``scripts/new`` writes into every stub field; the map is refused while any remains.
PLACEHOLDER = "FILL IN"
PLACEHOLDER_PREFIX = f"{PLACEHOLDER}:"
VERIFY_PLACEHOLDER = re.compile(rf"^[ \t]*(?:(?:#{{1,6}}|[*+-])[ \t]+)?{PLACEHOLDER_PREFIX}")
INDEX_PLACEHOLDER = re.compile(rf"^[ \t]*[*+-] \[[^]]+\]\([^)]+\): {PLACEHOLDER_PREFIX}")


def _has_placeholder(value: object) -> bool:
    if isinstance(value, list):
        return any(_has_placeholder(item) for item in value)
    return isinstance(value, str) and value.startswith(PLACEHOLDER_PREFIX)


def entry_of(fid: str) -> str:
    """Where a feature's entry is, for the fix half of a problem line."""
    return f'the [[feature]] with id = "{fid}" in {SOURCE}'


class MapError(Exception):
    pass


def tracked(root: Path) -> list[str]:
    """The files the documentation check reads, so the map and that check agree on what exists.

    Untracked files count so the check passes or fails locally before anything is staged.
    """
    files: list[str] = _load(ROOT, "check_docs", "scripts/check_docs.py").tracked(root)
    return files


def _strings(node: ast.AST) -> set[str]:
    return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def _assigned(path: Path, name: str) -> ast.AST:
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.AnnAssign):
            targets: list[ast.expr] = [node.target]
        elif isinstance(node, ast.Assign):
            targets = node.targets
        else:
            continue
        if node.value is not None and any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return node.value
    raise MapError(f"{path.as_posix()}: no top-level {name}")


def cli_commands(root: Path) -> set[str]:
    registrations = _assigned(root / "recall" / "cli.py", "_COMMAND_REGISTRATIONS")
    commands: set[str] = set()
    for entry in getattr(registrations, "elts", []):
        if isinstance(entry, ast.Tuple) and entry.elts:
            commands |= _strings(entry.elts[0])
    return commands


def mcp_tools(root: Path) -> set[str]:
    return _strings(_assigned(root / "recall_mcp" / "tool_surface.py", "ALL_TOOL_NAMES"))


def console_scripts(root: Path) -> set[str]:
    return set(tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"])


def load(root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    data = tomllib.loads((root / SOURCE).read_text(encoding="utf-8"))
    features = data.get("feature", [])
    if not isinstance(features, list) or not features:
        raise MapError(f"{SOURCE}: no [[feature]] entries")
    kinds = data.get("kinds", {})
    if not isinstance(kinds, dict) or not kinds:
        raise MapError(f"{SOURCE}: no [kinds.*] tables")
    return features, kinds


def split(entry: str) -> tuple[str, str | None]:
    """``path#text`` into the path and the text it must contain (None for a whole file)."""
    path, sep, anchor = entry.partition("#")
    return path, anchor if sep else None


def _change_path(item: object) -> str | None:
    if isinstance(item, str):
        return item
    if isinstance(item, dict) and isinstance(item.get("path"), str) and isinstance(item.get("when"), str):
        return str(item["path"])
    return None


def verify_dir(root: Path) -> str:
    """The folder of verify files the walker reads, relative to ``root``; ``scripts/new`` writes there."""
    walker = _load(root, "walk", WALKER)
    return Path(walker.FEATURES).resolve().relative_to(root.resolve()).as_posix()


def _load(root: Path, name: str, rel: str) -> ModuleType:
    """A repository script, loaded by path so this tool needs nothing on sys.path.

    Compiled from its source rather than imported, so no ``__pycache__`` lands in the tree the map
    is checking.
    """
    path = root / rel
    if not path.is_file():
        raise MapError(f"{rel} cannot be loaded")
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)  # noqa: S102  # runs this repository's own script, read from a fixed path
    return module


def _escapes(root: Path, files: set[str]) -> list[str]:
    ratchet = _load(root, "check_comment_ratchet", "scripts/check_comment_ratchet.py")
    out = []
    for path in sorted(f for f in files if f.endswith(".py")):
        try:
            found = ratchet.findings(path, (root / path).read_text(encoding="utf-8"))
        except (SyntaxError, tokenize.TokenError, UnicodeDecodeError) as error:
            out.append(f"{path} cannot be read for escape comments ({type(error).__name__})")
            continue
        out += [f"{p}:{row} {kind}" for p, row, kind, _ in found]
    return out


def problems(features: list[dict[str, Any]], kinds: dict[str, dict[str, Any]], root: Path, files: list[str]) -> list[str]:
    """Everything that makes the map untrue, as one line each."""
    out: list[str] = []
    fileset = set(files)
    dirs = {"/".join(f.split("/")[:i]) for f in files for i in range(1, f.count("/") + 1)}
    surfaces = {"scripts": console_scripts(root), "cli": cli_commands(root), "mcp": mcp_tools(root)}
    claimed: dict[str, set[str]] = {key: set() for key in surfaces}
    covered: set[str] = set()
    exact: dict[str, set[str]] = {}
    globbed: dict[str, set[str]] = {}
    parts: dict[str, set[str]] = {}
    owned: dict[str, set[str]] = {}
    seen: set[str] = set()
    walker = _load(root, "walk", WALKER)
    folder = verify_dir(root)
    walked = {f"{folder}/{p.name}" for p in (root / folder).glob("*.md")}

    def anchored(fid: str, key: str, entry: str) -> str | None:
        path, anchor = split(entry)
        if path not in fileset:
            out.append(f"{fid}: {key} `{path}` does not exist; fix: correct the path in {where(fid)}, or remove it")
            return None
        if anchor is not None and anchor not in (root / path).read_text(encoding="utf-8", errors="replace"):
            out.append(f"{fid}: {key} `{entry}`: the text after `#` is not in {path}; "
                       f"fix: change it in {where(fid)} to text that {path} contains")
        return path

    def where(fid: str) -> str:
        return entry_of(fid) if not fid.startswith("kinds.") else f"[{fid}] in {SOURCE}"

    for feature in features:
        fid = str(feature.get("id", "?"))
        filled = [key for key, value in feature.items() if _has_placeholder(value)]
        out += [f"{fid}.{key}: still holds the placeholder {PLACEHOLDER}; fix: replace it in {entry_of(fid)} with the real value"
                for key in filled]
        out += [f"{fid}: missing `{key}`; fix: add `{key} = ...` to {entry_of(fid)}, as the example of its kind has it"
                for key in REQUIRED if not feature.get(key)]
        out += [f"{fid}: unknown key `{key}`; fix: remove it from {entry_of(fid)}; the keys are {', '.join(REQUIRED + KEYS)}"
                for key in feature if key not in REQUIRED + KEYS]
        if fid in seen:
            out.append(f"{fid}: duplicate id; fix: give the newer entry an id no other feature has")
        seen.add(fid)
        if feature.get("kind") and feature["kind"] not in kinds:
            out.append(f"{fid}: kind `{feature['kind']}` has no [kinds.{feature['kind']}] table; "
                       f"fix: set kind in {entry_of(fid)} to one of {', '.join(kinds)}")
        for key, known in surfaces.items():
            for name in [] if key in filled else feature.get(key, []):
                claimed[key].add(name)
                if name not in known:
                    out.append(f"{fid}: {key} `{name}` does not exist; fix: correct or remove it in {entry_of(fid)}")
        mine: set[str] = set()
        for key in CLAIMS:
            if key in filled:
                continue
            for entry in feature.get(key, []):
                path, anchor = split(entry)
                if anchor is not None:
                    if (hit := anchored(fid, key, entry)) is not None:
                        covered.add(hit)
                        mine.add(hit)
                        if key == "modules":
                            parts.setdefault(hit, set()).add(fid)
                    continue
                if GLOB_CHARS.isdisjoint(path):
                    matched = [path] if path in fileset else []
                else:
                    matched = [f for f in files if fnmatch.fnmatchcase(f, path)]
                if not matched:
                    out.append(f"{fid}: {key} `{path}` matches no file; fix: correct the glob in {entry_of(fid)}, or remove it")
                covered.update(matched)
                mine.update(matched)
                if key == "modules":
                    table = exact if path in fileset else globbed
                    for hit in matched:
                        table.setdefault(hit, set()).add(fid)
        owned[fid] = mine
        verify = feature.get("verify")
        if isinstance(verify, str) and "verify" not in filled:
            if verify not in fileset:
                out.append(f"{fid}: verify `{verify}` does not exist; fix: write it with the four sections "
                           f"(Reach it, Drive it, Evidence, Gotchas), as the example of kind {feature.get('kind')} has them")
            else:
                covered.add(verify)
                if verify not in walked:
                    out.append(f"{fid}: verify `{verify}` is not a file {WALKER} reads; "
                               f"fix: move it to {folder}/{fid}.md")
                else:
                    try:
                        text = (root / verify).read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        out.append(f"{fid}: verify {verify} could not be read as UTF-8; "
                                   "fix: restore read access and save the document as UTF-8")
                    else:
                        if not walker.BLOCK.search(text):
                            out.append(f"{fid}: verify `{verify}` has no {VERIFY_FENCE} block; "
                                       f"fix: add one under Drive it, holding commands that exit 0 when {fid} works")
                        if lines := [str(n) for n, line in enumerate(text.splitlines(), 1) if VERIFY_PLACEHOLDER.match(line)]:
                            out.append(f"{fid}: {verify} still holds the placeholder {PLACEHOLDER} on line {', '.join(lines)}; "
                                       f"fix: replace each with the real text, and real commands in its {VERIFY_FENCE} block")
        if "change" not in filled:
            for item in feature.get("change", []):
                out += _check_change(fid, item, fileset, dirs, anchored)

    index = root / folder / "README.md"
    if index.is_file() and (lines := [str(n) for n, line in enumerate(index.read_text(encoding="utf-8").splitlines(), 1)
                                      if INDEX_PLACEHOLDER.match(line)]):
        out.append(f"{folder}/README.md still holds the placeholder {PLACEHOLDER} on line "
                   f"{', '.join(lines)}; fix: replace each with the feature's name, as the other lines of its list have it")

    for kind, table in kinds.items():
        out += [f"kinds.{kind}: missing `{key}`; fix: add `{key} = ...` to [kinds.{kind}] in {SOURCE}"
                for key in KIND_KEYS if not table.get(key)]
        out += [f"kinds.{kind}: unknown key `{key}`; fix: remove it from [kinds.{kind}]; the keys are {', '.join(KIND_KEYS)}"
                for key in table if key not in KIND_KEYS]
        for item in table.get("change", []):
            out += _check_change(f"kinds.{kind}", item, fileset, dirs, anchored)
        marked = [str(f["id"]) for f in features if f.get("kind") == kind and f.get("exemplar") is True]
        if len(marked) != 1:
            out.append(f"kinds.{kind}: {len(marked)} features marked `exemplar` ({', '.join(marked) or 'none'}); "
                       f"fix: leave `exemplar = true` on exactly one {kind} feature, the one that best meets AGENTS.md")

    for path in sorted(set(exact) | set(globbed) | set(parts)):
        whole = exact.get(path) or globbed.get(path, set())
        if len(whole) > 1:
            out.append(f"`{path}` is claimed whole by the modules of {', '.join(sorted(whole))}; "
                       f"fix: keep it in one feature's modules, or have each claim its part as `{path}#<text in it>`")
        elif whole and path in parts and parts[path] - whole:
            out.append(f"`{path}` is claimed whole by {next(iter(whole))} and in part by {', '.join(sorted(parts[path] - whole))}; "
                       f"fix: have {next(iter(whole))} claim its part as `{path}#<text in it>` too")

    for feature in features:
        if feature.get("exemplar") is not True:
            continue
        fid = str(feature["id"])
        out += [f"{fid}: an example needs `{key}`; fix: add its {key} to {entry_of(fid)}, or move `exemplar` to a feature that has them"
                for key in ("tests", "docs") if not feature.get(key)]
        out += [f"{fid}: an example carries an escape comment, {line}; "
                "fix: do the work the note defers, or give the suppression its code and a reason on the same line"
                for line in _escapes(root, owned.get(fid, set()))]

    for key, known in surfaces.items():
        out += [f"{key} `{name}` is in no feature; fix: add it to `{key}` of the feature that owns it, "
                f"or run scripts/new <kind> <id> for a new feature" for name in sorted(known - claimed[key])]
    modules = {f for f in files if f.endswith(".py") and f.split("/", 1)[0] in PACKAGES}
    out += [f"module `{path}` is in no feature's modules; fix: add it to `modules` of the feature that owns it, "
            f"or run scripts/new <kind> <id> for a new feature" for path in sorted(modules - set(exact) - set(globbed) - set(parts))]
    out += [f"file `{path}` is in no feature; fix: add it to `modules`, `tests` or `docs` of the feature it belongs to"
            for path in sorted(fileset - covered - {SOURCE, OUTPUT})]
    return out


def _check_change(owner: str, item: object, fileset: set[str], dirs: set[str], anchored: Any) -> list[str]:
    path = _change_path(item)
    if path is None:
        return [f"{owner}: a `change` item must be a path or {{ path, when }}, not {item!r}; fix: rewrite it in that form"]
    if "#" in path:
        anchored(owner, "change", path)
        return []
    return [] if path in fileset or path in dirs else [f"{owner}: change `{path}` does not exist; fix: correct the path, or remove the item"]


def _entry_points(feature: dict[str, Any]) -> list[str]:
    labels = {"scripts": "script", "cli": "recall", "mcp": "MCP"}
    return [f"`{name}`" if key == "mcp" else f"`{labels[key]} {name}`" if key == "cli" else f"`{name}` ({labels[key]})"
            for key in labels for name in feature.get(key, [])]


def _node(fid: str) -> str:
    return "f_" + fid.replace("-", "_")


def _change_line(item: object) -> str:
    when = item.get("when") if isinstance(item, dict) else None
    return f"`{_change_path(item)}`" + (f" when {when}" if when else "")


def render(features: list[dict[str, Any]], kinds: dict[str, dict[str, Any]]) -> str:
    areas: dict[str, list[dict[str, Any]]] = {}
    for feature in features:
        areas.setdefault(str(feature["area"]), []).append(feature)
    example = {str(f["kind"]): f for f in features if f.get("exemplar") is True}
    lines = [
        "# Feature map",
        "",
        "Generated by `scripts/check` from [`feature_map.toml`](feature_map.toml); edit that file, never",
        "this one. CI refuses an entry point or a file that no feature claims, a path that",
        "does not exist, a kind without exactly one example, an example below the standard in",
        "[`AGENTS.md`](../AGENTS.md), and a page that differs from its source.",
        "",
        "To find where something lives: look its entry point up in the index below, or run",
        "`python tools/feature_map.py --which <path>` for the features a file belongs to. A `*` in a",
        "path matches across directories. For which module imports which, see",
        "[`ARCHITECTURE_MAP_GENERATED.md`](ARCHITECTURE_MAP_GENERATED.md).",
        "",
        "## Kinds and their examples",
        "",
        "To build a new feature, find its kind here, open the example and copy its structure; then touch",
        "every place in the kind's recipe and in the example's own.",
        "",
        "| Kind | What it is | Example to copy |",
        "|---|---|---|",
    ]
    lines += [
        f"| {kind} | {table['summary']} | " + (f"[{example[kind]['name']}](#{example[kind]['id']})" if kind in example else "none") + " |"
        for kind, table in kinds.items()
    ]
    for kind, table in kinds.items():
        lines += ["", f"**Recipe for every {kind} feature:**", ""]
        lines += [f"- {_change_line(item)}" for item in table.get("change", [])]
    lines += [
        "",
        "```mermaid",
        "flowchart LR",
        '  s_cli["recall CLI"]',
        '  s_mcp["MCP server"]',
        '  s_scripts["other console scripts"]',
    ]
    for number, (area, members) in enumerate(areas.items(), start=1):
        lines.append(f'  subgraph a_{number}["{area}"]')
        # Mermaid reads a backtick inside a label as the start of a Markdown string.
        lines += [f'    {_node(str(f["id"]))}["{str(f["name"]).replace("`", "")}"]' for f in members]
        lines.append("  end")
    for feature in features:
        for key, node in (("cli", "s_cli"), ("mcp", "s_mcp")):
            if feature.get(key):
                lines.append(f"  {node} --> {_node(str(feature['id']))}")
        if any(s != "recall" for s in feature.get("scripts", [])):
            lines.append(f"  s_scripts --> {_node(str(feature['id']))}")
    lines += ["```", "", "## Index", "", "| Feature | Kind | Area | Entry points |", "|---|---|---|---|"]
    lines += [
        f"| [{f['name']}](#{f['id']}) | {f['kind']}{' (example)' if f.get('exemplar') is True else ''} | {f['area']} | "
        f"{', '.join(_entry_points(f)) or 'library only'} |"
        for f in features
    ]
    for feature in features:
        lines += ["", f'<a id="{feature["id"]}"></a>', f"## {feature['name']}", "", str(feature["summary"]), ""]
        mark = ", the example to copy for this kind" if feature.get("exemplar") is True else ""
        lines.append(f"- **Kind:** {feature['kind']}{mark}")
        if entry := _entry_points(feature):
            lines.append(f"- **Entry points:** {', '.join(entry)}")
        for key, label in (("modules", "Files"), ("tests", "Tests"), ("docs", "Docs")):
            if values := feature.get(key):
                lines.append(f"- **{label}:** " + ", ".join(f"`{v}`" for v in values))
        verify = str(feature["verify"])
        lines.append(f"- **Verify:** [`{verify}`](../{verify})")
        lines.append(f"- **Change also:** the {feature['kind']} recipe, and " + ", ".join(_change_line(i) for i in feature["change"]))
    return "\n".join(lines) + "\n"


def which(features: list[dict[str, Any]], path: str) -> list[dict[str, Any]]:
    """The features whose claims (``path#text`` counting as the whole path) match ``path``."""
    def hit(feature: dict[str, Any]) -> bool:
        patterns = [split(p)[0] for k in CLAIMS for p in feature.get(k, [])] + [str(feature.get("verify", ""))]
        return any(fnmatch.fnmatchcase(path, p) for p in patterns)
    return [f for f in features if hit(f)]


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="verify the map and the committed page")
    group.add_argument("--which", metavar="PATH", help="print the features whose paths match PATH")
    args = parser.parse_args(argv)
    try:
        features, kinds = load(root)
        if args.which:
            hits = which(features, Path(args.which).as_posix())
            for f in hits:
                print(f"{f['id']}: {f['name']}")
            return 0 if hits else 1
        found = problems(features, kinds, root, tracked(root))
    except MapError as error:
        print(error, file=sys.stderr)
        return 2
    if found:
        print("\n".join(found), file=sys.stderr)
        print(f"\n{len(found)} problem(s) in {SOURCE}; each line ends with its fix.", file=sys.stderr)
        return 1
    rendered = render(features, kinds)
    output = root / OUTPUT
    if args.check:
        committed = output.read_text(encoding="utf-8") if output.is_file() else None
        if committed != rendered:
            print(f"{OUTPUT} is stale; fix: run scripts/check, which rewrites it", file=sys.stderr)
            return 1
        print(f"{OUTPUT} is current: {len(features)} features in {len(kinds)} kinds")
        return 0
    output.write_bytes(rendered.encode("utf-8"))
    print(f"wrote {OUTPUT}: {len(features)} features in {len(kinds)} kinds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
