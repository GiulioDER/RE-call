"""The body of ``scripts/new <kind> <id>``: start a feature from the starting example of its kind.

Prints the example's map entry, where the map check finds a feature of the kind in the code, and
the recipe (the kind's ``change`` list, then the example's own); then writes a stub ``[[feature]]``
into ``docs/feature_map.toml`` after the last feature of the kind, a stub verify file beside the
others, and its line in their index (``tests/test_verify_recall.py`` refuses a file the index does
not link, and only CI runs it). Every stub field holds ``tools/feature_map.PLACEHOLDER``, which ``scripts/check``
refuses until it is replaced.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import tomllib
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
ID = re.compile(r"[a-z][a-z0-9-]*")
#: Where the map check reads each entry point from (``tools/feature_map.py``).
SURFACES = {
    "cli": "its `recall` command, registered in recall/cli.py `_COMMAND_REGISTRATIONS`",
    "mcp": "its MCP tool, named in recall_mcp/tool_surface.py `ALL_TOOL_NAMES`",
    "scripts": "its console script, in pyproject.toml `[project.scripts]`",
}

ENTRY = """[[feature]]
id = "{id}"
area = "{fill}: the area it belongs to, as written on the other features of the area"
name = "{fill}: its name, a few words"
summary = "{fill}: one line saying what {id} does"
kind = "{kind}"
verify = "{verify}"
{surfaces}modules = ["{fill}: its files, as path or path#text"]
tests = ["{fill}: its test files"]
docs = ["{fill}: the document that describes it"]
change = ["{verify}", "{fill}: any other place a change to {id} must touch beyond its kind's recipe, or remove this item"]
"""

VERIFY = """# {fill}: the feature's name

{fill}: one line saying what {id} does.

## Reach it

{fill}: how a user or an agent gets to {id} (the command, the tool, the import).

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
{fill}: commands that exit 0 when {id} works, such as python -m pytest -q <its test files>
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- {fill}: what broke before, and what looks broken but is not.
"""


def _feature_map(root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("feature_map", root / "tools" / "feature_map.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def block(text: str, fid: str) -> tuple[int, int]:
    """Where the ``[[feature]]`` block with this id starts and ends in the map's text."""
    start = text.rindex("[[feature]]", 0, text.index(f'\nid = "{fid}"\n'))
    end = text.find("\n\n", start)
    return start, len(text.rstrip("\n")) if end == -1 else end


def _item(item: object) -> str:
    return f"{item['path']} (when {item['when']})" if isinstance(item, dict) else str(item)


def main(argv: list[str], root: Path = ROOT) -> int:
    fmap = _feature_map(root)
    if len(argv) != 2 or not ID.fullmatch(argv[1]):
        print("usage: scripts/new <kind> <id>, where id is lower case letters, digits and -")
        return 2
    kind, fid = argv
    text = (root / fmap.SOURCE).read_text(encoding="utf-8")
    data = tomllib.loads(text)
    features, kinds = data["feature"], data["kinds"]
    if kind not in kinds:
        print(f"no kind {kind!r}; the kinds are: {', '.join(kinds)}")
        return 2
    verify = f"{fmap.WALKER.rsplit('/', 1)[0]}/references/features/{fid}.md"
    if any(f["id"] == fid for f in features) or (root / verify).exists():
        print(f"{fid} already has an entry in {fmap.SOURCE} or a file {verify}; choose another id")
        return 2
    example = next(f for f in features if f.get("kind") == kind and f.get("exemplar") is True)
    start, end = block(text, example["id"])

    print(f"Starting example of kind {kind}: {example['id']}. Its map entry:\n")
    print(text[start:end])
    print(f"\nCopy its structure: its files, its tests ({', '.join(example.get('tests', []))}), "
          f"its document ({', '.join(example.get('docs', []))}) and {example['verify']}.")
    found = [SURFACES[key] for key in SURFACES if example.get(key)]
    print(f"The map check finds a {kind} feature in the code by "
          + ("; ".join(found) if found else "its files under " + ", ".join(f"{p}/" for p in fmap.PACKAGES[:3]) + " and the other packages"))
    print(f"\nThe recipe: a new {kind} touches its own files, tests, document and {verify}, and:")
    for item in kinds[kind]["change"]:
        print(f"  - {_item(item)}")
    print(f"The example's own places, which a new {kind} usually has its own of:")
    for item in example["change"]:
        print(f"  - {_item(item)}")

    fill = fmap.PLACEHOLDER
    surfaces = "".join(f'{key} = ["{fill}: {SURFACES[key].split(",")[0]}"]\n' for key in SURFACES if example.get(key))
    stub = ENTRY.format(id=fid, kind=kind, fill=fill, verify=verify, surfaces=surfaces).rstrip("\n")
    _, last_end = block(text, [f for f in features if f.get("kind") == kind][-1]["id"])
    (root / fmap.SOURCE).write_bytes((text[:last_end] + "\n\n" + stub + text[last_end:]).encode("utf-8"))
    (root / verify).write_bytes(VERIFY.format(id=fid, fill=fill).encode("utf-8"))
    index = root / verify.rsplit("/", 1)[0] / "README.md"
    if index.is_file():
        lines = index.read_text(encoding="utf-8").splitlines(keepends=True)
        last = max(n for n, line in enumerate(lines) if line.startswith("- ["))
        lines.insert(last + 1, f"- [{fid}]({fid}.md): {fill}: its name.\n")
        index.write_bytes("".join(lines).encode("utf-8"))
        print(f"\nLinked {verify} from {index.relative_to(root).as_posix()}.")
    print(f"\nWrote the stub [[feature]] {fid} in {fmap.SOURCE} and {verify}.")
    print(f"Fill every {fill}, then run scripts/check until it passes.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
