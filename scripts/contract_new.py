"""The body of ``scripts/new <kind> <id>``: start a feature from the starting example of its kind.

Prints the example's map entry, where the map check finds a feature of the kind in the code, and
the recipe (the kind's ``change`` list, then the example's own); then writes a stub ``[[feature]]``
into ``docs/feature_map.toml``, a stub verify file beside the
others (in ``tools/feature_map.verify_dir``, outside ``.claude/`` so the agent can fill it), and its line in their index (``tests/test_verify_recall.py`` refuses a file the index does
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
sys.path.insert(0, str(ROOT))

from recall.atomic_write import atomic_write_bytes  # noqa: E402 (this checkout must be on sys.path first)
from recall.state_dir import make_parent  # noqa: E402 (this checkout must be on sys.path first)
from recall.wizard import config_lock  # noqa: E402 (this checkout must be on sys.path first)

ID = re.compile(r"[a-z][a-z0-9-]*")
RESERVED_ID = re.compile(r"(?:aux|con|nul|prn|com[1-9]|lpt[1-9])")
INDEX_ENTRY = re.compile(r"^[*+-] \[")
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


def block(text: str, position: int) -> str:
    """Return a feature table's source, with positions in TOML array order."""
    starts = []
    for candidate in re.finditer(r"(?m)^[ \t]*\[\[.*$", text):
        try:
            if tomllib.loads(candidate[0].rstrip("\r")) != {"feature": [{}]}:
                continue
            tomllib.loads(text[:candidate.start()])
        except tomllib.TOMLDecodeError:
            continue
        starts.append(candidate.start())
    starts.append(len(text))
    start, end = starts[position:position + 2]
    return text[start:end].rstrip()


def _item(item: object) -> str:
    return f"{item['path']} (when {item['when']})" if isinstance(item, dict) else str(item)


def main(argv: list[str], root: Path = ROOT) -> int:
    if len(argv) != 2 or not ID.fullmatch(argv[1]) or RESERVED_ID.fullmatch(argv[1]):
        print("usage: python scripts/new <kind> <id>. Start the id with a lowercase letter, then use lowercase letters, digits or hyphens.")
        return 2
    lock = root / ".recall" / "contract-new"
    try:
        make_parent(lock)
        with config_lock.configuration_lock(lock):
            return _scaffold(argv, root)
    except (OSError, ValueError) as error:
        print(f"scripts/new: {error}", file=sys.stderr)
        return 2


def _scaffold(argv: list[str], root: Path) -> int:
    fmap = _feature_map(root)
    kind, fid = argv
    source = root / fmap.SOURCE
    text = source.read_bytes().decode("utf-8")
    data = tomllib.loads(text)
    features, kinds = data["feature"], data["kinds"]
    if kind not in kinds:
        print(f"no kind {kind!r}; the kinds are: {', '.join(kinds)}")
        return 2
    verify = f"{fmap.verify_dir(root)}/{fid}.md"
    verify_path = root / verify
    if any(f["id"] == fid for f in features) or any(
        path.name.casefold() == verify_path.name for path in verify_path.parent.iterdir()
    ):
        print(f"{fid} already has an entry in {fmap.SOURCE} or a file {verify}; choose another id")
        return 2
    examples = [(n, f) for n, f in enumerate(features) if f.get("kind") == kind and f.get("exemplar") is True]
    if len(examples) != 1:
        print(f"scripts/new: mark exactly one {kind} example in {fmap.SOURCE}.")
        return 2
    position, example = examples[0]

    print(f"Starting example of kind {kind}: {example['id']}. Its map entry:\n")
    print(block(text, position))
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
    newline = "\r\n" if "\r\n" in text else "\n"
    updated_map = text.rstrip("\r\n") + newline * 2 + stub.replace("\n", newline) + newline
    tomllib.loads(updated_map)
    index = verify_path.with_name("README.md")
    if not index.is_file():
        print(f"scripts/new: restore the verify index at {index.relative_to(root).as_posix()}.")
        return 2
    previous_index = index.read_bytes()
    lines = previous_index.decode("utf-8").splitlines(keepends=True)
    last = max((n for n, line in enumerate(lines) if INDEX_ENTRY.match(line)), default=-1)
    if last < 0:
        print(f"scripts/new: restore the feature links in {index.relative_to(root).as_posix()}.")
        return 2
    newline = "\r\n" if b"\r\n" in previous_index else "\n"
    bullet = lines[last][0]
    lines[last] = lines[last].rstrip("\r\n") + newline
    lines.insert(last + 1, f"{bullet} [{fid}]({fid}.md): {fill}: its name.{newline}")

    map_data = updated_map.encode("utf-8")
    created = index_attempted = map_attempted = False
    try:
        with verify_path.open("xb") as file:
            created = True
            file.write(VERIFY.format(id=fid, fill=fill).encode("utf-8"))
        index_attempted = True
        atomic_write_bytes(index, "".join(lines).encode("utf-8"))
        map_attempted = True
        atomic_write_bytes(source, map_data)
    except (OSError, KeyboardInterrupt) as error:
        try:
            if created and (isinstance(error, OSError) or not map_attempted or source.read_bytes() != map_data):
                try:
                    verify_path.unlink()
                finally:
                    if index_attempted and index.read_bytes() != previous_index:
                        atomic_write_bytes(index, previous_index)
        except OSError as cleanup:
            raise OSError(f"{type(error).__name__}: {error}. Scaffold cleanup failed: {cleanup}") from cleanup
        raise
    print(f"\nLinked {verify} from {index.relative_to(root).as_posix()}.")
    print(f"\nWrote the stub [[feature]] {fid} in {fmap.SOURCE} and {verify}.")
    print(f"Fill every {fill}, then run python scripts/check until it passes.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
