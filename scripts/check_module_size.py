"""Refuse growth of tracked Python modules past 1,500 lines.

A large module that has been split grows back when nothing stops it: ``recall/store.py`` went from
3,464 to 2,596 lines in one split and was 2,893 lines again on 2026-12-06. This check holds every
tracked ``.py`` file outside ``tests/`` to ``LIMIT`` lines, or to its recorded count when it was
already over the limit.

The count is RATCHETED: ``scripts/module_size_baseline.json`` records, per file over the limit, its
line count when the check was added (2026-12-07), and a file over its count fails. A file moved or
renamed is a new path, so it is held to the limit until it is recorded. ``--write-baseline``
rewrites the record from the current tree; a count may fall freely, and a rise fails CI
(``scripts/check_ratchet_rise.py``) until the owner labels the pull request that makes it.

    python scripts/check_module_size.py                   # every tracked .py file outside tests/
    python scripts/check_module_size.py --write-baseline  # record the current counts
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("module_size_baseline.json")
LIMIT = 1500


def tracked() -> list[str]:
    result = subprocess.run(["git", "ls-files", "-z", "--", "*.py"], cwd=ROOT, capture_output=True, check=True)
    names = (os.fsdecode(name) for name in result.stdout.split(b"\0") if name)
    return [name for name in names if not name.startswith("tests/")]


def measure(paths: Iterable[str], base: Path) -> tuple[dict[str, int], list[str]]:
    """Line count per file, and the files that could not be read."""
    sizes: dict[str, int] = {}
    unread: list[str] = []
    for path in paths:
        try:
            sizes[path] = len((base / path).read_text(encoding="utf-8").splitlines())
        except (OSError, UnicodeDecodeError):
            unread.append(path)
    return sizes, unread


def over_baseline(sizes: dict[str, int], baseline: dict[str, int]) -> tuple[list[tuple[str, int, int]], list[str]]:
    """Files over what they are allowed, as (path, lines, allowed), and recorded files that shrank."""
    over = [
        (path, n, max(LIMIT, baseline.get(path, 0)))
        for path, n in sorted(sizes.items())
        if n > max(LIMIT, baseline.get(path, 0))
    ]
    shrank = [path for path, recorded in sorted(baseline.items()) if sizes.get(path, 0) < recorded]
    return over, shrank


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write-baseline", action="store_true", help="record the current per-file counts")
    args = parser.parse_args()
    sizes, unread = measure(tracked(), ROOT)
    if unread:
        for path in unread:
            print(f"{path}: could not be read", file=sys.stderr)
        print(f"{len(unread)} file(s) not checked; refusing a clean verdict.", file=sys.stderr)
        return 2
    if args.write_baseline:
        table = {path: n for path, n in sorted(sizes.items()) if n > LIMIT}
        BASELINE.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {BASELINE.name}: {len(table)} file(s) over {LIMIT} lines")
        return 0
    baseline: dict[str, int] = json.loads(BASELINE.read_text(encoding="utf-8"))
    over, shrank = over_baseline(sizes, baseline)
    for path, n, allowed in over:
        print(f"{path}: {n} lines, allowed {allowed}")
    if over:
        print(
            f"\n{len(over)} file(s) over {LIMIT} lines or over their count in {BASELINE.name}. Move code "
            "into a new module instead of growing this one. A justified rise is recorded with "
            "--write-baseline and argued for in the pull request.",
            file=sys.stderr,
        )
        return 1
    note = f"; {len(shrank)} recorded file(s) shrank, rerun with --write-baseline" if shrank else ""
    print(f"no module grew: {len(baseline)} file(s) over {LIMIT} lines held at their recorded count{note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
