"""Refuse a rise in a size ratchet's recorded counts unless the pull request carries the owner's label.

The module size and function length checks (``scripts/check_module_size.py``,
``scripts/check_function_length.py``) hold each recorded file or function to its count in a
baseline, and their ``--write-baseline`` rewrites those counts from the tree. A change stuck at
either gate could therefore raise its own allowance with one command, and the only thing standing
in the way was a sentence asking it to argue for the rise. This check compares each baseline at
the pull request's base with the one in the tree: an entry added, or a count raised, is a rise.
An entry removed or lowered is always free.

A rise passes only with ``--approved``, which CI passes while the pull request carries the label
``LABEL``. CI reads the label from the API when the job runs, not from the event that started it,
so adding the label and re-running the failed jobs is enough.

    python scripts/check_ratchet_rise.py --base origin/master             # fail on any rise
    python scripts/check_ratchet_rise.py --base origin/master --approved  # report it, pass
    python scripts/check_ratchet_rise.py --merge-base origin/master       # from a branch, before a push
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = "ratchet-rise-approved"
BASELINES = (
    "scripts/module_size_baseline.json",
    "scripts/function_length_baseline.json",
)


def rises(before: dict[str, int], after: dict[str, int]) -> list[tuple[str, int | None, int]]:
    """Each entry of ``after`` that is new or higher than in ``before``, as (key, old, new)."""
    return [
        (key, before.get(key), count)
        for key, count in sorted(after.items())
        if key not in before or count > before[key]
    ]


def _at_base(base: str, path: str, root: Path) -> dict[str, int]:
    shown = subprocess.run(
        ["git", "-C", str(root), "show", f"{base}:{path}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if shown.returncode != 0:
        # A baseline the base does not have yet is empty there: every entry the tree records rises.
        return {}
    return json.loads(shown.stdout)


def _merge_base(revision: str, root: Path) -> str:
    """Where HEAD left ``revision``: a branch that is behind must not look like it raised a count."""
    found = subprocess.run(
        ["git", "-C", str(root), "merge-base", "HEAD", revision], capture_output=True, text=True, encoding="utf-8",
    )
    if found.returncode != 0:
        raise SystemExit(f"no merge base with {revision}, so a rise cannot be told; fetch it first")
    return found.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    base = parser.add_mutually_exclusive_group(required=True)
    base.add_argument("--base", help="the git revision the pull request merges into")
    base.add_argument("--merge-base", metavar="REV", help="compare with the commit HEAD last shared with REV")
    parser.add_argument("--approved", action="store_true", help=f"the pull request carries {LABEL}")
    args = parser.parse_args()
    revision = args.base or _merge_base(args.merge_base, ROOT)

    found = []
    for path in BASELINES:
        after = json.loads((ROOT / path).read_text(encoding="utf-8"))
        for key, old, new in rises(_at_base(revision, path, ROOT), after):
            found.append(f"{path}: {key}: {'unrecorded' if old is None else old} -> {new}")
    for line in found:
        print(line)
    if found and not args.approved:
        print(
            f"{len(found)} ratchet rise(s). Shrink the code instead; a rise needs the owner's "
            f"label {LABEL} on the pull request, then re-run the failed jobs.",
            file=sys.stderr,
        )
        return 1
    if found:
        print(f"{len(found)} ratchet rise(s) approved by the label {LABEL}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
