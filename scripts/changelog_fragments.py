"""Unreleased changelog entries, one file per change in `changelog.d/`.

Every pull request used to add its entry under `## [Unreleased]` in `CHANGELOG.md`, at the end of
the same subsection, so two open pull requests conflicted there however unrelated they were. A
fragment is a file of its own, so two pull requests add two files. `scripts/release.py --apply`
folds the fragments into the release's section and deletes them; `scripts/check_docs.py` refuses a
misnamed or malformed fragment and any entry written under `## [Unreleased]` instead.
"""

from __future__ import annotations

import re
from pathlib import Path

CHANGELOG = "CHANGELOG.md"
FOLDER = "changelog.d"
README = "README.md"

#: Fragment suffix to subsection heading, in the order a release section lists them.
SECTIONS = {
    "upgrade": "Upgrade notes",
    "added": "Added",
    "changed": "Changed",
    "removed": "Removed",
    "fixed": "Fixed",
    "security": "Security",
    "evaluation": "Evaluation and limits",
}

NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*\.(" + "|".join(SECTIONS) + r")\.md$")
UNRELEASED = "## [Unreleased]"
POINTER = "Each change not yet released is a file in [changelog.d/](changelog.d/README.md)."


def paths(root: Path) -> list[Path]:
    """Every file in `changelog.d/` except its README, sorted by name."""
    folder = root / FOLDER
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.name != README)


def problems(name: str, text: str) -> list[str]:
    """What is wrong with one fragment, as `changelog.d/<name>: message` lines."""
    where = f"{FOLDER}/{name}"
    if not NAME.match(name):
        return [f"{where}: not named <kebab-name>.<section>.md; fix: rename it with a section from "
                f"{', '.join(SECTIONS)}"]
    if not text.startswith("* "):
        return [f"{where}: does not start with '* '; fix: write the entry as one bullet, as in "
                f"{FOLDER}/{README}"]
    if re.search(r"(?m)^#", text):
        return [f"{where}: holds a heading; fix: remove it, the file name gives the section"]
    return []


def _unreleased_span(changelog: str) -> tuple[int, int] | None:
    """Where the `## [Unreleased]` body starts, and where the next `## [` heading's line begins."""
    start = changelog.find(UNRELEASED)
    if start == -1:
        return None
    body = start + len(UNRELEASED)
    end = changelog.find("\n## [", body)
    return body, end + 1 if end != -1 else len(changelog)


def unreleased_body(changelog: str) -> str | None:
    """The text between `## [Unreleased]` and the next `## [` heading, stripped; None if absent."""
    span = _unreleased_span(changelog)
    if span is None:
        return None
    body, end = span
    return changelog[body:end].strip()


def section(root: Path, heading: str) -> str:
    """The release section built from the fragments: `heading`, then one subsection per kind."""
    grouped: dict[str, list[str]] = {kind: [] for kind in SECTIONS}
    for path in paths(root):
        match = NAME.match(path.name)
        assert match is not None, f"{path.name} is not a fragment name; check problems() first"
        grouped[match.group(1)].append(path.read_text(encoding="utf-8").strip())
    parts = [heading]
    for kind, entries in grouped.items():
        if entries:
            parts.append(f"### {SECTIONS[kind]}")
            parts.extend(entries)
    return "\n\n".join(parts) + "\n"


def fold(root: Path, heading: str) -> list[str]:
    """Delete the fragments, then write their section below `## [Unreleased]` in CHANGELOG.md.

    Returns the repository paths changed. Raises ValueError when CHANGELOG.md has no
    `## [Unreleased]` heading, since there is then no agreed place for the section.
    """
    changelog = root / CHANGELOG
    text = changelog.read_text(encoding="utf-8")
    span = _unreleased_span(text)
    if span is None:
        raise ValueError(f"{CHANGELOG} has no '{UNRELEASED}' heading to put the release under")
    _, cut = span
    built = section(root, heading)
    updated = text[:cut].rstrip("\n") + "\n\n" + built + ("\n" + text[cut:] if cut < len(text) else "")
    # Deleted before the write: a failure part way then leaves fragments git restores and no folded
    # copy of them, never folded text beside surviving fragments that the next release folds again.
    removed = paths(root)
    for path in removed:
        path.unlink()
    changelog.write_text(updated, encoding="utf-8", newline="\n")
    return [CHANGELOG, *(f"{FOLDER}/{path.name}" for path in removed)]
