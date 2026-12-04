"""Keep the tracked Markdown true to the tree: links resolve, named paths exist, records say so.

An agent bases its work on what it reads and has none of the writer's knowledge, so a link to a
moved file or a path that no longer exists sends it somewhere wrong while reading as a pointer.
Every tracked ``.md`` file is one of three kinds (``AGENTS.md`` defines them):

* **evidence** (pre-registrations, results, fixtures, frozen corpora): never checked, never edited;
* **records** (dated designs, plans, studies, the changelog, the archive): true as of their date,
  and each must say so with ``This is a record`` within its first ten lines;
* **live** documents, everything else: no broken relative link, no backticked repository path that
  does not exist (unless its prefix is in ``ALLOWED_MISSING`` with its reason), and no more dashes
  used as punctuation than ``scripts/doc_check_baseline.json`` records for that file.

Changelog fragments (``changelog.d/`` apart from its README) are entries waiting for a release:
each must be named and written as ``scripts/changelog_fragments.py`` expects, with links read from
``CHANGELOG.md``, where the release puts them. ``CHANGELOG.md`` must hold nothing under
``## [Unreleased]`` but the line pointing at them.

A backticked path is taken as a claim about this repository only when its first segment is a
tracked top-level name (``recall/``, ``docs/``, ``scripts/`` ...). Documents here also quote paths in
the user's home (``.codex/config.toml``), on a host, and in other projects' trees, and nothing in
this tree can say whether those exist.

The dash count is RATCHETED in both directions: a file over its count fails, and so does a file
under it, until ``--write-baseline`` records the lower number, so the baseline only ever tells the
truth about the tree. A rise recorded with ``--write-baseline`` is visible in the diff and has to be
argued for in the pull request.

    python scripts/check_docs.py                   # every tracked .md file
    python scripts/check_docs.py --write-baseline  # record the current dash counts
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from scripts import changelog_fragments  # noqa: E402 (the repository root must be on sys.path first)
BASELINE = Path(__file__).with_name("doc_check_baseline.json")
BANNER = "This is a record"
BANNER_LINES = 10

EVIDENCE_PREFIXES = (
    "docs/preregistrations/",
    "docs/results/",
    "results/",
    "benchmarks/archive/",
    "benchmarks/agent_ab/workspaces/",
    "benchmarks/fixtures/",
    "benchmarks/finetune/confusable_corpus/",
    "benchmarks/labelling/truth_extraction/fixtures/",
    "tests/fixtures/",
    "integrations/opencode/tests/fixtures/",
    "recall/eval/corpus/",
    "corpus/",
)
EVIDENCE_FILES = frozenset({
    "benchmarks/labelling/RESULTS.md",
    "docs/AML_MULTIMODAL_FULL2_DISCLOSURE.md",
})
RECORD_PREFIXES = ("docs/archive/", "docs/research/")
RECORD_FILES = frozenset({
    "CHANGELOG.md",
    "benchmarks/SUITE-DESIGN.md",
    "docs/REASONING_SESSION8_AUDIT.md",
})
RECORD_NAME = re.compile(r"^docs/[A-Z0-9_]+_(?:DESIGN|PLAN|STUDY)\.md$")

#: A backticked path under one of these prefixes is not expected in the tree; each names why. An
#: entry no live document uses any more is itself a finding, so the list cannot outlive its reason.
ALLOWED_MISSING = {
    ".claude/settings.json": "Claude Code's per-checkout settings file, local and never tracked",
    "benchmarks/locomo/": "mem0ai/memory-benchmarks' tree, quoted by docs/their-harness-parity.md",
    "results/platform/": "Mem0's published results tree, quoted by benchmarks/beam/UPSTREAM.md",
}

#: ``[text](target "title")``: the target is either ``<...>`` or a run with at most one level of
#: balanced parentheses, and an optional title follows it.
LINK = re.compile(
    r"\]\(\s*(?:<([^>\n]+)>|((?:[^()\s]|\([^()\s]*\))+))"
    r"(?:\s+(?:\"[^\"\n]*\"|'[^'\n]*'|\([^()\n]*\)))?\s*\)"
)
TICKED_PATH = re.compile(r"`([A-Za-z0-9_.~/-]+/[A-Za-z0-9_.-]+\.[a-z]{1,5})(?::\d+(?:-\d+)?)?`")
FENCE = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`\n]*`")
DASH = re.compile("[–—]| -- ")
SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:")


def kind(path: str) -> str:
    """``evidence``, ``record``, ``fragment`` or ``live`` for one tracked Markdown path."""
    if _fragment_name(path) is not None:
        return "fragment"
    if path.startswith(EVIDENCE_PREFIXES) or path in EVIDENCE_FILES:
        return "evidence"
    if posixpath.basename(path).startswith("PREREGISTRATION"):
        return "evidence"
    if path in RECORD_FILES or RECORD_NAME.match(path):
        return "record"
    if path.startswith(RECORD_PREFIXES) and posixpath.basename(path) != "README.md":
        return "record"
    return "live"


def _fragment_name(path: str) -> str | None:
    """The path below ``changelog.d/`` (a subfolder included, which the release never reads), or None."""
    folder, _, name = path.partition("/")
    return name if folder == changelog_fragments.FOLDER and name != changelog_fragments.README else None



def known_paths(files: list[str]) -> set[str]:
    """Every tracked file and every directory that holds one."""
    known = set(files)
    for name in files:
        parent = posixpath.dirname(name)
        while parent:
            known.add(parent)
            parent = posixpath.dirname(parent)
    return known


def _from_document(source: str, target: str, known: set[str]) -> bool:
    return posixpath.normpath(posixpath.join(posixpath.dirname(source), target)) in known


def _exists(source: str, target: str, known: set[str]) -> bool:
    """A backticked path may be written from the document's folder or from the repository root."""
    return _from_document(source, target, known) or posixpath.normpath(target) in known


def dashes(text: str) -> int:
    return len(DASH.findall(INLINE_CODE.sub("", FENCE.sub("", text))))


def findings(path: str, text: str, known: set[str]) -> list[str]:
    """What is wrong with one document, as ``path: message`` lines (dashes are counted apart).

    ``known`` is ``known_paths`` of the tracked files; its top-level names decide which backticked
    paths are claims about this repository.
    """
    name = _fragment_name(path)
    if name is not None:
        # A fragment's text is moved into CHANGELOG.md at release, so its links are read from there.
        return changelog_fragments.problems(name, text) + _references(
            path, changelog_fragments.CHANGELOG, text, known)
    which = kind(path)
    if which == "evidence":
        return []
    if which == "record":
        head = "\n".join(text.splitlines()[:BANNER_LINES])
        out = [] if BANNER in head else [
            f"{path}: a record without '{BANNER}' in its first {BANNER_LINES} lines; "
            f"fix: add a line such as '> {BANNER}, true as of <date>.' near its top"
        ]
        body = changelog_fragments.unreleased_body(text) if path == changelog_fragments.CHANGELOG else ""
        if body is None:
            out.append(f"{path}: has no '{changelog_fragments.UNRELEASED}' heading; fix: restore it, holding "
                       f"only the line: {changelog_fragments.POINTER}")
        elif path == changelog_fragments.CHANGELOG and body != changelog_fragments.POINTER:
            out.append(f"{path}: '{changelog_fragments.UNRELEASED}' holds more than its pointer line; fix: move "
                       f"each entry into its own file in {changelog_fragments.FOLDER}/, as its README says")
        return out
    return _references(path, path, text, known)


def _references(path: str, base: str, text: str, known: set[str]) -> list[str]:
    """Broken links and missing backticked paths in ``path``, its links read from ``base``'s folder."""
    out: list[str] = []
    prose = FENCE.sub("", text)
    for match in LINK.finditer(INLINE_CODE.sub("", prose)):
        target = unquote((match.group(1) or match.group(2)).split("#", 1)[0])
        if not target or SCHEME.match(target) or target.startswith("/"):
            continue
        # A renderer resolves a relative link from the document's own folder, never the root.
        if not _from_document(base, target, known):
            out.append(f"{path}: broken link ({target}); fix: point it at a file that exists, written from {base}'s folder, or remove it")
    for match in TICKED_PATH.finditer(prose):
        target = match.group(1)
        if target.split("/", 1)[0] not in known or target.startswith(tuple(ALLOWED_MISSING)):
            continue
        if not _exists(base, target, known):
            out.append(f"{path}: names a path that does not exist (`{target}`); "
                       "fix: correct the path, or write it without backticks if it is not in this repository")
    return out


def tracked(root: Path, *, untracked: bool = True) -> list[str]:
    """Every file git tracks, plus every untracked file it does not ignore unless `untracked=False`.

    Only files that exist on disk are listed. Untracked files count so a new document is checked,
    and can be linked, before it is staged; `untracked=False` gives what a clean checkout holds,
    which is all a committed baseline may record.
    """
    others = ["--others", "--exclude-standard"] if untracked else []
    result = subprocess.run(["git", "ls-files", "-z", "--cached", *others], cwd=root, capture_output=True, check=True)
    names = {os.fsdecode(name) for name in result.stdout.split(b"\0") if name}
    return sorted(name for name in names if (root / name).is_file())


def scan(root: Path) -> tuple[list[str], dict[str, int], list[str]]:
    """Findings, per-file dash counts of live documents, and the files that could not be read."""
    files = tracked(root)
    known = known_paths(files)
    out: list[str] = []
    counts: dict[str, int] = {}
    unread: list[str] = []
    named: set[str] = set()
    # A file in changelog.d/ that is not Markdown would never be folded into a release; name it.
    out += [line for f in files if not f.endswith(".md") and (name := _fragment_name(f)) is not None
            for line in changelog_fragments.problems(name, "")]
    for path in sorted(f for f in files if f.endswith(".md")):
        try:
            text = (root / path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            unread.append(path)
            continue
        out.extend(findings(path, text, known))
        if kind(path) == "live":
            named.update(match.group(1) for match in TICKED_PATH.finditer(FENCE.sub("", text)))
            if n := dashes(text):
                counts[path] = n
    out += [f"ALLOWED_MISSING: no live document names a path under `{prefix}` any more; "
            "fix: remove the entry from ALLOWED_MISSING in scripts/check_docs.py"
            for prefix in sorted(ALLOWED_MISSING) if not any(target.startswith(prefix) for target in named)]
    return out, counts, unread


def ratchet(counts: dict[str, int], baseline: dict[str, int]) -> list[str]:
    """A line for every file whose dash count differs from its recorded count, either way."""
    out = []
    for path in sorted(set(counts) | set(baseline)):
        now, recorded = counts.get(path, 0), baseline.get(path, 0)
        if now > recorded:
            out.append(f"{path}: {now} dashes used as punctuation, baseline {recorded}; "
                       "fix: rewrite the new ones with a comma, a colon, a semicolon, parentheses or a full stop")
        elif now < recorded:
            out.append(f"{path}: {now} dashes, below baseline {recorded}; fix: set {path!r} to {now} in {BASELINE.name}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write-baseline", action="store_true", help="record the current dash counts")
    args = parser.parse_args(argv)
    found, counts, unread = scan(ROOT)
    if unread:
        for path in unread:
            print(f"{path}: could not be read as UTF-8; fix: restore read access and save the document as UTF-8",
                  file=sys.stderr)
        print(f"{len(unread)} file(s) not checked; refusing a clean verdict.", file=sys.stderr)
        return 2
    if args.write_baseline:
        not_in_index = sorted(set(counts) - set(tracked(ROOT, untracked=False)))
        if not_in_index:
            for path in not_in_index:
                print(f"{path}: untracked, so a clean checkout would not match its count", file=sys.stderr)
            print("Stage these documents, or move them aside, before writing the baseline.", file=sys.stderr)
            return 2
        BASELINE.write_text(json.dumps(dict(sorted(counts.items())), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {BASELINE.name}: {sum(counts.values())} dash(es) in {len(counts)} file(s)")
        return 0
    report = found + ratchet(counts, json.loads(BASELINE.read_text(encoding="utf-8")))
    for line in report:
        print(line)
    if report:
        print(
            f"\n{len(report)} finding(s); each line ends with its fix.",
            file=sys.stderr,
        )
        return 1
    print(f"docs check: clean, {sum(counts.values())} recorded dash(es) in {len(counts)} live file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
