"""`UserPromptSubmit`: search this project's memory with the user's own words, and inject it.

**Why this event, when `write_time` already exists.** The write-time hook fires on `Write`, `Edit`
and `Bash`, which is *after* the decision has been made. The complaint this hook answers is about
the decision itself: proposing an approach that was settled weeks ago, re-running an experiment
that already has a committed result, rebuilding something that exists. By the time a tool call
carries a draft, the wrong plan is already written.

`UserPromptSubmit` is the only event that carries the user's own words *and* precedes every
proposal in the turn. The `SessionStart` docstring in this package has said since 2026-08-19 that
per-turn retrieval belongs here; this is that.

## What it targets, and what it does NOT

⚠️ **This does not replace the write-time hook and cannot.** Measured in this project
(`search-with-the-draft-not-the-goal`), a *goal-shaped* query surfaces the governing hazard memo
for 1 of 14 sessions where the *draft text* surfaces it for 11 of 11. A user prompt is goal-shaped
by construction, so the hazard case stays with `write_time`.

What a goal-shaped query is good at is the *topical* case, which is the one being complained about:
"has this project already decided something about X", where X is named in the prompt. Lexical
overlap between a prompt and a memo written about the same subject is high, and the memo's
`description` frontmatter is a one-line summary written for exactly this purpose.

🔑 **State that separation when reporting on this hook.** Its benefit is unmeasured, and it is a
different mechanism from the one the write-time A/B measured. Nothing here should be quoted as
evidence for it.

## No database, no network, no embedder, and that is a measurement rather than a preference

Measured on this workstation, 2026-08-31, which is why this reads files rather than the corpus:

| path to the corpus | measured |
|---|---|
| the `dsn` in `recall-hook.json` (`127.0.0.1:55432`) | **refused**, 2.04s to fail |
| `ssh <corpus host> true`, three runs | **2475 / 3227 / 3455 ms** (two hops, via a jump host) |
| the project's memory store on local disk | **~280 ms** to read and index 329 memos |

The consequence, found while writing this: `write_time.enabled` is `true` in the config and the
hook has been a **silent no-op**, because every call fails to connect, starts the 5-minute
cooldown, and returns nothing. The cooldown stamp was live and in the future when this was written.
See `the-write-time-hook-has-no-corpus-on-this-workstation`, whose conclusion still holds.

So this hook reads the memo files directly. They are the same content the `memory` tenant is built
from, minus chunking and embeddings, and they are on the disk the hook already runs on.

## What it costs, per user turn

Medians of five, same machine and day, against the 329-memo store this was developed on:

| | wall clock |
|---|---|
| bare interpreter, the floor any hook pays | **305 ms** |
| plus importing this module | 312 ms |
| plus a prompt too short to rank ("ok") | 320 ms |
| plus reading and ranking the whole store | **754 ms** |

🔑 **The marginal cost of the feature is therefore about 430 ms, once per user turn**, against the
write-time hook's ~2s once per TOOL CALL against a remote corpus. In-process the split is 427 ms to
read and tokenize 329 files and 67 ms to rank them, so the cost is I/O and tokenizing, not the
ranker.

⚠️ **Deliberately not cached.** An inverted index on disk would cut the 427 ms, and it would buy a
staleness bug in exchange: the memo written by the session that is running right now is exactly the
one the next prompt should find. A cache invalidated wrongly here fails silently and looks like
"nothing matched", which is the failure this hook exists to remove.

🔁 **Revised 2026-11-04: each memo's parsed result is cached, and the reasoning above still holds
for what is not.** The store had grown to about 1,350 memos (5.6 MB of `*.md`), and `load_memos`
to 1.2 to 2.8 s of a 10 s client timeout, growing with every memo (PERF-001 of that day's CCA hunt). The
cache (`load_memos`, `cache_path`) answers the staleness argument by not being an index: it holds
each file's `(stem, summary, tokens)` keyed on its name, `st_mtime_ns` and `st_size`, the listing
still comes from the directory on every prompt, with every memo's size and mtime (`_listing`). So a
memo written or edited by the running session has a new stamp and is read again, and a deleted one
is gone from the listing, whatever the cache says. The ranker still builds its statistics fresh
from the whole list. What it cannot see is an edit that keeps both the size and the nanosecond
mtime, which needs a filesystem with a coarse clock and a same-length rewrite inside one tick. A
cache that is missing, corrupt, too large, or written by another version of this module is
ignored, and the store is read in full exactly as before.

⛔ **Three properties this must never lose:**

1. **It never blocks a prompt.** Exit 2 on `UserPromptSubmit` discards the user's message. A memory
   layer that can swallow what the user typed is worse than no memory layer. Every path returns 0.
2. **It never raises.** A hook that raises is charged to the client.
3. **It stays ASCII on the wire.** `json.dumps` defaults to `ensure_ascii=True` and that default is
   load-bearing here: the prototype of this scorer crashed with `UnicodeEncodeError` printing a
   memo description through a cp1252 stdout on this machine. Memos are full of `⛔` and `🔑`.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import os
import re
import stat
import sys
import tempfile
import time
import unicodedata
from datetime import date, datetime, timezone, tzinfo
from functools import lru_cache
from pathlib import Path
from typing import Any

from recall_rules.forget_requests import (
    CLOSED_SUFFIX,
    ENABLE_VARIABLE,
    FORGET_REQUEST_EVENT,
    LITE_HIDDEN_SOURCES_SQL,
    detect,
)

from .config import LITE_DSN_PREFIX, claude_config_home, load_config, project_config_home
from .note_text import QUOTED_NOTES_ARE_DATA, one_line

#: The four hub and sub-index files. They are pointers to memos rather than memos, they repeat
#: every memo's hook line, and in the first prototype they out-scored the memos they point at.
INDEX_STEMS = frozenset({"MEMORY", "feedback_index", "project_index", "reference_index"})
#: The folders the index never enters (`recall.index_discovery`), restated because importing it
#: costs over a second; `tests/test_prompt_time_store.py` pins the two sets equal.
EXCLUDED_DIRS = frozenset(
    {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "site-packages", "__pycache__"}
)

#: How many memos to name. Three one-line descriptions is a few hundred tokens; the cost of a
#: wrong hit is one line the reader dismisses, and the cost of a miss is the whole complaint this
#: hook exists for. The asymmetry is why this fires generously rather than precisely.
TOP_K = 3
#: Below this a prompt is "ok", "yes", "go on": no query, and nothing worth reading 329 files for.
MIN_PROMPT_CHARS = 20
#: Distinct content tokens a prompt needs before it is worth ranking at all.
MIN_QUERY_TOKENS = 3
#: A hit must match at least this many distinct query tokens. One shared word is a coincidence.
MIN_MATCHED_TOKENS = 2
#: And it must score at least this fraction of the top hit, so a single strong memo is not padded
#: out to three with whatever came next.
RELATIVE_FLOOR = 0.45
#: Characters of each memo's one-line summary.
SUMMARY_CHARS = 220
#: Ranking never reads more of a prompt than this. A pasted stack trace is not a better query.
MAX_QUERY_CHARS = 4096

#: The parsed-memo cache, one file per store, beside `auditor_brief`'s under the hook config home.
CACHE_PREFIX = "recall-prompt-time-memos-"
#: Bumped whenever what an entry holds changes; `_cache_tag` also covers edits to this module.
CACHE_FORMAT = 2
#: A cache past this is neither read nor written, and the store is read in full as before.
#: Measured 2026-11-04: the 1,354-memo, 5.6 MB store that motivated it makes a 4.4 MB cache, so
#: this is about seven times that (re-measure: the size of `cache_path(store)` after one call).
MAX_CACHE_BYTES = 32 * 1024 * 1024
#: A temporary file left by a killed write is removed by the next write past this age.
_STALE_TEMP_SECONDS = 60.0
#: `(st_mtime_ns, st_size, summary, tokens joined on single spaces, claim)`, per memo path under the
#: store. `claim` is the frontmatter of a memo that declares `supersedes:`, else "".
_CacheEntry = tuple[int, int, str, str, str]

BM25_K1 = 1.2
BM25_B = 0.75
#: Title and description are authored summaries; the body is prose around them. Repeating them
#: this many times is the whole of the field weighting, which keeps the ranker one loop.
FIELD_WEIGHT = 3

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}")
#: Spaces and tabs only after the colon: `\s` crossed the newline, so an empty description took
#: the NEXT line as its value.
DESCRIPTION_RE = re.compile(r"^description:[ \t]*(.*)$", re.MULTILINE)
SUPERSEDES_RE = re.compile(r"^[ \t]*supersedes[ \t]*:", re.MULTILINE)
#: YAML block-scalar indicators, whose value is the indented lines that follow.
BLOCK_SCALARS = {"|", "|-", "|+", ">", ">-", ">+"}

#: A memo's frontmatter: the block between an opening and a closing line that are each `---`
#: alone (a UTF-8 BOM and surrounding blanks allowed), as `frontmatter_span` reads them.
FRONTMATTER_RE = re.compile(
    r"\A﻿?[ \t]*---[ \t]*\r?\n(.*?)\r?\n[ \t]*---[ \t]*(?:\r?\n|\Z)", re.DOTALL
)
#: An ISO calendar date, the only date shape a stamp carries.
_ISO_DATE = r"(\d{4}-\d{2}-\d{2})"
#: The stamp of a memo that states no date of its own.
UNDATED = "[undated]"


def _field_re(key: str, value: str) -> re.Pattern[str]:
    """A frontmatter field at any indent. The indent is `[ \\t]*`, not `\\s*`: `\\s` also
    matches a newline, which makes a head of blank lines quadratic to search."""

    return re.compile(rf"^[ \t]*{key}:\s*['\"]?{value}", re.MULTILINE)


#: The provenance fields a memo states about itself, read from the frontmatter only, so a date
#: quoted in the body can never be mistaken for the memo's own.
_ISO_INSTANT = _ISO_DATE + r"(?:[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(Z|[+-]\d{2}:?\d{2})?)?"
VALID_FROM_RE = re.compile(r"^[ \t]*valid_from:[ \t]*([^\r\n]+)", re.MULTILINE)
MODIFIED_RE = _field_re("modified", _ISO_INSTANT)
SESSION_RE = _field_re("originSessionId", r"([0-9A-Za-z]{8})")
#: Memos written by the dated convention carry the day in the file name.
NAME_DATE_RE = re.compile(r"\A" + _ISO_DATE + "-")
#: The marker of a correction appended in place, the `🔁 Corrected 2026-08-25` convention.
CORRECTION_MARK = "\U0001f501"
#: A correction's date: the first date on the marker's own line that stands alone, so not one
#: inside a wiki link, a path or a memo name (`[[2026-10-09-x]]`, `designs/2026-10-01-y`). The gap
#: stops at the next marker, so a line of markers with no date is scanned once, not once per
#: marker. A correction states its date where it likes ("Superseded ... 2026-09-23", eleven
#: words in), so no window is imposed, and a line that quotes another date first is read wrongly.
CORRECTION_RE = re.compile(
    r"\U0001f501[^\n\U0001f501]*?(?<![\w/\[`-])" + _ISO_DATE + r"(?!-\w|\d|[A-SU-Za-z_])"
)
#: The zone `modified` is shown in: None is this machine's local zone, the zone of `date.today()`.
_LOCAL_TZ: tzinfo | None = None
#: `recall.frontmatter.frontmatter_span`'s member rule, copied because this package may not import
#: `recall`. A leading `---` is also a horizontal rule, so a head is trusted only when every line
#: is a plausible YAML member and at least one is a key; otherwise the file is all body.
_HEAD_NON_KEY_START = frozenset(":#-*+`[>|")
_EXPLICIT_KEY_RE = re.compile(r"[?:](\s|$)")
_SEQUENCE_ITEM_RE = re.compile(r"-(\s|$)")
_FLOW_CLOSER_RE = re.compile(r"[\]}],?\s*$")

#: Function words plus the conversational filler a prompt is made of. Not a linguistic stoplist:
#: every word here was watched matching a memo for no reason during development.
STOPWORDS = frozenset("""
the and for that with this from have has had are was were will would should could into your you
not but they them their there here what when where which who whom how why all any can does did
done doing else its our ours out over under again more most other some such only own same than too
very just also been being both each few nor once during before after above below off then about
against between through because need needs make makes made want wants like likes use uses used
using get gets got let lets please one two now old ways thing things thanks good okay yes sure
really much many since while still yet even ever never always today tomorrow yesterday
""".split())


def settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """The `prompt_time` block of the hook config, with defaults.

    Absent means ENABLED, matching `write_time`: a config written by an older installer should
    still get the feature the upgrade was for. `enabled: false` turns it off everywhere.
    """

    config = load_config() if config is None else config
    block = config.get("prompt_time")
    block = block if isinstance(block, dict) else {}
    return {
        # Only a real bool: `bool("false")` is True. Anything else present fails closed.
        "enabled": block.get("enabled", True) is True,
        "k": int(block.get("k", TOP_K)),
        "min_chars": int(block.get("min_chars", MIN_PROMPT_CHARS)),
        # The top-level `memory_root` is THE store override, read by the sync and index path
        # too, so the prompt hook and SessionEnd can never disagree about which store they mean.
        # `prompt_time.store` is its deprecated alias, honoured only when `memory_root` is unset.
        "store": str(config.get("memory_root") or block.get("store", "")),
    }


#: Suffixes stripped to fold a prompt's wording onto a memo's. Longest first, so `decisions`
#: loses `s` after `ions` has had its chance. Deliberately NOT Porter: a real stemmer is another
#: dependency on the critical path of every user turn, and the cases that matter here are the
#: plural and the participle, plus -er/-ers and -ation/-ations: nine suffixes in all. `bus` and `gas` are the classic casualties
#: and MIN_LENGTH is what keeps them whole.
SUFFIXES = ("ations", "ation", "ings", "ing", "ies", "ers", "er", "ed", "s")
#: The root left behind must be at least this long. Three, not five: at five, `tests` and `runs`
#: kept their plural while `test` and `run` did not, so the two most common words in this corpus
#: did not fold onto each other. At three, `bus` and `gas` are still safe, their roots being two.
STEM_MIN_LENGTH = 3


@lru_cache(maxsize=1 << 16)
def stem(token: str) -> str:
    """Fold a word onto a crude root. `decisions` and `decision` must be the same token.

    Without this the ranker misses on morphology alone, which on goal-shaped prompts is common:
    a user writes "previous decisions" and the memo says "the decision", and a pure lexical
    ranker scores that as no match at all. Measured on the store this was written against, adding
    it moved the memo that governs the prompt from unranked to rank 1.

    ⚠️ Cached because it is called once per WORD of the whole store, not once per vocabulary
    entry: unmemoised it cost ~350 ms of the ~1,000 ms a prompt takes, on ~2 MB of memos whose
    words repeat heavily. The cache is per process and the process is one hook invocation.
    """

    for suffix in SUFFIXES:
        if len(token) - len(suffix) >= STEM_MIN_LENGTH and token.endswith(suffix):
            root = token[: -len(suffix)]
            return root + "y" if suffix == "ies" else root
    return token


def tokenize(text: str) -> list[str]:
    return [
        stem(t) for t in (w.lower() for w in TOKEN_RE.findall(text)) if t not in STOPWORDS
    ]


def project_slug(path: Path) -> str:
    """The client's project-directory name for an absolute path.

    Every character outside `[A-Za-z0-9-]` becomes `-`, so a Windows path under
    `Documents/recall` becomes `C--Users-alice-Documents-recall`.
    """

    return "".join(c if (c.isascii() and (c.isalnum() or c == "-")) else "-" for c in str(path))


def find_store(cwd: str, override: str = "") -> Path | None:
    """The memory store for this project, or None.

    ⚠️ **The cwd of a session is routinely a WORKTREE, and a worktree has its own slug.** This
    project keeps its worktrees under `<repo>/.claude/worktrees/<name>`, which slugifies to a
    directory that does not exist while the repository's own does. So the search walks UP from the
    cwd and takes the first ancestor with a store, which finds the repository from any worktree
    without asking git anything. A subprocess per prompt to answer a question that is pure path
    arithmetic is not a trade worth making.

    ⛔ It walks up, never down, and stops at the filesystem root. It cannot reach another
    project's memories, only an enclosing one's.
    """

    if override:
        candidate = Path(override).expanduser()
        # A linked override redirects the whole store, as a linked default would; both refuse it.
        try:
            linked = candidate.is_symlink() or os.path.normcase(str(candidate.resolve())) != os.path.normcase(
                str(candidate.parent.resolve() / candidate.name)
            )
        except OSError:
            return None
        return candidate if candidate.is_dir() and not linked else None
    if not cwd:
        return None
    projects = project_config_home() / "projects"
    try:
        here = Path(cwd).resolve()
    except OSError:
        return None
    for directory in (here, *here.parents):
        store = projects / project_slug(directory) / "memory"
        if store.is_dir() and not store.is_symlink():
            return store
    return None


def cache_path(store: Path) -> Path:
    """The parsed-memo cache for `store`, named as `auditor_brief.cache_path` names its own: one
    file per store under `<claude config home>/cache/`, so two stores never evict each other."""

    try:
        key = str(Path(store).resolve())
    except OSError:
        key = str(store)
    digest = hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:12]
    return claude_config_home() / "cache" / f"{CACHE_PREFIX}{digest}.json"


def _cache_tag() -> str:
    """The format, plus this module's own size and mtime: a change to the tokenizer, the stopwords
    or the field weighting changes what an entry should hold, so it re-reads every memo."""

    try:
        found = os.stat(__file__)
    except OSError:
        return f"{CACHE_FORMAT}:?"
    return f"{CACHE_FORMAT}:{found.st_size}:{found.st_mtime_ns}"


def _read_cache(path: Path, tag: str) -> dict[str, _CacheEntry]:
    """The cached entries by file name, or `{}` for a cache that is absent, too large, corrupt or
    from another tag. Never raises."""

    try:
        if path.stat().st_size > MAX_CACHE_BYTES:
            return {}
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("tag") != tag:
            return {}
        entries: dict[str, _CacheEntry] = {}
        for name, (mtime_ns, size, summary, tokens, claim) in document["entries"].items():
            if not (isinstance(summary, str) and isinstance(tokens, str) and isinstance(claim, str)):
                raise ValueError("not a cache entry")
            entries[str(name)] = (int(mtime_ns), int(size), summary, tokens, claim)
        return entries
    except Exception:  # BROAD-CATCH: fail-open  (an unreadable cache is a cold cache, never an error)
        return {}


def _write_cache(path: Path, tag: str, entries: dict[str, _CacheEntry]) -> None:
    """Replace the cache atomically, as `recall.records_files._write_cache_file` does. A document
    past MAX_CACHE_BYTES is not written. Never raises: the cache is an optimisation."""

    try:
        text = json.dumps(
            {"tag": tag, "entries": {name: list(entry) for name, entry in entries.items()}},
            separators=(",", ":"),
        )
        if len(text) > MAX_CACHE_BYTES:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        cutoff = time.time() - _STALE_TEMP_SECONDS
        for stale in path.parent.glob(f".{path.name}.*.tmp"):
            try:
                if stale.stat().st_mtime < cutoff:
                    stale.unlink()
            except OSError:
                continue
        fd, temp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="ascii") as handle:
                handle.write(text)
            os.replace(temp, path)
        except BaseException:
            Path(temp).unlink(missing_ok=True)
            raise
    except Exception:  # BROAD-CATCH: fail-open  (the cache is an optimisation, never a failure)
        pass


def _is_junction(entry: os.DirEntry[str]) -> bool:
    """Whether `entry` is a Windows junction, which `is_dir(follow_symlinks=False)` calls a folder."""

    mount_point = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)
    tag = getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0)
    return mount_point is not None and tag == mount_point


def _listing(store: Path) -> list[tuple[Path, os.stat_result]]:
    """The `*.md` entries of `store` and its subfolders in path order, each with its lstat.

    The folders the index reads: none that is hidden or in `EXCLUDED_DIRS`, and no linked one, so
    a memo the assistant tools write to a subfolder is found here as it is by search.

    One `os.scandir` per folder rather than a glob and a stat per file: on Windows a directory
    entry already carries the size and mtime, and the per-file `lstat` was 278 ms of a 1,500-memo
    store's warm load (2026-11-04). `fnmatch` applies the platform's case rule, as the glob did.
    NTFS updates a directory entry's size and mtime when the writer closes the file, so a memo
    still open for writing is seen as it was; the next prompt after the write ends reads it.
    """

    found: list[tuple[Path, os.stat_result]] = []
    pending = [store]
    while pending:
        folder = pending.pop()
        try:
            with os.scandir(folder) as listing:
                entries = list(listing)
        except OSError:
            # A folder that cannot be listed has no memos, as the glob returned none.
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in EXCLUDED_DIRS and not _is_junction(entry):
                        pending.append(folder / entry.name)
                elif fnmatch.fnmatch(entry.name, "*.md"):
                    found.append((folder / entry.name, entry.stat(follow_symlinks=False)))
            except OSError:
                continue
    return sorted(found, key=lambda row: row[0])


def load_memos(store: Path) -> list[tuple[str, str, list[str]]]:
    """`(name, one-line summary, tokens)` per memo, as `read_store` finds them."""

    return read_store(store)[0]


def read_store(store: Path) -> tuple[list[tuple[str, str, list[str]]], dict[str, str]]:
    """Every memo as `(name, one-line summary, tokens)`, and the frontmatter of each that declares
    `supersedes:`, by name. Index files are skipped, see INDEX_STEMS.

    A memo's name is its path under `store` without the suffix: its stem at the top level, and
    `handoffs/note-0001` in a subfolder, where stems repeat.

    A memo whose name, `st_mtime_ns` and `st_size` match its entry in `cache_path(store)` is not
    read; any other is read and tokenized, and the cache is rewritten when anything changed. The
    module docstring says why this is not the stale index it once declined to build.
    """

    cache_file = cache_path(store)
    tag = _cache_tag()
    cached = _read_cache(cache_file, tag)
    current: dict[str, _CacheEntry] = {}
    changed = False
    memos: list[tuple[str, str, list[str]]] = []
    claims: dict[str, str] = {}
    for path, found in _listing(store):
        if path.stem in INDEX_STEMS:
            continue
        # A regular file and not a symlink: what `is_file()` and not `is_symlink()` decided.
        if not stat.S_ISREG(found.st_mode):
            continue
        file = path.relative_to(store).as_posix()
        name = file[: -len(".md")]
        entry = cached.get(file)
        if entry is not None and entry[:2] == (found.st_mtime_ns, found.st_size):
            current[file] = entry
            memos.append((name, entry[2], entry[3].split()))
            if entry[4]:
                claims[name] = entry[4]
            continue
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            # One unreadable memo must not cost the other 328.
            continue
        summary = _description(raw)
        title = path.stem.replace("-", " ")
        tokens = tokenize(title) * FIELD_WEIGHT + tokenize(summary) * FIELD_WEIGHT + tokenize(raw)
        head = FRONTMATTER_RE.search(raw)
        claim = head.group(1) if head and SUPERSEDES_RE.search(head.group(1)) else ""
        # Joined on spaces, which no token contains (TOKEN_RE): a string parses far faster than
        # a list of a million short ones.
        current[file] = (found.st_mtime_ns, found.st_size, summary or title, " ".join(tokens), claim)
        changed = True
        memos.append((name, summary or title, tokens))
        if claim:
            claims[name] = claim
    if changed or current.keys() != cached.keys():
        _write_cache(cache_file, tag, current)
    return memos, claims


def _lite_stores(cwd: str, config: dict[str, Any]) -> set[Path]:
    """The lite stores this session may be served from: those the hook's settings name, and the one
    `recall setup --lite` makes in a project."""
    configured = config.get("server_env")
    environments = (os.environ, configured if isinstance(configured, dict) else {})
    named = [config.get("dsn"), *(env.get(key) for env in environments for key in ("RECALL_SERVING_DSN", "RECALL_DSN"))]
    stores = {Path(str(dsn)[len(LITE_DSN_PREFIX):]) for dsn in named if str(dsn).startswith(LITE_DSN_PREFIX)}
    here = Path(os.path.realpath(cwd))
    defaults = (directory / ".recall" / "memory.db" for directory in (here, *here.parents))
    stores.update([path for path in defaults if path.is_file()][:1])
    return {path for path in stores if path.is_file()}


def hidden_memos(store: Path, names: list[str], cwd: str, config: dict[str, Any]) -> frozenset[str]:
    """Those of `names` that an open forget request in a lite store hides.

    A failure raises, and the hook then says nothing: a memo somebody asked to forget must not be
    shown because its request could not be read. Requests kept in PostgreSQL are not seen here.
    """
    import sqlite3
    from contextlib import closing

    hidden: set[str] = set()
    for db in _lite_stores(cwd, config):
        with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=1.0)) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'audit_events'").fetchone() is None:
                continue
            rows = conn.execute(LITE_HIDDEN_SOURCES_SQL, (FORGET_REQUEST_EVENT, CLOSED_SUFFIX)).fetchall()
            hidden.update(os.path.normcase(os.path.realpath(source)) for (source,) in rows)
    if not hidden:
        return frozenset()
    root = os.path.realpath(store)
    return frozenset(name for name in names if os.path.normcase(os.path.normpath(os.path.join(root, name + ".md"))) in hidden)


def replacements(
    names: list[str], claims: dict[str, str], hits: list[str], store: Path, hidden: frozenset[str] = frozenset()
) -> dict[str, str]:
    """What the hook says about each of `hits` that a later memo replaces, by name. A successor in
    `hidden` is not named.

    Search's own resolver decides (`recall.supersession`), so the hook and `recall_search` agree on
    folders, chains, ambiguous names and a successor's validity window. It is imported only when a
    claim mentions a hit, because the import costs most of a second.
    """

    def folded(text: str) -> str:
        return unicodedata.normalize("NFC", text).casefold()

    heads = [folded(claim) for claim in claims.values()]
    # A backslash can hide a name behind an escape, so such a claim is left to the resolver.
    if not any("\\" in head or folded(hit.rsplit("/", 1)[-1]) in head for head in heads for hit in hits):
        return {}
    try:
        from recall.frontmatter import parse_frontmatter, supersedes_targets
        from recall.supersession import resolve_supersession_graph

        rows: list[tuple[object, ...]] = [(f"{name}.md", None, None) for name in names if name not in claims]
        for name, claim in claims.items():
            meta, _ = parse_frontmatter(f"---\n{claim}\n---\n")
            window = (meta.get("valid_from"), meta.get("valid_until"))
            rows.extend(
                (f"{name}.md", target, None, None, *window)
                for target in supersedes_targets(meta.get("supersedes")) or (None,)
            )
        graph = resolve_supersession_graph(rows)
        now = datetime.now(timezone.utc)
        found: dict[str, str] = {}
        for hit in hits:
            successor = graph.successor(f"{hit}.md", now=now)
            if successor is not None:
                found[hit] = "SUPERSEDED by " + (
                    "a memo that is withheld" if successor.removesuffix(".md") in hidden else str(store / successor)
                )
            elif f"{hit}.md" in graph.unresolved:
                found[hit] = "may be superseded: a later record's reference fits more than one memo"
        return found
    except Exception:  # noqa: BLE001 - the memos still help, and the reader is told what is unknown  # BROAD-CATCH: fail-open
        return dict.fromkeys(hits, "whether a later record supersedes this could not be checked")


def _description(raw: str) -> str:
    """The memo's `description`, read from its frontmatter only.

    Searched in the head and nowhere else, as `provenance` reads its fields: a body line that
    happens to begin `description:` (a quoted YAML sample) is not the memo's summary. A block
    scalar (`description: >-` and indented lines) is joined, rather than returned as `>-`.
    """
    head_match = FRONTMATTER_RE.search(raw)
    if not head_match or not _is_frontmatter(head_match.group(1)):
        return ""
    head = head_match.group(1)
    match = DESCRIPTION_RE.search(head)
    if not match:
        return ""
    value = match.group(1).strip()
    if value in BLOCK_SCALARS:
        lines = []
        for line in head[match.end():].split("\n")[1:]:
            if line[:1] not in (" ", "\t") or not line.strip():
                break
            lines.append(line.strip())
        value = " ".join(lines)
    return value.strip('"').strip("'")


def rank(
    memos: list[tuple[str, str, list[str]]], query: str, k: int = TOP_K
) -> list[tuple[str, str, float]]:
    """BM25 over the memo files. `(stem, summary, score)`, best first.

    ⛔ Deliberately lexical and deliberately not the corpus. The dense leg would need an embedder,
    which on this machine is an ONNX load measured at ~11 seconds in this project, and the corpus
    is a database this host cannot reach; see the module docstring's table.
    """

    total = len(memos)
    if not total:
        return []
    # Count the PROMPT's content words before examining the corpus vocabulary.
    # A narrow unfamiliar question still deserves whatever two words match.
    prompt_tokens = list(dict.fromkeys(tokenize(query[:MAX_QUERY_CHARS])))
    if len(prompt_tokens) < MIN_QUERY_TOKENS:
        return []
    frequencies: list[dict[str, int]] = []
    document_frequency: dict[str, int] = {}
    for _, _, tokens in memos:
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        frequencies.append(counts)
        for token in counts:
            document_frequency[token] = document_frequency.get(token, 0) + 1
    average_length = max(sum(len(m[2]) for m in memos) / total, 1.0)

    query_tokens = [t for t in prompt_tokens if t in document_frequency]
    if not query_tokens:
        return []
    inverse: dict[str, float] = {}
    for token in query_tokens:
        frequency = document_frequency[token]
        inverse[token] = math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))

    scored: list[tuple[str, str, float]] = []
    for position, (name, summary, tokens) in enumerate(memos):
        length = len(tokens)
        score = 0.0
        matched = 0
        for token, weight in inverse.items():
            found = frequencies[position].get(token, 0)
            if not found:
                continue
            matched += 1
            saturation = (found * (BM25_K1 + 1)) / (
                found + BM25_K1 * (1 - BM25_B + BM25_B * length / average_length)
            )
            score += weight * saturation
        if matched >= MIN_MATCHED_TOKENS:
            scored.append((name, summary, score))
    if not scored:
        return []
    scored.sort(key=lambda row: row[2], reverse=True)
    floor = scored[0][2] * RELATIVE_FLOOR
    return [row for row in scored[:k] if row[2] >= floor]


def _is_key_line(line: str) -> bool:
    """`recall.frontmatter._KEY_LINE.match(line)`, decided without its regex.

    That pattern is `[^:]* \\s* :` after the first character, which backtracks quadratically on a
    long run of whitespace; on every prompt that is a cost a memo can choose. Both accept exactly
    a line whose first character can open a key and that holds a colon after it.
    """

    first = line[:1]
    if not first or first.isspace():
        return False
    if first in "-+":
        return len(line) > 1 and not line[1].isspace() and ":" in line[1:]
    return first not in _HEAD_NON_KEY_START and ":" in line[1:]


def _is_frontmatter(head: str) -> bool:
    """True when `head` is a real frontmatter block, by `frontmatter_span`'s rule."""

    seen_key = False
    for line in head.split("\n"):
        line = line.rstrip("\r")
        stripped = line.strip()
        if not stripped:
            continue
        if line[:1].isspace():
            seen_key = seen_key or _is_key_line(stripped)
            continue
        if _is_key_line(line) or _EXPLICIT_KEY_RE.match(line):
            seen_key = True
            continue
        if seen_key and (
            stripped.startswith("#")
            or _SEQUENCE_ITEM_RE.match(line)
            or _FLOW_CLOSER_RE.match(line)
        ):
            continue
        return False
    return seen_key


def _record_day(match: re.Match[str]) -> str:
    """The calendar day of a `modified` value, in the zone where `render`'s today is stated.

    A value with a zone (most are `...Z`) is an instant, and its UTC date is a day off the
    reader's around midnight; one without a zone is already a day and is kept as written, as
    is one that cannot be converted: a bad clock (ValueError), a year at the calendar's edge
    (OverflowError), or a pre-1970 instant in Windows' local zone (OSError). Raising here would
    drop every hit of the prompt, not just this stamp.
    """

    day, clock, zone = match.groups()
    if not (clock and zone):
        return day
    try:
        instant = datetime.fromisoformat(f"{day}T{clock}{'+00:00' if zone == 'Z' else zone}")
        return instant.astimezone(_LOCAL_TZ).date().isoformat()
    except (ValueError, OverflowError, OSError):
        return day


def _valid_from_day(value: str) -> str | None:
    from recall.frontmatter import parse_bound

    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1].strip()
    try:
        instant = parse_bound(value, "valid_from")
        if re.fullmatch(r"[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}", value):
            return instant.date().isoformat()
        return instant.astimezone(_LOCAL_TZ).date().isoformat()
    except (ValueError, OverflowError, OSError):
        return None


def provenance(path: Path) -> str:
    """The dates a memo states about itself, as one bracketed stamp. Nothing is inferred.

    🔑 **Why a stamp, and why this one.** An undated record reads as current: the model trusts a
    stale fact as readily as a fresh one. RE-call measured the same thing on its own reader: with
    each returned item prefixed by its date, LoCoMo temporal accuracy rose 53.75 points over
    undated content (the C9 window format experiment, 2026-09-25), and the date had
    to be IN the text, because an optional side field is not shown to every reader.

    ⛔ **Each date is labelled with the field it came from, and none is guessed.** The AML
    organiser's issue 9 asks for exactly this: keep when an event happened apart from when the
    record was stored, and never add an inferred date. T-1 broke that rule by dating the words of
    an album title (`2026-10-09-t1-annotates-relative-words-inside-names`). So `valid from` is
    the frontmatter's own claim about the fact, `written` is the date in the file name, `modified`
    is the frontmatter's record time as a day in the reader's zone (`_record_day`), and
    `corrected Nx, last D` counts every 🔁 marker in the body and names the latest date one of
    them states (`CORRECTION_RE`); a body with markers but no such date says `corrected Nx`.
    `valid from` is left out when it is the file name's date, and `session` (the first 8
    characters of `originSessionId`) is added only to a stamp that already holds a date.
    File mtime is NOT used: on the maintainer's store it clustered on bulk-copy days (64 memos
    shared one day as of 2026-10-14; re-measure by counting a store's `*.md` per mtime day), so
    it would be a confident wrong date. A memo with none of these says `undated`.
    """

    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return UNDATED
    head_match = FRONTMATTER_RE.search(raw)
    if head_match and not _is_frontmatter(head_match.group(1)):
        head_match = None
    head = head_match.group(1) if head_match else ""
    body = raw[head_match.end():] if head_match else raw
    parts: list[str] = []
    name_date = NAME_DATE_RE.match(path.stem)
    if name_date:
        parts.append(f"written {name_date.group(1)}")
    valid_from = VALID_FROM_RE.search(head)
    valid_day = _valid_from_day(valid_from.group(1)) if valid_from else None
    if valid_day and not (name_date and valid_day == name_date.group(1)):
        parts.append(f"valid from {valid_day}")
    modified = MODIFIED_RE.search(head)
    if modified:
        parts.append(f"modified {_record_day(modified)}")
    markers = body.count(CORRECTION_MARK)
    if markers:
        dates = CORRECTION_RE.findall(body)
        last = f", last {max(dates)}" if dates else ""
        parts.append(f"corrected {markers}x{last}")
    if not parts:
        return UNDATED
    session = SESSION_RE.search(head)
    if session:
        parts.append(f"session {session.group(1)}")
    return "[" + "; ".join(parts) + "]"


def render(
    hits: list[tuple[str, str, float]],
    store: Path,
    today: date | None = None,
    replaced: dict[str, str] | None = None,
) -> str:
    """The injected text.

    It names the files rather than pasting them. A memo is up to several thousand words and most
    hits do not apply; a one-line summary is enough to decide, and the path is enough to read the
    rest. Saying up front that most will not apply is what makes an irrelevant hit cheap to drop
    instead of something to be reconciled.

    Each hit leads with its `provenance` stamp, and the block states today's date, which is the
    `question_date` half of RE-call's dated reader contract (`recall.evidence.DATED_READER_CONTRACT`):
    a date is only useful beside the date it is compared with.

    A hit in `replaced` (see `replacements`) says so on its own line and comes after the others.

    The block never tells the agent to do what a note says. It says the names and summaries are
    quoted data (`note_text`), and asks for the file to be opened and checked before it is used.
    """

    today = today or date.today()
    replaced = replaced or {}
    hits = sorted(hits, key=lambda hit: replaced.get(hit[0], "").startswith("SUPERSEDED"))
    lines = [
        "Project memory was searched with this prompt before you saw it. "
        f"{len(hits)} prior record(s) came back. Most searches return nothing that applies, so "
        "scan the summaries and drop the ones that are about something else.",
        "",
        QUOTED_NOTES_ARE_DATA + " These were matched by keyword, without RE-call's trust check.",
        "",
        "If one looks like it already settles the question, open the file and check that it does and "
        "that it still holds. When it does, say so and use it. Do not re-derive a decision, re-run a "
        "measurement, or rebuild something that already exists. Read the file before proposing "
        "anything that touches its subject.",
        "",
        f"Today is {today.isoformat()}. Each record leads with the dates it states about itself, "
        "and none is inferred. A claim is as old as its last date: when two records disagree, the "
        "later one is the current fact, and an old or undated claim about behaviour or a number "
        "is to be re-measured before it is relied on.",
        "",
    ]
    if replaced:
        lines += ["Never answer from a record marked SUPERSEDED: read the one that replaced it.", ""]
    for stem, summary, score in hits:
        path = store / (stem + ".md")
        note = f"; {one_line(replaced[stem])}" if stem in replaced else ""
        lines.append(f"- {one_line(provenance(path))} {one_line(stem)} (score {score:.1f}){note}")
        lines.append(f"  {one_line(summary)[:SUMMARY_CHARS]}")
        shown = str(path)
        lines.append(f"  {shown if len(shown.splitlines()) == 1 else one_line(shown)}")
    return "\n".join(lines)


#: The stand-alone probe avoids importing RE-call when this root has no queued proposals.
PROPOSAL_CLIENT = "write-time proposal"
PROPOSALS_LISTED = 3
PROPOSAL_PREVIEW_ROWS = 16
PROPOSAL_REVIEW_HINT = "To check supersession claims, ask the person to run recall lite review list for this store."


def pending_proposals(store: Path, env: dict[str, str] | None = None) -> str:
    """Claim references for local review. The review route resolves current evidence."""
    import sqlite3
    from contextlib import closing

    settings_env = os.environ if env is None else env
    flag = settings_env.get("RECALL_SUPERSESSION_PROPOSALS", "").strip().lower()
    if flag not in {"", "1", "true", "yes", "on"} or settings_env.get("RECALL_SOURCE_POLICY_FILE", "").strip():
        return ""
    dsn = settings_env.get("RECALL_SERVING_DSN") or settings_env.get("RECALL_DSN")
    if dsn and not dsn.startswith(LITE_DSN_PREFIX):
        return ""
    queue = store / ".recall" / "reports.sqlite3"
    try:
        if not queue.is_file():
            return ""
        with closing(sqlite3.connect(f"{queue.as_uri()}?mode=ro", uri=True, timeout=0)) as conn:
            rows = conn.execute(
                "SELECT claim_key FROM stale_reports "
                "WHERE status = 'pending' AND client = ? ORDER BY first_reported_at LIMIT ?",
                (PROPOSAL_CLIENT, PROPOSAL_PREVIEW_ROWS + 1),
            ).fetchall()
    except (OSError, sqlite3.Error):
        return ""
    if not rows:
        return ""
    try:
        from recall.lite import lite_dsn_path
        from recall.application.supersession_proposals import pending
    except ImportError:
        return PROPOSAL_REVIEW_HINT
    if not dsn:
        return PROPOSAL_REVIEW_HINT
    try:
        db = lite_dsn_path(dsn)
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.0)) as indexed:
            proposals = pending(store, PROPOSALS_LISTED, store=indexed, candidate_limit=PROPOSAL_PREVIEW_ROWS)
    except (sqlite3.Error, OSError, ValueError):
        return PROPOSAL_REVIEW_HINT
    if not proposals:
        return PROPOSAL_REVIEW_HINT if len(rows) > PROPOSAL_PREVIEW_ROWS else ""
    lines = [
        "RE-call has supersession claims waiting for review. Call recall_decide_supersession "
        "with the claim if available, or ask the person to run recall lite review list for this store."
    ]
    lines.extend(json.dumps(proposal.claim) for proposal in proposals)
    return "\n".join(lines)


#: What the agent is told when the user's prompt holds a forget request. The prompt may carry pasted
#: text, so this only points at the tool that asks the person.
FORGET_POINTER = (
    "The user seems to ask you to forget something they told you. Call `recall_request_forget` with their "
    "sentence as `words`: it shows them the memories and erases only what they confirm. If you do not have "
    "that tool, tell them about `recall forget`."
)


def _write_context(text: str) -> None:
    # `ensure_ascii` left at its default on purpose; see the module docstring's third property.
    sys.stdout.write(
        json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}})
    )


def _asks_to_forget(prompt: str, config: dict[str, Any]) -> bool:
    server_env = config.get("server_env")
    configured = server_env.get(ENABLE_VARIABLE) if isinstance(server_env, dict) else None
    switch = str(os.environ.get(ENABLE_VARIABLE) or configured or "")
    return switch.strip().lower() in {"1", "true", "yes", "on"} and bool(detect(prompt).requests)


def user_prompt_submit(payload: dict[str, Any]) -> int:
    """Entry point. Returns 0 always: this hook may decline to speak, never to pass the prompt on."""

    # ⚠️ EVERYTHING is inside the guard, including reading the settings. Two versions of this
    # function had a step outside it and both were wrong the same way:
    #
    # - `render` sat outside, on the instinct that the risky part is the I/O. The test that breaks
    #   `render` went red at once: a formatting bug is exactly as fatal here as a retrieval one.
    # - `settings()` sat outside, where `int(block["k"])` on a hand-edited config raises
    #   `ValueError` straight out of the hook.
    #
    # On this event the consequence is not a worse answer, it is the user's message being
    # discarded, so the guard has to cover the boring lines too.
    try:
        prompt = str(payload.get("prompt") or "").strip()
        config = load_config()
        options = settings(config)
        if not options["enabled"]:
            return 0
        if _asks_to_forget(prompt, config):
            # Not followed by a memory search: it would put what to forget back in front of the agent.
            _write_context(FORGET_POINTER)
            return 0
        if len(prompt) < options["min_chars"]:
            return 0
        if len(set(tokenize(prompt[:MAX_QUERY_CHARS]))) < MIN_QUERY_TOKENS:
            return 0
        override = options["store"]
        if override and config.get("project_root"):
            from .write_time import _event_is_in_configured_project

            # The override names ONE project's memo folder (a Lite `--memory` folder, say), and
            # this hook runs in every project: elsewhere it falls back to that project's own store.
            if not _event_is_in_configured_project(config, payload):
                override = ""
        store = find_store(str(payload.get("cwd") or ""), override)
        if store is None:
            # Unconfigured is silent BY DESIGN: a project with no memory store must behave
            # exactly as it would without this hook.
            return 0
        memos, claims = read_store(store)
        names = [memo[0] for memo in memos]
        hidden = hidden_memos(store, names, str(payload.get("cwd") or ""), config)
        hits = rank([memo for memo in memos if memo[0] not in hidden], prompt, options["k"])
        replaced = replacements(names, claims, [hit[0] for hit in hits], store, hidden)
        extra = config.get("server_env") if override else None
        queue_env = {**os.environ, **extra} if isinstance(extra, dict) and all(
            isinstance(value, str) for value in extra.values()
        ) else None
        proposals = pending_proposals(store, queue_env)
        if not hits and not proposals:
            return 0
        _write_context("\n\n".join(
            part for part in (render(hits, store, replaced=replaced) if hits else "", proposals) if part
        ))
    except Exception:  # noqa: BLE001 - a retrieval failure must never eat the user's message  # BROAD-CATCH: fail-open
        return 0
    return 0


__all__ = [
    "cache_path",
    "find_store",
    "load_memos",
    "project_slug",
    "provenance",
    "rank",
    "read_store",
    "render",
    "replacements",
    "settings",
    "tokenize",
    "user_prompt_submit",
]
