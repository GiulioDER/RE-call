"""General knowledge: owner-curated entries injected before a command or after a failure.

**What this module is.** The model and the reader for a small prebuilt index, plus the two hook
entry points that use it. An entry is a piece of curated procedure or warning (how to run a test
suite on a given host, which flag a tool needs) that a session cannot derive from the repository.
The content is the operator's own and is never shipped in this repository; every fixture in the
tests is invented. With no index no knowledge is injected; registered failure hooks still log
diagnostics unless the shared switch disables them.

**The index.** `<knowledge home>/index.json`, written atomically by the operator's own tooling and
only ever read here:

    {"schema": 1, "built_at": "<ISO UTC>",
     "entries": [{"id": ..., "kind": ..., "scope": ...,
                  "triggers": [{"command": ...} | {"command_regex": ...} | {"host": ...}],
                  "symptoms": [...], "body": "..."}]}

**Why a prebuilt index and not the entry files.** The matching runs inside a `PreToolUse` process
that is spawned once per tool call, so every cost is paid on every shell call. Parsing one JSON
file is cheap and bounded; walking a directory of entry files and parsing front matter is neither.
Nothing here touches the network, a database or an embedder, and nothing imports the `recall`
package (see `recall_hooks/__init__.py` for what that import costs).

**Where things live.**

| What | Where | Override |
|---|---|---|
| knowledge home | `<project config home>/general-knowledge` | `RECALL_GENERAL_KNOWLEDGE_HOME` |
| event log | `<project config home>/logs/general-knowledge.jsonl` | `..._GENERAL_KNOWLEDGE_LOG` |
| switch | the `general_knowledge` block of `<project config home>/recall-hook.json` | none |

The block is `{"enabled": bool, "min_score": float}`; the two variables are
`RECALL_GENERAL_KNOWLEDGE_HOME` and `RECALL_GENERAL_KNOWLEDGE_LOG`.

The project config home is `RECALL_PROJECT_CONFIG_HOME`, else `CLAUDE_CONFIG_DIR`, else
`~/.claude`, so all three rows move with those two variables as well as with their own.

A MISSING `recall-hook.json`, or one without the block, means enabled with `min_score` 0.0. Every
other departure from the shape of the SWITCH means DISABLED: a file that cannot be read or
parsed, a document that is not an object, a block that is not an object, or an `enabled` that is
not a real bool. A `min_score` of the wrong type or a non-finite one is not a switch: it falls back
to 0.0, the loosest threshold, and leaves injection on. This is the injection switch, so a hand edit that meant "off" may not turn it on by being
broken. All three resolve from the project config home, never from `recall_hooks.load_config`,
because the Codex adapter redirects `load_config` to Codex's own directory and Claude and Codex
must share one corpus, one switch and one log.

**The two events.**

* `PreToolUse` (`pre_tool_use_context`), shell tools only (`Bash`, `PowerShell`). Trigger keyed: an
  entry fires when a program, a `command_regex` match or a host alias named by one of its
  triggers appears in the command about to run. No ranking. Logs one `trigger` event whenever any
  in-scope entry matched, with `ts`, `project`, `session`, `client`, `trigger` (the first trigger
  that fired per matched entry, as `<kind>:<value>`), `injected` and `suppressed` ids.
* `PostToolUseFailure` (`post_tool_use_failure`); the Codex adapter delegates proven
  `PostToolUse` shell failures here and translates the advisory output back to that event.
  Error keyed: the entries are ranked against the error text by BM25 over their symptoms and
  bodies (`prompt_time`, lexical, imported only on this path). Logs one `failure` event for every
  failure, matched or not, with `ts`, `project`, `session`, `client`, `signature` (command family
  plus the normalised error line), `injected` and `suppressed`: the signatures nothing matched are
  what shows which entries are worth writing. A user interrupt is not a failure and is skipped.

At most `MAX_PER_CALL` (2) entries are injected per call, and each entry at most once per session.

Two tool calls of one session can run in parallel, and both append to the event log at once. On
Windows an append is not guaranteed to be atomic, so a line can rarely be lost or interleaved; the
log is a diagnostic aid, and that loss is accepted rather than paid for with a lock on every call.

**A slow `command_regex` is refused at load, as defence in depth.** A pattern runs against every
shell command in every project, so one that backtracks catastrophically stalls every tool call.
`_trigger` therefore drops (never raises on) a `command_regex` longer than `MAX_REGEX_CHARS` (200)
characters, or one with a quantified group whose body itself holds a quantifier, the nested shape
of `(a+)+`, `(a*)*` or `(?:x+){2,}`. The scan reads the pattern text only; it cannot see an
alternation whose branches overlap, such as `(a|aa)+`, which stays. The entry keeps its other
triggers. The operator's own tooling should also time every regex before it writes the index.

**The contract.** Never deny a tool call, never raise (every path returns 0), never load an
embedder, never touch the network. A missing, unreadable, corrupt or foreign-schema index is an
EMPTY index, and one malformed entry costs that entry only: a hook that raises is charged to the
client, and a hook may never be the reason a tool call does not run. Latency budget: 50 ms median
added to a `pre-tool-use` process, nothing on a success, at most 800 ms on a failure.

**Measured 2026-10-23** on a Xeon X5690, Python 3.14.6, with a 30 entry fixture index, whole
process medians (interpreter start included, which is most of the figure):

| Event | Batch | Enabled | Disabled | Added |
|---|---|---:|---:|---:|
| `pre-tool-use`, 20 runs per arm, interleaved ABAB | 1 | 333.9 ms | 324.2 ms | +9.7 ms |
| `pre-tool-use`, 20 runs per arm, interleaved ABAB | 2 | 317.5 ms | 319.1 ms | -1.6 ms |
| `post-tool-use-failure`, 10 runs | 1 | 300.8 ms | 287.0 ms | +13.8 ms |
| `post-tool-use-failure`, 10 runs | 2 | 300.8 ms | 283.0 ms | +17.8 ms |

The second pre-tool-use batch came out 1.6 ms faster with the feature on. That is noise, and it is
the reason both batches are printed: one batch is a sample, not a cost, so budget the range and
not either end of it. Re-measure by running the hook entry point as a subprocess against a 30
entry index with the feature on and off, alternating the arms, and compare the medians.
"""

from __future__ import annotations

import hashlib
import json
import heapq
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import HOOK_CONFIG_NAME, project_config_home
from .command_parsing import (  # re-exported: moved verbatim, same objects
    _ASSIGNMENT as _ASSIGNMENT,
    _ATOM as _ATOM,
    command_programs as command_programs,
    _EXE_SUFFIX as _EXE_SUFFIX,
    _HOST_PROGRAMS as _HOST_PROGRAMS,
    in_scope as in_scope,
    MAX_COMMAND_CHARS as MAX_COMMAND_CHARS,
    _name_from_gitdir_file as _name_from_gitdir_file,
    _names_host as _names_host,
    _origin_identity as _origin_identity,
    parse_command as parse_command,
    _PATH_SEPARATOR as _PATH_SEPARATOR,
    _program as _program,
    repository_name as repository_name,
    repository_scope as repository_scope,
    _SCAN as _SCAN,
    Segment as Segment,
    _segment as _segment,
    _unquote as _unquote,
    _WRAPPERS as _WRAPPERS,
)

from .knowledge_failure import (
    FAMILY_CHARS as FAMILY_CHARS,
    FAILURE_HEAD_CHARS as FAILURE_HEAD_CHARS,
    MAX_ERROR_CHARS as MAX_ERROR_CHARS,
    MAX_PER_CALL as MAX_PER_CALL,
    SIGNATURE_CHARS as SIGNATURE_CHARS,
    SYMPTOM_WEIGHT as SYMPTOM_WEIGHT,
    _redact as _redact,
    _redact_credential_pairs as _redact_credential_pairs,
    _ssh_host as _ssh_host,
    command_family as command_family,
    failure_signature as failure_signature,
    rank_for_failure as rank_for_failure,
)

INDEX_NAME = "index.json"
INDEX_SCHEMA = 1
#: Admission limits apply before parsing and matching; oversized indexes decline as a whole,
#: while one oversized record costs only that record.
MAX_INDEX_BYTES = 1024 * 1024
MAX_INDEX_ENTRIES = 256
MAX_ENTRY_CHARS = 16384
MAX_ENTRY_ITEMS = 32
#: The most `command_regex` triggers one index may carry; later ones are dropped at load (owner
#: decision, 2026-11-04). Every regex is compiled and validated when the index loads, on every
#: shell call, and the per-entry caps alone admitted 8,192 of them (3.1 s measured at the caps).
MAX_COMMAND_REGEXES = 256
MAX_PRUNE_FILES = 128
PRUNE_INTERVAL_SECONDS = 3600
CLAIM_LOCK_TIMEOUT_SECONDS = 0.5
#: A per-session state file untouched for this long is deleted by the next claim (opportunistic).
STATE_MAX_AGE_SECONDS = 7 * 24 * 60 * 60
#: The longest session id used as a file name; a longer one is truncated and hash-suffixed.
_SESSION_ID_MAX = 100
_SESSION_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")
#: The generated suffix is reserved: a literal ID with this shape must be hashed as well.
_SESSION_HASH_SUFFIX = re.compile(r"-[0-9a-f]{10}$")
#: Names Windows opens as devices whatever the extension, so they never name a state file as is.
_WINDOWS_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{n}" for n in range(10)}
    | {f"lpt{n}" for n in range(10)}
)

#: The three ways an entry can be triggered: a trigger is a one-key object with one of these keys.
TRIGGER_KINDS = frozenset({"command", "command_regex", "host"})
#: The longest `command_regex` accepted at load; a longer one is dropped (see `_risky_regex`).
MAX_REGEX_CHARS = 200
#: A counted repeat that is a quantifier: `{m}`, `{m,}`, `{,n}` or `{m,n}`. Anything else after a
#: `{` is a literal brace to the engine, and so it is to the scan.
_COUNTED_REPEAT = re.compile(r"\{(\d*)(,?)(\d*)\}")

#: Compiled `command_regex` patterns, keyed by pattern text. Filled at load, so the matcher in the
#: hot path never compiles; a pattern that failed to compile is never stored, because its trigger
#: was dropped.
_COMPILED: dict[str, re.Pattern[str]] = {}


@dataclass(frozen=True)
class Trigger:
    """One condition under which an entry is relevant. `kind` is a member of `TRIGGER_KINDS`."""

    kind: str
    value: str


@dataclass(frozen=True)
class Entry:
    """One curated entry as read from the index. Immutable, so it can be shared across matches."""

    id: str
    kind: str
    scope: str
    triggers: tuple[Trigger, ...]
    symptoms: tuple[str, ...]
    body: str


def knowledge_home() -> Path:
    """Where the index lives.

    `RECALL_GENERAL_KNOWLEDGE_HOME`, else `<project config home>/general-knowledge`.
    """
    raw = os.environ.get("RECALL_GENERAL_KNOWLEDGE_HOME", "").strip()
    if raw:
        return Path(raw).expanduser()
    return project_config_home() / "general-knowledge"


def log_path() -> Path:
    """The event log.

    `RECALL_GENERAL_KNOWLEDGE_LOG`, else `<project config home>/logs/general-knowledge.jsonl`.
    """
    raw = os.environ.get("RECALL_GENERAL_KNOWLEDGE_LOG", "").strip()
    if raw:
        return Path(raw).expanduser()
    return project_config_home() / "logs" / "general-knowledge.jsonl"


def settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """The `general_knowledge` block of the hook config, with defaults. Pure: `None` means `{}`.

    Absent means ENABLED, so installing the corpus is what turns the feature on and
    `enabled: false` is the one switch that turns it off. A `min_score` of the wrong type, or one
    too large for a float, falls back to its default rather than raising, for the same fail-open
    reason as the reader. A block that is PRESENT but not an object DISABLES (see below).

    **`enabled` fails CLOSED.** A PRESENT value that is not a real `bool` (a quoted `"false"`,
    `0`, `null`) DISABLES the feature: this is the injection switch, and a hand-edited config that
    meant "off" must never turn injection on because of its own typo. `bool("false")` is True, so
    coercing would do exactly that, and falling back to the default would too. Only a real `bool`
    sets it; only a finite int or float (never a bool, never NaN or infinity) sets `min_score`.
    """
    if not isinstance(config, dict):
        config = {}
    if "general_knowledge" not in config:
        return {"enabled": True, "min_score": 0.0}
    block = config["general_knowledge"]
    if not isinstance(block, dict):
        # A PRESENT block of the wrong shape (a string, a list, null) fails closed, for the same
        # reason `enabled` does: a hand edit that meant "off" must not leave injection on.
        return {"enabled": False, "min_score": 0.0}
    enabled = block.get("enabled", True)
    if not isinstance(enabled, bool):
        enabled = False
    min_score = block.get("min_score", 0.0)
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
        min_score = 0.0
    else:
        try:
            # `float(10**400)` and `math.isfinite(10**400)` both raise OverflowError: a huge int is
            # not a usable threshold, and this function may never raise.
            min_score = float(min_score)
        except OverflowError:
            min_score = 0.0
        if not math.isfinite(min_score):
            min_score = 0.0
    return {"enabled": enabled, "min_score": min_score}


def load_settings() -> dict[str, Any]:
    """`settings` over `<project config home>/recall-hook.json`. Never raises.

    Only a MISSING file is the defaults (enabled): that is a machine on which nobody wrote one.
    Any other failure DISABLES: a file that cannot be read (permissions, a directory in its place,
    bytes that are not UTF-8), one that does not parse, or a document that is not an object. The
    reason is the one `settings` gives for `enabled`: a hand edit that meant "off" and broke the
    file must not switch injection on. The cost is that a corrupt config silences general
    knowledge until it is fixed, which is the safe direction for an injection switch.

    Deliberately NOT `recall_hooks.load_config()`: see the module docstring. This reads the same
    file name from the project config home, which Claude and Codex share.
    """
    disabled = {"enabled": False, "min_score": 0.0}
    try:
        raw = (project_config_home() / HOOK_CONFIG_NAME).read_text(encoding="utf-8")
    except FileNotFoundError:
        return settings({})
    except (OSError, ValueError):
        return disabled
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError):
        return disabled
    if not isinstance(document, dict):
        return disabled
    return settings(document)


def compiled(pattern: str) -> re.Pattern[str] | None:
    """The compiled form of a `command_regex` value, from the load-time cache; `None` if unknown."""
    return _COMPILED.get(pattern)


def _counted(pattern: str, index: int, *, need_comma: bool) -> bool:
    """True when a counted repeat starts at `index` (with a comma, when `need_comma`)."""
    found = _COUNTED_REPEAT.match(pattern, index)
    if found is None or not (found.group(1) or found.group(3)):
        return False
    return bool(found.group(2)) or not need_comma


def _risky_regex(pattern: str) -> bool:
    """True when `pattern` is too long, or nests a quantifier inside a quantified group.

    A conservative scan of the pattern TEXT, not a parse. It tracks group depth and skips escaped
    characters and character classes, so neither an escaped parenthesis nor a `(` inside `[...]`
    opens a group. It reports a group whose body holds a `+`, `*`, `?`, or a counted repeat with a
    comma (`{m,}`, `{m,n}`), when the group itself is followed by `+`, `*` or any counted repeat.
    That is the shape of `(a+)+` and `(?:x+){2,}`, which backtrack exponentially on a near miss. A
    quantifier nested deeper counts for every enclosing group. It does NOT see overlapping
    alternation (`(a|aa)+`), which needs more than a text scan. Never raises: a pattern the scan
    cannot read is treated as risky, which costs that one trigger only.
    """
    try:
        if len(pattern) > MAX_REGEX_CHARS:
            return True
        # One flag per open group, the first for the whole pattern: does its body hold a quantifier?
        stack: list[bool] = [False]
        i, n = 0, len(pattern)
        while i < n:
            char = pattern[i]
            if char == "\\":
                i += 2
                continue
            if char == "[":
                i += 1
                if i < n and pattern[i] == "^":
                    i += 1
                if i < n and pattern[i] == "]":
                    i += 1  # a `]` first in a class is a literal
                while i < n and pattern[i] != "]":
                    i += 2 if pattern[i] == "\\" else 1
                i += 1
                continue
            if char == "(":
                stack.append(False)
                i += 1
                if i < n and pattern[i] == "?":
                    # A group prefix (`(?:`, `(?P<name>`, `(?<=`, `(?i)`): no quantifier here.
                    i += 1
                    if pattern.startswith("P<", i):
                        end = pattern.find(">", i)
                        i = n if end < 0 else end + 1
                    elif pattern.startswith("#", i):
                        end = pattern.find(")", i)
                        i = n if end < 0 else end
                    else:
                        while i < n and pattern[i] in "aiLmsux-:=!<>P":
                            i += 1
                continue
            if char == ")":
                inner = stack.pop() if len(stack) > 1 else False
                i += 1
                follower = pattern[i] if i < n else ""
                counted = follower == "{" and _counted(pattern, i, need_comma=False)
                if inner and (follower in ("+", "*") or counted):
                    return True
                if inner:
                    stack[-1] = True
                continue
            if char in "+*?" or (char == "{" and _counted(pattern, i, need_comma=True)):
                stack[-1] = True
            i += 1
        return False
    except Exception:  # BROAD-CATCH: fail-open for the hook, closed for this one trigger
        return True


def _trigger(raw: Any) -> Trigger | None:
    """A `Trigger` from `{"<kind>": "<value>"}`, or `None` for anything else.

    Dropped, not raised: a map with more than one key, an unknown kind, a non-string or empty value,
    a regex that does not compile and a regex `_risky_regex` refuses are all the same case, one bad
    trigger that must not cost the entry its other triggers.
    """
    if not isinstance(raw, dict) or len(raw) != 1:
        return None
    ((kind, value),) = raw.items()
    if kind not in TRIGGER_KINDS or not isinstance(value, str) or not value:
        return None
    if kind == "command_regex" and value not in _COMPILED:
        if _risky_regex(value):
            # Too slow to run on every shell call. Never cached, so it is refused on every load.
            return None
        try:
            _COMPILED[value] = re.compile(value)
        except (re.error, OverflowError, RecursionError):
            # Not only `re.error`: a repeat count past the engine's limit raises OverflowError and
            # a deeply nested group raises RecursionError. Left to escape they would reach
            # `load_index`'s outer catch and empty the whole index for one bad trigger.
            return None
    return Trigger(kind, value)


def _entry(raw: Any) -> Entry | None:
    """An `Entry` from one index record, or `None` when the record is malformed."""
    if not isinstance(raw, dict):
        return None
    ident, body = raw.get("id"), raw.get("body")
    if not isinstance(ident, str) or not ident or not isinstance(body, str) or not body:
        return None
    if len(ident) > MAX_ENTRY_CHARS or len(body) > MAX_ENTRY_CHARS:
        return None
    raw_triggers, raw_symptoms = raw.get("triggers", []), raw.get("symptoms", [])
    if not isinstance(raw_triggers, list) or not isinstance(raw_symptoms, list):
        return None
    if len(raw_triggers) > MAX_ENTRY_ITEMS or len(raw_symptoms) > MAX_ENTRY_ITEMS:
        return None
    kind, scope = raw.get("kind", "procedure"), raw.get("scope", "global")
    if not isinstance(kind, str) or not isinstance(scope, str):
        return None
    if any(len(value) > MAX_ENTRY_CHARS for value in (kind, scope, *raw_symptoms) if isinstance(value, str)):
        return None
    triggers = tuple(t for t in map(_trigger, raw_triggers) if t is not None)
    symptoms = tuple(s for s in raw_symptoms if isinstance(s, str) and s.strip())
    return Entry(ident, kind, scope, triggers, symptoms, body)


def _capped_regexes(records: list[Any]) -> list[Any]:
    """`records` with every `command_regex` trigger past `MAX_COMMAND_REGEXES` removed, in order."""
    seen = 0
    capped: list[Any] = []
    for record in records:
        triggers = record.get("triggers") if isinstance(record, dict) else None
        # An oversize list passes untouched: `_entry` rejects it before compiling anything, and
        # trimming it here would let a record that is malformed today load.
        if not isinstance(triggers, list) or len(triggers) > MAX_ENTRY_ITEMS:
            capped.append(record)
            continue
        kept = []
        for trigger in triggers:
            if isinstance(trigger, dict) and "command_regex" in trigger:
                seen += 1
                if seen > MAX_COMMAND_REGEXES:
                    continue
            kept.append(trigger)
        capped.append({**record, "triggers": kept})
    return capped


def load_index(home: Path | None = None) -> list[Entry]:
    """Read `index.json` under `home` (default `knowledge_home()`). Never raises.

    Missing, unreadable, corrupt, not an object, or a schema other than `INDEX_SCHEMA` all give
    `[]`: a schema this reader does not know is not guessed at. A malformed entry is skipped and the
    rest are kept. Indexes beyond 1 MiB or 256 entries decline as a whole. Records with a field
    beyond 16,384 characters or more than 32 triggers/symptoms are skipped individually.
    """
    path = (knowledge_home() if home is None else home) / INDEX_NAME
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_INDEX_BYTES + 1)
        if len(raw) > MAX_INDEX_BYTES:
            return []
        document = json.loads(raw)
        if not isinstance(document, dict) or document.get("schema") != INDEX_SCHEMA:
            return []
        records = document.get("entries")
        if not isinstance(records, list) or len(records) > MAX_INDEX_ENTRIES:
            return []
        return [e for e in map(_entry, _capped_regexes(records)) if e is not None]
    except (OSError, ValueError):
        return []
    except Exception:  # BROAD-CATCH: fail-open
        # A pathologically nested document raises RecursionError, which is neither of the above.
        # A hook that raises is charged to the client, so an unreadable index is an empty one.
        return []


# ---------------------------------------------------------------------------------------------
# Project detection and trigger matching. Everything below returns a value for ANY string input:
# it runs inside the per-tool-call hook process, where an exception is charged to the client.
# ---------------------------------------------------------------------------------------------

def matched_trigger(
    entry: Entry, command: str, segments: list[Segment], project: str | None
) -> Trigger | None:
    """The FIRST trigger of `entry` that matches, or `None` (also `None` when out of scope).

    `segments` is `parse_command(command)`, passed in so a caller matching many entries parses once.
    The event log reports which trigger fired, and takes it from here instead of re-deriving the
    rules. Never raises.
    """
    if not in_scope(entry, project):
        return None
    for trigger in entry.triggers:
        if trigger.kind == "command":
            wanted = trigger.value.lower()
            if any(segment.program == wanted for segment in segments):
                return trigger
        elif trigger.kind == "host":
            if any(
                s.program in _HOST_PROGRAMS and _names_host(trigger.value, s.args)
                for s in segments
            ):
                return trigger
        elif trigger.kind == "command_regex":
            pattern = compiled(trigger.value)
            if pattern is None:
                continue
            try:
                found = pattern.search(command[:MAX_COMMAND_CHARS])
            except Exception:  # BROAD-CATCH: fail-open
                continue
            if found:
                return trigger
    return None


def match_triggers(entries: list[Entry], command: str, project: str | None) -> list[Entry]:
    """The entries whose scope and triggers fit `command`, in input order, each id once."""
    return [entry for entry, _trigger in _trigger_matches(entries, command, project)]


def _trigger_matches(
    entries: list[Entry], command: str, project: str | None
) -> list[tuple[Entry, Trigger]]:
    """One ordered selection shared by public matching and hook delivery/logging."""
    if not isinstance(command, str) or not command.strip():
        return []
    command = command[:MAX_COMMAND_CHARS]
    segments = parse_command(command)
    matched: list[tuple[Entry, Trigger]] = []
    seen: set[str] = set()
    for entry in entries:
        if entry.id in seen:
            continue
        fired = matched_trigger(entry, command, segments, project)
        if fired is not None:
            seen.add(entry.id)
            matched.append((entry, fired))
    return matched


def client() -> str:
    """Which client wrote an event: `RECALL_HOOK_CLIENT` (the Codex adapter sets it) or `claude`.

    An empty or blank value is unset, as for every other variable this package reads: it would
    otherwise log events under an empty client name.
    """
    return os.environ.get("RECALL_HOOK_CLIENT", "").strip() or "claude"


def _session_key(session_id: Any) -> str:
    """The file stem for a session id, or "" when the payload names no usable session.

    The id comes from the client's payload, so it is untrusted input to a path: only
    `[A-Za-z0-9_-]` survives. A changed id gets a short hash of the ORIGINAL appended, so that
    `a/b` and `ab` stay two sessions instead of silently sharing one state file (and one
    session's first injection being suppressed by the other's). An id with nothing left after
    sanitising is no session at all.

    The hash is also appended when the id holds an upper-case letter, because on a
    case-insensitive filesystem (the Windows and macOS defaults) `Abc` and `abc` would otherwise
    open one file, and when it is a Windows device name (`CON`, `nul`, `COM1`), which Windows
    opens as a device rather than as `CON.json`. Client ids are lower-case UUIDs, which keep their
    plain name. A literal id ending in a generated digest suffix is hashed too, so it cannot
    alias another session's generated key, including on a case-insensitive filesystem.
    """
    if not isinstance(session_id, str):
        return ""
    cleaned = _SESSION_UNSAFE.sub("", session_id)
    if not cleaned:
        return ""
    plain = (
        cleaned == session_id
        and len(cleaned) <= _SESSION_ID_MAX
        and cleaned == cleaned.lower()
        and cleaned.lower() not in _WINDOWS_DEVICE_NAMES
        and _SESSION_HASH_SUFFIX.search(cleaned) is None
    )
    if plain:
        return cleaned
    digest = hashlib.sha256(session_id.encode("utf-8", "replace")).hexdigest()[:10]
    return f"{cleaned[: _SESSION_ID_MAX - 11]}-{digest}"


def _read_claimed(path: Path) -> list[str]:
    """The ids already injected in this session; unreadable, corrupt or odd-shaped means none."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        # RecursionError: deeply nested JSON. Counting it as "nothing claimed" means the next
        # claim rewrites the file, which repairs it; letting it reach the broad catch in
        # `claim_for_session` would leave the file broken and re-inject on every call.
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, str)]


def _write_claimed(path: Path, claimed: list[str]) -> None:
    """Replace the state file atomically (same-directory temp file, then `os.replace`).

    Two tool calls of one session can run in parallel, so a plain `write_text` could be read
    half-written by the other. Same sequence as `_save_config` in this package, for the same
    reason. Any failure leaves the old file and cleans the temp: the cost of a lost write is one
    repeated injection, never an error.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(claimed))
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _prune_state(state_dir: Path) -> None:
    """Best-effort age cleanup, at most 128 metadata checks once per hour across sessions.

    Name enumeration is O(n), with only 128 candidates retained in memory. A shared cursor advances
    past retained files too, so old files cannot be starved by an unchanged first batch. Cleanup
    touches only regular `*.json` state and abandoned `*.tmp` files in the state directory.

    The stamp holds `[cursor, time of the last cleanup]`, that time read from `time.time()`, the
    clock it is compared with. The file's mtime comes from another clock: with Python 3.12 on
    Windows it can run ahead of `time.time()`, and a stamp dated in the future reran the cleanup.
    """
    try:
        with _claim_lock(state_dir.parent, "cleanup"):
            now = time.time()
            stamp = state_dir.parent / ".state-cleanup"
            saved = _read_claimed(stamp)
            try:
                if 0 <= now - float(saved[1]) < PRUNE_INTERVAL_SECONDS:
                    return
            except (IndexError, ValueError):
                pass  # no stamp, or one without a stored time: clean up now, which rewrites it
            cursor = saved[0] if saved else ""
            cutoff = now - STATE_MAX_AGE_SECONDS
            with os.scandir(state_dir) as listing:
                candidates = heapq.nsmallest(
                    MAX_PRUNE_FILES,
                    (item for item in listing if item.name.endswith((".json", ".tmp")) and item.name > cursor),
                    key=lambda item: item.name,
                )
            for item in candidates:
                try:
                    if (
                        item.name.endswith((".json", ".tmp"))
                        and item.is_file(follow_symlinks=False)
                        and item.stat(follow_symlinks=False).st_mtime < cutoff
                    ):
                        os.unlink(item.path)
                except OSError:
                    continue
            # Atomically persist progress and the throttle timestamp under the shared lock.
            next_cursor = candidates[-1].name if len(candidates) == MAX_PRUNE_FILES else ""
            _write_claimed(stamp, [next_cursor, repr(now)])
    except OSError:
        return


@contextmanager
def _claim_lock(home: Path, key: str, timeout: float = CLAIM_LOCK_TIMEOUT_SECONDS) -> Iterator[None]:
    """Serialize one session's read/update, with a bounded wait and automatic OS unlock.

    Lock files remain in a separate directory: unlinking a lock file while another process has
    it open could create two independently locked inodes for the same session.
    """
    directory = home / ".state-locks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{key}.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        deadline = time.monotonic() + timeout
        while True:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("session claim lock unavailable") from None
                time.sleep(0.005)
        try:
            yield
        finally:
            try:
                if sys.platform == "win32":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def claim_for_session(session_id: str, entry_ids: list[str], home: Path | None = None) -> list[str]:
    """The ids of `entry_ids` not yet injected in this session, at most `MAX_PER_CALL`; recorded.

    The caller's order is kept and duplicates are ignored. With no usable session id nothing can be
    remembered, so the first `MAX_PER_CALL` ids are returned and NOTHING is written: the cap still
    holds, only the once-per-session promise does not. State lives in `<home>/state/<id>.json`, one
    file per session, so concurrent sessions never see each other's claims.

    **Never raises, fails open on delivery.** An unreadable, corrupt or non-list state file counts
    as nothing claimed yet, and an unwritable state directory still returns the claimable ids; the
    worst case of either is a repeated injection, whereas a hook that raises is charged to the
    client.
    """
    try:
        unique = list(dict.fromkeys(i for i in entry_ids if isinstance(i, str)))
    except TypeError:
        return []
    key = _session_key(session_id)
    if not key:
        return unique[:MAX_PER_CALL]
    try:
        base = home if home is not None else knowledge_home()
        state_dir = base / "state"
        path = state_dir / f"{key}.json"
        with _claim_lock(base, key):
            claimed = _read_claimed(path)
            taken = set(claimed)
            fresh = [i for i in unique if i not in taken][:MAX_PER_CALL]
            if fresh:
                try:
                    _write_claimed(path, claimed + fresh)
                except Exception:  # BROAD-CATCH: fail-open
                    pass  # unwritable state: deliver anyway, a repeat injection is the worst case
        if fresh:
            _prune_state(state_dir)
        return fresh
    except Exception:  # BROAD-CATCH: fail-open
        return unique[:MAX_PER_CALL]


def log_event(record: dict[str, Any], path: Path | None = None) -> None:
    """Append `record` plus a UTC `ts` to the event log as one JSON line. Never raises.

    The log is a diagnostic aid; losing a line must never cost a tool call. An unwritable path or a
    record that cannot be serialised (`OSError`, `TypeError`, `ValueError`) is swallowed.
    """
    try:
        stamped = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        stamped.update((k, v) for k, v in record.items() if k != "ts")
        line = json.dumps(stamped)
        target = path if path is not None else log_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8", newline="\n") as handle:
            target.chmod(0o600)
            handle.write(line + "\n")
    except (OSError, TypeError, ValueError, AttributeError):
        return


def render(entries: list[Entry]) -> str:
    """The text injected into the agent's context for `entries`; "" for none."""
    if not entries:
        return ""
    blocks = "\n\n".join(f"[{e.id}]\n{e.body}" for e in entries)
    return "General knowledge (owner-approved):\n\n" + blocks


#: The tools whose `command` is matched. `PowerShell` is a shell tool on Windows and carries the
#: same `tool_input["command"]` as `Bash`.
SHELL_TOOLS = frozenset({"Bash", "PowerShell"})


def pre_tool_use_context(payload: dict[str, Any]) -> str | None:
    """The general knowledge to inject before the shell command in `payload`, or None.

    Runs for every project, before and independently of the write-time gates: it needs no `dsn`, no
    `project_root` and no write-time `enabled`. It reads only the shared switch (`load_settings`),
    so a disabled feature costs one small file read and never touches the index or the log.

    One `"trigger"` event is logged whenever any in-scope entry matched, whether or not it was
    injected: `injected` holds the ids the session claimed, `suppressed` the matched ids it had
    already received (or that the per-call cap dropped). `trigger` names, per matched entry and in
    match order, the first trigger that fired, as `"<kind>:<value>"`.

    **Never raises.** The whole body is fail-open: a hook that raises is charged to the client, and
    a hook may never be the reason a tool call does not run.
    """
    try:
        if payload.get("tool_name") not in SHELL_TOOLS:
            return None
        tool_input = payload.get("tool_input")
        command = tool_input.get("command") if isinstance(tool_input, dict) else None
        if not isinstance(command, str) or not command.strip():
            return None
        if not load_settings()["enabled"]:
            return None
        cwd = payload.get("cwd")
        project = repository_scope(cwd) if isinstance(cwd, str) else None
        entries = [e for e in load_index() if in_scope(e, project)]
        if not entries:
            return None
        pairs = _trigger_matches(entries, command, project)
        matched = [entry for entry, _trigger in pairs]
        triggers = [f"{trigger.kind}:{trigger.value}" for _entry, trigger in pairs]
        if not matched:
            return None
        session = payload.get("session_id")
        session = session if isinstance(session, str) else ""
        claimed_ids = claim_for_session(session, [e.id for e in matched])
        taken = set(claimed_ids)
        claimed = [e for e in matched if e.id in taken]
        log_event(
            {
                "event": "trigger",
                "project": project,
                "session": session,
                "client": client(),
                "trigger": triggers,
                "injected": [e.id for e in claimed],
                "suppressed": [e.id for e in matched if e.id not in taken],
            }
        )
        return render(claimed) or None
    except Exception:  # BROAD-CATCH: fail-open
        return None


def post_tool_use_failure(payload: dict[str, Any]) -> int:
    """`PostToolUseFailure`: inject the entries a failed shell command's error points at. Always 0.

    Skipped without output or log unless the tool is a shell tool, the failure is not a user
    interrupt (`is_interrupt` true means the person stopped the command, which says nothing about
    the command) and `error` is text. Then, with the shared switch on:

    * the signature is computed FIRST, so it is logged even if ranking fails;
    * in-scope entries are ranked against the error (`rank_for_failure`, lexical, the configured
      `min_score`) and claimed through the same once-per-session dedupe as `PreToolUse`;
    * ONE `"failure"` event is logged for EVERY failure, matched or not (spec 8): the signatures of
      the failures nothing matched are what shows which entries are worth writing. `injected` holds
      the claimed ids and `suppressed` the ranked ids this session had already claimed (dedupe
      only: the ranker returns at most `MAX_PER_CALL`, so the cap never drops one here);
    * the claimed entries are printed as `additionalContext`, after the log line, so a closed
      stdout can cost the injection but never the record.

    A missing or non-text `command` is the empty command: on this path the error is the evidence,
    and the signature's family is merely empty. The success path never reaches this function, so a
    command that works pays nothing; only the process spawned on a failure imports this module's
    ranker (`prompt_time`, imported inside `rank_for_failure`).

    **Never raises.** Same contract as `pre_tool_use_context`: the whole body is fail-open.
    """
    try:
        if payload.get("tool_name") not in SHELL_TOOLS or payload.get("is_interrupt") is True:
            return 0
        error = payload.get("error")
        if not isinstance(error, str):
            return 0
        config = load_settings()
        if not config["enabled"]:
            return 0
        tool_input = payload.get("tool_input")
        command = tool_input.get("command") if isinstance(tool_input, dict) else None
        command = command if isinstance(command, str) else ""
        cwd = payload.get("cwd")
        project = repository_scope(cwd) if isinstance(cwd, str) else None
        session = payload.get("session_id")
        session = session if isinstance(session, str) else ""
        signature = failure_signature(command, error)
        ranked_ids: list[str] = []
        claimed: list[Entry] = []
        try:
            entries = [e for e in load_index() if in_scope(e, project)]
            ranked = rank_for_failure(entries, error, config["min_score"])
            ranked_ids = [e.id for e in ranked]
            taken = set(claim_for_session(session, ranked_ids))
            claimed = [e for e in ranked if e.id in taken]
        except Exception:  # BROAD-CATCH: fail-open, the signature below is still worth logging
            ranked_ids, claimed = [], []
        claimed_ids = {e.id for e in claimed}
        log_event(
            {
                "event": "failure",
                "project": project,
                "session": session,
                "client": client(),
                "signature": signature,
                "injected": [e.id for e in claimed],
                "suppressed": [i for i in ranked_ids if i not in claimed_ids],
            }
        )
        if claimed:
            print(json.dumps({
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUseFailure",
                    "additionalContext": render(claimed),
                }
            }))
    except Exception:  # BROAD-CATCH: fail-open
        return 0
    return 0


__all__ = [
    "FAMILY_CHARS",
    "INDEX_NAME",
    "INDEX_SCHEMA",
    "MAX_COMMAND_CHARS",
    "MAX_ERROR_CHARS",
    "MAX_PER_CALL",
    "MAX_REGEX_CHARS",
    "SIGNATURE_CHARS",
    "SYMPTOM_WEIGHT",
    "Entry",
    "Segment",
    "STATE_MAX_AGE_SECONDS",
    "Trigger",
    "claim_for_session",
    "client",
    "command_family",
    "command_programs",
    "compiled",
    "failure_signature",
    "in_scope",
    "knowledge_home",
    "load_index",
    "load_settings",
    "log_event",
    "log_path",
    "match_triggers",
    "matched_trigger",
    "parse_command",
    "post_tool_use_failure",
    "pre_tool_use_context",
    "rank_for_failure",
    "render",
    "repository_name",
    "settings",
]
