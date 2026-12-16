"""Build redacted shell-failure signatures and rank knowledge entries."""

from __future__ import annotations

import ipaddress
import re
from typing import TYPE_CHECKING

from .command_parsing import _program, parse_command

if TYPE_CHECKING:
    from .general_knowledge import Entry


#: The most entries one tool call may inject. Each entry is paid for in the agent's context.
MAX_PER_CALL = 2


# ---------------------------------------------------------------------------------------------
# Failure side: a signature that groups "the same failure", and a lexical ranking of entries
# against the error text. Both operations accept arbitrary input.
# ---------------------------------------------------------------------------------------------

#: The most error text the failure path looks at, for both the signature and the ranking. A failed
#: command can print megabytes; its header and its last few kilobytes hold the failure, and the
#: 800 ms budget of the failure path (spec 7.3) is only met if the rest is never touched.
MAX_ERROR_CHARS = 4096
#: Of those, how many the failure ranker takes from the START of a long error; the rest is its end.
FAILURE_HEAD_CHARS = 512
#: The longest normalised detail line in a signature.
SIGNATURE_CHARS = 160
#: The longest command family in a signature. A family is a program name or `ssh:<alias>`, so a
#: longer one is a pasted blob rather than a program, and it must not make the log line unbounded.
FAMILY_CHARS = 64
#: How many times an entry's symptoms are repeated in its ranking document, so that a symptom
#: phrase outweighs the same words appearing once in the body.
SYMPTOM_WEIGHT = 3

#: Claude Code prefixes a failed Bash result with `Exit code N` on a line of its own.
_EXIT_HEADER = re.compile(r"^exit code (-?\d+)\s*$", re.IGNORECASE)
#: Terminal escape sequences, which PowerShell puts in its error text (observed live on
#: 2026-10-23: the error for an unknown command arrived wrapped in SGR colour codes). A full
#: sequence is ESC then either a CSI (`[`, parameters, a final byte), an OSC (`]` up to BEL or
#: ESC backslash) or one more character. The ESC itself was already gone in the live payload,
#: leaving `[31;1m`, so a bare SGR (`[` digits and semicolons `m`, at least one digit) goes too;
#: requiring a digit keeps text such as `array[m]` intact.
_ANSI_ESCAPE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|[@-Z\\-_])"
    r"|\[\d{1,3}(?:;\d{1,3})*m"
)


def _without_ansi(text: str) -> str:
    """`text` with terminal escape sequences removed, so colour never changes a signature."""
    return _ANSI_ESCAPE.sub("", text)
#: Characters inside a path: not whitespace, quotes, shell metacharacters or `:`, so that
#: `a.py:42:` leaves its line number to the digit rule instead of being swallowed.
_PATH_BODY = r"""[^\s"'<>|*?:]"""
#: A path (other than a Windows one) must START a token: line start, or whitespace, a quote, an
#: opening bracket, `=` or `,` before it. That keeps `1/2` and `and/or` intact.
_PATH_START = r"""(?<![^\s"'(=\[,])"""
#: A Windows path (`c:\a\b` or `c:/a/b`; the text is lowercased first) and a UNC path
#: (`\\host\share`).
_WINDOWS_PATH = re.compile(r"(?<![a-z0-9])[a-z]:[\\/]" + _PATH_BODY + "*")
_UNC_PATH = re.compile(r"\\\\" + _PATH_BODY + "+")
#: A POSIX absolute path (a character must follow the slash, so a bare `/` stays) or `~/x`.
_POSIX_PATH = re.compile(_PATH_START + "(?:/" + _PATH_BODY + r"+|~[\\/]" + _PATH_BODY + "*)")
#: Hex runs of 7 or more with at least one digit AND at least one letter a to f, word bounded and
#: applied after the path rules and before the digit rule: a commit hash or object id has both.
#: An English word made of the letters a to f (`defaced`, `effaced`) has no digit, and a plain
#: number (`1234567`) has no letter, so it stays for `<n>`.
_HEX_RUN = re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,}\b")
_DIGITS = re.compile(r"\d+")
_WHITESPACE = re.compile(r"\s+")

#: ssh options that take a value as the NEXT argument (`-p 22`). `-O` is added to the usual list
#: because `ssh -O exit host` would otherwise name the host `exit`.
_SSH_VALUE_OPTIONS = "pilOoFJLRDbceSmWwEBIQ"
#: `-p`, or a cluster of valueless flags ending in a value option (`-vp`), with the value next.
#: `-p22` and `-oBatchMode=yes` carry their value attached, so they match nothing and consume none.
_SSH_OPTION_WITH_VALUE = re.compile(r"^-[46AaCfGgKkMNnqsTtVvXxY]*[" + _SSH_VALUE_OPTIONS + r"]$")


def _ssh_host(args: tuple[str, ...]) -> str:
    """The destination of an `ssh` invocation: its first non-option argument, as an alias, or ""."""
    skip = False
    options_ended = False
    for arg in args:
        if skip:
            skip = False
            continue
        if not options_ended and arg == "--":
            options_ended = True
            continue
        if not options_ended and arg.startswith("-") and len(arg) > 1:
            skip = _SSH_OPTION_WITH_VALUE.match(arg) is not None
            continue
        host = arg
        if host.startswith("ssh://"):
            host = host[len("ssh://") :].partition("/")[0]
        host = host.rpartition("@")[2]
        if host.startswith("["):
            # A bracketed IPv6 destination: the address is everything up to the matching `]`, and
            # it holds colons, so the port split below would cut it to `[`.
            return host[1:].partition("]")[0].lower()
        return host.partition(":")[0].lower()
    return ""


#: Programs that only set up the shell for the command after them. An agent's command line
#: mostly starts with one (`cd repo && pytest`): measured over 663 failed shell calls in 8 weeks of
#: transcripts (2026-08-28 to 2026-10-23), 256 began with `cd`, so the first program named the
#: setup step instead of the thing that failed.
_PREAMBLE_PROGRAMS = frozenset(
    {"cd", "pushd", "export", "set", "source", ".", "set-location", "push-location"}
)
#: `timeout` options whose value is the next argument (`timeout -k 5 60 make`).
_TIMEOUT_VALUE_OPTIONS = frozenset({"-k", "-s", "--kill-after", "--signal"})
#: An ssh destination that is a configured alias (letters, digits, `-`). Anything else, an IPv4 or
#: IPv6 address or a dotted host name, identifies a machine, and the signature is written to a
#: log and into reports, so it is shown as `ssh:<host>`.
_BARE_ALIAS = re.compile(r"^[a-z0-9-]+$")
#: Interpreters whose `-m <module>` names the real program (`python -m ruff` is ruff).
_MODULE_RUNNERS = frozenset({"python", "python3", "py", "pythonw"})
#: The interpreter's valueless one-letter flags, which may be clustered (`-Bm`, `-Iu`).
_PYTHON_FLAGS = "bBdEiIOPqRsSuvx"
#: `-m`, alone or ending a cluster of valueless flags (`-Im`); the module is the next argument.
_PYTHON_MODULE_OPTION = re.compile(r"^-[" + _PYTHON_FLAGS + r"]*m$")
#: Valueless flags only (`-u`, `-OO`, `-Bq`).
_PYTHON_FLAG_CLUSTER = re.compile(r"^-[" + _PYTHON_FLAGS + r"]+$")
#: `-X` or `-W` with its value next (`-X utf8`), after any valueless flags.
_PYTHON_OPTION_WITH_VALUE = re.compile(r"^-[" + _PYTHON_FLAGS + r"]*[XW]$")
#: `-X` or `-W` with its value attached (`-Xutf8`, `-Wignore`).
_PYTHON_OPTION_ATTACHED = re.compile(r"^-[" + _PYTHON_FLAGS + r"]*[XW].")
#: The `py` launcher's own version selector (`py -3.12 -m ruff`, `py -V:3.12 -m ruff`).
_PY_LAUNCHER_VERSION = re.compile(r"^-(?:\d[\w.\-]*|V:\S+)$")
#: What a module name can be. Anything else is not a module, and since the family is logged it is
#: never taken for one: `python -m <value>` with an odd `<value>` keeps the interpreter's name.
_MODULE_NAME = re.compile(r"^[A-Za-z_][\w.]*$", re.ASCII)


def _python_module(program: str, args: tuple[str, ...]) -> str:
    """The module of `<interpreter> [options] -m <module>`, or "" when it does not run one.

    Only the interpreter's own options are read: the scan stops at the first positional argument
    (a script, whose arguments are its own, so `python tool.py -m <value>` runs no module), at
    `-c` (whose code is the next argument and every one after it is the code's), at `-` and `--`,
    and at any option it does not know, since stopping keeps the interpreter's name and that is
    the safe direction for a value that is logged.
    """
    index = 0
    while index < len(args):
        arg = args[index]
        if _PYTHON_MODULE_OPTION.match(arg):
            module = args[index + 1] if index + 1 < len(args) else ""
            return module.lower() if _MODULE_NAME.match(module) else ""
        if _PYTHON_OPTION_WITH_VALUE.match(arg) or arg == "--check-hash-based-pycs":
            index += 2
            continue
        if (
            _PYTHON_FLAG_CLUSTER.match(arg)
            or _PYTHON_OPTION_ATTACHED.match(arg)
            or (program == "py" and index == 0 and _PY_LAUNCHER_VERSION.match(arg))
        ):
            index += 1
            continue
        return ""
    return ""


def command_family(command: str) -> str:
    """The program a command runs, or `ssh:<alias>` for ssh; "" for none. Never raises.

    The first segment whose program is not a shell preamble (`cd`, `pushd`, `export`, `set`,
    `source`, `.`, and PowerShell's `Set-Location`, `Push-Location`); assignments are already
    dropped by `parse_command`. When every segment is preamble, the first one. Two wrappers are
    looked through: `timeout [options] <duration> <program>` names `<program>`, and
    `python -m <module>` (also `python3`, `py`) names `<module>`, so a failing `ruff` and a failing
    `pytest` are not both `python`. That `-m` must be the interpreter's own option and `<module>` a
    module name (`_python_module`): `python tool.py -m <value>` is `python`, because the family is
    written to a log and `<value>` is the script's argument, not a program.

    It reuses `parse_command` (and so its length cap) instead of finding the program a second way:
    the trigger matcher and the failure signature must agree on what a command is. For `ssh` the
    alias is part of the family because `ssh hosta` and `ssh hostb` fail for unrelated reasons.
    Known limit: in a chain (`python a.py && python -m ruff check`) the failing segment cannot be
    told from the command text, so the family is the first program even when a later one failed.
    """
    segments = parse_command(command)
    if not segments:
        return ""
    chosen = next((s for s in segments if s.program not in _PREAMBLE_PROGRAMS), segments[0])
    program, args = chosen.program, chosen.args
    if program == "timeout":
        positional: list[int] = []
        index = 0
        while index < len(args):
            if args[index] in _TIMEOUT_VALUE_OPTIONS:
                index += 2
                continue
            if not args[index].startswith("-"):
                positional.append(index)
            index += 1
        if len(positional) >= 2:
            program, args = _program(args[positional[1]]), args[positional[1] + 1 :]
    if program in _MODULE_RUNNERS:
        module = _python_module(program, args)
        if module:
            return module
    if program == "ssh":
        host = _ssh_host(args)
        if not host:
            return "ssh"
        return f"ssh:{host}" if _BARE_ALIAS.match(host) else "ssh:<host>"
    return program


#: Identifying values in an error line, replaced before anything else because a signature is
#: written to `general-knowledge.jsonl` and into reports. An SSH key fingerprint (`SHA256:...`, or
#: colon-separated hex pairs).
_FINGERPRINT = re.compile(
    r"\bsha(?:1|256|384|512):[a-z0-9+/=]{16,}|(?<![0-9a-f:])(?:[0-9a-f]{2}:){7,}[0-9a-f]{2}(?![0-9a-f:])"
)
#: Mailboxes and `name=value` credentials are found by scanning, not by one regex. A regex that
#: has to find where a name or a local part STARTS either backtracks (a credential word between two
#: unbounded name runs took 12.3 s on one 4 KB line) or, bounded and anchored, misses a name longer
#: than its bound and lets a non-credential pair swallow a credential nested in its value
#: (`url=...?token=x`). The scans anchor on the `=` or the `@`, walk left over name characters, and
#: are linear: every walk stops at the end of the previous one.
#:
#: The domain of a mailbox, from its `@`.
_EMAIL_DOMAIN = re.compile(r"@[a-z0-9-]+(?:\.[a-z0-9-]+)+")
_EMAIL_LOCAL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789._%+-")
#: The characters of a `name` in `name=value`, a credential word in it, and the value after `=`.
_PAIR_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_.-")
_CREDENTIAL_NAME = re.compile(r"token|secret|password|passwd|key|auth")
_PAIR_VALUE_RUN = r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\s,;&]+"
_PAIR_SEPARATOR = re.compile(r"[=:]")
#: IPv4, and IPv6 candidates (checked by `_ipv6_or_text`, so a time such as `12:30:45` stays).
_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d]|\.\d)")
_IPV6 = re.compile(r"(?<![\w:])[0-9a-f]{0,4}(?::[0-9a-f]{0,4}){2,7}(?![\w:])")
#: A long credential-like token: 20 or more base64 or URL-safe characters holding both a digit and
#: a letter. Applied after the hex rule, so a pure hex id stays `<hex>`.
_TOKEN = re.compile(
    r"(?<![\w<+/=-])(?=[a-z0-9+/_=-]*\d)(?=[a-z0-9+/_=-]*[a-z])[a-z0-9+/_-]{20,}={0,2}(?![\w+/=-])"
)


def _ipv6_or_text(match: re.Match[str]) -> str:
    """`<ip>` for a valid IPv6 address, including letter-only groups; keep other colon text."""
    value = match.group(0)
    try:
        ipaddress.IPv6Address(value)
    except ipaddress.AddressValueError:
        return value
    return "<ip>"


def _redact_emails(line: str) -> str:
    """`line` with every mailbox (a local part of any length, `@`, a dotted domain) as `<email>`."""
    out: list[str] = []
    kept = 0
    # Consume a quoted mailbox whole before an internal `@domain` can split its local part.
    # Visit each run between quotes once; an unrelated unmatched quote must not hide an opener.
    index = 0
    while index < len(line):
        start = line.find('"', index)
        if start < 0:
            break
        index = start + 1
        while index < len(line) and line[index] != '"':
            index += 2 if line[index] == "\\" else 1
        if index >= len(line):
            break
        index += 1
        domain = _EMAIL_DOMAIN.match(line, index)
        if domain is not None:
            out.extend((line[kept:start], "<email>"))
            kept = index = domain.end()
        else:
            index -= 1  # The unproductive closer may open the next quoted mailbox.
    out.append(line[kept:])
    line = "".join(out)
    out = []
    kept = 0
    for domain in _EMAIL_DOMAIN.finditer(line):
        start = domain.start()
        if start < kept:
            continue
        while start > kept and line[start - 1] in _EMAIL_LOCAL_CHARS:
            start -= 1
        if start == domain.start():
            continue  # `@name.name` with no local part (a decorator, a handle): not a mailbox
        out.append(line[kept:start])
        out.append("<email>")
        kept = domain.end()
    out.append(line[kept:])
    return "".join(out)


def _redact_credential_pairs(line: str) -> str:
    """Mask credential values in assignments and quoted fields, allowing spaced separators.

    The name may be any length, and a pair that is NOT a credential keeps its value AND has it
    scanned, so `url=https://x/?token=abc` redacts the nested `token`.
    """
    from recall.security_policy import credential_value

    pair_value = re.compile(credential_value(_PAIR_VALUE_RUN))
    out: list[str] = []
    kept = 0
    position = 0
    while True:
        separator = _PAIR_SEPARATOR.search(line, position)
        if separator is None:
            break
        end = separator.start()
        position = end + 1
        while end > kept and line[end - 1].isspace():
            end -= 1
        quote = line[end - 1] if end > kept and line[end - 1] in "\"'" else ""
        if quote:
            end -= 1
        start = end
        while start > kept and line[start - 1] in _PAIR_NAME_CHARS:
            start -= 1
        if quote and (start == kept or line[start - 1] != quote):
            continue
        if _CREDENTIAL_NAME.search(line, start, end) is None:
            continue
        value_start = position
        value = pair_value.match(line, value_start)
        if value is None:
            while value_start < len(line) and line[value_start].isspace():
                value_start += 1
            value = pair_value.match(line, value_start)
        if value is None:
            continue
        out.append(line[kept:value_start])
        out.append("<redacted>")
        kept = position = value.end()
    out.append(line[kept:])
    return "".join(out)


_URL_USERINFO = re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^\s/?#]+@")
#: A bearer or basic credential with no authorization label before it; a labelled header is read
#: by `recall.security_policy`'s grammar instead (`_redact_authorization`).
_BARE_SCHEME = re.compile(r"\b(bearer|basic)\s+[^\s,;\"']+")


def _redact_authorization(line: str) -> str:
    """`line` with the credential of each authorization header as `<redacted>`."""
    from recall.security_policy import _authorization_spans, splice_spans

    return splice_spans(line, _authorization_spans(line), "<redacted>")


def _redact(line: str) -> str:
    """`line` (lower case) with fingerprints, mailboxes, credential values and addresses replaced."""
    line = _URL_USERINFO.sub(r"\1<redacted>@", line)
    line = _redact_authorization(line)
    line = _BARE_SCHEME.sub(r"\1 <redacted>", line)
    line = _FINGERPRINT.sub("<fingerprint>", line)
    line = _redact_emails(line)
    line = _redact_credential_pairs(line)
    line = _IPV6.sub(_ipv6_or_text, line)
    return _IPV4.sub("<ip>", line)


def _normalise(line: str) -> str:
    """Lowercase `line`; identifying values, paths, hex runs, long tokens and digit runs become
    placeholders; spaces collapse."""
    line = _redact(line.lower())
    line = _WINDOWS_PATH.sub("<path>", line)
    line = _UNC_PATH.sub("<path>", line)
    line = _POSIX_PATH.sub("<path>", line)
    line = _HEX_RUN.sub("<hex>", line)
    line = _TOKEN.sub("<token>", line)
    line = _DIGITS.sub("<n>", line)
    return _WHITESPACE.sub(" ", line).strip()


#: Words that mark the line of an error that says what went wrong, rather than progress, a
#: banner or a summary of counts.
_ERRORISH = re.compile(
    r"\b(error|errors|fatal|failed|failure|denied|not found|no such|cannot|can't|unable|refused|"
    r"timed out|timeout|exception|invalid|missing|not recognized|unrecognized|abort|aborted|"
    r"killed|panic)\b",
    re.IGNORECASE,
)
#: The last line of a Python traceback: `ValueError: ...`, `json.decoder.JSONDecodeError: ...`.
_EXCEPTION_LINE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning|Failure)\b")
_TRACEBACK = re.compile(r"^traceback \(most recent call last\)", re.IGNORECASE)
#: A pytest-style `===== 1 failed, 2 passed in 3.1s =====` banner: error-ish words, no content.
_BANNER = re.compile(r"^=+ .* =+$")
#: Three letters in a row: a line with fewer, once paths, hex ids and numbers are placeholders, is
#: a bare number or path (`8`, `/tmp/x`) and says nothing about the failure.
_WORD = re.compile(r"[a-z]{3}")
_PLACEHOLDER = re.compile(r"<[a-z]+>")


def _informative(line: str) -> bool:
    """Whether `line` still holds a word once every placeholder (`<path>`, `<n>`...) is removed."""
    bare = _PLACEHOLDER.sub(" ", _normalise(line))
    return _WORD.search(bare) is not None


def _error_lines(text: str) -> list[str]:
    """The non-empty, stripped lines of `text` with a leading `Exit code N` line removed."""
    lines = [line for line in (raw.strip() for raw in text.splitlines()) if line]
    if lines and _EXIT_HEADER.match(lines[0]):
        lines = lines[1:]
    return lines


def _detail_line(error: str) -> str | None:
    """The line of a failure that says what went wrong, or None when the error has no lines.

    The FIRST line after `Exit code N`, which an earlier version took, is mostly boilerplate in
    agent commands: measured over 662 failed shell calls (2026-08-28 to 2026-10-23), 177 held a
    Python traceback, whose first line is `Traceback (most recent call last):` in every one of
    them, and a chain of checks prints its passing steps first (`All checks passed!`). The rule,
    applied to the last `MAX_ERROR_CHARS` characters of the error (where the failure is printed),
    over lines that still hold a word once numbers and paths are placeholders:

    1. In a Python traceback, its last `ExceptionType: message` line.
    2. Else the last line with an error word (`error`, `fatal`, `failed`, `denied`, `not found`,
       `no such`, `cannot`, `refused`, `timed out`, ...) that is not a `=== ... ===` banner.
    3. Else the last such line; else the first non-empty line of the error's start.
    """
    tail = _error_lines(_without_ansi(error[-MAX_ERROR_CHARS:]))
    lines = [line for line in tail if _informative(line)]
    if any(_TRACEBACK.match(line) for line in lines):
        for line in reversed(lines):
            if _EXCEPTION_LINE.match(line):
                return line
    for line in reversed(lines):
        if _ERRORISH.search(line) and not _BANNER.match(line):
            return line
    if lines:
        return lines[-1]
    head = _error_lines(_without_ansi(error[:MAX_ERROR_CHARS]))
    return head[0] if head else None


def failure_signature(command: str, error: str) -> str:
    """`<family>|<detail>`: the same failure of the same kind of command gives the same string.

    `family` is `command_family(command)` cut to `FAMILY_CHARS`. `detail` is the line
    `_detail_line` chooses, normalised by `_normalise` and cut to `SIGNATURE_CHARS`. When the
    error has no line besides the header it is `exit:N` (not normalised) or, with no exit header
    either, `exit:?`. The error is read only in its first and last `MAX_ERROR_CHARS` characters,
    BEFORE any splitting or matching, so the cost does not depend on how much the command printed.
    A non-string `command` or `error` counts as empty. Never raises.
    """
    family = command_family(command)[:FAMILY_CHARS]
    error = error if isinstance(error, str) else ""
    detail = _detail_line(error)
    if detail is not None:
        return f"{family}|{_normalise(detail)[:SIGNATURE_CHARS]}"
    first = _without_ansi(error[:MAX_ERROR_CHARS]).lstrip().partition("\n")[0].strip()
    header = _EXIT_HEADER.match(first)
    return f"{family}|exit:{header.group(1) if header is not None else '?'}"


def _without_exit_header(text: str) -> str:
    """`text` without its leading `Exit code N` line, the one `failure_signature` also skips."""
    head, _newline, rest = text.lstrip().partition("\n")
    return rest if _EXIT_HEADER.match(head.strip()) else text


def rank_for_failure(entries: list[Entry], error: str, min_score: float) -> list[Entry]:
    """The entries whose symptoms and body best match `error`, best first, at most `MAX_PER_CALL`.

    A lexical BM25 (`prompt_time.rank`, unchanged), never an embedder. Each entry's document is its
    symptoms repeated `SYMPTOM_WEIGHT` times followed by its body, so a symptom phrase counts for
    more than the same words in the body. Kept when `score >= min_score`, AFTER the three gates
    `prompt_time.rank` applies on its own: an error with fewer than `MIN_QUERY_TOKENS` (3) distinct
    content tokens matches nothing, an entry must match at least `MIN_MATCHED_TOKENS` (2) of them,
    and an entry under `RELATIVE_FLOOR` (45%) of the top score is dropped. So a `min_score` of 0.0
    does not inject on any overlap at all. `prompt_time` is imported
    here, not at module level, so the `pre-tool-use` path never pays for it. Never raises: a broken
    entry list or an error that is not text gives `[]`.

    The query is the error WITHOUT a leading `Exit code N` line. Claude Code puts that header on
    every failed shell result, so leaving it in would add "exit" and "code" to every query, and any
    entry whose body says how a command exits would match every failure.
    """
    try:
        if not isinstance(error, str) or not entries:
            return []
        # Head AND tail: the `Exit code N` header is at the start, but a long failure is printed
        # at the END (which is also what `failure_signature` reads), after any amount of progress.
        if len(error) > MAX_ERROR_CHARS:
            error = error[:FAILURE_HEAD_CHARS] + "\n" + error[-(MAX_ERROR_CHARS - FAILURE_HEAD_CHARS):]
        query = _without_exit_header(_without_ansi(error))
        if not query.strip():
            return []
        from . import prompt_time

        by_id: dict[str, Entry] = {}
        documents: list[tuple[str, str, list[str]]] = []
        for entry in entries:
            if entry.id in by_id:
                continue
            by_id[entry.id] = entry
            text = " ".join(list(entry.symptoms) * SYMPTOM_WEIGHT) + " " + entry.body
            documents.append((entry.id, "", prompt_time.tokenize(text)))
        ranked = prompt_time.rank(documents, query, k=MAX_PER_CALL)
        kept = [by_id[name] for name, _summary, score in ranked if score >= min_score]
        return kept[:MAX_PER_CALL]
    except Exception:  # BROAD-CATCH: fail-open
        return []
