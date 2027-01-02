"""The credential token rules of the upload screen, the ledger's review mode and the source policy.

`recall_hooks.screening` refuses a file that holds one of these before it leaves the machine, and
`recall.security_policy.contains_token` withholds a recorded query that holds one. They live in
a package of their own so that neither side imports the other: the library must not load the
hooks, and a hook must not load the library.

`recall.security_policy` also hides what `token_spans` finds in the text it stores, under the
`secret` rule. A false match there replaces stored text, and a change to what is matched must raise
`_REDACTION_RULES_VERSION` in that module.

**Nothing here imports `recall`, `recall_hooks`, or anything outside the standard library.**

## Screen the text the SERVER will store, not the text on disk

⚠️ `normalise()` exists because an audit found a real bypass: the server strips NUL bytes before
indexing (`recall/index.py`), so a key with a NUL byte inserted into the middle of its prefix
passed a screen that read the file verbatim, and was reconstituted into a live key on the far
side. A gate that inspects a different byte sequence from the one that is stored is not a gate.
`secrets_in` screens the normalised form, and `hosted.scan` passes it the exact text it hashed.

## Why the rule set is small on purpose

This screens **prose about engineering**, which is the worst possible input for a naive secret
scanner. A memory corpus legitimately contains example DSNs, host names, redacted tokens and
whole paragraphs discussing credentials. `CLAUDE.md` in this very repository contains
`postgresql://user:pw@localhost/recall`. A scanner that flags those is not cautious, it is useless:
it fires on every sync, the person learns the warning means nothing, and the one real finding
arrives inside noise they have already been trained to skip.

Every rule here therefore matches a **structurally distinctive live credential**: a vendor prefix
plus a length, or a PEM header. Those shapes do not occur by accident in prose, except that a long
name after `sk-` or `pa-` can have one. Things deliberately NOT screened, because the
false-positive cost exceeds the benefit:

* bare high-entropy strings (every git sha, uuid and base64 blob in the corpus)
* database URLs (see the `CLAUDE.md` example above)
* anything matched only by a nearby word like "password" or "token"

The gap is stated rather than hidden: **a secret with no distinctive shape gets through.** This
raises the floor; it is not a guarantee, and `docs/SECURITY_MODEL.md` remains the honest statement
of the model.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product

_KEY_HEADER = re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")

#: `(rule name, pattern)`. The name is what a person is shown, so it says what was found rather
#: than which regex fired.
#:
#: Each pattern is anchored on a vendor's own prefix and its documented length. A prefix is what
#: makes a match evidence: a four-letter AWS prefix followed by exactly 16 uppercase alphanumerics
#: is an access key id and is not a word.
RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # The STS session prefix is included alongside the long-lived one: it has the identical 4+16
    # shape and is what a memo recording an `aws sts assume-role`, or a pasted credentials block,
    # actually contains. The identity-ARN prefixes are deliberately excluded, being identifiers
    # rather than credentials.
    ("an AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("a GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("a GitHub fine-grained token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{60,}\b")),
    ("an Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{24,}")),
    # ⚠️ The lookahead is not tidiness. Without it an Anthropic key matches this rule too, and
    # a person is told their memo holds an OpenAI key when it does not. The gate would still
    # refuse the file, so the mistake is invisible to a test that only asserts "withheld":
    # it was caught by asserting the exact rule LIST, which is why that test asserts equality
    # rather than membership.
    ("an OpenAI API key", re.compile(r"\bsk-(?!ant-)(?:proj-)?[A-Za-z0-9_\-]{32,}")),
    ("a Voyage API key", re.compile(r"\bpa-[A-Za-z0-9_\-]{32,}\b")),
    ("a Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}")),
    ("a Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}(?![0-9A-Za-z_\-])")),
    ("a Stripe secret key", re.compile(r"\bsk_live_[A-Za-z0-9]{20,}\b")),
    ("an npm access token", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    ("a PyPI API token", re.compile(r"\bpypi-AgEI[A-Za-z0-9_\-]{50,}")),
    ("a private key", _KEY_HEADER),
    # A search goes from the start of a run of token characters to its first `eyJ`: every `eyJ` of a
    # run shares the run's end, so trying each would be quadratic. `_token_matches` reads the `token`
    # group, so the run before it cannot make the token a placeholder.
    ("a signed token (JWT)", re.compile(
        r"(?<![A-Za-z0-9_\-])(?>[A-Za-z0-9_\-]*?(?=\beyJ))"
        r"(?P<token>eyJ[A-Za-z0-9_\-]{8,}+\.eyJ[A-Za-z0-9_\-]{8,}\.)"
    )),
)

#: 🔑 A cheap literal test that must fire before any rule can. Every match of a pattern above
#: contains one of these, so a text containing none of them cannot match any rule, and the 13 regex
#: scans per line can be skipped entirely.
#:
#: Measured over the 987-file store on this machine: the literals appear in 71 of 987 files, and
#: the whole-corpus screen went from 1.77s and 2.82s (two samples) to 0.54s and 0.45s, with
#: verdicts identical on every file. Note the tight prefixes matter: a loose set ("gh", "sk-")
#: hits 665 of 987 and buys almost nothing.
#:
#: ⛔ A prefilter is a guard that can silently mask every rule behind it, so a test asserts that
#: each rule's own fixture still fires through it. Add a literal here whenever you add a rule.
LITERALS: tuple[str, ...] = (
    "AKIA", "ASIA", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_",
    "sk-", "pa-", "xox", "AIza", "sk_live_", "npm_", "pypi-AgEI", "-----BEGIN", "eyJ",
)

#: Substrings that mark a match as an EXAMPLE rather than a credential.
#:
#: 🔑 Checked against the matched text itself, never against the surrounding line. A line reading
#: "the key below is not real" sitting above a live key would otherwise disarm the rule, and that
#: sentence is exactly what someone writes when pasting one.
PLACEHOLDERS: tuple[str, ...] = (
    "xxxx",
    "XXXX",
    "....",
    "example",
    "EXAMPLE",
    "redacted",
    "REDACTED",
    "your-",
    "YOUR-",
    "placeholder",
    "<",
)


@dataclass(frozen=True)
class Finding:
    """One reason a file may not leave the machine."""

    line: int
    """1-based, so it can be pasted after a colon and opened."""

    rule: str

    def __str__(self) -> str:
        return f"line {self.line}: {self.rule}"


def normalise(text: str) -> str:
    """The text as the SERVER will store it.

    NUL bytes are stripped, because `recall/index.py` strips them before indexing. Screening the
    unstripped form let a NUL-interrupted key through a gate that the server then turned back
    into a live key.
    """
    return text.replace("\x00", "")


def _is_placeholder(matched: str) -> bool:
    return any(marker in matched for marker in PLACEHOLDERS)


def secrets_in(text: str) -> list[Finding]:
    """Every structurally distinctive credential in `text`, one Finding per match, in line order.

    The matched text is never returned or logged. A scanner that prints what it found copies the
    secret into a log, a terminal and possibly a bug report, which is the same disclosure it exists
    to prevent, now in a place nobody is guarding.

    ⛔ **Every match on a line is examined, not just the first.** An audit found that the earlier
    `pattern.search` version returned NOTHING for a line holding a well-known documentation key
    followed by a live one: the example, being first, disarmed the rule for everything after it.
    "Here is the example, here is mine" is ordinary memo prose, so this was a live bypass rather
    than a crafted one, and it defeated the exact invariant `PLACEHOLDERS` above claims to hold.

    Lines are split on `\\n` alone rather than with `splitlines()`, which also breaks on `\\x0b`,
    `\\x0c`, `\\x85`, `\\u2028` and `\\u2029`. An editor counts `\\n`, and a line number offered
    for pasting after a colon has to mean the editor's line.
    """
    text = normalise(text)
    if not any(literal in text for literal in LITERALS):
        return []
    findings: list[Finding] = []
    for number, line in enumerate(text.split("\n"), start=1):
        readings = _token_readings(line)
        for rule, pattern in RULES:
            # Several readings can see the same token. Its start identifies it within a rule.
            starts = {start for reading in readings for start, _ in _token_matches(pattern, reading)}
            findings.extend(Finding(line=number, rule=rule) for _ in starts)
    return findings


#: What a rule's match leaves of its credential: a JWT's signature, and a private key after its
#: first line.
_JWT_SIGNATURE = re.compile(r"[A-Za-z0-9_\-]*")
_KEY_RUN = re.compile(r"[A-Za-z0-9+/=]{16}")
_KEY_EDGE = re.compile(r"-----(?P<edge>BEGIN|END) (?:[A-Z ]+ )?PRIVATE KEY-----")
#: Damaged boundaries need to occupy a whole line. A fragment of a word in prose is not a boundary.
_PEM_PREFIX = r"""[ \t]*(?:>[ \t]*|[-+][ \t]+)*(?:['"`])?"""
_PEM_DELIMITER = re.compile(
    _PEM_PREFIX + r"""(?P<boundary>-{2,}(?P<edge>BEGIN|END) (?:[A-Z ]+ )?PRIVATE KEY-*)['"`]?[ \t]*"""
)
_PEM_JSON_VALUE = re.compile(
    r'(?<!\\)"(?P<value>'
    + _KEY_HEADER.pattern
    + r'[ \t]*(?=\\[nr])(?:[^"\\\x00-\x1f]++|\\[^\x00-\x1f])*+)(?="|(?:\\)?\Z)'
)
_PEM_BODY_LINE = re.compile(_PEM_PREFIX + r"""(?P<body>[A-Za-z0-9+/]++={0,2})['"`]?[ \t]*""")
_PEM_BREAK = re.compile(r"\r\n?|\n|\\r\\n|\\[nr]")

#: Markdown underscores at the edge of a word, which hide the word edge a rule starts or ends at.
_EDGE_UNDERSCORES = re.compile(r"(?<!\w)_{1,3}(?!_)|(?<!_)_{1,3}(?!\w)")
#: The same, but not where a hyphen stands on the outer side: a token may hold `-_` or `_-`.
_OUTER_UNDERSCORES = re.compile(r"(?<![\w\-])_{1,3}(?!_)|(?<!_)_{1,3}(?![\w\-])")


def _token_readings(text: str) -> set[str]:
    """Read the original and the Markdown boundaries with positions preserved."""
    if "_" not in text:
        return {text}
    plain, outer = (
        marks.sub(lambda mark: " " * len(mark.group()), text) for marks in (_EDGE_UNDERSCORES, _OUTER_UNDERSCORES)
    )
    return {text, plain, outer}


def _token_matches(pattern: re.Pattern[str], reading: str) -> Iterator[tuple[int, int]]:
    token = pattern.groupindex.get("token", 0)
    for match in pattern.finditer(reading):
        if not _is_placeholder(match.group(token)):
            yield match.span(token)


def _private_key_end(reading: str, start: int, value_end: int | None = None) -> int:
    """Where a complete private key ends, or `start` if there is no complete key.

    Search for the last line in the same reading as the first. The next first line stops the
    search. Between explicit boundaries a long run is enough to withhold the enclosed text.
    """
    edge = _KEY_EDGE.search(reading, start) if value_end is None else _KEY_EDGE.search(reading, start, value_end)
    if edge is not None and edge["edge"] == "END":
        return edge.end() if _KEY_RUN.search(reading, start, edge.start()) else start
    return start


def _pem_lines(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    for boundary in _PEM_BREAK.finditer(text):
        yield start, boundary.start()
        start = boundary.end()
    yield start, len(text)
    yield len(text), len(text)  # Flush a pending body at the end of the document.


def _damaged_key_spans(text: str) -> Iterator[tuple[int, int]]:
    """Recognize whole encoded lines beside at least one PEM boundary."""
    begin: int | None = None
    body_start = body_end = body_size = 0
    encoded = False
    separated = False
    for start, end in _pem_lines(text):
        line = text[start:end]
        if start != len(text) and not line.strip():
            separated = True
            continue
        edge = _PEM_DELIMITER.fullmatch(line)
        if edge is not None and _is_placeholder(edge["boundary"]):
            edge = None
        body = _PEM_BODY_LINE.fullmatch(line)
        if body is not None:
            value = body["body"]
            if not (body_size and separated and value.isalpha() and len(value) < 32):
                if body_size == 0:
                    body_start = start + body.start("body")
                body_end = start + body.end("body")
                body_size += len(value)
                encoded |= not value.isalpha() or len(value) >= 32
                separated = False
                continue
        if body_size >= 16 and encoded:
            if edge is not None and edge["edge"] == "END":
                yield begin if begin is not None else body_start, start + edge.end("boundary")
            elif begin is not None:
                yield begin, body_end
        begin = start + edge.start("boundary") if edge is not None and edge["edge"] == "BEGIN" else None
        body_size = 0
        encoded = separated = False


def private_key_spans(text: str) -> Iterator[tuple[int, int]]:
    """Recognized PEM spans, including bodies adjacent to a damaged or lone boundary.

    Each (start, end) pair is a half-open character interval in the input string.
    Spans are yielded in unspecified order and may overlap or repeat.
    """
    if "PRIVATE KEY" not in text:
        return
    values = {match.start("value"): match.end("value") for match in _PEM_JSON_VALUE.finditer(text)}
    for reading in _token_readings(text):
        for start, first_line in _token_matches(_KEY_HEADER, reading):
            value_end = values.get(start)
            end = (
                _private_key_end(reading, first_line)
                if value_end is None
                else _private_key_end(reading, first_line, value_end)
            )
            if end != first_line:
                yield start, end
    for start, end in _damaged_key_spans(text):
        if start not in values:
            yield start, end
    for value_start, value_end in values.items():
        for start, end in _damaged_key_spans(text[value_start:value_end]):
            yield value_start + start, value_start + end


def token_spans(text: str) -> Iterator[tuple[int, int]]:
    """The whole span of each credential of `RULES` in `text`, in no particular order.

    Positions are in `text` as given and no NUL byte is stripped here, so a caller that hides text
    passes it without them. A token inside Markdown underscores is read too.

    Wider than the rule's match where the match only identifies the credential. A PEM boundary
    needs evidence of key material before it is hidden.
    """
    has_literal = any(literal in text for literal in LITERALS)
    if not has_literal and "PRIVATE KEY" not in text:
        return
    yield from private_key_spans(text)
    if not has_literal:
        return
    patterns = (pattern for _rule, pattern in RULES if pattern is not _KEY_HEADER)
    for pattern, reading in product(patterns, _token_readings(text)):
        for start, end in _token_matches(pattern, reading):
            if "token" in pattern.groupindex:
                signature = _JWT_SIGNATURE.match(text, end)
                assert signature is not None  # a `*` pattern always matches
                end = signature.end()
            yield start, end


__all__ = ["LITERALS", "PLACEHOLDERS", "RULES", "Finding", "normalise", "private_key_spans", "secrets_in", "token_spans"]
