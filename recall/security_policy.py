"""Source authorization, classification, redaction, and audit context."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field, replace
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Literal, get_args

from recall._env import strict_bool
from recall.source_scope import Scope, _normalize_path
from recall_rules import secrets_in, token_spans

if TYPE_CHECKING:
    from recall.types import Chunk

Classification = Literal["public", "internal", "confidential", "restricted"]


@dataclass(frozen=True)
class AccessContext:
    """The caller attributes required for a source policy decision."""

    principal: str
    tenant: str
    purpose: str = "retrieval"
    clearance: Classification = "internal"
    #: Under a source policy, required to read a source whose rule sets `SourceRule.allow_egress`
    #: and, whatever the rules say, to send passages to a model gated by `may_leave_host`.
    egress_allowed: bool = False


@dataclass(frozen=True)
class SourceRule:
    """Policy for one source prefix."""

    prefix: str
    classification: Classification = "internal"
    #: The principals admitted. EMPTY ADMITS EVERY PRINCIPAL: it is the open-rule form the policy
    #: file uses (`"principals": []`), and the opposite of `purposes`, where empty admits none.
    principals: frozenset[str] = field(default_factory=frozenset)
    purposes: frozenset[str] = field(default_factory=lambda: frozenset({"retrieval"}))
    #: Applied in this order, which can change the output when two patterns overlap, so the
    #: order is part of both policy digests.
    redactions: tuple[str, ...] = ()
    #: Despite the name, True RESTRICTS the source: reading it then requires a caller whose
    #: `AccessContext.egress_allowed` is True. False leaves egress unchecked for this source.
    #: docs/SECURITY_MODEL.md calls this "whether egress requires explicit permission".
    allow_egress: bool = False

    def __post_init__(self) -> None:
        normalized = _normalize_path(self.prefix)
        if not normalized:
            raise ValueError("source rule prefix must be non empty")
        object.__setattr__(self, "prefix", normalized)


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    source: str
    classification: Classification | None
    redactions: tuple[str, ...]
    reason: str
    policy_digest: str


_CLASSIFICATIONS: tuple[Classification, ...] = get_args(Classification)
_CLEARANCE_ORDER: dict[Classification, int] = {
    level: rank for rank, level in enumerate(_CLASSIFICATIONS)
}
#: The word that makes a name a credential.
#: `/etc/passwd:` and `/usr/bin/passwd:` name the file and the command, not a credential.
#: `PWD` is also the working directory, so a path after it is no password. `pass` alone counts
#: passed tests or names a step (`first_pass`), so it needs a service or account before it;
#: `.pgpass:` names a file.
_CREDENTIAL_WORD = (
    r"(?:(?:api|private|access|account)[_ -]?key|token|secret|passwords?|passphrase"
    r"|(?<!/etc/|/bin/)passwd"
    r"|pwd(?![\"']?\s*[:=]\s*[\"']?(?:(?:~|\.{1,2})?/|\$(?:[({]|(?-i:[A-Z]))|[a-z]:[\\/]))"
    r"|(?:db|database|sql|mysql|mssql|(?<!\.)pg|postgres|mongo|redis|smtp|imap|mail|email|ftp|sftp"
    r"|ssh|ldap|proxy|admin|root|user)_?pass)"
)
#: A credential name: the word with an optional prefix (`OPENAI_API_KEY`, `DB_PASSWORD`: `_` is a
#: word character, so a bare `\b` never matched inside one) and an optional suffix from a closed
#: list that must END in key, token, secret or value (`AWS_SECRET_ACCESS_KEY`), or `_id`
#: straight after secret (`CLIENT_SECRET_ID`), or `_base` after secret key. A number may follow
#: (`DB_PASSWORD_2`), but `token1` and `token_2` are words of a text, so a numbered token needs a
#: prefix (`GH_TOKEN_2`). So a setting such as `token_count: 5`,
#: `token_id: 12` or `password_auth: enabled` stays readable. Bounded, so the check below,
#: which runs at every character of a value, stays linear.
_CREDENTIAL_SUFFIX = (
    r"(?:(?:[_ -]?(?:access|private|signing|client|session|refresh|auth)){0,4}"
    r"[_ -]?(?:key|token|secret|value)|(?<=secret)_id)?(?:(?<=secret_key)_base)?"
    r"(?:(?:(?<!token)_?|(?<=[a-z0-9]_token)_)[0-9]{1,3})?"
)
#: A prefix written without `_`: anything before password, secret or a key (`PGPASSWORD`,
#: `clientSecret`), and before token a capital `T` or a known word (`accessToken`, `authtoken`).
_GLUED_PREFIX = (
    r"(?:[a-z0-9]{1,48}(?=password|secret|passphrase|(?:private|access|account)key"
    r"|(?-i:(?<=[a-z0-9])Token))|(?:access|auth|refresh|session)(?=token))?"
)
_CREDENTIAL_NAME = (
    r"_{0,2}(?:[a-z0-9]{1,48}_{1,2}){0,12}" + _GLUED_PREFIX + _CREDENTIAL_WORD + _CREDENTIAL_SUFFIX
)
#: Where a match STARTS the prefix is unbounded, as it always was: the `\b` before it sits only
#: at the start of a word run, so that scan is linear. Only the stop check below is bounded.
_CREDENTIAL_NAME_START = (
    r"(?:[a-z0-9]+_{1,2})*" + _GLUED_PREFIX + _CREDENTIAL_WORD + _CREDENTIAL_SUFFIX
)
#: Where a value must stop: at the start of another credential assignment glued to it
#: (`password=abc&token=xyz`, `password':a}token =x`), so that one is matched on its own and
#: its value is redacted too, instead of being swallowed as part of the first value.
#: `(?<!\w)` mirrors the `\b` a credential name starts at, so a value stops only where a
#: match of its own can begin.
_VALUE_CHAR = r"(?:(?!(?<!\w)" + _CREDENTIAL_NAME + r"[\"']?\s*[:=])[^\s,;])"
_QUOTED = r"(?:\"[^\"\n]*\"|'[^'\n]*')"
#: A value may start with `,` or `;` (`password=,x`), but the same character ends an EMPTY field,
#: so it counts only when a value follows it: not a blank (`f(token=, x)`, an INI `; comment`), a
#: closing quote or bracket, or the next field's name (`Password=;Server=db`, while `==` is base64
#: padding). A comma with a blank on both sides stands where the value does (`secret: , x`).
_LEADING_DELIMITER = (
    r"(?:[ \t]*+[,;]++|[ \t]++,[ \t]++)"
    r"(?!\Z|[\s,;)\]}>\\`|]|[\"'](?!\w)|[\"']?[\w.-]{1,64}[\"']?[ \t]*[:=](?!=))"
)


def credential_value(run: str) -> str:
    """The pattern of a whole credential value whose ordinary characters the pattern `run` matches.

    For a redactor that keeps names and a value alphabet of its own but must end a value where the
    `secret` rule does: it reads a value that starts with `,` or `;`, and one that follows an empty
    assignment (`token=secret=;x`). Match it straight after the separator.
    """
    return rf"(?:{_LEADING_DELIMITER})?(?:{run})(?:(?<==){_LEADING_DELIMITER}(?:{run}))*+"


#: A value that is itself an empty assignment (`token=secret=`), on the label's own line so that
#: nested empty YAML keys stay. Only the last link of a chain is empty: one followed by a value,
#: on the next line included, is matched on its own together with that value.
_EMPTY_ASSIGNMENT = (
    r"[ \t]*+" + _CREDENTIAL_NAME + r"[\"']?[ \t]*+[:=](?!\s*+[^\s,;]|" + _LEADING_DELIMITER + r")"
)
#: A credential name where a word starts, after one or two leading underscores too.
_NAME_AT_WORD = r"(?:\b|(?<=\b_)|(?<=\b__))" + _CREDENTIAL_NAME_START
_SECRET_PATTERN = (
    r"(?i)(?:" + _NAME_AT_WORD + r"[\"']?\s*[:=](?:" + _EMPTY_ASSIGNMENT
    + r"|(?:" + _LEADING_DELIMITER + r"|\s*)"
    # A value that STARTS with a quote is a run of closed quoted segments and ordinary
    # characters (`TOKEN="abc"'def'` is abcdef to a shell). Any other value is the old unquoted
    # run: a quote after it is the closing quote of the string it sits in
    # (`"content": "set TOKEN=abc",`), and pairing that with the next field's quote would erase
    # the fields that follow.
    + r"(?:" + _QUOTED + r"(?:" + _QUOTED + r"|(?![\"'])" + _VALUE_CHAR + r")*" + _VALUE_CHAR + r"*"
    + r"|" + _VALUE_CHAR + r"+))"
    # A bare bearer value is redacted only when it is token shaped: 16 or more token characters,
    # at least one a digit. "The bearer of bad news" is prose, and a redaction cannot be undone
    # in the stored text. Accepted: a 16+ character hyphenated phrase with a digit after
    # "bearer" ("bearer 2024-annual-report-x") is redacted too. Narrowing that away also missed
    # real keys (`sk-proj-...`, `sk-ant-...`) and a few percent of random tokens.
    + r"|\bbearer\s+(?=[a-z0-9._~+/=-]*[0-9])"
    + r"[a-z0-9._~+/=-]{16,})"
)
_SECRET_ASSIGNMENT = re.compile(_SECRET_PATTERN)

#: An authorization header names no key, so its value is read by the credentials grammar of
#: RFC 9110 section 11.4: a scheme, then a token68 or a list of `name=value` parameters. Reading
#: the grammar, not a character class, is what stops a credential before the prose after it.
#: The value may start on the next, indented line (YAML, a folded header).
_AUTH_LABEL = re.compile(r"(?i)\bauthorization[\"']?[ \t]*[:=][ \t]*(?:\r?\n[ \t]+)?")
#: A word runs to a blank or a delimiter: a raw credential may hold `:` (`Basic user:pass`),
#: `%`, `!` or `@`, and keeping any of its tail would disclose it.
_AUTH_WORD = re.compile(r"[^\s,;\"']+")
_AUTH_BLANK = re.compile(r"[ \t]+")
_AUTH_PARAM = r"[\w-]+[ \t]*=[ \t]*(?:\"(?:[^\"\\\n]|\\.)*\"?|[^\s,\"]+)"
_AUTH_PARAMS = re.compile(_AUTH_PARAM + r"(?:[ \t]*,[ \t]*" + _AUTH_PARAM + r")*")
#: The registered HTTP schemes and common vendor ones: their credential is redacted whatever it
#: looks like, since a Basic credential can be plain letters.
_AUTH_SCHEMES = frozenset({
    "basic", "bearer", "digest", "negotiate", "ntlm", "kerberos", "token", "apikey", "api-key",
    "hoba", "mutual", "vapid", "hawk", "oauth", "dpop", "privatetoken", "scram-sha-1",
    "scram-sha-256", "aws4-hmac-sha256", "sharedkey", "signature",
})
#: Any other word counts as a credential only when token shaped: eight or more characters with a
#: digit or `=` among them, or 24 or more. So `Authorization: see the docs` stays readable.
_TOKEN_SHAPED = re.compile(r"(?=.*[0-9=]).{8,}|.{24,}", re.DOTALL)


def _auth_credential_end(text: str, start: int, end: int) -> tuple[int, int] | None:
    """The credential span of the header value `text[start:end]`, or None when it holds none."""
    first = _AUTH_WORD.match(text, start, end)
    if first is None:
        return None
    # `Bearer: <credential>` and `Bearer:<credential>` are malformed but written; the colon does
    # not unmake the scheme.
    head, colon, glued = first.group().partition(":")
    if colon and glued and head.lower() in _AUTH_SCHEMES:
        credential = start + len(head) + 1
        params = _AUTH_PARAMS.match(text, credential, end)
        return credential, first.end() if params is None else max(first.end(), params.end())
    known = first.group().lower().rstrip(":") in _AUTH_SCHEMES
    if not known and _TOKEN_SHAPED.fullmatch(first.group()):
        return start, first.end()
    blank = _AUTH_BLANK.match(text, first.end(), end)
    if blank is None:
        return None
    params = _AUTH_PARAMS.match(text, blank.end(), end)
    if params is not None:
        return blank.end(), params.end()
    word = _AUTH_WORD.match(text, blank.end(), end)
    if word is None or not (known or _TOKEN_SHAPED.fullmatch(word.group())):
        return None
    return blank.end(), word.end()


def _authorization_spans(text: str) -> Iterator[tuple[int, int]]:
    """Each authorization credential; a quoted value is redacted to its own closing quote."""
    for label in _AUTH_LABEL.finditer(text):
        start = label.end()
        quote = text[start : start + 1]
        if quote in {'"', "'"}:
            # The value ends at the quote that opened it (an apostrophe inside "..." is text).
            close = re.compile(r"(?:[^%s\\\n]|\\.)*" % quote).match(text, start + 1)
            assert close is not None  # a `*` pattern always matches
            span = _auth_credential_end(text, start + 1, close.end())
            if span is not None:
                yield span[0], close.end()
            continue
        line_end = text.find("\n", start)
        span = _auth_credential_end(text, start, len(text) if line_end < 0 else line_end)
        if span is not None:
            yield span


#: The lookbehind lets a scheme start only where a run of scheme characters starts, so a long
#: dotted run with no `://` is scanned once, not once per word in it.
_URI_SCHEME = re.compile(r"(?i)(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*://")
#: Where a URI's authority ends whatever came before.
_AUTHORITY_END = frozenset(" \t\r\n\f\v/?#<>`|")
#: After a quote, these mean the quote closed a JSON or CSV field the URI sat in.
_FIELD_CLOSE = frozenset(",:;}])")


def _userinfo_spans(text: str) -> Iterator[tuple[int, int]]:
    """The userinfo of each `scheme://userinfo@host`, user and password both.

    The userinfo ends at the LAST `@` of the authority, so a raw `@` or quote in a password is
    covered. Once an `@` is seen, a `,`, `;` or `)` ends the authority, since a host holds none:
    `u:p@h,ops@example.com` keeps `h,ops@example.com`.
    """
    scanned = 0
    for scheme in _URI_SCHEME.finditer(text):
        if scheme.start() < scanned:
            continue
        start = index = scheme.end()
        at = -1
        while index < len(text):
            char = text[index]
            following = text[index + 1 : index + 2]
            if char in _AUTHORITY_END or (at >= 0 and char in ",;)"):
                break
            if char in "\"'" and (not following or following.isspace() or following in _FIELD_CLOSE):
                break
            if char == "@":
                at = index
            index += 1
        scanned = index
        if at > start:
            yield start, at


#: Marks that end Markdown or HTML emphasis or code around a label: `**Password:** x`,
#: `` `api_key`: x ``, `<b>Token</b>: x`.
_CLOSING_MARK = r"(?:[*_~`]{1,6}|</(?:b|strong|i|em|code|u)>)"
_MARKED_LABEL = re.compile(
    r"(?i)\b(?P<lead>_*+)(?:" + _CREDENTIAL_NAME_START + r"|(?P<authorization>authorization))(?P<inner>"
    + _CLOSING_MARK + r")?[\"']?[ \t]*[:=](?P<outer>" + _CLOSING_MARK + r")?"
)
#: How far back on its line a label's opening mark may stand.
_OPENING_MARK_REACH = 200
#: `` `token=` parameter `` is prose about a name, so after a code mark that closes past the
#: separator only a quoted or token shaped word is a value.
_CODE_LABEL_VALUE = re.compile(r"[ \t]*(?:[\"'`]|(?=[^\s,;]{0,40}[0-9=])[^\s,;]{8}|[^\s,;]{24})")


_VALUE_LINE_BREAK = re.compile(r"\r\n?|\n")
_VALUE_LIST_MARKER = r"(?:[-+*]|[0-9]{1,9}[.)])"
_VALUE_LAYOUT = re.compile(
    rf"[ \t]*+(?P<line>{_VALUE_LINE_BREAK.pattern})"
    rf"(?:[ \t]++|{_VALUE_LINE_BREAK.pattern}|>|{_VALUE_LIST_MARKER}[ \t]++)*+"
)
_VALUE_CONTAINER_PREFIX = re.compile(
    rf"(?P<indent> *+)(?:(?P<quote>> ?)|(?P<item>{_VALUE_LIST_MARKER}(?:[ \t]++|$)))?"
)


@dataclass(frozen=True, slots=True)
class _ValueListItem:
    indent: int
    marker: str


_ValueContainers = tuple[_ValueListItem | None, ...]
_VALUE_FENCE = re.compile(r"(?P<mark>`{3,}+|~{3,}+)(?P<info>[^\r\n]*+)")
_VALUE_PARAGRAPH_INTERRUPT = re.compile(
    r"(?:#{1,6}(?: |$)|(?P<rule>[-*_])(?: *+(?P=rule)){2,}+ *+$)"
)
_VALUE_SETEXT_UNDERLINE = re.compile(r"(?:=++|-++) *+")


def _value_line_ranges(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    for line_break in _VALUE_LINE_BREAK.finditer(text, start, end):
        yield start, line_break.start()
        start = line_break.end()
    yield start, end


def _value_line_containers(
    line: str, parents: _ValueContainers, *, paragraph_open: bool = False,
) -> tuple[_ValueContainers, int, bool, str]:
    """Match prior containers before starting new items. A quote has no item indent."""
    line = line.expandtabs(4)
    offset = 0
    shared = 0
    prefix = _VALUE_CONTAINER_PREFIX.match(line)
    assert prefix is not None
    for parent in parents:
        if parent is None:
            if prefix["quote"] is None:
                break
            offset = prefix.end()
            prefix = _VALUE_CONTAINER_PREFIX.match(line, offset)
            assert prefix is not None
        elif offset + parent.indent > prefix.end("indent"):
            break
        else:
            offset += parent.indent
        shared += 1

    children: list[_ValueListItem | None] = []
    previous_item = parents[shared] if shared < len(parents) else None
    while prefix["quote"] is not None or prefix["item"] is not None:
        end = prefix.end()
        item = prefix["item"]
        if item is None:
            children.append(None)
        else:
            marker = item.rstrip()
            if (
                paragraph_open
                and not children
                and marker[0].isdigit()
                and int(marker[:-1]) != 1
                and (previous_item is None or previous_item.marker != marker[-1])
            ):
                break
            padding = 1 if item == marker else 0
            children.append(_ValueListItem(end - offset + padding, marker[-1]))
        offset = end
        prefix = _VALUE_CONTAINER_PREFIX.match(line, offset)
        assert prefix is not None
    if not children and prefix["item"] is None and prefix.end() == len(line):
        return parents, len(parents), False, ""
    return (
        parents[:shared] + tuple(children), shared,
        any(indent is not None for indent in children), line[offset:],
    )


def _value_paragraph_context(
    line: str, containers: _ValueContainers, paragraph_open: bool, fence_mark: str,
) -> tuple[_ValueContainers, bool, str]:
    current, shared, _, tail = _value_line_containers(line, containers, paragraph_open=paragraph_open)
    content = tail.lstrip(" ")
    indentation = len(tail) - len(content)
    same_container = shared == len(containers) and current == containers
    fence = _VALUE_FENCE.fullmatch(content) if indentation < 4 else None
    if fence_mark and shared == len(containers):
        if same_container and fence and fence["mark"].startswith(fence_mark) and not fence["info"].strip():
            return containers, False, ""
        return containers, False, fence_mark
    if fence and (fence["mark"][0] == "~" or "`" not in fence["info"]):
        return current, False, fence["mark"]
    if not content:
        return current, False, ""
    if indentation < 4:
        setext = same_container and paragraph_open and _VALUE_SETEXT_UNDERLINE.fullmatch(content)
        if setext or _VALUE_PARAGRAPH_INTERRUPT.match(content):
            return current, False, ""
    if paragraph_open and shared < len(containers) and len(current) == shared:
        return containers, True, ""
    return current, (paragraph_open and same_container) or indentation < 4, ""


def _crosses_list_boundary(
    text: str, layout: re.Match[str], containers: _ValueContainers
) -> bool:
    item_owner = max((index for index, indent in enumerate(containers, 1) if indent is not None), default=0)
    if not item_owner:
        return False
    shared = len(containers)
    for start, end in _value_line_ranges(text, layout.end("line"), layout.end()):
        containers, retained, starts_item, _ = _value_line_containers(text[start:end], containers)
        shared = min(shared, retained)
        if starts_item and shared < item_owner:
            return True
    return False

def _without_label_marks(text: str) -> str:
    """Blank credential label marks without changing offsets.

    A mark counts only when the same one opens earlier on the line, so a masked `password=***`
    keeps its value. Keep the marks when the next Markdown list item owns the following text.
    Authorization labels still normalize for the folded header grammar.
    """

    line_end = -1
    containers: _ValueContainers = ()
    paragraph_open = False
    fence_mark = ""

    def blank(label: re.Match[str]) -> str:
        nonlocal line_end, containers, paragraph_open, fence_mark
        name = label.end("lead")
        before = text[max(0, name - _OPENING_MARK_REACH) : name].rpartition("\n")[2].lower()
        plain = label.group()
        for group in ("inner", "outer"):
            mark = label.group(group)
            if mark is None or (f"<{mark[2:-1].lower()}" if mark[0] == "<" else mark[::-1]) not in before:
                continue
            if group == "outer" and "`" in mark and not _CODE_LABEL_VALUE.match(text, label.end()):
                continue
            start = label.start(group) - label.start()
            plain = plain[:start] + " " * len(mark) + plain[start + len(mark) :]
        if plain == label.group():
            return plain
        layout = _VALUE_LAYOUT.match(text, label.end())
        if layout is not None and label["authorization"] is None:
            if label.start() > line_end:
                following = _VALUE_LINE_BREAK.search(text, label.start())
                content_end = following.start() if following is not None else len(text)
                for line_start, line_stop in _value_line_ranges(text, line_end + 1, content_end):
                    containers, paragraph_open, fence_mark = _value_paragraph_context(
                        text[line_start:line_stop], containers, paragraph_open, fence_mark,
                    )
                line_end = following.end() - 1 if following is not None else len(text)
            if _crosses_list_boundary(text, layout, containers):
                return label.group()
        lead = len(label["lead"])
        return " " * lead + plain[lead:]

    return _MARKED_LABEL.sub(blank, text)


#: A sign other than `:` or `=` between a credential name and its value, or a YAML block mark after
#: the `:`. An arrow or a comparison is also prose and code about a name, so its value must be quoted
#: or token shaped.
_OTHER_SEPARATOR = re.compile(
    r"(?i)" + _NAME_AT_WORD + r"[\"'`]?[ \t]*(?P<sign>[:?+]=|\uff1a|\uff1d|:[ \t]*[|>][+-]?[0-9]?[+-]?[ \t]*(?=\r?\n)"
    r"|(?:=>|={2,3}|->|<-|\u2192)(?=" + _CODE_LABEL_VALUE.pattern + r"))"
)
#: Every sign `_OTHER_SEPARATOR` reads: text without one skips the slower search for a name before it.
_OTHER_SIGN = re.compile(r"[:?+=]=|=>|->|<-|[\u2192\uff1a\uff1d]|:[ \t]*[|>]")
#: A command flag and the blank, or the comma of an argument list, before its value, which may stand
#: on the next line of the command. Not a value: the next flag, a placeholder, a shell variable
#: (single quotes make it a value), the `id=` of a Docker secret mount, or a word that goes on a
#: sentence.
_FLAG = re.compile(
    r"(?i)(?<![\w-])--?(?:[a-z0-9]{1,32}-){0,6}" + _CREDENTIAL_NAME_START
    + r"(?:[\"'][ \t]*(?P<comma>,)(?=\s*[\"'][^\s\"'-])|(?P<blank>(?:[ \t]|\\\r?\n)*[ \t])"
    r"(?![ \t]|[-\[{(|&>)\]\\]|[\"']?<|\"?\$[a-z_{(]|id="
    r"|(?:is|are|and|or|to|for|in|on|with|from|if|when|must|should|can|may|options?|flags?|arguments?"
    r"|parameters?)(?:[,.;:)]?(?:\s|\Z)))(?=\S))"
)


def _with_plain_separators(text: str) -> str:
    """`text` with what separates a credential name from its value written `=`, offsets unchanged."""

    def plain(match: re.Match[str]) -> str:
        assert match.lastgroup is not None  # every alternative names its separator
        start, end = (at - match.start() for at in match.span(match.lastgroup))
        found = match.group()
        return found[:start] + "=".rjust(end - start) + found[end:]

    if _OTHER_SIGN.search(text):
        text = _OTHER_SEPARATOR.sub(plain, text)
    return _FLAG.sub(plain, text)


def _secret_spans(text: str) -> Iterator[tuple[int, int]]:
    plain = _without_label_marks(text)
    for reading in {text, plain, _with_plain_separators(plain)}:
        yield from (match.span() for match in _SECRET_ASSIGNMENT.finditer(reading))
        yield from _authorization_spans(reading)
    yield from _userinfo_spans(text)
    yield from token_spans(text)


def contains_credential(text: str) -> bool:
    """Whether the `secret` redaction rule would hide anything in `text`."""
    return any(start < end for start, end in _secret_spans(text))


def contains_token(text: str) -> bool:
    """Whether `text` holds a bare credential token of `recall_rules.RULES`."""
    return bool(secrets_in(text))


#: A date a phone must not swallow: dash-joined year, month and day, years 1000 to 2999 (owner,
#: 2026-12-12). A 4-2-4 group such as `0201-12-1234` is no date, so it stays a phone.
_ISO_DATE = re.compile(r"(?<!\d)[12]\d{3}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])(?!\d)")
_PHONE_PATTERN = re.compile(r"(?<![\w+])\+?\d[\d ()-]{7,}\d(?!\w)")


def _phone_spans(text: str) -> Iterator[tuple[int, int]]:
    """Phones found between dates: a date splits a digit run, so it and its time survive.

    Digits inside a bare token are no phone: hiding them would leave the token's tail readable, in
    a shape the `secret` rule no longer knows when it runs after this one.
    """
    chars = list(text)
    for first, last in token_spans(text):
        chars[first:last] = "x" * (last - first)
    text = "".join(chars)
    start = 0
    for date in [*_ISO_DATE.finditer(text), None]:
        end = len(text) if date is None else date.start()
        yield from (match.span() for match in _PHONE_PATTERN.finditer(text, start, end))
        if date is not None:
            start = date.end()


#: Raise when what a redaction rule matches changes, so the next index run re-redacts text an
#: older rule stored: it reaches every reuse check through `build_digest`, and the read side
#: `digest` stays, so chunks already stored remain readable until they are rebuilt.
#: 2: the phone rule keeps dates, the secret rule reads any authorization scheme and URI userinfo.
#: 3: the secret rule reads `passwd`, a value starting with `,` or `;`, and an empty assignment
#: as a value.
#: 4: the secret rule reads a label through the Markdown or HTML marks around it.
#: 5: the secret rule reads camelCase, numbered and further credential names.
#: 6: the secret rule reads bare tokens and private keys, and the phone rule leaves them whole.
#: 7: the secret rule reads separators other than `:` and `=`, and command flags.
_REDACTION_RULES_VERSION = 8
#: The last alternative steps over a whole run of address characters that holds no address, so each
#: run is tried once; a `\b` start tried every word in it, which was quadratic. An address starts
#: at the first word character of its run, or right where the previous address ended inside it.
_EMAIL = re.compile(
    r"(?:(?<=\w)|[.+-]*+(?=\w))([\w.+-]++@[\w.-]+\.[A-Za-z]{2,}\b)|[\w.+-]++"
)
_REDACTIONS: dict[str, Callable[[str], Iterator[tuple[int, int]]]] = {
    "email": lambda text: (match.span(1) for match in _EMAIL.finditer(text) if match[1]),
    "phone": _phone_spans,
    "secret": _secret_spans,
}


def personal_spans(text: str) -> Iterator[tuple[int, int]]:
    """The spans the `email` and `phone` redaction rules hide in `text`, in no particular order."""
    yield from _REDACTIONS["email"](text)
    yield from _REDACTIONS["phone"](text)


def splice_spans(text: str, spans: Iterable[tuple[int, int]], marker: str) -> str:
    """`text` with each span replaced by `marker`; overlapping or touching spans become one.

    Spans may come in any order and nest: a label inside a credential yields a span inside the
    credential's, and replacing them one by one would write the outer credential's tail back out.
    """
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        elif start < end:
            merged.append([start, end])
    pieces: list[str] = []
    done = 0
    for start, end in merged:
        pieces.extend((text[done:start], marker))
        done = end
    return "".join(pieces) + text[done:]


def _redacted(text: str, name: str) -> str:
    """`text` with every span the named rule finds replaced."""
    return splice_spans(text, _REDACTIONS[name](text), f"[REDACTED:{name}]")
#: The only keys a policy file may use. An unknown key is refused rather than ignored, because
#: every rule default is the permissive one: a misspelled `classification` silently became
#: `internal`, and a misspelled `allow_egress` silently dropped the egress requirement.
_POLICY_KEYS = frozenset({"default_deny", "rules"})
_RULE_KEYS = frozenset(
    {"prefix", "classification", "principals", "purposes", "redactions", "allow_egress"}
)


def refuse_foreign_context(
    store: object,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> None:
    """Refuse a policy without a caller, or a caller from another tenant, before `store` is read.

    `SourceSecurityPolicy.decide` ignores the tenant, so this is where it is compared. Without a
    policy there is nothing to check, and a store that names no tenant is not refused.
    """
    if security_policy is None:
        return
    if access_context is None:
        raise ValueError("access_context is required when security_policy is configured")
    store_tenant = getattr(store, "tenant", None)
    if isinstance(store_tenant, str) and store_tenant != access_context.tenant:
        raise PermissionError("access context tenant does not match the serving store")


def _strict_bool(raw: object, *, field_name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in {0, 1}:
        return bool(raw)
    if isinstance(raw, str) and raw.strip():
        # One vocabulary for every security boolean; an empty value is refused here because a
        # policy field such as default_deny must never fall to false through a blank string.
        try:
            return strict_bool(raw, name=field_name)
        except ValueError:
            pass
    raise ValueError(f"{field_name} must be a boolean")


class SourceSecurityPolicy:
    """A deny by default source policy that can constrain both writes and reads."""

    def __init__(self, rules: tuple[SourceRule, ...], *, default_deny: bool = True) -> None:
        if not default_deny:
            raise ValueError("source security policy must use default_deny=true")
        prefixes = [rule.prefix for rule in rules]
        if len(prefixes) != len(set(prefixes)):
            raise ValueError("source security policy cannot contain duplicate prefixes")
        self._rules = tuple(sorted(rules, key=lambda rule: rule.prefix))
        self._matching_rules = tuple(
            sorted(self._rules, key=lambda rule: (len(rule.prefix), rule.prefix), reverse=True)
        )
        payload = {
            "default_deny": default_deny,
            # Older indexers could take the source identity from document metadata.
            "source_identity_version": 2,
            "rules": [
                {
                    "prefix": rule.prefix,
                    "classification": rule.classification,
                    "principals": sorted(rule.principals),
                    "purposes": sorted(rule.purposes),
                    # Authored order, not sorted: `redact_with_decision` applies them in this
                    # order and overlapping patterns give different text, so a reorder must
                    # change the digest the generation build reuses chunks on.
                    "redactions": list(rule.redactions),
                    "allow_egress": rule.allow_egress,
                }
                for rule in self._rules
            ],
        }
        self.digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        #: What the stored text depends on (prefixes, redactions and the redaction rules version).
        content_payload = {
            "redaction_rules_version": _REDACTION_RULES_VERSION,
            "rules": [
                {"prefix": rule.prefix, "redactions": list(rule.redactions)}
                for rule in self._rules
            ]
        }
        self.content_digest = hashlib.sha256(
            json.dumps(content_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        #: What a stored chunk was built under. The index fingerprint, the generation build's
        #: chunk reuse and the lite refresh key compare this, never `digest` alone, so a change to
        #: a redaction rule's code rebuilds text an older rule stored.
        self.build_digest = hashlib.sha256(
            f"{self.digest}\x00{self.content_digest}".encode("utf-8")
        ).hexdigest()

    @property
    def rules(self) -> tuple[SourceRule, ...]:
        return self._rules

    def _matching(self, source: str) -> tuple[SourceRule, ...]:
        normalized = _normalize_path(source)
        return tuple(
            rule
            for rule in self._matching_rules
            if normalized == rule.prefix or normalized.startswith(rule.prefix + "/")
        )

    def decide(self, source: str, context: AccessContext) -> PolicyDecision:
        """Decide one source by its LONGEST matching prefix; no match denies.

        The rule admits when the principal is listed (or the list is empty, which admits
        everyone), the purpose is listed, the clearance reaches the classification, and egress is
        allowed or the rule does not require it. `AccessContext.tenant` is not consulted.
        """
        matches = self._matching(source)
        if not matches:
            return PolicyDecision(
                False,
                source,
                None,
                (),
                "no source policy rule matched",
                self.digest,
            )
        rule = matches[0]
        allowed = (
            (not rule.principals or context.principal in rule.principals)
            and context.purpose in rule.purposes
            and _CLEARANCE_ORDER[context.clearance] >= _CLEARANCE_ORDER[rule.classification]
            and (context.egress_allowed or not rule.allow_egress)
        )
        reason = "allowed" if allowed else "principal, purpose, clearance, or egress denied"
        return PolicyDecision(
            allowed,
            source,
            rule.classification,
            rule.redactions,
            reason,
            self.digest,
        )

    def redact(self, source: str, text: str, context: AccessContext) -> tuple[str, PolicyDecision]:
        decision = self.decide(source, context)
        return self.redact_with_decision(text, decision)

    def allows_stored_chunk(self, chunk: Chunk, context: AccessContext) -> bool:
        """Authorize the stored representation against the current policy as retrieval does."""
        file = chunk.metadata.get("file")
        return chunk.metadata.get("security_policy_digest") == self.digest and self.decide(
            file if isinstance(file, str) and file else chunk.source, context
        ).allowed

    def redact_with_decision(self, text: str, decision: PolicyDecision) -> tuple[str, PolicyDecision]:
        """Apply the decision's redactions in order; raise PermissionError when it denies."""
        if not decision.allowed:
            raise PermissionError(f"source {decision.source!r} denied: {decision.reason}")
        redacted = text
        for name in decision.redactions:
            if name not in _REDACTIONS:
                raise ValueError(f"unknown redaction rule {name!r}")
            redacted = _redacted(redacted, name)
        return redacted, decision

    def scope_for(self, context: AccessContext) -> Scope:
        # A prefix scope is a conservative representation of longest-prefix policy evaluation.
        # Do not emit an allowed parent when a more specific rule denies a descendant, because
        # SQL cannot express the longest-match exception with one positive prefix predicate.
        decisions = {rule.prefix: self.decide(rule.prefix, context) for rule in self._rules}
        allowed: list[str] = []
        for rule in self._rules:
            if not decisions[rule.prefix].allowed:
                continue
            has_denied_descendant = any(
                other.prefix.startswith(rule.prefix + "/")
                and not decisions[other.prefix].allowed
                for other in self._rules
            )
            if not has_denied_descendant:
                if not any(prefix == rule.prefix or rule.prefix.startswith(prefix + "/") for prefix in allowed):
                    allowed = [prefix for prefix in allowed if not prefix.startswith(rule.prefix + "/")]
                    allowed.append(rule.prefix)
        return Scope(source_prefixes=tuple(dict.fromkeys(allowed)), security_policy_digest=self.digest)

    def constrain_scope(self, scope: Scope | None, context: AccessContext) -> Scope:
        """Intersect a caller's scope with `scope_for`; a scope from another policy raises."""
        security_scope = self.scope_for(context)
        if scope is None:
            return security_scope
        if (
            scope.security_policy_digest is not None
            and scope.security_policy_digest != self.digest
        ):
            raise ValueError("scope was created for a different source security policy")
        if scope.source_prefixes is None:
            return replace(
                scope,
                source_prefixes=security_scope.source_prefixes,
                security_policy_digest=self.digest,
            )
        combined: list[str] = []
        for left in scope.source_prefixes or ():
            for right in security_scope.source_prefixes or ():
                if left == right or left.startswith(right + "/"):
                    combined.append(left)
                elif right.startswith(left + "/"):
                    combined.append(right)
        return replace(
            scope,
            source_prefixes=tuple(dict.fromkeys(combined)),
            security_policy_digest=self.digest,
        )


#: Names the source policy file; set, it scopes every served request.
SOURCE_POLICY_ENV = "RECALL_SOURCE_POLICY_FILE"


def source_policy_configured(env: Mapping[str, str] | None = None) -> bool:
    """Whether a source policy is configured, without reading or validating its file."""
    values = os.environ if env is None else env
    return bool(values.get(SOURCE_POLICY_ENV, "").strip())


def load_source_policy(env: dict[str, str] | None = None) -> SourceSecurityPolicy | None:
    """Load the optional JSON policy without importing or constructing any heavy dependency."""

    values = os.environ if env is None else env
    path = values.get(SOURCE_POLICY_ENV, "").strip()
    if not path:
        return None
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("source policy must be a JSON object")
    unknown = sorted(set(payload) - _POLICY_KEYS)
    if unknown:
        raise ValueError(f"source policy has unknown keys: {', '.join(unknown)}")
    raw_rules = payload.get("rules")
    if not isinstance(raw_rules, list):
        raise ValueError("source policy rules must be a JSON array")
    rules: list[SourceRule] = []
    for index, raw in enumerate(raw_rules):
        if not isinstance(raw, dict):
            raise ValueError(f"source policy rule {index} must be an object")
        unknown = sorted(set(raw) - _RULE_KEYS)
        if unknown:
            raise ValueError(f"source policy rule {index} has unknown keys: {', '.join(unknown)}")
        prefix = raw.get("prefix")
        classification = raw.get("classification", "internal")
        # Required, with no default: an omitted `principals` read as empty would admit every
        # principal, so a rule must spell out all three lists.
        missing = [key for key in ("principals", "purposes", "redactions") if key not in raw]
        if missing:
            raise ValueError(f"source policy rule {index} is missing required keys: {', '.join(missing)}")
        principals = raw["principals"]
        purposes = raw["purposes"]
        redactions = raw["redactions"]
        if not isinstance(prefix, str):
            raise ValueError(f"source policy rule {index} prefix must be a string")
        if classification not in _CLEARANCE_ORDER:
            raise ValueError(f"source policy rule {index} classification is invalid")
        for name, value in (("principals", principals), ("purposes", purposes), ("redactions", redactions)):
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise ValueError(f"source policy rule {index} {name} must be an array of strings")
        unknown = sorted(set(redactions) - set(_REDACTIONS))
        if unknown:
            raise ValueError(f"source policy rule {index} has unknown redactions: {', '.join(unknown)}")
        rules.append(
            SourceRule(
                prefix=prefix,
                classification=classification,
                principals=frozenset(principals),
                purposes=frozenset(purposes),
                redactions=tuple(redactions),
                allow_egress=_strict_bool(raw.get("allow_egress", False), field_name="allow_egress"),
            )
        )
    return SourceSecurityPolicy(
        tuple(rules),
        default_deny=_strict_bool(payload.get("default_deny", True), field_name="default_deny"),
    )


def may_leave_host(policy: SourceSecurityPolicy | None, context: AccessContext | None) -> bool:
    """Whether text this caller retrieved may be sent to a hosted model.

    With no source policy, the operator's switch for the hosted feature is the permission.
    """
    return policy is None or (context is not None and context.egress_allowed)


def access_context_from_environment(
    tenant: str, env: dict[str, str] | None = None, *, purpose: str = "retrieval"
) -> AccessContext:
    """Build the non-MCP operator context used by manifest and local CLI builds."""

    values = os.environ if env is None else env
    clearance = values.get("RECALL_CLEARANCE", "internal").strip().lower()
    if clearance not in _CLEARANCE_ORDER:
        raise ValueError(
            f"RECALL_CLEARANCE must be one of {', '.join(_CLASSIFICATIONS)}"
        )
    egress_allowed = _strict_bool(
        values.get("RECALL_EGRESS_ALLOWED", "0"), field_name="RECALL_EGRESS_ALLOWED"
    )
    return AccessContext(
        principal=values.get("RECALL_PRINCIPAL", "cli").strip() or "cli",
        tenant=tenant,
        purpose=purpose,
        clearance=clearance,
        egress_allowed=egress_allowed,
    )


__all__ = [
    "AccessContext",
    "Classification",
    "PolicyDecision",
    "SourceRule",
    "SOURCE_POLICY_ENV",
    "SourceSecurityPolicy",
    "access_context_from_environment",
    "contains_credential",
    "contains_token",
    "credential_value",
    "load_source_policy",
    "may_leave_host",
    "personal_spans",
    "refuse_foreign_context",
    "source_policy_configured",
    "splice_spans",
]
