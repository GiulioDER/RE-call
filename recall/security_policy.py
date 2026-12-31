"""Source authorization, classification, redaction, and audit context."""

from __future__ import annotations

import hashlib
import json
import os
import re
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, get_args, runtime_checkable

from recall._env import strict_bool
from recall.source_scope import Scope, _normalize_path
from recall_rules import secrets_in, token_spans

if TYPE_CHECKING:
    from recall.rerank_base import Reranker
    from recall.types import Chunk

Classification = Literal["public", "internal", "confidential", "restricted"]
_Provider = TypeVar("_Provider")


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
    #: The order does not change the stored text. `digest` holds it: a stored chunk is readable only
    #: under the `digest` it was written with. `content_digest` holds it too, for rebuilds only.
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
#: `/etc/passwd:` and `/usr/bin/passwd:` name the file and the command, not a credential.
_ACCOUNT_FILE_WORD = r"(?<!/etc/|/bin/)passwd"
#: The words that make a `key` a credential.
_KEY_WORD = r"(?:api|private|access|account)"
#: Marks that end Markdown or HTML emphasis or code around a label: `**Password:** x`,
#: `` `api_key`: x ``, `<b>Token</b>: x`.
_CLOSING_MARK = r"(?:[*_~`]{1,6}|</(?:b|strong|i|em|code|u)>)"
#: What stands between a name and its value: the separator, and the mark that closes a bold label.
_VALUE_LEAD = r"[\"']?\s*(?::?=|:)(?:" + _CLOSING_MARK + r"(?=\s))?\s*"
#: The quotes a guard below knows around a value: plain, or escaped in a JSON or source string.
_VALUE_QUOTES = tuple(escape + quote for escape in ("", r"\\", r"\\\\") for quote in "\"'`")
_QUOTE = r"(?:" + r"|".join(_VALUE_QUOTES) + r")"
#: A backslash that belongs to a path, not to an escaped quote.
_PATH_BACKSLASH = r"\\(?!\\?[\"'`])"


def _in_quotes(value: str) -> str:
    """The pattern `value` closed by the quote that opened it, escaped the same way."""
    return r"(?:" + r"|".join(quote + value + quote for quote in _VALUE_QUOTES) + r")"


#: Where a whole value ends.
_VALUE_END = r"(?:[\s,;]|\Z)"
#: A variable or command that names a directory, alone or before a slash.
_DIRECTORY_NAME = r"(?:`pwd`|%cd%|\$\w{0,40}(?:dir|cwd|pwd|path|root|home))"
#: What a path may start with before a backslash: also a drive or a server.
_DIRECTORY_ROOT = r"(?:~|\.{1,2}|[a-z]:|\\{2,4}[\w.-]{1,64}|" + _DIRECTORY_NAME + r")"
#: A directory only when it is the whole value, since a password may start like it.
_WHOLE_DIRECTORY = (
    r"(?:~|\.{1,2}|" + _DIRECTORY_NAME + r"|[\w.]{0,40}(?:cwd|getwd)\(\)(?:\.\w{1,20}\(\)){0,3})"
)
#: What stands after `PWD:` when it is no password: the start of a path or a variable, also after an
#: opening HTML tag; a path between bold marks (`**/a/path**`); a root
#: whose backslash stands before a plain closing quote (`"C:\"`, or `"C:\\"` in JSON); a whole
#: directory, closed by the quote that opened it; or an error message of the `pwd` command.
_DIRECTORY_VALUE = (
    r"(?:(?:<(?:b|strong|i|em|code|u)>)?"
    + _QUOTE + r"?(?:\$(?:[({]|(?-i:[A-Z]))|" + _DIRECTORY_ROOT + _PATH_BACKSLASH +
    r"|(?:~|\.{1,2}|[a-z]:|" + _DIRECTORY_NAME + r")?/)"
    r"|[\"'`]?" + _DIRECTORY_ROOT + r"\\{1,2}[\"'`](?!\w)"
    r"|" + _in_quotes(_WHOLE_DIRECTORY) + r"[\"'`)\]}]{0,3}" + _VALUE_END +
    r"|" + _WHOLE_DIRECTORY + _QUOTE + r"{0,2}[)\]}]{0,3}" + _VALUE_END +
    r"|\*\*(?:~|\.{1,2}|[a-z]:|" + _DIRECTORY_NAME + r")?/[^\s*]{0,200}\*\*" + _VALUE_END +
    r"|(?:too many arguments|command not found|write error|error retrieving current directory"
    r"|ignoring non-option arguments)(?!\w))"
)
#: The services whose `pass` is a password. `pass` alone counts passed tests or names a step
#: (`first_pass`). `.pgpass:` names a file, `sshpass:` a command, and nginx's `proxy_pass` takes a URL.
_PASS_SERVICES = (
    "db", "database", "sql", "mysql", "mssql", r"(?<!\.)pg", "postgres", "mongo", "redis", "smtp", "imap",
    "mail", "email", "ftp", "sftp", r"ssh(?!(?-i:pass))", "ldap",
    r"proxy(?!_?pass" + _VALUE_LEAD + _QUOTE + r"?https?://)", "admin", "root", "user",
)
#: HTML's `accesskey="s"` names a key of the keyboard: one character, or none, closed by the quote that
#: opened it, or one letter or digit without quotes. Between escaped quotes it is no quote and no backslash.
_KEYBOARD_KEY = (
    r"accesskey" + _VALUE_LEAD + r"(?:\"[^\s\"]?\"|'[^\s']?'|`[^\s`]?`|"
    + _in_quotes(r"[^\s\\\"'`]?") + r"|\w" + _QUOTE + r"?)"
    r"(?:/?>|[)\]}]{0,3}" + _VALUE_END + r")"
)
#: The words that make a name a credential, each under a part that every spelling of it holds. A text,
#: or a run of word characters, without one of these parts is skipped before the names are tried.
#: `PWD` is also the working directory, so a directory after it is no password.
_CREDENTIAL_WORDS = {
    "key": r"(?!" + _KEYBOARD_KEY + r")" + _KEY_WORD + r"[_ -]?key",
    "token": r"token",
    "secret": r"secret",
    "pass": r"passwords?|passphrase|" + _ACCOUNT_FILE_WORD + r"|(?:" + r"|".join(_PASS_SERVICES) + r")_?pass",
    "pwd": r"pwd(?!" + _VALUE_LEAD + _DIRECTORY_VALUE + r")",
}
_CREDENTIAL_WORD = r"(?:" + r"|".join(_CREDENTIAL_WORDS.values()) + r")"
#: A credential name: the word with an optional prefix (`OPENAI_API_KEY`, `DB_PASSWORD`: `_` is a
#: word character, so a bare `\b` never matched inside one) and an optional suffix from a closed
#: list that must END in key, token, secret or value (`AWS_SECRET_ACCESS_KEY`), or `_id`
#: straight after secret (`CLIENT_SECRET_ID`), or base after secret key (`secret_key_base`,
#: `secretKeyBase`). A number may follow (`DB_PASSWORD_2`), but `token1` and `token_2` are words of
#: a text, so a numbered token needs a prefix (`GH_TOKEN_2`), and a number of four digits after
#: `token` is mostly a length (`max_token2048`). So a setting such as `token_count: 5`, `token_id: 12` or
#: `password_auth: enabled` stays readable. Bounded, so the check below, which runs at every character
#: of a value, stays linear.
_CREDENTIAL_SUFFIX = (
    r"(?:(?:[_ -]?(?:access|private|signing|client|session|refresh|auth)){0,4}"
    r"[_ -]?(?:key|token|secret|value)|(?<=secret)_id)?(?:(?<=secret_key)_base|(?<=secretkey)base)?"
    r"(?:(?<!token)_?[0-9]{1,4}|(?:(?<=[a-z0-9]token)|(?<=[a-z0-9]_token))_?[0-9]{1,3})?"
)
#: A prefix written without `_`. In any case: letters and digits before password, secret,
#: passphrase or a key (`PGPASSWORD`, `openaiApiKey`), and access, auth, refresh or session before
#: token (`authtoken`). By its capital: `Token` (`csrfToken`, `APIToken`), and `Pwd` or `Passwd` after
#: a small letter or a digit (`dbPwd`), since `OLDPWD` is a directory and `htpasswd` a file.
_GLUED_PREFIX = (
    r"(?:[a-z0-9]{1,48}(?=password|secret|passphrase|" + _KEY_WORD + r"key"
    r"|(?-i:Token|(?<=[a-z0-9])(?:Pwd|Passwd)))"
    r"|(?:access|auth|refresh|session)(?=token))?"
)
_CREDENTIAL_NAME = (
    r"_{0,2}(?:[a-z0-9]{1,48}_{1,2}){0,12}" + _GLUED_PREFIX + _CREDENTIAL_WORD + _CREDENTIAL_SUFFIX
)
#: Where a match STARTS the words joined by `_` are unbounded. A match starts at a word start or after
#: at most two leading underscores, so each run is tried at most three times and that scan is linear.
#: A prefix written without `_` is capped at 48 characters, and the stop check above is bounded.
#: The lookahead tries a word only when the word of a credential stands in it, which most do not.
_CREDENTIAL_NAME_START = (
    r"(?=\w*(?:" + r"|".join(_CREDENTIAL_WORDS) + r"|" + _KEY_WORD + r"[ -]key))"
    r"(?:[a-z0-9]+_{1,2})*" + _GLUED_PREFIX + _CREDENTIAL_WORD + _CREDENTIAL_SUFFIX
)
#: The names this rule read before version 5. A wider name can split a value in another place, so
#: the narrower reading stays beside the wider one and nothing it hides is shown.
_EARLIER_WORD = r"(?:api[_ -]?key|token|secret|(?:pg)?password|" + _ACCOUNT_FILE_WORD + r")"
_EARLIER_SUFFIX = (
    r"(?:(?:_(?:access|private|signing|client|session|refresh|auth)){0,4}_(?:key|token|secret|value)"
    r"|(?<=secret)_id)?"
)
_EARLIER_NAME = r"(?:[a-z0-9]{1,48}_){0,12}" + _EARLIER_WORD + _EARLIER_SUFFIX
_EARLIER_NAME_START = (
    r"(?=\w*(?:key|token|secret|passw|api[ -]key))(?:[a-z0-9]+_)*" + _EARLIER_WORD + _EARLIER_SUFFIX
)
_QUOTED_TEXT = r"(?:\"[^\"\n]*\"|'[^'\n]*')"
#: A quoted text that is itself the next label (`'token': ''&"api_key": "x"`) is no part of a value.
_QUOTED = r"(?![\"']" + _CREDENTIAL_NAME + r"[\"']\s*[:=])" + _QUOTED_TEXT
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


#: A credential name where a word starts, after one or two leading underscores too.
_NAME_AT_WORD = r"(?:\b|(?<=\b_)|(?<=\b__))" + _CREDENTIAL_NAME_START


def _secret_pattern(name: str, start: str, quoted: str) -> str:
    """The pattern of a credential assignment, or of a bare bearer value.

    `start` is a credential name where a match begins, `name` the bounded one a value stops at, and
    `quoted` a quoted segment of a value.
    """
    # Where a value must stop: at the start of another credential assignment glued to it
    # (`password=abc&token=xyz`, `password':a}token =x`), so that one is matched on its own and
    # its value is redacted too, instead of being swallowed as part of the first value.
    # `(?<!\w)` mirrors the `\b` a credential name starts at, so a value stops only where a
    # match of its own can begin.
    value_char = r"(?:(?!(?<!\w)" + name + r"[\"']?\s*[:=])[^\s,;])"
    # A value that is itself an empty assignment (`token=secret=`), on the label's own line so that
    # nested empty YAML keys stay. Only the last link of a chain is empty: one followed by a value,
    # on the next line included, is matched on its own together with that value.
    empty_assignment = (
        r"[ \t]*+" + name + r"[\"']?[ \t]*+[:=](?!\s*+[^\s,;]|" + _LEADING_DELIMITER + r")"
    )
    return (
        r"(?i)(?:" + start + r"(?P<label_quote>[\"'])?\s*[:=](?:" + empty_assignment
        + r"|(?:" + _LEADING_DELIMITER + r"|\s*)"
        # A value that STARTS with a quote is a run of closed quoted segments and ordinary
        # characters (`TOKEN="abc"'def'` is abcdef to a shell). Any other value is the old unquoted
        # run: a quote after it is the closing quote of the string it sits in
        # (`"content": "set TOKEN=abc",`), and pairing that with the next field's quote would erase
        # the fields that follow.
        + r"(?:(?P<quoted>" + quoted + r"(?:" + quoted + r"|(?![\"'])" + value_char + r")*" + value_char + r"*)"
        + r"|" + value_char + r"+))"
        # A bare bearer value is redacted only when it is token shaped: 16 or more token characters,
        # at least one a digit. "The bearer of bad news" is prose, and a redaction cannot be undone
        # in the stored text. Accepted: a 16+ character hyphenated phrase with a digit after
        # "bearer" ("bearer 2024-annual-report-x") is redacted too. Narrowing that away also missed
        # real keys (`sk-proj-...`, `sk-ant-...`) and a few percent of random tokens.
        + r"|\bbearer\s+(?=[a-z0-9._~+/=-]*[0-9])"
        + r"[a-z0-9._~+/=-]{16,})"
    )


_SECRET_PATTERN = _secret_pattern(_CREDENTIAL_NAME, _NAME_AT_WORD, _QUOTED)
_SECRET_ASSIGNMENT = re.compile(_SECRET_PATTERN)
_EARLIER_ASSIGNMENT = re.compile(
    _secret_pattern(_EARLIER_NAME, r"\b" + _EARLIER_NAME_START, _QUOTED_TEXT)
)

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
    line_end = -1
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
        if start > line_end:
            line_end = text.find("\n", start)
            if line_end < 0:
                line_end = len(text)
        span = _auth_credential_end(text, start, line_end)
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


def _marked_label(start: str) -> re.Pattern[str]:
    """The pattern of a label, named by `start` or an authorization header, with the marks around it."""
    return re.compile(
        r"(?i)\b(?P<lead>_*+)(?:" + start + r"|authorization)(?P<inner>"
        + _CLOSING_MARK + r")?[\"']?[ \t]*[:=](?P<outer>" + _CLOSING_MARK + r")?"
    )


_MARKED_LABEL = _marked_label(_CREDENTIAL_NAME_START)
_EARLIER_MARKED_LABEL = _marked_label(_EARLIER_NAME_START)
#: How far back on its line a label's opening mark may stand.
_OPENING_MARK_REACH = 200
#: `` `token=` parameter `` is prose about a name, and a paragraph under a label is mostly prose, so
#: after a code mark that closes past the separator, or a blank line, only a quoted or token shaped
#: word is a value. In a paragraph a code fence line is no value unless its tildes close on it, and
#: backticks quote one word only.
_CERTAIN_WORD = r"(?=[^\s,;]{0,40}[0-9=])[^\s,;]{8}|[^\s,;]{24}"
_CERTAIN_VALUE = re.compile(r"[ \t]*(?:[\"'`]|" + _CERTAIN_WORD + r")")
_PARAGRAPH_VALUE = re.compile(
    r"(?!(?:`{3,}+[^`\r\n]*+|~{3,}+(?![^\r\n]*~{3})[^\r\n]*+)(?:\r?\n|\Z))"
    r"(?:[\"']|`++[^\s`]++`|`*+(?:" + _CERTAIN_WORD + r"))"
)
_LABEL_PARAGRAPH_BREAK = re.compile(r"[ \t]*+\r?\n[ \t]*+\r?\n\s*+")


def _without_label_marks(text: str, labels: re.Pattern[str]) -> str:
    """`text` with the marks around each label of `labels` blanked, every offset unchanged.

    A mark counts only when its opening form stands earlier on the line, within
    `_OPENING_MARK_REACH`, so a masked `password=***` keeps its value.
    """

    def blank(label: re.Match[str]) -> str:
        name = label.end("lead")
        before = text[max(0, name - _OPENING_MARK_REACH) : name].rpartition("\n")[2].lower()
        marked = label.group()
        plain = marked
        for group in ("inner", "outer"):
            mark = label.group(group)
            if mark is None or (f"<{mark[2:-1].lower()}" if mark[0] == "<" else mark[::-1]) not in before:
                continue
            if group == "outer" and "`" in mark and not _CERTAIN_VALUE.match(text, label.end()):
                continue
            start = label.start(group) - label.start()
            plain = plain[:start] + " " * len(mark) + plain[start + len(mark) :]
        if plain == marked:
            return plain
        if label["outer"] is None or plain.endswith(" "):
            gap = _LABEL_PARAGRAPH_BREAK.match(text, label.end())
            if gap and not _PARAGRAPH_VALUE.match(text, gap.end()):
                return marked
        lead = len(label["lead"])
        return " " * lead + plain[lead:]

    return labels.sub(blank, text)


#: The blanks before a value, ideographic ones too, and the start of an indented next line.
_VALUE_GAP = r"[^\S\r\n]*(?:\r?\n[^\S\r\n]+)?"
#: What may follow a sign that stands at the end of its line: an indented or a quoted value. Anything
#: else is the next setting, as after an empty `TOKEN ?=`, and so is an indented `name =`.
_VALUE_FOLLOWS = (
    r"(?=[^\S\r\n]*(?:\S|\r?\n(?:[^\S\r\n]+(?![\w.-]{1,64}[ \t]*[:?+]?=(?!=))\S|[\"'])))"
)
#: Full-width punctuation that ends a clause, and the full-width signs, where the next search starts.
_WIDE_STOP = r"\u3001\u3002\uff0c\uff1b\uff09\u300d"
_WIDE_SIGN = r"\uff1a\uff1d"
#: The start of a sentence in Chinese, Japanese or Korean, or of a remark in full-width brackets. A
#: clause that holds a token shaped word of ASCII characters is a value.
_CJK_PROSE = (
    _VALUE_GAP + r"[\u3008-\u3011\uff08\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]"
    r"(?![^\s" + _WIDE_SIGN + _WIDE_STOP + r"]*?(?=[!-~]{0,64}[0-9])[!-~]{8})"
)
#: How far before a separator the credential word of a name ends at most: no name goes on longer.
_NAME_REACH = 96
#: A sign other than `:` or `=` between a credential name and its value. An arrow or a comparison is
#: also prose and code about a name, so its value must be quoted or token shaped. A number of up to
#: three digits after `+=` is an increment and no value, and `token => token.trim()` is a function. A
#: full-width sign stands in text without blanks, so full-width punctuation ends its unquoted value.
_OTHER_SEPARATOR = re.compile(
    r"(?i)" + _NAME_AT_WORD + r"(?:[\"']|(?P<tick>`))?[ \t]*(?P<sign>"
    r"(?:[:?]=|\+=(?![ \t]*[0-9]{1,3}(?![\w.]))|(?P<wide>[\uff1a\uff1d])(?!" + _CJK_PROSE + r"))"
    + _VALUE_FOLLOWS
    + r"|(?:=>(?![ \t]*\w+\.\w+(?:\(|[ \t]+[=!<>]))|={2,3}|->|<-|\u2192)(?=" + _CERTAIN_VALUE.pattern + r"))"
    r"(?(wide)(?:(?=" + _VALUE_GAP + r"[^\s" + _WIDE_SIGN + _WIDE_STOP
    + r"]+(?P<stop>[" + _WIDE_STOP + r"])))?)"
)
#: Every sign `_OTHER_SEPARATOR` reads, with the blanks before it.
_OTHER_SIGN = re.compile(r"(?<![ \t])[ \t]*(?:[:?+=]=|=>|->|<-|[\u2192\uff1a\uff1d])")

#: A word after a flag that holds a digit or a symbol, or a long word. A plain word is as
#: often the next word of a sentence, so it is no value. A `?` or `:` that ends the word is punctuation.
_FLAG_WORD = r"(?!\\?[\"'])(?:(?=[^\s,;]*?(?:[0-9=!@#$%^&+]|[?:][^\s,;]))|[^\s,;]{24})"
#: An opening quote. A quote that closes a string which ends in a flag (`"run --token "`) opens none: a
#: delimiter or an operator follows it, and one stands before the next quote (`"--token " + x + " -u "`).
_JOINT = r"[\s,.+&|%<>]"
_FLAG_QUOTE = r"\\?[\"'](?=[^\s,;:)\]}.+&|%<>\\\"'])|" + r"|".join(
    rf"{quote}(?!{_JOINT}(?:[^{quote}\r\n]*{_JOINT})?{quote})[^{quote}\r\n]+{quote}(?=[\s,;)\]}}]|\Z)"
    for quote in "\"'"
)
#: A value between escaped quotes, in a command that stands inside a string.
_ESCAPED_VALUE = (
    r"(?P<open>\\)(?P<escaped>[\"'])(?=[^\s\\])(?:(?!\\?(?P=escaped))[^\r\n])*(?P<close>\\)(?P=escaped)"
)
#: A placeholder, a template or a variable: it names a value and is none.
_REFERENCE = (
    r"(?:<[^>\r\n]{0,80}>|%\w{1,64}%|%~?[0-9*]|\{\{[^}\r\n]{0,80}\}\}"
    r"|\$\$?(?:[a-z_]\w{0,63}|[0-9]{1,2}|[@*#?!]|\([^)\r\n]{0,80}\)|\{[^}\r\n]{0,80}\}))"
)
#: What stands after a flag and is no value: the next flag, a sign, an operator, a redirection, a
#: reference, or text that starts with a named variable. Single quotes make a `$` part of the value.
_NO_FLAG_VALUE = (
    r"[-=\u2192\[{(<|&>)\]]|[?+]=|[0-9][<>]|(?:[#!@$%^+]|!=)(?:\s|\Z)"
    r"|(?:\\?\")?\$\$?[a-z_{(]|\\\$(?-i:[A-Z_][A-Z0-9_]{1,63})(?![^\s\\\"'])"
    r"|(?!\\?'\$)(?:\\?(?P<around>[\"']))?" + _REFERENCE + r"(?(around)\\?(?P=around)|(?![^\s,;\\\"'`)]))"
)
#: The words of a flag that turns a credential off or asks for one, before `-`, `_` or a capital.
_FLAG_OFF = (
    r"(?:(?:[\w-]{0,64}[-_])?(?:no|without|disabled?)|skip|ask|prompt|show)(?:[-_]|(?-i:(?=[A-Z])))"
)
#: A flag of a limit, such as `--max-token`, and its count.
_FLAG_COUNT = (
    r"(?:[\w-]{0,64}[-_])?(?:max|min)(?:[-_]|(?-i:(?=[A-Z])))[\w-]{0,64}"
    r"(?:[ \t]+|[\"'][ \t]*,\s*[\"'])[0-9]{1,8}(?![\w=!@#$%^&+-]|\.\w)"
)
#: `--secret id=...` names a Docker mount.
_FLAG_MOUNT = (
    r"secret(?:[ \t]+|[\"'][ \t]*,\s*)(?:\\?[\"'])?(?:id|type|src|source|target|env|uid|gid|mode)="
)
#: A command flag and the blank, or the comma of an argument list, before its value, which may stand
#: on the next line of the command.
_FLAG = re.compile(
    r"(?i)-(?<![\w-]-)-?(?!" + _FLAG_OFF + r"|" + _FLAG_COUNT + r"|" + _FLAG_MOUNT + r")"
    r"(?:[a-z0-9]{1,32}-){0,6}" + _CREDENTIAL_NAME_START
    + r"(?:[\"'][ \t]*(?=,\s*(?P<quote>[\"'])(?!-|(?P=quote))"
    r"(?!" + _REFERENCE + r"(?P=quote))"
    r"(?!(?:(?!(?P=quote))[^\r\n]){1,80}(?P=quote)\s*:))(?P<comma>,)"
    r"|(?P<blank>(?=(?:\\\r?\n)*[ \t])(?:[ \t]|\\\r?\n)++)(?!" + _NO_FLAG_VALUE + r")"
    r"(?:" + _ESCAPED_VALUE + r"|" + _FLAG_QUOTE + r"|" + _FLAG_WORD + r"))"
)


def _follows_a_credential_word(text: str, at: int) -> bool:
    """Whether a credential word stands shortly before `at`, a cheap test before a search for a name."""
    before = text[max(0, at - _NAME_REACH) : at].casefold()
    return any(word in before for word in _CREDENTIAL_WORDS)


#: How `_rewritten` writes each named part of a match: the separator as `=`, and as a blank what the
#: assignment pattern would misread: a code mark that closes the name, the backslash of an escaped quote
#: and the full-width punctuation after a value.
_PLAIN_FORM = {"sign": "=", "comma": "=", "blank": "=", "tick": " ", "stop": " ", "open": " ", "close": " "}


def _rewritten(text: str, matches: Iterable[re.Match[str]]) -> str:
    """`text` with the named parts of `matches` in the form of `_PLAIN_FORM`, offsets unchanged."""
    pieces, position = [], 0
    for match in matches:
        spans = sorted((match.span(name), name) for name in match.re.groupindex if name in _PLAIN_FORM)
        for (start, end), name in spans:
            if start >= 0:
                pieces += [text[position:start], _PLAIN_FORM[name].rjust(end - start)]
                position = end
    return "".join([*pieces, text[position:]])


def _is_argument(flag: re.Match[str]) -> bool:
    """Whether a flag before a comma and a quoted text is an argument, and that text its value.

    `"use --token", "then"` holds no argument, and `"--api-key", "api_key"` declares an option.
    """
    text, quote = flag.string, flag["quote"]
    name = flag.group().rstrip("\"', \t").lstrip("-").replace("-", "_")
    return text[flag.start() - 1 : flag.start()] in ('"', "'") and not text.startswith(
        name + quote, flag.end("quote")
    )


def _with_plain_separators(text: str) -> str:
    """`text` with what separates a credential name from its value written `=`, offsets unchanged."""
    if any(_follows_a_credential_word(text, sign.start()) for sign in _OTHER_SIGN.finditer(text)):
        text = _rewritten(text, _OTHER_SEPARATOR.finditer(text))
    return _rewritten(text, (flag for flag in _FLAG.finditer(text) if flag["comma"] is None or _is_argument(flag)))


#: The mark of a YAML block, after a tag or an anchor too, up to the end of its line or to a comment.
_BLOCK_MARK = re.compile(
    r":[ \t]*(?:[!&][^\s:]*+[ \t]+){0,2}[|>](?P<header>[0-9+-]{0,2})(?:[ \t]*\r?\n|[ \t]+#)"
)
_BLOCK_NAME = re.compile(r"(?i)" + _NAME_AT_WORD + r"[\"']?[ \t]*\Z")
#: What may stand on the line before the name of a YAML block. The indent: the sign of a diff or one
#: blank, where a sign and one blank are a list item; the marks of a quoted or commented passage; and
#: the marks of list items. Then the start of the key, with at most one word before the name, since
#: more is a sentence (`Set the token: |`).
_BLOCK_LEAD = re.compile(
    r"(?P<indent>(?P<sign>[+-](?! (?:\S|\Z))|[ \t])?(?P<passage>(?:[ \t]*[>#])*)[ \t]*(?:(?:[-+*]|[0-9]{1,3}[.)])[ \t]+)*)"
    r"(?:[*`]{1,3}|<\w{1,6}>)?[\"']?(?:[\w.-]+[ \t]+)?[\w./-]*"
)
_NEXT_LINE = re.compile(r"(?P<line>[^\r\n]*)(?:\r?\n|\Z)")


def _block_end(text: str, start: int, lead: re.Match[str], depth: int, least: int) -> int:
    """Where the YAML block ends whose first line starts at `start`, or 0 when it is empty.

    Its lines are indented deeper than its key, which stands at `depth`, and by `least`, or no less than
    its first line. In a diff the first character of each line is a sign and counts as a blank. In a
    quoted or commented passage each line starts with the same marks as the line of the key.
    """
    passage = lead["passage"] and (lead["sign"] or "").replace("+", " ").replace("-", " ") + lead["passage"]
    end = 0
    while start < len(text):
        match = _NEXT_LINE.match(text, start)
        assert match is not None  # it matches at every position
        line = match["line"]
        if lead["sign"] and line[:1] in ("+", "-"):
            line = " " + line[1:]
        if not line.startswith(passage):
            break
        value = line[len(passage) :]
        if value.strip():
            indent = len(line) - len(value.lstrip(" \t"))
            if indent <= depth or indent < least:
                break
            least = least or indent
            end = match.end("line")
        start = match.end()
    return end


def _block_spans(text: str, reading: str) -> Iterator[tuple[int, int]]:
    """Each credential whose value is a YAML block, from its name to the last line of the block.

    `reading` is `text`, or `text` with the marks around its labels blanked; the indents are those of `text`.
    """
    position = 0
    for mark in _BLOCK_MARK.finditer(reading):
        if mark.start() < position:
            continue
        position = text.find("\n", mark.start()) + 1
        if not position:
            return
        start = text.rfind("\n", 0, mark.start()) + 1
        name = _BLOCK_NAME.search(reading, start, mark.start())
        lead = name and _BLOCK_LEAD.fullmatch(text, start, name.start())
        if name and lead:
            depth = len(lead["indent"])
            digit = any(char.isdigit() for char in mark["header"])
            end = _block_end(text, position, lead, depth, depth + 1 if digit else 0)
            if end:
                yield name.start(), end
                position = end


#: Each credential name, and each header the rule reads, holds one of these. Text with none skips the
#: patterns that try every word of it. `author` stands for the header `authorization`: the patterns also
#: match the Turkish forms of its `i`, which case folding keeps apart.
_NAME_WORDS = (*_CREDENTIAL_WORDS, "bearer", "author")


def _assignment_spans(text: str) -> Iterator[tuple[int, int]]:
    """Each credential assignment, and each one that starts inside a quoted part of another's value.

    `"db password": "x"` after `passwords:` is a value that holds a label of its own. An inner label
    counts only when a quote closes it before its separator, so `"Enter your token:", "user"` holds
    none; the search goes on inside its quoted value, where a later label may be closed. After a label
    that counts, it goes on at the end of its value. Neither `position` nor `inner` goes back, and
    each step starts past the label before it.
    """
    position = 0
    inner: re.Match[str] | None = None
    for outer in _SECRET_ASSIGNMENT.finditer(text):
        yield outer.span()
        if outer["quoted"] is None:
            continue
        position = max(position, outer.start("quoted"))
        while position < outer.end():
            if inner is None or inner.start() < position:
                inner = _SECRET_ASSIGNMENT.search(text, position)
            if inner is None or inner.start() >= outer.end():
                break
            if inner["label_quote"] is not None:
                yield inner.span()
            elif inner["quoted"] is not None:
                position = inner.start("quoted")
                continue
            position = inner.end()


def _secret_spans(text: str) -> Iterator[tuple[int, int]]:
    yield from _userinfo_spans(text)
    yield from token_spans(text)
    folded = text.casefold()
    if not any(word in folded for word in _NAME_WORDS):
        return
    unmarked = _without_label_marks(text, _MARKED_LABEL)
    # `unmarked` stays beside its rewritten form, so no rewritten sign can show what it hides.
    readings = {text, unmarked, _with_plain_separators(unmarked)}
    earlier_readings = {text, _without_label_marks(text, _EARLIER_MARKED_LABEL)}
    for reading in {text, unmarked}:
        yield from _block_spans(text, reading)
    for reading in readings:
        yield from _assignment_spans(reading)
    for reading in earlier_readings:
        yield from (match.span() for match in _EARLIER_ASSIGNMENT.finditer(reading))
    for reading in readings | earlier_readings:
        yield from _authorization_spans(reading)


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
    """Phones found between dates: a date splits a digit run, so it and its time survive."""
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
#: Also 4, which no release held before: the rules of a policy hide the same text in every order.
#: 5: the secret rule reads camelCase, numbered and further credential names, and ends a value at a
#: quoted credential label.
#: 6: the secret rule reads bare tokens and private keys.
#: 7: the secret rule reads separators other than `:` and `=`, and command flags.
_REDACTION_RULES_VERSION = 7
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


#: A span of the original text and the rule that hides it.
_Hidden = tuple[int, int, str]
#: The rule that names a span two rules share, strongest first.
_MARKER_ORDER = ("secret", "email", "phone")


def _joined(spans: Iterable[_Hidden], name_of: Callable[[str, str], str]) -> tuple[_Hidden, ...]:
    """`spans`, in start order, with those that overlap made one, named by `name_of` of both names.

    Spans that only touch become one when the same rule found both.
    """
    joined: list[_Hidden] = []
    for start, end, name in spans:
        if start >= end:
            continue
        if joined and (start < joined[-1][1] or (start == joined[-1][1] and name == joined[-1][2])):
            first, last, kept = joined[-1]
            joined[-1] = (first, max(last, end), name_of(kept, name))
        else:
            joined.append((start, end, name))
    return tuple(joined)


def _marked_text(text: str, hidden: Iterable[_Hidden]) -> tuple[str, list[tuple[int, int, int, int]]]:
    """`text` with each hidden span as its rule's marker, and where each marker stands.

    A marker is `(start, end)` in the returned text, then `(start, end)` of what it hides in `text`.
    """
    pieces: list[str] = []
    markers: list[tuple[int, int, int, int]] = []
    done = length = 0
    for start, end, name in hidden:
        marker = f"[REDACTED:{name}]"
        pieces.extend((text[done:start], marker))
        length += start - done + len(marker)
        markers.append((length - len(marker), length, start, end))
        done = end
    return "".join(pieces) + text[done:], markers


def _hidden_in_every_order(text: str, names: Iterable[str]) -> Iterator[_Hidden]:
    """Every span of `text` that applying the named rules one after another hides, in any order.

    One rule can cut a value another rule needs whole, or leave a marker that makes another rule
    match more, so neither one order nor each rule on `text` alone finds everything. A name given
    twice is applied twice.
    """
    found: dict[tuple[str, str], tuple[_Hidden, ...]] = {}
    pending: list[tuple[tuple[_Hidden, ...], tuple[str, ...]]] = [((), tuple(sorted(names)))]
    seen = set(pending)
    while pending:
        hidden, left = pending.pop()
        view, markers = _marked_text(text, hidden)
        starts = [marker[0] for marker in markers]

        def original(position: int, side: int) -> int:
            """Where the character at `position` of `view` starts (0) or ends (1) in `text`."""
            index = bisect_right(starts, position) - 1
            if index < 0:
                return position + side
            _, marker_end, *covered = markers[index]
            return covered[side] if position < marker_end else position - marker_end + covered[1] + side

        for name in left:
            if (view, name) not in found:
                spans = sorted((start, end, name) for start, end in _REDACTIONS[name](view))
                found[view, name] = _joined(spans, lambda kept, _other: kept)
            new = [(original(start, 0), original(end - 1, 1), name) for start, end, _ in found[view, name]]
            yield from new
            # A stable sort: where a new span covers exactly one old marker, the new rule names it.
            both = sorted([*new, *hidden], key=lambda span: (span[0], -span[1]))
            rest = list(left)
            rest.remove(name)
            state = (_joined(both, lambda kept, _other: kept), tuple(rest))
            if state[1] and state not in seen:
                seen.add(state)
                pending.append(state)


def _redacted(text: str, *names: str) -> str:
    """`text` with every span the named rules hide replaced, the same whatever order they are named in."""
    hidden = _joined(
        sorted(_hidden_in_every_order(text, names)),
        lambda kept, other: min(kept, other, key=_MARKER_ORDER.index),
    )
    return _marked_text(text, hidden)[0]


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


def stored_subject(source: str, metadata: Mapping[str, object]) -> tuple[str, str | None]:
    """The name a stored row is authorized by, and the digest of the policy it was indexed under."""
    file, digest = metadata.get("file"), metadata.get("security_policy_digest")
    return file if isinstance(file, str) and file else source, digest if isinstance(digest, str) else None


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
                    # Authored order, though it no longer changes the text: a stored chunk is
                    # readable only under the digest it was written with.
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
        return self.allows_stored(*stored_subject(chunk.source, chunk.metadata), context)

    def allows_stored(self, name: str, digest: str | None, context: AccessContext) -> bool:
        """`allows_stored_chunk` for a row given as its `stored_subject`."""
        return digest == self.digest and self.decide(name, context).allowed

    def redact_with_decision(self, text: str, decision: PolicyDecision) -> tuple[str, PolicyDecision]:
        """Apply the decision's redactions, in no particular order; raise PermissionError when it denies."""
        if not decision.allowed:
            raise PermissionError(f"source {decision.source!r} denied: {decision.reason}")
        for name in decision.redactions:
            if name not in _REDACTIONS:
                raise ValueError(f"unknown redaction rule {name!r}")
        return _redacted(text, *decision.redactions), decision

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
        if not isinstance(classification, str) or classification not in _CLEARANCE_ORDER:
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


def caller_may_egress(
    env: Mapping[str, str], policy: SourceSecurityPolicy | None, context: AccessContext | None
) -> bool:
    """`may_leave_host`, and False when `env` configures a source policy the caller did not pass."""
    if policy is None and source_policy_configured(env):
        return False
    return may_leave_host(policy, context)


def caller_provider(
    provider: _Provider | None, policy: SourceSecurityPolicy | None, context: AccessContext | None
) -> _Provider | None:
    """The model that may read this caller's text: one on this host, or any if it may egress.

    A provider that does not declare `is_local` counts as hosted.
    """
    local = getattr(provider, "is_local", False) is True
    return provider if local or caller_may_egress(os.environ, policy, context) else None


@runtime_checkable
class DeclaresOnHost(Protocol):
    """A re-ranker that can send passages off the host, itself or through one it holds."""

    def on_host(self) -> Reranker | None:
        """The part that sends nothing off the host: `self` when no part sends any, None
        when there is no such part. Any other object counts as a hosted part withheld."""


def on_host_part(reranker: Reranker | None) -> Reranker | None:
    """What `reranker` declares as its on-host part; one that declares nothing counts as on host."""
    return reranker.on_host() if isinstance(reranker, DeclaresOnHost) else reranker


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
    "DeclaresOnHost",
    "PolicyDecision",
    "SourceRule",
    "SOURCE_POLICY_ENV",
    "SourceSecurityPolicy",
    "access_context_from_environment",
    "caller_may_egress",
    "contains_credential",
    "caller_provider",
    "contains_token",
    "credential_value",
    "load_source_policy",
    "may_leave_host",
    "on_host_part",
    "personal_spans",
    "refuse_foreign_context",
    "source_policy_configured",
    "splice_spans",
]
