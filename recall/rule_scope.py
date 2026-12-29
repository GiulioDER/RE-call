"""The `scope:` line of a memo: its author's own words on where the memo's rule applies.

`recall.frontmatter.parse_frontmatter` collects the line and reads it with `parse_rule_scope`;
`admit_rule_scope` is for the code that turns front matter into chunk metadata. The text is kept
word for word or refused whole with a reason, never shortened, since half a scope can say the
opposite of the whole one.

The line is written as `scope` and stored as `rule_scope`, which keeps it apart from the retrieval
scope of `recall.scope`. Imports the standard library only, because `recall.frontmatter` does.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Mapping

_log = logging.getLogger(__name__)

SCOPE_KEY = "scope"
RULE_SCOPE_KEY = "rule_scope"
RULE_SCOPE_MAX_CHARS = 500

NOT_ONE_LINE = "it must be written on one line"
DECLARED_TWICE = "it is declared more than once"
OPENS_WITH_AN_EXCEPTION = (
    "it opens with an exception, which reads as the place where the rule holds; say where it holds "
    'first, as in "Applies in every case except when ..."'
)
_CONTROL_CHARACTER = "it holds a control character or a line separator"

#: Control characters, lone surrogates, and the line and paragraph separators. Together they cover
#: every character PostgreSQL refuses to store.
_REFUSED_CATEGORIES = frozenset({"Cc", "Cs", "Zl", "Zp"})
_DOUBLE_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"')
_SINGLE_QUOTED = re.compile(r"'((?:[^']|'')*)'")
_ESCAPE = re.compile(r"\\(.)")
_BLOCK_HEADER = re.compile(r"[|>][-+0-9]*(?:\s+#.*)?")
_EXCEPTION_OPENING = re.compile(
    r"except\s+(?:when|where|if|for|in|on|at|during|that|while|under|with|from|by)\b|unless\b|"
    r"exception\s+(?:for|when)\b|exceptions?(?:\s+to\b|\s*:)",
    re.IGNORECASE,
)
#: The plain spellings YAML reads as no value.
_YAML_NULLS = frozenset({"null", "Null", "NULL", "~"})


def _holds_control_character(text: str) -> bool:
    return any(unicodedata.category(char) in _REFUSED_CATEGORIES for char in text)


def rule_scope_problem(text: str) -> str | None:
    """Why a decoded, trimmed scope text may not be served, or None when it may."""
    if not text:
        return "it is empty"
    if len(text) > RULE_SCOPE_MAX_CHARS:
        return f"it is longer than {RULE_SCOPE_MAX_CHARS} characters"
    if _holds_control_character(text):
        return _CONTROL_CHARACTER
    return None


def rule_scope_form_problem(text: str) -> str | None:
    """Why a valid scope text misleads its reader, or None. A new write is refused for it; a scope
    already in a file is served with a warning, because without it the bare rule is applied more.
    """
    return OPENS_WITH_AN_EXCEPTION if _EXCEPTION_OPENING.match(text) else None


def normalize_rule_scope(text: str) -> tuple[str, str | None]:
    """Return the trimmed scope and any refusal reason. Blank input represents an omitted scope."""
    if _holds_control_character(text):
        return "", _CONTROL_CHARACTER
    text = text.strip()
    return text, rule_scope_problem(text) if text else None


def parse_rule_scope(raw: str) -> str:
    """The text of the value written after `scope:`; raises `ValueError` with the reason."""
    value = raw.strip(" \t\r")
    # Checked before the text is trimmed: `str.strip` also removes U+0085 and U+2028.
    if _holds_control_character(value):
        raise ValueError(_CONTROL_CHARACTER)
    if _BLOCK_HEADER.fullmatch(value):
        raise ValueError(NOT_ONE_LINE)
    text = _decode(value).strip()
    problem = rule_scope_problem(text)
    if problem is not None:
        raise ValueError(problem)
    return text


def _decode(value: str) -> str:
    if value.startswith('"'):
        quoted = _DOUBLE_QUOTED.fullmatch(value)
        if quoted is None:
            raise ValueError("its double quote does not close at the end of the line")
        inner = quoted.group(1)
        if any(char not in '"\\' for char in _ESCAPE.findall(inner)):
            raise ValueError('it holds an escape other than \\" and \\\\')
        return _ESCAPE.sub(r"\1", inner)
    if value.startswith("'"):
        quoted = _SINGLE_QUOTED.fullmatch(value)
        if quoted is None:
            raise ValueError("it starts with a single quote but is not one complete single-quoted string")
        return quoted.group(1).replace("''", "'")
    return "" if value in _YAML_NULLS else value


def admit_rule_scope(meta: Mapping[str, object], source: str) -> dict[str, object]:
    """A copy of `meta` with its `rule_scope` kept when valid, else removed.

    Warns, naming `source`, when it removes an invalid scope, and also when it keeps a valid scope
    that opens with an exception. Each warning gives the reason and never the scope's text, which
    may hold terminal control codes.
    """
    admitted = dict(meta)
    if RULE_SCOPE_KEY not in admitted:
        return admitted
    value = admitted[RULE_SCOPE_KEY]
    if isinstance(value, str):
        problem = rule_scope_problem(value)
    elif isinstance(value, Mapping) and "__parse_error__" in value:
        problem = str(value["__parse_error__"])
    else:
        problem = "it is not text"
    if problem is None:
        form_problem = rule_scope_form_problem(str(value))
        if form_problem is not None:
            _log.warning("%s: scope served as written, but rewrite it: %s", source, form_problem)
        return admitted
    _log.warning("%s: scope ignored, the document is indexed without it: %s", source, problem)
    del admitted[RULE_SCOPE_KEY]
    return admitted
