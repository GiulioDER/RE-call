r"""A memo's `scope:` line is served word for word or not at all, and a refusal names its reason.

Red proofs: `red_proofs.toml#rule-scope-block-form-read-as-text`,
`red_proofs.toml#rule-scope-continuation-dropped`,
`red_proofs.toml#rule-scope-continuation-past-blank-line-dropped`,
`red_proofs.toml#rule-scope-control-character-kept`,
`red_proofs.toml#rule-scope-doubled-single-quote-kept`,
`red_proofs.toml#rule-scope-edge-control-character-trimmed`,
`red_proofs.toml#rule-scope-exception-bare-except-refused`,
`red_proofs.toml#rule-scope-exception-middle-words-unread`,
`red_proofs.toml#rule-scope-exception-near-words-unread`,
`red_proofs.toml#rule-scope-exception-noun-form-unread`,
`red_proofs.toml#rule-scope-exception-opening-unread`,
`red_proofs.toml#rule-scope-exception-ordinary-scope-refused`,
`red_proofs.toml#rule-scope-exception-warning-missing`,
`red_proofs.toml#rule-scope-exception-word-alone-refused`,
`red_proofs.toml#rule-scope-flow-closer-dropped`,
`red_proofs.toml#rule-scope-length-unbounded`,
`red_proofs.toml#rule-scope-lone-single-quote-kept`,
`red_proofs.toml#rule-scope-neighbor-comment-misread`,
`red_proofs.toml#rule-scope-nested-key-read`,
`red_proofs.toml#rule-scope-null-read-as-text`,
`red_proofs.toml#rule-scope-open-quote-read-as-text`,
`red_proofs.toml#rule-scope-open-single-quote-read-as-text`,
`red_proofs.toml#rule-scope-quoted-null-refused`,
`red_proofs.toml#rule-scope-repeat-keeps-the-last`,
`red_proofs.toml#rule-scope-sequence-read-as-empty`,
`red_proofs.toml#rule-scope-unknown-escape-kept`,
`red_proofs.toml#rule-scope-warning-quotes-the-text`.
"""

from __future__ import annotations

import logging

import pytest

from recall.document import parse_document
from recall.rule_scope import (
    RULE_SCOPE_KEY,
    RULE_SCOPE_MAX_CHARS,
    admit_rule_scope,
    parse_rule_scope,
    rule_scope_form_problem,
    rule_scope_problem,
)


def _memo(lines: str) -> str:
    return f"---\ntype: feedback\n{lines}\nvalid_from: 2026-12-01\n---\nBody.\n"


OTHER_KEYS = {"type": "feedback", "valid_from": "2026-12-01"}


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize(
    ("line", "text"),
    [
        pytest.param('scope: "The docs monorepo only."', "The docs monorepo only.", id="double-quoted"),
        pytest.param("scope: The docs monorepo only. Not for: others", "The docs monorepo only. Not for: others", id="plain-with-colon"),
        pytest.param("scope: 'Windows only'", "Windows only", id="single-quoted"),
        pytest.param("scope: 'Don''t use on Windows'", "Don't use on Windows", id="doubled-single-quote"),
        pytest.param(r"scope: 'stores under C:\new'", r"stores under C:\new", id="single-quoted-backslash"),
        pytest.param(r'scope: "Only \"lite\" stores under C:\\data"', r'Only "lite" stores under C:\data', id="escapes"),
        pytest.param(r"scope: stores under C:\new", r"stores under C:\new", id="plain-backslash"),
        pytest.param("scope: " + "x" * 500, "x" * 500, id="longest"),
        pytest.param("scope: solo in caffè ✅", "solo in caffè ✅", id="accented"),
        pytest.param("scope:\t docs only \t", "docs only", id="tabs-around"),
        pytest.param('scope: "|"', "|", id="quoted-bar"),
        pytest.param('scope: "null"', "null", id="quoted-null"),
        pytest.param("scope: docs only\n   ", "docs only", id="blank-line-after"),
        pytest.param(
            "scope: docs only\n  # This is a front matter comment.",
            "docs only",
            id="indented-comment-after",
        ),
    ],
)
def test_a_valid_scope_is_read_word_for_word(line: str, text: str, newline: str) -> None:
    meta = parse_document(_memo(line).replace("\n", newline)).meta

    assert admit_rule_scope(meta, "a.md") == {**OTHER_KEYS, RULE_SCOPE_KEY: text}


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        pytest.param("scope:", "empty", id="no-value"),
        pytest.param('scope: "  "', "empty", id="blank-quoted"),
        pytest.param("scope: null", "empty", id="null-lower"),
        pytest.param("scope: Null", "empty", id="null-title"),
        pytest.param("scope: NULL", "empty", id="null-upper"),
        pytest.param("scope: ~", "empty", id="null-tilde"),
        pytest.param("scope: " + "x" * 501, "500", id="too-long"),
        pytest.param("scope: one\nscope: two", "more than once", id="repeated"),
        pytest.param("scope: one\nscope: two\nscope: three", "more than once", id="repeated-twice"),
        pytest.param(r'scope: "a\nb"', "escape", id="newline-escape"),
        pytest.param(r'scope: "\u0041"', "escape", id="unicode-escape"),
        pytest.param('scope: "The docs', "quote", id="open-quote"),
        pytest.param('scope: "docs" only', "quote", id="text-after-quote"),
        pytest.param(r'scope: "docs\"', "quote", id="escaped-last-quote"),
        pytest.param("scope: 'Windows' and 'Linux'", "quote", id="lone-single-quote"),
        pytest.param("scope: 'Docs only' # note", "quote", id="text-after-single-quote"),
        pytest.param("scope: 'tis only for docs", "quote", id="leading-apostrophe"),
        pytest.param("scope: '", "quote", id="only-a-single-quote"),
        pytest.param("scope: |", "one line", id="literal-block"),
        pytest.param("scope: >-", "one line", id="folded-block"),
        pytest.param("scope: The docs only. Not\n  for other repositories", "one line", id="continued"),
        pytest.param("scope: The docs only. Not\n\n  for other repositories", "one line", id="continued-past-blank"),
        pytest.param("scope:\n  The docs only", "one line", id="indented-value"),
        pytest.param("scope:\n- docs\n- tests", "one line", id="sequence"),
        pytest.param("scope: [docs,\n]", "one line", id="flow-closer"),
        pytest.param("scope: [docs,\n# comment\n  tests]", "one line", id="flow-past-comment"),
        pytest.param("scope: a\x1b[2Kb", "control", id="terminal-code"),
        pytest.param("scope: a\u2028b", "control", id="line-separator"),
        pytest.param("scope: a\u2029b", "control", id="paragraph-separator"),
        pytest.param("scope: a\tb", "control", id="tab-inside"),
        pytest.param("scope: a\ud800b", "control", id="surrogate"),
        pytest.param("scope: docs\x85", "control", id="next-line-at-the-end"),
    ],
)
def test_a_bad_scope_is_dropped_with_a_warning(
    lines: str, reason: str, newline: str, caplog: pytest.LogCaptureFixture
) -> None:
    document = parse_document(_memo(lines).replace("\n", newline))
    with caplog.at_level(logging.WARNING):
        admitted = admit_rule_scope(document.meta, "a.md")

    assert admitted == OTHER_KEYS
    assert document.human_body.strip() == "Body."
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert "a.md" in messages[0]
    assert reason in messages[0]


def test_the_warning_never_quotes_the_rejected_text(caplog: pytest.LogCaptureFixture) -> None:
    meta = parse_document(_memo("scope: private\x1b[2Kwords")).meta
    with caplog.at_level(logging.WARNING):
        admit_rule_scope(meta, "a.md")

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert "private" not in messages[0]
    assert "words" not in messages[0]
    assert messages[0].isprintable()


@pytest.mark.parametrize(
    "lines", ["metadata:\n  scope: x", "rule_scope: x", "name: plain"], ids=["nested", "stored-key", "plain"]
)
def test_only_a_top_level_scope_counts(lines: str, caplog: pytest.LogCaptureFixture) -> None:
    meta = parse_document(_memo(lines)).meta
    with caplog.at_level(logging.WARNING):
        admitted = admit_rule_scope(meta, "a.md")

    assert meta == OTHER_KEYS
    assert admitted == OTHER_KEYS
    assert not caplog.records


def test_a_nested_scope_does_not_repeat_the_top_level_one() -> None:
    meta = parse_document(_memo("scope: docs\nmetadata:\n  scope: x")).meta

    assert meta.get(RULE_SCOPE_KEY) == "docs"


def test_a_thematic_break_section_is_not_read_for_a_scope() -> None:
    text = "---\n# Notes\nscope: docs\n---\nBody.\n"
    document = parse_document(text)

    assert document.meta == {}
    assert "scope: docs" in document.human_body


@pytest.mark.parametrize(
    "value", ["", "a\x00b", "x" * 501, 7, None, {"scope": "docs"}],
    ids=["empty", "nul", "too-long", "number", "none", "mapping"],
)
def test_admission_checks_a_value_the_parser_did_not_write(
    value: object, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        admitted = admit_rule_scope({**OTHER_KEYS, RULE_SCOPE_KEY: value}, "a.md")

    assert admitted == OTHER_KEYS
    assert len(caplog.records) == 1


def test_parse_and_check_agree_at_the_limit() -> None:
    longest = "x" * RULE_SCOPE_MAX_CHARS

    assert rule_scope_problem(longest) is None
    assert rule_scope_problem(longest + "x") is not None
    assert parse_rule_scope(f'  "{longest}"  ') == longest


@pytest.mark.parametrize(
    ("text", "misleads"),
    [
        pytest.param("Except when the build is local.", True, id="except-when"),
        pytest.param("unless the build is local", True, id="unless"),
        pytest.param("Exception to rule 13: except when the build is local.", True, id="exception-to"),
        pytest.param("Exceptions: local builds", True, id="exceptions-colon"),
        pytest.param("Applies in every case except when the build is local.", False, id="holds-first"),
        pytest.param("The docs monorepo only. Not for others.", False, id="place-only"),
        pytest.param("Exception handlers in the billing service only.", False, id="about-exceptions"),
        pytest.param("Except clauses in Python code only.", False, id="about-except-clauses"),
        pytest.param("Except while the build is local.", True, id="except-while"),
        pytest.param("Except under a local build.", True, id="except-under"),
        pytest.param("Except with a local build.", True, id="except-with"),
        pytest.param("Except from a local build.", True, id="except-from"),
        pytest.param("Except by a local build.", True, id="except-by"),
        pytest.param("Except where the build is local.", True, id="except-where"),
        pytest.param("Except if the build is local.", True, id="except-if"),
        pytest.param("Except for a local build.", True, id="except-for"),
        pytest.param("Except in a local build.", True, id="except-in"),
        pytest.param("Except on a local build.", True, id="except-on"),
        pytest.param("Except at a local build.", True, id="except-at"),
        pytest.param("Except during a local build.", True, id="except-during"),
        pytest.param("Except that a local build may skip it.", True, id="except-that"),
        pytest.param("Exception for local builds.", True, id="exception-for"),
        pytest.param("Exception when the build is local.", True, id="exception-when"),
        pytest.param("Exceptions in the billing service only.", False, id="plural-in"),
        pytest.param("Exceptions when calling the payment API only.", False, id="plural-when"),
        pytest.param("Except local builds.", False, id="bare-noun"),
    ],
)
def test_a_scope_that_opens_with_an_exception_is_served_with_a_warning(
    text: str, misleads: bool, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        admitted = admit_rule_scope({**OTHER_KEYS, RULE_SCOPE_KEY: text}, "a.md")

    assert admitted == {**OTHER_KEYS, RULE_SCOPE_KEY: text}
    assert (rule_scope_form_problem(text) is not None) == misleads
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == misleads
    assert all("a.md" in message and "say where it holds first" in message for message in messages)
    assert not any("build" in message for message in messages)
