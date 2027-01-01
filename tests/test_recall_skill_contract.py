"""The distributed RE-call skill stays focused while its full tool map remains complete."""

from __future__ import annotations

import re
from pathlib import Path
from tests.server_modules import server_source


ROOT = Path(__file__).resolve().parents[1]
CLAUDE_SKILL = ROOT / "plugin" / "skills" / "re-call"
CODEX_SKILL = ROOT / "codex-plugin" / "skills" / "re-call"


def _tool_names() -> set[str]:
    source = server_source()
    return set(re.findall(r'name="(recall_[a-z_]+)"', source))


def test_recall_skill_bundles_are_byte_identical() -> None:
    """Red proof receipt ``focused-skill-parity-01``.

    Before implementation the two main files happened to match, but no supporting reference
    existed. The assertion deliberately includes every file in the skill directory so adding a
    reference to only one bundle fails at the consumer boundary.
    """

    claude_files = {
        path.relative_to(CLAUDE_SKILL): path.read_bytes()
        for path in CLAUDE_SKILL.rglob("*")
        if path.is_file()
    }
    codex_files = {
        path.relative_to(CODEX_SKILL): path.read_bytes()
        for path in CODEX_SKILL.rglob("*")
        if path.is_file()
    }
    assert claude_files == codex_files


def test_default_read_path_is_focused_and_non_blocking() -> None:
    """Red proof receipt ``focused-skill-default-path-01``.

    The pre-change skill named search and evidence independently but did not require a selected
    source, did not cap the focused bundle, and used the false rule that current code always wins.
    """

    text = (CLAUDE_SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert "call `recall_search` once" in text
    assert "that exact `source`, and `max_items=2`" in text
    assert "Code that has not implemented it yet is the work to do, not a conflict." in text
    assert "references/tool-routing.md" in text


def test_recall_skill_guides_upcoming_answers_after_present_abstention() -> None:
    """Red proof, 2026-12-28 on 903862620: the present abstention exception assertion failed.

    On 7f129932, the same assertion failed on the linked routing guide.
    The guidance is Markdown read at runtime. It has no Python AST symbol for a ledger row.
    """
    for skill in (CLAUDE_SKILL, CODEX_SKILL):
        skill_text, routing = (
            " ".join((skill / name).read_text(encoding="utf-8").split())
            for name in ("SKILL.md", "references/tool-routing.md")
        )
        for text in (skill_text, routing):
            assert "even if the search abstains for the present" in text
            assert (
                "use a hit listed in `upcoming.candidates` only when that date "
                "is inside the hit's own period" in text
            )
            assert "In a non-degraded search, for a question about a later date" in text
            assert "Cite its `chunk_id` from `recall_search`" in text
        assert "For present-state answers, use only evidence that the trust layer marks `ok`." in routing


def test_reference_routes_every_mcp_tool_exactly_once() -> None:
    """Red proof receipt ``focused-skill-tool-map-01``.

    No tool-routing reference existed before this test, so the first run fails on the missing
    file rather than passing against a partial hand-written list.

    Red proof receipt ``tool-routing-count-prose-01``, 2026-11-19: the intro's count said 26
    while the table routed 29; the last assertion failed against that text and passes on 29.
    """

    reference = (CLAUDE_SKILL / "references" / "tool-routing.md").read_text(encoding="utf-8")
    routed = re.findall(r"^\| `(recall_[a-z_]+)` \|", reference, flags=re.MULTILINE)
    assert len(routed) == len(set(routed)), "a tool appears in more than one routing row"
    assert set(routed) == _tool_names()
    assert len(routed) == 38
    assert f"the {len(routed)} RE-call MCP tools" in reference


def test_the_skill_asks_for_one_honest_report_after_a_task() -> None:
    """Red proof receipt ``skill-end-of-task-report-01``, 2026-10-07.

    Invariant: the skill tells an agent that searched memory to report once, after the task,
    including when memory made no difference, and keeps the report out of the read path budget.
    Red: run against the skill as it stood at ``d21e2812`` (no report section), the first
    assertion failed; restored to this text, green.
    """

    text = (CLAUDE_SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert "When a task that searched memory is finished, and `recall_report_use` is available, call it once." in text
    assert "Report `no_difference` as readily as `helped`" in text
    assert "Do not report a task that did not search memory, and do not report a task\ntwice." in text
    assert "The end-of-task report below is the one standing exception." in text


MEMO_SCOPE_GUIDANCE = (
    "If the memo's main rule or finding holds only in some place, add `scope:` to the front matter: "
    "where it applies, and the nearest place someone might wrongly apply it. Say where it applies "
    'before any exception: "Applies in every case except when X", never "Except when X". '
    "Keep it on one line of at "
    "most 500 characters, and do not start it with a quote. Leave it out when you know of no limit. Do "
    "not repeat the topic, and do not use it for limits of a side detail or for status."
)


def test_every_memo_writing_skill_says_when_to_add_a_scope() -> None:
    """Each distributed skill that tells an agent to write a memo carries the scope guidance.

    Invariant: the four copies (`keep-memory-current` and `re-call`, in the Claude and Codex
    plugins) hold the same paragraph, so an agent in either client learns when `scope:` belongs.
    Failure mode: a copy that lacks it, or states a different rule, leaves that client writing
    scopes for status or side details, or never writing one.
    Red proof, 2026-12-29: with "Say where it applies before any" reworded in the Codex `re-call`
    copy, this failed with "lacks the scope guidance"; a ledger row cannot target a Markdown file.
    """

    for plugin in ("plugin", "codex-plugin"):
        for skill in ("keep-memory-current", "re-call"):
            path = ROOT / plugin / "skills" / skill / "SKILL.md"
            text = " ".join(path.read_text(encoding="utf-8").split())
            assert MEMO_SCOPE_GUIDANCE in text, f"{path.relative_to(ROOT)} lacks the scope guidance"
