"""Phase 2 of resolving `supersedes:` references at write time: one resolver for every layer.

Design: recall-lab `research/designs/2026-11-05-write-time-supersedes-references.md` (owner decision
2026-11-05). Search already resolves a reference that names a folder by path, and a bare name only
when no other memo shares it (`recall.supersession.ReferenceIndex.match`). Rewrite, lint, the
review queue, the dashboard editor and `add_supersedes_target`'s dedup compared file names only.

Red proof, 2026-11-05: every test below failed against the pre-change files in its own assertion
(recorded in the pull request). The new `resolve_reference` is tested only through those
consumers, since the pre-change code lacks it. The editor test was a strict expected failure until
the cycle check became path-aware (tests/test_refs_cycles.py).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from recall.application import memo_edit as edit
from recall.application import memo_review as review
from recall.fix import apply_proposal, propose_fixes
from recall.frontmatter import add_supersedes_target
from recall.lint import lint_corpus
from recall.rewrite import RewriteRefused, _resolve, plan_rewrite
from recall.stale_reports import StaleReportQueue, default_queue_path
from tests.test_rewrite_routing_contract import _fact

NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
OLD = "the deploy host for staging is alpha"
NEW = "the deploy host for staging is now gamma"


@pytest.fixture
def shared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`a/notes.md` and `b/notes.md`, and `new.md` declaring `supersedes: a/notes.md`."""

    def no_arbiter(*args: object, **kwargs: object) -> tuple[()]:
        raise RewriteRefused("the supersession arbiter is off")

    monkeypatch.setattr(review, "corpus_proposals", no_arbiter)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "notes.md").write_text(f"A: {OLD}.\n", encoding="utf-8")
    (tmp_path / "b" / "notes.md").write_text(f"B: {OLD}.\n", encoding="utf-8")
    (tmp_path / "new.md").write_text(f"---\nsupersedes: a/notes.md\n---\nNew: {NEW}.\n", encoding="utf-8")
    return tmp_path


def test_a_folder_reference_names_one_memo_for_rewrite(shared: Path) -> None:
    try:
        named = _resolve(shared, "b/notes.md")
    except RewriteRefused as exc:
        named = f"refused: {exc}"
    assert named == "b/notes.md", f"a name with its folder was refused as shared: {named}"
    with pytest.raises(RewriteRefused, match=r"matches 2 files in the corpus, not one \(a/notes.md, b/notes.md\)"):
        _resolve(shared, "notes")


def test_a_bare_reference_that_two_memos_share_is_refused_before_it_is_stored(shared: Path) -> None:
    fact = _fact(relation="supersedes", subject_id="notes", object_id="new.md")
    with pytest.raises(RewriteRefused, match="could name 2 memos"):
        plan_rewrite(shared, fact)
    assert plan_rewrite(shared, _fact(relation="supersedes", subject_id="b/notes.md", object_id="new.md")).value == "b/notes.md"


def test_lint_accepts_a_folder_reference_that_names_one_memo(shared: Path) -> None:
    codes = {(i.file, i.code) for i in lint_corpus(shared)}
    assert ("new.md", "ambiguous-supersedes-target") not in codes, "lint called a reference search resolves ambiguous"
    (shared / "new.md").write_text("---\nsupersedes: notes\n---\nNew.\n", encoding="utf-8")
    assert ("new.md", "ambiguous-supersedes-target") in {(i.file, i.code) for i in lint_corpus(shared)}


def test_a_second_memo_with_the_same_name_can_be_declared() -> None:
    raw = b"---\nsupersedes: a/notes.md\n---\nNew.\n"
    assert add_supersedes_target(raw, "b/notes.md") is not None, "b/notes.md was taken for the a/notes.md already declared"
    assert add_supersedes_target(raw, "a/notes") is None
    assert add_supersedes_target(b"---\nsupersedes: notes\n---\nNew.\n", "a/notes.md") is None


def test_the_editor_lets_one_folder_supersede_a_namesake_in_another(shared: Path) -> None:
    try:
        after = edit.plan_edit(shared, "a/notes.md", add_supersedes=("b/notes.md",)).after
    except edit.EditRefused as exc:
        after = f"refused: {exc}".encode()
    assert b"supersedes: b/notes.md" in after, f"a memo was refused as superseding itself for sharing a name: {after!r}"


@pytest.mark.parametrize("withdrawn, retained", [("a/notes.md", "b/notes.md"), ("b/notes.md", "a/notes.md")],
                         ids=["withdraw-a", "withdraw-b"])
def test_dashboard_withdraws_only_the_selected_qualified_edge(shared: Path, withdrawn: str, retained: str) -> None:
    """Cites red_proofs.toml#qualified-withdrawal-preserves-other-edge."""
    memo = shared / "new.md"
    memo.write_bytes(b"---\nsupersedes: [a/notes.md, b/notes.md]\n---\nUpdated memo.\n")
    changes: edit.EditChanges = {"remove_supersedes": (withdrawn,)}
    plan = edit.plan_edit(shared, "new.md", **changes)
    assert edit.current_values(shared, "new.md").supersedes == ("a/notes.md", "b/notes.md")
    assert plan.after == f"---\nsupersedes: {retained}\n---\nUpdated memo.\n".encode()
    record = edit.apply_edit(shared, "new.md", editor="ana", note="withdraw one supersession", now=NOW,
                             shown_sha=plan.before_sha, shown_after_sha=plan.after_sha, **changes)
    assert record.summary == (f"no longer supersedes {withdrawn}",)
    assert memo.read_bytes() == plan.after
    assert edit.current_values(shared, "new.md").supersedes == (retained,)


def test_dashboard_normalizes_qualified_aliases_and_refuses_ambiguous_withdrawal(shared: Path) -> None:
    memo = shared / "new.md"
    raw = b"---\nsupersedes: [a/./notes.md, a/notes.md, b/notes.md]\n---\nUpdated memo.\n"
    memo.write_bytes(raw)
    assert edit.current_values(shared, "new.md").supersedes == ("a/./notes.md", "b/notes.md")
    with pytest.raises(edit.EditRefused, match="does not declare"):
        edit.plan_edit(shared, "new.md", remove_supersedes=("notes",))
    assert memo.read_bytes() == raw
    plan = edit.plan_edit(shared, "new.md", remove_supersedes=("a/notes.md",))
    assert plan.after == b"---\nsupersedes: b/notes.md\n---\nUpdated memo.\n"


@pytest.mark.parametrize("namesake_body", [b"Other memo.", b"\xff"], ids=["readable", "unreadable"])
def test_qualified_repair_does_not_alias_an_ambiguous_prior_declaration(shared: Path, namesake_body: bytes) -> None:
    """Cites red_proofs.toml#qualified-repair-admits-unreadable-namesakes."""
    memo = shared / "new.md"
    (shared / "b" / "notes.md").write_bytes(namesake_body)
    memo.write_text("---\nsupersedes: notes\n---\nThis supersedes [[a/notes.md]].\n", encoding="utf-8")
    proposals, _ = propose_fixes(shared)
    assert [(p.edit_file, p.target) for p in proposals] == [("new.md", "a/notes.md")]
    apply_proposal(shared, proposals[0])
    assert edit.current_values(shared, "new.md").supersedes == ("notes", "a/notes.md")
    assert not propose_fixes(shared)[0]


def test_qualified_repair_writes_distinct_targets_and_normalizes_path_aliases(shared: Path) -> None:
    """Cites red_proofs.toml#qualified-repair-resolves-targets."""
    memo = shared / "new.md"
    memo.write_text("This supersedes [[a/notes.md]]. This supersedes [[a/./notes.md]]. "
                    "This supersedes [[b/notes.md]].\n", encoding="utf-8")
    proposals, _ = propose_fixes(shared)
    assert [p.target for p in proposals] == ["a/notes.md", "b/notes.md"]
    for proposal in proposals:
        apply_proposal(shared, proposal)
    assert edit.current_values(shared, "new.md").supersedes == ("a/notes.md", "b/notes.md")


@pytest.mark.parametrize("active, passive, expected", [
    ("notes", "a/notes.md", [("a/notes.md", "new.md")]),
    ("a/notes.md", "b/notes.md", [("new.md", "a/notes.md"), ("b/notes.md", "new.md")]),
])
def test_qualified_repair_uses_resolved_identity_for_passive_precedence(
    shared: Path, active: str, passive: str, expected: list[tuple[str, str]],
) -> None:
    if active == "notes":
        (shared / "b" / "notes.md").unlink()
    (shared / "new.md").write_text(f"This supersedes [[{active}]]. This is superseded by [[{passive}]].\n",
                                   encoding="utf-8")
    proposals, _ = propose_fixes(shared)
    assert [(p.edit_file, p.target) for p in proposals] == expected


def test_the_queue_claim_about_a_namesake_can_be_accepted(shared: Path) -> None:
    with StaleReportQueue(default_queue_path(shared)) as queue:
        queue.submit(shared, stale_source="b/notes.md", replacing_source="new.md", stale_quote=OLD, current_quote=NEW,
                     client="mcp:test", task=None, reported_at=NOW)
    (item,) = review.build_queue(shared).items
    shown = review.memo_digest(shared, "new.md")
    try:
        review.accept(shared, item, reviewer="ana", note="b is replaced too", shown_digest=shown, now=NOW)
    except review.ReviewRefused as exc:
        pytest.fail(f"the accept did not declare b/notes.md beside a/notes.md: refused, {exc}")
    declared = (shared / "new.md").read_text(encoding="utf-8")
    assert "a/notes.md" in declared and "b/notes.md" in declared, "the accept did not declare b/notes.md beside a/notes.md"
    assert not review.build_queue(shared).items


def test_a_claim_a_namesake_already_declares_stays_hidden(tmp_path: Path) -> None:
    """The newer memo is not another memo the name could mean: with `b/notes.md` gone, `a/notes.md`
    declaring it still closes the claim. Red proof: the first version of this phase counted the
    claimant, so the claim came back (`assert False`)."""
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "notes.md").write_text("---\nsupersedes: b/notes.md\n---\nNew.\n", encoding="utf-8")
    assert review.already_declared(tmp_path, "b/notes.md", "a/notes.md"), "a declared claim came back to the queue"


def test_a_top_level_namesake_is_not_promised_an_accept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A memo at the top level has no folder to name it by, so the queue says it cannot be told apart.
    Red proof: the first version promised "accepting writes `supersedes:` with this one's folder"."""

    def no_arbiter(*args: object, **kwargs: object) -> tuple[()]:
        raise RewriteRefused("the supersession arbiter is off")

    monkeypatch.setattr(review, "corpus_proposals", no_arbiter)
    (tmp_path / "sub").mkdir()
    (tmp_path / "notes.md").write_text(f"Top: {OLD}.\n", encoding="utf-8")
    (tmp_path / "sub" / "notes.md").write_text(f"Sub: {OLD}.\n", encoding="utf-8")
    (tmp_path / "new.md").write_text(f"New: {NEW}.\n", encoding="utf-8")
    with StaleReportQueue(default_queue_path(tmp_path)) as queue:
        queue.submit(tmp_path, stale_source="notes.md", replacing_source="new.md", stale_quote=OLD, current_quote=NEW,
                     client="mcp:test", task=None, reported_at=NOW)
    (item,) = review.build_queue(tmp_path).items
    line = next(d for d in item.details if d.startswith("ambiguous name"))
    assert "top level" in line and "accepting writes" not in line, f"the queue promised an accept rewrite refuses: {line}"
