"""Branches of the graph builders that no other test reached, pinned before they were split.

Each test asserts the values the builders returned on master before the split, so a split that
changes what a dashboard or a review receives fails here.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recall import supersession_arbiter as arb
from recall.dashboard import corpus, graph
from recall.lint import LintIssue
from recall.reasoning_proposals._arbiter import ArbiterProposalProvider
from recall.rewrite import RewriteRefused, corpus_proposals
from recall.stale_reports import StaleReportQueue, default_queue_path
from recall.supersession import SupersessionGraph
from tests.test_supersession_arbiter import BODIES, FakeClient
from tests.test_supersession_arbiter import arbiter as make_arbiter

TODAY = datetime(2026, 10, 5, tzinfo=UTC)


def _row(name: str, source: str | None = None) -> tuple[Any, ...]:
    return (name, 1, None, None, None, None, [name.upper()], *((source,) if source else ()))


def _edges(built: dict[str, Any], kind: str) -> set[tuple[str, str]]:
    return {(e["source"], e["target"]) for e in built["edges"] if e["kind"] == kind}


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ------------------------------------------------------------------ assemble_graph


def test_a_relation_naming_a_path_held_by_two_copies_draws_nothing() -> None:
    """red_proofs.toml#graph-branches-ambiguous-path-draws-nothing"""
    files = [_row("a.md"), _row("b.md", "s3://one/b.md"), _row("b.md", "s3://two/b.md")]
    built = corpus.assemble_graph(
        files, SupersessionGraph(collided=frozenset({"b.md"})), [("supports", "a.md", "b.md")], [],
        [("a.md", "b.md")], today="2026-10-05", tenant="t", generation="g",
    )
    assert [n["id"] for n in built["nodes"]] == ["a.md", "s3://one/b.md", "s3://two/b.md"]
    assert built["edges"] == [], "a path two copies hold was drawn to one of them"


def test_a_mention_of_a_file_that_is_no_node_joins_no_share_group() -> None:
    """red_proofs.toml#graph-branches-mention-without-node"""
    names = [f"m{i}.md" for i in range(8)]
    mentions = [("e", name) for name in names]
    mentions += [("e", "ghost.md", "s3://x/ghost.md"), ("e", "gone.md")]
    built = corpus.assemble_graph(
        [_row(name) for name in names], {}, [], mentions, [], today="2026-10-05", tenant="t", generation="g",
    )
    assert sorted(_edges(built, "shares")) == [
        ("m0.md", "m1.md"), ("m0.md", "m2.md"), ("m0.md", "m3.md"), ("m0.md", "m4.md"),
        ("m1.md", "m2.md"), ("m1.md", "m3.md"), ("m1.md", "m4.md"), ("m2.md", "m3.md"),
        ("m2.md", "m4.md"), ("m3.md", "m4.md"),
    ], "a mention of a file the graph does not draw joined the share group"


# ------------------------------------------------------------------ build_graph


def test_a_markdown_link_out_of_the_corpus_is_no_edge(tmp_path: Path) -> None:
    """red_proofs.toml#graph-branches-link-out-of-corpus"""
    root = tmp_path / "corpus"
    _write(root, "a.md", "# A\nSee [c](../c.md).\n")
    _write(root, "c.md", "# C\n")
    _write(tmp_path, "c.md", "# Outside\n")
    built = graph.build_graph(root, today=TODAY, include_queue=False, lint=False)
    assert [n["id"] for n in built["nodes"]] == ["a.md", "c.md"]
    assert built["edges"] == [], "a link out of the corpus was drawn to a memo inside it"


def test_a_markdown_link_to_a_file_that_is_no_memo_is_no_edge(tmp_path: Path) -> None:
    """red_proofs.toml#graph-branches-link-to-non-memo"""
    _write(tmp_path, "a.md", "# A\nSee [h](.recall/hidden.md).\n")
    _write(tmp_path, "hidden.md", "# Hidden\n")
    _write(tmp_path, ".recall/hidden.md", "# Not a memo\n")
    built = graph.build_graph(tmp_path, today=TODAY, include_queue=False, lint=False)
    assert [n["id"] for n in built["nodes"]] == ["a.md", "hidden.md"]
    assert built["edges"] == [], "a link to a file that is not a memo was drawn"


def test_a_queued_claim_naming_a_missing_memo_draws_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#graph-branches-queued-claim-missing-memo"""
    _write(tmp_path, "new.md", "# New\n")
    item = SimpleNamespace(stale="gone.md", replacing="new.md", claim="k")
    monkeypatch.setattr(graph, "build_queue", lambda root, database_reports=None: SimpleNamespace(items=(item,), notes=("n",)))
    try:
        built = graph.build_graph(tmp_path, today=TODAY, lint=False)
    except KeyError as exc:
        raise AssertionError(f"a queued claim naming a missing memo broke the graph: {exc!r}") from exc
    assert (built["edges"], built["counts"]["pending"], built["notes"]) == ([], 0, ["n"])


def test_a_reference_to_a_memo_that_cannot_be_read_draws_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#graph-branches-reference-to-unreadable-memo"""
    _write(tmp_path, "new.md", "---\nsupersedes: old.md\n---\n# New\n[[named]] [there](linked.md) [[open]]\n")
    _write(tmp_path, "open.md", "# Open\n")
    locked = {"old.md", "named.md", "linked.md"}
    for name in locked:
        _write(tmp_path, name, "# Locked\n")
    read_text = Path.read_text

    def read(path: Path, *args: Any, **kwargs: Any) -> str:
        if path.name in locked:
            raise PermissionError(13, "Permission denied", str(path))
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    try:
        built = graph.build_graph(tmp_path, today=TODAY, include_queue=False, lint=False)
    except KeyError as exc:
        raise AssertionError(f"a reference to a memo that cannot be read broke the graph: {exc!r}") from exc
    assert [node["id"] for node in built["nodes"]] == ["new.md", "open.md"]
    assert built["edges"] == [{"source": "new.md", "target": "open.md", "kind": "link"}]


def test_a_memo_gone_since_the_listing_is_not_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#graph-branches-gone-memo-reported"""
    _write(tmp_path, "a.md", "# A\n")
    _write(tmp_path, "gone.md", "# Gone\n")
    read_text = Path.read_text

    def read(path: Path, *args: Any, **kwargs: Any) -> str:
        if path.name == "gone.md":
            path.unlink()
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    built = graph.build_graph(tmp_path, today=TODAY, include_queue=False)
    assert not (tmp_path / "gone.md").exists()
    assert built["counts"]["issues"] == 0, "a memo deleted after the listing was reported as unreadable"
    assert [node["id"] for node in built["nodes"]] == ["a.md"]


def test_a_queued_claim_against_a_superseded_memo_keeps_it_superseded(tmp_path: Path) -> None:
    """red_proofs.toml#graph-branches-queued-claim-superseded"""
    _write(tmp_path, "old.md", "# Old\nThe release is still being prepared for PyPI.\n")
    _write(tmp_path, "new.md", "---\nsupersedes: old.md\n---\n# New\nThe release is out.\n")
    _write(tmp_path, "third.md", "# Third\nThe release was published to PyPI on 2 September.\n")
    with StaleReportQueue(default_queue_path(tmp_path)) as queue:
        queue.submit(
            tmp_path, stale_source="old.md", replacing_source="third.md",
            stale_quote="is still being prepared for PyPI", current_quote="was published to PyPI on 2 September",
            client="mcp:test", task=None, reported_at=TODAY,
        )
    built = graph.build_graph(tmp_path, today=TODAY, lint=False)
    old = next(n for n in built["nodes"] if n["id"] == "old.md")
    assert ("third.md", "old.md") in _edges(built, "pending")
    assert (old["state"], "claim" in old) == ("superseded", False), "a superseded memo was marked pending"


def test_a_lint_issue_about_a_file_that_is_no_node_is_attached_nowhere(tmp_path: Path) -> None:
    """red_proofs.toml#graph-branches-issue-without-node"""
    _write(tmp_path, "a.md", "# A\n")
    issues = [LintIssue(file="sub/a.md", level="error", code="invalid-date", message="bad date")]
    built = graph.build_graph(tmp_path, today=TODAY, include_queue=False, issues=issues)
    assert [n["issues"] for n in built["nodes"]] == [[]], "an issue was attached to another file's node"
    assert built["counts"]["issues"] == 0


# ------------------------------------------------------------------ _corpus_proposals


@pytest.fixture
def _no_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("RECALL_TRUTH_EXTRACTION", "RECALL_SUPERSESSION_ARBITER", "RECALL_ARBITER_CACHE",
                 "RECALL_TRUTH_EXTRACTION_ENGINE", "RECALL_EXTRACTION_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(arb, "resolve_arbiter", lambda env=None, cache_only=False: make_arbiter(FakeClient()))


def test_a_directory_named_like_a_memo_is_not_read(tmp_path: Path, _no_engine: None) -> None:
    """red_proofs.toml#graph-branches-directory-memo-skipped"""
    for name, body in BODIES.items():
        _write(tmp_path, name, body)
    (tmp_path / "folder.md").mkdir()
    seen: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: seen.append(record.getMessage())  # type: ignore[method-assign]  # a recording handler
    logger = logging.getLogger("recall.rewrite")
    logger.addHandler(handler)
    try:
        found = corpus_proposals(tmp_path)
    finally:
        logger.removeHandler(handler)
    assert seen == [], "a directory was read as an unreadable memo"
    assert [(p.subject_id, p.object_id) for p in found] == [
        ("2026-01-01-deploy-port.md", "2026-02-01-deploy-port.md"),
        ("2026-03-01-cache-size-limit.md", "2026-03-05-cache-size-limit.md"),
    ]


def test_a_glob_that_matches_no_memo_runs_no_arbiter(tmp_path: Path, _no_engine: None) -> None:
    """red_proofs.toml#graph-branches-no-documents-no-run"""
    for name, body in BODIES.items():
        _write(tmp_path, name, body)
    runs: list[object] = []
    found = corpus_proposals(tmp_path, "nothing/*.md", on_arbiter_run=runs.append)
    assert (found, runs) == ((), []), "the arbiter ran over a selection of no memos"


def test_a_failing_arbiter_provider_is_refused_not_dropped(
    tmp_path: Path, _no_engine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#graph-branches-arbiter-failure-refused"""
    for name, body in BODIES.items():
        _write(tmp_path, name, body)

    def broken(self: ArbiterProposalProvider, graph: object, context: object) -> tuple[()]:
        raise RuntimeError("broken adapter")

    monkeypatch.setattr(ArbiterProposalProvider, "propose", broken)
    try:
        corpus_proposals(tmp_path)
        outcome = "no refusal"
    except RewriteRefused as exc:
        outcome = str(exc)
    assert outcome == "arbiter proposals failed validation: provider error: RuntimeError"
