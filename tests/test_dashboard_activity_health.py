"""The activity feed and the health page: every file-backed record, newest first, once each, and
every string from a memo or a person escaped.

Red proof, 2026-10-06, each mutation alone, failing for the stated reason (JUnit XML), then restored;
both green after:
- A1 a reported claim's rejection also read from the ledger: three `rejected` events instead of two.
- A2 events oldest first: the order assertion.
- A3 an activity note rendered unescaped: `<b>` in the page.
- A4 the health page without its lint issues: `self-supersedes` missing.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from recall.application import memo_edit as edit
from recall.dashboard.activity import recent_activity
from recall.dashboard.server import DashboardApp
from recall.rewrite import RejectionLedger, claim_key, default_ledger_path
from recall.stale_reports import StaleReportQueue, default_queue_path

HOST = {"Host": "127.0.0.1:8765"}
SIGNED = {**HOST, "Authorization": "Bearer tok"}


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.delenv("RECALL_SUPERSESSION_ARBITER", raising=False)
    (tmp_path / "old.md").write_text("# Old\nThe release is still being prepared for PyPI.\n", encoding="utf-8")
    (tmp_path / "new.md").write_text("# New\nThe release was published to PyPI on 2 September.\n", encoding="utf-8")
    (tmp_path / "self.md").write_text("---\nsupersedes: self.md\n---\n# Self\n", encoding="utf-8")
    old_time = datetime(2026, 1, 1, tzinfo=UTC).timestamp()
    for name in ("old.md", "new.md", "self.md"):
        os.utime(tmp_path / name, (old_time, old_time))
    with StaleReportQueue(default_queue_path(tmp_path)) as queue:
        report = queue.submit(
            tmp_path, stale_source="old.md", replacing_source="new.md",
            stale_quote="is still being prepared for PyPI", current_quote="was published to PyPI on 2 September",
            client="mcp:acme", task=None, reported_at=datetime(2026, 10, 1, tzinfo=UTC),
        )
        queue.mark_reviewed(report.claim_key, status="rejected", reviewer_id="giulio", note="not the same release",
                            reviewed_at=datetime(2026, 10, 2, tzinfo=UTC))
    with RejectionLedger(default_ledger_path(tmp_path)) as ledger:
        # The same claim also sits in the ledger, as the dashboard records it, plus one arbiter claim.
        ledger.reject(report.claim_key, reviewer_id="giulio", reason="not the same release", rejected_at=datetime(2026, 10, 2, tzinfo=UTC))
        ledger.reject(claim_key("supersedes", "self.md", "new.md"), reviewer_id="giulio", reason="unrelated",
                      rejected_at=datetime(2026, 10, 3, tzinfo=UTC))
    plan = edit.plan_edit(tmp_path, "new.md", status="active")
    edit.apply_edit(tmp_path, "new.md", editor="giulio", note="<b>checked</b>", shown_sha=plan.before_sha,
                    now=datetime(2026, 10, 4, tzinfo=UTC), status="active")
    os.utime(tmp_path / "new.md", (old_time, old_time))
    return tmp_path


def test_every_source_appears_once_newest_first(corpus: Path) -> None:
    events = recent_activity(corpus)
    kinds = [event.kind for event in events if event.kind != "changed"]
    assert kinds == ["edit", "rejected", "rejected", "report"]
    assert [e.detail for e in events if e.kind == "rejected"] == ["unrelated", "not the same release"]
    assert sum(1 for e in events if e.kind == "changed") == 3


def _get(root: Path, path: str) -> str:
    try:
        response = DashboardApp(root, port=8765, token="tok").handle("GET", path, SIGNED)
    except UnicodeEncodeError as exc:
        raise AssertionError(f"a name that is not UTF-8 broke {path}: {exc!r}") from exc
    assert response.status == 200
    return response.body.decode()


def _lock(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Every read of a file called `name` fails, as when another program holds it."""
    read_text = Path.read_text

    def read(path: Path, *args: Any, **kwargs: Any) -> str:
        if path.name == name:
            raise PermissionError(13, "Permission denied", str(path))
        return read_text(path, *args, **kwargs)

    monkeypatch.delenv("RECALL_SUPERSESSION_ARBITER", raising=False)
    monkeypatch.setattr(Path, "read_text", read)


def test_the_health_page_reports_a_memo_that_cannot_be_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#dashboard-unreadable-memo-dropped, red_proofs.toml#dashboard-unreadable-memo-linked,
    red_proofs.toml#dashboard-lint-issue-without-node-reported"""
    (tmp_path / "new.md").write_text("---\nsupersedes: old.md\n---\n# New\nIt is out.\n", encoding="utf-8")
    (tmp_path / "old.md").write_text("# Old\n", encoding="utf-8")
    _lock(monkeypatch, "old.md")
    page = _get(tmp_path, "/health")
    assert "<span class='eyebrow'>lint issues</span><b>1</b>" in page, "a memo that cannot be read was not counted once"
    assert "Other lint issues · 1</h2>" in page
    assert "<b>unreadable-file</b>" in page and "Permission denied" in page
    assert "<li>old.md</li>" in page, "a memo with no page to open was linked"


def test_the_home_page_counts_a_memo_that_cannot_be_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#dashboard-unreadable-memo-uncounted"""
    (tmp_path / "new.md").write_text("---\nsupersedes: old.md\n---\n# New\nIt is out.\n", encoding="utf-8")
    (tmp_path / "old.md").write_text("# Old\n", encoding="utf-8")
    _lock(monkeypatch, "old.md")
    assert "1 memo has problems" in _get(tmp_path, "/"), "a memo that cannot be read was not counted"


def test_the_health_page_reports_an_unreadable_memo_that_nothing_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#dashboard-unreadable-memo-only-if-named"""
    (tmp_path / "a.md").write_text("# A\n", encoding="utf-8")
    (tmp_path / "alone.md").write_text("# Alone\n", encoding="utf-8")
    _lock(monkeypatch, "alone.md")
    assert "<li>alone.md</li>" in _get(tmp_path, "/health"), "an unreadable memo that no memo names was left out"


def _assert_no_problem(root: Path) -> None:
    page = _get(root, "/health")
    assert "<span class='eyebrow'>lint issues</span><b>0</b>" in page, "a file in a dot directory was counted"
    assert "No other lint issue found." in page
    assert "found by the linter" not in _get(root, "/"), "the home page counted a file in a dot directory"


def test_a_supersession_cycle_in_a_dot_directory_is_not_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#dashboard-lint-issue-without-node-reported"""
    monkeypatch.delenv("RECALL_SUPERSESSION_ARBITER", raising=False)
    (tmp_path / "live.md").write_text("# Live\n", encoding="utf-8")
    (tmp_path / ".trash").mkdir()
    (tmp_path / ".trash" / "a.md").write_text("---\nsupersedes: b.md\n---\n# A\n", encoding="utf-8")
    (tmp_path / ".trash" / "b.md").write_text("---\nsupersedes: a.md\n---\n# B\n", encoding="utf-8")
    _assert_no_problem(tmp_path)


def test_an_unreadable_memo_in_a_dot_directory_is_not_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#dashboard-lint-issue-without-node-reported, red_proofs.toml#dashboard-unreadable-memo-dot-directory"""
    (tmp_path / "live.md").write_text("# Live\n", encoding="utf-8")
    (tmp_path / ".trash").mkdir()
    (tmp_path / ".trash" / "thrown.md").write_text("# Thrown away\n", encoding="utf-8")
    _lock(monkeypatch, "thrown.md")
    _assert_no_problem(tmp_path)


def test_the_name_and_message_of_an_unreadable_memo_are_escaped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#dashboard-unreadable-memo-message-unescaped, red_proofs.toml#dashboard-unreadable-memo-name-unescaped"""
    (tmp_path / "&lt;i&gt;.md").write_text("# I\n", encoding="utf-8")
    _lock(monkeypatch, "&lt;i&gt;.md")
    page = _get(tmp_path, "/health")
    assert "&lt;i&gt;.md" not in page, "a file name reached the page unescaped"
    assert page.count("&amp;lt;i&amp;gt;.md") == 2, "the name and the message do not both show the file"


def test_an_unreadable_memo_with_a_name_that_is_not_utf8_breaks_no_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """red_proofs.toml#dashboard-unreadable-memo-raw-message, red_proofs.toml#dashboard-unreadable-memo-raw-name"""
    (tmp_path / "bad\udcff.md").write_text("# Bad\n", encoding="utf-8")
    _lock(monkeypatch, "bad\udcff.md")
    assert _get(tmp_path, "/health").count("bad\\udcff.md") == 2
    assert '"unreadable-file"' in _get(tmp_path, "/api/graph.json")


def test_the_pages_need_the_session_and_escape_what_people_wrote(corpus: Path) -> None:
    app = DashboardApp(corpus, port=8765, token="tok")
    assert app.handle("GET", "/activity", HOST).status == 403
    assert app.handle("GET", "/health", HOST).status == 403
    activity = app.handle("GET", "/activity", SIGNED).body.decode()
    assert "&lt;b&gt;checked&lt;/b&gt;" in activity and "<b>checked</b>" not in activity
    health = app.handle("GET", "/health", SIGNED)
    assert health.status == 200
    page = health.body.decode()
    assert "self-supersedes" in page and "/read?path=self.md" in page
