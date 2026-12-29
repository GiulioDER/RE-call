"""The dashboard's activity and health pages, with the health page's supersession triage.

A mixin of `recall.dashboard.server.DashboardApp`, split out as a pure move.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

from recall.dashboard import db as dbq
from recall.dashboard import triage
from recall.application import memo_edit as edit
from recall.dashboard.db import DashboardDB
from recall.dashboard.response import Response, _e, highlight

#: Display caps, each used both to cut a list and to say that it was cut.
MAX_ISSUES_LISTED = 60


class ActivityHealthPagesMixin:
    if TYPE_CHECKING:  # what this mixin uses of the app it is mixed into
        root: Path
        db: DashboardDB | None
        csrf: str

        def _current_tenant(self) -> str: ...

        def _reports_source(self) -> Callable[[], list[dict[str, Any]]] | None: ...

        def _memo_link(self, name: str | None) -> str: ...

        def _shell(self, **page: Any) -> bytes: ...

        def _html(self, body: bytes, status: int = HTTPStatus.OK) -> Response: ...

        def _error(self, status: int, message: str) -> Response: ...

        def _reviewer(self, cookies: Mapping[str, str]) -> str: ...

        def _reviewer_header(self, name: str) -> tuple[str, str]: ...

    # ------------------------------------------------------------------ activity and health

    def _activity_page(self) -> Response:
        from recall.dashboard.activity import Event, instant, recent_activity

        try:
            events = recent_activity(self.root)
            edits_note = ""
        except edit.EditRefused as exc:
            events = []
            edits_note = f"<div class='card error'>{_e(exc)}</div>"
        corpus_note = "Index builds, calibrations and searches come from the corpus database and appear once it is connected."
        if self.db is not None:
            tenant = self._current_tenant()
            try:
                for item in dbq.lifecycle_events(self.db, tenant, limit=60):
                    at = item["created_at"].astimezone(UTC).isoformat() if hasattr(item["created_at"], "astimezone") else str(item["created_at"])
                    detail = f"generation {item['generation']}" if item["generation"] else (item["source"] or "")
                    events.append(Event(at, "corpus", f"{tenant}: {str(item['event']).replace('_', ' ')}", detail, item["actor"] or ""))
                corpus_note = f"Corpus events are the {_e(tenant)} tenant's, read from the database; searches are under Retrieval."
            except dbq.DatabaseUnavailable:
                corpus_note = "The corpus database did not answer, so its events are missing from this list."
            events.sort(key=lambda event: instant(event.at), reverse=True)
        rows = []
        for event in events:
            when = event.at[:16].replace("T", " ")
            who = f" · {_e(event.who)}" if event.who else ""
            memo = f"<div class='muted'>{self._memo_link(event.memo)}</div>" if event.memo and event.kind != "changed" else ""
            title = self._memo_link(event.memo) if event.kind == "changed" else _e(event.title)
            rows.append(
                f"<div class='card event kind-{_e(event.kind)}'><span class='tag'>{_e(event.kind)}</span>"
                f"<div><div class='names'>{title}</div>{memo}<div class='muted'>{_e(event.detail)}{who}</div></div>"
                f"<time>{_e(when)}</time></div>"
            )
        body = edits_note + (
            "".join(rows)
            or "<div class='card empty'><b>Nothing yet</b>Edits, review decisions, agent reports and changed memos appear here.</div>"
        ) + f"<p class='muted'>Memo events come from the files and the dashboard's own records. {corpus_note}</p>"
        return self._html(
            self._shell(
                title="RE-call · activity", active="activity", root=self.root, pending=0,
                eyebrow="03 · activity · newest first", heading="Recent activity",
                lede="What changed in the memory and who changed it: edits made here, review decisions, agent reports, and memos changed on disk.",
                body=body,
            )
        )

    def _triage_section(self, cookies: Mapping[str, str], issues: list[Any] | None = None) -> tuple[str, int]:
        findings = triage.closure_findings(self.root, issues)
        reviewer = self._reviewer(cookies)
        token = f"<input type='hidden' name='csrf' value='{_e(self.csrf)}'>"

        def declare(edit_file: str, target: str, primary: bool) -> str:
            href = "/memo?" + urlencode({"path": edit_file, "add": target})
            label = f"Declare: {edit_file} supersedes {target}"
            return f"<a class='{'button' if primary else 'muted small'}' href='{_e(href)}'>{_e(label if primary else 'or the other way round')}</a>"

        cards = []
        for f in findings:
            if f.dismissed:
                continue
            if f.index_page:
                links = ", ".join(self._memo_link(c) for c in f.candidates) or "the memo it links to"
                action = f"<p class='muted'>This is an index page, so the edge never goes here. The line describes {links}; open it and decide there.</p>"
            elif f.candidates:
                rows = []
                for c in f.candidates:
                    edit_file, target = (c, f.file) if f.passive else (f.file, c)
                    rows.append(f"<div class='declare'>{declare(edit_file, target, True)} {declare(target, edit_file, False)}</div>")
                action = (
                    "<p class='muted'>Declare only if the WHOLE older memo is replaced. If only part of it is, it is not a supersession.</p>"
                    + "".join(rows)
                )
            else:
                action = "<p class='muted'>The sentence names no memo this store holds under that name (a broken link, or a file elsewhere).</p>"
            cards.append(
                f"<div class='card triage'><div class='names'>{self._memo_link(f.file)} <a class='muted small' href='/graph#memo={_e(quote(f.file, safe=''))}'>graph</a></div>"
                f"<blockquote>{highlight(f.sentence, f.marker)}</blockquote>{action}"
                f"<form method='post' action='/lint/dismiss' class='dismiss'>{token}"
                f"<input type='hidden' name='file' value='{_e(f.file)}'><input type='hidden' name='sha' value='{_e(f.sentence_sha)}'>"
                f"<input name='reviewer' value='{_e(reviewer)}' placeholder='your name' required>"
                "<input name='note' placeholder='why (optional)'><button type='submit'>Not a supersession</button></form></div>"
            )
        dismissed = [f for f in findings if f.dismissed]
        restored = "".join(
            f"<li>{self._memo_link(f.file)}: <span class='muted'>{_e(f.sentence[:160])}</span>"
            f"<form method='post' action='/lint/restore' class='inline'>{token}<input type='hidden' name='file' value='{_e(f.file)}'>"
            f"<input type='hidden' name='sha' value='{_e(f.sentence_sha)}'>"
            f"<input name='reviewer' value='{_e(reviewer)}' placeholder='your name' required>"
            "<input name='note' placeholder='why (optional)'><button type='submit' class='link'>show again</button></form></li>"
            for f in dismissed
        )
        intro = (
            "<p class='muted'>Each of these memos says “replaces” or “supersedes” in a sentence that names another memo, "
            "but declares nothing. Declaring makes search treat the older memo as replaced; a wrong declaration buries a good memo, so declare only a whole replacement.</p>"
        )
        section = intro + ("".join(cards) or "<div class='card muted'>Nothing left to triage.</div>")
        if dismissed:
            section += f"<details class='card'><summary>Marked not a supersession · {len(dismissed)}</summary><ul class='plain'>{restored}</ul></details>"
        return section, len(cards)

    def _lint_action(self, action: str, form: Mapping[str, str]) -> Response:
        file, sha = form.get("file", ""), form.get("sha", "")
        if action == "dismiss":
            try:
                triage.dismiss(self.root, file, sha, reviewer=form.get("reviewer", ""), note=form.get("note", ""), now=datetime.now(UTC))
            except triage.TriageRefused as exc:
                return self._error(HTTPStatus.CONFLICT, f"Nothing was recorded: {exc}")
            return Response(HTTPStatus.SEE_OTHER, b"", (("Location", "/health"), self._reviewer_header(form.get("reviewer", ""))))
        if action == "restore":
            try:
                restored = triage.restore(
                    self.root, file, sha, reviewer=form.get("reviewer", ""), note=form.get("note", ""), now=datetime.now(UTC)
                )
            except triage.TriageRefused as exc:
                return self._error(HTTPStatus.CONFLICT, f"Nothing was recorded: {exc}")
            if not restored:
                return self._error(HTTPStatus.CONFLICT, "Nothing to show again: that decision is not on record.")
            return Response(HTTPStatus.SEE_OTHER, b"", (("Location", "/health"), self._reviewer_header(form.get("reviewer", ""))))
        return self._error(HTTPStatus.NOT_FOUND, "No such action.")

    def _health_page(self, cookies: Mapping[str, str]) -> Response:
        from recall.dashboard.graph import build_graph

        from recall.lint import lint_corpus

        issues = lint_corpus(self.root)  # once, for the graph and for triage: linting is this page's cost
        graph = build_graph(self.root, include_queue=True, database_reports=self._reports_source(), issues=issues)
        nodes = graph["nodes"]
        counts = graph["counts"]
        tiles = "".join(
            f"<div class='card tile'><span class='eyebrow'>{_e(label)}</span><b>{_e(value)}</b><span class='muted'>{_e(note)}</span></div>"
            for label, value, note in (
                ("memos", counts["memos"], f"{counts['hubs']} of them index pages"),
                ("superseded", counts["superseded"], "declared replaced by a newer memo"),
                ("pending review", counts["pending"], "claims waiting in the queue"),
                # One state per memo, ranked as search ranks them: a replaced memo counts as superseded.
                ("expired", counts["expired"], "past their valid_until, not replaced"),
                ("lint issues", counts["issues"], "see below"),
                ("linked only from index pages", counts["isolated"], "nothing else points at them"),
            )
        )
        by_code: dict[str, list[tuple[str, str, str]]] = {}
        for node in nodes:
            for issue in node["issues"]:
                if issue["code"] == triage.CODE:
                    continue
                by_code.setdefault(issue["code"], []).append((node["id"], issue["level"], issue["message"]))
        unreadable = {issue["file"] for issue in graph["unreadable"]}
        for issue in graph["unreadable"]:
            by_code.setdefault(issue["code"], []).append((issue["file"], issue["level"], issue["message"]))
        sections: list[str] = []
        for code, found in sorted(by_code.items(), key=lambda item: -len(item[1])):
            items = "".join(
                f"<li>{_e(name)}</li>" if name in unreadable
                else f"<li>{self._memo_link(name)} <a class='muted' href='/graph#memo={_e(quote(name, safe=''))}'>graph</a></li>" for name, _level, _msg in found[:MAX_ISSUES_LISTED]
            )
            more = f"<li class='muted'>and {len(found) - MAX_ISSUES_LISTED} more</li>" if len(found) > MAX_ISSUES_LISTED else ""
            sections.append(
                f"<details class='card' {'open' if len(sections) == 0 else ''}><summary><span class='tag'>{_e(found[0][1])}</span> "
                f"<b>{_e(code)}</b> · {len(found)}</summary><p class='muted'>{_e(found[0][2])}</p><ul class='plain'>{items}{more}</ul></details>"
            )
        isolated = [n["id"] for n in nodes if n["isolated"]]
        isolated_list = "".join(f"<li>{self._memo_link(name)}</li>" for name in isolated[:80])
        triage_html, open_findings = self._triage_section(cookies, issues)
        body = (
            f"<div class='tiles'>{tiles}</div>"
            f"<h2 class='sec'>Prose that may name a supersession · {open_findings}</h2>{triage_html}"
            f"<h2 class='sec'>Other lint issues · {sum(len(v) for v in by_code.values())}</h2>"
            + ("".join(sections) or "<div class='card muted'>No other lint issue found.</div>")
            + f"<h2 class='sec'>Linked only from index pages · {len(isolated)}</h2>"
            + f"<details class='card'><summary>Show the memos nothing else links to</summary><ul class='plain'>{isolated_list}</ul></details>"
            + "<p class='muted'>Lint is <code>recall lint</code> on the memo files.</p>"
        )
        return self._html(
            self._shell(
                title="RE-call · memory health", active="health", root=self.root, pending=counts["pending"],
                eyebrow="04 · health · the memo files", heading="Memory health",
                lede="Problems the memory files carry today: broken or ambiguous supersessions, cycles, prose that declares nothing, and memos nothing links to.",
                body=body,
            )
        )
