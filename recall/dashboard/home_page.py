"""The dashboard's home page: what needs a decision, and where to look next.

A mixin of `recall.dashboard.server.DashboardApp`, split out as a pure move.
"""

from __future__ import annotations

from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall.dashboard import db as dbq
from recall.application import memo_review as review
from recall.dashboard.db import DashboardDB
from recall.dashboard.response import Response, _e


class HomePageMixin:
    if TYPE_CHECKING:  # what this mixin uses of the app it is mixed into
        root: Path
        db: DashboardDB | None

        def _queue(self) -> review.Queue: ...

        def _current_tenant(self) -> str: ...

        def _label(self, tenant: str) -> str: ...

        def _tenants(self) -> list[dict[str, Any]]: ...

        def _shell(self, **page: Any) -> bytes: ...

        def _html(self, body: bytes, status: int = HTTPStatus.OK) -> Response: ...

    def _home_page(self) -> Response:
        from recall.dashboard.graph import build_graph

        pending = len(self._queue().items)
        # The queue is built once, above; the graph is only asked for its counts.
        counts = build_graph(self.root, include_queue=False)["counts"]
        tenant = self._current_tenant()
        label = self._label(tenant)
        attention: list[tuple[str, str, str, str]] = []
        if pending:
            attention.append(("signal", f"{pending} change{'s' if pending != 1 else ''} waiting for your review",
                              "Someone thinks one memo replaces another. Nothing changes until you accept it.", "/queue"))
        if counts.get("issues"):
            attention.append(("warn", f"{counts['issues']} memo{'s have' if counts['issues'] != 1 else ' has'} problems",
                              "Broken links, missing dates and similar, found by the linter.", "/health"))
        if counts.get("isolated"):
            attention.append(("quiet", f"{counts['isolated']} memo{'s' if counts['isolated'] != 1 else ''} nothing links to",
                              "Only an index page points at them, so they are easy to lose.", "/health"))
        usage = ""
        if self.db is None:
            attention.append(("quiet", "Searches and agent reports are not shown",
                              "Start the dashboard with --db-dsn-file to read the corpus database (read-only).", "/overview"))
        else:
            try:
                # The home page shows the summary and reported-wrong memos, never retrieval counts.
                data = dbq.control(self.db, tenant, retrievals=False)
                chosen = next((t for t in self._tenants() if t["tenant"] == tenant), None)
            except dbq.DatabaseUnavailable:
                attention.append(("warn", "The corpus database did not answer", "Searches and agent reports cannot be shown right now.", "/overview"))
            else:
                summary = data["summary"]
                wrong = sum(1 for m in data["memos"] if m["wrong"])
                if wrong:
                    attention.append(("warn", f"{wrong} memo{'s were' if wrong != 1 else ' was'} reported wrong by agents",
                                      "An agent used it for a task and said it was wrong or misleading.", "/control?sort=wrong"))
                if summary["answered"] and not summary["reports"]:
                    attention.append(("quiet", "No agent has said yet whether memory helped",
                                      f"{summary['answered']} answered searches, no reports. Agents report with recall_report_use.", "/control"))
                if chosen and not (chosen["calibration"] or {}).get("certified"):
                    attention.append(("warn", f"The {label} corpus is not certified",
                                      "Its trust threshold has not been fitted, so verdicts use defaults.", "/overview"))
                usage = (
                    f"<div class='card tile'><span class='eyebrow'>searches · {_e(label)}</span><b>{summary['searches']}</b><span class='muted'>recorded</span></div>"
                    f"<div class='card tile'><span class='eyebrow'>agent reports</span><b>{summary['reports']}</b><span class='muted'>{summary['helped']} said memory helped</span></div>"
                )
        cards = "".join(
            f"<a class='card attention tone-{tone}' href='{href}'><b>{_e(title)}</b><span>{_e(detail)}</span><span class='go'>open →</span></a>"
            for tone, title, detail, href in attention
        ) or "<div class='card attention tone-ok'><b>Nothing needs you right now</b><span>No pending reviews, no memo problems, nothing reported wrong.</span></div>"
        strip = (
            "<div class='tiles'>"
            f"<div class='card tile'><span class='eyebrow'>memos</span><b>{counts['memos']}</b><span class='muted'>in {_e(self.root.name)}</span></div>"
            f"<div class='card tile'><span class='eyebrow'>replaced</span><b>{counts['superseded']}</b><span class='muted'>superseded by a newer memo</span></div>"
            f"{usage}</div>"
        )
        places = (
            ("/queue", "Review queue", "Accept or reject claims that one memo replaces another."),
            ("/graph", "Memory graph", "Every memo and its links in 3D; travel back in time, colour by health."),
            ("/health", "Memory health", "Memos with problems, and memos nothing links to."),
            ("/activity", "Activity", "What changed recently, and who changed it."),
            ("/retrieval", "Searches", "Every search an agent made and what came back."),
            ("/control", "Control", "How often each memo is retrieved, and whether it helped."),
            ("/overview", "Corpus status", "Each corpus's embedder, size and certification."),
        )
        goto = "".join(f"<a class='card goto' href='{href}'><b>{_e(name)}</b><span class='muted'>{_e(text)}</span></a>" for href, name, text in places)
        body = f"<h2 class='sec'>Needs your attention</h2><div class='attention-list'>{cards}</div>{strip}<h2 class='sec'>Where to go</h2><div class='gotogrid'>{goto}</div>"
        return self._html(self._shell(
            title="RE-call · home", active="home", root=self.root, pending=pending,
            eyebrow="home", heading="Your memory at a glance",
            lede="What needs a decision from you, and where to look next. Nothing on this page changes anything.",
            body=body,
        ))
