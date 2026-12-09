"""The dashboard's control pages: how often each memory is retrieved, and what agents said it did.

A mixin of `recall.dashboard.server.DashboardApp`, split out as a pure move.
"""

from __future__ import annotations

from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

from recall.dashboard import db as dbq
from recall.dashboard.db import DashboardDB
from recall.dashboard.response import Response, _e


class ControlPagesMixin:
    if TYPE_CHECKING:  # what this mixin uses of the app it is mixed into
        root: Path
        db: DashboardDB | None

        def _current_tenant(self) -> str: ...

        def _label(self, tenant: str) -> str: ...

        def _not_connected(self, title: str, active: str, heading: str, detail: str = "") -> Response: ...

        @staticmethod
        def _when(value: Any) -> str: ...

        def _memo_for_source(self, source: str | None) -> str | None: ...

        def _corpus_source_link(self, file: str, label: str | None = None) -> str: ...

        def _shell(self, **page: Any) -> bytes: ...

        def _html(self, body: bytes, status: int = HTTPStatus.OK) -> Response: ...

        def _error(self, status: int, message: str) -> Response: ...

    def _source_cell(self, source: str) -> str:
        name = source.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        detail = f"<a href='/control/memo?{_e(urlencode({'source': source}))}' title='{_e(source)}'>{_e(name)}</a>"
        local = self._memo_for_source(source)
        return detail + (f" <a class='muted small' href='/memo?{_e(urlencode({'path': local}))}'>edit</a>" if local else "")

    _CONTROL_SORTS = {
        "retrieved": ("most retrieved", lambda m: (-m["retrieved"], m["source"])),
        "used": ("most used", lambda m: (-m["used"], -m["retrieved"], m["source"])),
        "helped": ("most helpful", lambda m: (-m["helped"], -m["used"], m["source"])),
        "wrong": ("reported wrong", lambda m: (-m["wrong"], -m["misled"], m["source"])),
        "unused": ("retrieved, never used", lambda m: (-m["retrieved"], m["source"])),
    }

    def _control_page(self, sort: str) -> Response:
        if self.db is None:
            return self._not_connected("RE-call · control", "control", "Control")
        tenant = self._current_tenant()
        try:
            data = dbq.control(self.db, tenant)
        except dbq.DatabaseUnavailable as exc:
            return self._not_connected("RE-call · control", "control", "Control", detail=str(exc))
        summary = data["summary"]
        sort = sort if sort in self._CONTROL_SORTS else "retrieved"
        memos = list(data["memos"])
        if sort == "wrong":
            memos = [m for m in memos if m["wrong"]]
        if sort == "unused":
            memos = [m for m in memos if m["retrieved"] and not m["used"]]
        memos.sort(key=self._CONTROL_SORTS[sort][1])
        # A report is per task, not per search, so the two counts are shown side by side, never as a share.
        share = f"{summary['answered']} answered search(es)" if summary["answered"] else "no searches yet"
        tiles = "".join(
            f"<div class='card tile'><span class='eyebrow'>{_e(a)}</span><b>{_e(b)}</b><span class='muted'>{_e(c)}</span></div>"
            for a, b, c in (
                ("searches", summary["searches"], f"{summary['answered']} answered, {summary['memos_retrieved']} memos returned"),
                ("agent reports", summary["reports"], f"one per task · beside {share}"),
                ("memory helped", summary["helped"], f"{summary['no_difference']} no difference · {summary['misled']} misled"),
                ("task succeeded", summary["succeeded"], f"{summary['failed']} failed · the rest did not say"),
            )
        )
        explain = (
            "<details class='card explain'><summary><b>Where these numbers come from</b></summary><ul>"
            "<li><b>Retrieved</b> and <b>ranked 1st</b> are counted from the searches RE-call recorded: facts, one per search however many pieces of the memo came back.</li>"
            "<li><b>Used</b>, <b>wrong</b>, <b>helped</b> and <b>misled</b> are what agents said after a task, with <code>recall_report_use</code>. "
            "They are the agent's judgement, not a measurement, and a search nobody reported on counts toward none of them.</li>"
            "<li>So a memo retrieved often and never used is a candidate for a better title or for retirement; one reported wrong deserves a look first.</li>"
            "</ul></details>"
        )
        chips = "".join(
            f"<a class='chip {'on' if key == sort else ''}' href='/control?{_e(urlencode({'sort': key}))}'>{_e(name)}</a>"
            for key, (name, _) in self._CONTROL_SORTS.items()
        )
        rows = "".join(
            f"<tr><td>{self._source_cell(m['source'])}</td><td class='num'>{m['retrieved']}</td><td class='num'>{m['first']}</td>"
            f"<td class='num'>{m['used']}</td><td class='num {'warn-text' if m['wrong'] else ''}'>{m['wrong']}</td>"
            f"<td class='num {'ok-text' if m['helped'] else ''}'>{m['helped']}</td><td class='num {'warn-text' if m['misled'] else ''}'>{m['misled']}</td>"
            f"<td class='muted'>{_e(self._when(m['last_retrieved']))}</td></tr>"
            for m in memos[:300]
        )
        table = (
            "<div class='card'><table class='grid'><tr><th>memory</th><th class='num' title='searches that returned it'>retrieved</th>"
            "<th class='num' title='searches where it was the top result'>ranked 1st</th><th class='num' title='agents said they relied on it'>used</th>"
            "<th class='num' title='agents said it was wrong or outdated'>wrong</th><th class='num' title='used, in a task where memory helped'>helped</th>"
            "<th class='num' title='wrong, in a task memory misled'>misled</th><th>last retrieved</th></tr>"
            f"{rows}</table></div>"
        ) if rows else (
            "<div class='card empty'><b>Nothing to show yet</b>No search returned a memory in this corpus, or none matches this view. "
            "Searches are recorded when the server runs with RECALL_DECISION_LEDGER=1.</div>"
        )
        body = f"<div class='tiles'>{tiles}</div>{explain}<div class='chips sortbar'>{chips}</div>{table}"
        return self._html(self._shell(
            title="RE-call · control", active="control", root=self.root, pending=0,
            eyebrow=f"control · {self._label(tenant)}", heading="Is memory doing its job?",
            lede="For each memory: how often search returned it, and what agents said it did for their task.",
            body=body,
        ))

    def _control_memo_page(self, source: str) -> Response:
        if self.db is None:
            return self._not_connected("RE-call · one memory", "control", "One memory")
        tenant = self._current_tenant()
        try:
            data, reports = dbq.control_for_memo(self.db, tenant, source, report_limit=100)
        except dbq.DatabaseUnavailable as exc:
            return self._not_connected("RE-call · one memory", "control", "One memory", detail=str(exc))
        found = next((m for m in data["memos"] if m["source"] == source), None)
        if found is None:
            return self._error(HTTPStatus.NOT_FOUND, "No search or report in this corpus mentions that memory.")
        facts = (
            "<dl class='values'>"
            f"<dt>retrieved</dt><dd>{found['retrieved']} search{'es' if found['retrieved'] != 1 else ''}, ranked first in {found['first']}; last {_e(self._when(found['last_retrieved']) or 'never')}</dd>"
            f"<dt>RE-call's verdict</dt><dd>current {found['ok']} · superseded {found['superseded']} · low confidence {found['low_confidence']}</dd>"
            f"<dt>agents said</dt><dd>used {found['used']} · wrong {found['wrong']} · helped {found['helped']} · misled {found['misled']}</dd>"
            f"<dt>tasks</dt><dd>succeeded {found['succeeded']} · failed {found['failed']} (only where an agent used it and said)</dd></dl>"
        )
        local = self._memo_for_source(source)
        corpus_link = self._corpus_source_link(source, "this source in the corpus")
        links = "<a href='/control'>← all memories</a>" + (f" · {corpus_link}" if corpus_link else "") + (
            f" · <a href='/memo?{_e(urlencode({'path': local}))}'>edit this memo</a> · <a href='/graph#memo={_e(quote(local, safe=''))}'>see it in the graph</a>" if local else ""
        )
        cards = "".join(
            f"<div class='card report'><div class='tags'><span class='tag effect-{_e(r['effect'])}'>{_e(str(r['effect']).replace('_', ' '))}</span>"
            f"<span class='tag'>{'used it' if source in r['used'] else 'said it was wrong'}</span>"
            + (f"<span class='tag'>task {'succeeded' if r['task_succeeded'] else 'failed'}</span>" if isinstance(r["task_succeeded"], bool) else "")
            + f"<time>{_e(self._when(r['created_at']))}</time></div>"
            f"<div class='names'>{_e(r['task'])}</div>"
            + (f"<div class='muted'>searched for: {_e(r['query'])}</div>" if r["query"] else "")
            + (f"<div class='muted'>note: {_e(r['note'])}</div>" if r["note"] else "")
            + "</div>"
            for r in reports
        ) or "<div class='card empty'><b>No agent has reported on this memory</b>It was retrieved, but no report names it as used or wrong.</div>"
        name = source.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        body = f"<div class='muted'>{links}</div><div class='card'><div class='names big' title='{_e(source)}'>{_e(name)}</div>{facts}</div><h2 class='sec'>What agents reported · {len(reports)}</h2>{cards}"
        return self._html(self._shell(
            title="RE-call · one memory", active="control", root=self.root, pending=0,
            eyebrow="control · one memory", heading="One memory, in use",
            lede="Every search that returned it is counted; every report an agent made about it is listed.",
            body=body,
        ))
