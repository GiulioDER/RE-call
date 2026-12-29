"""The dashboard's read-only database pages: the overview, the recorded searches, one source file
of a corpus, and the graph page with its corpus switch.

A mixin of `recall.dashboard.server.DashboardApp`, split out as a pure move. The graph's JSON route
and the corpus parameter stay in the server, beside the cache they share.
"""

from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

from recall import db_constants
from recall.dashboard import db as dbq
from recall.application import memo_review as review
from recall.dashboard.db import DashboardDB
from recall.dashboard.response import Response, _e

#: Up to this many corpora the graph's corpus switch lists every one; past it, the pinned ones,
#: the default and the one shown, with a link to the overview for the rest.
MAX_SWITCH_CORPORA = 8
MAX_CHUNK_CHARS = 4000
#: The overview counts recorded searches by reading at most this many; above it the tile says so.
MAX_COUNTED_SEARCHES = 500


def _source_facts(found: Mapping[str, Any]) -> str:
    state = found["state"]
    return "".join(
        f"<div><span class='eyebrow'>{_e(label)}</span><b>{value}</b></div>"
        for label, value in (
            ("state", f"<span class='state state-{_e(state)}'>{_e(state)}</span>"),
            ("chunks", _e(found["chunk_count"])),
            ("type", _e(found["type"] or "none declared")),
            ("valid", _e(" to ".join(v for v in (found["valid_from"] or "", found["valid_until"] or "") if v) or "no dates declared")),
            ("indexed", _e(f"{found['first_indexed']} first, {found['last_indexed']} last")),
            ("project", _e(found["project"] or "")),
            ("commit", f"<code>{_e((found['indexed_commit'] or '')[:12])}</code>"),
            ("generation", f"<code>{_e(found['generation'][:20])}</code>"),
        )
    )


def _source_entities(found: Mapping[str, Any]) -> str:
    return "".join(
        f"<li><code>{_e(e['name'])}</code> <span class='muted'>{_e(e['kind'])} · {_e(e['mentions'])}</span></li>"
        for e in found["entities"]
    ) or "<li class='muted'>No entity was extracted from this file.</li>"


def _source_chunks(found: Mapping[str, Any]) -> str:
    chunks = "".join(
        "<details class='card'" + (" open" if i < 3 else "") + "><summary>"
        f"<b>#{_e(c['ordinal'])}</b> {_e(' › '.join(c['headings']) or '(no heading)')}</summary>"
        f"<pre class='chunk'>{_e(c['text'][:MAX_CHUNK_CHARS])}{'…' if len(c['text']) > MAX_CHUNK_CHARS else ''}</pre></details>"
        for i, c in enumerate(found["chunks"])
    )
    more = (
        f"<p class='muted'>Showing the first {len(found['chunks'])} of {found['chunk_count']} chunks.</p>"
        if found["chunk_count"] > len(found["chunks"]) else ""
    )
    return more + chunks


class DatabasePagesMixin:
    if TYPE_CHECKING:  # what this mixin uses of the app it is mixed into
        root: Path
        db: DashboardDB | None
        reports_tenants: tuple[str, ...]
        _request: Any

        def _current_tenant(self) -> str: ...

        def _tenants(self) -> list[dict[str, Any]]: ...

        def _label(self, tenant: str) -> str: ...

        def _main_tenants(self) -> list[str]: ...

        def _ordered(self, names: list[str]) -> list[str]: ...

        def _shell(self, **page: Any) -> bytes: ...

        def _html(self, body: bytes, status: int = HTTPStatus.OK) -> Response: ...

        def _error(self, status: int, message: str) -> Response: ...

        def _memo_link(self, name: str | None) -> str: ...

        def _memo_names(self) -> list[str]: ...

    def _not_connected(self, title: str, active: str, heading: str, detail: str = "") -> Response:
        reason = "No database is configured for this dashboard."
        if self.db is not None:
            reason = "The corpus database did not answer."
            if detail:  # a missing table or grant reads very differently from a dead tunnel
                reason += f" It said: {detail.splitlines()[0]}"
        body = (
            f"<div class='card error'>{_e(reason)}</div>"
            "<div class='card'><p>Start the dashboard with a read-only connection, for example through an SSH tunnel:</p>"
            "<pre>recall dashboard --root &lt;memo folder&gt; --tunnel &lt;host&gt; --db-dsn-file &lt;file holding the DSN&gt;</pre>"
            "<p class='muted'>The DSN should name a SELECT-only role. The memo pages keep working without it.</p></div>"
        )
        return self._html(self._shell(title=title, active=active, root=self.root, pending=0, eyebrow="database",
                                      heading=heading, lede="", body=body), HTTPStatus.SERVICE_UNAVAILABLE)

    @staticmethod
    def _when(value: Any) -> str:
        return value.strftime("%Y-%m-%d %H:%M") if hasattr(value, "strftime") else (str(value) if value else "")

    def _overview_page(self) -> Response:
        if self.db is None:
            return self._not_connected("RE-call · overview", "overview", "Overview")
        try:
            status = dbq.availability(self.db)
            every = self._tenants()
            tenant = self._current_tenant()
            chosen = next((t for t in every if t["tenant"] == tenant), None)
            history = []
            if chosen:
                if self.db.lite:
                    history = dbq.generations(self.db, tenant, inspected_tenant=chosen)
                else:
                    history = dbq.generations(self.db, tenant)
            events = dbq.lifecycle_events(self.db, tenant, limit=12) if chosen else []
            # One past the cap tells a full page from a total: past it the tile says "500+".
            recorded_rows = dbq.search_count(self.db, tenant, limit=MAX_COUNTED_SEARCHES + 1) if chosen else 0
            recorded = f"{MAX_COUNTED_SEARCHES}+" if recorded_rows > MAX_COUNTED_SEARCHES else str(recorded_rows)
        except dbq.DatabaseUnavailable as exc:
            return self._not_connected("RE-call · overview", "overview", "Overview", detail=str(exc))
        # RE-call's own table by name; any other migrated table (a benchmark's, another project's) is
        # counted, so no deployment's naming decides what is shown.
        own = [f"{table} {version}" for table, version in status["migrations"] if table == db_constants.DEFAULT_TABLE]
        other_tables = len(status["migrations"]) - len(own)
        migrations = ", ".join(own + ([f"and {other_tables} other table{'s' if other_tables != 1 else ''}"] if other_tables else []))
        avail = (
            "<div class='tiles'>"
            f"<div class='card tile'><span class='eyebrow'>database</span><b class='ok-text'>answering</b><span class='muted'>{_e(status.get('engine', 'PostgreSQL'))} {_e(status['server_version'].split()[0])}</span></div>"
            f"<div class='card tile'><span class='eyebrow'>connected as</span><b class='mono small'>{_e(status['role'])}</b><span class='muted'>{'read-only session' if status['read_only'] else 'NOT read-only'}</span></div>"
            f"<div class='card tile'><span class='eyebrow'>tenants</span><b>{sum(1 for t in every if t['generation'])}</b><span class='muted'>{len(every)} known, the rest without an active generation</span></div>"
            f"<div class='card tile'><span class='eyebrow'>searches recorded</span><b>{recorded}</b><span class='muted'>for {_e(tenant)}; needs RECALL_DECISION_LEDGER=1</span></div>"
            "</div>"
            f"<p class='muted mono'>schema: {_e(migrations or 'unknown')}</p>"
        )
        cards = []
        order = self._main_tenants()
        for t in sorted(every, key=lambda x: (not x["generation"], order.index(x["tenant"]) if x["tenant"] in order else len(order), -x["chunks"])):
            if not t["generation"]:
                continue
            emb = t["embedder"]
            cal = t["calibration"] or {}
            cert = "certified" if cal.get("certified") else ("not certified" if cal else "no calibration")
            cards.append(
                f"<a class='card tenant {'on' if t['tenant'] == tenant else ''}' href='/overview?{_e(urlencode({'tenant': t['tenant']}))}'>"
                f"<b>{_e(t['tenant'])}</b><span class='mono muted'>{_e(emb.get('model') or '?')} · {_e(emb.get('dimension') or '?')}d</span>"
                f"<span>{t['chunks']:,} chunks · {t['sources']:,} sources</span>"
                f"<span class='{'ok-text' if cal.get('certified') else 'warn-text'}'>{_e(cert)}</span></a>"
            )
        detail = ""
        if chosen:
            emb = chosen["embedder"]
            cal = chosen["calibration"] or {}
            facts = (
                "<dl class='values'>"
                f"<dt>active generation</dt><dd>{_e(chosen['generation'])}</dd>"
                f"<dt>activated</dt><dd>{_e(self._when(chosen['activated_at']))}</dd>"
                f"<dt>embedder</dt><dd>{_e(emb.get('provider'))} · {_e(emb.get('model'))} · {_e(emb.get('dimension'))}d · profile {_e(emb.get('profile_id'))}</dd>"
                f"<dt>calibration</dt><dd>{_e('certified' if cal.get('certified') else 'not certified' if cal else 'none')}"
                f"{' · threshold ' + format(cal['threshold'], '.3f') if cal.get('threshold') is not None else ''}"
                f"{' · separability ' + format(cal['separability'], '.3f') if cal.get('separability') is not None else ''}</dd>"
                f"<dt>size</dt><dd>{chosen['chunks']:,} chunks from {chosen['sources']:,} sources</dd></dl>"
            )
            gens = "".join(
                f"<tr><td class='mono'>{_e(g['generation'][:16])}</td><td><span class='tag'>{_e(g['state'])}</span></td>"
                f"<td>{_e(self._when(g['created_at']))}</td><td>{_e(self._when(g['activated_at']))}</td><td class='muted'>{_e(g['failure_reason'] or '')}</td></tr>"
                for g in history
            )
            evs = "".join(
                f"<tr><td>{_e(self._when(e['created_at']))}</td><td><span class='tag'>{_e(e['event'])}</span></td><td class='muted'>{_e(e['actor'])}</td></tr>"
                for e in events
            )
            detail = (
                f"<h2 class='sec'>{_e(tenant)}</h2><div class='card'>{facts}</div>"
                f"<h2 class='sec'>Generations</h2><div class='card'><table class='grid'><tr><th>generation</th><th>state</th><th>created</th><th>activated</th><th>failure</th></tr>{gens}</table></div>"
                f"<h2 class='sec'>Latest lifecycle events</h2><div class='card'><table class='grid'>{evs}</table></div>"
            )
        body = f"{avail}<h2 class='sec'>Tenants</h2><div class='tenantgrid'>{''.join(cards)}</div>{detail}"
        return self._html(self._shell(
            title="RE-call · overview", active="overview", root=self.root, pending=0,
            eyebrow="00 · overview · read-only", heading="Overview",
            lede="Whether the corpus database answers, and what each tenant holds: its embedder, its calibration, its generations. Read-only; nothing here can change the corpus.",
            body=body,
        ))

    def _memo_for_source(self, source: str | None) -> str | None:
        """The local memo a hit came from, when it was served from a tenant bound to this folder.

        Matched by the longest trailing path, as the review queue matches reports, so a memo in a
        subfolder is found and a file of a corpus not bound to this folder never gets an edit link.
        Within a bound tenant, two served files sharing a trailing path map to the same memo here
        (see `review.local_memo`); View 2 refuses the link for a path several roots hold.
        """
        if not source or self._current_tenant() not in self.reports_tenants:
            return None
        names = getattr(self._request, "memo_names", None)
        if names is None:  # once per request: the Control page asks for every row
            names = self._request.memo_names = self._memo_names()
        return review.local_memo(source, names)

    def _verdict_chips(self, counts: Mapping[str, Any]) -> str:
        return "".join(f"<span class='chip v-{_e(k)}'>{_e(k)} · {_e(v)}</span>" for k, v in sorted(counts.items()))

    def _retrieval_page(self, contains: str) -> Response:
        if self.db is None:
            return self._not_connected("RE-call · retrieval", "retrieval", "Retrieval")
        tenant = self._current_tenant()
        try:
            rows = dbq.searches(self.db, tenant, limit=200, contains=contains)
        except dbq.DatabaseUnavailable as exc:
            return self._not_connected("RE-call · retrieval", "retrieval", "Retrieval", detail=str(exc))
        answered = sum(1 for r in rows if r["outcome"] == "answered")
        abstained = sum(1 for r in rows if r["outcome"] == "abstained")
        refused = sum(1 for r in rows if r["outcome"] == "refused")
        out_of_scope = sum(1 for r in rows if r["outcome"] == "out_of_scope")
        hits = [len(r["hits"]) for r in rows]
        superseded = sum(1 for r in rows if any(h["verdict"] == "superseded" for h in r["hits"]))
        tiles = "".join(
            f"<div class='card tile'><span class='eyebrow'>{_e(label)}</span><b>{_e(value)}</b><span class='muted'>{_e(note)}</span></div>"
            for label, value, note in (
                ("searches", len(rows), "most recent 200"),
                ("answered", answered, f"{abstained} abstained · {refused} refused · {out_of_scope} out of scope"),
                ("hits per search", f"{(sum(hits) / len(hits)):.1f}" if hits else "0", "returned to the agent"),
                ("caught a superseded memo", superseded, "a stale version was flagged, not served as current"),
            )
        )
        table = "".join(
            f"<a class='card search' href='/retrieval/event?{_e(urlencode({'id': r['event_id']}))}'>"
            f"<time>{_e(self._when(r['created_at']))}</time>"
            f"<div><div class='names'>{_e(r['query'][:220])}</div><div class='chips'>{self._verdict_chips(r['verdict_counts'])}</div></div>"
            f"<span class='tag {'good' if r['outcome'] == 'answered' else 'warn'}'>{_e(r['outcome'])}</span></a>"
            for r in rows
        )
        empty = (
            "<div class='card empty'><b>No searches recorded for this tenant</b>Recording needs RECALL_DECISION_LEDGER=1 in the "
            "environment of the MCP server that runs the searches; searches made before it was set were not kept.</div>"
        )
        search = (
            f"<form method='get' action='/retrieval' class='searchform'><input type='hidden' name='tenant' value='{_e(tenant)}'>"
            f"<input type='search' name='q' value='{_e(contains)}' placeholder='Find a task or query'><button type='submit'>Filter</button></form>"
        )
        body = f"<div class='tiles'>{tiles}</div>{search}{table or empty}"
        return self._html(self._shell(
            title="RE-call · retrieval", active="retrieval", root=self.root, pending=0,
            eyebrow=f"05 · retrieval · {tenant}", heading="Retrieval",
            lede="Every search an agent made: what it asked, what came back, and the verdict on each memory. A result is what was offered; whether the agent used it is not recorded.",
            body=body,
        ))

    def _retrieval_event_page(self, event_id: str) -> Response:
        if self.db is None:
            return self._not_connected("RE-call · a search", "retrieval", "A search")
        tenant = self._current_tenant()
        try:
            found = dbq.search(self.db, tenant, event_id)
        except dbq.DatabaseUnavailable as exc:
            return self._not_connected("RE-call · a search", "retrieval", "A search", detail=str(exc))
        if found is None:
            return self._error(HTTPStatus.NOT_FOUND, "No such search for this tenant.")
        rows = []
        for i, hit in enumerate(found["hits"], 1):
            memo = self._memo_for_source(hit["source"])
            source = (self._memo_link(memo) if memo else _e(hit["source"])) + (
                f" <span class='muted'>· {self._corpus_source_link(hit['source'], 'corpus page')}</span>"
                if hit["source"] and self._corpus_source_link(hit["source"]) else ""
            )
            successor = f"<div class='muted'>superseded by {_e(hit['superseded_by'])}</div>" if hit["superseded_by"] else ""
            confidence = f"{hit['confidence']:.2f}" if isinstance(hit["confidence"], int | float) else ""
            rows.append(
                f"<tr><td>{i}</td><td>{source}{successor}</td><td><span class='chip v-{_e(hit['verdict'])}'>{_e(hit['verdict'])}</span></td>"
                f"<td class='mono'>{_e(confidence)}</td></tr>"
            )
        facts = (
            "<dl class='values'>"
            f"<dt>when</dt><dd>{_e(self._when(found['created_at']))}</dd>"
            f"<dt>by</dt><dd>{_e(found['actor'])}</dd>"
            f"<dt>outcome</dt><dd>{_e(found['outcome'])}{' · ' + _e(found['reason']) if found['reason'] else ''}</dd>"
            f"<dt>trust</dt><dd>{_e(found['trust_state'] or '')}{' · ' + _e(found['failure_code']) if found['failure_code'] else ''}</dd>"
            f"<dt>generation</dt><dd class='mono'>{_e(found['generation'] or '')}</dd></dl>"
        )
        body = (
            f"<div class='muted'><a href='/retrieval'>← all searches</a></div>"
            f"<div class='card'><div class='names big'>{_e(found['query'])}</div>{facts}</div>"
            f"<h2 class='sec'>What came back · {len(found['hits'])}</h2>"
            f"<div class='card'><table class='grid'><tr><th>#</th><th>source</th><th>verdict</th><th>confidence</th></tr>{''.join(rows)}</table></div>"
        )
        return self._html(self._shell(
            title="RE-call · a search", active="retrieval", root=self.root, pending=0,
            eyebrow=f"05 · retrieval · {tenant}", heading="One search",
            lede="The memories offered for this task, in order, each with its verdict. Memos this dashboard holds link to their editor.",
            body=body,
        ))

    def _corpus_source_link(self, file: str, label: str | None = None) -> str:
        """A link to View 2 for `file` in the current corpus."""
        return f"<a href='/corpus/source?{_e(urlencode({'file': file}))}'>{_e(label or file)}</a>"

    def _corpus_source_page(self, file: str) -> Response:
        """View 2: one source file of the current corpus, read from the database."""
        from recall.dashboard import corpus as corpus_db

        title = "RE-call · a source in the corpus"
        if self.db is None:
            return self._not_connected(title, "graph", "A source in the corpus")
        tenant = self._current_tenant()
        if not file:
            return self._error(HTTPStatus.NOT_FOUND, "Which file? Open one from the corpus graph or a search.")
        try:
            found = corpus_db.source_detail(self.db, tenant, file)
        except dbq.DatabaseUnavailable as exc:
            return self._not_connected(title, "graph", "A source in the corpus", detail=str(exc))
        if found is None:
            return self._error(HTTPStatus.NOT_FOUND, f"No file {file!r} in the {tenant} corpus's active generation.")
        facts = _source_facts(found)
        supersession = self._source_supersession(found)
        links = self._source_links(found, tenant)
        entities = _source_entities(found)
        relations = self._source_relations(found)
        chunks = _source_chunks(found)
        body = (
            f"<div class='muted'>{links}</div>"
            f"<div class='card'><div class='names big'>{_e(found['file'])}</div>"
            f"<div class='facts'>{facts}</div>{supersession}</div>"
            f"<h2 class='sec'>Relations · {len(found['relations'])}</h2>{relations}"
            f"<h2 class='sec'>Names it mentions · {len(found['entities'])}</h2><ul class='plain cols'>{entities}</ul>"
            f"<h2 class='sec'>Chunks · {found['chunk_count']}</h2>{chunks}"
        )
        return self._html(
            self._shell(
                title=title, active="graph", root=self.root, pending=0,
                eyebrow=f"corpus · {tenant} · from the database", heading=PurePosixPath(found["file"]).name or found["file"],
                lede="One file as the corpus holds it: what replaces it, what it relates to, and the chunks search reads.",
                body=body,
            )
        )

    def _source_supersession(self, found: Mapping[str, Any]) -> str:
        """What replaces the file, what it replaces, and the claims that replace nothing."""
        lines: list[str] = []
        forgotten = set(found.get("supersedes_forgotten") or ())
        if found["superseded_by"] and found.get("superseded_by_forgotten"):
            lines.append(
                f"<p class='warn-text'>Superseded by <code>{_e(found['superseded_by'])}</code>, a forgotten memo: "
                "forgetting a memo keeps retired what it replaced, so search still marks this file superseded.</p>"
            )
        elif found["superseded_by"]:
            lines.append(f"<p class='warn-text'>Superseded by {self._corpus_source_link(found['superseded_by'])}: search marks this file superseded.</p>")
        if found["supersedes"]:
            lines.append("<p>Replaces " + ", ".join(
                f"<code>{_e(old)}</code> (forgotten)" if old in forgotten else self._corpus_source_link(old)
                for old in found["supersedes"]
            ) + ".</p>")
        if found["unresolved_claims"]:
            lines.append(
                "<p class='warn-text'>Declares <code>supersedes</code> on names that match several files in this corpus, "
                "so the claim replaces none of them: "
                + ", ".join(f"<code>{_e(name)}</code>" for name in found["unresolved_claims"]) + ".</p>"
            )
        return "".join(lines)

    def _source_links(self, found: Mapping[str, Any], tenant: str) -> str:
        # A path several roots hold names no single memo here: linking it would open another file.
        local = None if found.get("collided") else self._memo_for_source(found["source_uri"])
        return " · ".join(
            part for part in (
                f"<a href='/graph?{_e(urlencode({'corpus': tenant}))}#memo={_e(quote(found['file'], safe=''))}'>see it in the corpus graph</a>",
                f"<a href='/control/memo?{_e(urlencode({'source': found['source_uri']}))}'>how search used it</a>",
                f"<a href='/read?{_e(urlencode({'path': local}))}'>read the memo file</a>" if local else "",
            ) if part
        )

    def _source_relations(self, found: Mapping[str, Any]) -> str:
        def end(relation: Mapping[str, Any], side: str) -> str:
            name = relation[side]
            return self._corpus_source_link(name) if relation[f"{side}_kind"] == "file" else f"<code>{_e(name)}</code>"

        rows = "".join(
            f"<tr><td>{end(r, 'subject')}</td><td><span class='chip'>{_e(r['relation'])}</span> "
            f"<span class='muted'>{_e(r['status'])}</span></td><td>{end(r, 'object')}</td></tr>"
            for r in found["relations"]
        )
        html = f"<table class='grid'>{rows}</table>" if rows else "<p class='muted'>This file takes part in no authored relation.</p>"
        for label, names in (("Imports", found["imports"]), ("Imported by", found["imported_by"])):
            if names:
                items = "".join(f"<li>{self._corpus_source_link(name)}</li>" for name in names[:200])
                html += f"<h3>{label} · {len(names)}</h3><ul class='plain cols'>{items}</ul>"
        return html

    def _corpus_switch(self, corpus: str) -> str:
        """Links between the memo files' graph and each database corpus's graph."""
        names: list[str] = []
        if self.db is not None:
            try:
                names = [t["tenant"] for t in self._tenants() if t["generation"]]
            except dbq.DatabaseUnavailable:
                names = []
        if not names and not corpus:
            return ""
        # Every corpus while the list is short. A database can hold dozens of benchmark tenants, so
        # past the cap it keeps the main ones and the one shown, and names how many more there are.
        hidden = 0
        if len(names) > MAX_SWITCH_CORPORA:
            main = self._main_tenants()
            kept = [n for n in names if n in main or n == corpus]
            hidden = len(names) - len(kept)
            names = kept
        links = [f"<a href='/graph' class='{'on' if not corpus else ''}'>memo files</a>"] + [
            f"<a href='/graph?{_e(urlencode({'corpus': name}))}' class='{'on' if name == corpus else ''}'>{_e(self._label(name))}</a>"
            for name in self._ordered(names)
        ] + ([f"<a href='/overview' class='muted'>{hidden} more</a>"] if hidden else [])
        return f"<div class='corpus-switch'><span class='muted'>corpus</span> {' '.join(links)}</div>"

    def _graph_page(self, corpus: str = "") -> Response:
        if corpus and self.db is None:
            return self._not_connected("RE-call · corpus graph", "graph", "Corpus graph")
        kinds = [
            ("link", "imports and links" if corpus else "links", "<span class='sw link'></span>", True),
            ("supersedes", "supersedes", "<span class='sw supersedes' aria-hidden='true'></span>", True),
        ]
        kinds.append(("shares", "shared names", "<span class='sw shares'></span>", True) if corpus else ("pending", "pending", "<span class='sw pending'></span>", True))
        toggles = "".join(
            f"<label class='chip'><input type='checkbox' id='show-{key}' {'checked' if on else ''}>{swatch}{label}</label>"
            for key, label, swatch, on in (
                *kinds,
                ("hubs", "index pages", "", False),
                ("motion", "motion", "", True),
            )
        )
        legend = "".join(
            f"<span><i class='dot {state}'></i>{label}</span>"
            for state, label in (("current", "current"), ("superseded", "superseded"), ("expired", "expired"), ("pending", "pending review"))
        )
        lenses = "".join(
            f"<option value='{key}'>{label}</option>"
            for key, label in (("state", "state"), ("type", "type"), ("folder", "folder"), ("age", "age"), ("health", "health"))
        )
        body = (
            self._corpus_switch(corpus)
            + "<div class='toolbar'><div class='searchbox'><input type='search' id='search' placeholder='Filter graph by memo' aria-label='Filter graph by memo' aria-keyshortcuts='/' aria-describedby='graph-help'><kbd aria-hidden='true'>/</kbd></div>"
            f"{toggles}</div>"
            "<div class='toolbar lensbar'>"
            f"<label class='select'>colour by <select id='lens'>{lenses}</select></label>"
            "<label class='select'>focus <select id='focus'><option value='0'>whole memory</option>"
            "<option value='1'>1 hop around the selection</option><option value='2'>2 hops</option><option value='3'>3 hops</option></select></label>"
            f"<div class='legend' id='legend'>{legend}</div></div>"
            "<div id='counts' aria-live='polite'><span class='count-label'>loading the corpus…</span></div>"
            "<div id='chart-frame'><div class='chart-stage'><div class='chart-viewport'>"
            "<canvas id='chart' tabindex='0' aria-label='Interactive memory graph' aria-describedby='graph-help'"
            f" data-corpus='{_e(corpus)}'></canvas><div id='tip' hidden></div>"
            "<div class='graph-view' role='group' aria-label='Graph view'>"
            "<button type='button' id='zoom-out' aria-label='Zoom out' title='Zoom out'>−</button>"
            "<button type='button' id='zoom-in' aria-label='Zoom in' title='Zoom in'>+</button>"
            "<button type='button' id='fit' aria-label='Fit graph'>Fit</button></div></div>"
            "<div class='timebar'><button type='button' id='play' aria-label='Play the memory forward'>▶</button>"
            "<input type='range' id='time' min='0' max='0' value='0' aria-label='Show the memory as of a date'>"
            "<span id='time-label'>today</span></div></div>"
            "<aside id='panel' aria-label='Memory details' hidden></aside></div>"
            "<p class='graph-help muted' id='graph-help'>Drag to orbit, Shift + drag to pan, and scroll to zoom. "
            "Use two fingers to pan and pinch to zoom. Press / to focus search. With the graph focused, use arrow keys to pan and + or − to zoom. Search and press Enter to open a memory.</p>"
        )
        return self._html(
            self._shell(
                title="RE-call · " + (f"{corpus} graph" if corpus else "memory graph"), active="graph", root=self.root, pending=0,
                eyebrow=f"Database corpus · {corpus}" if corpus else "Memo files",
                heading="Corpus graph" if corpus else "Memory graph",
                lede=(
                    "Explore files, imports, and shared names in this corpus. Rust arrows point from a replacement to the file it supersedes."
                    if corpus else
                    "Explore memo links and revision history. Rust arrows point from a replacement to the memo it supersedes."
                ),
                body=body, main_class="graph-main", scripts="<script src='/static/graph.js' defer></script>",
            )
        )
