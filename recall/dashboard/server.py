"""The HTTP side of `recall dashboard`: a local page, a person's decisions, nothing else.

Standard library only (`http.server`): a single-user page on this machine needs no framework, and
adding none keeps the package's dependencies where they are.

Safety, each enforced in `DashboardApp.handle` and each covered by a test:

* **This machine only.** The server binds 127.0.0.1, and a request whose `Host` header is not this
  server's own address is refused, which stops a web page elsewhere reaching it by DNS rebinding.
* **A person's decisions.** The printed launch token opens a browser session with an unguessable
  route prefix. Navigation keeps the prefix on this server, and responses suppress referrers.
  Every POST also requires a separate form secret. The only JSON route is read-only graph data.
* **Corpus text is data.** Every string from a memo, a report or a proposal is HTML-escaped before it
  is written. The only script is this package's own `static/graph.js`, which builds the page with
  `textContent`; the Content-Security-Policy allows no inline script and nothing from elsewhere.
* **The corpus database is read, never written.** The overview and retrieval pages open each
  connection with `default_transaction_read_only=on` (`recall.dashboard.db`), and the tenant a
  person picks must be a plain tenant id before it is queried or remembered in a cookie.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import socket
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

from recall import db_constants
from recall.dashboard import db as dbq
from recall.application import memo_review as review
from recall.frontmatter import encodable_name
from recall.dashboard.activity_health_pages import ActivityHealthPagesMixin
from recall.dashboard.activity_health_pages import MAX_ISSUES_LISTED  # noqa: F401  # re-exported: public names of this module
from recall.dashboard.config_page import ConfigPageMixin
from recall.dashboard.control_pages import ControlPagesMixin
from recall.dashboard.database_pages import DatabasePagesMixin
from recall.dashboard.database_pages import MAX_CHUNK_CHARS, MAX_COUNTED_SEARCHES, MAX_SWITCH_CORPORA  # noqa: F401  # re-exported: public names of this module
from recall.dashboard.db import DashboardDB
from recall.dashboard.home_page import HomePageMixin
from recall.dashboard.memo_pages import MemoPagesMixin
from recall.dashboard.response import Response, _e
from recall.dashboard.response import EXCERPT_CHARS, excerpt, highlight  # noqa: F401  # re-exported: public names of this module
from recall.dashboard.review_pages import MAX_MEMO_CHARS  # noqa: F401  # re-exported: public names of this module
from recall.dashboard.review_pages import ReviewPagesMixin
from recall.multimodal import MULTIMODAL_TENANT

REVIEWER_COOKIE = "recall_reviewer"
TENANT_COOKIE = "recall_tenant"
# Every other RE-call surface (the CLI, the MCP server, lite setup) opens `default`; so does this.
DEFAULT_TENANT = db_constants.DEFAULT_TENANT
TENANT_CACHE_SECONDS = 60
#: A PostgreSQL corpus graph is rebuilt at most this often: building one reads every corpus file,
#: about 2 s on the database host and 7 s over a tunnel for the memory tenant (measured 2026-10-08). A
#: forget or withdraw inside the active generation shows on it only once the entry expires.
CORPUS_GRAPH_CACHE_SECONDS = 300
#: At most this many corpus graphs are kept at once.
MAX_CACHED_CORPUS_GRAPHS = 8
# A tenant id as RE-call writes them; anything else in a query or cookie is ignored, never echoed.
TENANT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
# Labels for tenant names RE-call itself defines; a user's own tenants show by name unless pinned.
KNOWN_LABELS = {MULTIMODAL_TENANT: "multimodal"}
#: A failed tenant listing is remembered this long, so a role that can never list tenants (or a
#: database that is down) costs one connection attempt per interval rather than one per page.
TENANT_FAILURE_CACHE_SECONDS = 15
STATIC = Path(__file__).resolve().parent / "static"
_STATIC_FILES = {
    "/static/graph.js": ("graph.js", "text/javascript; charset=utf-8"),
    "/static/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/static/recall-logo.webp": ("recall-logo.webp", "image/webp"),
    "/static/geist.woff2": ("geist.woff2", "font/woff2"),
    "/static/geist-mono.woff2": ("geist-mono.woff2", "font/woff2"),
}
#: The pages a GET reaches by path. Each entry looks its method up on the app it is called with.
_PAGES: Mapping[str, Callable[[DashboardApp, Mapping[str, str], Mapping[str, str]], Response]] = {
    "/overview": lambda app, query, cookies: app._overview_page(),
    "/retrieval": lambda app, query, cookies: app._retrieval_page(query.get("q", "")),
    "/retrieval/event": lambda app, query, cookies: app._retrieval_event_page(query.get("id", "")),
    "/": lambda app, query, cookies: app._home_page(),
    "/queue": lambda app, query, cookies: app._queue_page(query.get("done")),
    "/control": lambda app, query, cookies: app._control_page(query.get("sort", "")),
    "/control/memo": lambda app, query, cookies: app._control_memo_page(query.get("source", "")),
    "/read": lambda app, query, cookies: app._read_page(query.get("path", "")),
    "/find": lambda app, query, cookies: app._find_page(query.get("q", "")),
    "/review": lambda app, query, cookies: app._review_page(query.get("claim", ""), cookies),
    "/activity": lambda app, query, cookies: app._activity_page(),
    "/health": lambda app, query, cookies: app._health_page(cookies),
    "/config": lambda app, query, cookies: app._config_page(query.get("all", "") == "1"),
    "/graph": lambda app, query, cookies: app._graph_page(app._corpus_param(query)),
    "/api/graph.json": lambda app, query, cookies: app._graph_json(app._corpus_param(query)),
    "/corpus/source": lambda app, query, cookies: app._corpus_source_page(query.get("file", "")),
    "/memo": lambda app, query, cookies: app._memo_page(
        query.get("path", ""), query.get("done"), cookies, query.get("add", "")
    ),
}
_FORMS = frozenset(
    ("/accept", "/reject", "/memo/preview", "/memo/apply", "/memo/undo", "/lint/dismiss", "/lint/restore")
)
_CSP = (
    "default-src 'none'; script-src 'self'; connect-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; "
    "img-src 'self' data:; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
)
_INTERNAL_URL = re.compile(rb"""(\b(?:href|src|action)=['"])/(?!/)""")


def parse_cookies(header: str) -> dict[str, str]:
    """Every `name=value` pair of a Cookie header; the first value of a name wins.

    Not `http.cookies.SimpleCookie`: it raises on a name it dislikes and drops the whole header at a
    key-only or space-holding cookie, and the browser sends this page every cookie any other app on
    127.0.0.1 set, whatever its port, so one of them would lock the person out.
    """
    found: dict[str, str] = {}
    for piece in header.split(";"):
        name, sep, value = piece.partition("=")
        name = name.strip()
        if sep and name and name not in found:
            value = value.strip()
            found[name] = value[1:-1] if len(value) >= 2 and value[0] == value[-1] == '"' else value
    return found


def _set_cookie(name: str, value: str) -> tuple[str, str]:
    """A Set-Cookie header for a page preference: percent-encoded, so any name is a valid Latin-1 header."""
    return ("Set-Cookie", f"{name}={quote(value, safe='')}; SameSite=Strict; Path=/")


# The look follows RE-call's site: a green-black ground, warm cream ink, one amber signal, and
# monospace labels set like an instrument panel. Local fonts only: the page loads nothing from
# the network, which suits a viewer of private memory and keeps the policy above strict.
def _shell(*, title: str, active: str, root: Path, pending: int, eyebrow: str, heading: str, lede: str, body: str, main_class: str = "", scripts: str = "", top: str = "") -> bytes:
    badge = f"<span class='badge'>{pending}</span>" if pending else ""
    groups = (
        ("", (("/", "home", "⌂", "Home", ""),)),
        ("Your memo files", (
            ("/queue", "queue", "↯", "Review queue", badge),
            ("/graph", "graph", "⁘", "Memory graph", ""),
            ("/health", "health", "✚", "Memory health", ""),
            ("/activity", "activity", "≋", "Activity", ""),
        )),
        ("How memory is used", (
            ("/retrieval", "retrieval", "⇄", "Searches", ""),
            ("/control", "control", "◉", "Control", ""),
            ("/overview", "overview", "◎", "Corpus status", ""),
        )),
        ("System", (
            ("/config", "config", "⚙", "Configuration", ""),
        )),
    )
    links = "".join(
        (f"<span class='navlabel'>{_e(label)}</span>" if label else "")
        + "".join(
            f"<a href='{href}'" + (" class='on' aria-current='page'" if key == active else "")
            + f"><span class='glyph' aria-hidden='true'>{glyph}</span>{name}{extra}</a>"
            for href, key, glyph, name, extra in items
        )
        for label, items in groups
    )
    page = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{_e(title)}</title><link rel='stylesheet' href='/static/dashboard.css'>"
        "<link rel='icon' type='image/webp' href='/static/recall-logo.webp'></head><body>"
        "<a class='skip' href='#main'>Skip to content</a><div class='shell'>"
        "<aside class='side'><header><a class='brand' href='/'>"
        "<b>RE-Call</b></a></header>"
        f"<nav aria-label='Dashboard'>{links}</nav>"
        f"<div class='foot'><span class='live'>local only</span><code>{_e(root)}</code></div></aside>"
        f"<main id='main' tabindex='-1' class='{main_class}'>{top}<header class='head'><div><span class='eyebrow'>{_e(eyebrow)}</span>"
        f"<h1>{_e(heading)}</h1><p>{_e(lede)}</p></div></header>{body}</main></div>{scripts}</body></html>"
    )
    return page.encode("utf-8")


class DashboardApp(
    DatabasePagesMixin, MemoPagesMixin, HomePageMixin, ControlPagesMixin, ReviewPagesMixin,
    ActivityHealthPagesMixin, ConfigPageMixin,
):
    """Routing, authentication and rendering, independent of the socket so tests can drive it."""

    def __init__(
        self,
        root: Path,
        *,
        port: int,
        token: str | None = None,
        db: DashboardDB | None = None,
        reports_tenants: tuple[str, ...] = (DEFAULT_TENANT,),
        project_root: Path | None = None,
        config_host: str = "",
        config_command: str = "",
        default_tenant: str = DEFAULT_TENANT,
        recover_lite_tenant: bool = False,
        auto_reports_tenant: bool = False,
        pinned_tenants: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.root = root.resolve()
        # Where the configuration page looks for registered MCP servers (the client keys them by
        # the directory a session starts in), and the remote host whose server configuration it
        # reports, redacted there. See `recall.dashboard.config`.
        self.project_root = (project_root or Path.cwd()).resolve()
        self.config_host = config_host
        self.config_command = config_command
        # The tenant a page shows when none is chosen: `default`, as everywhere in RE-call, the file's
        # own tenant for a lite store, which holds exactly one.
        self.default_tenant = default_tenant
        self._recover_lite_tenant = recover_lite_tenant
        self._auto_reports_tenant = auto_reports_tenant
        # The tenants the person running this dashboard named as their main ones, in their order,
        # with a label each (`--tenants`, `RECALL_DASHBOARD_TENANTS`). Nothing else is ever listed
        # as missing: a tenant that is not in the database is simply not shown.
        self.pinned_tenants = tuple(pinned_tenants)
        self._labels = {**KNOWN_LABELS, **dict(self.pinned_tenants)}
        self.port = port
        self.token = token or secrets.token_urlsafe(32)
        # Browser cookies are shared across ports. Authenticate navigation with an unguessable
        # path and keep the independent form secret for mutations.
        self._session_path = "/_session/" + secrets.token_urlsafe(32)
        self.csrf = secrets.token_urlsafe(32)
        self.db = db
        # The tenants whose agent reports belong to this folder's review queue; a report filed in
        # any other tenant is never shown here, whatever memo names it carries.
        self.reports_tenants = tuple(reports_tenants)
        self._hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:  # a browser leaves the default port out of Host
            self._hosts |= {"127.0.0.1", "localhost"}
        self._tenant_cookie = f"{TENANT_COOKIE}_{port}"
        self._reviewer_cookie = f"{REVIEWER_COOKIE}_{port}"
        # Per request, so concurrent requests on the threading server never share a tenant.
        self._request = threading.local()
        self._tenant_cache: tuple[float, list[dict[str, Any]], object] | None = None
        self._tenant_failure: tuple[float, dbq.DatabaseUnavailable] | None = None
        self._tenant_lock = threading.Lock()
        self._corpus_graphs: dict[str, tuple[float, bytes]] = {}
        self._corpus_graph_lock = threading.Lock()
        # One build per corpus at a time: a build reads the whole corpus, and a reload or a second
        # tab during one would otherwise start another on its own connection.
        self._corpus_graph_builds: dict[str, threading.Lock] = {}

    # ------------------------------------------------------------------ tenants (database)

    def _resolve_pending_lite_tenant(self) -> None:
        """Recover a file unavailable at startup without widening an explicit report scope."""
        if not self._recover_lite_tenant or self.db is None or not self.db.lite:
            return
        from recall.dashboard.lite_db import file_tenant

        with self._tenant_lock:
            if not self._recover_lite_tenant:
                return
            try:
                tenant = file_tenant(self.db.dsn)
            except dbq.DatabaseUnavailable:
                return
            if not tenant:
                return
            self.default_tenant = tenant
            if self._auto_reports_tenant:
                self.reports_tenants = (tenant,)
            self._tenant_cache = None
            self._tenant_failure = None
            self._recover_lite_tenant = False

    def _current_tenant(self) -> str:
        return getattr(self._request, "tenant", "") or self.default_tenant

    def _tenants(self) -> list[dict[str, Any]]:
        """Every tenant, cached for a minute: counting chunks for each one takes seconds."""
        if self.db is None:
            return []
        with self._tenant_lock:
            lite_path = None
            stamp = None
            if self.db.lite:
                from recall.dashboard.lite_db import _corpus_stamp, store_path

                lite_path = store_path(self.db.dsn).resolve()
                stamp = _corpus_stamp(lite_path)
            if (
                self._tenant_cache and time.monotonic() - self._tenant_cache[0] < TENANT_CACHE_SECONDS
                and (lite_path is None or (stamp is not None and stamp == self._tenant_cache[2]))
            ):
                return self._tenant_cache[1]
            if self._tenant_failure and time.monotonic() - self._tenant_failure[0] < TENANT_FAILURE_CACHE_SECONDS:
                # A fresh exception each time: re-raising one instance grows its traceback per request.
                raise dbq.DatabaseUnavailable(str(self._tenant_failure[1]))
            try:
                found = dbq.tenants(self.db)
            except dbq.DatabaseUnavailable as exc:
                self._tenant_failure = (time.monotonic(), exc)
                raise
            self._tenant_failure = None
            if lite_path is None or (stamp is not None and stamp == _corpus_stamp(lite_path)):
                self._tenant_cache = (time.monotonic(), found, stamp)
            else:
                self._tenant_cache = None
            return found

    def _label(self, tenant: str) -> str:
        return self._labels.get(tenant, tenant)

    def _main_tenants(self) -> list[str]:
        """The pinned tenants, in their order, then the default one if it is not among them."""
        main = [name for name, _ in self.pinned_tenants]
        return main if self.default_tenant in main else [*main, self.default_tenant]

    def _ordered(self, names: list[str]) -> list[str]:
        main = self._main_tenants()
        return sorted(names, key=lambda n: (main.index(n) if n in main else len(main), n))

    def _tenant_picker(self) -> str:
        if self.db is None:
            return "<span class='pill muted' title='Start with --db-dsn-file to read the corpus database.'>no corpus database</span>"
        current = self._current_tenant()
        path = getattr(self._request, "path", "/overview") or "/overview"
        # A search or a memory's usage belongs to one corpus, so switching drops back to the list;
        # every other page keeps what it shows (a memo, a claim, a filter) and changes the corpus.
        corpus_scoped = {"/retrieval/event": "/retrieval", "/control/memo": "/control", "/corpus/source": "/overview"}
        keep = {} if path in corpus_scoped else {k: v for k, v in getattr(self._request, "query", {}).items() if k not in ("tenant", "done")}
        path = corpus_scoped.get(path, path)
        try:
            # Only ids this page will accept when picked; another one would silently show the default.
            names = [t["tenant"] for t in self._tenants() if t["generation"] and TENANT_NAME.fullmatch(t["tenant"])]
        except dbq.DatabaseUnavailable:
            return "<span class='pill warn-text'>corpus database unreachable</span>"

        def link(name: str, label: str) -> str:
            caption = f"{_e(label)} <span class='muted'>{_e(name)}</span>" if label != name else _e(name)
            return f"<a href='{_e(path)}?{_e(urlencode({**keep, 'tenant': name}))}' class='{'on' if name == current else ''}'>{caption}</a>"

        pinned = {name for name, _ in self.pinned_tenants}
        main_names = self._main_tenants()
        main = [
            link(name, self._label(name)) if name in names
            # Only a tenant the user named is reported missing; the default one is just left out.
            else f"<span class='absent' title='{_e(name)} has no active generation in this database.'>{_e(self._label(name))} <span class='muted'>not built</span></span>"
            for name in main_names
            if name in names or name in pinned
        ]
        rest = [link(name, self._label(name)) for name in self._ordered([n for n in names if n not in main_names])]
        heading = "other tenants" if main else "tenants"
        others = f"<span class='eyebrow sub'>{heading} · {len(rest)}</span>{''.join(rest)}" if rest else ""
        label = self._label(current)
        return (
            f"<details class='tenantpick'><summary title='Which corpus the search pages read'>corpus <b>{_e(label)}</b> ▾</summary>"
            f"<div class='tenantlist'>{''.join(main)}{others}</div></details>"
        )

    def _topbar(self) -> str:
        found = _e(getattr(self._request, "find", ""))
        return (
            "<div class='topbar'><form class='find' method='get' action='/find' role='search'>"
            f"<input type='search' name='q' value='{found}' placeholder='Find a memo by name or words in it' aria-label='Find a memo'>"
            "<button type='submit'>Find</button></form>"
            f"{self._tenant_picker()}</div>"
        )

    def _shell(self, **page: Any) -> bytes:
        return _shell(top=self._topbar(), **page)

    # ------------------------------------------------------------------ the review queue

    def _database_reports(self) -> list[dict[str, Any]]:
        assert self.db is not None
        return dbq.stale_reports(self.db, self.reports_tenants)

    def _reports_source(self) -> Callable[[], list[dict[str, Any]]] | None:
        """Agent reports recorded in the corpus database, when one is connected."""
        return self._database_reports if self.db is not None else None

    def _queue(self) -> review.Queue:
        return review.build_queue(self.root, database_reports=self._reports_source())

    # ------------------------------------------------------------------ entry point

    def _authorize_request(
        self, method: str, target: str, headers: Mapping[str, str],
    ) -> Response | tuple[str, dict[str, str], bool]:
        host = headers.get("Host") or headers.get("host") or ""
        if host not in self._hosts:
            return _bare_error(HTTPStatus.FORBIDDEN, "This page only answers on this machine's own address.")
        try:
            url = urlsplit(target)
        except ValueError:
            return _bare_error(HTTPStatus.BAD_REQUEST, "Invalid request URL.")
        query = {k: v[0] for k, v in parse_qs(url.query).items()}

        if method == "GET" and url.path == "/" and "token" in query:
            if not self._same_token(query["token"]):
                return _bare_error(HTTPStatus.FORBIDDEN, "That link is not this session's. Use the one `recall dashboard` printed.")
            rest = {k: v for k, v in query.items() if k != "token"}
            location = self._session_path + "/" + (("?" + urlencode(rest)) if rest else "")
            return Response(
                HTTPStatus.SEE_OTHER,
                b"",
                (("Location", location),),
            )
        browser_session = url.path.startswith(self._session_path + "/")
        scheme, _, bearer = (headers.get("Authorization") or headers.get("authorization") or "").partition(" ")
        if not browser_session and not (scheme.lower() == "bearer" and self._same_token(bearer)):
            return _bare_error(HTTPStatus.FORBIDDEN, "Open the link `recall dashboard` printed to start a session.")
        path = url.path.removeprefix(self._session_path) if browser_session else url.path
        return path, query, browser_session

    def handle(self, method: str, target: str, headers: Mapping[str, str], body: bytes = b"") -> Response:
        request = self._authorize_request(method, target, headers)
        if isinstance(request, Response):
            return request
        path, query, browser_session = request
        cookies = parse_cookies(headers.get("Cookie") or headers.get("cookie") or "")
        self._resolve_pending_lite_tenant()
        chosen = query.get("tenant", "")
        chosen = chosen if TENANT_NAME.fullmatch(chosen) else ""
        # Only this port's: a plain `recall_tenant` was written by older dashboards on any port.
        remembered = unquote(cookies.get(self._tenant_cookie, ""))
        remembered = remembered if TENANT_NAME.fullmatch(remembered) else ""
        if getattr(self.db, "lite", False):
            remembered = ""  # one tenant per file; a cookie from another dashboard on this port would hide it
        self._request.tenant = chosen or remembered or self.default_tenant
        self._request.path = path
        self._request.query = dict(query)
        self._request.memo_names = None
        self._request.find = query.get("q", "") if path == "/find" else ""
        response = self._route(method, path, query, cookies, body)
        if chosen:
            response = Response(response.status, response.body, response.headers + (_set_cookie(self._tenant_cookie, chosen),))
        if browser_session:
            response_headers = tuple(
                (name, self._session_path + value if name == "Location" and value.startswith("/") else value)
                for name, value in response.headers
            )
            page = response.body
            if dict(response.headers).get("Content-Type", "").startswith("text/html"):
                prefix = self._session_path.encode("ascii")
                page = _INTERNAL_URL.sub(lambda match: match[1] + prefix + b"/", page)
            return Response(response.status, page, response_headers)
        return response

    def _reviewer(self, cookies: Mapping[str, str]) -> str:
        """The name the person last decided under, for prefilling; read back from its encoded form."""
        return unquote(cookies.get(self._reviewer_cookie, cookies.get(REVIEWER_COOKIE, "")))

    def _reviewer_header(self, name: str) -> tuple[str, str]:
        # Built only after the decision is written, so it must never fail: a name outside Latin-1
        # sent raw made http.server raise while sending headers, and the write looked lost.
        return _set_cookie(self._reviewer_cookie, name.strip())

    def _same_token(self, value: str) -> bool:
        # compare_digest raises TypeError on a str holding non-ASCII, which a query value or a
        # cookie tossed from another localhost port can carry; bytes compare without raising.
        return secrets.compare_digest(value.encode("utf-8", "surrogatepass"), self.token.encode("utf-8"))

    def _route(self, method: str, path: str, query: Mapping[str, str], cookies: Mapping[str, str], body: bytes) -> Response:
        # `path` is the request path `handle` already split off: it carries no query to split again.
        if method == "GET" and (page := _PAGES.get(path)) is not None:
            return page(self, query, cookies)
        if method == "GET" and path in _STATIC_FILES:
            name, kind = _STATIC_FILES[path]
            return Response(HTTPStatus.OK, (STATIC / name).read_bytes(), (("Content-Type", kind),))
        if method == "POST" and path in _FORMS:
            return self._submit(path, body)
        return self._error(HTTPStatus.NOT_FOUND, "No such page.")

    def _submit(self, path: str, body: bytes) -> Response:
        """Act on a form, once its secret shows that it came from this page."""
        fields = parse_qs(body.decode("utf-8", "replace"), keep_blank_values=True)
        form = {k: v[0] for k, v in fields.items()}
        if not secrets.compare_digest(form.get("csrf", "").encode("utf-8", "surrogatepass"), self.csrf.encode("ascii")):
            return self._error(HTTPStatus.FORBIDDEN, "This form did not come from this page.")
        if path.startswith("/memo/"):
            return self._memo_action(path[len("/memo/"):], form, fields.get("remove", []))
        if path.startswith("/lint/"):
            return self._lint_action(path[len("/lint/"):], form)
        return self._decide(path[1:], form)

    def _memo_names(self) -> list[str]:
        return [encodable_name(p.relative_to(self.root).as_posix()) for p in review.memo_files(self.root)]

    def _memo_link(self, name: str | None) -> str:
        if not name:
            return ""
        return f"<a href='/read?{_e(urlencode({'path': name}))}'>{_e(name)}</a>"

    # ------------------------------------------------------------------ database pages (read-only)

    def _corpus_param(self, query: Mapping[str, str]) -> str:
        """The configured Lite tenant or a database tenant slug, else the memo files."""
        value = query.get("corpus", "")
        if self.db is not None and self.db.lite and value == self.default_tenant:
            return value
        return value if TENANT_NAME.fullmatch(value) else ""

    def _graph_json(self, corpus: str) -> Response:
        headers = (("Content-Type", "application/json; charset=utf-8"),)
        if not corpus:
            from recall.dashboard.graph import build_graph

            payload = build_graph(self.root, database_reports=self._reports_source())
            return Response(HTTPStatus.OK, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers)
        if self.db is None:
            return Response(HTTPStatus.SERVICE_UNAVAILABLE, b'{"error": "no corpus database is configured"}', headers)
        from recall.dashboard import corpus as corpus_db

        lite = self.db.lite

        def fresh() -> bytes | None:
            if lite:
                return None  # The Lite reader validates its projection against the current rows.
            with self._corpus_graph_lock:
                cached = self._corpus_graphs.get(corpus)
                if cached and time.monotonic() - cached[0] < CORPUS_GRAPH_CACHE_SECONDS:
                    return cached[1]
                return None

        cached = fresh()
        if cached is not None:
            return Response(HTTPStatus.OK, cached, headers)
        with self._corpus_graph_lock:
            build = self._corpus_graph_builds.setdefault(corpus, threading.Lock())
        with build:
            cached = fresh()  # built by the request this one waited for
            if cached is not None:
                return Response(HTTPStatus.OK, cached, headers)
            try:
                payload = corpus_db.corpus_graph(self.db, corpus)
            except dbq.DatabaseUnavailable as exc:
                return Response(HTTPStatus.SERVICE_UNAVAILABLE, json.dumps({"error": str(exc)}).encode("utf-8"), headers)
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            if lite or getattr(payload, "time_sensitive", False):
                return Response(HTTPStatus.OK, body, headers)
            with self._corpus_graph_lock:
                now = time.monotonic()
                # Expired bodies are dropped and the cache is bounded: a body can be megabytes.
                for stale in [k for k, (at, _) in self._corpus_graphs.items() if now - at >= CORPUS_GRAPH_CACHE_SECONDS]:
                    del self._corpus_graphs[stale]
                while len(self._corpus_graphs) >= MAX_CACHED_CORPUS_GRAPHS:
                    oldest = min(self._corpus_graphs, key=lambda k: self._corpus_graphs[k][0])
                    del self._corpus_graphs[oldest]
                self._corpus_graphs[corpus] = (now, body)
        return Response(HTTPStatus.OK, body, headers)

    # ------------------------------------------------------------------ helpers

    def _html(self, body: bytes, status: int = HTTPStatus.OK) -> Response:
        return Response(status, body, (("Content-Type", "text/html; charset=utf-8"),))

    def _error(self, status: int, message: str) -> Response:
        page = self._shell(
            title="RE-call dashboard", active="", root=self.root, pending=0, eyebrow="dashboard",
            heading="Not available", lede="", body=f"<div class='card error'>{_e(message)}</div><p class='muted'><a href='/'>Go home</a></p>",
        )
        return self._html(page, status)


def _bare_error(status: int, message: str) -> Response:
    """A bare error page: no shell, so no memo root and no tenant list.

    Used for refusals sent before the session is known and for the handler's 500 fallback, whose
    message carries the exception's type and first line (sent only after the Host check).

    A DNS-rebinding page can read this body, and so can any local process without the token, so it
    carries only the message it is given and makes no database call.
    """
    body = f"<!doctype html><meta charset='utf-8'><title>RE-call dashboard</title><p>{_e(message)}</p>"
    return Response(status, body.encode("utf-8"), (("Content-Type", "text/html; charset=utf-8"),))


def security_headers() -> tuple[tuple[str, str], ...]:
    return (
        ("Content-Security-Policy", _CSP),
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "no-referrer"),
        ("Cache-Control", "no-store"),
    )


MAX_REQUEST_BODY_BYTES = 1_000_000
REQUEST_IO_TIMEOUT_SECONDS = 10.0
MAX_CONCURRENT_REQUESTS = 16


def serve(app: DashboardApp) -> ThreadingHTTPServer:
    """A server bound to 127.0.0.1 that hands every request to `app`."""

    class Handler(BaseHTTPRequestHandler):
        timeout = REQUEST_IO_TIMEOUT_SECONDS
        _read_deadline: threading.Timer | None = None
        _read_expired = False

        def handle_one_request(self) -> None:
            self._read_expired = False
            deadline = threading.Timer(REQUEST_IO_TIMEOUT_SECONDS, self._expire_request_read)
            self._read_deadline = deadline
            deadline.start()
            try:
                super().handle_one_request()
            finally:
                deadline.cancel()
                self._read_deadline = None

        def _expire_request_read(self) -> None:
            self._read_expired = True
            try:
                self.connection.shutdown(socket.SHUT_RD)
            except OSError:
                pass  # Already closed by the handler.

        def _body_length(self) -> int:
            try:
                return int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return -1

        def parse_request(self) -> bool:
            if not super().parse_request():
                return False
            if self._read_expired:
                self.close_connection = True
                return False
            if self.command in ("GET", "POST") and 0 < self._body_length() <= MAX_REQUEST_BODY_BYTES:
                request = app._authorize_request(self.command, self.path, dict(self.headers.items()))
                if isinstance(request, Response):
                    self.close_connection = True
                    self._send(request)
                    return False
            return True

        def _respond(self, method: str) -> None:
            length = self._body_length()
            if length < 0 or length > MAX_REQUEST_BODY_BYTES:
                self.close_connection = True
                status = HTTPStatus.BAD_REQUEST if length < 0 else HTTPStatus.REQUEST_ENTITY_TOO_LARGE
                response = Response(status, b"Invalid request body length.", ())
            else:
                body = self.rfile.read(length) if length else b""
                if self._read_deadline is not None:
                    self._read_deadline.cancel()
                if self._read_expired or len(body) != length:
                    self.close_connection = True
                    return
                try:
                    response = app.handle(method, self.path, dict(self.headers.items()), body)
                except Exception as exc:  # noqa: BLE001  # BROAD-CATCH: error-translation; a page that raises must still answer
                    # Without this the connection drops with no response and the person sees
                    # nothing; the traceback still goes to stderr through socketserver's handler.
                    self.server.handle_error(self.request, self.client_address)
                    first = str(exc).splitlines()[0] if str(exc) else ""
                    response = _bare_error(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        f"The dashboard could not build this page: {type(exc).__name__}: {first}",
                    )
            self._send(response)

        def _send(self, response: Response) -> None:
            self.send_response(response.status)
            for name, value in response.headers + security_headers():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(response.body)))
            self.end_headers()
            self.wfile.write(response.body)

        def do_GET(self) -> None:  # noqa: N802  # http.server's name
            self._respond("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._respond("POST")

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # request lines would carry the token on the first visit

    return _ExclusiveServer(("127.0.0.1", app.port), Handler)


class _ExclusiveServer(ThreadingHTTPServer):
    """A server that refuses a port another process is already listening on.

    `http.server` sets SO_REUSEADDR, which on Windows lets a second process bind a port that is
    still being served. Measured 2026-10-07: a dashboard started at 18:08 and a newer one started at
    21:20 both listened on 8765, the OLD one answered, and a person saw a page from code three hours
    stale with no error anywhere. On Windows the socket asks for exclusive use instead; elsewhere
    SO_REUSEADDR only skips TIME_WAIT and already refuses a live listener, so it is kept.
    """

    allow_reuse_address = os.name != "nt"

    def __init__(
        self, server_address: tuple[str, int], request_handler: type[BaseHTTPRequestHandler],
        bind_and_activate: bool = True,
    ) -> None:
        self._request_slots = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
        super().__init__(server_address, request_handler, bind_and_activate)

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: tuple[str, int],
    ) -> None:
        if not self._request_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._request_slots.release()
            raise

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: tuple[str, int],
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()
