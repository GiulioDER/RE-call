"""The dashboard page answers only this machine and this session, and never renders memo text as markup.

Driven through `DashboardApp.handle`, the function the socket handler calls, so no port is opened.

Red proof, 2026-10-05, each mutation alone against `recall/dashboard/server.py`, failing for the stated
reason (JUnit XML), then restored; all six green after:
- S1 the Host check removed: `test_a_request_for_another_host_is_refused`, 303 instead of 403.
- S2 the session cookie not required: `test_the_printed_link_starts_a_session_and_nothing_else_does`,
  200 instead of 403.
- S3 the form token not checked: `test_a_post_without_the_form_token_writes_nothing`, 409 (the
  decision ran and was refused only by the digest) instead of 403.
- S4 `highlight` (now `response.py`) without escaping: `test_memo_and_report_text_is_escaped_never_rendered`, `<script>`
  in the page.
- S5 report details (now `review_pages.py`) without escaping: the same test, `<img` in the page.
- S6 the session cookie without HttpOnly: the session test, AssertionError on the cookie.
- S7 the CSP opened to `default-src *`: the escaping test, AssertionError on the header.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

import pytest

from recall.application import memo_review as review
from recall.dashboard.server import DashboardApp, highlight, security_headers
from recall.document import parse_document
from recall.frontmatter import supersedes_targets
from recall.stale_reports import StaleReportQueue, default_queue_path

PORT = 8765
HOST = {"Host": f"127.0.0.1:{PORT}"}
OLD_QUOTE = "it is still being prepared for PyPI"
NEW_QUOTE = "was published to PyPI on 2 September"


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.delenv("RECALL_SUPERSESSION_ARBITER", raising=False)
    (tmp_path / "old.md").write_text(f"<script>alert(1)</script> The release {OLD_QUOTE}.\n", encoding="utf-8")
    (tmp_path / "new.md").write_text(f"Release 0.12.0 {NEW_QUOTE}.\n", encoding="utf-8")
    with StaleReportQueue(default_queue_path(tmp_path)) as queue:
        queue.submit(
            tmp_path,
            stale_source="old.md",
            replacing_source="new.md",
            stale_quote=OLD_QUOTE,
            current_quote=NEW_QUOTE,
            client="mcp:acme",
            task="<img src=x onerror=alert(2)>",
            reported_at=datetime(2026, 10, 5, tzinfo=UTC),
        )
    return tmp_path


@pytest.fixture
def app(corpus: Path) -> DashboardApp:
    return DashboardApp(corpus, port=PORT, token="tok123")


def _signed(**extra: str) -> dict[str, str]:
    return {**HOST, "Authorization": "Bearer tok123", **extra}


def _claim(corpus: Path) -> str:
    (item,) = review.build_queue(corpus).items
    return item.claim


def _decision_fields(app: DashboardApp, corpus: Path, action: str) -> dict[str, str]:
    page = app.handle("GET", "/review?" + urlencode({"claim": _claim(corpus)}), _signed())
    assert page.status == 200
    form = page.body.decode().split(f"action='/{action}'>", 1)[1].split("</form>", 1)[0]
    return dict(re.findall(r"<input type='hidden' name='([^']+)' value='([^']*)'>", form))


def test_a_request_for_another_host_is_refused(app: DashboardApp) -> None:
    for host in ("evil.example:8765", "127.0.0.1:9999", ""):
        response = app.handle("GET", "/?token=tok123", {"Host": host})
        assert response.status == 403
        assert not any(name == "Set-Cookie" for name, _ in response.headers)


def test_the_printed_link_starts_a_session_and_nothing_else_does(app: DashboardApp) -> None:
    assert app.handle("GET", "/", HOST).status == 403
    assert app.handle("GET", "/?token=wrong", HOST).status == 403
    start = app.handle("GET", "/?token=tok123", HOST)
    assert start.status == 303
    headers = dict(start.headers)
    location = headers["Location"]
    assert location.startswith("/_session/") and location.endswith("/")
    assert "tok123" not in location
    assert app.handle("GET", location, HOST).status == 200
    assert app.handle("GET", "/", _signed()).status == 200


def test_dashboard_bootstrap_does_not_create_a_cross_port_bearer(app: DashboardApp) -> None:
    """At 65b7a791c an unrelated service could replay the issued cookie and receive a 200."""
    start = app.handle("GET", "/?token=tok123", HOST)
    headers = dict(start.headers)
    cookie = headers.get("Set-Cookie", "").split(";", 1)[0]
    replay = app.handle("GET", "/", {**HOST, "Cookie": cookie})
    assert replay.status == 403, "a sibling loopback service can replay the dashboard cookie"
    assert "Set-Cookie" not in headers
    location = headers["Location"]
    home = app.handle("GET", location, HOST)
    assert home.status == 200
    assert f"href='{location}graph'".encode() in home.body
    assert app.handle("GET", location + "api/graph.json", HOST).status == 200


def test_a_post_without_the_form_token_writes_nothing(app: DashboardApp, corpus: Path) -> None:
    form = urlencode({"claim": _claim(corpus), "reviewer": "giulio", "note": "ok", "digest": "x"}).encode()
    response = app.handle("POST", "/accept", _signed(), form)
    assert response.status == 403
    assert supersedes_targets(parse_document((corpus / "new.md").read_text(encoding="utf-8")).meta.get("supersedes")) == ()


def test_memo_and_report_text_is_escaped_never_rendered(app: DashboardApp, corpus: Path) -> None:
    page = app.handle("GET", "/review?" + urlencode({"claim": _claim(corpus)}), _signed()).body.decode()
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "<img" not in page and "&lt;img" in page
    assert f"<mark>{NEW_QUOTE}</mark>" in page
    assert "default-src 'none'" in dict(security_headers())["Content-Security-Policy"]


def test_accept_through_the_page_declares_the_edge(app: DashboardApp, corpus: Path) -> None:
    fields = _decision_fields(app, corpus, "accept")
    form = urlencode({**fields, "reviewer": "giulio", "note": "confirmed"}).encode()
    response = app.handle("POST", "/accept", _signed(), form)
    assert response.status == 303
    meta = parse_document((corpus / "new.md").read_text(encoding="utf-8")).meta
    assert list(supersedes_targets(meta.get("supersedes"))) == ["old.md"]


@pytest.mark.parametrize("action", ["accept", "reject"])
@pytest.mark.parametrize("memo", ["old.md", "new.md"])
def test_dashboard_refuses_a_decision_after_either_memo_changes(
    app: DashboardApp, corpus: Path, action: str, memo: str,
) -> None:
    """red_proofs.toml#dashboard-accept-omits-older-version and red_proofs.toml#dashboard-reject-omits-reviewed-versions"""
    fields = _decision_fields(app, corpus, action)
    path = corpus / memo
    path.write_text(path.read_text(encoding="utf-8") + "A subsequent edit.\n", encoding="utf-8")
    form = urlencode({**fields, "reviewer": "reviewer", "note": "decided after reading"}).encode()
    response = app.handle("POST", f"/{action}", _signed(), form)
    assert response.status == 409
    assert f"{memo} changed since you reviewed it".encode() in response.body
    assert _claim(corpus) == fields["claim"]
    assert not review.rejected_claims(corpus)
    assert b"supersedes:" not in (corpus / "new.md").read_bytes()


@pytest.mark.parametrize("action", ["accept", "reject"])
@pytest.mark.parametrize("missing", ["digest", "stale_digest"])
def test_dashboard_requires_both_review_digests(app: DashboardApp, corpus: Path, action: str, missing: str) -> None:
    """red_proofs.toml#dashboard-allows-an-incomplete-review-form"""
    fields = _decision_fields(app, corpus, action)
    fields.pop(missing, None)
    form = urlencode({**fields, "reviewer": "reviewer", "note": "decided after reading"}).encode()
    response = app.handle("POST", f"/{action}", _signed(), form)
    assert (response.status, b"Reload the review page" in response.body) == (409, True)
    assert _claim(corpus) == fields["claim"]


def test_dashboard_renders_the_snapshot_it_hashes(app: DashboardApp, corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#dashboard-renders-a-reread-memo"""
    path = corpus / "new.md"
    path.write_bytes(path.read_bytes() + b"First edition context.\n")
    original_read = Path.read_bytes
    changed = False

    def read_then_edit(file: Path) -> bytes:
        nonlocal changed
        raw = original_read(file)
        if file == path and not changed:
            changed = True
            file.write_bytes(raw.replace(b"First edition context.", b"Second edition context."))
        return raw

    monkeypatch.setattr(Path, "read_bytes", read_then_edit)
    page = app.handle("GET", "/review?" + urlencode({"claim": _claim(corpus)}), _signed())
    assert changed
    assert b"First edition context." in page.body and b"Second edition context." not in page.body


def test_highlight_escapes_around_the_mark() -> None:
    assert highlight("a <b> quoted   text here", "quoted text") == "a &lt;b&gt; <mark>quoted   text</mark> here"


def test_a_second_dashboard_cannot_share_a_port(tmp_path: Path) -> None:
    """Two dashboards on one port must not both listen: the second must fail to start.

    Measured 2026-10-07: on Windows, SO_REUSEADDR let a newer dashboard bind 8765 beside an older
    one, the OLD one answered, and a person saw pages from stale code with no error. Red proof that
    day, on Windows: with `_ExclusiveServer.allow_reuse_address = True` and the exclusive-use
    socket option removed, the second `serve` bound the busy port and this failed with `DID NOT
    RAISE OSError`. Restored, green. On Linux both versions refuse, so CI cannot show the red half.
    """
    import socket

    from recall.dashboard.server import serve

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    first = serve(DashboardApp(tmp_path, port=port, token="a"))
    try:
        with pytest.raises(OSError):
            second = serve(DashboardApp(tmp_path, port=port, token="b"))
            second.server_close()
    finally:
        first.server_close()
