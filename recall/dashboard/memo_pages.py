"""Dashboard memo reading, finding, and editing pages."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

from recall.confinement import anchored as _anchored
from recall.confinement import confined, within
from recall.application import memo_edit as edit
from recall.application import memo_review as review
from recall.dashboard.response import Response, _e
from recall.document import parse_document
from recall.frontmatter import supersedes_key
from recall.truth_extraction.types import STATUS_VOCABULARY


MAX_LINKS_LISTED = 40
MAX_FIND_HITS = 60
#: How much of the memo the Find page shows before and after a match.
FIND_SNIPPET_BEFORE = 80
FIND_SNIPPET_AFTER = 160


_KIND_LABELS = {
    "project": "project fact", "feedback": "how to work", "reference": "pointer to elsewhere", "user": "about the user",
}


@dataclass(frozen=True)
class _Relations:
    """The memos one memo is joined to in the graph, each list by name."""

    replaced_by: list[str]
    replaces: list[str]
    linked_from: list[str]
    links_to: list[str]
    indexed_in: list[str]

    @classmethod
    def of(cls, name: str, graph: Mapping[str, Any]) -> _Relations:
        hubs = {n["id"] for n in graph["nodes"] if n.get("hub")}

        def sources(kind: str) -> set[str]:
            return {e["source"] for e in graph["edges"] if e["kind"] == kind and e["target"] == name}

        def targets(kind: str) -> list[str]:
            return sorted({e["target"] for e in graph["edges"] if e["kind"] == kind and e["source"] == name})

        linking = sources("link")
        return cls(
            replaced_by=sorted(sources("supersedes")), replaces=targets("supersedes"),
            linked_from=sorted(linking - hubs), links_to=targets("link"), indexed_in=sorted(linking & hubs),
        )


def _link_resolver(root: Path, name: str, names: Collection[str]) -> Callable[[str], str | None]:
    """How a link in the memo `name` finds another memo: by its path from there, else by a file name
    only one memo has."""
    by_key: dict[str, list[str]] = {}
    for other in names:
        by_key.setdefault(supersedes_key(Path(other).name), []).append(other)

    def resolve(target: str) -> str | None:
        text = target.strip()
        if not text or "://" in text:
            return None
        if not _anchored(text):
            candidate = within(root, root / Path(name).parent / text)
            if candidate is not None and candidate.relative_to(root).as_posix() in names:
                return candidate.relative_to(root).as_posix()
        found = by_key.get(supersedes_key(Path(text).name), [])
        return found[0] if len(found) == 1 else None

    return resolve


def _meta_line(node: Mapping[str, Any]) -> str:
    facts = [("dated", node.get("born") or "")]
    if node.get("valid_from") or node.get("valid_until"):
        facts.append(("valid", f"{node.get('valid_from') or 'from the start'} to {node.get('valid_until') or 'now'}"))
    if node.get("type"):
        facts.append(("kind", _KIND_LABELS.get(node["type"], node["type"])))
    return " · ".join(f"<span><span class='eyebrow'>{_e(k)}</span> {_e(v)}</span>" for k, v in facts if v)


def _reader_heading(name: str, title: str) -> str:
    """Format the title as a heading when it matches the file stem."""
    if title != Path(name).stem:
        return title
    words = title.replace("_", " ").replace("-", " ").strip()
    return words[:1].upper() + words[1:]


class MemoPagesMixin:
    if TYPE_CHECKING:
        root: Path
        csrf: str

        def _shell(self, **page: Any) -> bytes: ...
        def _html(self, body: bytes, status: int = HTTPStatus.OK) -> Response: ...
        def _error(self, status: int, message: str) -> Response: ...
        def _memo_link(self, name: str | None) -> str: ...
        def _memo_names(self) -> list[str]: ...
        def _reviewer(self, cookies: Mapping[str, str]) -> str: ...
        def _reviewer_header(self, name: str) -> tuple[str, str]: ...

    def _read_page(self, name: str) -> Response:
        from recall.dashboard.graph import build_graph
        from recall.dashboard.markdown import render

        try:
            path = confined(self.root, name)
            if path is None or not path.is_file():
                return self._error(HTTPStatus.NOT_FOUND, "No memo by that name in this folder.")
        except (OSError, RuntimeError):
            return self._error(HTTPStatus.NOT_FOUND, "No memo by that name in this folder.")
        graph = build_graph(self.root, include_queue=False, lint=False)
        unreadable = {issue["file"]: issue["message"] for issue in graph["unreadable"]}
        node = next((n for n in graph["nodes"] if n["id"] == name), None)
        if node is None:
            if name in unreadable:
                return self._error(HTTPStatus.NOT_FOUND, f"That memo cannot be read: {unreadable[name]}")
            return self._error(HTTPStatus.NOT_FOUND, "No memo by that name in this folder.")
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            return self._error(HTTPStatus.NOT_FOUND, f"That memo cannot be read: {exc}")
        relations = _Relations.of(name, graph)
        resolve = _link_resolver(self.root, name, {*unreadable, *(n["id"] for n in graph["nodes"])})
        article = render(parse_document(raw).human_body, resolve, skip_title=node["title"])
        body = (
            f"<div class='reader-meta'>{_meta_line(node)}</div>{self._reader_banners(node, relations)}"
            f"<div class='reader'><article class='card prose'>{article or '<p class=muted>This memo has no text.</p>'}</article>"
            f"<aside>{self._reader_side(name, relations)}"
            f"<p class='muted small'>File: <code>{_e(name)}</code>. To change the text itself, edit the file in your editor; this page only reads it.</p></aside></div>"
        )
        heading = _reader_heading(name, node["title"])
        return self._html(self._shell(
            title=f"RE-call · {heading}", active="", root=self.root, pending=0,
            eyebrow="memo", heading=heading, lede=node["description"] or "", body=body,
        ))

    def _reader_banners(self, node: Mapping[str, Any], relations: _Relations) -> str:
        banners = []
        if relations.replaced_by:
            newer = ", ".join(self._memo_link(n) for n in relations.replaced_by)
            banners.append(f"<div class='card banner tone-warn'><b>Another memo declares a replacement.</b> {newer} declares that it supersedes this file. These are the files on disk; search also depends on validity dates and the indexed corpus.</div>")
        if node["state"] == "expired":
            banners.append(f"<div class='card banner tone-warn'><b>This memo has expired.</b> It was valid until {_e(node['valid_until'])}.</div>")
        if relations.replaces:
            older = ", ".join(self._memo_link(n) for n in relations.replaces)
            banners.append(f"<div class='card banner tone-quiet'>It replaces {older}.</div>")
        return "".join(banners)

    def _link_list(self, title: str, items: list[str], note: str = "") -> str:
        if not items:
            return ""
        shown = "".join(f"<li>{self._memo_link(n)}</li>" for n in items[:MAX_LINKS_LISTED])
        more = f"<li class='muted'>and {len(items) - MAX_LINKS_LISTED} more</li>" if len(items) > MAX_LINKS_LISTED else ""
        return f"<div class='card'><span class='eyebrow'>{_e(title)}</span>{f'<p class=muted>{_e(note)}</p>' if note else ''}<ul class='plain'>{shown}{more}</ul></div>"

    def _reader_side(self, name: str, relations: _Relations) -> str:
        side = (
            self._link_list("linked from", relations.linked_from, "Memos that point at this one while explaining something.")
            + self._link_list("links to", relations.links_to)
            + self._link_list("listed in", relations.indexed_in, "Index pages.")
        ) or "<div class='card muted'>The graph shows no link between this memo and another.</div>"
        return (
            f"{side}<div class='actions'>"
            f"<a class='button' href='/memo?{_e(urlencode({'path': name}))}'>Edit what it declares</a>"
            f"<a class='button quiet' href='/graph#memo={_e(quote(name, safe=''))}'>See it in the graph</a></div>"
        )

    def _find_page(self, q: str) -> Response:
        needle = q.strip().lower()
        hits: list[tuple[int, str, str]] = []
        if needle:
            for path in review.memo_files(self.root):
                name = path.relative_to(self.root).as_posix()
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                # Searched in the original text: lower() can lengthen it, which would shift the snippet.
                found = re.search(re.escape(q.strip()), text, re.IGNORECASE)
                at = found.start() if found else -1
                if needle not in name.lower() and at < 0:
                    continue
                snippet = " ".join(text[max(0, at - FIND_SNIPPET_BEFORE): at + FIND_SNIPPET_AFTER].split()) if at >= 0 else " ".join(text[:200].split())
                hits.append((0 if needle in name.lower() else 1, name, snippet))
        hits.sort()
        cards = "".join(
            f"<div class='card found'><div class='names'>{self._memo_link(name)} <a class='muted small' href='/graph#memo={_e(quote(name, safe=''))}'>graph</a></div>"
            f"<div class='muted'>{_e(snippet)}</div></div>"
            for _, name, snippet in hits[:MAX_FIND_HITS]
        )
        if not needle:
            body = "<div class='card empty'><b>Type a name or a few words</b>Searches memo file names and their text, on this machine.</div>"
        else:
            more = f"<p class='muted'>Showing {MAX_FIND_HITS} of {len(hits)}.</p>" if len(hits) > MAX_FIND_HITS else ""
            body = (cards + more) or f"<div class='card empty'><b>No memo mentions “{_e(q.strip())}”</b>Try fewer or different words.</div>"
        return self._html(self._shell(
            title="RE-call · find", active="", root=self.root, pending=0,
            eyebrow="find a memo", heading=f"{len(hits)} memo{'s' if len(hits) != 1 else ''} found" if needle else "Find a memo",
            lede="Matches in the file name come first. Open one to read or edit its values.",
            body=body,
        ))

    def _memo_page(self, name: str, done: str | None, cookies: Mapping[str, str], prefill: str = "") -> Response:
        try:
            values = edit.current_values(self.root, name)
        except edit.EditRefused as exc:
            return self._error(HTTPStatus.NOT_FOUND, str(exc))
        editor = self._reviewer(cookies)
        token = f"<input type='hidden' name='csrf' value='{_e(self.csrf)}'>"
        path_field = f"<input type='hidden' name='path' value='{_e(values.name)}'>"
        options = "".join(f"<option value='{_e(n)}'>" for n in self._memo_names() if n != values.name)
        removals = "".join(
            f"<label class='check'><input type='checkbox' name='remove' value='{_e(t)}'> stop superseding <code>{_e(t)}</code></label>"
            for t in values.supersedes
        ) or "<p class='muted'>It supersedes nothing yet.</p>"
        status_options = "".join(
            f"<option value='{_e(s)}'{' selected' if values.status == s else ''}>{_e(s)}</option>" for s in STATUS_VOCABULARY
        )
        current = (
            "<dl class='values'>"
            f"<dt>supersedes</dt><dd>{_e(', '.join(values.supersedes) or 'nothing')}</dd>"
            f"<dt>valid from</dt><dd>{_e(values.valid_from or 'not set')}</dd>"
            f"<dt>valid until</dt><dd>{_e(values.valid_until or 'not set')}</dd>"
            f"<dt>status</dt><dd>{_e(values.status or 'not set')}</dd></dl>"
        )
        form = (
            f"<form method='post' action='/memo/preview' class='card'>{token}{path_field}"
            "<h2 class='sec'>Supersedes</h2>"
            f"{removals}<label>Add: this memo replaces…</label>"
            f"<input name='add' list='memos' value='{_e(prefill)}' placeholder='name of the older memo' autocomplete='off'><datalist id='memos'>{options}</datalist>"
            "<h2 class='sec'>Validity</h2><div class='pair'>"
            f"<div><label>Valid from</label><input type='date' name='valid_from' value='{_e(values.valid_from or '')}'>"
            "<label class='check'><input type='checkbox' name='clear_valid_from'> clear</label></div>"
            f"<div><label>Valid until</label><input type='date' name='valid_until' value='{_e(values.valid_until or '')}'>"
            "<label class='check'><input type='checkbox' name='clear_valid_until'> clear</label></div></div>"
            "<h2 class='sec'>Status</h2>"
            f"<select name='status'><option value=''>keep as it is</option><option value='__clear__'>clear</option>{status_options}</select>"
            "<button type='submit' class='accept'>Preview the change</button></form>"
        )
        rows = []
        try:
            records = edit.history(self.root, values.name, limit=20)
        except edit.EditRefused as exc:
            # The memo and its values still show; the history and undo forms cannot, and why is said.
            records = []
            rows.append(f"<div class='card error'>{_e(exc)}</div>")
        for record in records:
            undo = (
                f"<form method='post' action='/memo/undo' class='inline'>{token}{path_field}"
                f"<input type='hidden' name='edit_id' value='{record.edit_id}'>"
                f"<input name='editor' value='{_e(editor)}' placeholder='your name' required>"
                "<input name='note' placeholder='why undo' required><button type='submit'>Undo</button></form>"
                if record.undone_at is None and not record.is_undo
                else f"<span class='muted'>{'undone by ' + _e(record.undone_by) if record.undone_at else ''}</span>"
            )
            rows.append(
                f"<div class='card hist'><div><b>{_e('; '.join(record.summary))}</b>"
                f"<div class='muted'>#{record.edit_id} · {_e(record.editor)} · {_e(record.edited_at[:16].replace('T', ' '))} · {_e(record.note)}</div></div>{undo}</div>"
            )
        flash = f"<div class='card ok'>{_e(done)}</div>" if done else ""
        try:
            stuck = edit.pending_refusal(self.root, values.name)
        except edit.EditRefused as exc:
            stuck = str(exc)
        if stuck:  # said here, before the person fills the form, not only when an apply is refused
            flash += f"<div class='card error'><b>Edits of this memo are refused.</b> {_e(stuck)}</div>"
        body = (
            f"<div class='muted'><a href='/graph#memo={_e(quote(values.name, safe=''))}'>← see it in the graph</a></div>{flash}"
            f"<div class='card'>{current}</div>{form}"
            f"<h2 class='sec'>Changes made here</h2>{''.join(rows) or '<p class=muted>No edits from the dashboard yet.</p>'}"
        )
        return self._html(
            self._shell(
                title="RE-call · edit a memo", active="graph", root=self.root, pending=0,
                eyebrow="02 · graph · edit values", heading=values.name,
                lede="Change what this memo declares: what it replaces, when it holds, its status. You see the exact edit before it is written; every edit is recorded, and an edit (not an undo) can be undone while the memo is unchanged since.",
                body=body,
            )
        )

    @staticmethod
    def _changes(form: Mapping[str, str], remove: list[str], values: edit.MemoValues) -> edit.EditChanges:
        changes: edit.EditChanges = {}
        if form.get("add", "").strip():
            changes["add_supersedes"] = (form["add"].strip(),)
        if remove:
            changes["remove_supersedes"] = tuple(remove)
        for key in ("valid_from", "valid_until"):
            value: object = None if form.get(f"clear_{key}") else form.get(key, "")
            if value is None or (value and value != getattr(values, key)):
                if key == "valid_from":
                    changes["valid_from"] = value
                else:
                    changes["valid_until"] = value
        status = form.get("status", "")
        if status == "__clear__":
            changes["status"] = None
        elif status:
            changes["status"] = status
        return changes

    def _memo_action(self, action: str, form: Mapping[str, str], remove: list[str]) -> Response:
        name = form.get("path", "")
        now = datetime.now(UTC)
        try:
            if action == "undo":
                try:
                    edit_id = int(form.get("edit_id", "0") or 0)
                except ValueError:
                    return self._error(HTTPStatus.BAD_REQUEST, "That edit id is not a number.")
                edit.undo_edit(self.root, edit_id, editor=form.get("editor", ""), note=form.get("note", ""), now=now)
                return self._redirect_memo(name, "Undone. The memo is back to how it was before that edit.", form.get("editor", ""))
            values = edit.current_values(self.root, name)
            changes = self._changes(form, remove, values)
            if action == "preview":
                plan = edit.plan_edit(self.root, name, **changes)
                return self._preview_page(plan, form, remove)
            record = edit.apply_edit(
                self.root, name, editor=form.get("editor", ""), note=form.get("note", ""),
                shown_sha=form.get("shown_sha", ""), shown_after_sha=form.get("shown_after", ""), now=now, **changes,
            )
            return self._redirect_memo(name, "Saved: " + "; ".join(record.summary) + ". Search serves it after the next index build.", form.get("editor", ""))
        except edit.EditOutcomeUnknown as exc:
            # The memo may already hold the change, so saying nothing was written would be false.
            return self._error(HTTPStatus.CONFLICT, f"The edit could not be completed: {exc}")
        except edit.EditRefused as exc:
            return self._error(HTTPStatus.CONFLICT, f"Nothing was written: {exc}")

    def _preview_page(self, plan: edit.EditPlan, form: Mapping[str, str], remove: list[str]) -> Response:
        carried = "".join(
            f"<input type='hidden' name='{_e(k)}' value='{_e(form[k])}'>"
            for k in ("path", "add", "valid_from", "valid_until", "clear_valid_from", "clear_valid_until", "status")
            if k in form
        ) + "".join(f"<input type='hidden' name='remove' value='{_e(r)}'>" for r in remove)
        diff = "".join(
            f"<span class='{'add' if line.startswith('+') and not line.startswith('+++') else 'del' if line.startswith('-') and not line.startswith('---') else 'ctx'}'>{_e(line)}</span>\n"
            for line in plan.diff
        )
        body = (
            f"<div class='muted'><a href='/memo?{_e(urlencode({'path': plan.name}))}'>← back without saving</a></div>"
            "<div class='card'><ul class='summary'>" + "".join(f"<li>{_e(s)}</li>" for s in plan.summary) + "</ul></div>"
            f"<pre class='diffview card'>{diff}</pre>"
            f"<form method='post' action='/memo/apply' class='card'><input type='hidden' name='csrf' value='{_e(self.csrf)}'>"
            f"<input type='hidden' name='shown_sha' value='{_e(plan.before_sha)}'>"
            f"<input type='hidden' name='shown_after' value='{_e(plan.after_sha)}'>{carried}"
            "<label>Your name</label><input name='editor' required>"
            "<label>Note (why)</label><textarea name='note' rows='2' required></textarea>"
            "<button class='accept' type='submit'>Write this change</button></form>"
        )
        return self._html(
            self._shell(
                title="RE-call · confirm an edit", active="graph", root=self.root, pending=0,
                eyebrow="02 · graph · confirm", heading=f"Change {plan.name}?",
                lede="This is exactly what will be written. Nothing else in the file moves.", body=body,
            )
        )

    def _redirect_memo(self, name: str, done: str, editor: str) -> Response:
        return Response(
            HTTPStatus.SEE_OTHER,
            b"",
            (("Location", "/memo?" + urlencode({"path": name, "done": done})), self._reviewer_header(editor)),
        )
