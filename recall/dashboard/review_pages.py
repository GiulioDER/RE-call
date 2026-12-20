"""The dashboard's review queue: the pending claims, one claim with both memos, and the decision.

A mixin of `recall.dashboard.server.DashboardApp`, split out as a pure move.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from recall.application import memo_review as review
from recall.dashboard.response import Response, _e, excerpt, highlight

#: Display caps, each used both to cut a list and to say that it was cut.
MAX_MEMO_CHARS = 20_000


class ReviewPagesMixin:
    if TYPE_CHECKING:  # what this mixin uses of the app it is mixed into
        root: Path
        csrf: str

        def _queue(self) -> review.Queue: ...

        def _shell(self, **page: Any) -> bytes: ...

        def _html(self, body: bytes, status: int = HTTPStatus.OK) -> Response: ...

        def _error(self, status: int, message: str) -> Response: ...

        def _reviewer(self, cookies: Mapping[str, str]) -> str: ...

        def _reviewer_header(self, name: str) -> tuple[str, str]: ...

    def _queue_page(self, done: str | None) -> Response:
        queue = self._queue()
        rows = []
        for item in queue.items:
            tags = "".join(f"<span class='tag'>{_e(o)}</span>" for o in item.origins)
            rows.append(
                f"<a class='card claim' href='/review?{_e(urlencode({'claim': item.claim}))}'>"
                "<span class='arrow'>⟶</span>"
                f"<div><div class='tags'>{tags}</div><div class='names'>{_e(item.replacing)} <em>replaces</em> {_e(item.stale)}</div></div>"
                "<span class='go'>review →</span>"
                f"<div class='quote'><s>{_e(item.stale_quote[:180])}</s><br>{_e(item.current_quote[:180])}</div>"
                "</a>"
            )
        notes = "".join(f"<div>{_e(note)}</div>" for note in queue.notes) or "<div>agent reports only</div>"
        flash = f"<div class='card ok'>{_e(done)}</div>" if done else ""
        empty = (
            ""
            if rows
            else "<div class='card empty'><b>Nothing to review</b>When an agent reports a memo that another replaces, or the arbiter has judged a pair, it appears here.</div>"
        )
        body = f"{flash}{''.join(rows)}{empty}<h2 class='sec'>Sources</h2><div class='notes'>{notes}</div>"
        return self._html(
            self._shell(
                title="RE-call · review queue", active="queue", root=self.root, pending=len(rows),
                eyebrow=f"01 · review · {len(rows)} pending", heading="Review queue",
                lede="Claims that one memo replaces another. Accepting writes the declaration into the newer memo; rejecting keeps the claim from coming back.",
                body=body,
            )
        )

    def _find(self, claim: str) -> review.QueueItem | None:
        return next((i for i in self._queue().items if i.claim == claim), None)

    def _review_page(self, claim: str, cookies: Mapping[str, str]) -> Response:
        item = self._find(claim)
        if item is None:
            return self._error(HTTPStatus.NOT_FOUND, "That claim is no longer pending.")
        try:
            older = review.memo_bytes(self.root, item.stale)
            newer = review.memo_bytes(self.root, item.replacing)
        except review.ReviewRefused as exc:
            return self._error(HTTPStatus.CONFLICT, str(exc))
        try:
            plan = review.preview(self.root, item, datetime.now(UTC))
            can_accept = True
            planned = f"<div class='diff'>{_e(plan.edit_file)} <ins>+ {_e(plan.key)}: {_e(plan.value)}</ins></div>"
        except review.ReviewRefused as exc:
            can_accept, planned = False, f"<div class='card error'>Cannot be applied: {_e(exc)}</div>"
        reviewer = self._reviewer(cookies)
        details = "".join(f"<div class='muted'>{_e(d)}</div>" for d in item.details)
        tags = "".join(f"<span class='tag'>{_e(o)}</span>" for o in item.origins)
        common = (
            f"<input type='hidden' name='csrf' value='{_e(self.csrf)}'>"
            f"<input type='hidden' name='claim' value='{_e(item.claim)}'>"
            f"<input type='hidden' name='digest' value='{hashlib.sha256(newer).hexdigest()}'>"
            f"<input type='hidden' name='stale_digest' value='{hashlib.sha256(older).hexdigest()}'>"
            f"<label>Your name</label><input name='reviewer' value='{_e(reviewer)}' required>"
            "<label>Note (why)</label><textarea name='note' rows='2' required></textarea>"
        )
        accept = (
            f"<form method='post' action='/accept'>{common}"
            "<button class='accept' type='submit'>Accept and write the declaration</button></form>"
            if can_accept
            else "<p class='muted'>This claim cannot be applied as it stands.</p>"
        )
        reject = f"<form method='post' action='/reject'>{common}<button class='reject' type='submit'>Reject</button></form>"
        body = (
            f"<div class='tags'>{tags}</div>{details}"
            "<div class='pair'>"
            + self._memo_card("older", item.stale, item.stale_quote, older)
            + self._memo_card("newer", item.replacing, item.current_quote, newer)
            + "</div>"
            f"<h2 class='sec'>What accepting writes</h2>{planned}"
            "<p class='muted'>Search serves the change after the next index build.</p>"
            f"<div class='decide'><div class='card'>{accept}</div><div class='card'>{reject}</div></div>"
        )
        return self._html(
            self._shell(
                title="RE-call · review a claim", active="queue", root=self.root, pending=0,
                eyebrow="01 · review · one claim", heading=f"{item.replacing} replaces {item.stale}?",
                lede="Read both memos. The highlighted lines are the evidence the report or the arbiter gave.",
                body="<div class='muted'><a href='/queue'>← back to the queue</a></div>" + body,
            )
        )

    def _memo_card(self, side: str, name: str, evidence: str, raw: bytes) -> str:
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        full = text[:MAX_MEMO_CHARS]
        cut = f"<p class='muted'>Shown up to {MAX_MEMO_CHARS} characters of {len(text)}.</p>" if len(text) > MAX_MEMO_CHARS else ""
        return (
            f"<div class='card memo-card {side}'><header><b>{_e(name)}</b><span class='tag'>{side}</span></header>"
            f"<pre>{excerpt(text, evidence)}</pre>"
            f"<details class='full'><summary>Full memo</summary><pre>{highlight(full, evidence)}</pre>{cut}</details></div>"
        )

    def _decide(self, action: str, form: Mapping[str, str]) -> Response:
        item = self._find(form.get("claim", ""))
        if item is None:
            return self._error(HTTPStatus.CONFLICT, "That claim is no longer pending.")
        digest, stale_digest = form.get("digest", ""), form.get("stale_digest", "")
        if not digest or not stale_digest:
            return self._error(HTTPStatus.CONFLICT, "Reload the review page to review both current memos.")
        reviewer, note, now = form.get("reviewer", ""), form.get("note", ""), datetime.now(UTC)
        try:
            if action == "accept":
                plan = review.accept(
                    self.root, item, reviewer=reviewer, note=note, now=now,
                    shown_digest=digest, shown_stale_digest=stale_digest,
                )
                done = f"Declared: {plan.edit_file} now supersedes {plan.value}."
            else:
                review.reject(
                    self.root, item, reviewer=reviewer, note=note, now=now,
                    shown_digest=digest, shown_stale_digest=stale_digest,
                )
                done = f"Rejected: {item.replacing} does not replace {item.stale}."
        except review.ReviewRefused as exc:
            return self._error(HTTPStatus.CONFLICT, f"Nothing was written: {exc}")
        except review.DecisionRecorded as exc:
            done = f"{'Declared' if action == 'accept' else 'Rejected'}: {exc}."
        return Response(
            HTTPStatus.SEE_OTHER,
            b"",
            (("Location", "/queue?" + urlencode({"done": done})), self._reviewer_header(reviewer)),
        )
