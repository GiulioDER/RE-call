"""Supersession reported by an agent at use time, queued for a person to accept or reject.

An agent that reads two memos for one task is often the first to notice that one replaces the
other. This module records that observation and nothing else: it never writes frontmatter, never
changes a verdict, and never removes a memo from search. A report becomes a corpus edit only when
a named person accepts it through the same review path as every other proposal
(`recall rewrite apply`, or the dashboard), and a rejected report is recorded in the corpus's
rejection ledger, so it does not come back from either source.

Two rules carry the safety, and both are checked when the report is written, not when it is read:

* **Both quotes must be verbatim** in the memo they are said to come from (at least
  `MIN_QUOTE_CHARS` after whitespace normalisation). A report the reviewer cannot check against
  the text is refused rather than queued.
* **Both memos must be files inside the corpus root**, the same confinement `recall_index`
  applies. A report naming a path outside the root, the sidecar directory, or a missing file is
  refused.

One row per claim. The key is `rewrite.claim_key("supersedes", stale, replacing)`, the identity the
rejection ledger already uses, so a claim a person rejected is refused here by construction, and a
second agent reporting the same pair raises its count rather than adding a duplicate.

This queue is the local half. A server whose memos are not files under its root records the
report as a `stale_report` row in the tenant's audit ledger instead (`recall_mcp.stale_reports_api`),
and the dashboard applies both rules again when it reads those rows (`recall.dashboard.review`).
That row carries each quote's fingerprint (`quote_fingerprint`), never its text: the audit ledger
is outside the reach of `forget`, so memo text written there would outlive the memo's erasure.
The dashboard recovers the quote from its own copy of the memo (`find_quote`), and finding it is
the verbatim check.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Generator, Sequence, Set
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

from recall.confinement import confined
from recall.errors import RecallError
from recall.frontmatter import encodable_name
from recall.rewrite import RejectionLedger, RewriteRefused, claim_keys, default_ledger_path, shared_stems
from recall.state_dir import make_parent

MIN_QUOTE_CHARS = 20
#: A quote is a sentence or two of evidence, not a copy of the memo.
MAX_QUOTE_CHARS = 1000
#: A bound on what one corpus can accumulate unreviewed. A queue nobody reviews is a signal to a
#: person, not something an agent should be able to grow without limit.
DEFAULT_MAX_PENDING = 500
STATUSES = ("pending", "accepted", "rejected")
PROPOSAL_CLIENT = "write-time proposal"
_QUOTE_REF = "sha256:"
_QUOTE_FORMAT_VERSION = 2
_REPORT_COLUMNS = (
    "claim_key, stale_source, replacing_source, stale_quote, current_quote, client, task, "
    "first_reported_at, last_reported_at, report_count, status, reviewer_id, review_note, reviewed_at"
)

#: The `event_type` of an agent stale report in `recall_audit_events`.
STALE_REPORT_EVENT = "stale_report"
#: The payload of that row, written by `recall_mcp.stale_reports_api` and read by the dashboard.
STALE_REPORT_FIELDS = (
    "stale_source",
    "replacing_source",
    "stale_quote_sha256",
    "stale_quote_chars",
    "current_quote_sha256",
    "current_quote_chars",
    "claim_key",
    "client",
    "task",
)

_SIDECAR_DIR = ".recall"
_QUEUE_NAME = "reports.sqlite3"


class StaleReportRefused(ValueError, RecallError):
    """A stale report that will not be queued, with the reason a caller can act on."""


@dataclass(frozen=True)
class StaleReport:
    """One queued claim that `replacing_source` supersedes `stale_source`."""

    claim_key: str
    stale_source: str
    replacing_source: str
    stale_quote: str
    current_quote: str
    client: str
    task: str | None
    first_reported_at: str
    last_reported_at: str
    report_count: int
    status: str
    reviewer_id: str | None
    review_note: str | None
    reviewed_at: str | None
    quotes_hashed: bool = False


def default_queue_path(root: Path) -> Path:
    """`<root>/.recall/reports.sqlite3`, beside the rejection ledger."""
    return root / _SIDECAR_DIR / _QUEUE_NAME


def normalise(text: str) -> str:
    return " ".join(text.split())


def grounded(quote: object, text: str) -> bool:
    """A quote counts only if it is at least MIN_QUOTE_CHARS long and verbatim in the text."""
    if not isinstance(quote, str):
        return False
    wanted = normalise(quote)
    return len(wanted) >= MIN_QUOTE_CHARS and wanted in normalise(text)


def quote_fingerprint(quote: str) -> tuple[str, int]:
    """The sha256 and length of a quote after whitespace normalisation: what the ledger keeps."""
    wanted = normalise(quote)
    return hashlib.sha256(wanted.encode("utf-8")).hexdigest(), len(wanted)


def _quote_reference(quote: str) -> str:
    digest, length = quote_fingerprint(quote)
    return f"{_QUOTE_REF}{digest}:{length}"


def resolve_quote(text: str, reference: str, *, hashed: bool) -> str | None:
    """Recover a proposal excerpt from the current memo, including pre-upgrade rows."""
    if not hashed:
        return reference if grounded(reference, text) else None
    if not reference.startswith(_QUOTE_REF):
        return None
    digest, _, count = reference.removeprefix(_QUOTE_REF).partition(":")
    if len(digest) != 64 or not count.isascii() or not count.isdecimal() or len(count) > 4:
        return None
    length = int(count)
    if not MIN_QUOTE_CHARS <= length <= MAX_QUOTE_CHARS:
        return None
    for line in text.splitlines():
        candidate = normalise(line)[:length]
        if len(candidate) == length and quote_fingerprint(candidate)[0] == digest:
            return candidate
    return find_quote(text, digest, length)


def _local_source_name(root: Path, source: str) -> str | None:
    value = source.strip()
    if not value:
        return None
    if value.lower().startswith("file://"):
        parsed = urlsplit(value)
        path_text = unquote(parsed.path)
        if os.name == "nt" and len(path_text) > 3 and path_text[0] == "/" and path_text[2] == ":":
            path_text = path_text[1:]
        if parsed.netloc:
            path_text = f"//{parsed.netloc}{path_text}"
        candidate = Path(path_text)
    elif "://" in value:
        return None
    else:
        candidate = Path(value)
    try:
        resolved_root = root.resolve()
        resolved = (candidate if candidate.is_absolute() else resolved_root / candidate).resolve(strict=False)
        relative = resolved.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError):
        return None
    if not relative.parts or relative.parts[0] == _SIDECAR_DIR:
        return None
    return encodable_name(relative.as_posix())


def resolve_proposal_report(root: Path, report: StaleReport) -> StaleReport | None:
    """Recover excerpts for a local dashboard review from the two confined current files."""
    try:
        _, stale = resolve_memo(root, report.stale_source)
        _, replacing = resolve_memo(root, report.replacing_source)
        older = resolve_quote(stale.read_text(encoding="utf-8-sig"), report.stale_quote, hashed=report.quotes_hashed)
        newer = resolve_quote(replacing.read_text(encoding="utf-8-sig"), report.current_quote, hashed=report.quotes_hashed)
    except (OSError, UnicodeError, StaleReportRefused):
        return None
    if older is None or newer is None:
        return None
    return replace(report, stale_quote=older, current_quote=newer, quotes_hashed=False)


def pending_proposal_reports(
    path: Path, *, claim: str | None = None, limit: int = DEFAULT_MAX_PENDING,
) -> Generator[StaleReport, None, None]:
    """Take a bounded queue snapshot and release SQLite before reviewing memo files."""
    if not path.is_file():
        return
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.1)) as conn:
        # Read the format marker in the same snapshot as the rows during migration.
        conn.execute("BEGIN")
        hashed = _uses_quote_hashes(conn)
        if claim is None:
            rows = conn.execute(
                f"SELECT {_REPORT_COLUMNS} FROM stale_reports "  # noqa: S608  # fixed columns
                "WHERE client = ? AND status = 'pending' ORDER BY first_reported_at, claim_key LIMIT ?",
                (PROPOSAL_CLIENT, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT {_REPORT_COLUMNS} FROM stale_reports "  # noqa: S608  # fixed columns
                "WHERE claim_key = ? AND client = ? AND status = 'pending'",
                (claim, PROPOSAL_CLIENT),
            ).fetchall()
    for row in rows:
        yield replace(StaleReport(*row), quotes_hashed=hashed)

def _uses_quote_hashes(connection: sqlite3.Connection) -> bool:
    return int(connection.execute("PRAGMA user_version").fetchone()[0]) >= _QUOTE_FORMAT_VERSION


def _upgrade_proposal_quotes(connection: sqlite3.Connection) -> None:
    if _uses_quote_hashes(connection):
        return
    connection.execute("PRAGMA secure_delete = ON")
    connection.execute("BEGIN IMMEDIATE")
    try:
        # A second writer may have upgraded the queue while this one waited.
        if _uses_quote_hashes(connection):
            connection.commit()
            return
        previous = connection.execute(
            "SELECT claim_key, stale_quote, current_quote FROM stale_reports"
        ).fetchall()
        if previous:
            def reference(value: str) -> str:
                return value if value.startswith(_QUOTE_REF) else _quote_reference(value)
            connection.executemany(
                "UPDATE stale_reports SET stale_quote = ?, current_quote = ? WHERE claim_key = ?",
                [(reference(stale), reference(current), key) for key, stale, current in previous],
            )
        connection.execute(f"PRAGMA user_version = {_QUOTE_FORMAT_VERSION}")
        connection.commit()
    except BaseException:
        connection.rollback()
        raise

def find_quote(text: str, sha256: object, chars: object) -> str | None:
    """The normalised quote in `text` that has this fingerprint, or None when the text holds none.

    Every window of `chars` characters of the normalised text is hashed, so a match is verbatim
    by construction. A memo of 20,000 characters costs at most that many hashes.
    """
    if not isinstance(sha256, str) or not isinstance(chars, int) or isinstance(chars, bool):
        return None
    if chars < MIN_QUOTE_CHARS or chars > MAX_QUOTE_CHARS:
        return None
    flat = normalise(text)
    for start in range(len(flat) - chars + 1):
        piece = flat[start : start + chars]
        if hashlib.sha256(piece.encode("utf-8")).hexdigest() == sha256:
            return piece
    return None


def resolve_memo(root: Path, name: str) -> tuple[str, Path]:
    """The corpus name and path of a memo the report names, or a refusal.

    The name is relative to the corpus root, as `corpus_proposals` names memos. Absolute paths,
    anything escaping the root, the sidecar directory and missing files are refused.
    """
    if not isinstance(name, str) or not name.strip():
        raise StaleReportRefused("a memo name is required")
    root = root.resolve()
    candidate = Path(name.strip())
    if candidate.is_absolute():
        raise StaleReportRefused(f"{name!r} must be a path relative to the corpus root")
    path = confined(root, candidate)
    if path is None:
        raise StaleReportRefused(f"{name!r} is outside the corpus root")
    relative = path.relative_to(root)
    if relative.parts and relative.parts[0] == _SIDECAR_DIR:
        raise StaleReportRefused(f"{name!r} is inside the {_SIDECAR_DIR} sidecar, not a memo")
    if not path.is_file():
        raise StaleReportRefused(f"{name!r} is not a file in the corpus")
    return encodable_name(relative.as_posix()), path


class StaleReportQueue:
    """The durable queue of agent reports for one corpus."""

    def __init__(self, path: str | Path, *, timeout: float = 30.0, create: bool = True) -> None:
        self._path = Path(path)
        if create:
            try:
                make_parent(self._path)
            except OSError as exc:
                raise StaleReportRefused(f"report queue directory for {self._path} could not be created: {exc}") from exc
        target = str(self._path) if create else self._path.resolve().as_uri() + "?mode=rw"
        try:
            connection = sqlite3.connect(target, timeout=timeout, uri=not create)
        except sqlite3.Error as exc:
            raise StaleReportRefused(f"report queue at {self._path} could not be opened: {exc}") from exc
        try:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS stale_reports ("
                "claim_key TEXT PRIMARY KEY, stale_source TEXT NOT NULL, "
                "replacing_source TEXT NOT NULL, stale_quote TEXT NOT NULL, "
                "current_quote TEXT NOT NULL, client TEXT NOT NULL, task TEXT, "
                "first_reported_at TEXT NOT NULL, last_reported_at TEXT NOT NULL, "
                "report_count INTEGER NOT NULL, status TEXT NOT NULL, reviewer_id TEXT, "
                "review_note TEXT, reviewed_at TEXT)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS stale_reports_pending_by_client "
                "ON stale_reports(client, status, first_reported_at, claim_key)"
            )
            _upgrade_proposal_quotes(connection)
            connection.commit()
        except BaseException:
            connection.close()
            raise
        self._conn = connection

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> StaleReportQueue:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def submit(
        self,
        root: Path,
        *,
        stale_source: str,
        replacing_source: str,
        stale_quote: str,
        current_quote: str,
        client: str,
        task: str | None,
        reported_at: datetime,
        max_pending: int = DEFAULT_MAX_PENDING,
        ledger_path: Path | None = None,
        shared_names: Set[str] | None = None,
    ) -> StaleReport:
        """Queue one report after checking it, or refuse it with the reason."""
        stale_name, stale_path = resolve_memo(root, stale_source)
        replacing_name, replacing_path = resolve_memo(root, replacing_source)
        if stale_path == replacing_path:
            raise StaleReportRefused("a memo cannot supersede itself")
        if not grounded(stale_quote, stale_path.read_text(encoding="utf-8", errors="replace")):
            raise StaleReportRefused(
                f"stale_quote is not verbatim in {stale_name} (at least {MIN_QUOTE_CHARS} characters, copied exactly)"
            )
        if not grounded(current_quote, replacing_path.read_text(encoding="utf-8", errors="replace")):
            raise StaleReportRefused(
                f"current_quote is not verbatim in {replacing_name} (at least {MIN_QUOTE_CHARS} characters, copied exactly)"
            )
        # A name another memo shares keeps its folder in the key (`rewrite.claim_key`).
        shared = shared_stems(root.resolve()) if shared_names is None else shared_names
        keys = claim_keys("supersedes", stale_name, replacing_name, shared)
        key = keys[0]
        ledger = default_ledger_path(root.resolve()) if ledger_path is None else ledger_path
        if ledger.exists():
            try:
                with RejectionLedger(ledger) as rejections:
                    if rejections.is_rejected(*keys):
                        raise StaleReportRefused(
                            f"a person already rejected the claim that {replacing_name} supersedes {stale_name}"
                        )
            except RewriteRefused as exc:
                raise StaleReportRefused(str(exc)) from exc
        stale_quote, current_quote = _quote_reference(stale_quote), _quote_reference(current_quote)
        stamp = reported_at.isoformat()
        # The key check and pending bound must share the write transaction with the insert.
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = next((found for k in keys if (found := self._stored(k)) is not None), None)
            if existing is not None:
                key = existing.claim_key
            if existing is not None and existing.status != "pending":
                raise StaleReportRefused(f"this claim was already {existing.status} by {existing.reviewer_id}")
            if existing is None and self.count("pending") >= max_pending:
                raise StaleReportRefused(
                    f"the review queue already holds {max_pending} pending reports; a person has to review them first"
                )
            self._conn.execute(
                "INSERT INTO stale_reports (claim_key, stale_source, replacing_source, stale_quote, "
                "current_quote, client, task, first_reported_at, last_reported_at, report_count, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'pending') "
                "ON CONFLICT(claim_key) DO UPDATE SET report_count = report_count + 1, "
                "last_reported_at = excluded.last_reported_at, stale_quote = excluded.stale_quote, "
                "current_quote = excluded.current_quote WHERE status = 'pending'",
                (key, stale_name, replacing_name, stale_quote, current_quote, client, task, stamp, stamp),
            )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        stored = self.get(key)
        assert stored is not None
        if stored.status != "pending":
            raise StaleReportRefused(f"this claim was already {stored.status} by {stored.reviewer_id}")
        return stored

    def get(self, key: str) -> StaleReport | None:
        report = self._stored(key)
        if report is None:
            return None
        # Validate the fingerprints against live files, but keep the stored references in this
        # low-level lookup. `list` and dashboard reads expose recovered excerpts for review.
        return report if resolve_proposal_report(self._path.parent.parent, report) is not None else None

    def _stored(self, key: str) -> StaleReport | None:
        """Read a row without deciding whether its quotes still resolve from current memo files."""
        row = self._conn.execute(
            f"SELECT {_REPORT_COLUMNS} FROM stale_reports WHERE claim_key = ?",  # noqa: S608  # fixed columns
            (key,),
        ).fetchone()
        return replace(StaleReport(*row), quotes_hashed=_uses_quote_hashes(self._conn)) if row else None

    def list(self, status: str = "pending") -> list[StaleReport]:
        if status not in STATUSES:
            raise StaleReportRefused(f"unknown status {status!r}")
        rows = self._conn.execute(
            f"SELECT {_REPORT_COLUMNS} FROM stale_reports WHERE status = ? ORDER BY first_reported_at",  # noqa: S608  # fixed columns
            (status,),
        ).fetchall()
        hashed = _uses_quote_hashes(self._conn)
        reports = [replace(StaleReport(*row), quotes_hashed=hashed) for row in rows]
        return [
            report for item in reports
            if (report := resolve_proposal_report(self._path.parent.parent, item)) is not None
        ]

    def count(self, status: str) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM stale_reports WHERE status = ?", (status,)).fetchone()[0])

    def forget_sources(self, root: Path, sources: Sequence[str]) -> int:
        names = {name for source in sources if (name := _local_source_name(root, source)) is not None}
        if not names:
            return 0
        self._conn.execute("PRAGMA secure_delete = ON")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            removed = 0
            for name in sorted(names):
                result = self._conn.execute(
                    "DELETE FROM stale_reports WHERE stale_source = ? OR replacing_source = ?",
                    (name, name),
                )
                removed += max(0, result.rowcount)
            self._conn.commit()
            return removed
        except BaseException:
            self._conn.rollback()
            raise

    def mark_reviewed(self, key: str, *, status: str, reviewer_id: str, note: str, reviewed_at: datetime) -> StaleReport:
        """Close a pending report as accepted or rejected, by a named person with a note."""
        if status not in ("accepted", "rejected"):
            raise StaleReportRefused(f"a review ends as accepted or rejected, not {status!r}")
        if not reviewer_id.strip() or not note.strip():
            raise StaleReportRefused("a review needs a named reviewer and a note")
        current = self.get(key)
        if current is None:
            raise StaleReportRefused(f"no report {key!r}")
        if current.status != "pending":
            raise StaleReportRefused(f"report {key!r} is already {current.status}")
        updated = self._conn.execute(
            "UPDATE stale_reports SET status = ?, reviewer_id = ?, review_note = ?, reviewed_at = ? "
            "WHERE claim_key = ? AND status = 'pending'",
            (status, reviewer_id, note, reviewed_at.isoformat(), key),
        )
        if updated.rowcount != 1:
            self._conn.rollback()
            current = self.get(key)
            if current is None:
                raise StaleReportRefused(f"no report {key!r}")
            if current.status != "pending":
                raise StaleReportRefused(f"report {key!r} is already {current.status}")
            raise StaleReportRefused(f"report {key!r} changed while it was being reviewed")
        self._conn.commit()
        return self.get(key)  # type: ignore[return-value]


def forget_local_stale_reports(root: Path, sources: Sequence[str]) -> int:
    path = default_queue_path(root)
    if not path.is_file():
        return 0
    with StaleReportQueue(path) as queue:
        return queue.forget_sources(root, sources)

