"""SQLite chunk mutations and disk erasure, using LiteStore's write transactions."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall import eval_clock
from recall.lite.store_chunks import _parse_time
from recall.lite.store_schema import _FREE_PAGES_ZEROED, _LAST_SOURCE_DELETION
from recall.lite.store_sources import FORGOTTEN_EVENT, RESTORED_EVENT
from recall.observability import get_logger
from recall.supersession import chunk_supersedes_targets
from recall.supersession_hold import (
    APPROVED_EVENT,
    HeldSupersession,
    SupersessionNotHeld,
    approval_payload,
    approve_in,
    pruned_hold_rows,
)
from recall.supersession_model import supersession_approval_time
from recall.supersession_records import sqlite_record_removals
from recall.types import Chunk

_log = get_logger("lite.store")
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%f+00:00"


def _now() -> str:
    # The evaluation clock (`recall.eval_clock`), when a lite server runs under one; else the wall.
    return (eval_clock.now() or datetime.now(UTC)).strftime(_TIME_FORMAT)


def _supersession_rows(
    entries: Iterable[tuple[Mapping[str, Any], str, str]],
    *, include_approval: bool = False,
) -> list[Sequence[object]]:
    """Preserve distinct chunk validity bounds, matching the PostgreSQL supersession scan.

    Group only identical claims and bounds; retain the earliest write for each complete row
    identity so malformed or disagreeing document windows still reach validation.
    """
    first: dict[tuple[str, str | None, str, str | None, str | None], tuple[str, datetime | None]] = {}
    for metadata, first_indexed_at, source in entries:
        file = metadata.get("file")
        if not isinstance(file, str):
            continue
        targets: tuple[str | None, ...] = chunk_supersedes_targets(metadata) or (None,)
        valid_from = _bound_text(metadata.get("valid_from"))
        valid_until = _bound_text(metadata.get("valid_until"))
        for target in targets:
            key = (file, target, source, valid_from, valid_until)
            approved = supersession_approval_time(metadata, target) if target is not None else None
            stamp = approved.isoformat(timespec="microseconds") if approved is not None else first_indexed_at
            previous, prior_approval = first.get(key, (stamp, approved))
            first[key] = (
                min(previous, stamp),
                min(prior_approval, approved) if prior_approval is not None and approved is not None else None,
            )
    return [
        (file, target, _parse_time(stamp), source, valid_from, valid_until, *((approved,) if include_approval else ()))
        for (file, target, source, valid_from, valid_until), (stamp, approved) in sorted(
            first.items(),
            key=lambda item: (
                item[0][0], item[0][1] is None, item[0][1] or "", item[0][2],
                item[0][3] is None, item[0][3] or "", item[0][4] is None, item[0][4] or "",
            ),
        )
    ]


def _bound_text(value: object) -> str | None:
    """A validity bound as the PostgreSQL scan's ``metadata->>'key'`` reads it: text or None."""
    if value is None:
        return None
    return value if isinstance(value, str) else json.dumps(value)


class LiteChunkMutationsMixin:
    if TYPE_CHECKING:
        _conn: sqlite3.Connection
        _lock: threading.RLock
        _table: str
        path: Path
        erase_checkpoint_blocked: bool
        erase_finalization_failed: bool
        erase_vacuum_failed: bool

        def _write(self) -> AbstractContextManager[None]: ...
        def _check_batch(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None: ...
        def _bump(self) -> None: ...
        def forgotten_sources(self, sources: Sequence[str]) -> set[str]: ...
        def corpus_fingerprint(self) -> str: ...
        def _rebuild_semantic_graph_in_write(self, fingerprint: str) -> None: ...
        def append_audit_event(
            self,
            event_type: str,
            payload: dict[str, Any],
            *,
            generation_id: str | None = None,
            source_uri: str | None = None,
            actor: str = "serving",
            event_id: str | None = None,
        ) -> str: ...

    @contextmanager
    def erasing(self) -> Iterator[None]:
        """Erase on disk what the block deletes or rewrites: `recall_forget`'s path on a lite file.

        Inside, `secure_delete` makes SQLite zero every cell and page the block frees, the old
        version of a rewritten row included. After it, the full-text index is merged so a deleted
        chunk's terms leave its segments (an FTS5 delete only appends a tombstone), and a TRUNCATE
        checkpoint copies the new pages over the old ones in the main file and empties the
        write-ahead log. A reader holding a snapshot open can keep that checkpoint from finishing:
        that is logged and left in `erase_checkpoint_blocked`, for the caller to report. VACUUM,
        which also compacts the file, is `vacuum()`.

        A file made before every connection turned `secure_delete` on (#1172) can still hold, in
        its free pages, text that earlier deletes freed, such as an edited memo's old chunks. The
        first erasure on such a file therefore also runs VACUUM once and records that in `meta`
        (STAKES-002 residue, owner decision 2026-11-18). It needs about the file's size again in
        free disk, once. A VACUUM that cannot run is logged and left in `erase_vacuum_failed`, and
        the marker stays unset so the next erasure tries again: the erasure has committed by then,
        and raising would report it as failed.
        """
        with self._lock:
            self.erase_checkpoint_blocked = False
            self.erase_finalization_failed = False
            self.erase_vacuum_failed = False
            prior = int(self._conn.execute("PRAGMA secure_delete").fetchone()[0])
            self._conn.execute("PRAGMA secure_delete = ON")
            try:
                yield
                with self._write():
                    self._conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
                zeroed = self._conn.execute(
                    "SELECT 1 FROM meta WHERE key = ?", (_FREE_PAGES_ZEROED,)
                ).fetchone()
                if zeroed is None:
                    try:
                        self._conn.execute("VACUUM")
                    except sqlite3.OperationalError:
                        # No room for its copy, or a locked file (CCA STAKES-001).
                        _log.warning(
                            "the one-time VACUUM of %s failed; free pages from before secure_delete "
                            "may still hold deleted text until it runs", self.path, exc_info=True,
                        )
                        self.erase_vacuum_failed = True
                    else:
                        with self._write():
                            self._conn.execute(
                                "INSERT OR IGNORE INTO meta(key, value) VALUES (?, '1')", (_FREE_PAGES_ZEROED,)
                            )
            finally:
                self._conn.execute(f"PRAGMA secure_delete = {prior}")
                self.erase_checkpoint_blocked = not self.checkpoint()

    @contextmanager
    def erasing_for_receipt(self) -> Iterator[None]:
        """Keep the caller's erasure result available when SQLite finalization fails."""
        with self._lock:
            completed = False
            try:
                with self.erasing():
                    yield
                    completed = True
            except sqlite3.Error:
                if not completed:
                    raise
                self.erase_finalization_failed = True
                _log.exception("SQLite erasure finalization failed for %s", self.path)

    def checkpoint(self) -> bool:
        """Copy the write-ahead log into the file and truncate it; False when a reader blocked it."""
        with self._lock:
            row = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        done = row is not None and int(row[0]) == 0
        if not done:
            _log.warning(
                "the WAL checkpoint of %s was blocked by a reader; erased bytes may stay in its log "
                "until the next one", self.path,
            )
        return done

    def vacuum(self) -> bool:
        """Rewrite the whole file without its free pages and return whether the checkpoint finished.

        Needs about the file's size again in free disk while it runs.
        """
        with self._lock:
            self._conn.execute("VACUUM")
        return self.checkpoint()

    def _insert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]], now: str) -> None:
        import numpy as np

        self._conn.executemany(
            """
            INSERT INTO chunks (id, source, text, metadata, embedding, indexed_at, first_indexed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                source = excluded.source,
                text = excluded.text,
                metadata = excluded.metadata,
                embedding = excluded.embedding,
                indexed_at = excluded.indexed_at,
                first_indexed_at = min(chunks.first_indexed_at, excluded.first_indexed_at)
            """,
            [
                (c.id, c.source, c.text, json.dumps(c.metadata), np.asarray(e, dtype=np.float32).tobytes(), now, now)
                for c, e in zip(chunks, embeddings, strict=True)
            ],
        )
        self._conn.execute(
            "DELETE FROM pruned_supersession_holds WHERE source IN (SELECT value FROM json_each(?))",
            (json.dumps(sorted({chunk.source for chunk in chunks})),),
        )

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        self._check_batch(chunks, embeddings)
        with self._write():
            self._insert(chunks, embeddings, _now())
            self._bump()
        return len(chunks)

    def delete_sources(self, sources: list[str], *, withdraw: bool = False, mark_forgotten: bool = False) -> int:
        """Delete every row of `sources`; the delete and the version bump commit together or not at all.

        Apart, a failed bump would leave the rows gone and every cache keyed on the version (the
        matrix, the supersession map) still serving them, and a retry finds nothing left to delete,
        so nothing would ever move the version.

        A memo that declared `supersedes:` leaves a `SupersessionRecord` in the same transaction,
        as `PgVectorStore.delete_sources` does: a forget keeps retired what it retired, `withdraw`
        gives it back and splices its chain (also for a source a record stands in for).

        The calibration evidence of any fit measured on one of `sources` is deleted too, in the same
        transaction, since its stored test questions quote that source's text.

        `mark_forgotten` is a person's forget or withdraw, never the indexer's prune: each source is
        recorded as forgotten in the same transaction, so a refresh will not index its file again
        (`forgotten_sources`; owner decision 2026-11-25).
        """
        if not sources:
            return 0
        wanted = json.dumps(sources)
        with self._write():
            if mark_forgotten:
                self._conn.executemany(
                    "INSERT INTO audit_events (event_id, event_type, actor, generation_id, source_uri, payload, created_at) "
                    "VALUES (?, ?, 'recall_forget', NULL, ?, '{}', ?)",
                    [(f"evt_{uuid.uuid4().hex}", FORGOTTEN_EVENT, source, _now()) for source in sources],
                )
            entries = self._conn.execute(
                "SELECT source, metadata, first_indexed_at FROM chunks "
                "WHERE source IN (SELECT value FROM json_each(?)) ORDER BY rowid",
                (wanted,),
            ).fetchall()
            decoded = [(source, json.loads(metadata), first) for source, metadata, first in entries]
            clear_holds = sources if mark_forgotten or withdraw else sorted({source for source, _, _ in decoded})
            self._conn.execute(
                "DELETE FROM pruned_supersession_holds WHERE source IN (SELECT value FROM json_each(?))",
                (json.dumps(clear_holds),),
            )
            if not (mark_forgotten or withdraw):
                archived = pruned_hold_rows((source, metadata) for source, metadata, _ in decoded)
                self._conn.executemany(
                    "INSERT INTO pruned_supersession_holds (source, file, policy_digest, targets) VALUES (?, ?, ?, ?)",
                    [(source, file, digest, json.dumps(targets)) for source, file, digest, targets in archived],
                )
            sqlite_record_removals(
                self._conn,
                _supersession_rows(
                    ((metadata, first, source) for source, metadata, first in decoded), include_approval=True,
                ),
                scope=self._table,
                sources=sources,
                withdraw=withdraw,
                created_at=_now(),
            )
            removed = self._conn.execute(
                "DELETE FROM chunks WHERE source IN (SELECT value FROM json_each(?))", (wanted,)
            ).rowcount
            # A fit's test questions are built from its corpus's headings and terms, so the evidence
            # of every fit measured on one of these sources goes with them. Its calibration then
            # refuses to carry forward (fails closed) until the next refit.
            evidence_removed = self._conn.execute(
                "DELETE FROM calibration_evidence WHERE json_valid(sources) AND EXISTS ("
                "SELECT 1 FROM json_each(calibration_evidence.sources) AS fitted "
                "WHERE fitted.key IN (SELECT value FROM json_each(?)))",
                (wanted,),
            ).rowcount
            self._bump()
            if mark_forgotten or removed or evidence_removed:
                self._conn.execute(
                    "INSERT INTO meta(key, value) SELECT ?, value FROM meta WHERE key = 'corpus_version' "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (_LAST_SOURCE_DELETION,),
                )
        return int(removed)

    def approve_supersession(self, claim: HeldSupersession, *, approved_by: str) -> None:
        """Approve the held declaration and replace its semantic graph in one write."""
        with self._write():
            stamp = _now()
            approved_at = datetime.fromisoformat(stamp)
            changed: list[tuple[str, int]] = []
            for rowid, raw in self._conn.execute(
                "SELECT rowid, metadata FROM chunks WHERE source = ?", (claim.source,)
            ).fetchall():
                metadata = json.loads(raw)
                if approve_in(metadata, claim, approved_at):
                    changed.append((json.dumps(metadata), rowid))
            if not changed:
                raise SupersessionNotHeld(claim)
            # Read the fingerprint before the matrix cache can see uncommitted metadata.
            fingerprint = self.corpus_fingerprint()
            self._conn.executemany("UPDATE chunks SET metadata = ? WHERE rowid = ?", changed)
            self._conn.execute(
                "INSERT INTO audit_events (event_id, event_type, actor, generation_id, source_uri, payload, created_at) "
                "VALUES (?, ?, ?, NULL, ?, ?, ?)",
                (f"evt_{uuid.uuid4().hex}", APPROVED_EVENT, approved_by, claim.source,
                 json.dumps(approval_payload(claim, approved_by, self._table)), stamp),
            )
            self._bump()
            self._rebuild_semantic_graph_in_write(fingerprint)

    def restore_forgotten(self, sources: Sequence[str]) -> None:
        """Clear the forgotten mark of `sources`: a person indexed each file by name."""
        for source in self.forgotten_sources(sources):
            self.append_audit_event(RESTORED_EVENT, {}, source_uri=source, actor="recall_index")
