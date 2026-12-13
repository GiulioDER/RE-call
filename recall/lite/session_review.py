"""Opt-in retrieval over a local, explicitly exported session archive."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

from recall.chunking import chunk_text
from recall.embeddings import embed_passages, embedding_profile_id
from recall.lite.store import LiteStore
from recall.retriever import HybridRetriever
from recall.types import Chunk

if TYPE_CHECKING:
    from recall.embeddings import Embedder


ARCHIVE_TENANT = "session-review"
CONTEXT_CHARS = 33_000
_LANE_SIZE = 20
_RRF_K = 60
_RECIPE = "session-rrf-v1"
_BATCH_SIZE = 64
_TERM = re.compile(r"[^\W_][\w.#-]*")
# Keep common question words out of the full-session lane. Keep identifiers intact.
_STOP = frozenset(
    "a about after all also an and any are as at be been before but by can could did do does done "
    "exactly for from gave get give got had has have how i if in into is it its of on or our over "
    "should so than that the their them then there these they this to under up use used using via "
    "was we were what when where which who whom why will with would you your".split()
)


@dataclass(frozen=True)
class Session:
    source: str
    date: str
    title: str
    body: str


@dataclass(frozen=True)
class Excerpt:
    source: str
    date: str
    title: str
    body: str
    rank: int
    truncated: bool


def _sessions(path: Path) -> Iterator[Session]:
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError
                source, date, title, body = (record.get(field) for field in ("source", "date", "title", "body"))
                if not (isinstance(source, str) and isinstance(date, str)
                        and isinstance(title, str) and isinstance(body, str)):
                    raise ValueError
                if not source.strip() or not body.strip() or "\0" in source + title + body:
                    raise ValueError
                when = datetime.fromisoformat(date)
                if when.tzinfo is None:
                    if date != when.date().isoformat():
                        raise ValueError
                    when = when.replace(tzinfo=timezone.utc)
                # Fixed precision keeps chronology sortable even across offset and precision differences.
                yield Session(source, when.astimezone(timezone.utc).isoformat(timespec="microseconds"), title, body)
            except (ValueError, OverflowError) as exc:
                raise ValueError(
                    f"archive line {number} needs source, title and body strings and an ISO date "
                    "or timezone-aware datetime"
                ) from exc


class _ArchiveStore(LiteStore):
    """The two retrieval lanes and their original session bodies share one SQLite snapshot."""

    _accepts_session_archive = True

    def create_archive(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE review_sessions (
                id INTEGER PRIMARY KEY,
                source TEXT UNIQUE NOT NULL,
                date TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE review_fts USING fts5(
                title, body, content='review_sessions', content_rowid='id',
                tokenize='porter unicode61'
            );
            """
        )

    def add_session(self, session: Session) -> int:
        try:
            cursor = self._conn.execute(
                "INSERT INTO review_sessions(source, date, title, body) VALUES (?, ?, ?, ?)",
                (session.source, session.date, session.title, session.body),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("archive source identifiers must be unique") from exc
        position = cursor.lastrowid
        if position is None:
            raise ValueError("session archive could not assign a position")
        self._conn.execute(
            "INSERT INTO review_fts(rowid, title, body) VALUES (?, ?, ?)",
            (position, session.title, session.body),
        )
        return position

    def seal(self, embedder_name: str, profile: str) -> None:
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES ('review_recipe', ?), ('review_embedder', ?), "
            "('review_profile', ?), ('review_version', (SELECT value FROM meta WHERE key='corpus_version'))",
            (_RECIPE, embedder_name, profile),
        )

    def archive_identity(self) -> dict[str, str]:
        return _identity(self._conn)

    def lexical(self, query: str, limit: int) -> Iterator[int]:
        terms = dict.fromkeys(term.rstrip(".#-").lower() for term in _TERM.findall(query))
        match = " OR ".join(f'"{term}"' for term in terms if len(term) > 1 and term not in _STOP)
        if not match:
            return
        rows = self._conn.execute(
            "SELECT rowid FROM review_fts WHERE review_fts MATCH ? "
            "ORDER BY bm25(review_fts, 4.0, 1.0), rowid LIMIT ?",
            (match, limit),
        )
        for (position,) in rows:
            yield position

    def hybrid(self, query: str, embedder: Embedder) -> list[int]:
        session_count = self._conn.execute("SELECT COUNT(*) FROM review_sessions").fetchone()[0]
        target = min(_LANE_SIZE, session_count)
        chunk_count = self.count()
        depth = min(_LANE_SIZE, chunk_count)
        while True:
            hits = HybridRetriever(self, embedder, candidate_k=depth).search(query, k=2 * depth).hits
            ranking = list(dict.fromkeys(int(hit.chunk.source) for hit in hits))
            if len(ranking) >= target or depth == chunk_count:
                return ranking
            depth = min(depth * 2, chunk_count)

    def excerpts(self, ranking: Iterable[int]) -> list[Excerpt]:
        remaining = CONTEXT_CHARS
        excerpts = []
        for rank, position in enumerate(ranking, 1):
            if remaining == 0:
                break
            row = self._conn.execute(
                "SELECT source, date, title, body FROM review_sessions WHERE id = ?", (position,),
            ).fetchone()
            if row is None:
                raise ValueError("a ranked session is missing from the archive")
            source, date, title, body = row
            text = body[:remaining]
            excerpts.append(Excerpt(source, date, title, text, rank, len(text) < len(body)))
            remaining -= len(text)
        return sorted(excerpts, key=lambda excerpt: (excerpt.date, excerpt.rank))


def _fuse(lexical: list[int], hybrid: list[int]) -> list[int]:
    lanes = [{sid: rank for rank, sid in enumerate(lane[:_LANE_SIZE], 1)} for lane in (lexical, hybrid)]

    def key(sid: int) -> tuple[float, int, int]:
        positions = [lane[sid] for lane in lanes if sid in lane]
        return (-sum(1 / (_RRF_K + position) for position in positions), min(positions), sid)

    return sorted(lanes[0].keys() | lanes[1].keys(), key=key)


def _archive_chunks(store: _ArchiveStore, export: Path) -> Iterator[Chunk]:
    for session in _sessions(export):
        position = store.add_session(session)
        for ordinal, text in enumerate(chunk_text(session.body)):
            yield Chunk(f"{position}-{ordinal}", str(position), text, {"ord": ordinal})


def build_archive(export: Path, archive: Path, embedder_name: str, embedder: Embedder) -> int:
    """Publish a complete new archive, with an atomic no-overwrite operation."""
    if archive.exists() or archive.is_symlink():
        raise FileExistsError("choose a new archive path")
    with tempfile.TemporaryDirectory(prefix=".session-review-", dir=archive.parent) as scratch:
        staging = Path(scratch) / "archive.sqlite"
        with _ArchiveStore(staging, dim=embedder.dim, tenant=ARCHIVE_TENANT) as store:
            store.create_archive()
            count = 0
            pending = _archive_chunks(store, export)
            while chunks := list(islice(pending, _BATCH_SIZE)):
                vectors = embed_passages(embedder, [chunk.text for chunk in chunks])
                count += store.upsert(chunks, vectors)
            if count == 0:
                raise ValueError("the export has no sessions")
            store.seal(embedder_name, embedding_profile_id(embedder))
        with closing(sqlite3.connect(staging)) as connection:
            connection.execute("PRAGMA journal_mode=DELETE")
        staging.chmod(0o600)
        os.link(staging, archive)
    return count


def _identity(connection: sqlite3.Connection) -> dict[str, str]:
    keys = ("tenant", "review_recipe", "review_embedder", "review_profile", "review_version", "corpus_version")
    meta = dict(connection.execute("SELECT key, value FROM meta WHERE key IN (?, ?, ?, ?, ?, ?)", keys))
    if (meta.keys() != set(keys) or meta["tenant"] != ARCHIVE_TENANT or meta["review_recipe"] != _RECIPE
            or meta["review_version"] != meta["corpus_version"]):
        raise ValueError("expected an intact session review archive")
    return meta


def archive_embedder(archive: Path) -> str:
    """Check identity without opening an unrelated store for writes."""
    with closing(sqlite3.connect(f"{archive.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        return _identity(connection)["review_embedder"]


def review_archive(archive: Path, query: str, arm: str, embedder: Embedder) -> list[Excerpt]:
    if arm not in {"bm25", "hybrid", "fusion"}:
        raise ValueError("review arm must be bm25, hybrid or fusion")
    with _ArchiveStore(archive, dim=embedder.dim, tenant=ARCHIVE_TENANT, readonly=True) as store, store.snapshot():
        if store.archive_identity()["review_profile"] != embedding_profile_id(embedder):
            raise ValueError("the archive was built with a different embedding profile")
        if arm == "bm25":
            return store.excerpts(store.lexical(query, -1))
        hybrid = store.hybrid(query, embedder)
        ranking = hybrid if arm == "hybrid" else _fuse(list(store.lexical(query, _LANE_SIZE)), hybrid)
        return store.excerpts(ranking)
