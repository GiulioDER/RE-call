from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from recall.embeddings import (
    Embedder,
    EmbeddingProfile,
    EmbeddingPurpose,
    embed_passages,
    embed_query,
    embedding_profile,
)
from recall.observability import get_logger

_log = get_logger("cache")

#: Path of the shared cache, or a disabling word. Read per call rather than at import, so a test
#: (and a long-lived process) can change it without reloading the module.
ENV_CACHE_PATH = "RECALL_EMBED_CACHE"
#: Ceiling on the cache file's vector bytes. A cache that is on by default and grows without a
#: bound is a disk-full incident waiting for the largest corpus somebody indexes.
ENV_CACHE_MAX_MB = "RECALL_EMBED_CACHE_MAX_MB"
DEFAULT_CACHE_MAX_MB = 512
#: Anything here in `RECALL_EMBED_CACHE` means "no cache", so the feature has an off switch that
#: does not require knowing a path. `""` is included: exporting a variable empty is how a shell
#: script disables something, and reading that as a relative path named "" would be a surprise.
_DISABLED_VALUES = frozenset({"", "0", "off", "no", "false", "none"})
#: Rewrite a hit's recency stamp only when it is this stale. Without it a warm build issues one
#: UPDATE per hit, which is write traffic proportional to the work the cache exists to avoid.
_RECENCY_REWRITE_SECONDS = 3600.0
#: Name of the row in `cache_meta` that counts vector bytes written since the cap was last checked.
_SWEEP_COUNTER = "bytes_since_sweep"
#: The counter's starting value in a file that already holds rows but has never been checked
#: under this code: an upgraded cache may already be far over its cap, and it should be swept on
#: its first write rather than after another sweep interval of growth. Any value at or above
#: every possible interval does it.
_SWEEP_DUE = 1 << 62
#: Chunk metadata key for the digest of the text a chunk was EMBEDDED from, written only when that
#: text differs from the chunk's own (a contextual profile prefixes a title or section). A forget
#: sees the chunk rows, never the embedding text, so this is how it finds those cache entries.
EMBEDDING_TEXT_DIGEST_KEY = "embedding_text_sha256"


def text_digest(text: str) -> str:
    """The digest an entry's `text_sha256` column holds: what a forget erases cache entries by."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_digests(texts: Sequence[tuple[str, dict[str, Any]]]) -> set[str]:
    """The digests chunks' cache entries carry, from `(chunk text, chunk metadata)` pairs: the
    chunk text's own, plus the one the indexer recorded where a contextual profile embedded
    different text (`EMBEDDING_TEXT_DIGEST_KEY`)."""
    digests: set[str] = set()
    for text, metadata in texts:
        digests.add(text_digest(text))
        recorded = metadata.get(EMBEDDING_TEXT_DIGEST_KEY)
        if isinstance(recorded, str):
            digests.add(recorded)
    return digests


def cache_key(
    profile: EmbeddingProfile, dim: int, text: str, purpose: EmbeddingPurpose = "legacy"
) -> str:
    """Content-address an embedding by (complete profile identity, purpose, dim, text).

    Takes the whole `EmbeddingProfile`, not its ID. The ID alone is not an identity: a
    re-provisioned artifact or a context-mode change moves the vectors while the ID stays fixed,
    and a key that misses those serves a vector computed by different weights, or from different
    text, and nothing downstream can tell, and a cache hit is a plausible vector of the right width.
    `EmbeddingProfile.fingerprint` covers every field; see it for what is in the identity and why.

    Deliberately typed to REFUSE a bare string. The previous signature accepted the profile ID,
    so the unsafe call is the one that used to be correct, and a `str | EmbeddingProfile` union
    would have let every existing caller keep the weaker key without noticing.

    ``purpose`` separates the query, passage and legacy encoders: with an asymmetric model the
    same text embeds to different vectors under each, so one key space per purpose is the
    difference between a cache and a correctness bug.
    """
    h = hashlib.sha256()
    for part in (profile.fingerprint(), purpose, str(dim), text):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _max_bytes_from_env() -> int:
    """`RECALL_EMBED_CACHE_MAX_MB`, non-negative; anything malformed falls back to the default.

    Malformed values are IGNORED rather than clamped, and logged, for the reason
    `recall.index._batch_chunks_from_env` gives: a host that sets this is bounding a resource, and
    silently substituting a different bound for the one that was configured is how a machine fills
    a disk under a setting somebody believed was in force. `0` means unbounded.
    """
    default = DEFAULT_CACHE_MAX_MB * 1024 * 1024
    raw = os.environ.get(ENV_CACHE_MAX_MB)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        _log.warning("ignoring malformed %s=%r", ENV_CACHE_MAX_MB, raw)
        return default
    if value < 0:
        _log.warning("ignoring negative %s=%r", ENV_CACHE_MAX_MB, raw)
        return default
    return value * 1024 * 1024


def default_cache_path() -> Path | None:
    """Where the shared embedding cache lives, or None when it is switched off.

    `RECALL_EMBED_CACHE` names a file, or one of `_DISABLED_VALUES` to disable. Unset, the file
    goes under the platform's cache directory, which is the one place an operating system already
    treats as expendable: nothing here is a source of truth, every entry is recomputable from the
    text its key was derived from, and deleting the file costs one re-embed.
    """
    raw = os.environ.get(ENV_CACHE_PATH)
    if raw is not None:
        if raw.strip().lower() in _DISABLED_VALUES:
            return None
        return Path(raw).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_CACHE_HOME")
        root = Path(base) if base else Path.home() / ".cache"
    return root / "recall" / "embeddings.sqlite"


def open_default_cache(*, read_only: bool = False) -> "EmbeddingCache | None":
    """Open the shared cache, or return None if it is disabled or cannot be opened.

    Never raises. This is what the indexing entry points call, and a cache is an optimisation: a
    read-only home directory, a corrupt file or a full disk must cost a re-embed, not the run. The
    failure is logged rather than swallowed, because a cache that is silently never warm looks
    exactly like a cache that is working and expensive.
    """
    path = None
    try:
        # Inside the try: `Path.home()` raises RuntimeError for a uid with no home directory
        # (a scrubbed service environment), which would otherwise abort the run the cache only
        # speeds up (CCA DEPLOY-002).
        path = default_cache_path()
        if path is None or (read_only and not path.is_file()):
            return None
        return EmbeddingCache(path, read_only=read_only)
    except (sqlite3.Error, OSError, RuntimeError) as exc:
        _log.warning("embedding cache unavailable at %s (%s); continuing without it", path, exc)
        return None


@contextmanager
def default_cache(*, read_only: bool = False) -> Iterator["EmbeddingCache | None"]:
    """Hold the shared cache open for one block, closing it however the block ends.

    The indexing entry points use this rather than `open_default_cache` directly, so that the one
    thing a caller can get wrong — leaving a SQLite connection open on a file every other recall
    process wants to write — is not something a caller has to remember. Yields None when the cache
    is disabled or unopenable. Read-only access also yields None for an absent cache.
    """
    cache = open_default_cache(read_only=read_only)
    try:
        yield cache
    finally:
        if cache is not None:
            cache.close()


class EmbeddingCache:
    """Content-addressed embedding cache backed by SQLite.

    Keyed by :func:`cache_key`, so an entry is bound to the complete embedder identity and to the
    encoder purpose. Identical content is embedded once and reused **across tenants, generations,
    corpora and processes**: the key contains nothing scoped to any of them, which is what makes a
    rebuild that changes a pipeline fingerprint without changing any chunk text free, rather than a
    full pass through a metered API.

    Two properties this class must keep, because it is on by default at the indexing entry points:

    - **Bounded.** Vector bytes are capped (`RECALL_EMBED_CACHE_MAX_MB`, default 512 MB) and the
      least recently used entries are evicted past it.
    - **Never fatal.** A failed read degrades this object to a permanent no-op (every read a miss,
      every write dropped), and a failed write only stops writing, so a cache on a read-only mount
      keeps serving hits. Either logs one warning rather than failing a run that would otherwise
      have succeeded at the cost of embedding.
    """

    def __init__(
        self, path: str | Path, *, max_bytes: int | None = None, read_only: bool = False
    ) -> None:
        """Open the cache at ``path``. Read-only access skips creation and migration.

        ``max_bytes`` overrides `RECALL_EMBED_CACHE_MAX_MB`; ``0`` means unbounded. Unlike
        `open_default_cache`, this DOES raise if the file cannot be opened: a caller naming a path
        is configuring something, and a silent fallback would leave them measuring a cache that is
        not there.
        """
        self._path = Path(path)
        self._max_bytes = _max_bytes_from_env() if max_bytes is None else max_bytes
        self._degraded = False
        #: Writes are given up on separately from reads, because the two fail independently: a
        #: cache file on a read-only mount (a baked CI image, a shared corpus) still answers every
        #: lookup correctly, and turning the whole object off at the first failed write would throw
        #: away the hits it was built to serve.
        self._writes_disabled = read_only
        #: Vectors served and vectors computed since this object was opened. Exposed so a caller
        #: can report what the cache actually did rather than assert that it did something.
        self.hits = 0
        self.misses = 0
        if read_only:
            self._conn = sqlite3.connect(f"{self._path.absolute().as_uri()}?mode=ro", uri=True)
            return
        if self._path.parent and not self._path.parent.exists():
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path))
        # WAL plus a busy timeout, because one cache file is shared: two checkouts indexing
        # different corpora, a build and a query, a hook and an editor. Under the default rollback
        # journal a concurrent reader and writer exclude each other and raise "database is locked"
        # immediately rather than waiting. WAL is refused on some filesystems (network shares,
        # some container mounts); that is a throughput property, not a correctness one, so it is
        # the one statement here allowed to fail.
        with suppress(sqlite3.Error):
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        # Durability is deliberately weak: every row is recomputable from the text its key was
        # derived from, so a torn write after a power loss costs one re-embed and nothing else.
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vec TEXT NOT NULL)"
        )
        self._migrate()
        self._conn.commit()
        self._ensure_sweep_counter()

    # ---- storage ---------------------------------------------------------------------------
    #
    # Vectors are stored as packed little-endian float32 in the `vec` column, which is declared
    # TEXT. That is neither an accident nor a type error: a SQLite column has affinity rather than
    # a type, and a TEXT-affinity column stores a BLOB as a BLOB (affinity converts numbers to
    # text, never blobs). Reusing the column is what lets a cache file written by an older recall,
    # whose rows hold JSON text, keep serving hits after an upgrade instead of re-embedding its
    # whole corpus. `_decode` dispatches on the storage class of the value it actually finds.
    #
    # float32 rather than float64 because `pgvector`'s `vector` type IS float32: a vector that
    # round-trips through this cache cannot lose precision the corpus would have kept. The one
    # consumer that sees any difference is an in-process float64 comparison (a benchmark scoring
    # in numpy), where it is ~1e-7 relative and cannot reorder a ranking.

    @staticmethod
    def _encode(vec: list[float]) -> bytes:
        return struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))

    @staticmethod
    def _decode(raw: object) -> list[float] | None:
        if isinstance(raw, bytes):
            if len(raw) % 4:
                return None  # truncated write: treat as a miss and recompute
            return list(struct.unpack(f"<{len(raw) // 4}f", raw))
        if isinstance(raw, str):
            try:
                return [float(x) for x in json.loads(raw)]
            except (ValueError, TypeError):
                return None
        return None

    def _has_column(self, name: str) -> bool:
        return any(row[1] == name for row in self._conn.execute("PRAGMA table_info(embeddings)"))

    def _migrate(self) -> None:
        """Add `used_at` and its index to a file that lacks them, safely under concurrent opens.

        Check, then lock, then check again. Two processes opening one new file at the same moment
        both found the column missing, both ran the ALTER, and the second died at startup with
        `duplicate column name: used_at` (three `recall_aml` services on one fresh cache path,
        2026-10-05). `BEGIN IMMEDIATE` takes the write lock before the decision, so the loser waits
        out `busy_timeout`, then re-reads the schema and finds nothing to do.

        The unlocked first check is what keeps an up-to-date file lock-free: callers that open per
        call (the AML service's cached embedder did) open on every hit, and a read-only file
        must still open to serve its reads.
        """
        if not self._has_column("used_at"):
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if not self._has_column("used_at"):
                    self._conn.execute("ALTER TABLE embeddings ADD COLUMN used_at REAL")
                self._conn.commit()
            except BaseException:
                with suppress(sqlite3.Error):
                    self._conn.rollback()
                raise
        self._conn.execute("CREATE INDEX IF NOT EXISTS embeddings_used_at ON embeddings (used_at)")
        if self._has_column("text_sha256"):
            return
        # The digest of the embedded text, so a forget can erase a text's entries under every
        # embedder identity (`erase_digests`); the key alone is a one-way hash that names no text.
        # A file that cannot take it (a read-only cache from an older recall) still serves reads,
        # and is not written: a row without the digest is one no forget could find.
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            if not self._has_column("text_sha256"):
                self._conn.execute("ALTER TABLE embeddings ADD COLUMN text_sha256 TEXT")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS embeddings_text_sha256 ON embeddings (text_sha256)"
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            with suppress(sqlite3.Error):
                self._conn.rollback()
            self._stop_writing(exc)

    def _ensure_sweep_counter(self) -> None:
        """Create the file's bytes-since-sweep counter, which is what makes the cap bind.

        The counter lives in the FILE rather than on this object because callers open a fresh
        instance per call (the AML service's cached embedder did, so that worker threads never
        shared a connection). A per-instance counter restarted at zero with every one of them,
        never reached the sweep interval, and so never ran the cap: AML harness caches reached
        7.7 GB and 11 GB against the 512 MB default. In the file, every instance and every process
        adds to one total, updated in the same transaction as the rows it counts.

        A file that cannot take the table (a read-only cache from an older recall) still serves
        its reads; it just stops being written, which is what a failed write would do anyway.

        Read before writing, because callers that open per call open on every HIT too, and an
        unconditional insert would put a write lock on the path of every one of them.
        """
        try:
            if self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'cache_meta'"
            ).fetchone() and self._conn.execute(
                "SELECT 1 FROM cache_meta WHERE name = ?", (_SWEEP_COUNTER,)
            ).fetchone():
                return
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS cache_meta (name TEXT PRIMARY KEY, value INTEGER NOT NULL)"
            )
            # Only a file that already holds rows can already be over its cap. A new one starts
            # at zero, so its sweeps fall exactly where they always have.
            has_rows = self._conn.execute("SELECT 1 FROM embeddings LIMIT 1").fetchone()
            self._conn.execute(
                "INSERT OR IGNORE INTO cache_meta (name, value) VALUES (?, ?)",
                (_SWEEP_COUNTER, _SWEEP_DUE if has_rows else 0),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            with suppress(sqlite3.Error):
                self._conn.rollback()
            self._stop_writing(exc)

    def _degrade(self, exc: Exception) -> None:
        if not self._degraded:
            self._degraded = True
            _log.warning(
                "embedding cache at %s failed (%s); continuing without it for this process",
                self._path,
                exc,
            )

    def _stop_writing(self, exc: Exception) -> None:
        if not self._writes_disabled:
            self._writes_disabled = True
            _log.warning(
                "embedding cache at %s is not writable (%s); serving reads only", self._path, exc
            )

    # ---- reads and writes ------------------------------------------------------------------

    def get(self, key: str) -> list[float] | None:
        return self.get_many([key]).get(key)

    def get_many(
        self, keys: list[str], *, texts: list[str] | None = None
    ) -> dict[str, list[float]]:
        """Look up many keys, counting the hits and recording that they were used.

        ``texts``, aligned with ``keys``, are the texts the keys were derived from. A hit on an
        entry that records no digest (written by 0.15.0 or earlier) is given its text's, so a
        forget can find it from then on; only those entries are written.

        One bound statement per key rather than an `IN (...)` list built by interpolation: the
        lookup is a primary-key probe in an in-process database, the caller's batch is a chunk
        batch rather than a corpus, and a query with no interpolated SQL at all cannot grow an
        injection or a host-parameter-limit bug later.
        """
        if self._degraded or not keys:
            return {}
        # A file whose writes are off may lack the digest column (`_migrate`), and could not
        # record a digest anyway.
        text_of = (
            dict(zip(keys, texts, strict=True))
            if texts is not None and not self._writes_disabled
            else {}
        )
        if self._writes_disabled:
            select = "SELECT vec, NULL FROM embeddings WHERE key = ?"
        elif text_of:
            select = "SELECT vec, used_at, text_sha256 FROM embeddings WHERE key = ?"
        else:
            select = "SELECT vec, used_at FROM embeddings WHERE key = ?"
        unique = list(dict.fromkeys(keys))
        found: dict[str, list[float]] = {}
        stale: list[str] = []
        undigested: dict[str, str] = {}
        stale_before = time.time() - _RECENCY_REWRITE_SECONDS
        try:
            for key in unique:
                row = self._conn.execute(select, (key,)).fetchone()
                if row is None:
                    continue
                vec = self._decode(row[0])
                if vec is not None:
                    found[key] = vec
                    if not self._writes_disabled and (row[1] is None or row[1] < stale_before):
                        stale.append(key)
                    if text_of and row[2] is None:
                        undigested[key] = text_digest(text_of[key])
        except sqlite3.Error as exc:
            self._degrade(exc)
            return {}
        # Only stale stamps are rewritten: an UPDATE takes the file's single write lock even when
        # it matches nothing, so touching every hit made each warm lookup queue behind any writer
        # for up to the busy timeout (CCA PERF-002).
        self._touch(stale, undigested)
        self.hits += len(found)
        self.misses += len(unique) - len(found)
        return found

    def _touch(self, keys: list[str], digests: dict[str, str] | None = None) -> None:
        """Record that these entries were used, and give the ``digests`` keys their digest.

        Failing here must not cost the caller its hits.
        """
        if not (keys or digests) or self._writes_disabled:
            return
        now = time.time()
        stale_before = now - _RECENCY_REWRITE_SECONDS
        try:
            self._conn.executemany(
                "UPDATE embeddings SET used_at = ? WHERE key = ? "
                "AND (used_at IS NULL OR used_at < ?)",
                [(now, key, stale_before) for key in keys],
            )
            self._conn.executemany(
                "UPDATE embeddings SET text_sha256 = ? WHERE key = ? AND text_sha256 IS NULL",
                [(digest, key) for key, digest in (digests or {}).items()],
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            # A failed statement leaves sqlite3's implicit transaction open; without the rollback
            # the connection holds a read snapshot for life, serving stale misses and blocking
            # every process's WAL checkpoint (CCA BUG-002).
            with suppress(sqlite3.Error):
                self._conn.rollback()
            self._stop_writing(exc)

    def put(self, key: str, vec: list[float]) -> None:
        self.put_many([(key, vec)])

    def put_many(
        self, items: list[tuple[str, list[float]]], *, texts: list[str] | None = None
    ) -> None:
        """Write many vectors in ONE transaction, then enforce the size cap.

        ``texts`` are the texts the vectors were embedded from, aligned with ``items``; their
        digests are what `erase_digests` finds them by. A row written without one is never erased
        by a forget, only by eviction.

        One commit per vector was the previous behaviour, and that is an fsync per vector: on a
        corpus of any size a cache written that way can cost more than the local embedding it
        saves.

        The bytes written are added to the file's own counter (see `_ensure_sweep_counter`) in the
        same transaction, so the sweep is due after a sweep interval of writes to the FILE, however
        many instances or processes made them.
        """
        if self._degraded or self._writes_disabled or not items:
            return
        now = time.time()
        digests = [text_digest(text) for text in texts] if texts is not None else [None] * len(items)
        rows = [
            (key, self._encode(vec), now, digest)
            for (key, vec), digest in zip(items, digests, strict=True)
        ]
        written = sum(len(row[1]) for row in rows)
        sweep_due = False
        try:
            self._conn.executemany(
                "INSERT OR REPLACE INTO embeddings (key, vec, used_at, text_sha256) "
                "VALUES (?, ?, ?, ?)",
                rows,
            )
            if self._max_bytes > 0:
                self._conn.execute(
                    "UPDATE cache_meta SET value = value + ? WHERE name = ?",
                    (written, _SWEEP_COUNTER),
                )
                row = self._conn.execute(
                    "SELECT value FROM cache_meta WHERE name = ?", (_SWEEP_COUNTER,)
                ).fetchone()
                sweep_due = row is None or int(row[0]) >= self._sweep_interval()
                if sweep_due:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO cache_meta (name, value) VALUES (?, 0)",
                        (_SWEEP_COUNTER,),
                    )
            self._conn.commit()
        except sqlite3.Error as exc:
            with suppress(sqlite3.Error):
                self._conn.rollback()
            self._stop_writing(exc)
            return
        if sweep_due:
            try:
                self._evict_over_cap()
            except sqlite3.Error as exc:
                with suppress(sqlite3.Error):
                    self._conn.rollback()
                self._stop_writing(exc)

    def _sweep_interval(self) -> int:
        """How many written bytes may accumulate before the cap is re-checked.

        A hundredth of the cap, floored at a megabyte: the check is a SUM over the table, and
        running one per write would make a cached QUERY (one vector, one `put`) pay a full scan.
        The cap can be overshot by this much between sweeps, which is a trade made explicitly
        rather than slack nobody chose.

        Never MORE than the cap itself, which is what keeps the floor from swallowing a small one:
        at a 4 MB cap a megabyte of slack is a quarter of the budget, and at a cap of a few
        kilobytes the floor alone would mean the sweep never ran at all.
        """
        return min(max(1024 * 1024, self._max_bytes // 100), self._max_bytes)

    def _evict_over_cap(self) -> None:
        """Drop least recently used entries until the vector bytes are back under the cap.

        Evicts to 90% of the cap rather than to the cap, so a build sitting exactly at the boundary
        does not pay an eviction scan on every batch it writes.
        """
        if self._max_bytes <= 0:
            return
        row = self._conn.execute("SELECT COALESCE(SUM(length(vec)), 0) FROM embeddings").fetchone()
        used = int(row[0]) if row else 0
        if used <= self._max_bytes:
            return
        target = int(self._max_bytes * 0.9)
        victims: list[str] = []
        # A lazy cursor over the `used_at` index: only as many rows as it takes to free the
        # overage are read, which matters because this runs precisely when the cache is large. It
        # ordered by `COALESCE(used_at, 0)`, which no index serves, so SQLite sorted the whole
        # table first (CCA PERF-003). NULL already sorts first in ascending order.
        cursor = self._conn.execute(
            "SELECT key, length(vec) FROM embeddings ORDER BY used_at ASC, rowid ASC"
        )
        for key, size in cursor:
            victims.append(str(key))
            used -= int(size)
            if used <= target:
                break
        cursor.close()
        self._conn.executemany(
            "DELETE FROM embeddings WHERE key = ?", [(key,) for key in victims]
        )
        self._conn.commit()
        _log.info("embedding cache evicted %d entries to stay under its size cap", len(victims))

    def erase_digests(self, digests: set[str]) -> int:
        """Delete every entry embedded from a text with one of these digests, and return how many.

        Every embedder identity, purpose and width at once, since the digest is of the text alone.
        `secure_delete` zeroes the freed cells, and a TRUNCATE checkpoint copies those pages over
        the old ones and empties the write-ahead log, as `LiteStore.erasing` does for the store:
        a plain DELETE leaves the vector's bytes in a free page until something reuses it.

        Raises on failure, rather than degrading as a read does: the caller is a forget, which
        must report that the vectors are still here. That includes a checkpoint a reader kept
        from finishing, which leaves the vectors' old pages in the file and its log.
        """
        if not digests:
            return 0
        prior = int(self._conn.execute("PRAGMA secure_delete").fetchone()[0])
        self._conn.execute("PRAGMA secure_delete = ON")
        try:
            removed = self._conn.executemany(
                "DELETE FROM embeddings WHERE text_sha256 = ?", [(d,) for d in sorted(digests)]
            ).rowcount
            self._conn.commit()
        except BaseException:
            with suppress(sqlite3.Error):
                self._conn.rollback()
            raise
        finally:
            self._conn.execute(f"PRAGMA secure_delete = {prior}")
        # (busy, log frames, checkpointed frames): (0, -1, -1) outside WAL mode, where nothing
        # is pending; in WAL mode a finished copy has checkpointed every frame.
        busy, logged, copied = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if busy or logged != copied:
            raise sqlite3.OperationalError(
                f"a reader of {self._path} blocked the checkpoint, so erased vectors may stay in "
                "the file and its log"
            )
        return removed

    def undigested(self) -> int:
        """How many entries record no digest of their text, so no forget can find them."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM embeddings WHERE text_sha256 IS NULL"
        ).fetchone()
        return int(row[0])

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "EmbeddingCache":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def erase_cached_digests(digests: set[str]) -> tuple[int, int]:
    """Erase these texts' entries from the shared cache: (how many went, how many it could not tell).

    The second count is of entries that record no digest (`EmbeddingCache.undigested`), any of
    which may hold one of these texts. Both are 0 when the cache is off or absent.

    The cache `RECALL_EMBED_CACHE` names in THIS process, which is the one this process's indexing
    wrote. An absent file is not created, and a failure raises (`EmbeddingCache.erase_digests`).
    """
    path = default_cache_path()
    if not digests or path is None or not path.exists():
        return 0, 0
    with EmbeddingCache(path) as cache:
        return cache.erase_digests(digests), cache.undigested()


def embed_with_cache(
    embedder: Embedder,
    texts: list[str],
    cache: EmbeddingCache | None,
    *,
    purpose: EmbeddingPurpose = "legacy",
) -> list[list[float]]:
    """Return one vector per text, serving cached hits and embedding only the misses.

    Misses are deduplicated and embedded in a SINGLE batched call (order preserved) and written
    back, so a re-index of a corpus where most chunks are unchanged only pays to embed what
    actually changed. With ``cache=None`` nothing is read or written, and the texts go to the
    encoder ``purpose`` selects: ``embed_query`` per text, ``embed_passages``, or
    ``embedder.embed`` for the legacy default. A grouped (contextualized) embedder is refused for
    passages whatever cache is passed.
    """
    if purpose == "passage" and callable(getattr(embedder, "embed_document_groups", None)):
        raise ValueError(
            "contextualized document passages cannot use the per-text embedding cache; "
            "the vector depends on the complete ordered document group"
        )

    def _embed(values: list[str]) -> list[list[float]]:
        if purpose == "query":
            return [embed_query(embedder, value) for value in values]
        if purpose == "passage":
            return embed_passages(embedder, values)
        return embedder.embed(values)

    if cache is None:
        return _embed(texts)
    profile = embedding_profile(embedder)
    keys = [cache_key(profile, embedder.dim, t, purpose) for t in texts]
    cached = cache.get_many(keys, texts=texts)
    # Deduplicated by KEY, not by text: two identical texts share a key by construction, and a
    # corpus repeats itself (a licence header, a template, the same memo filed twice). Embedding
    # one of them twice inside a single call is spend with a known answer.
    missing: dict[str, str] = {}
    for key, text in zip(keys, texts):
        if key not in cached and key not in missing:
            missing[key] = text
    if missing:
        miss_keys = list(missing)
        fresh = _embed([missing[key] for key in miss_keys])
        if len(fresh) != len(miss_keys):
            # A hosted embedder dropping one item used to be absorbed here: the unstrict zip
            # left the unfilled slot as None and the filter below removed it, so the caller
            # got N-1 vectors for N texts and the misalignment surfaced two layers later as a
            # cryptic length mismatch — after the embedding spend. Name the fault at its
            # source instead.
            raise RuntimeError(
                f"embedder {embedder.name!r} returned {len(fresh)} vectors for "
                f"{len(miss_keys)} texts; the Embedder contract is one vector per input"
            )
        cache.put_many(list(zip(miss_keys, fresh)), texts=[missing[key] for key in miss_keys])
        cached.update(zip(miss_keys, fresh))
    results = [cached.get(key) for key in keys]
    filled = [r for r in results if r is not None]
    if len(filled) != len(texts):
        raise RuntimeError(
            f"embedding cache produced {len(filled)} vectors for {len(texts)} texts; "
            f"a cache hit vanished mid-call"
        )
    return filled


def embed_query_with_cache(
    embedder: Embedder, text: str, cache: EmbeddingCache | None
) -> list[float]:
    """Query-specific cache path whose entries cannot alias passage vectors."""
    return embed_with_cache(embedder, [text], cache, purpose="query")[0]
