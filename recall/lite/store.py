"""`LiteStore`: the chunk store on one SQLite file, for a local install with no database server.

It answers the same calls the existing code makes on `PgVectorStore` (`recall.index.Indexer`,
`recall.retriever.HybridRetriever` and the calibration measurement), duck-typed as that code
already is, so none of that code changes:

* **Dense leg.** Every embedding sits in one normalised float32 matrix, rebuilt when the corpus
  changes, and a query is an exact cosine over all of it. At a local memory's size (thousands to
  tens of thousands of chunks) that costs milliseconds, and an exact search can only match or
  beat pgvector's approximate HNSW walk.
* **Keyword leg.** SQLite FTS5 with the Porter stemmer, ranked by PostgreSQL's own `ts_rank`
  formula rather than FTS5's BM25. The query is the OR of its terms minus PostgreSQL's English
  stop words, the shape `PgVectorStore._query_sparse` builds with `to_tsvector('english', ...)`.
  With every lexeme at the default weight D (0.1) and no length normalisation, which is how the
  Postgres store calls it, `ts_rank` over an OR query is the mean over the query's terms of
  ``0.1 * (1 + 1/4 + ... + 1/tf**2) / 1.64493406685`` (tsrank.c `calc_rank_or`, occurrences capped at
  255 as a tsvector caps retained positions, with positions at or beyond 16383 collapsed to one),
  plus the store's 0.25 boost for a matching number. The counts
  come from FTS5's own index (`fts5vocab`), so stemming is the tokenizer's on both sides. Measured
  2026-10-07 on the memory corpus: BM25 agreed with Postgres on 0.40 of the keyword top 10 and
  0.62 of the fused top 5 (a private measurement), which is why this leg copies the formula.
  Postgres breaks rank ties by physical row order, which no other store can reproduce; this one
  breaks them by chunk id.
* **Writes.** `replace_sources` keeps `first_indexed_at` across a re-index and also deletes by
  `(project, root-relative file)`, as the Postgres store does, so a memo re-indexed from another
  root replaces its old rows instead of landing beside them.

One file holds one tenant and one embedding width, both recorded on creation; opening it with a
different one is refused rather than mixed. It is a local store that several processes on one
machine may share (two MCP servers, a CLI beside them): each write transaction takes SQLite's own
lock, and the longer operations queue on the file's write and refit lanes
(`recall.lite.writer_lock`).
"""

from __future__ import annotations

import functools
import json
import re
import sqlite3
import threading
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall.calibration_v2 import CalibrationResolution
from recall.chunk_records import (
    FORGET_SOURCE_ALIASES,
    FORGET_SOURCE_CHUNKS,
    PRUNE_SOURCE_CHUNKS,
    ChunkRecord,
    latest_chunk_records,
    sources_by_name,
)
from recall.db_constants import DEFAULT_TABLE
from recall import eval_clock
from recall.errors import RecallError
from recall.idempotency_receipts import ANY_OPERATION
from recall.lite.graph import GRAPH_SCHEMA, clear_graph
from recall.semantic_graph._model import GraphReadiness, SemanticGraphProjection
from recall.observability import get_logger
from recall.scope import FACET_METADATA_KEY, Scope, _source_prefix_regex_pattern, coerce_scope, group_expression
from recall.state_dir import make_parent
from recall.supersession import (
    EdgeCandidates,
    SupersessionGraph,
    SupersessionRecord,
    chunk_supersedes_targets,
    resolve_supersession_graph,
)
from recall.supersession_records import (
    erasure_subjects,
    records_matching,
    sqlite_record_removals,
    sqlite_records,
)
from recall.types import Chunk, ScoredChunk

if TYPE_CHECKING:
    from recall.rescue_build import RescueRoots

#: A DSN naming a lite store: ``sqlite:///path/to/memory.db``.
LITE_DSN_PREFIX = "sqlite:///"
SCHEMA_VERSION = "1"
#: Audit events that keep a memo a person forgot out of every walk of its folder until its file is
#: indexed by name (`LiteStore.forgotten_sources`). Names only; the payload is empty.
FORGOTTEN_EVENT = "memo_forgotten"
RESTORED_EVENT = "memo_restored"
#: The order that makes the first `calibrations` row the one in force, shared by every reader
#: (the store, `recall.lite.inspect`) so the doctor reports the calibration search serves.
LATEST_CALIBRATION_ORDER = "ORDER BY created_at DESC, rowid DESC"


def generation_id_for(fingerprint: str) -> str:
    """The lite generation id of a corpus fingerprint, in the place a Postgres generation id goes."""
    return "lite-" + fingerprint[:16]


def corpus_fingerprint_of(rows: Iterable[tuple[str, str, bytes]]) -> str:
    """`LiteStore.corpus_fingerprint` from every chunk's `(id, text, embedding)`: the one place that
    says what the lite generation id hashes, so a reader without a store agrees (CCA CODE-005)."""
    from recall.lite.calibration import corpus_digest

    return corpus_digest(list(rows))


def corpus_fingerprint_of_hashed(rows: Iterable[tuple[str, bytes, bytes]]) -> str:
    """`corpus_fingerprint_of` from `(id, sha256 of the text, sha256 of the vector)`: the same
    value, for a reader that streamed the rows once and kept only their hashes (CCA PERF-002)."""
    from recall.lite.calibration import corpus_digest_hashed

    return corpus_digest_hashed(rows)


_log = get_logger("lite.store")

#: PostgreSQL's English stop word list (`english.stop`), so both stores drop the same words from a
#: keyword query.
ENGLISH_STOP_WORDS = frozenset(
    """i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she
    her hers herself it its itself they them their theirs themselves what which who whom this that
    these those am is are was were be been being have has had having do does did doing a an the and
    but if or because as until while of at by for with about against between into through during
    before after above below to from up down in out on off over under again further then once here
    there when where why how all any both each few more most other some such no nor not only own same
    so than too very s t can will just don should now""".split()
)
_TERM = re.compile(r"[^\W_]+", re.UNICODE)
_NUMERIC_TOKEN = re.compile(
    r"(?<![\w.])[+-]?(?:[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)%?(?![\w.])"
)
_GROUPED_NUMBER = re.compile(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?%?")
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%f+00:00"
#: The same expressions as the `chunks_project_file` index, so the planner can use it.
_DELETE_PROJECT_FILES = (
    "DELETE FROM chunks WHERE json_extract(metadata, '$.project') = ? "
    "AND json_extract(metadata, '$.file') IN (SELECT value FROM json_each(?))"
)
_SELECT_PROJECT_FILES = _DELETE_PROJECT_FILES.replace("DELETE FROM", "SELECT text, metadata FROM", 1)
#: `ts_rank` pieces: pi**2/6 normalises the occurrence series, and a tsvector keeps at most 255
#: distinct positions per lexeme, clamping positions at 16383, so later occurrences add nothing.
_ZETA_TWO = 1.64493406685
_MAX_POSITIONS = 255
_MAX_POSITION = 16383
#: `ts_rank`'s default weight for a lexeme (class D) and the numeric-match boost, as the
#: Postgres store's keyword SQL has them.
_DEFAULT_LEXEME_WEIGHT = 0.1
_NUMERIC_BOOST = 0.25
#: How long a connection waits for another's SQLite lock before "database is locked".
_BUSY_TIMEOUT_S = 30.0
#: The `meta` key set once the file holds no free page left over from before `secure_delete`.
_FREE_PAGES_ZEROED = "free_pages_zeroed"
#: The `meta` key holding how many chunks the newest uncertified fit measured: what
#: `recall.lite.calibration` waits on before refitting a store that did not certify (CCA PERF-001).
_UNCERTIFIED_FIT_CHUNKS = "uncertified_fit_chunks"
_LAST_SOURCE_DELETION = "last_source_deletion"
#: The `meta` key listing every root an atomic rescue build of this store wrote under, which a
#: forget erases whatever root its own process names (CCA SEC-001).
_RESCUE_ROOTS = "atomic_rescue_roots"
#: The same list for the compiled graph's artifact roots (`recall.compiled_graph.service`).
_COMPILED_GRAPH_ROOTS = "compiled_graph_roots"
#: The oldest SQLite the schema runs on: UPSERT is 3.24, the window functions of the
#: supersession scan 3.25.
_MIN_SQLITE = (3, 25, 0)
_NO_LEARNED_SPARSE = "learned sparse retrieval needs the full (Postgres) install"
_OCCURRENCE_WEIGHT = [0.0]
for _n in range(1, _MAX_POSITIONS + 1):
    _OCCURRENCE_WEIGHT.append(_OCCURRENCE_WEIGHT[-1] + 1.0 / (_n * _n))


class LiteStoreError(RecallError, ValueError):
    """The lite store refused an operation; the message says why."""


class LiteUnsupported(LiteStoreError, AttributeError):
    """A Postgres store feature the lite store does not have.

    An `AttributeError` as well, so the probes the shared code makes with `getattr(store, name,
    None)` still read it as absent, while a direct call explains itself instead of naming an
    attribute.
    """


def is_lite_dsn(dsn: str | None) -> bool:
    return bool(dsn) and str(dsn).startswith(LITE_DSN_PREFIX)


@functools.cache
def _require_sqlite() -> None:
    """Refuse, naming the fix, an interpreter whose SQLite cannot hold a lite store.

    Checked before the file is created: an older or FTS5-less libsqlite3 would otherwise fail
    with a raw OperationalError after leaving part of the schema in a new file.
    """
    found = sqlite3.sqlite_version
    if sqlite3.sqlite_version_info < _MIN_SQLITE:
        raise LiteStoreError(
            f"the lite store needs SQLite {'.'.join(map(str, _MIN_SQLITE))} or newer; this Python "
            f"uses SQLite {found}. Use a Python built against a newer SQLite."
        )
    probe = sqlite3.connect(":memory:")
    try:
        probe.execute("CREATE VIRTUAL TABLE fts5_probe USING fts5(text)")
    except sqlite3.OperationalError as exc:
        raise LiteStoreError(
            f"the lite store needs SQLite's FTS5 module, which this Python's SQLite {found} lacks ({exc}). "
            "Use a Python built with FTS5."
        ) from exc
    finally:
        probe.close()


def lite_dsn_path(dsn: str) -> Path:
    """The file a `sqlite:///<path>` DSN names, which must be absolute.

    A relative path would resolve against whatever working directory a client starts the server
    in, and opening it creates a new, empty store there; `sqlite:///home/me/x.db` is that mistake
    for the POSIX path `/home/me/x.db`, whose DSN has four slashes.
    """
    path = Path(dsn[len(LITE_DSN_PREFIX):])
    if not path.is_absolute():
        raise LiteStoreError(
            f"a lite DSN names an absolute path, and {dsn!r} does not: write sqlite:////home/me/memory.db "
            "(four slashes) on macOS or Linux, sqlite:///C:/Users/me/memory.db on Windows"
        )
    return path


def erase_note(store: object, vacuum_command: str) -> str:
    """What a lite erase (`LiteStore.erasing`) left on disk, worded for its caller's answer: a
    one-time VACUUM that could not run, a closing checkpoint a reader blocked; "" for neither, and
    for any other store. `vacuum_command` is the command the note tells the reader to run.

    Here, beside the flags, so both `recall_forget` (`recall_mcp.lifecycle`) and
    `recall provenance erase` word it the same."""
    notes: list[str] = []
    if getattr(store, "erase_vacuum_failed", False):
        notes.append(
            "Its one-time VACUUM could not run (it needs free disk about the size of the store, and "
            "an unlocked file), so free pages from before this version may still hold text deleted "
            "earlier; the next forget or withdraw tries it again."
        )
    if getattr(store, "erase_checkpoint_blocked", False):
        notes.append(
            "Another reader kept the write-ahead log from being truncated, so erased bytes may stay in "
            f"it until the next checkpoint; run `{vacuum_command}` once other readers close."
        )
    return " ".join(notes)


def _now() -> str:
    # The evaluation clock (`recall.eval_clock`), when a lite server runs under one; else the wall.
    return (eval_clock.now() or datetime.now(UTC)).strftime(_TIME_FORMAT)


def _parse_time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _numeric_terms(text: str) -> list[str]:
    """`recall.store._numeric_query_terms`, copied (that module loads psycopg); a test pins the two."""
    terms: list[str] = []
    for value in _NUMERIC_TOKEN.findall(text):
        # Thousands grouping is dropped, a decimal comma becomes a point (`_normalize_numeric`).
        normalized = value.replace(",", "" if _GROUPED_NUMBER.fullmatch(value) else ".")
        if normalized not in terms:
            terms.append(normalized)
    return terms


def _query_terms(text: str) -> list[str]:
    """The query's words in order, lower-cased, stop words and repeats dropped.

    A word is split where FTS5's unicode61 tokenizer splits it (an underscore included), so a stop
    word inside `is_lite_dsn` is dropped as PostgreSQL's parser drops it.
    """
    terms: list[str] = []
    for term in _TERM.findall(text.lower()):
        if term in ENGLISH_STOP_WORDS or term in terms:
            continue
        terms.append(term)
    return terms


def _supersession_rows(
    entries: Iterable[tuple[Mapping[str, Any], str, str]],
) -> list[tuple[str | None, str | None, datetime | None, str, str | None, str | None]]:
    """Preserve distinct chunk validity bounds, matching the PostgreSQL supersession scan.

    Group only identical claims and bounds; retain the earliest write for each complete row
    identity so malformed or disagreeing document windows still reach validation.
    """
    first: dict[tuple[str, str | None, str, str | None, str | None], str] = {}
    for metadata, first_indexed_at, source in entries:
        file = metadata.get("file")
        if not isinstance(file, str):
            continue
        targets: tuple[str | None, ...] = chunk_supersedes_targets(metadata) or (None,)
        valid_from = _bound_text(metadata.get("valid_from"))
        valid_until = _bound_text(metadata.get("valid_until"))
        for target in targets:
            key = (file, target, source, valid_from, valid_until)
            if key not in first or first_indexed_at < first[key]:
                first[key] = first_indexed_at
    return [
        (file, target, _parse_time(stamp), source, valid_from, valid_until)
        for (file, target, source, valid_from, valid_until), stamp in sorted(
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


@dataclass(frozen=True)
class _Row:
    rowid: int
    id: str
    source: str
    text: str
    metadata: dict[str, Any]
    indexed_at: str
    first_indexed_at: str


@dataclass(frozen=True)
class _Matrix:
    version: int
    rows: list[_Row]
    by_id: dict[str, int]
    by_rowid: dict[int, int]
    vectors: Any  # numpy float32 array, rows normalised
    fingerprint: str  # `recall.lite.calibration.corpus_digest` of these rows
    newest: str | None  # max `indexed_at`; the fixed-width UTC format sorts as text, as SQL's max does
    #: Row positions each scope allows, as int64 arrays, filled by `LiteStore._allowed`. A write
    #: replaces the whole matrix, so an entry can never outlive the rows it was computed on (CCA
    #: PERF-004). An array, so a search indexes with it directly (CCA PERF-002).
    allowed: dict[Scope, Any] = field(default_factory=dict, compare=False, repr=False)


#: Distinct scopes `_Matrix.allowed` keeps per corpus version. A source policy gives every search
#: one scope, so a handful covers the normal case; past it, a scope is filtered without being kept.
_ALLOWED_CACHE_ENTRIES = 16


def _normalize(vectors: Any) -> Any:
    """Normalize finite float32 directions without float32 squared-norm loss.

    Accumulate and divide in float64, then retain the store's float32 output.
    A zero vector remains zero. The final axis supports both rows and queries.
    """
    import numpy as np

    wide = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(wide, axis=-1, keepdims=True)
    return (wide / np.where(norms == 0, 1.0, norms)).astype(np.float32)


class CorpusSnapshot:
    """The corpus as one read saw it: a calibration fit measures and binds to exactly this.

    Holds the store's cached matrix, whose rows and vectors are never mutated (a write replaces it;
    only its per-scope `allowed` cache fills in place, from those rows), so a fit running
    in a background thread beside a server that keeps indexing reads one corpus from its first
    question to its last, and binds to that corpus's fingerprint. Writes that land meanwhile are a
    corpus change like any other, which the stored fit then carries forward or refits.
    """

    def __init__(
        self, matrix: _Matrix, dim: int, binding: tuple[tuple[str, int] | None, str | None],
    ) -> None:
        self._matrix = matrix
        self._dim = dim
        self.binding = binding

    @property
    def revision(self) -> int:
        return self._matrix.version

    @property
    def fingerprint(self) -> str:
        return self._matrix.fingerprint

    def count(self) -> int:
        return len(self._matrix.rows)

    @property
    def generation_id(self) -> str:
        return generation_id_for(self._matrix.fingerprint)

    def texts(self) -> list[str]:
        """Non-blank chunk texts in chunk-id order, the order `LiteStore.iter_chunks` reads them."""
        return [row.text for row in sorted(self._matrix.rows, key=lambda row: row.id) if row.text.strip()]

    def source_manifest(self) -> dict[str, str]:
        from recall.lite.calibration import source_digests

        return source_digests([(row.source, row.id, row.text) for row in self._matrix.rows])

    def top_cosine(self, vector: list[float]) -> float:
        """`LiteStore.top_cosine` over this snapshot: the same arithmetic on the same rows."""
        return _top_cosine(self._matrix, _normalised(vector, self._dim))


def _normalised(vector: Sequence[float], dim: int) -> Any:
    import numpy as np

    if len(vector) != dim:
        raise LiteStoreError(f"query vector is {len(vector)} wide; this store holds {dim}")
    q: Any = np.asarray(vector, dtype=np.float32)
    return _normalize(q)  # PR 894's float64 normalisation, for snapshots and live queries alike


def _chunk_position(matrix: _Matrix, chunk_id: str) -> int | None:
    """`chunk_id`'s row in `matrix`, or None; the id is checked as the parent loaders take it."""
    if not isinstance(chunk_id, str) or not chunk_id:
        raise ValueError("chunk_id must be a non-empty string")
    return matrix.by_id.get(chunk_id)


def _top_cosine(matrix: _Matrix, q: Any) -> float:
    if not matrix.rows:
        return 0.0
    return float((matrix.vectors @ q).max())


def _matches(scope: Scope, row: _Row) -> bool:
    """`Scope.predicate`, evaluated in Python over one row; same arms, same rules.

    A hand copy of the SQL, so `tests/test_lite_store.py` pins `Scope`'s fields: a field added there
    and not here would be ignored, which widens a search instead of failing it.
    """
    file = _json_text(row.metadata, "file")  # `metadata->>'file'`, a non-string value as its text
    if scope.source is not None and scope.source not in (file, row.source):
        return False
    if scope.source_prefixes is not None:
        target = file or row.source
        # `fullmatch` with DOTALL is PostgreSQL's `~` on this anchored pattern: Python's `$` also
        # matches before a trailing newline, and its `.` stops at one.
        if not any(pattern.fullmatch(target) for pattern in _prefix_patterns(scope.source_prefixes)):
            return False
    if scope.security_policy_digest is not None and row.metadata.get("security_policy_digest") != scope.security_policy_digest:
        return False
    folder = scope.normalized_folder
    if folder is not None:
        if file is None:
            return False
        if folder == "":
            if "/" in file:
                return False
        elif not (file == folder or file.startswith(folder + "/")):
            return False
    facet = scope.normalized_facet
    if facet is not None:
        value = row.metadata.get(FACET_METADATA_KEY)
        if not isinstance(value, str) or value.lower() != facet:
            return False
    return True


@functools.lru_cache(maxsize=64)
def _prefix_patterns(prefixes: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    """The compiled `_source_prefix_regex_pattern` of each prefix: built once per scope rather than
    once per row and prefix, which was most of a scoped search's filter (CCA PERF-004)."""
    return tuple(re.compile(_source_prefix_regex_pattern(prefix), re.DOTALL) for prefix in prefixes)


def _json_text(metadata: dict[str, Any], key: str) -> str | None:
    """PostgreSQL's `metadata->>key`: NULL when absent or JSON null, the text of anything else.

    A string is itself. Anything else is rendered as `jsonb` prints it: characters unescaped,
    object keys shortest first then by bytes, `", "` and `": "` as separators. One difference is
    left: `jsonb` keeps a number's written form (`1.0`, `1e5`) and Python's JSON reader does not, so
    a non-integral or exponent number can read differently. The indexer writes strings here.
    """
    raw = metadata.get(key)
    if raw is None:
        return None
    return raw if isinstance(raw, str) else _jsonb_text(raw)


def _jsonb_text(value: Any) -> str:
    """`value` as PostgreSQL prints a `jsonb` value (see `_json_text` for the one difference)."""
    if isinstance(value, dict):
        keys = sorted(value, key=lambda name: (len(str(name).encode("utf-8")), str(name).encode("utf-8")))
        return "{" + ", ".join(f"{json.dumps(str(k), ensure_ascii=False)}: {_jsonb_text(value[k])}" for k in keys) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_jsonb_text(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def _chunk_identity(chunks: Sequence[Chunk]) -> tuple[str | None, list[str]]:
    """The one project and its root-relative files a batch belongs to; `(None, [])` otherwise.

    `recall.store._chunk_identity`, copied; a test pins the two. A batch with no project, or more
    than one, deletes by source only, so a mixed batch can never erase another project's file.
    """
    projects = {value for c in chunks if isinstance(value := c.metadata.get("project"), str) and value}
    if len(projects) != 1:
        return None, []
    names: dict[str, None] = {}
    for c in chunks:
        name = c.metadata.get("file")
        if isinstance(name, str) and name:
            names.setdefault(name, None)
    return projects.pop(), list(names)


def source_review_hash(connection: sqlite3.Connection, source: str) -> str | None:
    """The current hash only when this source was indexed without a source policy."""
    row = connection.execute(
        "SELECT json_extract(metadata, '$.content_hash') FROM chunks "
        "WHERE source = ? AND json_extract(metadata, '$.security_policy_digest') IS NULL LIMIT 1",
        (source,),
    ).fetchone()
    return str(row[0]) if row is not None and row[0] is not None else None


class LiteStore:
    """One tenant's chunks in one SQLite file. See the module docstring."""

    def __init__(self, path: str | Path, *, dim: int, tenant: str = "default", table: str = "chunks") -> None:
        if dim < 1:
            raise LiteStoreError(f"embedding width must be positive, got {dim}")
        if table != DEFAULT_TABLE:
            raise LiteStoreError(f"a lite store has one table, '{DEFAULT_TABLE}'; got {table!r}")
        self.path = Path(path)
        self._dim = dim
        self._tenant = tenant
        self._table = table
        self._lock = threading.RLock()
        #: Set by `erasing()`: True when its closing checkpoint was blocked by a reader.
        self.erase_checkpoint_blocked = False
        #: Set by `erasing()`: True when its one-time VACUUM failed after the erasure committed.
        self.erase_vacuum_failed = False
        _require_sqlite()
        make_parent(self.path)
        fresh = not self.path.exists() or self.path.stat().st_size == 0
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None, timeout=_BUSY_TIMEOUT_S)
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            # Every free zeroes its bytes, not only a forget's: an edited memo's old text,
            # freed by re-indexing or an FTS segment merge, would otherwise outlive a later forget.
            self._conn.execute("PRAGMA secure_delete = ON")
            self._create_schema(fresh=fresh)
        except BaseException:
            # A refused open (another width or tenant, not a SQLite file) must not keep the file
            # handle open for as long as its traceback lives.
            self._conn.close()
            raise
        self._matrix: _Matrix | None = None
        self._calibration_cache: tuple[tuple[int, int, str, str | None, str | None], CalibrationResolution, dict[str, str]] | None = None
        with self._lock:
            self._ensure_query_tables()
        self._supersession_cache: tuple[int, SupersessionGraph] | None = None
        self._manifest_cache: tuple[int, dict[str, str]] | None = None
        # The last `query_dense` product: (corpus version, query bytes, scores). The atomic rescue
        # reads its parent's score from it rather than multiplying the corpus again (CCA PERF-003).
        self._last_scores: tuple[int, bytes, Any] | None = None

    @classmethod
    def from_dsn(cls, dsn: str, *, dim: int, tenant: str = "default", table: str = "chunks") -> LiteStore:
        if not is_lite_dsn(dsn):
            raise LiteStoreError(f"not a lite store address (expected {LITE_DSN_PREFIX}<path>): {dsn!r}")
        return cls(lite_dsn_path(dsn), dim=dim, tenant=tenant, table=table)

    # ------------------------------------------------------------------ identity

    @property
    def tenant(self) -> str:
        return self._tenant

    @property
    def table(self) -> str:
        return self._table

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def generation_id(self) -> str:
        """The corpus identity results report: the id the calibration binds to (`lite_generation_id`)."""
        return self.lite_generation_id()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def snapshot(self) -> Iterator[None]:
        """Pin one SQLite read view across retrieval and trust evaluation.

        The lock protects the shared connection and caches. WAL permits another
        handle to commit while this reader retains its corpus view. Nested readers
        reuse the existing transaction; only its owner ends it. `recall.trust` enters
        it by name around a whole trusted search; `_read` is the same view for the
        store's own related reads (restack of PR 894's and PR 895's audit fixes, which
        each added this transaction under a different name).
        """
        with self._lock:
            if self._conn.in_transaction:
                yield
                return
            self._conn.execute("BEGIN")
            try:
                self._conn.execute("SELECT value FROM meta WHERE key = 'corpus_version'").fetchone()
                yield
            finally:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")

    _read = snapshot

    def __enter__(self) -> LiteStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def check_schema(self) -> None:
        """Nothing to migrate: the file's schema is created, and its tenant and width checked, on open."""

    if not TYPE_CHECKING:  # hidden from mypy, so a typo in lite code is still a type error

        def __getattr__(self, name: str) -> Any:
            # Only reached for a name this class does not define: a Postgres store feature.
            if name.startswith("__"):
                raise AttributeError(name)
            raise LiteUnsupported(
                f"{name!r} needs the full (Postgres) install; the lite store (one SQLite file) "
                "indexes, searches, calibrates, forgets and erases, resolves supersession, and keeps "
                "audit events, operation receipts and a fact ledger; not this"
            )

    def _create_schema(self, *, fresh: bool) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS chunks (
                    -- AUTOINCREMENT so a deleted row's rowid is never handed to a new row: the
                    -- keyword leg joins FTS rowids to rows cached under an earlier read.
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL UNIQUE,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    indexed_at TEXT NOT NULL,
                    first_indexed_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source);
                CREATE INDEX IF NOT EXISTS chunks_project_file
                    ON chunks(json_extract(metadata, '$.project'), json_extract(metadata, '$.file'));
                CREATE TABLE IF NOT EXISTS calibrations (
                    rowid INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                -- Every trusted search looks up the fit in force; read backwards, this index
                -- answers ORDER BY created_at DESC, rowid DESC LIMIT 1 with one row, not a sort.
                CREATE INDEX IF NOT EXISTS calibrations_latest ON calibrations(created_at);
                -- What a fit was measured on, kept so a changed corpus can re-verify its threshold
                -- without embedding anything (`recall.lite.calibration.carry_forward`): the labelled
                -- questions, their vectors (float32, one row per question, in order) and the corpus
                -- by source. A file written before this table existed simply has no row, and its
                -- calibration is refitted on the next change, as it always was.
                CREATE TABLE IF NOT EXISTS calibration_evidence (
                    calibration_id TEXT PRIMARY KEY,
                    queries TEXT NOT NULL,
                    vectors BLOB NOT NULL,
                    sources TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    generation_id TEXT,
                    source_uri TEXT,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS audit_events_lookup ON audit_events(event_type, created_at);
                CREATE INDEX IF NOT EXISTS audit_events_supersession_latest
                    ON audit_events(
                        json_extract(CASE WHEN json_valid(payload) THEN payload ELSE '{}' END, '$.scope'),
                        source_uri, created_at DESC
                    )
                    WHERE event_type IN ('supersession_forgotten', 'supersession_withdrawn')
                      AND json_valid(payload);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    text, content='chunks', content_rowid='rowid', tokenize='porter unicode61'
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vocab USING fts5vocab(chunks_fts, 'instance');
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
                    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
                END;
                """
            )
            self._conn.executescript(GRAPH_SCHEMA)
            wanted = {"schema_version": SCHEMA_VERSION, "tenant": self._tenant, "dim": str(self._dim)}
            # Claim, then compare what the file holds: checking first and inserting after lets two
            # first opens with different identities both pass, and the loser write into the other's.
            with self._write():
                self._conn.executemany(
                    "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                    [*wanted.items(), ("corpus_version", "0")],
                )
                if fresh:
                    # Every connection has zeroed its frees since this file was made, so it has no
                    # stale free pages for `erasing()` to vacuum away (STAKES-002 residue).
                    self._conn.execute(
                        "INSERT OR IGNORE INTO meta(key, value) VALUES (?, '1')", (_FREE_PAGES_ZEROED,)
                    )
                stored = dict(self._conn.execute("SELECT key, value FROM meta").fetchall())
                for key, value in wanted.items():
                    if stored[key] != value:
                        raise LiteStoreError(
                            f"{self.path} holds {key}={stored[key]!r}, not {value!r}; one file holds one "
                            f"tenant and one embedding width, so open it with those or use another file"
                        )

    # ------------------------------------------------------------------ writes

    @contextmanager
    def _write(self) -> Iterator[None]:
        """One `BEGIN IMMEDIATE` transaction under the store lock, rolled back on any error.

        The rollback is skipped when SQLite has already ended the transaction itself (a full disk,
        an I/O error, a trigger's `RAISE(ROLLBACK)`), so the caller sees that error rather than
        "cannot rollback - no transaction is active". A failed COMMIT is rolled back too, so a
        busy or full disk cannot leave the transaction open and the store's write lock held.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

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

    def vacuum(self) -> None:
        """Rewrite the whole file without its free pages (`recall forget --vacuum`), then checkpoint.

        Needs about the file's size again in free disk while it runs.
        """
        with self._lock:
            self._conn.execute("VACUUM")
        self.checkpoint()

    def _check_batch(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        import numpy as np

        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        for c, e in zip(chunks, embeddings, strict=True):
            if "\x00" in c.text or "\x00" in c.id or "\x00" in c.source:
                raise ValueError(
                    f"chunk {c.id!r} from source {c.source!r} contains a NUL (0x00) byte; strip it before writing"
                )
            if len(e) != self._dim:
                raise LiteStoreError(f"chunk {c.id!r} has a {len(e)}-wide embedding; this store holds {self._dim}")
            # pgvector refuses NaN and infinity at insert; a stored NaN would make `top_cosine` NaN,
            # which a calibration counts as a correct abstention.
            if not np.isfinite(np.asarray(e, dtype=np.float32)).all():
                raise LiteStoreError(f"chunk {c.id!r} has a NaN or infinite embedding value")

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

    def _bump(self) -> None:
        """Move the corpus version, inside the caller's write transaction, so every cache reloads."""
        self._matrix = None
        self._conn.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'corpus_version'")
        # The graph quotes the corpus it was built from, so it goes in the same transaction: a
        # forgotten memo's names never outlive it, and a stored graph is always the current one.
        clear_graph(self._conn)

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        self._check_batch(chunks, embeddings)
        with self._write():
            self._insert(chunks, embeddings, _now())
            self._bump()
        return len(chunks)

    def replace_sources(self, sources: list[str], chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        """Atomically replace every row of `sources` (and of the batch's project files) with `chunks`."""
        self._check_batch(chunks, embeddings)
        replaced: list[tuple[str, dict[str, Any]]] = []
        with self._write():
            preserved: dict[str, str] = {}
            if sources:
                wanted = json.dumps(sources)
                rows = self._conn.execute(
                    "SELECT id, first_indexed_at, text, metadata FROM chunks WHERE source IN (SELECT value FROM json_each(?))",
                    (wanted,),
                ).fetchall()
                preserved = {cid: first for cid, first, _, _ in rows}
                replaced = [(text, json.loads(metadata)) for _, _, text, metadata in rows]
                self._conn.execute("DELETE FROM chunks WHERE source IN (SELECT value FROM json_each(?))", (wanted,))
            project, files = _chunk_identity(chunks)
            if project and files:
                replaced += [
                    (text, json.loads(metadata))
                    for text, metadata in self._conn.execute(_SELECT_PROJECT_FILES, (project, json.dumps(files)))
                ]
                self._conn.execute(_DELETE_PROJECT_FILES, (project, json.dumps(files)))
            now = _now()
            if chunks:
                self._insert(chunks, embeddings, now)
                restore = [(min(preserved[c.id], now), c.id) for c in chunks if c.id in preserved]
                if restore:
                    self._conn.executemany("UPDATE chunks SET first_indexed_at = ? WHERE id = ?", restore)
            self._bump()
        kept = {chunk.text for chunk in chunks}
        gone = [(text, metadata) for text, metadata in replaced if text not in kept]
        if gone:
            from recall.lite.atomic import erase_replaced

            erase_replaced(self, gone)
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
            sqlite_record_removals(
                self._conn,
                _supersession_rows((json.loads(metadata), first, source) for source, metadata, first in entries),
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

    def delete_sources_across(
        self, tables: list[str], sources: list[str], *, withdraw: bool = False, mark_forgotten: bool = False
    ) -> int:
        if sources and not tables:
            raise ValueError("tables must not be empty")
        unknown = [t for t in dict.fromkeys(tables) if t != self._table]
        if unknown:
            raise LiteStoreError(f"a lite store has one table ({self._table!r}); cannot erase sources in {unknown}")
        return self.delete_sources(sources, withdraw=withdraw, mark_forgotten=mark_forgotten)

    def forgotten_sources(self, sources: Sequence[str]) -> set[str]:
        """Those of `sources` a person forgot or withdrew and nobody has indexed by name since."""
        if not sources:
            return set()
        rows = self._metadata_values(
            "SELECT source_uri, event_type FROM audit_events WHERE event_type IN (?, ?) "
            "AND source_uri IN (SELECT value FROM json_each(?)) ORDER BY created_at, rowid",
            (FORGOTTEN_EVENT, RESTORED_EVENT, json.dumps(list(sources))),
        )
        latest = {str(source): str(kind) for source, kind in rows}
        return {source for source, kind in latest.items() if kind == FORGOTTEN_EVENT}

    def restore_forgotten(self, sources: Sequence[str]) -> None:
        """Clear the forgotten mark of `sources`: a person indexed each file by name."""
        for source in self.forgotten_sources(sources):
            self.append_audit_event(RESTORED_EVENT, {}, source_uri=source, actor="recall_index")

    def analyze_if_stale(self, modified: int) -> bool:
        """SQLite needs no planner statistics refresh for these queries; nothing to do."""
        return False

    def sparse_covered_sources(self, profile_id: str) -> set[str]:
        raise LiteUnsupported(_NO_LEARNED_SPARSE)

    # ------------------------------------------------------------------ reads used by indexing

    def _metadata_values(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def source_content_hashes(self) -> dict[str, str]:
        rows = self._metadata_values(
            "SELECT DISTINCT source, coalesce(json_extract(metadata, '$.index_fingerprint'), "
            "json_extract(metadata, '$.content_hash'), '') FROM chunks"
        )
        return {source: str(digest) for source, digest in rows}

    def source_raw_hashes(self) -> dict[str, str]:
        rows = self._metadata_values(
            "SELECT DISTINCT source, coalesce(json_extract(metadata, '$.content_hash'), '') FROM chunks"
        )
        return {source: str(digest) for source, digest in rows}

    def indexed_via_for(self, sources: Sequence[str]) -> dict[str, str]:
        """`PgVectorStore.indexed_via_for` on the lite file."""
        rows = self._metadata_values(
            "SELECT DISTINCT source, json_extract(metadata, '$.indexed_via') FROM chunks "
            "WHERE source IN (SELECT value FROM json_each(?)) AND json_extract(metadata, '$.indexed_via') IS NOT NULL",
            (json.dumps(list(sources)),),
        )
        return {source: str(via) for source, via in rows}

    def source_raw_hash(self, source: str) -> str | None:
        """`source_raw_hashes()[source]` for one source, by the `source` index; None when absent."""
        rows = self._metadata_values(
            "SELECT coalesce(json_extract(metadata, '$.content_hash'), '') FROM chunks WHERE source = ? LIMIT 1",
            (source,),
        )
        return next((str(row[0]) for row in rows), None)

    def source_review_hash(self, source: str) -> str | None:
        with self._lock:
            return source_review_hash(self._conn, source)

    def project_file_hashes(self, project: str) -> dict[str, str]:
        rows = self._metadata_values(
            "SELECT DISTINCT json_extract(metadata, '$.file'), coalesce(json_extract(metadata, '$.index_fingerprint'), "
            "json_extract(metadata, '$.content_hash'), '') FROM chunks "
            "WHERE json_extract(metadata, '$.project') = ? AND json_extract(metadata, '$.file') IS NOT NULL",
            (project,),
        )
        return {name: str(digest) for name, digest in rows}

    def sources_present(self, sources: Sequence[str]) -> set[str]:
        """Which of `sources` the store holds, by the `source` index: no metadata or vectors read."""
        if not sources:
            return set()
        rows = self._metadata_values(
            "SELECT DISTINCT source FROM chunks WHERE source IN (SELECT value FROM json_each(?))",
            (json.dumps(list(sources)),),
        )
        return {str(row[0]) for row in rows}

    def _scope_rows(self, dimension: str) -> Iterator[tuple[str | None, dict[str, Any], str]]:
        """Each row's value on `dimension`, as `recall.scope.GROUP_SQL` computes it, with its metadata
        and source.

        Reads `source` and `metadata` only, never the embeddings: `_load()` would build the whole
        vector matrix and hash every text, in a one-shot CLI process, only to count metadata.
        """
        group_expression(dimension, "chunks")  # refuses an unknown dimension with PostgreSQL's message
        key = "file" if dimension == "folder" else FACET_METADATA_KEY
        for source, raw in self._metadata_values("SELECT source, metadata FROM chunks"):
            metadata = json.loads(raw)
            text = _json_text(metadata, key)
            if text is None:
                yield None, metadata, source
            elif dimension == "folder":
                yield (re.sub(r"/[^/]*\Z", "", text, count=1) if "/" in text else ""), metadata, source
            else:
                # Python's full Unicode `lower`, as `Scope.normalized_facet` and `_matches` use, so
                # a listed facet is one a lite search matches. PostgreSQL's `lower` follows the
                # database's LC_CTYPE, so a non-ASCII facet can list differently there.
                yield text.lower(), metadata, source

    def scope_summary(self, dimension: str = "folder") -> tuple[list[tuple[str, int, int]], int]:
        """`scope_inventory` and `scope_undeclared_count` from one pass over the metadata."""
        chunks: dict[str, int] = {}
        documents: dict[str, set[str]] = {}
        undeclared = 0
        for value, metadata, source in self._scope_rows(dimension):
            if value is None:
                undeclared += 1
                continue
            chunks[value] = chunks.get(value, 0) + 1
            file = _json_text(metadata, "file")  # COALESCE(metadata->>'file', source)
            documents.setdefault(value, set()).add(file if file is not None else source)
        inventory = sorted(
            ((value, count, len(documents[value])) for value, count in chunks.items()),
            key=lambda item: (-item[1], item[0]),
        )
        return inventory, undeclared

    def scope_inventory(self, dimension: str = "folder") -> list[tuple[str, int, int]]:
        """`[(value, chunk_count, document_count)]`, largest first, as `PgVectorStore.scope_inventory`.

        Ties are ordered by Python's string order, which is PostgreSQL's under the C collation
        only; under a linguistic collation (`en_US.UTF-8`, ICU) values with punctuation or mixed
        case can tie in another order.
        """
        return self.scope_summary(dimension)[0]

    def scope_undeclared_count(self, dimension: str = "folder") -> int:
        """How many chunks have no value on `dimension`, as `PgVectorStore.scope_undeclared_count`."""
        return self.scope_summary(dimension)[1]

    def sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]:
        """`{identifier: [source, ...]}` for identifiers matching a row's `file` or its `source`.

        The rule `PgVectorStore.sources_for_identifiers` states: a search hit shows the
        root-relative file, deletion keys on the absolute source, so either names the row.
        Identifiers that match nothing are absent.
        """
        requested = set(identifiers)
        resolved: dict[str, list[str]] = {}
        if not requested:
            return resolved
        # One bound JSON list avoids SQLite's variable limit without constructing SQL.
        # Source resolution reads metadata only; deleting immediately invalidates a search matrix.
        rows = self._metadata_values(
            "WITH requested AS (SELECT value FROM json_each(?)) "
            "SELECT source, json_extract(metadata, '$.file'), json_type(metadata, '$.file') FROM chunks "
            "WHERE source IN (SELECT value FROM requested) "
            "OR (json_type(metadata, '$.file') = 'text' "
            "AND json_extract(metadata, '$.file') IN (SELECT value FROM requested)) "
            "GROUP BY source, json_extract(metadata, '$.file'), json_type(metadata, '$.file') ORDER BY MIN(rowid)",
            (json.dumps(list(dict.fromkeys(identifiers))),),
        )
        for source, file, file_type in rows:
            for ident in {file if file_type == "text" else None, source} & requested:
                assert ident is not None
                bucket = resolved.setdefault(ident, [])
                if source not in bucket:
                    bucket.append(source)
        return resolved

    def recorded_sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]:
        """`PgVectorStore.recorded_sources_for_identifiers`: the memos a `SupersessionRecord`
        stands for, by `file` or `source`."""
        if not identifiers:
            return {}
        with self._lock:
            records = sqlite_records(self._conn, self._table)
        return records_matching(records, identifiers)

    def erasure_subjects(self, sources: list[str], *, recorded: bool = False) -> dict[str, set[str]]:
        """`PgVectorStore.erasure_subjects`: every name a source security policy decides `sources`
        by, from their rows and, with `recorded`, from the records standing for them."""
        if not sources:
            return {}
        rows = [(source, file) for source, file, _digest in self._erasure_subject_rows(sources)]
        records: list[SupersessionRecord] = []
        if recorded:
            with self._lock:
                records = sqlite_records(self._conn, self._table, sources)
        return erasure_subjects(rows, records)

    def _erasure_subject_rows(self, sources: list[str]) -> list[tuple[str, str | None, str | None]]:
        return [
            (source, _json_text(metadata, "file"), _json_text(metadata, "security_policy_digest"))
            for source, raw in self._metadata_values(
                "SELECT DISTINCT source, metadata FROM chunks "
                "WHERE source IN (SELECT value FROM json_each(?))",
                (json.dumps(list(dict.fromkeys(sources))),),
            )
            for metadata in (json.loads(raw),)
        ]

    def served_sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]:
        """`sources_for_identifiers`: every row of this file is served, as `PgVectorStore`'s."""
        return self.sources_for_identifiers(list(identifiers))

    def served_identifiers(self, identifiers: list[str]) -> set[str]:
        """The identifiers this file serves now: every row is served, as `PgVectorStore`'s."""
        return set(self.sources_for_identifiers(list(identifiers)))

    def append_audit_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        generation_id: str | None = None,
        source_uri: str | None = None,
        actor: str = "serving",
        event_id: str | None = None,
    ) -> str:
        """Append one event to this file's audit ledger, as `PgVectorStore.append_audit_event`.

        Append only, and idempotent per event id (a repeated id is one row): the decision ledger,
        agent use reports and stale reports persist here for local readers.
        """
        if not isinstance(event_type, str) or not event_type:
            raise ValueError("event_type must be a non-empty str")
        event_id = event_id or f"evt_{uuid.uuid4().hex}"
        row = (event_id, event_type, actor, generation_id, source_uri, json.dumps(dict(payload), default=str), _now())
        insert = (
            "INSERT OR IGNORE INTO audit_events "
            "(event_id, event_type, actor, generation_id, source_uri, payload, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)"
        )
        with self._lock:
            pinned = self._conn.in_transaction
        if pinned:
            # A read snapshot is open on this connection (`snapshot()`: the decision ledger records
            # a search from inside the trusted search it witnesses). `BEGIN IMMEDIATE` cannot nest
            # in it, and a write folded into it would be rolled back with the read view. An audit
            # row is append-only and independent of that view, so it is written on a connection of
            # its own; WAL lets it commit while this reader keeps its snapshot. (Restack fix: the
            # ledger swallows write errors, so every lite search went unrecorded, silently.)
            conn = sqlite3.connect(self.path, timeout=_BUSY_TIMEOUT_S, isolation_level=None)
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute(insert, row)
                    conn.execute("COMMIT")
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()
            return event_id
        with self._write():
            self._conn.execute(insert, row)
        return event_id

    def recorded_memo_journals(self, sources: Sequence[str]) -> set[str]:
        """`PgVectorStore.recorded_memo_journals`: the file holds one tenant, so its whole ledger."""
        if not sources:
            return set()
        rows = self._metadata_values(
            "SELECT DISTINCT source_uri FROM audit_events WHERE event_type = 'forget_memo_journal' "
            "AND source_uri IN (SELECT value FROM json_each(?))", (json.dumps(list(sources)),),
        )
        return {str(source) for (source,) in rows if source}

    def recorded_memo_journal_roots(self, sources: Sequence[str]) -> dict[str, list[str]]:
        """Verified indexing roots recorded before these exact sources were deleted."""
        if not sources:
            return {}
        rows = self._metadata_values(
            "SELECT source_uri, payload FROM audit_events WHERE event_type = 'forget_memo_journal' "
            "AND source_uri IN (SELECT value FROM json_each(?))", (json.dumps(list(sources)),),
        )
        roots: dict[str, set[str]] = {}
        for source, raw in rows:
            payload = json.loads(raw)
            for root in payload.get("index_roots", []):
                if isinstance(root, str):
                    roots.setdefault(str(source), set()).add(root)
        return {source: sorted(values) for source, values in roots.items()}

    def forgotten_source_aliases(self, sources: Sequence[str]) -> set[str]:
        """Recover card names recorded before these exact sources were forgotten."""
        if not sources:
            return set()
        rows = self._metadata_values(
            "SELECT payload FROM audit_events WHERE event_type = ? "
            "AND source_uri IN (SELECT value FROM json_each(?))", (FORGET_SOURCE_ALIASES, json.dumps(list(sources))),
        )
        return {name for (payload,) in rows for name in json.loads(payload).get("aliases", ())
                if isinstance(name, str)}

    def sources_forgotten_as(self, names: Sequence[str]) -> dict[str, set[str]]:
        """`{name: {source, ...}}`: the sources a forget recorded under each of these card names
        (`forget_source_aliases`), so a name still stands for a memo forgotten under it."""
        if not names:
            return {}
        rows = self._metadata_values(
            "SELECT alias.value, audit_events.source_uri "
            "FROM audit_events, json_each(audit_events.payload, '$.aliases') AS alias "
            "WHERE audit_events.event_type = ? "
            "AND alias.value IN (SELECT value FROM json_each(?))", (FORGET_SOURCE_ALIASES, json.dumps(list(names))),
        )
        return sources_by_name(rows)

    def latest_chunk_records(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        """`{chunk_id: ChunkRecord}` of the latest `prune_source_chunks` or
        `forget_source_chunks` record naming each of `chunk_ids`, in the order they were appended."""
        if not chunk_ids:
            return {}
        # By rowid, the order of append: `created_at` is the eval clock's time on a server that
        # runs one and wall time elsewhere, so it may put a later forget before an earlier prune
        # (CCA SEC-001 of run 20261106T212835Z).
        rows = self._metadata_values(
            "SELECT chunk.value, audit_events.event_type, audit_events.source_uri "
            "FROM audit_events, json_each(audit_events.payload, '$.chunk_ids') AS chunk "
            "WHERE audit_events.event_type IN (?, ?) "
            "AND chunk.value IN (SELECT value FROM json_each(?)) ORDER BY audit_events.rowid",
            (PRUNE_SOURCE_CHUNKS, FORGET_SOURCE_CHUNKS, json.dumps(list(chunk_ids))),
        )
        return latest_chunk_records(rows)

    def latest_source_records(self, sources: Sequence[str]) -> dict[str, ChunkRecord]:
        """`{source: ChunkRecord}` of the latest `prune_source_chunks` or `forget_source_chunks`
        record of each of `sources`, by `source_uri`, in the order they were appended."""
        if not sources:
            return {}
        rows = self._metadata_values(
            "SELECT source_uri, event_type, source_uri FROM audit_events WHERE event_type IN (?, ?) "
            "AND source_uri IN (SELECT value FROM json_each(?)) ORDER BY rowid",
            (PRUNE_SOURCE_CHUNKS, FORGET_SOURCE_CHUNKS, json.dumps(list(sources))),
        )
        return latest_chunk_records(rows)

    def forgotten_source_chunks(self, sources: Sequence[str]) -> set[str]:
        """Recover the chunk ids recorded before these exact sources were forgotten."""
        if not sources:
            return set()
        rows = self._metadata_values(
            "SELECT payload FROM audit_events WHERE event_type = ? "
            "AND source_uri IN (SELECT value FROM json_each(?))", (FORGET_SOURCE_CHUNKS, json.dumps(list(sources))),
        )
        return {chunk for (payload,) in rows for chunk in json.loads(payload).get("chunk_ids", ())
                if isinstance(chunk, str)}

    def count(self) -> int:
        return int(self._metadata_values("SELECT count(*) FROM chunks")[0][0])

    def count_up_to(self, limit: int) -> int:
        """Count at most `limit` chunks in the bound snapshot."""
        return int(self._metadata_values("SELECT count(*) FROM (SELECT 1 FROM chunks LIMIT ?)", (limit,))[0][0])

    def newest_indexed_at(self) -> datetime | None:
        # From the cached rows, not SQL: `trusted_search` asks on every search, and `max(indexed_at)`
        # has no index to use, so it read the whole table, embeddings included. Measured 2026-10-07
        # on the 13,304 chunk memory corpus: 134 ms of a 200 ms strict search.
        return _parse_time(self._load().newest)

    def iter_chunks(self, batch_size: int = 1000) -> Iterator[Chunk]:
        """Every chunk by id, fetched `batch_size` rows at a time, as `PgVectorStore.iter_chunks`
        streams them: no embeddings are read and the search matrix is not built.

        Inside a trust snapshot, use that pinned connection. Otherwise one SELECT
        on an independent reader sees one snapshot without holding the store lock
        between rows.
        """
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive int")
        yield from self._iter_chunk_rows("SELECT id, source, text, metadata FROM chunks ORDER BY id", (), batch_size)

    def iter_scoped_chunks(
        self, scope: Scope, *, sources: Sequence[str] | None = None,
        basenames: Sequence[str] = (), include_text: bool = True,
    ) -> Iterator[Chunk]:
        """Stream eligible source rows without reading unrelated passage text."""
        if scope.source is not None or scope.folder is not None or scope.facet is not None:
            raise ValueError("scoped row reads accept only source policy predicates")
        clauses: list[str] = []
        params: list[str] = []
        if sources is not None:
            names = "source IN (SELECT value FROM json_each(?))"
            params.append(json.dumps(list(sources)))
            if basenames:
                names += (
                    " OR EXISTS (SELECT 1 FROM json_each(?) AS b "
                    "WHERE substr(rtrim(replace(source, char(92), '/'), '/'), -length(b.value) - 1) = '/' || b.value)"
                )
                params.append(json.dumps(list(basenames)))
            clauses.append(f"({names})")
        if scope.security_policy_digest is not None:
            clauses.append("json_extract(metadata, '$.security_policy_digest') = ?")
            params.append(scope.security_policy_digest)
        if scope.source_prefixes is not None:
            file = (
                "COALESCE(NULLIF(CASE WHEN json_type(metadata, '$.file') = 'text' "
                "THEN json_extract(metadata, '$.file') END, ''), source)"
            )
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(?) AS p WHERE "  # noqa: S608  # fixed file expression
                f"{file} = p.value OR substr({file}, 1, length(p.value) + 1) = p.value || '/')"
            )
            params.append(json.dumps([prefix.replace(chr(92), "/").strip("/") for prefix in scope.source_prefixes]))
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        text_column = "text" if include_text else "''"
        yield from self._iter_chunk_rows(
            f"SELECT id, source, {text_column}, metadata FROM chunks{where} ORDER BY id",  # noqa: S608  # fixed clauses, bound data
            params, 1000,
        )

    def _iter_chunk_rows(
        self, statement: str, params: Sequence[str], batch_size: int,
    ) -> Iterator[Chunk]:
        with self._lock:
            if self._conn.in_transaction:
                cursor = self._conn.execute(statement, params)
                try:
                    while rows := cursor.fetchmany(batch_size):
                        for cid, source, text, metadata in rows:
                            yield Chunk(id=cid, source=source, text=text, metadata=json.loads(metadata))
                finally:
                    cursor.close()
                return
        reader = sqlite3.connect(self.path, timeout=_BUSY_TIMEOUT_S)
        try:
            cursor = reader.execute(statement, params)
            while rows := cursor.fetchmany(batch_size):
                for cid, source, text, metadata in rows:
                    yield Chunk(id=cid, source=source, text=text, metadata=json.loads(metadata))
        finally:
            reader.close()

    def record_chunks(self, code_files: Sequence[str] | None = None) -> list[Chunk]:
        """Every chunk carrying an audit record or a code anchor (with `code_files`, only the code
        anchors in those files), without passage text: the read behind
        `recall.records.lookup_records`, the same rows its PostgreSQL query returns."""
        from recall.records import record_rows_condition

        condition, params = record_rows_condition("sqlite", code_files)
        rows = self._metadata_values(
            f"SELECT id, source, metadata FROM chunks WHERE {condition} ORDER BY id",  # noqa: S608  # a fixed condition, values bound
            params,
        )
        return [Chunk(id=cid, source=source, text="", metadata=json.loads(metadata)) for cid, source, metadata in rows]

    def chunks_for_source(self, source: str) -> list[Chunk]:
        """One exact source's chunks in ingestion order, `(indexed_at, id)`, as Postgres orders them."""
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        rows = self._metadata_values(
            "SELECT id, source, text, metadata FROM chunks WHERE source = ? ORDER BY indexed_at, id", (source,)
        )
        return [Chunk(id=cid, source=src, text=text, metadata=json.loads(metadata)) for cid, src, text, metadata in rows]

    def texts_for_sources(self, sources: Sequence[str]) -> list[tuple[str, dict[str, Any]]]:
        """`(text, metadata)` of every chunk of these exact sources, in one read: what a forget
        digests to erase their vectors from the embedding cache."""
        if not sources:
            return []
        rows = self._metadata_values(
            "SELECT text, metadata FROM chunks WHERE source IN (SELECT value FROM json_each(?))",
            (json.dumps(list(sources)),),
        )
        return [(str(text), json.loads(metadata)) for text, metadata in rows]

    def chunk_ids_for_sources(self, sources: Sequence[str]) -> dict[str, list[str]]:
        """`{source: [chunk id, ...]}` of these exact sources, ids only, in one read: what the
        indexer's prune records (CCA PERF-001 of run 20261106T212835Z)."""
        found: dict[str, list[str]] = {}
        if not sources:
            return found
        rows = self._metadata_values(
            "SELECT source, id FROM chunks WHERE source IN (SELECT value FROM json_each(?)) ORDER BY source, id",
            (json.dumps(list(sources)),),
        )
        for source, chunk_id in rows:
            found.setdefault(str(source), []).append(str(chunk_id))
        return found

    def ensure_schema(self, script: str) -> None:
        """Run `IF NOT EXISTS` DDL for a table another `recall.lite` module owns (facts, receipts).

        Outside `_write()` on purpose: `executescript` commits any open transaction first. The
        other package-internal seams those modules use are `_write()` (one BEGIN IMMEDIATE
        transaction), `_conn` inside it, and `_metadata_values` for reads.
        """
        with self._lock:
            self._conn.executescript(script)

    def chunk_by_id(self, chunk_id: str) -> Chunk | None:
        """One chunk by id without its embedding, as `PgVectorStore.chunk_by_id`; None when absent."""
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("chunk_id must be a non-empty string")
        rows = self._metadata_values("SELECT id, source, text, metadata FROM chunks WHERE id = ?", (chunk_id,))
        if not rows:
            return None
        cid, source, text, metadata = rows[0]
        return Chunk(id=cid, source=source, text=text, metadata=json.loads(metadata) or {})

    def present_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        """Which of these chunk ids exist, ids only, in one read, as
        `PgVectorStore.present_chunk_ids` (CCA PERF-002 of run 20261106T121445Z)."""
        if not chunk_ids:
            return set()
        rows = self._metadata_values(
            "SELECT id FROM chunks WHERE id IN (SELECT value FROM json_each(?))", (json.dumps(list(chunk_ids)),)
        )
        return {str(row[0]) for row in rows}

    # ------------------------------------------------------------------ idempotency receipts

    def get_operation_receipt(
        self,
        idempotency_key: str,
        *,
        operation: str = ANY_OPERATION,
        request_fingerprint: str | None = None,
        now: datetime | None = None,
    ) -> str | None:
        """The stored response of a completed mutation, as `PgVectorStore.get_operation_receipt`."""
        from recall.lite.receipts import get_receipt

        return get_receipt(
            self, idempotency_key, operation=operation, request_fingerprint=request_fingerprint, now=now
        )

    def record_operation_receipt(
        self,
        idempotency_key: str,
        result: str,
        *,
        operation: str = ANY_OPERATION,
        request_fingerprint: str | None = None,
        ordinary_erasure_fingerprint: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """Keep a completed mutation's response, as `PgVectorStore.record_operation_receipt`."""
        from recall.lite.receipts import record_receipt

        record_receipt(
            self, idempotency_key, result, operation=operation, request_fingerprint=request_fingerprint,
            ordinary_erasure_fingerprint=ordinary_erasure_fingerprint, now=now,
        )

    # ------------------------------------------------------------------ retrieval

    def _version(self) -> int:
        return int(self._metadata_values("SELECT value FROM meta WHERE key = 'corpus_version'")[0][0])

    def _load(self) -> _Matrix:
        import numpy as np

        with self._lock:
            version = self._version()
            if self._matrix is not None and self._matrix.version == version:
                return self._matrix
            raw = self._conn.execute(
                "SELECT rowid, id, source, text, metadata, embedding, indexed_at, first_indexed_at FROM chunks ORDER BY rowid"
            ).fetchall()
            rows = [_Row(r[0], r[1], r[2], r[3], json.loads(r[4]), r[6], r[7]) for r in raw]
            vectors: Any = np.zeros((len(raw), self._dim), dtype=np.float32)
            for i, r in enumerate(raw):
                vectors[i] = np.frombuffer(r[5], dtype=np.float32)
            fingerprint = corpus_fingerprint_of((r[1], r[3], r[5]) for r in raw)
            self._matrix = _Matrix(
                version,
                rows,
                {row.id: i for i, row in enumerate(rows)},
                {row.rowid: i for i, row in enumerate(rows)},
                _normalize(vectors),
                fingerprint,
                max((row.indexed_at for row in rows), default=None),
            )
            return self._matrix

    def _query_vector(self, vector: Sequence[float]) -> Any:
        return _normalised(vector, self._dim)

    def _hit(self, row: _Row, score: float) -> ScoredChunk:
        return ScoredChunk(
            chunk=Chunk(id=row.id, source=row.source, text=row.text, metadata=deepcopy(row.metadata)),
            score=float(score),
            indexed_at=_parse_time(row.indexed_at),
            first_indexed_at=_parse_time(row.first_indexed_at),
        )

    def _allowed(self, matrix: _Matrix, scope: Scope) -> Any:
        """Row positions the scope allows, an int64 array, or None for every row; kept on `matrix` per scope."""
        import numpy as np

        if scope.is_empty:
            return None
        allowed = matrix.allowed.get(scope)
        if allowed is None:
            allowed = np.fromiter(
                (i for i, row in enumerate(matrix.rows) if _matches(scope, row)), dtype=np.int64
            )
            if len(matrix.allowed) < _ALLOWED_CACHE_ENTRIES:
                matrix.allowed[scope] = allowed
        return allowed

    def query_dense(
        self, vector: list[float], k: int, source: str | None = None, scope: Scope | None = None
    ) -> list[ScoredChunk]:
        """Exact cosine top `k`, best first; ties broken by chunk id so the order is stable."""
        import numpy as np

        if k <= 0:
            raise ValueError("k must be a positive int")
        matrix = self._load()
        if not matrix.rows:
            return []
        allowed = self._allowed(matrix, coerce_scope(scope, source))
        positions = np.arange(len(matrix.rows)) if allowed is None else allowed
        if positions.size == 0:
            return []
        # Multiply the cached matrix itself and index the scores: indexing the matrix with the
        # positions would copy those rows (up to 54 MB on the 13,304 chunk memory corpus) on every
        # query, which measured 2026-10-07 as most of a 114 ms dense search against 5 ms for the
        # product alone. A scoped score is then the same number top_cosine computes.
        q = self._query_vector(vector)
        scores = matrix.vectors @ q
        self._last_scores = (matrix.version, q.tobytes(), scores)
        if allowed is not None:
            scores = scores[positions]
        # Select with numpy, then order only those in Python. Every row scoring at least the k-th
        # best is kept, so a tie straddling the cut, however wide, is still broken by chunk id.
        if k < positions.size:
            cutoff = scores[np.argpartition(-scores, k - 1)[:k]].min()
            head = np.flatnonzero(scores >= cutoff)
        else:
            head = np.arange(positions.size)
        order = sorted(head.tolist(), key=lambda i: (-float(scores[i]), matrix.rows[int(positions[i])].id))[:k]
        return [self._hit(matrix.rows[int(positions[i])], float(scores[i])) for i in order]

    def similar_sources(self, chunk_id: str, eligible: Set[str], limit: int) -> list[str]:
        """Rank distinct eligible sources by their best cosine against an indexed passage."""
        from heapq import nsmallest

        matrix = self._load()
        position = matrix.by_id.get(chunk_id)
        if position is None or not eligible:
            return []
        best: dict[str, float] = {}
        scores = matrix.vectors @ matrix.vectors[position]
        for row, score in zip(matrix.rows, scores, strict=True):
            if row.source in eligible:
                best[row.source] = max(best.get(row.source, -1.0), float(score))
        if limit < 0:
            limit += len(best)
        return nsmallest(limit, best, key=lambda source: (-best[source], source))

    def top_cosine(self, vector: list[float]) -> float:
        """The best cosine any chunk has with `vector`, exactly; 0.0 for an empty store."""
        return _top_cosine(self._load(), self._query_vector(vector))

    def calibration_snapshot(self) -> CorpusSnapshot:
        """The corpus and embedding binding as seen by one SQLite read."""
        with self.snapshot():
            return CorpusSnapshot(self._load(), self._dim, self._calibration_binding())

    def _calibration_binding(self) -> tuple[tuple[str, int] | None, str | None]:
        profile = self._metadata_values("SELECT value FROM meta WHERE key = 'embedder_profile'")
        return self.bound_embedder(), str(profile[0][0]) if profile else None

    def calibration_binding_matches(self, snapshot: CorpusSnapshot, model: str, dimension: int) -> bool:
        """Whether the binding stayed the same or this fit recorded its own model and dimension."""
        with self.snapshot():
            current = self._calibration_binding()
        return current in (snapshot.binding, ((model, dimension), snapshot.binding[1]))

    def cosines_for(self, ids: Sequence[str], vec: list[float]) -> dict[str, float]:
        matrix = self._load()
        q = self._query_vector(vec)
        found: dict[str, float] = {}
        for cid in dict.fromkeys(str(i) for i in ids):
            position = matrix.by_id.get(cid)
            if position is not None:
                found[cid] = float(matrix.vectors[position] @ q)
        return found

    def scored_chunk_by_id(self, chunk_id: str, score: float) -> ScoredChunk | None:
        """One chunk carrying `score`, as `GenerationStore.scored_chunk_by_id`; None when absent.

        The atomic rescue's parent loader (`recall.trust`), which scores it by its own cosine."""
        matrix = self._load()
        position = _chunk_position(matrix, chunk_id)
        return None if position is None else self._hit(matrix.rows[position], score)

    def scored_chunk_for_query(self, chunk_id: str, vector: list[float]) -> ScoredChunk | None:
        """One chunk scored against `vector` exactly as `query_dense` scores it; None when absent.

        Read from the whole matrix product, as `query_dense` computes it: BLAS sums a lone row in
        another order, a few float32 ulps away, and this score meets a calibrated threshold. The
        product of the search that just ran with this query is reused (CCA PERF-003)."""
        matrix = self._load()
        position = _chunk_position(matrix, chunk_id)
        if position is None:
            return None
        q = self._query_vector(vector)
        last = self._last_scores
        if last is not None and last[0] == matrix.version and last[1] == q.tobytes():
            scores = last[2]
        else:
            scores = matrix.vectors @ q
        return self._hit(matrix.rows[position], float(scores[position]))

    def atomic_rescue_manifest(self, root: str | Path, generation_id: str, calibration_id: str | None) -> Path:
        """Where `recall.trust` loads this store's atomic rescue artifact: see `recall.lite.atomic`."""
        from recall.lite.atomic import serving_manifest

        return serving_manifest(root, self, generation_id, calibration_id)

    def atomic_rescue_roots(self, env: Mapping[str, str] | None) -> RescueRoots:
        """The roots a forget erases this store's atomic rescue under (`recall.lite.atomic.forget_roots`)."""
        from recall.lite.atomic import forget_roots

        return forget_roots(self, env)

    def erase_atomic_rescue(
        self, roots: Sequence[Path], texts: Sequence[str], sources: Sequence[str]
    ) -> tuple[int, int, list[str]]:
        """Erase what the atomic rescue keeps of forgotten chunks under `roots`: ``(views erased,
        artifacts removed, roots that failed)``. A failure under any root raises once every root was
        tried (`recall.lite.atomic.erase_forgotten`), so no root is named as failed."""
        from recall.lite import atomic

        return (*atomic.erase_forgotten(self, roots, texts, sources), [])

    def _stemmed_terms(self, text: str) -> list[str]:
        """The query's terms as the FTS5 tokenizer stores them: stop words out, Porter-stemmed."""
        terms = _query_terms(text)
        if not terms:
            return []
        with self._lock:
            self._ensure_query_tables()
            self._conn.execute("DELETE FROM temp.query_terms")
            self._conn.execute("INSERT INTO temp.query_terms(text) VALUES (?)", (" ".join(terms),))
            stemmed = [str(row[0]) for row in self._conn.execute("SELECT term FROM temp.query_vocab ORDER BY term")]
            self._conn.execute("DELETE FROM temp.query_terms")
        return stemmed

    def _ensure_query_tables(self) -> None:
        """The connection's temp FTS tables that stem a query as the index stems text.

        Created when the store opens, outside any transaction, and re-created here if missing. A
        CREATE issued inside a read snapshot (`snapshot()`, PR 895/896) is undone by that
        snapshot's ROLLBACK, so a once-set "ready" flag cannot be trusted: the restack found
        `no such table: temp.query_terms` in eleven tests until the check moved to the catalog.
        """
        present = self._conn.execute(
            "SELECT count(*) FROM temp.sqlite_master WHERE name IN ('query_terms', 'query_vocab')"
        ).fetchone()[0]
        if present == 2:
            return
        self._conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS temp.query_terms USING fts5(text, tokenize='porter unicode61')"
        )
        self._conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.query_vocab USING fts5vocab(temp, query_terms, 'row')")

    def unknown_terms(self, tokens: Sequence[str]) -> list[str]:
        """The tokens that occur nowhere in this store, judged by the FTS5 tokenizer's own terms.

        A token the tokenizer splits ("A-320") is unknown if any of its terms is absent. Used by
        `recall.unknown_terms`; a store without this method is reported as unable to check.
        """
        unknown: list[str] = []
        with self._lock:
            self._ensure_query_tables()
            for token in tokens:
                self._conn.execute("DELETE FROM temp.query_terms")
                self._conn.execute("INSERT INTO temp.query_terms(text) VALUES (?)", (token,))
                terms = [str(row[0]) for row in self._conn.execute("SELECT term FROM temp.query_vocab")]
                self._conn.execute("DELETE FROM temp.query_terms")
                absent = not terms or any(
                    self._conn.execute("SELECT 1 FROM chunks_vocab WHERE term = ? LIMIT 1", (term,)).fetchone()
                    is None
                    for term in terms
                )
                if absent:
                    unknown.append(token)
        return unknown

    def query_sparse(
        self,
        text: str,
        k: int,
        source: str | None = None,
        vec: list[float] | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        """Keyword top `k`, ranked by PostgreSQL's `ts_rank` (see the module docstring).

        `score` is the dense cosine with `vec` when one is given (as the Postgres store returns it),
        else the `ts_rank` value plus the numeric boost.
        """
        if k <= 0:
            raise ValueError("k must be a positive int")
        terms = self._stemmed_terms(text)
        if not terms:
            return []
        with self._read():
            matrix = self._load()
            effective = coerce_scope(scope, source)
            weight: dict[int, float] = {}
            with self._lock:
                for term in terms:
                    for rowid, occurrences in self._conn.execute(
                        "SELECT doc, count(DISTINCT min(offset + 1, ?)) FROM chunks_vocab WHERE term = ? GROUP BY doc",
                        (_MAX_POSITION, term),
                    ):
                        weight[int(rowid)] = weight.get(int(rowid), 0.0) + _OCCURRENCE_WEIGHT[min(int(occurrences), _MAX_POSITIONS)]
            numeric = set(_numeric_terms(text))
            ranked: list[tuple[float, str, _Row]] = []
            for rowid, total in weight.items():
                position = matrix.by_rowid.get(rowid)
                if position is None:
                    continue
                row = matrix.rows[position]
                if not effective.is_empty and not _matches(effective, row):
                    continue
                rank = _DEFAULT_LEXEME_WEIGHT * total / _ZETA_TWO / len(terms)
                values = row.metadata.get("numeric_values")
                if numeric and isinstance(values, list) and any(str(v) in numeric for v in values):
                    rank += _NUMERIC_BOOST
                ranked.append((rank, row.id, row))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            top = ranked[:k]
            if vec is not None:
                # From the matrix these hits were selected from, inside the same read view: a
                # writer between selection and scoring cannot swap the vector (PR 894's FIX002).
                q = self._query_vector(vec)
                return [self._hit(item[2], float(matrix.vectors[matrix.by_id[item[2].id]] @ q)) for item in top]
            return [self._hit(item[2], item[0]) for item in top]

    def query_learned_sparse(self, *args: Any, **kwargs: Any) -> list[ScoredChunk]:
        raise LiteUnsupported(_NO_LEARNED_SPARSE)

    # ------------------------------------------------------------------ calibration and lineage

    def corpus_fingerprint(self) -> str:
        """A digest of chunk ids, text and stored vectors, including vector-only replacements."""
        return self._load().fingerprint

    def corpus_revision(self) -> int:
        """The persisted write revision: it moves with every corpus write, in this process or another."""
        return self._version()

    def lite_generation_id(self) -> str:
        """A stable name for the corpus as it is now, in the place a Postgres generation id goes."""
        return generation_id_for(self.corpus_fingerprint())

    def source_manifest(self) -> dict[str, str]:
        """`{source: digest of its chunks' ids and texts}`: the corpus by source, cached per version.

        The unit a corpus delta counts (`recall.calibration_v2.corpus_delta`), so an edit to one memo
        is one changed source however many chunks it has.
        """
        matrix = self._load()
        cached = self._manifest_cache
        if cached is None or cached[0] != matrix.version:
            from recall.lite.calibration import source_digests

            cached = (matrix.version, source_digests([(row.source, row.id, row.text) for row in matrix.rows]))
            self._manifest_cache = cached
        return dict(cached[1])

    def save_calibration(
        self,
        payload: str,
        *,
        created_at: str,
        model: str,
        dimension: int,
        evidence: tuple[str, str, bytes, str] | None = None,
        uncertified_chunks: int | None = None,
        snapshot: CorpusSnapshot | None = None,
    ) -> bool:
        """Append a fit and its evidence atomically. Return False if its snapshot was overtaken.

        `uncertified_chunks` is the chunk count an uncertified fit measured, kept as
        `uncertified_fit_chunks` once this fit is the one in force. It is read only while the fit
        in force did not certify, so a certified fit leaves it as it was.

        `evidence` is `(calibration_id, queries JSON, query vectors as float32 bytes, sources JSON)`;
        together or not at all, so a calibration never names evidence that was not written.
        Identity metadata follows the timestamp-selected row.

        A deletion invalidates a snapshot even if a source with the same name returns. A changed
        embedding binding also invalidates a fit for the previous binding. Other corpus writes
        can still be carried forward. The check and the retirement of old evidence share the
        publication transaction.
        """
        with self._write():
            if snapshot is not None:
                deleted = self._metadata_values("SELECT value FROM meta WHERE key = ?", (_LAST_SOURCE_DELETION,))
                if deleted and snapshot.revision < int(deleted[0][0]):
                    return False
                if not self.calibration_binding_matches(snapshot, model, dimension):
                    return False
            if evidence is not None and self._conn.execute(
                "SELECT 1 FROM json_each(?) AS fitted WHERE fitted.key NOT IN (SELECT source FROM chunks) LIMIT 1",
                (evidence[3],),
            ).fetchone():
                return False
            inserted = self._conn.execute("INSERT INTO calibrations(created_at, payload) VALUES (?, ?)", (created_at, payload))
            if evidence is not None:
                self._conn.execute(
                    "INSERT OR REPLACE INTO calibration_evidence(calibration_id, queries, vectors, sources) "
                    "VALUES (?, ?, ?, ?)",
                    evidence,
                )
            selected = self._conn.execute(f"SELECT rowid FROM calibrations {LATEST_CALIBRATION_ORDER} LIMIT 1").fetchone()  # noqa: S608  # a module constant
            if selected is not None and selected[0] == inserted.lastrowid:
                self._conn.executemany(
                    "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    [("embedder_model", model), ("embedder_dimension", str(dimension))],
                )
                self._conn.execute(
                    "DELETE FROM calibration_evidence WHERE calibration_id IS NOT ?",
                    (None if evidence is None else evidence[0],),
                )
                if uncertified_chunks is not None:
                    self._conn.execute(
                        "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (_UNCERTIFIED_FIT_CHUNKS, str(uncertified_chunks)),
                    )
        return True

    def uncertified_fit_chunks(self) -> int | None:
        """The chunk count the newest uncertified fit measured, None if none was recorded."""
        rows = self._metadata_values("SELECT value FROM meta WHERE key = ?", (_UNCERTIFIED_FIT_CHUNKS,))
        return int(rows[0][0]) if rows else None

    def record_rescue_root(self, root: Path) -> None:
        """Keep a root an atomic rescue build writes under (`recall.lite.atomic`). The root is set
        in the building process's environment only, so without this a forget run from another
        process (a CLI shell) would erase nothing there (CCA SEC-001)."""
        self._record_root(_RESCUE_ROOTS, root)

    def rescue_roots(self) -> list[str]:
        """Every absolute root `record_rescue_root` kept, sorted. A relative one, which no build
        writes under, would resolve against the reading process's directory, so it is skipped."""
        return self._recorded_roots(_RESCUE_ROOTS)

    def record_compiled_graph_root(self, root: Path) -> None:
        """`record_rescue_root` for the compiled graph (`recall.compiled_graph.service`)."""
        self._record_root(_COMPILED_GRAPH_ROOTS, root)

    def compiled_graph_roots(self) -> list[str]:
        """Every absolute root `record_compiled_graph_root` kept, sorted."""
        return self._recorded_roots(_COMPILED_GRAPH_ROOTS)

    def _record_root(self, key: str, root: Path) -> None:
        with self._write():
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            roots = set(json.loads(row[0])) if row else set()
            if str(root) not in roots:
                self._conn.execute(
                    "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, json.dumps(sorted(roots | {str(root)}))),
                )

    def _recorded_roots(self, key: str) -> list[str]:
        rows = self._metadata_values("SELECT value FROM meta WHERE key = ?", (key,))
        return [root for root in json.loads(rows[0][0]) if Path(root).is_absolute()] if rows else []

    def save_near_miss_coverage(self, calibration_id: str, report: dict[str, Any]) -> None:
        """Keep the near-miss coverage measured with a calibration (`recall.near_miss`), by its id."""
        payload = json.dumps({"calibration_id": calibration_id, **report}, sort_keys=True)
        with self._write():
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES ('near_miss_coverage', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (payload,),
            )

    def record_embedder_spec(
        self, spec: str, *, profile: str | None = None, model: str | None = None, dimension: int | None = None
    ) -> None:
        """Keep the spec of the embedder that built the store (`fastembed`, `voyage:<model>`), so a
        run with no `--embedder` resolves the same one. Setup writes it, and so do a refresh or an
        index that switches, rebinds or adopts; index, refresh, search, forget and withdraw read it.
        `embedder_model` alone cannot serve: it is the model's own name, which
        `recall.embeddings.resolve_embedder` does not accept.

        `model` and `dimension` are those of the embedder that just re-embedded the store. They
        replace a model an earlier calibration recorded, even when this run's refit saved none (a
        corpus below the calibration floor): the vectors are that model's now, and a binding left
        naming the old one refused the next plain refresh. A store never calibrated keeps no model.

        `profile` is the RECALL_EMBED_PROFILE the embedder was built under ("" for none), which
        outranks the spec when an embedder is built, so a guard compares both (CCA SEC-001).
        """
        if (model is None) != (dimension is None):
            # One without the other wrote the text "None" as the width, which every later binding
            # read fails to parse (CCA DAT-002).
            raise ValueError("record_embedder_spec takes model and dimension together")
        with self._write():
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES ('embedder_spec', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (spec,),
            )
            if profile is not None:
                self._conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('embedder_profile', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (profile,),
                )
            if model is not None:
                self._conn.executemany(
                    "UPDATE meta SET value = ? WHERE key = ?",
                    [(model, "embedder_model"), (str(dimension), "embedder_dimension")],
                )

    def bound_embedder(self) -> tuple[str, int] | None:
        """The `(model, dimension)` the binding names (`embedder_model`), or None before one is.

        Read from meta, never through `generation_binding()`, which resolves the calibration and
        so would call back into the resolver that asks this."""
        from recall.lite.calibration import bound_from_meta

        return bound_from_meta(dict(self._metadata_values(
            "SELECT key, value FROM meta WHERE key IN ('embedder_model', 'embedder_dimension')"
        )))

    def calibration_evidence(self, calibration_id: str) -> tuple[str, bytes, str] | None:
        """`(queries JSON, vectors, sources JSON)` stored with `calibration_id`, or None."""
        rows = self._metadata_values(
            "SELECT queries, vectors, sources FROM calibration_evidence WHERE calibration_id = ?", (calibration_id,)
        )
        return (str(rows[0][0]), bytes(rows[0][1]), str(rows[0][2])) if rows else None

    def near_miss_coverage(self, calibration_id: str) -> dict[str, Any] | None:
        """The coverage stored with `calibration_id`, or None when it belongs to another fit."""
        rows = self._metadata_values("SELECT value FROM meta WHERE key = 'near_miss_coverage'")
        if not rows:
            return None
        report = json.loads(str(rows[0][0]))
        return report if report.get("calibration_id") == calibration_id else None

    def _latest_calibration(self) -> tuple[int, str] | None:
        rows = self.calibration_rows(limit=1)
        return rows[0] if rows else None

    def calibration_rows(
        self, *, calibration_id: str | None = None, limit: int | None = None
    ) -> list[tuple[int, str]]:
        """Stored calibrations as `(rowid, payload)`, in the order the store serves them: the first
        row of the whole table is the one in force. `calibration_id` keeps the rows whose payload
        names it (a payload that is not JSON names nothing)."""
        sql = "SELECT rowid, payload FROM calibrations"
        params: list[Any] = []
        if calibration_id is not None:
            sql += " WHERE json_valid(payload) AND json_extract(payload, '$.calibration_id') = ?"
            params.append(calibration_id)
        sql += f" {LATEST_CALIBRATION_ORDER}"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [(int(rowid), str(payload)) for rowid, payload in self._metadata_values(sql, params)]

    def latest_calibration_json(self) -> str | None:
        latest = self._latest_calibration()
        return latest[1] if latest else None

    def _calibration_state(self) -> tuple[CalibrationResolution, dict[str, str]]:
        """Resolution and binding, cached against calibration, corpus and embedder identity.

        Every search asks for both. Parsing the artifact and verifying its checksum on each call
        cost more than the search itself, so the result is kept against the exact stored bytes and
        the corpus version and persisted embedder identity: an edit to the stored calibration,
        a new one, any corpus write or a metadata identity change recomputes it.
        """
        from recall.lite.calibration import pipeline_fingerprint, resolve

        latest = self._latest_calibration()
        meta = dict(self._metadata_values("SELECT key, value FROM meta"))
        key = (
            latest[0] if latest else 0,
            self._load().version,
            latest[1] if latest else "",
            meta.get("embedder_model"),
            meta.get("embedder_dimension"),
        )
        cached = self._calibration_cache
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        resolution = resolve(self)
        binding = {
            "tenant_id": self._tenant,
            "generation_id": self.lite_generation_id(),
            "corpus_fingerprint": self.corpus_fingerprint(),
        }
        if "embedder_model" in meta:
            binding["embedder_model"] = meta["embedder_model"]
            binding["embedder_dimension"] = meta["embedder_dimension"]
            binding["pipeline_fingerprint"] = pipeline_fingerprint(meta["embedder_model"], int(meta["embedder_dimension"]))
        self._calibration_cache = (key, resolution, binding)
        return resolution, binding

    def resolve_calibration(self) -> CalibrationResolution:
        """What `trusted_search` asks every search: see `recall.lite.calibration.resolve`."""
        return self._calibration_state()[0]

    def generation_binding(self) -> dict[str, str]:
        """The identity `trusted_search` checks the runtime embedder against.

        The embedder is recorded when a calibration is stored, because indexing hands this store
        vectors, not a model name. Until then there is no model to compare and no threshold to
        protect, so the binding names the corpus only.
        """
        return dict(self._calibration_state()[1])

    # ------------------------------------------------------------------ supersession

    def supersession(self) -> tuple[dict[str, str], frozenset[str]]:
        """``(edges, unresolved)``, as `PgVectorStore.supersession` returns them."""
        edges, unresolved, _candidates = self.supersession_all()
        return edges, unresolved

    def supersession_all(self) -> tuple[dict[str, str], frozenset[str], EdgeCandidates]:
        """``(edges, unresolved, candidates)`` from one scan, cached per corpus version.

        The rows have the shape `PgVectorStore.supersession_all` builds in SQL, read per chunk by
        the shared Python twin (`chunk_supersedes_targets`): one row per (file, declared
        reference, source, validity window), a chunk declaring nothing still yields one row so
        every file reaches the resolver, dated by the earliest `first_indexed_at` among the chunks
        carrying the claim. `supersession_graph` then hands the rows and the stored supersession
        records to the shared `resolve_supersession_graph`, which applies the rule both stores share.

        Two residues, neither reachable from metadata the indexer writes: the twin reads a few
        hand-written `supersedes` shapes (a flow-sequence string, padded or non-string list
        items) more leniently than the SQL, and a non-string `file` is skipped. Rows are ordered
        by code point, which is Postgres's order under the C collation only, so when two files
        supersede one target the `edges` winner (last row wins) can differ from a Postgres store
        on another collation, and so can the successor a replay (`known_as_of`) picks when two
        claims on one target carry the same `first_indexed_at`, the usual case for claims written
        in one indexing batch, because `resolve_successor` breaks that tie by scan position. The
        set of candidates and their dates do not depend on the order.

        The cache is keyed on the corpus version stored in the file, so an edge written by
        another process (`recall index` beside a running server) is seen on the next call.
        """
        return self.supersession_graph().parts()

    def supersession_graph(self) -> SupersessionGraph:
        """The resolved graph behind `supersession_all()`, with each claimant's validity window.

        Rows are grouped per (file, claim, source, raw window), as the PostgreSQL scan groups
        them. Every distinct pair of bounds reaches the resolver, which alone decides whether
        they are readable and agree after parsing.
        """
        matrix = self._load()
        cached = self._supersession_cache
        if cached is None or cached[0] != matrix.version:
            rows = _supersession_rows((row.metadata, row.first_indexed_at, row.source) for row in matrix.rows)
            # A record is written in the transaction that bumps the corpus version, so this cache
            # keys the records too.
            with self._lock:
                records = sqlite_records(self._conn, self._table)
            cached = (matrix.version, resolve_supersession_graph(rows, records, self._tenant))
            self._supersession_cache = cached
        return cached[1].copy()

    # ------------------------------------------------------------------ semantic graph and related reads

    def rebuild_semantic_graph(self) -> SemanticGraphProjection:
        """Build the semantic graph (`recall.lite.graph`) from the chunks and store it, unless the
        corpus moved while it was built (another process wrote), in which case it is returned and
        not stored: it would describe a corpus the file no longer holds.

        Deliberately not `load_semantic_graph`, the generation store's method, which the shared
        graph expansion probes for: search never reads this graph."""
        from recall.lite.graph import build_graph, write_graph

        with self.snapshot():
            version = self._version()
            fingerprint = self.corpus_fingerprint()
            chunks = list(self.iter_chunks())
        # Built with the store lock released (CCA PERF-001): a search in this process, the MCP
        # server's, waits for the read above, not for a build of seconds. The version check below
        # still refuses to store a graph of a corpus that moved meanwhile.
        graph = build_graph(chunks, tenant=self._tenant, corpus_fingerprint=fingerprint)
        with self._write():
            if self._version() == version:
                write_graph(self._conn, graph, version)
        return graph

    def graph_current(self) -> bool:
        """Whether a graph is stored for the corpus version as it is now, from the marker alone: it
        never hashes the corpus, so an unchanged refresh can afford it."""
        from recall.lite.graph import read_marker

        with self._lock:
            return read_marker(self._conn) is not None

    def graph_readiness(self) -> GraphReadiness:
        """Whether a graph is stored for the corpus as it is now, from its marker alone."""
        from recall.lite.graph import read_marker, readiness

        with self._lock:
            # A marker of the corpus version as it is now names its generation (every write moves
            # the version), so the corpus is hashed only when there is none (CCA PERF-004).
            marker = read_marker(self._conn)
            generation = str(marker["generation_id"]) if marker is not None else self.lite_generation_id()
            return readiness(marker, self._tenant, generation)

    def related_chunks(
        self, seed_chunk_id: str, relation: str, max_items: int
    ) -> tuple[Chunk, list[Chunk]] | None:
        """`PgVectorStore.related_chunks`: the seed and at most `max_items` source or ordinal
        neighbours, read from the source's rows rather than by scanning the corpus.

        None for the other relations, which the shared resolver answers (`recall.related`).
        Ordered by the resolver's own key, distance from the seed's ordinal with an unnumbered row
        at 0, then id. Integer distances stay exact in Python; only selected texts are loaded. For `ordinal` the
        Postgres window, `recall.related.ORDINAL_WINDOW` either
        side. `PgVectorStore` ranks both relations by the same key.
        """
        if relation not in {"source", "ordinal"}:
            return None
        if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
            raise ValueError("max_items must be a positive int")
        from heapq import nsmallest

        from recall.related import ORDINAL_WINDOW, metadata_ordinal

        with self.snapshot():
            seed = self.chunk_by_id(seed_chunk_id)
            if seed is None:
                raise ValueError(f"seed chunk not found: {seed_chunk_id!r}")
            seed_ord = metadata_ordinal(seed.metadata)
            if relation == "ordinal" and seed_ord is None:
                return seed, []
            rows = self._conn.execute(
                "SELECT id, metadata FROM chunks WHERE source = ? AND id <> ?", (seed.source, seed.id)
            )

            def ranked() -> Iterator[tuple[int, str]]:
                for cid, metadata in rows:
                    ordinal = metadata_ordinal(json.loads(metadata))
                    distance = abs((ordinal or 0) - (seed_ord or 0))
                    if relation == "ordinal" and (ordinal is None or distance > ORDINAL_WINDOW):
                        continue
                    yield distance, cid

            selected = [cid for _, cid in nsmallest(max_items, ranked())]
            loaded = self._metadata_values(
                "SELECT id, source, text, metadata FROM chunks WHERE id IN (SELECT value FROM json_each(?))",
                (json.dumps(selected),),
            )
            chunks = {
                cid: Chunk(id=cid, source=src, text=text, metadata=json.loads(metadata))
                for cid, src, text, metadata in loaded
            }
            return seed, [chunks[cid] for cid in selected]
