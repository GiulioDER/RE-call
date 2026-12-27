"""Execute the SQLite store's dense and keyword queries against its corpus read views.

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
"""

from __future__ import annotations

import functools
import json
import re
import sqlite3
import threading
from collections.abc import Sequence, Set
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from recall.hidden_sources import SourceRule
from recall.scope_predicates import FACET_METADATA_KEY, _source_prefix_regex_pattern
from recall.source_scope import Scope, coerce_scope
from recall.types import ScoredChunk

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
SIMILARITY_QUERY_BATCH_SIZE = 64


#: `ts_rank` pieces: pi**2/6 normalises the occurrence series, and a tsvector keeps at most 255
#: distinct positions per lexeme, clamping positions at 16383, so later occurrences add nothing.
_ZETA_TWO = 1.64493406685
_MAX_POSITIONS = 255
_MAX_POSITION = 16383
#: `ts_rank`'s default weight for a lexeme (class D) and the numeric-match boost, as the
#: Postgres store's keyword SQL has them.
_DEFAULT_LEXEME_WEIGHT = 0.1
_NUMERIC_BOOST = 0.25
_OCCURRENCE_WEIGHT = [0.0]
for _n in range(1, _MAX_POSITIONS + 1):
    _OCCURRENCE_WEIGHT.append(_OCCURRENCE_WEIGHT[-1] + 1.0 / (_n * _n))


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
    embedding_fingerprints: frozenset[str | None]
    newest: str | None  # max `indexed_at`; the fixed-width UTC format sorts as text, as SQL's max does
    #: Row positions each scope allows, as int64 arrays, filled by `LiteStore._allowed`. A write
    #: replaces the whole matrix, so an entry can never outlive the rows it was computed on (CCA
    #: PERF-004). An array, so a search indexes with it directly (CCA PERF-002).
    allowed: dict[tuple[Scope, SourceRule | None], Any] = field(default_factory=dict, compare=False, repr=False)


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


class LiteQueryMixin:
    """Rank and score chunks using the store's matrix cache and SQLite connection."""

    if TYPE_CHECKING:
        _conn: sqlite3.Connection
        _lock: threading.RLock
        _last_scores: tuple[int, bytes, Any] | None

        def _read(self) -> AbstractContextManager[None]: ...

        def _load(self) -> _Matrix: ...

        def _query_vector(self, vector: Sequence[float]) -> Any: ...

        def _hit(self, row: _Row, score: float) -> ScoredChunk: ...

        def _source_rule(self) -> SourceRule | None: ...

        def _shown_sql(self, joiner: str, column: str = "source") -> tuple[str, tuple[str, ...]]: ...

    def _allowed(self, matrix: _Matrix, scope: Scope) -> Any:
        """Row positions the scope allows and no forget request hides, an int64 array, or None for
        every row; kept on `matrix` per scope and set of hidden sources."""
        import numpy as np

        rule = self._source_rule()
        if scope.is_empty and rule is None:
            return None
        allowed = matrix.allowed.get((scope, rule))
        if allowed is None:
            allowed = np.fromiter(
                (i for i, row in enumerate(matrix.rows)
                 if (rule is None or rule.admits(row.source)) and _matches(scope, row)),
                dtype=np.int64,
            )
            if len(matrix.allowed) < _ALLOWED_CACHE_ENTRIES:
                matrix.allowed[(scope, rule)] = allowed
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
        return self.similar_sources_many((chunk_id,), eligible, limit)[chunk_id]

    def similar_sources_many(
        self, chunk_ids: Sequence[str], eligible: Set[str], limit: int
    ) -> dict[str, list[str]]:
        """Rank distinct eligible sources for each query, bounding each score matrix."""
        from heapq import nsmallest

        query_ids = tuple(dict.fromkeys(chunk_ids))
        rankings: dict[str, list[str]] = {chunk_id: [] for chunk_id in query_ids}
        if not query_ids or not eligible:
            return rankings
        matrix = self._load()
        queries = [(chunk_id, matrix.by_id[chunk_id]) for chunk_id in query_ids if chunk_id in matrix.by_id]
        if not queries:
            return rankings
        rule = self._source_rule()
        eligible_positions = [
            position for position, row in enumerate(matrix.rows)
            if row.source in eligible and (rule is None or rule.admits(row.source))
        ]
        if not eligible_positions:
            return rankings
        import numpy as np

        row_positions: np.ndarray = np.asarray(eligible_positions, dtype=np.intp)
        eligible_rows = [matrix.rows[position] for position in eligible_positions]
        for start in range(0, len(queries), SIMILARITY_QUERY_BATCH_SIZE):
            query_batch = queries[start : start + SIMILARITY_QUERY_BATCH_SIZE]
            query_positions: np.ndarray = np.fromiter(
                (position for _, position in query_batch), dtype=np.intp
            )
            scores = matrix.vectors[row_positions] @ matrix.vectors[query_positions].T
            for query_index, (chunk_id, _) in enumerate(query_batch):
                best: dict[str, float] = {}
                for row, score in zip(eligible_rows, scores[:, query_index], strict=True):
                    best[row.source] = max(best.get(row.source, -1.0), float(score))
                count = limit + len(best) if limit < 0 else limit
                rankings[chunk_id] = nsmallest(count, best, key=lambda source: (-best[source], source))
        return rankings

    def top_cosine(self, vector: list[float]) -> float:
        """The best cosine any chunk has with `vector`, exactly; 0.0 for an empty store."""
        matrix, q = self._load(), self._query_vector(vector)
        allowed = self._allowed(matrix, Scope())
        if allowed is None:
            return _top_cosine(matrix, q)
        return float((matrix.vectors @ q)[allowed].max()) if allowed.size else 0.0

    def cosines_for(self, ids: Sequence[str], vec: list[float]) -> dict[str, float]:
        matrix = self._load()
        q = self._query_vector(vec)
        rule = self._source_rule()
        found: dict[str, float] = {}
        for cid in dict.fromkeys(str(i) for i in ids):
            position = matrix.by_id.get(cid)
            if position is not None and (rule is None or rule.admits(matrix.rows[position].source)):
                found[cid] = float(matrix.vectors[position] @ q)
        return found

    def _shown_position(self, matrix: _Matrix, chunk_id: str) -> int | None:
        """`_chunk_position`, or None for a chunk a forget request hides."""
        position = _chunk_position(matrix, chunk_id)
        rule = self._source_rule()
        if position is None or rule is None or rule.admits(matrix.rows[position].source):
            return position
        return None

    def scored_chunk_by_id(self, chunk_id: str, score: float) -> ScoredChunk | None:
        """One chunk carrying `score`, as `GenerationStore.scored_chunk_by_id`; None when absent.

        The atomic rescue's parent loader (`recall.trust`), which scores it by its own cosine."""
        matrix = self._load()
        position = self._shown_position(matrix, chunk_id)
        return None if position is None else self._hit(matrix.rows[position], score)

    def scored_chunk_for_query(self, chunk_id: str, vector: list[float]) -> ScoredChunk | None:
        """One chunk scored against `vector` exactly as `query_dense` scores it; None when absent.

        Read from the whole matrix product, as `query_dense` computes it: BLAS sums a lone row in
        another order, a few float32 ulps away, and this score meets a calibrated threshold. The
        product of the search that just ran with this query is reused (CCA PERF-003)."""
        matrix = self._load()
        position = self._shown_position(matrix, chunk_id)
        if position is None:
            return None
        q = self._query_vector(vector)
        last = self._last_scores
        if last is not None and last[0] == matrix.version and last[1] == q.tobytes():
            scores = last[2]
        else:
            scores = matrix.vectors @ q
        return self._hit(matrix.rows[position], float(scores[position]))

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
        shown, params = self._shown_sql("AND doc IN (SELECT rowid FROM chunks WHERE")
        holds = f"SELECT 1 FROM chunks_vocab WHERE term = ?{shown}{')' if shown else ''} LIMIT 1"  # noqa: S608  # a fixed predicate, values bound
        with self._lock:
            self._ensure_query_tables()
            for token in tokens:
                self._conn.execute("DELETE FROM temp.query_terms")
                self._conn.execute("INSERT INTO temp.query_terms(text) VALUES (?)", (token,))
                terms = [str(row[0]) for row in self._conn.execute("SELECT term FROM temp.query_vocab")]
                self._conn.execute("DELETE FROM temp.query_terms")
                absent = not terms or any(
                    self._conn.execute(holds, (term, *params)).fetchone() is None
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
            rule = self._source_rule()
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
                if rule is not None and not rule.admits(row.source):
                    continue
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
