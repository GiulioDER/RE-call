"""`PgVectorStore`'s sparse legs: full-text search, learned sparse (SPLADE) search, and the
sparse sidecar rows they read.

A mixin of `recall.store.PgVectorStore`, split out as a pure move; `recall.store` re-exports its
module-level names.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

import psycopg
from pgvector import SparseVector, Vector

from recall.db_constants import SPARSE_TABLE
from recall.observability import METRICS
from recall.source_scope import Scope, coerce_scope
from recall.store_dense import _local_settings_scope
from recall.store_sql import (
    _PGVECTOR_DEFAULT_EF_SEARCH,
    _HNSW_EF_SEARCH_MAX,
    _RAISE_ONLY_EF_SEARCH_SQL,
    LEG_LEARNED_SPARSE,
    LEG_SPARSE,
    STORE_QUERY_METRIC,
    _lexical_tie_order,
)
from recall.types import ScoredChunk

_T = TypeVar("_T")

#: A figure in a query or a table cell: a thousands-grouped number (`1,234,567.5`) first, so it
#: is read whole, else a plain one with an optional decimal point or comma.
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![\w.])[+-]?(?:[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)%?(?![\w.])"
)
_GROUPED_NUMBER_RE = re.compile(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?%?")


def _normalize_numeric(value: str) -> str:
    """One figure as the boost compares it: `1,500` and `1,234,567.5` are grouped, `1,5` decimal.

    A comma after a nonzero lead of one to three digits and followed by groups of exactly three
    digits is a thousands separator and is dropped (`0,500` stays the decimal `0.500`); any other
    comma is a decimal comma and becomes a point. `recall.extraction` and
    `recall.lite.store` copy this rule, because the index side and the query side must agree.
    """
    if _GROUPED_NUMBER_RE.fullmatch(value):
        return value.replace(",", "")
    return value.replace(",", ".")


def _numeric_query_terms(text: str) -> list[str]:
    """Return normalized numeric terms for the table exact-match boost."""
    terms: list[str] = []
    for value in _NUMERIC_TOKEN_RE.findall(text):
        normalized = _normalize_numeric(value)
        if normalized not in terms:
            terms.append(normalized)
    return terms


#: Vocabulary width of both supported checkpoints (bert-base-uncased). Fixed in the `sparsevec`
#: column type, so a model with a different vocabulary needs its own table, not a wider column.
SPARSE_DIM = 30522

#: How far past `k` the learned sparse HNSW walk is widened.
#:
#: MEASURED on the real index (183,408 clapnq rows inside a 366,479-row sidecar shared by four
#: corpora), asking for k=100:
#:
#:     ef_search   40 (pgvector default) ->   6 candidates
#:     ef_search  100                    ->  19
#:     ef_search  400                    ->  72
#:     ef_search 1000                    -> 100
#:
#: 10x, not the dense leg's 4x, because this index is shared: the tenant/chunk_table/profile_id
#: predicates and the strictly-positive-overlap filter discard most of what the walk visits, so
#: the scan runs out of budget long before it has k survivors. The dense leg scans a table that
#: is already one corpus, and needs less.
#:
#: ⚠️ Without this the leg silently returns a TWENTIETH of the candidates it was asked for. It
#: does not error; it reads on a benchmark as "learned sparse does not help", which is a wrong
#: conclusion manufactured by an index setting.
SPARSE_EF_SEARCH_MULTIPLIER = 10


def sparse_ef_search(k: int) -> int:
    """`hnsw.ef_search` for a learned sparse query returning `k` rows.

    Raise-only: never below pgvector's own default, and capped at what pgvector accepts rather
    than raising on a `k` that is otherwise legal. A `k` above that cap is refused, exactly as
    `_bounded_ef_search` refuses it for the dense leg: no legal scan can then return `k` rows, and the caller would
    never learn of the truncation.
    """
    if k > _HNSW_EF_SEARCH_MAX:
        raise ValueError(
            f"k={k} exceeds pgvector's maximum hnsw.ef_search of {_HNSW_EF_SEARCH_MAX}, so the "
            "learned sparse HNSW scan cannot return k rows and would silently truncate. "
            "Ask for fewer candidates."
        )
    widened = k * SPARSE_EF_SEARCH_MULTIPLIER
    return max(_PGVECTOR_DEFAULT_EF_SEARCH, min(widened, _HNSW_EF_SEARCH_MAX))


#: pgvector's HNSW ceiling on non-zero elements. Duplicated from `recall.sparse.HNSW_MAX_NONZERO`
#: ON PURPOSE: `recall.store` must not import `recall.sparse`, which would drag torch into the
#: import graph of every store user. The migration's CHECK constraint is the third copy and the
#: authoritative one — it is the only place the database itself enforces.
SPARSE_MAX_NONZERO = 1000


def _sparse_sidecar_exists(conn: "psycopg.Connection") -> bool:
    """Whether the learned sparse sidecar exists; a pre-0012 install has none to scrub."""
    row = conn.execute("SELECT to_regclass(%s)", (SPARSE_TABLE,)).fetchone()
    return bool(row and row[0])


def _sparse_scrub_statement(ids: psycopg.sql.Composable) -> psycopg.sql.Composed:
    """The sidecar DELETE for one chunk table's rows, the ids given by `ids` (`= ANY(%s)` or a
    subquery).

    Tenant-filtered, so RLS-safe under a non-BYPASSRLS role; `profile_id` is absent on purpose, so
    a dead chunk's rows die under every profile. Bind the tenant, then the chunk table as a VALUE.
    """
    return psycopg.sql.SQL(
        "DELETE FROM {} WHERE tenant_id = %s AND chunk_table = %s AND id {}"
    ).format(psycopg.sql.Identifier(SPARSE_TABLE), ids)


def _lock_sparse_writes(
    conn: "psycopg.Connection", table: str, tenant: str, *, exclusive: bool
) -> None:
    """Hold, to the end of the transaction, the lock sparse writes share and erasures take alone.

    An erasure scrubs the sparse rows of the chunks it deletes, and a sparse write must not add
    one it cannot see. Both take this before they touch a row, so neither holds a row lock while
    it waits for the other. The transaction must be READ COMMITTED: the snapshot a REPEATABLE READ
    one takes here predates the wait.
    """
    function = "pg_advisory_xact_lock" if exclusive else "pg_advisory_xact_lock_shared"
    conn.execute(
        f"SELECT {function}(hashtextextended(%s, 0))", (f"recall-sparse\x1f{table}\x1f{tenant}",)
    )


class SparseSearchMixin:
    if TYPE_CHECKING:  # what this mixin uses of the store it is mixed into
        _tenant: str
        _table: str

        def _with_retry(self, op: Callable[["psycopg.Connection"], _T]) -> _T: ...

        def _with_read_committed_transaction(
            self, op: Callable[["psycopg.Connection"], _T]
        ) -> _T: ...

        def _rows_to_hits(self, rows: list[tuple]) -> list[ScoredChunk]: ...
        def _shown(self, alias: str = "") -> tuple[str, dict[str, Any]]: ...

    def query_sparse(
        self,
        text: str,
        k: int,
        source: str | None = None,
        vec: list[float] | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        """Full-text search. Lexical ranking is ts_rank plus a bounded numeric match boost when
        the query contains numeric terms. When `vec` is given, each hit's `score` is its true dense
        cosine against `vec` instead of the lexical value, so lexical-only hits are comparable
        with dense hits downstream.

        The query is a DISJUNCTION of the question's lexemes, not a conjunction. This used to
        build its tsquery with ``websearch_to_tsquery``, which implements web-search-box
        semantics and ANDs every term — so a chunk had to contain *every* word of the question
        to match at all. On natural-language questions that is essentially never true: measured
        over 150 real questions (mean 15.9 content terms each), the conjunctive form returned
        rows for **0** of them, `_rrf` had a single non-empty list to fuse, and `HybridRetriever`
        silently degraded to dense-only. The disjunctive form matched all 150.

        Requiring every term is also the wrong contract for top-k retrieval: deciding *how much*
        a partial match is worth is `ts_rank`'s job, and it already scores a chunk matching four
        query terms above one matching a single term. The AND was doing that job badly by
        answering "nothing" instead of "less".

        The tsquery is built by normalising the question with the same text-search
        configuration used to build `tsv` (so query lexemes and indexed lexemes agree), then
        OR-ing the lexemes. Each is passed through ``quote_literal``, which is what makes a
        question containing a quote or a tsquery operator a search term rather than syntax.
        A question that normalises to no lexemes (empty, punctuation, stopwords only) yields a
        NULL tsquery, which matches nothing — the same answer as before, without an error.

        Timed under `STORE_QUERY_METRIC{leg=sparse}`; see `query_dense` for why the `k` check sits
        outside the timer.
        """
        if k <= 0:
            raise ValueError("k must be a positive int")
        with METRICS.timer(STORE_QUERY_METRIC, leg=LEG_SPARSE):
            return self._query_sparse(text, k, source, vec, scope)

    def _query_sparse(
        self,
        text: str,
        k: int,
        source: str | None = None,
        vec: list[float] | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        t = self._table
        numeric_terms = _numeric_query_terms(text)
        numeric_boost = (
            "CASE WHEN c.metadata->'numeric_values' ?| %(numeric_terms)s::text[] "
            "THEN 0.25 ELSE 0 END"
            if numeric_terms
            else "0"
        )
        # See `_query_dense`: one predicate, from `recall.scope`, every value bound. This leg
        # already aliases the chunk table `c`, which is the alias the predicate is rendered for.
        effective = coerce_scope(scope, source)
        where, scope_params = effective.predicate("c")
        shown, shown_params = self._shown("c.")
        # One CTE so the tsquery is built once and both the filter and the ranking see the
        # identical value; repeating the expression risked them drifting apart under edits.
        tsquery_cte = """
            WITH q AS (
                SELECT (
                    SELECT string_agg(quote_literal(lexeme), ' | ')
                    FROM unnest(to_tsvector('english', %(q)s))
                )::tsquery AS tsq
            )
        """
        if vec is not None:
            # cosine only for the k ts_rank winners — computed in the SELECT list of the flat
            # query it would run for EVERY tsquery-matching row before the sort discards them
            sql = f"""
                {tsquery_cte}
                SELECT id, source, text, metadata, indexed_at, first_indexed_at,
                       1 - (embedding <=> %(vec)s) AS score
                FROM (
                    SELECT c.id, c.source, c.text, c.metadata, c.indexed_at, c.first_indexed_at,
                           c.embedding,
                           ts_rank(c.tsv, q.tsq) + {numeric_boost} AS rank
                    FROM {t} c, q
                    WHERE c.tenant_id = %(tenant)s{shown}
                      AND c.tsv @@ q.tsq
                    {where}
                    ORDER BY rank DESC, {_lexical_tie_order("c.")}
                    LIMIT %(k)s
                ) top_k
                ORDER BY rank DESC, {_lexical_tie_order("")}
            """
        else:
            sql = f"""
                {tsquery_cte}
                SELECT c.id, c.source, c.text, c.metadata, c.indexed_at, c.first_indexed_at,
                       ts_rank(c.tsv, q.tsq) + {numeric_boost} AS score
                FROM {t} c, q
                WHERE c.tenant_id = %(tenant)s{shown}
                  AND c.tsv @@ q.tsq
                {where}
                ORDER BY score DESC, {_lexical_tie_order("c.")}
                LIMIT %(k)s
            """
        params: dict = {
            "q": text,
            "k": k,
            "tenant": self._tenant,
            "numeric_terms": numeric_terms,
            **shown_params,
        }
        if vec is not None:
            params["vec"] = Vector(vec)
        params.update(scope_params)
        rows = self._with_retry(lambda conn: conn.execute(sql, params).fetchall())
        return self._rows_to_hits(rows)

    # ── Learned sparse (SPLADE) sidecar ──────────────────────────────────────────────────────

    def _scrub_sparse_rows(
        self, conn: "psycopg.Connection", chunk_table: str, chunk_ids: list[str]
    ) -> int:
        """Delete every profile's sidecar rows for chunks that were just removed.

        Same transaction as the chunk delete: the sidecar holds partially reconstructable
        content (term weights over a 30,522-term vocabulary), so a commit that removes the
        chunk and strands its weights is an erasure that did not happen. `profile_id` is
        deliberately absent from the WHERE — a dead chunk's rows die under every profile.
        Tenant-filtered, so unlike `drop_table`'s DELETE this is RLS-safe under a
        non-BYPASSRLS role. `chunk_table` travels as a bound VALUE: it is a column value in
        the sidecar, never an identifier here.
        """
        if not chunk_ids or not _sparse_sidecar_exists(conn):
            return 0
        statement = _sparse_scrub_statement(psycopg.sql.SQL("= ANY(%s)"))
        return conn.execute(statement, (self._tenant, chunk_table, chunk_ids)).rowcount or 0

    def upsert_sparse(
        self, profile_id: str, vectors: dict[str, tuple[str, dict[int, float]]]
    ) -> int:
        """Write learned sparse vectors for `vectors`' chunk ids under `profile_id`.

        Keys are chunk ids; values are ``(text_sha256, {term_id: weight})``: the
        `source_content_digest` of the text that was encoded, and its weights, with term ids as
        the model emits them (0-based). `pgvector.SparseVector` performs the 0-based to 1-based
        conversion that pgvector's wire format needs — verified against the database, not assumed.

        Over-budget vectors are refused HERE rather than left to the INSERT. pgvector raises past
        the HNSW ceiling, so relying on the database means a 366k-passage load dies partway
        through with an arbitrary prefix already committed.

        A vector is written only while its chunk holds the text it was encoded from, and never
        beside an erasure (`_lock_sparse_writes`). A chunk id is a hash of path and ordinal, so an
        edited or erased file indexed again puts new text under an old id, and the weights of the
        old text must not land there. Returns the rows written, which leaves out a chunk gone or
        rewritten since it was encoded.
        """
        if not vectors:
            return 0
        for chunk_id, (_, weights) in vectors.items():
            if len(weights) > SPARSE_MAX_NONZERO:
                raise ValueError(
                    f"chunk {chunk_id!r} has {len(weights)} non-zero terms, above pgvector's "
                    f"HNSW limit of {SPARSE_MAX_NONZERO}; prune before storing"
                )
            if not weights:
                raise ValueError(
                    f"chunk {chunk_id!r} encoded to an EMPTY sparse vector. That is not a valid "
                    f"row (the CHECK requires nnz > 0) and it is far more likely to be a broken "
                    f"encoder than a genuinely term-free passage, so it fails loudly."
                )

        rows = [
            (
                self._table,
                profile_id,
                SparseVector(weights, SPARSE_DIM),
                len(weights),
                self._tenant,
                chunk_id,
                text_sha256,
            )
            for chunk_id, (text_sha256, weights) in vectors.items()
        ]

        def _op(conn: "psycopg.Connection") -> int:
            _lock_sparse_writes(conn, self._table, self._tenant, exclusive=False)
            with conn.cursor() as cur:
                cur.executemany(
                    f"""
                    INSERT INTO {SPARSE_TABLE}
                        (tenant_id, chunk_table, profile_id, id, vec, nnz)
                    SELECT c.tenant_id, %s, %s, c.id, %s, %s
                    FROM {self._table} c
                    WHERE c.tenant_id = %s AND c.id = %s
                      AND encode(sha256(convert_to(c.text, 'UTF8')), 'hex') = %s
                    ON CONFLICT (tenant_id, chunk_table, profile_id, id)
                    DO UPDATE SET vec = EXCLUDED.vec,
                                  nnz = EXCLUDED.nnz,
                                  indexed_at = clock_timestamp()
                    """,
                    rows,
                )
                return cur.rowcount

        return self._with_read_committed_transaction(_op)

    def sparse_row_count(self, profile_id: str) -> int:
        """How many chunks of THIS table are encoded under `profile_id`.

        A number, not a boolean, because "the corpus is half encoded" is a state that exists and
        that a caller comparing it against the chunk count can detect. Under RLS this counts only
        the current tenant's rows, which is the intended scope.
        """

        def _op(conn: "psycopg.Connection") -> int:
            row = conn.execute(
                f"SELECT count(*) FROM {SPARSE_TABLE} "
                f"WHERE tenant_id = %s AND chunk_table = %s AND profile_id = %s",
                (self._tenant, self._table, profile_id),
            ).fetchone()
            # `count(*)` always returns a row, so the None branch is unreachable in practice. It
            # is still written, because a caller may use this number to decide whether to
            # REFUSE, and an unchecked `[0]` would turn an impossible state into a TypeError
            # raised from inside a retry wrapper. 0 is the fail-CLOSED answer: it makes a caller
            # refuse rather than proceed on a count nobody established.
            return int(row[0]) if row is not None else 0

        return self._with_retry(_op)

    def _has_sparse_rows(self, profile_id: str) -> bool:
        """Whether any chunk of THIS table is encoded under `profile_id`: one index descent.

        `_query_learned_sparse` asks this on every query and needs only zero or not, so it must
        not pay `sparse_row_count`'s scan over every encoded row of the corpus.
        """

        def _op(conn: "psycopg.Connection") -> bool:
            row = conn.execute(
                f"SELECT EXISTS (SELECT 1 FROM {SPARSE_TABLE} "
                f"WHERE tenant_id = %s AND chunk_table = %s AND profile_id = %s)",
                (self._tenant, self._table, profile_id),
            ).fetchone()
            # False when no row comes back, the fail-CLOSED answer, as in `sparse_row_count`.
            return bool(row[0]) if row is not None else False

        return self._with_retry(_op)

    def sparse_covered_sources(self, profile_id: str) -> set[str]:
        """Sources whose EVERY chunk has a sidecar row under `profile_id`.

        `index_path`'s skip predicate needs a per-SOURCE answer, and the sidecar is keyed by
        chunk id, so the join has to be made here rather than inferred from a count. Partial
        coverage of a source is deliberately reported as NOT covered: re-encoding a source that
        is already half done is cheap, and skipping one that is half done leaves a hole no later
        run would fill.

        ⚠️ A source containing a chunk that encodes to an EMPTY vector can never reach full
        coverage, because `store_sparse_vectors` skips those rows by design. Such a source is
        therefore treated as not-yet-covered on every run, and `Indexer.index_path`'s skip
        predicate re-runs the WHOLE index path for it: re-read, re-parse, re-chunk, re-embed
        through `embed_with_cache`, and a full `replace_sources` delete and insert. The SPLADE
        encode this recurs is cheap; the recurring cost that actually matters is the DENSE
        embed, which on a metered embedder is a bill, not the sparse encode. That is wasted
        work, not wrong work, and it is rare (a passage with no surviving terms at all); the
        alternative would be a record of attempts, which is a bigger structure than the saving
        justifies.

        ⚠️ Coverage is keyed on `profile_id` ALONE, not on `SparseProfile.fingerprint()`. Two
        encodings of the SAME model under different `top_k` or a different pinned `revision`
        (folded into `artifact_digest`) share one `profile_id`, so changing either without
        re-encoding reads here as fully covered: the corpus encoded at the OLD budget or
        revision is reported covered under the NEW one, and `Indexer`'s skip predicate leaves
        the stale vectors in place rather than re-encoding them. Re-keying the sidecar on the
        full fingerprint would fix this; nothing does that today.
        """

        def _op(conn: "psycopg.Connection") -> set[str]:
            rows = conn.execute(
                f"""
                SELECT c.source
                FROM {self._table} c
                LEFT JOIN {SPARSE_TABLE} s
                  ON s.tenant_id = %(tenant)s
                 AND s.chunk_table = %(chunk_table)s
                 AND s.profile_id = %(profile)s
                 AND s.id = c.id
                WHERE c.tenant_id = %(tenant)s
                GROUP BY c.source
                HAVING count(*) FILTER (WHERE s.id IS NULL) = 0
                """,
                {"tenant": self._tenant, "chunk_table": self._table, "profile": profile_id},
            ).fetchall()
            return {row[0] for row in rows}

        return self._with_retry(_op)

    def query_learned_sparse(
        self,
        weights: dict[int, float],
        k: int,
        profile_id: str,
        source: str | None = None,
        vec: list[float] | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        """Learned sparse search, ranked by INNER PRODUCT against the query's term weights.

        `<#>` returns the NEGATIVE inner product, so ascending order is best-first and the score
        is negated back to a real dot product. As with `query_sparse`, passing `vec` makes each
        hit carry its true dense cosine instead, so hits from this leg stay comparable with dense
        hits after fusion.

        ⛔ Raises `LookupError` when this corpus has no rows under `profile_id`. It does NOT
        return an empty list. An unencoded corpus and a corpus with no matches are different
        facts, and this project has already shipped the bug where they were the same one: the
        conjunctive tsquery matched nothing on every real question, fusion silently saw a single
        list, and the hybrid retriever degraded to dense-only with the suite green throughout.

        Timed under `STORE_QUERY_METRIC{leg=learned_sparse}`.
        """
        if k <= 0:
            raise ValueError("k must be a positive int")
        if not weights:
            raise ValueError(
                "query encoded to an empty sparse vector; it would match nothing and the caller "
                "should know that the QUERY is degenerate, not the corpus"
            )
        with METRICS.timer(STORE_QUERY_METRIC, leg=LEG_LEARNED_SPARSE):
            return self._query_learned_sparse(weights, k, profile_id, source, vec, scope)

    def _query_learned_sparse(
        self,
        weights: dict[int, float],
        k: int,
        profile_id: str,
        source: str | None = None,
        vec: list[float] | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        if not self._has_sparse_rows(profile_id):
            raise LookupError(
                f"table {self._table!r} is not indexed for learned sparse profile "
                f"{profile_id!r} (0 rows in {SPARSE_TABLE}). Encode the corpus first; refusing "
                f"to answer, because an empty result here is indistinguishable from a corpus "
                f"that simply had no match."
            )
        t = self._table
        # See `_query_dense`: one predicate, from `recall.scope`, every value bound.
        effective = coerce_scope(scope, source)
        where, scope_params = effective.predicate("c")
        shown, shown_params = self._shown("c.")
        score_expr = (
            "1 - (c.embedding <=> %(dense)s)" if vec is not None else "-(s.vec <#> %(qvec)s)"
        )
        sql = f"""
            SELECT c.id, c.source, c.text, c.metadata, c.indexed_at, c.first_indexed_at,
                   {score_expr} AS score
            FROM {SPARSE_TABLE} s
            JOIN {t} c ON c.tenant_id = s.tenant_id AND c.id = s.id
            WHERE s.tenant_id = %(tenant)s
              AND s.chunk_table = %(chunk_table)s
              AND s.profile_id = %(profile)s
              -- Zero-overlap documents are NOT results. `<#>` is the negative inner product, so
              -- this keeps only a strictly positive dot product. Without it the JOIN returns
              -- every encoded chunk and `LIMIT k` pads the tail with documents sharing no term
              -- with the query — which then collect reciprocal-rank credit in RRF purely for
              -- having been returned. That is the fusion noise the MTRAGEval rank-1 team
              -- reported from ensembling weak retrievers, except manufactured by our own leg.
              AND (s.vec <#> %(qvec)s) < 0{shown}
            {where}
            ORDER BY s.vec <#> %(qvec)s
            LIMIT %(k)s
        """
        params: dict = {
            "qvec": SparseVector(weights, SPARSE_DIM),
            "k": k,
            "tenant": self._tenant,
            "chunk_table": self._table,
            "profile": profile_id,
            **shown_params,
        }
        if vec is not None:
            params["dense"] = Vector(vec)
        params.update(scope_params)

        # Widen the HNSW walk, exactly as `_query_dense` does and for the same reason. See
        # SPARSE_EF_SEARCH_MULTIPLIER: at pgvector's default this leg returned 6 of 100.
        # `SET LOCAL` only survives inside a transaction (`_local_settings_scope`).
        # `set_config(..., is_local => true)` rather than a literal SET so the value can be
        # GREATEST(current, wanted): an operator who already raised ef_search must not have it
        # LOWERED here.
        ef_search = sparse_ef_search(k)
        widen_params = {"default_ef": str(_PGVECTOR_DEFAULT_EF_SEARCH), "want_ef": ef_search}

        def _op(conn: "psycopg.Connection") -> list[tuple]:
            with _local_settings_scope(conn):
                conn.execute(_RAISE_ONLY_EF_SEARCH_SQL, widen_params)
                return conn.execute(sql, params).fetchall()

        rows = self._with_retry(_op)
        return self._rows_to_hits(rows)
