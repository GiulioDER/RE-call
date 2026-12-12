"""SQL fragments and query-leg constants shared by PostgreSQL store reads.

These fragments are independent of the store classes. `recall.store` re-exports them.
"""

from __future__ import annotations


def _first_write_sql(alias: str = "") -> str:
    """SQL for a row's first write: `first_indexed_at`, or `indexed_at` where it is NULL.

    The one definition both chunk tables read that date through when they need the fallback:
    `recall.generation_store` imports it, and the iterator the two stores share uses it. A
    generation row's `indexed_at` is the build that wrote or copied it, so a read that served it in
    place of `first_indexed_at` dated the whole corpus to the last rebuild (#835); one definition
    keeps a new read path from doing that again.
    """
    return f"COALESCE({alias}first_indexed_at, {alias}indexed_at)"


def _integer_ord_sql(alias: str = "") -> str:
    """True when a chunk's JSON `ord` is one `recall.related._ordinal` accepts.

    An integer number, never a string "3", a boolean or a float. Python reads a JSON integer
    literal back as int, and `-?[0-9]+` on a number's text is exactly that literal.
    """
    return (
        f"(jsonb_typeof({alias}metadata->'ord') = 'number' "
        f"AND {alias}metadata->>'ord' ~ '^-?[0-9]+$')"
    )


def _metadata_integer_rank_sql(key: str, guard: str, alias: str = "") -> str:
    """A chunk's metadata `key` as a number where `guard` accepts it, else 0.

    The one cast every integer tie-break on chunk metadata goes through. A CASE, because
    PostgreSQL does not promise to test an AND's predicate before casting. numeric, not int or
    bigint, because metadata values are unbounded (Python ints, frontmatter strings) and a narrower
    cast raises on a long one, failing the whole query that orders by it.
    """
    return f"(CASE WHEN {guard} THEN ({alias}metadata->>'{key}')::numeric ELSE 0 END)"


def _ord_rank_sql(alias: str = "") -> str:
    """A chunk's integer ord, else 0: `_ordinal(chunk) or 0`, and `records._sort_ordinal`."""
    return _metadata_integer_rank_sql("ord", _integer_ord_sql(alias), alias)


def _segment_rank_sql(alias: str = "") -> str:
    """A chunk's all-digit `segment`, else 0: the exact dense query's within-session tie-break."""
    return _metadata_integer_rank_sql("segment", f"({alias}metadata->>'segment') ~ '^[0-9]+$'", alias)


#: Wall time of one retrieval leg, in ms. ONE series with a `leg` label rather than two names,
#: so the two legs of a hybrid query are compared without correlating separate metrics.
#:
#: Recorded by `PgVectorStore`, and inherited by `GenerationStore` because that subclass overrides
#: the PRIVATE `_query_*` methods — overriding the public pair would silently drop the timing on
#: the `RECALL_ENV=production` path.
#:
#: Scope, stated precisely because an earlier version of this comment overstated it: `METRICS.timer`
#: was ALREADY used for tool-level latency in the MCP server (`recall_tool_latency_ms`, now in the
#: `recall_mcp/server_*.py` tool modules).
#: What had no series was any leg INSIDE `recall/`. Note also that `HybridRetriever` records
#: per-query stage timings in `diagnostics.stage_ms`, so this metric is not the only per-leg
#: measurement — it adds process-wide aggregation (percentiles an operator can read via MCP) and
#: `LEG_META`, which no `stage_ms` bracket covers.
STORE_QUERY_METRIC = "recall_store_query_ms"
LEG_DENSE = "dense"
LEG_SPARSE = "sparse"
#: The LEARNED sparse leg (SPLADE), distinct from `LEG_SPARSE` (Postgres full-text / ts_rank).
#: Two different retrievers that are both "sparse"; collapsing them into one metric label would
#: make a latency or error-rate regression in either one unattributable.
LEG_LEARNED_SPARSE = "learned_sparse"
#: Re-scoring specific ids against a query vector. Its own leg rather than folded into
#: `LEG_META`: it is on the query path only for fused searches, so an operator comparing
#: `search` against `search_fused` needs to see it separately to know what fusion costs.
LEG_RESCORE = "rescore"


def _lexical_tie_order(alias: str, source_col: str = "source", id_col: str = "id") -> str:
    """ORDER BY terms that break lexical rank ties by where a chunk sits INSIDE its corpus.

    `ts_rank` ties for every short chunk matching the same lexemes once. The chunk id cannot break
    those ties: it is a hash of the absolute source path, so the same corpus indexed under another
    directory (every benchmark run indexes from a fresh temp dir) ranked its ties differently and
    LoCoMo top-20 lists stopped repeating between identical runs. The root-relative `file` and the
    chunk ordinal are the same wherever the corpus lives; the id stays last for rows without them.
    The ordinal is `_ord_rank_sql`'s, the integer Python reads: a string "1" ranked 1 and -1
    ranked 0 under the old `'^[0-9]+$'` test, and its `::bigint` cast failed the whole search on
    one ord past 2**63. The id orders `COLLATE "C"` like the file, so the last tie-break is
    Python's code point order rather than the database's collation. `GenerationStore` passes its own column names: its chunk id also hashes the `source_uri`.
    """
    return (
        f"COALESCE({alias}metadata->>'file', {alias}{source_col}) COLLATE \"C\", "
        f"{_ord_rank_sql(alias)}, "
        f"{alias}{id_col} COLLATE \"C\""
    )


#: pgvector's accepted range for `hnsw.ef_search` is 1..1000; a value outside it is rejected at
#: config time rather than reaching `hnsw.ef_search` and erroring on every filtered search.
_HNSW_EF_SEARCH_MAX = 1000

#: pgvector's own default for `hnsw.ef_search`, and therefore the point at which an UNFILTERED
#: query starts silently returning fewer rows than it asked for.
#:
#: An HNSW scan cannot return more rows than it examined, so `LIMIT k` with `k > ef_search`
#: yields ef_search rows — no error, no warning, no way for the caller to tell. An earlier
#: version of the comment on DEFAULT_HNSW_EF_SEARCH_FILTERED said the unfiltered arm needed no
#: tuning because it measured recall 1.000 at ef_search's default. That measurement was taken at
#: k=10; it holds for k <= ef_search and does not generalise past it, which is the gap this closes.
#:
#: Measured on 72,151 chunks (FinanceBench, dim 1024): `query_dense(k=50)` returned exactly 40
#: rows for 150 of 150 queries, so a `HybridRetriever(candidate_k=50)` was really running at 40
#: and could not say so. Raising ef_search to cover k lifted that leg's page recall from 0.600
#: to 0.727 at k=50 and to 0.853 at k=100 — and the truncation had been manufacturing an
#: apparent advantage for the sparse leg, since pages the dense leg would have returned at
#: ranks 41-100 showed up as "only the sparse leg found this".
_PGVECTOR_DEFAULT_EF_SEARCH = 40


#: Raise `hnsw.ef_search` to `want_ef` for this transaction, never lower it: an operator who
#: already raised it (per database, per role, in postgresql.conf) keeps their value. Bound
#: parameters, so the value can be GREATEST(current, wanted) rather than a literal SET LOCAL.
_RAISE_ONLY_EF_SEARCH_SQL = (
    "SELECT set_config('hnsw.ef_search', GREATEST("
    "COALESCE(NULLIF(current_setting('hnsw.ef_search', true), ''), %(default_ef)s)"
    "::int, %(want_ef)s)::text, true)"
)
