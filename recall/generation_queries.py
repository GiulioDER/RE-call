"""Query execution for the PostgreSQL generation store.

The store supplies the tenant and pinned generation. Dense search keeps the shared
PostgreSQL implementation and its timed entry points. The overrides here own SQL
that reads generation-specific columns, full-text configuration, parent rows, and source inventories.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pgvector import Vector

from recall._env import parse_generation_dense_search
from recall.generation_lifecycle import LIVE_MANIFEST_STATES
from recall.scope import Scope, coerce_scope
from recall.store import (
    PgVectorStore,
    _first_write_sql,
    _integer_ord_sql,
    _lexical_tie_order,
    _ord_rank_sql,
)
from recall.types import Chunk, ScoredChunk

#: Which path a generation-scoped dense query takes. `exact` (the default) scans the generation
#: exactly; `hnsw` walks the shared HNSW index under `_hnsw_filtered_tuning`.
#:
#: Exact by default because, measured 2026-10-01 on a copy of the production table (753k rows, many
#: tenants and retained generations), the filtered HNSW walk returned 0.875 of the true top 20 for
#: the memory tenant at the production tuning and at most 0.918 at the maximum `ef_search` of
#: 1,000, and 0.954 for the code tenant at the production tuning and at most 0.955 at any setting
#: tried, while the exact scan's p50 was 50 to 276 ms across tenants.
#: Before this, production served the exact plan anyway, but only by accident: a pooled
#: connection's prepared statement falls back to a cached generic plan, which is exact, and a
#: planner statistic that made the generic plan dearer would have switched the leg to HNSW
#: silently. Set `hnsw` only for a tenant large enough that the exact scan is too slow, and measure
#: its recall first (`scripts/check_hnsw_recall.py`).
GENERATION_DENSE_SEARCH_ENV = "RECALL_GENERATION_DENSE_SEARCH"


def _generation_dense_search() -> str:
    """The configured path, read fresh on every call, as the HNSW knobs are.

    Parsed by `recall._env.parse_generation_dense_search`, which MCP startup also runs, so a
    server refuses a bad value at boot instead of failing every search after it.
    """
    return parse_generation_dense_search(os.environ.get(GENERATION_DENSE_SEARCH_ENV))


#: At most this many index misses per query are confirmed against chunk text. Each confirmation is
#: an unindexed scan of the generation's text, so the cap bounds a query's cost; a miss beyond it
#: stays unknown, which is what the index alone answered, so the cap never answers more.
_CONFIRM_LIMIT = 8


class _GenerationQueries(PgVectorStore):
    """Retrieval and source inventory queries used by GenerationStore."""

    if TYPE_CHECKING:
        _migration_target: str

        def _generation_id(self) -> str: ...

    @staticmethod
    def _generation_rows(rows: list[tuple[Any, ...]]) -> list[ScoredChunk]:
        """Rows of `(chunk_id, source_uri, text, metadata, indexed_at, first_indexed_at, score)`.

        `first_indexed_at` is read from its own column. This used to pass `indexed_at` for both,
        which on a generation is the BUILD time of every reused row, so point-in-time replay and
        the dated answer profile saw one date for the whole corpus: the last rebuild.
        """
        hits: list[ScoredChunk] = []
        for chunk_id, source_uri, text, metadata, indexed_at, first_indexed_at, score in rows:
            value = metadata if isinstance(metadata, dict) else json.loads(metadata)
            hits.append(
                ScoredChunk(
                    chunk=Chunk(
                        id=str(chunk_id),
                        source=str(source_uri),
                        text=str(text),
                        metadata=value,
                    ),
                    score=float(score),
                    indexed_at=indexed_at,
                    first_indexed_at=first_indexed_at,
                )
            )
        return hits

    def _query_dense(
        self,
        vector: list[float],
        k: int,
        source: str | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        """Generation-scoped dense search: exact unless `RECALL_GENERATION_DENSE_SEARCH=hnsw`.

        PRIVATE on purpose: the timed public `query_dense` on `PgVectorStore` delegates here, so
        this subclass inherits the instrumentation and the `k <= 0` check rather than re-stating
        them. Overriding the PUBLIC method (as this once did) silently drops the timing, and
        `RECALL_ENV=production` selects exactly this class.

        Both paths are the base statements, confined to the pinned generation by `_row_scope`.
        The `hnsw` path is the base's filtered arm (a tenant is always set), including its exact
        retry when the filter-blind walk comes back empty; see `GENERATION_DENSE_SEARCH_ENV`.
        """
        if _generation_dense_search() == "exact":
            return self._query_dense_exact(vector, k, source, scope)
        return super()._query_dense(vector, k, source, scope)

    def unknown_terms(self, tokens: Sequence[str]) -> list[str]:
        """The tokens that occur nowhere in this generation, judged by its full-text vocabulary.

        The PostgreSQL side of `recall.unknown_terms`, and the lite store's rule
        (`LiteStore.unknown_terms`) on the generation's own `tsv` column: a token is split into the
        lexemes of the generation's full-text configuration (the same `to_tsvector` the sparse leg
        uses), and it is unknown if any of them occurs in no chunk of the generation. The GIN index
        on `tsv` answers each lexeme, so no migration and no vocabulary table are needed.

        One deliberate difference: a token the configuration drops entirely (a stop word written
        in capitals, "THE") has no lexeme to look for and is never reported unknown, where the
        lite tokenizer, which drops nothing, would have one. Refusing on a word the index could
        never hold would refuse real answers.

        A token whose lexemes miss is then confirmed against the chunk TEXT before it is reported:
        PostgreSQL's default parser keeps a file name, host, e-mail address or dotted name whole
        (`README.md` is the one lexeme 'readme.md', never 'readm'), so a term that occurs only
        inside one has no lexeme of its own, while the lite tokenizer splits on the punctuation and
        finds it. The confirmation is a case-insensitive whole-word match bounded by any
        non-alphanumeric character, and it runs only for the tokens the index could not find, at most
        `_CONFIRM_LIMIT` per query, because each is an unindexed scan of the generation's text.
        Tokens hold letters and digits only (`entity_like_tokens`), so none can carry regex syntax.
        """
        if not tokens:
            return []
        generation_id = self._generation_id()
        sql = """
            WITH config AS (
                SELECT (pipeline_identity #>> '{fts_configuration,language}')::regconfig AS language
                FROM recall_generations
                WHERE tenant_id = %(tenant)s AND generation_id = %(generation)s
            ), lex AS (
                SELECT t.token, t.ord, l.lexeme
                FROM unnest(%(tokens)s::text[]) WITH ORDINALITY AS t(token, ord)
                CROSS JOIN config
                CROSS JOIN LATERAL unnest(to_tsvector(config.language, t.token))
                    AS l(lexeme, positions, weights)
            )
            SELECT lex.token, min(lex.ord) AS ord
            FROM lex
            WHERE NOT EXISTS (
                SELECT 1 FROM recall_chunks_v1 c
                WHERE c.tenant_id = %(tenant)s AND c.generation_id = %(generation)s
                  AND c.tsv @@ quote_literal(lex.lexeme)::tsquery
            )
            GROUP BY lex.token
            ORDER BY ord
        """
        params = {"tokens": list(tokens), "tenant": self._tenant, "generation": generation_id}
        rows = self._with_retry(lambda conn: conn.execute(sql, params).fetchall())
        missing = [str(row[0]) for row in rows]
        if not missing:
            return []
        confirm = """
            SELECT t.token
            FROM unnest(%(tokens)s::text[]) WITH ORDINALITY AS t(token, ord)
            WHERE NOT EXISTS (
                SELECT 1 FROM recall_chunks_v1 c
                WHERE c.tenant_id = %(tenant)s AND c.generation_id = %(generation)s
                  AND c.text ~* ('(^|[^[:alnum:]])' || t.token || '([^[:alnum:]]|$)')
            )
            ORDER BY t.ord
        """
        checked, unchecked = missing[:_CONFIRM_LIMIT], missing[_CONFIRM_LIMIT:]
        params["tokens"] = checked
        absent = self._with_retry(lambda conn: conn.execute(confirm, params).fetchall())
        return [str(row[0]) for row in absent] + unchecked

    def _query_sparse(
        self,
        text: str,
        k: int,
        source: str | None = None,
        vec: list[float] | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        """Generation-scoped sparse search. PRIVATE for the same reason as `_query_dense`."""
        generation_id = self._generation_id()
        source_filter, scope_params = coerce_scope(scope, source).predicate(
            "c", source_column="source_uri"
        )
        score = "1 - (embedding <=> %(vec)s)" if vec is not None else "rank"
        sql = f"""
            WITH config AS (
                SELECT pipeline_identity #>> '{{fts_configuration,language}}' AS language
                FROM recall_generations
                WHERE tenant_id = %(tenant)s AND generation_id = %(generation)s
            ), q AS (
                SELECT (
                    SELECT string_agg(quote_literal(lexeme), ' | ')
                    FROM config,
                         unnest(to_tsvector(config.language::regconfig, %(q)s))
                )::tsquery AS tsq
            ), top_k AS (
                SELECT c.chunk_id, c.source_uri, c.text, c.metadata, c.indexed_at,
                       {_first_write_sql("c.")} AS first_indexed_at,
                       c.embedding, ts_rank(c.tsv, q.tsq) AS rank
                FROM recall_chunks_v1 c, q
                WHERE c.tenant_id = %(tenant)s AND c.generation_id = %(generation)s
                  AND c.tsv @@ q.tsq {source_filter}
                ORDER BY rank DESC, {_lexical_tie_order("c.", "source_uri", "chunk_id")}
                LIMIT %(k)s
            )
            SELECT chunk_id, source_uri, text, metadata, indexed_at, first_indexed_at,
                   {score} AS score
            FROM top_k ORDER BY rank DESC, {_lexical_tie_order("", "source_uri", "chunk_id")}
        """
        params: dict[str, Any] = {
            "q": text,
            "k": k,
            "tenant": self._tenant,
            "generation": generation_id,
        }
        if vec is not None:
            params["vec"] = Vector(vec)
        params.update(scope_params)
        rows = self._with_retry(lambda conn: conn.execute(sql, params).fetchall())
        return self._generation_rows(rows)

    def related_chunks(
        self, seed_chunk_id: str, relation: str, max_items: int
    ) -> tuple[Chunk, list[Chunk]] | None:
        """Fetch bounded related chunks using the generation table's column names.

        ``PgVectorStore.related_chunks`` targets the legacy table, whose identifier is ``id``.
        Production uses ``recall_chunks_v1`` where the corresponding columns are ``chunk_id`` and
        ``source_uri`` and every read must also be pinned to the active generation.
        Supersession remains on the generic path because it resolves authored lineage separately.
        ``source`` and ``ordinal`` rank as the resolver does; ``PgVectorStore.related_chunks`` says how, and
        where the tie order can differ.
        """
        if relation not in {"source", "ordinal"}:
            return None
        if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
            raise ValueError("max_items must be a positive int")

        generation_id = self._generation_id()
        seed_row = self._with_retry(
            lambda conn: conn.execute(
                "SELECT chunk_id, source_uri, text, metadata FROM recall_chunks_v1 "
                "WHERE tenant_id = %s AND generation_id = %s AND chunk_id = %s",
                (self._tenant, generation_id, seed_chunk_id),
            ).fetchone()
        )
        if seed_row is None:
            raise ValueError(f"seed chunk not found: {seed_chunk_id!r}")
        seed_id, seed_source, seed_text, seed_metadata = seed_row
        seed_metadata = seed_metadata if isinstance(seed_metadata, dict) else json.loads(seed_metadata)
        from recall.types import ORDINAL_WINDOW, metadata_ordinal

        seed_ord = metadata_ordinal(seed_metadata)

        source_match = "source_uri = %s"
        if relation == "source":
            where = source_match
            params: tuple[object, ...] = (
                self._tenant,
                generation_id,
                seed_source,
                seed_id,
                seed_ord or 0,
                max_items,
            )
            order = f"abs({_ord_rank_sql()} - %s), chunk_id COLLATE \"C\""
        else:
            if seed_ord is None:
                return (
                    Chunk(str(seed_id), str(seed_source), str(seed_text), seed_metadata),
                    [],
                )
            # The resolver's window, not a copy of it, so the LIMIT cannot drift from it (CCA CODE-001).
            where = (
                f"{source_match} AND {_integer_ord_sql()} AND abs({_ord_rank_sql()} - %s) <= {ORDINAL_WINDOW}"
            )
            order = f"abs({_ord_rank_sql()} - %s), chunk_id COLLATE \"C\""
            params = (
                self._tenant,
                generation_id,
                seed_source,
                seed_ord,
                seed_id,
                seed_ord,
                max_items,
            )

        rows = self._with_retry(
            lambda conn: conn.execute(
                "SELECT chunk_id, source_uri, text, metadata FROM recall_chunks_v1 "
                f"WHERE tenant_id = %s AND generation_id = %s AND {where} "
                "AND chunk_id <> %s ORDER BY "
                f"{order} LIMIT %s",
                params,
            ).fetchall()
        )
        seed = Chunk(str(seed_id), str(seed_source), str(seed_text), seed_metadata)
        return seed, [
            Chunk(
                str(chunk_id),
                str(source),
                str(text),
                metadata if isinstance(metadata, dict) else json.loads(metadata),
            )
            for chunk_id, source, text, metadata in rows
        ]

    def scored_chunk_by_id(self, chunk_id: str, score: float) -> ScoredChunk | None:
        """Fetch one generation-bound parent with transaction timestamps for active rescue."""

        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("chunk_id must be a non-empty string")
        generation_id = self._generation_id()
        row = self._with_retry(
            lambda conn: conn.execute(
                "SELECT chunk_id, source_uri, text, metadata, indexed_at, "
                f"{_first_write_sql()} "
                "FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s "
                "AND chunk_id = %s",
                (self._tenant, generation_id, chunk_id),
            ).fetchone()
        )
        if row is None:
            return None
        values = self._generation_rows([(*row, score)])
        return values[0] if values else None

    def scored_chunk_for_query(self, chunk_id: str, vector: list[float]) -> ScoredChunk | None:
        """Fetch one generation-bound parent scored by its own cosine against `vector`.

        One round trip where `cosines_for` followed by `scored_chunk_by_id` takes two; the score
        is computed exactly as `_query_dense` computes it, so a parent loaded here and the same
        parent returned by dense search carry the same score.
        """

        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("chunk_id must be a non-empty string")
        generation_id = self._generation_id()
        row = self._with_retry(
            lambda conn: conn.execute(
                "SELECT chunk_id, source_uri, text, metadata, indexed_at, "
                f"{_first_write_sql()}, 1 - (embedding <=> %s) AS score "
                "FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s "
                "AND chunk_id = %s",
                (Vector(vector), self._tenant, generation_id, chunk_id),
            ).fetchone()
        )
        if row is None:
            return None
        values = self._generation_rows([tuple(row)])
        return values[0] if values else None

    def _query_learned_sparse(
        self,
        weights: dict[int, float],
        k: int,
        profile_id: str,
        source: str | None = None,
        vec: list[float] | None = None,
        scope: Scope | None = None,
    ) -> list[ScoredChunk]:
        raise NotImplementedError("learned sparse retrieval is not served from generations")

    def _source_content_hashes(self, *, for_directory_index: bool) -> dict[str, str]:
        """Both inventory modes read the selected generation's source hashes."""
        generation_id = self._generation_id()
        rows = self._with_retry(
            lambda conn: conn.execute(
                "SELECT DISTINCT source_uri, source_sha256 FROM recall_chunks_v1 "
                "WHERE tenant_id = %s AND generation_id = %s",
                (self._tenant, generation_id),
            ).fetchall()
        )
        return {str(source): str(digest) for source, digest in rows}

    def directory_source_content_hashes(self) -> dict[str, str]:
        """Keep directory indexing bound to the active generation's source inventory."""
        return self.source_content_hashes()


    def sources_present(self, sources: Sequence[str]) -> set[str]:
        """Which of `sources` the ACTIVE generation holds, the scope `source_content_hashes` has.

        Overridden because the inherited query filters `source`, a column `recall_chunks_v1` does
        not have, and ignores the generation, so it would fail or answer for every generation.
        """
        if not sources:
            return set()
        generation_id = self._generation_id()
        rows = self._with_retry(
            lambda conn: conn.execute(
                "SELECT DISTINCT source_uri FROM recall_chunks_v1 "
                "WHERE tenant_id = %s AND generation_id = %s AND source_uri = ANY(%s)",
                (self._tenant, generation_id, list(sources)),
            ).fetchall()
        )
        return {str(row[0]) for row in rows}

    def source_raw_hashes(self) -> dict[str, str]:
        """The same answer as `source_content_hashes` here, and that is the point.

        The base implementation reads `source` and `metadata->>'content_hash'` from `self._table`.
        `recall_chunks_v1` has neither column, so inheriting it raises `UndefinedColumn` the first
        time anything asks a generation-backed store for raw hashes — and the two names otherwise
        invite the opposite mistake, since on the LEGACY store `source_content_hashes` coalesces
        `index_fingerprint` first and is exactly what a client must not diff against.

        Overriding it makes one name mean "the digest of the bytes" on both stores, so a caller
        does not have to know which one it holds.
        """
        return self.source_content_hashes()

    def sources_in_any_generation(self, sources: Sequence[str]) -> frozenset[str]:
        """Which of `sources` this tenant has indexed, across ALL generations.

        `source_content_hashes()` is scoped to one generation, so it answers "can I read this
        now", not "does this exist". Erasure needs the second question: a source that dropped
        out of the active generation must still be erasable, while one that was never indexed
        must still be refused as a typo, because forgetting it writes a permanent tombstone
        that bars that URI from every future build.

        Scoped to `sources` in SQL: listing every source of the tenant to check a few named ones
        cost a scan of the whole tenant on every erasure request.
        """
        if not sources:
            return frozenset()
        rows = self._with_retry(
            lambda conn: conn.execute(
                "SELECT DISTINCT source_uri FROM recall_chunks_v1 "
                "WHERE tenant_id = %s AND source_uri = ANY(%s)",
                (self._tenant, list(sources)),
            ).fetchall()
        )
        return frozenset(str(row[0]) for row in rows)

    def sources_in_legacy_table(self, sources: Sequence[str]) -> frozenset[str]:
        """Which of `sources` are still held in the adopted v0.8 table for this tenant.

        Migration 0008 adopts a v0.8 install's rows IN PLACE: they never enter
        `recall_chunks_v1`, and its `legacy_unverified` generation carries a
        `{"legacy_table": ...}` manifest with no `objects`, so neither of the other two probes
        can see them. Without this an erasure request for a legacy source was answered with
        "check for typos" about data the tenant demonstrably holds. Scoped to `sources` in SQL,
        as `sources_in_any_generation` is.
        """
        if not sources:
            return frozenset()
        rows = self._with_retry(
            lambda conn: conn.execute(
                "SELECT to_regclass(%s) IS NOT NULL", (self._migration_target,)
            ).fetchone()
        )
        if not rows or not rows[0]:
            return frozenset()
        found = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT DISTINCT source FROM {self._migration_target} "
                "WHERE tenant_id = %s AND source = ANY(%s)",
                (self._tenant, list(sources)),
            ).fetchall()
        )
        return frozenset(str(row[0]) for row in found)

    def _legacy_rows_for_identifiers(
        self, identifiers: list[str], *, include_policy_digest: bool = False,
    ) -> list[tuple[Any, ...]]:
        """Source identities for adopted v0.8 rows matching a requested identifier."""
        exists = self._with_retry(
            lambda conn: conn.execute(
                "SELECT to_regclass(%s) IS NOT NULL", (self._migration_target,)
            ).fetchone()
        )
        if not exists or not exists[0]:
            return []
        digest = ", metadata->>'security_policy_digest'" if include_policy_digest else ""
        return list(
            self._with_retry(
                lambda conn: conn.execute(
                    f"SELECT DISTINCT source, metadata->>'file'{digest} FROM {self._migration_target} "
                    "WHERE tenant_id = %s "
                    "AND (metadata->>'file' = ANY(%s) OR source = ANY(%s))",
                    (self._tenant, identifiers, identifiers),
                ).fetchall()
            )
        )

    def manifest_uris_matching(self, identifiers: list[str]) -> frozenset[str]:
        """Which of `identifiers` any live generation's manifest names.

        The one question BOTH erasure surfaces ask, so the live-state list has a single
        reader per query and the `failed` exclusion is pinned wherever an erasure resolves.
        Asking it wholesale and intersecting in Python is what let the two surfaces drift
        onto separate copies of that list, with only one of them under a test.

        The membership test runs in SQL rather than materialising every manifest: pulling the
        tenant's whole manifest set into Python to answer "is this one URI in it" costs
        seconds on a tenant with many generations, and is paid by any erasure request
        containing a single unresolved identifier, a typo included.

        Two guards that look redundant and are not. `jsonb_typeof(g.manifest->'objects')`
        sits in WHERE while `jsonb_array_elements` sits in FROM, which reads like the trap
        where the guard cannot fire; it references only `g`, so it is a baserel restriction
        applied at the scan node BEFORE the lateral function scan. It is load-bearing for a
        JSON `null` or a JSON scalar `objects`, which make `jsonb_array_elements` raise
        `cannot extract elements from a scalar` and would abort an erasure request rather
        than answer it. A MISSING `objects` key does not need it: that yields SQL NULL and
        zero rows. `jsonb_typeof(entry->'uri') = 'string'` keeps this identical to the Python
        path it replaced: `->>` casts a JSON number to text, so without it a manifest
        carrying `{"uri": 123}` made the identifier `123` resolve, and a resolved identifier
        is what `forget()` turns into a permanent tombstone.
        """
        if not identifiers:
            return frozenset()
        rows = self._with_retry(
            lambda conn: conn.execute(
                "SELECT DISTINCT entry->>'uri' FROM recall_generations g, "
                "jsonb_array_elements(g.manifest->'objects') entry "
                "WHERE g.tenant_id = %s "
                "AND g.state = ANY(%s) "
                "AND jsonb_typeof(g.manifest->'objects') = 'array' "
                "AND jsonb_typeof(entry->'uri') = 'string' "
                "AND entry->>'uri' = ANY(%s)",
                (self._tenant, list(LIVE_MANIFEST_STATES), identifiers),
            ).fetchall()
        )
        return frozenset(str(row[0]) for row in rows)


    def sources_in_generation(self, generation_id: str, sources: list[str]) -> set[str]:
        """The `sources` (source URIs) that `generation_id` holds a chunk of: one probe of
        `recall_chunks_v1_source_idx`, for the stated-facts reconcile's served check
        (`recall.stated_facts._vanished`), which asks it once per chunk of statements."""
        wanted = list(dict.fromkeys(sources))
        if not wanted:
            return set()
        rows = self._with_retry(
            lambda conn: conn.execute(
                "SELECT DISTINCT source_uri FROM recall_chunks_v1 "
                "WHERE tenant_id = %s AND generation_id = %s AND source_uri = ANY(%s)",
                (self._tenant, generation_id, wanted),
            ).fetchall()
        )
        return {str(row[0]) for row in rows}
