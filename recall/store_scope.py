"""Scope analytics over the chunk table: inventories, undeclared counts, centroids, rescoring."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import psycopg

from recall.observability import METRICS
from recall.scope_predicates import group_expression
from recall.source_scope import Scope
from recall.store_sql import LEG_RESCORE, STORE_QUERY_METRIC

_T = TypeVar("_T")


class ScopeAnalyticsMixin:
    if TYPE_CHECKING:
        _table: str
        _tenant: str
        _SOURCE_COL: str

        def _with_retry(self, op: Callable[[psycopg.Connection], _T]) -> _T: ...
        def _shown_rows(self, alias: str = "") -> tuple[str, dict[str, Any]]: ...
        def _cosines_for(self, ids: Sequence[str], vec: list[float]) -> dict[str, float]: ...

    def scope_inventory(self, dimension: str = "folder") -> list[tuple[str, int, int]]:
        """``[(value, chunk_count, document_count)]`` for one dimension, largest first.

        The cheap counterpart to `scope_centroids`: no vectors are read, so this is what a
        "what can I filter on" listing should call.

        It exists because the alternative to knowing is guessing, and guessing at a scope fails
        SILENTLY. A folder that does not exist and a facet that has not been indexed both return
        an empty result set, which is the same thing a corpus with no answer returns. An operator
        who can list the values gets a wrong guess back as "that is not in this list" instead of
        as "your memory does not contain this", and those are very different conclusions.

        A row with a NULL value is excluded for the same reason it is in `scope_centroids`: no
        facet is not a facet. The count of documents carrying none is therefore not in this
        listing, and `recall scopes` reports it separately so it cannot be mistaken for a value.
        """
        t = self._table
        value_sql = group_expression(dimension, "c")
        rows_scope, rows_params = self._shown_rows("c.")
        sql = f"""
            SELECT {value_sql} AS scope_value,
                   count(*) AS chunks,
                   count(DISTINCT COALESCE(c.metadata->>'file', c.{self._SOURCE_COL})) AS documents
            FROM {t} c
            WHERE c.tenant_id = %(tenant)s{rows_scope} AND {value_sql} IS NOT NULL
            GROUP BY {value_sql}
            ORDER BY chunks DESC, scope_value
        """
        params = {"tenant": self._tenant, **rows_params}
        rows = self._with_retry(lambda conn: conn.execute(sql, params).fetchall())
        return [(str(value), int(chunks), int(documents)) for value, chunks, documents in rows]

    def scope_undeclared_count(self, dimension: str = "folder") -> int:
        """How many chunks have NO value on `dimension`.

        Reported beside the inventory rather than folded into it. On the facet dimension this is
        the number that answers the question an empty facet listing actually raises: is this
        corpus un-faceted because nobody declares one, or because it was indexed before facets
        were read? A large count here with an empty inventory means the second, and the fix is a
        rebuild rather than an authoring convention.
        """
        t = self._table
        value_sql = group_expression(dimension, "c")
        rows_scope, rows_params = self._shown_rows("c.")
        sql = f"""
            SELECT count(*) FROM {t} c
            WHERE c.tenant_id = %(tenant)s{rows_scope} AND {value_sql} IS NULL
        """
        params = {"tenant": self._tenant, **rows_params}
        row = self._with_retry(lambda conn: conn.execute(sql, params).fetchone())
        return 0 if row is None else int(row[0])

    def scope_centroids(
        self,
        dimension: str = "folder",
        min_chunks: int = 1,
        scope: Scope | None = None,
    ) -> list[tuple[str, int, list[float]]]:
        """``[(value, chunk_count, centroid)]`` for one dimension within the request scope.

        The centroid is the MEAN of the chunk embeddings already stored, so building it costs one
        aggregate scan and **no embedding calls**. That is the whole reason the folder prior is
        cheap enough to consider: the folder vectors are not a new representation of the corpus,
        they are a summary of the one it already has.

        ⚠️ **Centroid quality tracks folder size and the caller must weigh that.** A folder of
        three chunks has a centroid that is nearly one chunk; a folder holding most of the corpus
        has one that is nearly the corpus mean, and a cosine against the corpus mean discriminates
        nothing. `chunk_count` is returned beside the vector rather than hidden so a caller can
        refuse the degenerate ends, and `min_chunks` refuses the small one here.

        Rows whose dimension value is NULL (a facet nobody declared) are excluded: "no facet" is
        not a facet, and letting it aggregate would build a centroid of the corpus's leftovers and
        then rank against it as though it meant something.
        """
        if min_chunks < 1:
            raise ValueError(f"min_chunks must be >= 1, got {min_chunks}")
        t = self._table
        # `group_expression` looks the dimension up in a fixed table and raises on anything else,
        # so no caller string reaches the statement. The tenant travels as a bound parameter.
        value_sql = group_expression(dimension, "c")
        rows_scope, rows_params = self._shown_rows("c.")
        request_scope, request_params = (scope or Scope()).predicate(
            "c", source_column=self._SOURCE_COL
        )
        sql = f"""
            SELECT {value_sql} AS scope_value, count(*) AS n, AVG(c.embedding) AS centroid
            FROM {t} c
            WHERE c.tenant_id = %(tenant)s{rows_scope} {request_scope} AND {value_sql} IS NOT NULL
            GROUP BY {value_sql}
            HAVING count(*) >= %(min_chunks)s
            ORDER BY n DESC
        """
        params = {
            "tenant": self._tenant,
            **rows_params,
            **request_params,
            "min_chunks": min_chunks,
        }
        rows = self._with_retry(lambda conn: conn.execute(sql, params).fetchall())
        # `AVG(vector)` comes back as a pgvector `Vector` here and as a numpy array where
        # `register_vector` has been applied to the connection. Neither is a plain list and only
        # one of them is iterable, so the conversion asks for `to_list` before falling back.
        return [
            (
                str(value),
                int(n),
                [
                    float(x)
                    for x in (centroid.to_list() if hasattr(centroid, "to_list") else centroid)
                ],
            )
            for value, n, centroid in rows
        ]

    def cosines_for(self, ids: Sequence[str], vec: list[float]) -> dict[str, float]:
        """Cosine similarity between `vec` and each of `ids`, for ids that exist.

        `search_fused` retrieves with two query embeddings, so a hit surfaced only by the history
        variant carries a cosine against the HISTORY, not the query. `hit.score` is not
        decorative: `trust.py` thresholds on it and feeds it to `cal.confidence()`, a calibration
        fitted on cosines against the query. This puts every returned hit back on that one basis.

        Ids that do not exist are OMITTED rather than returned as 0.0. Zero is a real cosine and
        would read as a genuine poor match; absence is a different fact and the caller can tell.

        Subclasses override `_cosines_for`, not this; see `TIMED_PUBLIC_METHODS`.
        """
        if not ids:
            return {}
        with METRICS.timer(STORE_QUERY_METRIC, leg=LEG_RESCORE):
            return self._cosines_for(ids, vec)
