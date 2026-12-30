"""PostgreSQL source identity, erasure lookup, and indexing metadata."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import psycopg

from recall.frontmatter import SUPERSEDES_HELD_KEY
from recall.index_lock import single_writer
from recall.supersession_hold import HeldSupersession, SupersessionStanding, held_claims, pg_approve, standing_of
from recall.supersession_records import (
    erasure_subjects, names_to_record, pg_pruned_hold_scope_sql, pg_pruned_hold_subjects, pg_records,
    records_matching, sources_matching,
)
from recall.types import IMAGE_RECORD_TYPE

_T = TypeVar("_T")


class SourceCatalogMixin:
    if TYPE_CHECKING:
        _table: str
        _tenant: str
        _SOURCE_COL: str

        def _with_retry(self, op: Callable[[psycopg.Connection], _T]) -> _T: ...
        def _row_scope_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]: ...

        @property
        def record_scope(self) -> str: ...

    def sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]:
        """Resolve caller-facing identifiers to the DB `source` value(s) to delete, this tenant only.

        A ``recall_search`` hit's ``source`` field is the root-relative ``metadata['file']`` for an
        indexed chunk (or the raw ``source`` for a legacy row that predates ``file`` metadata),
        while deletion keys on the absolute ``source`` column. So a caller-supplied identifier
        matches a row by EITHER its ``file`` metadata or its ``source``. Returns
        ``{identifier: [source, ...]}`` for the identifiers that resolved to at least one row;
        identifiers that matched nothing are simply absent (the caller reports them not-found).
        """
        if not identifiers:
            return {}
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"""
                SELECT DISTINCT source, metadata->>'file' AS file
                FROM {self._table}
                WHERE tenant_id = %s AND (metadata->>'file' = ANY(%s) OR source = ANY(%s))
                """,
                (self._tenant, identifiers, identifiers),
            ).fetchall()
        )
        requested = set(identifiers)
        resolved: dict[str, list[str]] = {}
        for source, file in rows:
            for ident in {file, source} & requested:
                bucket = resolved.setdefault(ident, [])
                if source not in bucket:
                    bucket.append(source)
        return resolved

    def recorded_sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]:
        """`sources_for_identifiers` for memos that are no longer indexed but that a
        `SupersessionRecord` still stands for: what a withdrawal of a memo forgotten or pruned
        earlier names. Matches every record's `file` or `source`; a memo indexed again under
        the same name is found by `sources_for_identifiers` as well."""
        if not identifiers:
            return {}
        records = self._with_retry(lambda conn: pg_records(conn, self._tenant, self.record_scope))
        return records_matching(records, identifiers)

    def pruned_sources_for_erasure(self, identifiers: list[str]) -> dict[str, list[str]]:
        return self._pruned_sources_for_erasure(identifiers, self.record_scope)

    def _pruned_sources_for_erasure(
        self, identifiers: list[str], scope: str, *, quote_table: bool = False,
    ) -> dict[str, list[str]]:
        if not identifiers:
            return {}
        subjects = self._with_retry(
            lambda conn: pg_pruned_hold_subjects(
                conn, self._tenant, scope, identifiers, allow_file=True, quote_table=quote_table,
            )
        )
        return sources_matching(((source, file) for source, file, _digest in subjects), identifiers)

    def erasure_subjects(self, sources: list[str], *, recorded: bool = False) -> dict[str, set[str]]:
        """`{source: {name, ...}}`: every name a source security policy decides `sources` by
        (`recall.supersession_records.erasure_subjects` states the rule).

        What an erasure must authorize after `sources_for_identifiers` resolved the names it was
        asked for: a name matches a row by its `file` OR its `source`, so the rows it reaches can
        be authorized by names the caller never gave. With `recorded`, the names of the
        `SupersessionRecord`s standing for `sources` count too, as a withdrawal reaches them.
        """
        if not sources:
            return {}
        rows = self._erasure_subject_rows(sources)
        records = (
            self._with_retry(lambda conn: pg_records(conn, self._tenant, self.record_scope, sources))
            if recorded
            else []
        )
        return erasure_subjects([(source, file) for source, file, _digest in rows], records)

    def names_to_record(self, sources: list[str]) -> dict[str, set[str]]:
        """The names a removal or rename record of `sources` keeps, read before their rows go
        (`recall.supersession_records.names_to_record` states the rule)."""
        return names_to_record(self._erasure_subject_rows(sources)) if sources else {}

    def _erasure_subject_rows(self, sources: list[str]) -> list[tuple[Any, ...]]:
        """`(source, file, policy_digest)` for every row of `sources` in this tenant."""
        def _op(conn: psycopg.Connection) -> list[tuple[Any, ...]]:
            rows = conn.execute(
                f"SELECT DISTINCT source, metadata->>'file', metadata->>'security_policy_digest' "
                f"FROM {self._table} WHERE tenant_id = %s AND source = ANY(%s)",
                (self._tenant, sources),
            ).fetchall()
            return rows + pg_pruned_hold_subjects(conn, self._tenant, self.record_scope, sources)

        return self._with_retry(_op)

    def served_sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]:
        """`sources_for_identifiers`: every row of this table is served, so the erasure resolver
        is also the read-time one (`recall.fact_retraction.served_sources`); `GenerationStore`
        narrows it to its pinned generation."""
        return self.sources_for_identifiers(list(identifiers))

    def served_identifiers(self, identifiers: list[str]) -> set[str]:
        """The identifiers (a row's `file` or its `source`) this store serves now.

        What `recall_current_facts` asks to hide a fact whose every memo is gone
        (`recall.provenance_controller.absent_fact_ids`). Here every row is served, so it is the
        keys of `sources_for_identifiers`; `GenerationStore` narrows it to its pinned generation.
        """
        return set(self.sources_for_identifiers(list(identifiers)))

    def project_file_hashes(self, project: str) -> dict[str, str]:
        """`{root-relative file: content hash}` for one declared project.

        ⛔ **Machine-independent, which `source` is not.** `source_content_hashes` keys on the
        absolute path, so the same memo indexed from `/home/.../memory/acme/note.md` and from
        `C:\\Users\\...\\memstores\\acme\\note.md` looks like two different files: the skip test
        misses, every file is re-embedded, and `replace_sources` deletes nothing because it too
        keys on `source`. Measured on a live corpus: 452 duplicate rows in one project, 615 in
        another, and a search returning the same chunk twice.

        Scoped to a DECLARED project. Without one, two roots indexed into a single tenant may be
        different corpora that happen to share relative paths, and merging them is not a guess this
        layer may make. `metadata->>'file'` is already the root-relative path and already documents
        itself as the thing that identifies a file; it simply was not what the decisions used.
        """
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT DISTINCT metadata->>'file', "
                f"coalesce(metadata->>'index_fingerprint', metadata->>'content_hash', '') "
                f"FROM {self._table} "
                f"WHERE tenant_id = %s AND metadata->>'project' = %s "
                f"AND metadata->>'file' IS NOT NULL",
                (self._tenant, project),
            ).fetchall()
        )
        return {name: digest for name, digest in rows}

    def sources_present(self, sources: Sequence[str]) -> set[str]:
        """Which of `sources` this tenant holds, by an indexed lookup of the named sources only.

        What `recall forget` and `recall withdraw` ask; `source_content_hashes` answers it too, but
        by listing every source of the tenant (with a jsonb extraction per row) to check a few.
        """
        if not sources:
            return set()
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT DISTINCT source FROM {self._table} WHERE tenant_id = %s AND source = ANY(%s)",
                (self._tenant, list(sources)),
            ).fetchall()
        )
        return {str(row[0]) for row in rows}

    def source_content_hashes(self) -> dict[str, str]:
        """Return the content hashes of all sources stored for this tenant.

        One row per source: the hash is a property of the file, so every chunk of it carries the
        same value and `DISTINCT` collapses them. A source indexed before content hashing existed
        has no hash and is reported as `""`, which can never equal a real sha256 — so it is
        re-indexed once and then skipped like everything else.

        """
        return self._source_content_hashes(for_directory_index=False)

    def directory_source_content_hashes(self) -> dict[str, str]:
        """Return hashes for directory indexing and pruning, excluding retained image originals."""
        return self._source_content_hashes(for_directory_index=True)

    def _source_content_hashes(self, *, for_directory_index: bool) -> dict[str, str]:
        query = (
            f"SELECT DISTINCT source, coalesce(metadata->>'index_fingerprint', "
            f"metadata->>'content_hash', '') FROM {self._table} WHERE tenant_id = %s"
        )
        params: tuple[str, ...] = (self._tenant,)
        if for_directory_index:
            query += " AND metadata->>'record_type' IS DISTINCT FROM %s"
            params = (self._tenant, IMAGE_RECORD_TYPE)
        rows = self._with_retry(
            lambda conn: conn.execute(query, params).fetchall()
        )
        return {source: content_hash for source, content_hash in rows}

    def indexed_via_for(self, sources: Sequence[str]) -> dict[str, str]:
        """`{source: indexed_via}` for the `sources` a write is about to replace: the channel each
        first entered the index through, which `Indexer._flush` keeps across the re-index."""
        if not sources:
            return {}
        scope, scope_args = self._row_scope_args()
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT DISTINCT {self._SOURCE_COL}, metadata->>'indexed_via' FROM {self._table} "
                f"WHERE tenant_id = %s{scope} AND {self._SOURCE_COL} = ANY(%s) "
                f"AND metadata->>'indexed_via' IS NOT NULL",
                (self._tenant, *scope_args, list(sources)),
            ).fetchall()
        )
        return {str(source): str(via) for source, via in rows}

    def supersession_standing(self, sources: Sequence[str]) -> dict[str, SupersessionStanding]:
        """The `supersedes:` references in effect and held for the `sources` a write is about to
        replace, which `Indexer._flush` keeps across it (`recall.supersession_hold`)."""
        if not sources:
            return {}
        scope, scope_args = self._row_scope_args()

        def _op(conn: psycopg.Connection) -> dict[str, SupersessionStanding]:
            candidates = conn.execute(
                f"WITH live AS (SELECT {self._SOURCE_COL} AS source, metadata FROM {self._table} "
                f"WHERE tenant_id = %s{scope} AND {self._SOURCE_COL} = ANY(%s)) "
                "SELECT source, metadata, NULL::text[] FROM live UNION ALL "
                "SELECT h.source, NULL::jsonb, h.targets FROM recall_pruned_supersession_holds AS h "
                f"WHERE h.tenant_id = %s AND h.scope = {pg_pruned_hold_scope_sql()} AND h.source = ANY(%s) "
                "AND NOT EXISTS (SELECT 1 FROM live WHERE live.source = h.source)",
                (self._tenant, *scope_args, list(sources), self._tenant, self.record_scope, list(sources)),
            ).fetchall()
            rows = [(source, metadata) for source, metadata, _targets in candidates if metadata is not None]
            pruned = [(source, targets) for source, _metadata, targets in candidates if targets]
            absent = sorted(set(sources) - {str(source) for source, _metadata in rows})
            return standing_of(rows, pg_records(conn, self._tenant, self.record_scope, absent), pruned)

        return self._with_retry(_op)

    def held_supersessions(self) -> list[HeldSupersession]:
        """Every `supersedes:` declaration of this tenant that waits for a person's approval."""
        scope, scope_args = self._row_scope_args()
        return held_claims(self._with_retry(
            lambda conn: conn.execute(
                f"SELECT {self._SOURCE_COL}, metadata FROM {self._table} "
                f"WHERE tenant_id = %s{scope} AND metadata ? '{SUPERSEDES_HELD_KEY}'",
                (self._tenant, *scope_args),
            ).fetchall()
        ))

    def approve_supersession(self, claim: HeldSupersession, *, approved_by: str) -> None:
        """Put `claim`'s declarations into effect; refuses when they are not held as shown."""

        def _op(conn: psycopg.Connection) -> None:
            with conn.transaction():
                pg_approve(
                    conn, claim, tenant=self._tenant, table=self._table, id_columns=("id",),
                    source_column=self._SOURCE_COL, approved_by=approved_by,
                )

        with single_writer(self, purpose="approval"):
            self._with_retry(_op)

    def source_raw_hashes(self) -> dict[str, str]:
        """Raw content hashes by source, independent of embedding profile or context mode."""
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT DISTINCT source, coalesce(metadata->>'content_hash', '') "
                f"FROM {self._table} WHERE tenant_id = %s",
                (self._tenant,),
            ).fetchall()
        )
        return {source: content_hash for source, content_hash in rows}

    def source_raw_hashes_for(self, sources: Sequence[str]) -> dict[str, str]:
        """`source_raw_hashes()` for `sources` alone, by the source index; an absent one is left out."""
        if not sources:
            return {}
        rows = self._with_retry(
            lambda conn: conn.execute(
                f"SELECT DISTINCT source, coalesce(metadata->>'content_hash', '') "
                f"FROM {self._table} WHERE tenant_id = %s AND source = ANY(%s)",
                (self._tenant, list(sources)),
            ).fetchall()
        )
        return {source: content_hash for source, content_hash in rows}
