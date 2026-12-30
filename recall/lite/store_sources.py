"""SQLite source identity, scope inventory, and erasure lookups."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

from recall.chunk_records import FORGET_SOURCE_ALIASES, NAME_RECORDS, names_by_source, sources_by_name
from recall.frontmatter import SUPERSEDES_HELD_KEY
from recall.lite.store_query import _json_text
from recall.scope_predicates import FACET_METADATA_KEY, group_expression
from recall.supersession import SupersessionRecord
from recall.supersession_hold import HeldSupersession, SupersessionStanding, held_claims, standing_of
from recall.supersession_records import (
    erasure_subjects, names_to_record, records_matching, sources_matching, sqlite_records,
)


#: Audit events that keep a memo a person forgot out of every walk of its folder until its file is
#: indexed by name (`LiteStore.forgotten_sources`). Names only; the payload is empty.
FORGOTTEN_EVENT = "memo_forgotten"
RESTORED_EVENT = "memo_restored"


def source_review_hash(connection: sqlite3.Connection, source: str) -> str | None:
    """The current hash only when this source was indexed without a source policy."""
    row = connection.execute(
        "SELECT json_extract(metadata, '$.content_hash') FROM chunks "
        "WHERE source = ? AND json_extract(metadata, '$.security_policy_digest') IS NULL LIMIT 1",
        (source,),
    ).fetchone()
    return str(row[0]) if row is not None and row[0] is not None else None


class LiteSourceCatalogMixin:
    if TYPE_CHECKING:
        _conn: sqlite3.Connection
        _lock: threading.RLock
        _table: str

        def _metadata_values(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]: ...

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

    def source_raw_hashes_for(self, sources: Sequence[str]) -> dict[str, str]:
        """`source_raw_hashes()` for `sources` alone, by the `source` index; an absent one is left out."""
        if not sources:
            return {}
        rows = self._metadata_values(
            "SELECT DISTINCT source, coalesce(json_extract(metadata, '$.content_hash'), '') FROM chunks "
            "WHERE source IN (SELECT value FROM json_each(?))",
            (json.dumps(list(sources)),),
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

    def supersession_standing(self, sources: Sequence[str]) -> dict[str, SupersessionStanding]:
        """`PgVectorStore.supersession_standing` on the lite file."""
        candidates = self._metadata_values(
            "WITH live AS (SELECT source, metadata FROM chunks WHERE source IN (SELECT value FROM json_each(?))) "
            "SELECT source, metadata, NULL FROM live UNION ALL "
            "SELECT h.source, NULL, h.targets FROM pruned_supersession_holds AS h "
            "WHERE h.source IN (SELECT value FROM json_each(?)) "
            "AND NOT EXISTS (SELECT 1 FROM live WHERE live.source = h.source)",
            (json.dumps(list(sources)), json.dumps(list(sources))),
        )
        rows = [(source, json.loads(metadata)) for source, metadata, _targets in candidates if metadata is not None]
        pruned = [(source, json.loads(targets)) for source, _metadata, targets in candidates if targets is not None]
        absent = sorted(set(sources) - {source for source, _metadata in rows})
        with self._lock:
            records = sqlite_records(self._conn, self._table, absent)
        return standing_of(rows, records, ((source, targets) for source, targets in pruned if targets))

    def pruned_sources_for_erasure(self, identifiers: list[str]) -> dict[str, list[str]]:
        wanted = json.dumps(identifiers)
        rows = self._metadata_values(
            "SELECT source, file FROM pruned_supersession_holds WHERE source IN (SELECT value FROM json_each(?)) "
            "OR file IN (SELECT value FROM json_each(?))",
            (wanted, wanted),
        )
        return sources_matching(rows, identifiers)

    def held_supersessions(self) -> list[HeldSupersession]:
        """`PgVectorStore.held_supersessions` on the lite file."""
        return held_claims((str(source), json.loads(metadata)) for source, metadata in self._metadata_values(
            "SELECT source, metadata FROM chunks WHERE json_extract(metadata, ?) IS NOT NULL",
            (f"$.{SUPERSEDES_HELD_KEY}",),
        ))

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

    def names_to_record(self, sources: list[str]) -> dict[str, set[str]]:
        """`PgVectorStore.names_to_record`: what a removal or rename record of `sources` keeps."""
        return names_to_record(self._erasure_subject_rows(sources)) if sources else {}

    def _erasure_subject_rows(self, sources: list[str]) -> list[tuple[str, str | None, str | None]]:
        wanted = json.dumps(sources)
        rows = [
            (source, _json_text(metadata, "file"), _json_text(metadata, "security_policy_digest"))
            for source, raw in self._metadata_values(
                "SELECT DISTINCT source, metadata FROM chunks "
                "WHERE source IN (SELECT value FROM json_each(?))",
                (wanted,),
            )
            for metadata in (json.loads(raw),)
        ]
        return rows + self._metadata_values(
            "SELECT source, file, NULLIF(policy_digest, '') FROM pruned_supersession_holds "
            "WHERE source IN (SELECT value FROM json_each(?))",
            (wanted,),
        )

    def served_sources_for_identifiers(self, identifiers: list[str]) -> dict[str, list[str]]:
        """`sources_for_identifiers`: every row of this file is served, as `PgVectorStore`'s."""
        return self.sources_for_identifiers(list(identifiers))

    def served_identifiers(self, identifiers: list[str]) -> set[str]:
        """The identifiers this file serves now: every row is served, as `PgVectorStore`'s."""
        return set(self.sources_for_identifiers(list(identifiers)))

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
        return self._sources_recorded_as(names, (FORGET_SOURCE_ALIASES,))

    def sources_once_named(self, names: Sequence[str]) -> dict[str, set[str]]:
        """`{name: {source, ...}}`: the sources recorded as having had each of these file names, when
        the indexer (`prune_source_chunks`) or a forget (`forget_source_chunks`) removed chunks, or an
        index gave the memo another name (`rename_source`). A record written before the names were
        kept answers nothing."""
        return self._sources_recorded_as(names, NAME_RECORDS)

    def names_once_recorded(self, sources: Sequence[str]) -> dict[str, set[str]]:
        """`{source: {name, ...}}`: the names that decide each of these exact sources once it has no
        row, from the records `sources_once_named` reads (`names_by_source` states the rule)."""
        if not sources:
            return {}
        rows = self._metadata_values(
            "SELECT source_uri, event_type, payload FROM audit_events "
            "WHERE event_type IN (SELECT value FROM json_each(?)) "
            "AND source_uri IN (SELECT value FROM json_each(?)) ORDER BY rowid",
            (json.dumps(list(NAME_RECORDS)), json.dumps(list(sources))),
        )
        kept = ((source, kind, json.loads(payload)) for source, kind, payload in rows)
        return names_by_source((source, kind, had.get("names"), had.get("aliases")) for source, kind, had in kept)

    def _sources_recorded_as(self, names: Sequence[str], event_types: Sequence[str]) -> dict[str, set[str]]:
        if not names:
            return {}
        rows = self._metadata_values(
            "SELECT recorded.value, audit_events.source_uri "
            "FROM audit_events, json_each(COALESCE(json_extract(audit_events.payload, '$.names'), "
            "json_extract(audit_events.payload, '$.aliases'))) AS recorded "
            "WHERE audit_events.event_type IN (SELECT value FROM json_each(?)) "
            "AND recorded.value IN (SELECT value FROM json_each(?))",
            (json.dumps(list(event_types)), json.dumps(list(names))),
        )
        return sources_by_name(rows)
