"""A corpus read straight from the database: one source file (View 2), and every file as a graph.

These serve tenants that have no memo folder on this machine, such as the code and docs corpora,
and work for the memory tenant too. Everything is read-only: the connection is
`recall.dashboard.db`'s read-only session, every value is a bound parameter, and each query first
sets `recall.tenant_id`, so a role that is subject to row-level security sees exactly the
tenant's rows rather than none.

Supersession is resolved with the same SQL fragment and the same pure resolver the trust layer
uses (`recall.supersession`), so a file drawn as superseded here is one search marks superseded.
The graph has the JSON shape `recall.dashboard.graph.build_graph` returns, without `unreadable`
(only a memo file can be that), so the same page draws it, plus three fields that say where it
came from (`origin`, `tenant`, `generation`) and one more edge kind:

- `supersedes`: the newer file to the one it replaces, as for memo files;
- `link`: an authored `references` or `depends_on` relation, or a Python import
  (`relation: imports`), between two files;
- `shares`: two files mentioning the same uncommon entity. A corpus with few relations and
  no Python would otherwise be stars with no lines. An entity mentioned by more than
  `SHARE_MAX_FILES` files is too common to say anything and is skipped, and each file keeps only
  its `SHARE_PER_FILE` strongest partners, so a common name cannot join everything to everything.

A file is its recorded root-relative path, else its source URI. When several roots hold that
path, the shared supersession graph identifies each copy by its source URI instead.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from psycopg import sql

from recall.dashboard.corpus_projection import (
    HUB_LINKS as HUB_LINKS,
    MAX_CHUNKS as MAX_CHUNKS,
    MAX_ENTITIES as MAX_ENTITIES,
    MAX_RELATIONS as MAX_RELATIONS,
    SHARE_MAX_FILES as SHARE_MAX_FILES,
    SHARE_PER_FILE as SHARE_PER_FILE,
    DetailChunk as DetailChunk,
    DetailEntity as DetailEntity,
    DetailRelation as DetailRelation,
    _IMPORT_PATTERN as _IMPORT_PATTERN,
    _RELATIVE_IMPORT as _RELATIVE_IMPORT,
    _instant as _instant,
    _module_of as _module_of,
    _state as _state,
    assemble_detail as assemble_detail,
    assemble_graph as assemble_graph,
    empty_graph as empty_graph,
    resolve_imports as resolve_imports,
)
from recall.dashboard.db import DashboardDB
from recall.supersession import SupersessionGraph, resolve_supersession_graph, supersession_rows_sql
from recall.supersession_records import pg_records

__all__ = [
    "HUB_LINKS", "SHARE_MAX_FILES", "SHARE_PER_FILE", "DetailChunk", "DetailEntity", "DetailRelation", "assemble_detail",
    "assemble_graph", "corpus_graph", "empty_graph", "resolve_imports", "source_detail",
]

#: The stores' supersession scan, verbatim, so this view resolves claims exactly as search does.
_SUPERSESSION_ROWS = sql.SQL(
    supersession_rows_sql(
        "recall_chunks_v1",
        source_column="source_uri",
        scope="c.tenant_id = %s AND c.generation_id = %s",
    )
)


def _generation(c: Any, tenant: str) -> str | None:
    row = c.execute("select active_generation_id from recall_tenant_state where tenant_id = %s", (tenant,)).fetchone()
    return str(row[0]) if row and row[0] else None


def _winners(c: Any, tenant: str, generation: str) -> SupersessionGraph:
    """The generation's supersession graph, resolved and windowed as search resolves it, with the
    records of forgotten and withdrawn memos (`recall.supersession.SupersessionRecord`)."""
    rows = c.execute(_SUPERSESSION_ROWS, (tenant, generation)).fetchall()
    return resolve_supersession_graph(rows, pg_records(c, tenant, "recall_chunks_v1"), tenant)


def _import_edges(
    c: Any, tenant: str, generation: str, files: set[str], *, source: str | None = None, naming: str | None = None,
) -> list[tuple[str, str]]:
    """`(importer, imported)` pairs for the Python imports in the corpus that name one of its files.

    `source` scans that source's chunks only (what one file imports). `naming` scans only the chunks
    whose text holds that module name or a relative import, the only ones that can import it
    (what imports one file), so a page about one file does not run the regex over the corpus.
    """
    rows = c.execute(
        "select coalesce(c.metadata->>'file', c.source_uri), m[1], m[2], m[3] from recall_chunks_v1 c, "
        "regexp_matches(c.text, %s, 'gn') as m where c.tenant_id = %s and c.generation_id = %s "
        "and coalesce(c.metadata->>'file', c.source_uri) like %s "
        "and (%s::text is null or c.source_uri = %s) "
        "and (%s::text is null or strpos(c.text, %s) > 0 or c.text ~ %s)",
        (_IMPORT_PATTERN, tenant, generation, "%.py", source, source, naming, naming, _RELATIVE_IMPORT),
    ).fetchall()
    return resolve_imports(rows, files)


def corpus_graph(db: DashboardDB, tenant: str, *, today: date | None = None) -> dict[str, Any]:
    """Every file of `tenant`'s active generation as a node; supersession, relations, Python
    imports and shared entities as edges. The shape of `build_graph`, see the module docstring."""
    if db.lite:
        from recall.dashboard import lite_db

        return lite_db.corpus_graph(db.dsn, tenant, today=today)
    now = _instant(today.isoformat() if today is not None else None)
    with db.connect(tenant=tenant) as c:
        generation = _generation(c, tenant)
        if generation is None:
            return empty_graph(tenant, f"{tenant} has no active generation")
        files = c.execute(
            "select coalesce(c.metadata->>'file', c.source_uri), count(*), min(coalesce(c.first_indexed_at, c.indexed_at)), "
            "max(c.metadata->>'type'), max(c.metadata->>'valid_from'), max(c.metadata->>'valid_until'), "
            "(array_agg(c.metadata->'heading_hierarchy' order by c.chunk_ordinal))[1], c.source_uri "
            "from recall_chunks_v1 c where c.tenant_id = %s and c.generation_id = %s group by 1, 8",
            (tenant, generation),
        ).fetchall()
        winner = _winners(c, tenant, generation)
        relations = c.execute(
            "select r.relation, s.canonical_name, o.canonical_name from recall_graph_relations_v1 r "
            "join recall_graph_entities_v1 s on s.tenant_id = r.tenant_id and s.generation_id = r.generation_id and s.entity_id = r.subject_id "
            "join recall_graph_entities_v1 o on o.tenant_id = r.tenant_id and o.generation_id = r.generation_id and o.entity_id = r.object_id "
            "where r.tenant_id = %s and r.generation_id = %s and s.entity_kind = 'file' and o.entity_kind = 'file' "
            "and r.relation in ('references', 'depends_on')",
            (tenant, generation),
        ).fetchall()
        # Only the entities `assemble_graph` can use: named in two or more sources and in at most
        # SHARE_MAX_FILES files, a superset of what it keeps, filtered here so the common and
        # single-file names (most of a code corpus) never leave the database.
        mentions = c.execute(
            "with ef as (select m.entity_id, coalesce(c.metadata->>'file', c.source_uri) as file, c.source_uri "
            "from recall_graph_mentions_v1 m "
            "join recall_chunks_v1 c on c.tenant_id = m.tenant_id and c.generation_id = m.generation_id and c.chunk_id = m.chunk_id "
            "join recall_graph_entities_v1 e on e.tenant_id = m.tenant_id and e.generation_id = m.generation_id and e.entity_id = m.entity_id "
            "where m.tenant_id = %s and m.generation_id = %s and e.entity_kind <> 'file' group by 1, 2, 3) "
            "select ef.entity_id, ef.file, ef.source_uri from ef where ef.entity_id in ("
            "select entity_id from ef group by 1 "
            "having count(distinct source_uri) >= 2 and count(distinct file) <= %s)",
            (tenant, generation, SHARE_MAX_FILES),
        ).fetchall()
        imports = _import_edges(c, tenant, generation, {str(row[0]) for row in files})
    return assemble_graph(
        files, winner, relations, mentions, imports, today=now, tenant=tenant, generation=generation,
    )


def source_detail(db: DashboardDB, tenant: str, file: str, *, today: date | None = None) -> dict[str, Any] | None:
    """One file of `tenant` (matched by its root-relative `file` or its `source_uri`), or None.

    Its identity, state and validity, what replaces it and what it replaces, its chunks, the
    entities they mention and the relations its file entity takes part in. A root-relative name
    shared by several sources is ambiguous; its source URI selects one copy explicitly.
    """
    if db.lite:
        from recall.dashboard import lite_db

        return lite_db.source_detail(db.dsn, tenant, file, today=today)
    now = _instant(today.isoformat() if today is not None else None)
    with db.connect(tenant=tenant) as c, c.transaction():
        # A concurrent corpus change must not split the sampled chunks and total across snapshots.
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        generation = _generation(c, tenant)
        if generation is None:
            return None
        sources = c.execute(
            "select c.source_uri from recall_chunks_v1 c where c.tenant_id = %s and c.generation_id = %s "
            "and (coalesce(c.metadata->>'file', c.source_uri) = %s or c.source_uri = %s) "
            "group by c.source_uri order by (c.source_uri = %s) desc, c.source_uri limit 2",
            (tenant, generation, file, file, file),
        ).fetchall()
        if not sources or (len(sources) > 1 and str(sources[0][0]) != file):
            return None
        source = str(sources[0][0])
        chunks = c.execute(
            "select c.chunk_id, c.chunk_ordinal, c.source_uri, c.text, c.metadata, c.indexed_at, "
            "coalesce(c.first_indexed_at, c.indexed_at), coalesce(c.metadata->>'file', c.source_uri) from recall_chunks_v1 c "
            "where c.tenant_id = %s and c.generation_id = %s "
            "and c.source_uri = %s "
            "order by c.chunk_ordinal limit %s",
            (tenant, generation, source, MAX_CHUNKS + 1),
        ).fetchall()
        if not chunks:
            return None
        canonical = str(chunks[0][7])
        total, first_indexed, last_indexed = c.execute(
            "select count(*), min(coalesce(c.first_indexed_at, c.indexed_at)), max(c.indexed_at) "
            "from recall_chunks_v1 c where c.tenant_id = %s and c.generation_id = %s "
            "and c.source_uri = %s",
            (tenant, generation, source),
        ).fetchone()
        graph = _winners(c, tenant, generation)
        key = graph.key(canonical, source)
        collided = key != canonical
        entities = c.execute(
            "select e.canonical_name, e.entity_kind, count(*) from recall_graph_mentions_v1 m "
            "join recall_graph_entities_v1 e on e.tenant_id = m.tenant_id and e.generation_id = m.generation_id and e.entity_id = m.entity_id "
            "join recall_chunks_v1 c on c.tenant_id = m.tenant_id and c.generation_id = m.generation_id and c.chunk_id = m.chunk_id "
            "where m.tenant_id = %s and m.generation_id = %s and c.source_uri = %s "
            "and e.entity_kind <> 'file' group by 1, 2 order by 3 desc, 1 limit %s",
            (tenant, generation, source, MAX_ENTITIES),
        ).fetchall()
        relations = c.execute(
            "select r.relation, r.status, s.canonical_name, s.entity_kind, o.canonical_name, o.entity_kind "
            "from recall_graph_relations_v1 r "
            "join recall_graph_entities_v1 s on s.tenant_id = r.tenant_id and s.generation_id = r.generation_id and s.entity_id = r.subject_id "
            "join recall_graph_entities_v1 o on o.tenant_id = r.tenant_id and o.generation_id = r.generation_id and o.entity_id = r.object_id "
            "where r.tenant_id = %s and r.generation_id = %s and ((s.entity_kind = 'file' and s.canonical_name = %s) "
            "or (o.entity_kind = 'file' and o.canonical_name = %s)) order by 1, 3, 5 limit %s",
            (tenant, generation, canonical, canonical, MAX_RELATIONS),
        ).fetchall()
        imports: list[tuple[str, str]] = []
        imported_by: list[tuple[str, str]] = []
        if canonical.endswith(".py"):
            # Resolution needs every file's module path; the regex runs only over this source (what
            # it imports) and over the chunks that name its module (what imports it).
            every = {
                str(row[0]) for row in c.execute(
                    "select distinct coalesce(c.metadata->>'file', c.source_uri) from recall_chunks_v1 c "
                    "where c.tenant_id = %s and c.generation_id = %s",
                    (tenant, generation),
                ).fetchall()
            }
            imports = _import_edges(c, tenant, generation, every, source=source)
            module = _module_of(canonical)
            if module:
                imported_by = _import_edges(c, tenant, generation, every, naming=module.rsplit(".", 1)[-1])
        successor = graph.successor(key, now=now)
        replaced = sorted(old for old, claims in graph.candidates.items() if any(f == key for f, _when in claims))
        named = [name for name in (successor, *replaced) if name]
        indexed: set[str] = set()
        if named:
            indexed = {
                graph.key(str(path), str(uri)) for path, uri in c.execute(
                    "select coalesce(c.metadata->>'file', c.source_uri), c.source_uri from recall_chunks_v1 c "
                    "where c.tenant_id = %s and c.generation_id = %s "
                    "and (coalesce(c.metadata->>'file', c.source_uri) = any(%s) or c.source_uri = any(%s)) group by 1, 2",
                    (tenant, generation, named, named),
                ).fetchall()
            }

    return assemble_detail(
        tenant=tenant, generation=generation, key=key, source=source, canonical=canonical, chunks=chunks,
        total=total, first_indexed=first_indexed, last_indexed=last_indexed, graph=graph, successor=successor,
        replaced=replaced, indexed=indexed, entities=entities, relations=relations, collided=collided,
        imports=imports, imported_by=imported_by, today=now,
    )
