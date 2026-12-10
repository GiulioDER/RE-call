"""A corpus read straight from the database: one source file (View 2), and every file as a graph.

These serve tenants that have no memo folder on this machine, such as the code and docs corpora,
and work for the memory tenant too. Everything is read-only: the connection is
`recall.dashboard.db`'s read-only session, every value is a bound parameter, and each query first
sets `recall.tenant_id`, so a role that is subject to row-level security sees exactly the
tenant's rows rather than none.

Supersession is resolved with the same SQL fragment and the same pure resolver the trust layer
uses (`recall.supersession`), so a file drawn as superseded here is one search marks superseded.
The graph has the JSON shape `recall.dashboard.graph.build_graph` returns, so the same page draws
it, plus three fields that say where it came from (`origin`, `tenant`, `generation`) and one more
edge kind:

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

import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from pathlib import PurePosixPath
from typing import Any

from psycopg import sql

from recall.dashboard.db import DashboardDB
from recall.dashboard.graph import HUB_OUT_LINKS
from recall.frontmatter import supersedes_targets, validity_bounds
from recall.supersession import SupersessionGraph, resolve_supersession_graph, supersession_rows_sql
from recall.supersession_records import pg_records

__all__ = [
    "HUB_LINKS", "SHARE_MAX_FILES", "SHARE_PER_FILE", "DetailChunk", "DetailEntity", "DetailRelation", "assemble_detail",
    "assemble_graph", "corpus_graph", "empty_graph", "resolve_imports", "source_detail",
]

#: `assemble_detail`'s rows, as both its producers build them (CCA CODE-003): a chunk is
#: `(chunk_id, ordinal, source_uri, text, metadata, indexed_at, first indexed, file)`, with the
#: times as each store holds them; an entity `(name, kind, mentions)`; a relation `(relation,
#: status, subject, subject kind, object, object kind)`.
DetailChunk = tuple[str, int | None, str, str, dict[str, Any] | None, date | str | None, date | str | None, str]
DetailEntity = tuple[str, str, int]
DetailRelation = tuple[str, str, str, str, str, str]

#: An entity named in more files than this is too common to link them (a project name, `self`).
SHARE_MAX_FILES = 8
#: The strongest shared-entity partners each file keeps.
SHARE_PER_FILE = 4
#: A file with at least this many outgoing links is an index page, hidden by default: the memo
#: graph's own threshold, so the two graphs agree.
HUB_LINKS = HUB_OUT_LINKS
#: Bounds on what one View 2 page reads.
MAX_CHUNKS = 200
MAX_ENTITIES = 60
MAX_RELATIONS = 120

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


#: A Python import line: `from MODULE import NAMES` or `import MODULE`. Matched inside Postgres
#: (newline-sensitive, so `^` is a line start), so only the matches leave the database. The names
#: may be empty: `from pkg import (` ending its line names them on the lines below, which a
#: line-sensitive match cannot read, so it links to `pkg` alone.
_IMPORT_PATTERN = r"^[ \t]*(?:from[ \t]+([.A-Za-z0-9_]+)[ \t]+import[ \t]+\(?([A-Za-z0-9_, \t]*)|import[ \t]+([A-Za-z0-9_.]+))"
#: A relative `from .` import, which names its target by position rather than by name.
_RELATIVE_IMPORT = r"(^|\n)[ \t]*from[ \t]+\."


def _module_of(file: str) -> str | None:
    """`pkg/sub/mod.py` -> `pkg.sub.mod`; `pkg/__init__.py` -> `pkg`."""
    if not file.endswith(".py"):
        return None
    parts = file[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(p for p in parts if p) or None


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


_STDLIB = frozenset(sys.stdlib_module_names)


def resolve_imports(rows: Any, files: set[str]) -> list[tuple[str, str]]:
    """`(importer, imported)` file pairs from `(importer, from_module, names, plain_module)` matches.

    A module resolves by its full dotted path, else as the dotted tail of exactly one file's module
    (a corpus indexed from a parent directory adds a prefix to every path); a tail two files share
    resolves to neither, and so does a module named like the standard library (`import inspect` is
    not `recall/lite/inspect.py`) unless its full path is a file. `from pkg import name` links to
    `pkg/name.py` when that is a file, else to `pkg`. A relative import resolves against the
    importing file's package. Pure.
    """
    by_module: dict[str, str] = {}
    by_suffix: dict[str, set[str]] = defaultdict(set)
    for file in files:
        module = _module_of(file)
        if module:
            by_module[module] = file
            parts = module.split(".")
            for i in range(len(parts)):
                by_suffix[".".join(parts[i:])].add(file)

    def resolve(module: str) -> str | None:
        if module in by_module:
            return by_module[module]
        if module.split(".", 1)[0] in _STDLIB:
            return None
        found = by_suffix.get(module)
        return next(iter(found)) if found and len(found) == 1 else None

    pairs: set[tuple[str, str]] = set()
    for importer, from_module, names, plain in rows:
        targets: list[str | None] = []
        if plain:
            targets.append(resolve(plain))
        elif from_module:
            base = from_module
            if base.startswith("."):
                package = (_module_of(importer) or "").split(".")
                if not importer.endswith("__init__.py"):
                    package = package[:-1]
                dots = len(base) - len(base.lstrip("."))
                if dots - 1 > len(package):
                    continue  # climbs above the indexed tree: no file here is its target
                package = package[: len(package) - (dots - 1)] if dots > 1 else package
                rest = base.lstrip(".")
                base = ".".join([*package, rest] if rest else package)
            for name in (n.strip() for n in (names or "").split(",")):
                if name:
                    targets.append(resolve(f"{base}.{name}") or resolve(base))
            if not (names or "").strip():
                targets.append(resolve(base))
        for target in targets:
            if target and target != importer:
                pairs.add((importer, target))
    return sorted(pairs)


def _day(value: Any) -> str:
    if isinstance(value, datetime):
        return value.astimezone(UTC).date().isoformat()
    return str(value)[:10] if value else ""


def _title(file: str, hierarchy: Any) -> str:
    if isinstance(hierarchy, list):
        for heading in hierarchy:
            if isinstance(heading, str) and heading.strip():
                return heading.strip()[:160]
    return PurePosixPath(file).stem or file


def _iso_day(value: Any) -> Any:
    """A validity date as `YYYY-MM-DD` when it parses as one, else the value as written."""
    try:
        start, _ = validity_bounds({"valid_from": value}) if value else (None, None)
    except ValueError:
        return value
    return start.date().isoformat() if start else value


def _instant(today: str | datetime | None) -> datetime:
    """The live clock or the evaluation instant for an explicitly selected calendar day."""
    if today is None:
        return datetime.now(UTC)
    if isinstance(today, str):
        return datetime.fromisoformat(today[:10]).replace(hour=12, tzinfo=UTC)
    return today


def _state(file: str, graph: SupersessionGraph, valid_from: str | None, valid_until: str | None, today: str | datetime) -> str:
    """The trust gate's verdict for `file` on `today`, in this view's words: `superseded` only
    while a successor is itself valid (the window rule), `ambiguous` for a file a claim cannot
    pick out, `invalid_metadata` for validity dates the gate cannot read, and `not_yet_valid`
    apart from `expired`. A self-claim is no claim."""
    if file in graph.unresolved:
        return "ambiguous"
    try:
        # The trust gate's own parse: it accepts `2026-9-30`, which a string comparison orders
        # after `2026-11-04`, drawing an expired file current.
        start, end = validity_bounds({"valid_from": valid_from, "valid_until": valid_until})
    except ValueError:
        # A malformed date or an empty window: the gate refuses the file as `invalid_metadata`,
        # ahead of supersession (`recall.trust_gate`), so this view says so rather than guessing.
        return "invalid_metadata"
    now = _instant(today)
    if graph.successor(file, now=now) is not None:
        return "superseded"
    if end is not None and end < now:
        return "expired"
    if start is not None and start > now:
        return "not_yet_valid"
    return "current"


def empty_graph(tenant: str, note: str) -> dict[str, Any]:
    """The corpus graph of no corpus, `note` saying why: one shape for both readers (CCA CODE-007)."""
    return {"nodes": [], "edges": [], "counts": {"memos": 0, "edges": 0}, "notes": [note],
            "origin": "database", "tenant": tenant, "generation": None}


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


class _CorpusGraph(dict[str, Any]):
    time_sensitive: bool = False


def _corpus_nodes(
    files: Any, graph: SupersessionGraph, now: datetime, day: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]], bool]:
    """`assemble_graph`'s nodes, keyed by node, the node keys of each path, and whether a file's
    validity carries a time of day."""
    nodes: dict[str, dict[str, Any]] = {}
    path_keys: dict[str, set[str]] = defaultdict(set)
    time_sensitive = False
    for file, chunks, first, kind, valid_from, valid_until, hierarchy, *sources in files:
        key = graph.key(file, str(sources[0]) if sources else None)
        path_keys[file].add(key)
        time_sensitive = time_sensitive or any(
            value is not None and len(str(value).strip()) > 10 for value in (valid_from, valid_until)
        )
        nodes[key] = {
            "id": key, "title": _title(file, hierarchy), "description": f"{chunks} chunk(s)", "type": kind or "",
            "state": _state(key, graph, valid_from, valid_until, now), "born": _day(first) or day,
            # ISO dates, as the memo graph sends: the page compares them as strings, and an
            # unpadded `2026-9-30` would sort after `2026-10-05`.
            "valid_from": _iso_day(valid_from), "valid_until": _iso_day(valid_until),
            "folder": file.split("/", 1)[0] if "/" in file else "", "issues": [], "chunks": chunks,
            "indexed_via": sources[1] if len(sources) > 1 else None,
        }
    return nodes, path_keys, time_sensitive


def _mutual_shares(by_entity: dict[Any, set[str]]) -> list[tuple[str, str, int]]:
    """The `shares` edges `assemble_graph` draws, in order, each with the number of entities its pair shares."""
    pair_weight: Counter[tuple[str, str]] = Counter()
    for members in by_entity.values():
        if 2 <= len(members) <= SHARE_MAX_FILES:
            ordered = sorted(members)
            for i, a in enumerate(ordered):
                for b in ordered[i + 1:]:
                    pair_weight[(a, b)] += 1
    partners: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for (a, b), weight in pair_weight.items():
        partners[a].append((weight, b))
        partners[b].append((weight, a))
    # Mutual: an edge survives only when each file ranks the other among its strongest, so no file
    # ends up with more than SHARE_PER_FILE of them. Keeping an edge either end ranks would let a
    # file that is the only partner of many small files collect them all, the hub this prevents.
    best = {
        file: {other for _weight, other in sorted(found, key=lambda item: (-item[0], item[1]))[:SHARE_PER_FILE]}
        for file, found in partners.items()
    }
    kept = {(min(a, b), max(a, b)) for a, mine in best.items() for b in mine if a in best.get(b, ())}
    return [(a, b, pair_weight[(a, b)]) for a, b in sorted(kept)]


def assemble_graph(
    files: Any,
    winner: SupersessionGraph | dict[str, str],
    relations: Any,
    mentions: Any,
    imports: list[tuple[str, str]],
    *,
    today: str | datetime,
    tenant: str,
    generation: str,
) -> dict[str, Any]:
    """The graph from the queries' rows. Pure, so its rules are testable without a database.

    `files`: `(file, chunks, first indexed, type, valid_from, valid_until, heading hierarchy)`
    with an optional eighth `source_uri` column for resolving copies and a ninth `indexed_via`
    (the write channel, `recall.frontmatter.INDEXED_VIA_KEY`) that a lite file supplies;
    `winner`: superseded file -> the file replacing it; `relations`: `(relation, subject file,
    object file)`; `mentions`: `(entity id, file)` with an optional third `source_uri` column;
    `imports`: `(importer, imported)`.

    Every edge end goes through the node keys: a path several roots hold is one node per copy
    (`SupersessionGraph.key`), so a relation or import naming only the path picks no copy and draws
    nothing, and a mention, which carries its source, joins the copy that holds it.
    """
    now = _instant(today)
    day = now.date().isoformat()
    graph = winner if isinstance(winner, SupersessionGraph) else SupersessionGraph.from_parts(winner)
    time_sensitive = any(
        (start is not None and start.time() != time.min) or (end is not None and end.time() != time.max)
        for start, end in graph.windows.values()
    )
    replaced_by = graph.edges
    nodes, path_keys, dated_instant = _corpus_nodes(files, graph, now, day)
    time_sensitive = time_sensitive or dated_instant

    def node_of(path: str, source: str | None = None) -> str | None:
        """The node a path (and, when known, its source) is drawn as; None when ambiguous."""
        if source:
            key = graph.key(path, source)
            return key if key in nodes else None
        keys = path_keys.get(path, set())
        return next(iter(keys)) if len(keys) == 1 else None

    edges: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def add(source: str | None, target: str | None, kind: str, **extra: Any) -> None:
        if source is None or target is None:
            return
        key = (source, target, kind)
        if source != target and source in nodes and target in nodes and key not in seen:
            seen.add(key)
            edges.append({"source": source, "target": target, "kind": kind, **extra})

    for replaced, newer in sorted(replaced_by.items()):
        add(newer, replaced, "supersedes")
    for relation, subject, obj in sorted(relations):
        add(node_of(str(subject)), node_of(str(obj)), "link", relation=relation)
    for importer, imported in imports:
        add(node_of(importer), node_of(imported), "link", relation="imports")
    by_entity: dict[Any, set[str]] = defaultdict(set)
    for entity, file, *source in mentions:
        member = node_of(str(file), str(source[0]) if source and source[0] else None)
        if member is not None:
            by_entity[entity].add(member)
    for a, b, weight in _mutual_shares(by_entity):
        add(a, b, "shares", weight=weight)

    out_links: Counter[str] = Counter(e["source"] for e in edges if e["kind"] == "link")
    degree: Counter[str] = Counter()
    for e in edges:
        degree[e["source"]] += 1
        degree[e["target"]] += 1
    for node in nodes.values():
        node["degree"] = degree[node["id"]]
        node["hub"] = out_links[node["id"]] >= HUB_LINKS
        node["isolated"] = False
    counts = Counter(node["state"] for node in nodes.values())
    kinds = Counter(e["kind"] for e in edges)
    notes: list[str] = []
    # A forgotten memo keeps retired what it replaced (`recall.supersession.SupersessionRecord`),
    # but it is no longer a file here, so its supersession has nothing to be drawn from. Counted
    # as the superseded files no drawn edge points at: in a -> b -> c with c forgotten that is b
    # alone, since b -> a is drawn, and with b forgotten it is a, which the chain's end does not show.
    drawn_into = {edge["target"] for edge in edges if edge["kind"] == "supersedes"}
    undrawn = sum(1 for node in nodes.values() if node["state"] == "superseded" and node["id"] not in drawn_into)
    if undrawn:
        notes.append(
            f"{undrawn} superseded file(s) have no drawn successor, usually a forgotten memo: "
            "forgetting a memo keeps retired what it replaced."
        )
    payload = _CorpusGraph({
        "nodes": sorted(nodes.values(), key=lambda n: n["id"]),
        "edges": edges,
        "counts": {
            "memos": len(nodes), "edges": len(edges), "issues": 0, "isolated": 0, "pending": 0,
            "current": counts["current"], "superseded": counts["superseded"], "expired": counts["expired"],
            "supersedes": kinds["supersedes"], "link": kinds["link"], "shares": kinds["shares"],
            "hubs": sum(1 for n in nodes.values() if n["hub"]),
        },
        "notes": notes,
        "origin": "database",
        "tenant": tenant,
        "generation": generation,
    })
    payload.time_sensitive = time_sensitive
    return payload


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


def assemble_detail(
    *,
    tenant: str,
    generation: str,
    key: str,
    source: str,
    canonical: str,
    chunks: Sequence[DetailChunk],
    total: int,
    first_indexed: date | str | None,
    last_indexed: date | str | None,
    graph: SupersessionGraph,
    successor: str | None,
    replaced: list[str],
    indexed: set[str],
    entities: Sequence[DetailEntity],
    relations: Sequence[DetailRelation],
    collided: bool,
    imports: list[tuple[str, str]],
    imported_by: list[tuple[str, str]],
    today: str | datetime,
) -> dict[str, Any]:
    """`source_detail`'s answer from its queries' values, pure, so the lite store's reader
    (`recall.dashboard.lite_db.source_detail`) answers in exactly this shape.

    `chunks` in order, at most `MAX_CHUNKS + 1` (`DetailChunk`, `DetailEntity`, `DetailRelation`).
    """
    first_meta = chunks[0][4] if isinstance(chunks[0][4], dict) else {}
    valid_from, valid_until = first_meta.get("valid_from"), first_meta.get("valid_until")
    declared_list = list(supersedes_targets(first_meta.get("supersedes")))
    return {
        "tenant": tenant,
        "generation": generation,
        "file": key,
        "source_uri": source,
        "project": first_meta.get("project"),
        "indexed_commit": first_meta.get("indexed_commit"),
        "type": first_meta.get("type"),
        "valid_from": valid_from,
        "valid_until": valid_until,
        "state": _state(key, graph, valid_from, valid_until, today),
        "superseded_by": successor,
        # A successor or a replaced file that is no longer indexed is a forgotten memo: forgetting
        # keeps retired what it replaced, and it has no page of its own.
        "superseded_by_forgotten": bool(successor) and successor not in indexed,
        "supersedes": replaced,
        "supersedes_forgotten": [name for name in replaced if name not in indexed],
        "declared_supersedes": declared_list,
        # The declared references that name several files, so they resolve to none
        # (`SupersessionGraph.ambiguous_claims`). Before #970 this field compared resolved paths with
        # the references as written and was always empty.
        "unresolved_claims": sorted(graph.ambiguous_claims.get(key, ())),
        "first_indexed": _day(first_indexed),
        "last_indexed": _day(last_indexed),
        "chunk_count": total,
        "chunks": [
            {
                "chunk_id": row[0], "ordinal": row[1], "text": row[3] or "",
                "headings": [h for h in ((row[4] or {}).get("heading_hierarchy") or []) if isinstance(h, str)],
            }
            for row in chunks[:MAX_CHUNKS]
        ],
        "entities": [{"name": n, "kind": k, "mentions": m} for n, k, m in entities],
        "relations": [
            {"relation": rel, "status": status, "subject": sn, "subject_kind": sk, "object": on, "object_kind": ok}
            for rel, status, sn, sk, on, ok in ([] if collided else relations)
        ],
        # Relations and imports name the bare path, which several roots can hold: for one copy of
        # such a path they cannot be attributed, so they are left out, as the graph leaves them out.
        "collided": collided,
        "imports": sorted(target for importer, target in imports if importer == canonical),
        "imported_by": [] if collided else sorted(importer for importer, target in imported_by if target == canonical),
    }
