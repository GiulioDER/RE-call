"""PostgreSQL corpus inventory for doctor, using its scoped connection."""

from __future__ import annotations

from typing import Any, Iterator

from psycopg import Error, sql

from recall.doctor_result import Check, repair_command
from recall.schema import MANAGED_RELATIONS, _table_identifier

#: Bound on any single statement this command issues, milliseconds.
#:
#: ⚠️ Applied to the SESSION rather than per statement, and that ordering was the defect. The
#: sibling-table scan was bounded and `_count_for_tenant` — the query that runs on every HEALTHY
#: install — was not, so the bounded query was the fallback and the unbounded one was the default.
#: A `count(*)` over a multi-million-row corpus is a scan, and the audience for this command is
#: someone already stuck.
STATEMENT_TIMEOUT_MS = 5000


def _rls_can_see_every_tenant(conn: Any) -> bool:
    """Can this role read past row-level security, i.e. is a cross-tenant scan meaningful at all?

    A role without `BYPASSRLS` sees only the tenant its GUC names, so "which OTHER corpora hold
    rows" is a question it cannot answer. Reporting an empty list there would repeat the original
    defect one level up: a confident negative standing in for an unanswerable question.
    """
    row = conn.execute(
        "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user"
    ).fetchone()
    return bool(row and row[0])


def _chunk_tables(conn: Any) -> dict[str, set[str]]:
    """Every table in the search path that is SHAPED like a chunk corpus, with its columns.

    Three defects collapse into this one query, and each was measured rather than reasoned:

    **Shape, not just `tenant_id` (F03).** Counting on a `tenant_id` column alone was wrong by a
    factor of four: a migrated database carries FOURTEEN tenant-scoped tables and only three are
    corpora. With one row in `recall_tenant_state`, which every real install has, an EMPTY database
    reported ``These do hold rows: recall_tenant_state/default (1)`` and advised pointing `--table`
    at a bookkeeping table, suppressing the one correct instruction (`recall index <folder>`).

    **No `::regclass` cast (F17).** The old probe cast a raw `pg_tables.tablename` to `regclass`,
    outside its `try`. That cast reparses the string as an identifier and downcases it, so a table
    stored as ``MyTable`` raises `UndefinedTable` and a hyphenated one is a parse error — aborting
    the whole report with a traceback, in the command whose premise is that it works when nothing
    else does. Joining the catalog by oid needs no cast.

    **The whole search path, not `current_schema()` (F19).** `PgVectorStore` interpolates a bare
    table name, which PostgreSQL resolves across every entry of `search_path`. Looking only at the
    first schema meant the doctor could report ``table 'chunks' does not exist`` about a table the
    server opens successfully, and then advise `schema apply`, which would create a SECOND empty
    `chunks` shadowing the real corpus.

    One round trip for the whole schema, rather than one per table (F30).
    """
    rows = conn.execute(
        "SELECT c.relname, a.attname FROM pg_class c "
        "JOIN pg_namespace n ON n.oid = c.relnamespace "
        "JOIN pg_attribute a ON a.attrelid = c.oid "
        "WHERE c.relkind = 'r' AND n.nspname = ANY(current_schemas(false)) "
        "AND pg_table_is_visible(c.oid) AND NOT a.attisdropped AND a.attnum > 0"
    ).fetchall()
    columns: dict[str, set[str]] = {}
    for name, attname in rows:
        columns.setdefault(name, set()).add(attname)
    return columns


#: The columns a table must have before this command will call it a corpus and count it.
#: `tenant_id` alone admitted eleven bookkeeping tables; see `_chunk_tables`.
CHUNK_SHAPE = frozenset({"tenant_id", "embedding", "source"})


def _count_for_tenant(conn: Any, table: str, tenant: str) -> int | None:
    """`SELECT count(*)` for one corpus, or `None` when the database would not answer.

    `None` rather than `0`, because "could not count" and "counted zero" are the two things this
    entire command exists to keep apart. Returning 0 for a statement timeout would reproduce the
    original defect exactly: a confident empty answer standing in for an unanswerable question.

    The table name is composed with `psycopg.sql.Identifier`, which quotes and escapes it at
    composition time. `run_checks` has already refused anything that is not an identifier, so this
    is the second of two gates rather than the only one.
    """
    query = sql.SQL("SELECT count(*) FROM {} WHERE tenant_id = %s").format(sql.Identifier(table))
    try:
        row = conn.execute(query, (tenant,)).fetchone()
    except Exception:  # BROAD-CATCH: fail-open
        return None
    return int(row[0]) if row else 0


def _scan_caveats(conn: Any, unreadable: list[str]) -> Iterator[Check]:
    """Everything the cross-corpus scan could NOT establish, reported where it cannot be misread.

    ⚠️ Emitted at EVERY branch that reports on other corpora, including the two early returns. Those
    branches printed an unqualified "Nothing holds rows." to a role that had not been able to read
    anything, which is the same confident-negative failure one level along.

    Two distinct facts, kept distinct:

    * a role without `BYPASSRLS` sees only its own tenant, so "no other corpus holds rows" is a
      question it cannot answer at all;
    * a table the scan could not read (no SELECT for this role, or too large to count inside the
      session bound) is not a table that is empty.
    """
    if not _rls_can_see_every_tenant(conn):
        yield Check(
            "rls visibility",
            "warn",
            "this role cannot read past row-level security, so a cross-corpus scan can only see "
            "the tenant it is configured for. An empty result there means 'not visible to this "
            "role', not 'not there'",
            "select a known tenant with --tenant, or use an authorized superuser or BYPASSRLS role to scan every tenant",
        )
    if unreadable:
        yield Check(
            "corpus scan",
            "warn",
            f"could not read {len(unreadable)} candidate corpus/corpora: "
            f"{', '.join(sorted(unreadable))}. Either this role has no SELECT on them, or they are "
            "too large to count inside the statement bound. NOT counted is not the same as empty",
            "use an authorized role with SELECT on those tables, or count them directly with psql",
        )


def _embedding_width(conn: Any, table: str) -> int | None:
    """The declared `vector(N)` width of a table's embedding column, or None.

    Match the same bare identifier as the serving store. Catalog lookup returns no width
    for an absent relation, including when only a quoted mixed-case spelling exists.

    `atttypmod` carries the dimension directly for pgvector — verified against pgvector/pgvector:pg18
    (`vector(1024)` reports 1024). The `+ VARHDRSZ` convention that would make this `N + 4` is
    varchar and bpchar only, and an un-dimensioned `vector` reports -1, which the guard rejects.
    """
    store_table = _table_identifier(table)
    row = conn.execute(
        "SELECT CASE WHEN t.typname = 'vector' AND e.oid IS NOT NULL THEN a.atttypmod END "
        "FROM pg_class c "
        "JOIN pg_namespace n ON n.oid = c.relnamespace "
        "JOIN pg_attribute a ON a.attrelid = c.oid "
        "JOIN pg_type t ON t.oid = a.atttypid "
        "LEFT JOIN pg_extension e ON e.extnamespace = t.typnamespace AND e.extname = 'vector' "
        "WHERE c.relname = %s AND n.nspname = ANY(current_schemas(false)) "
        "AND pg_table_is_visible(c.oid) AND a.attname = 'embedding' AND NOT a.attisdropped",
        (store_table,),
    ).fetchone()
    return row[0] if row and row[0] and row[0] > 0 else None


def _active_generation(conn: Any, tenant: str) -> tuple[str, int | None] | None:
    """Return the serving generation and its chunk count, leaving an unreadable count unknown."""
    if conn.execute("SELECT to_regclass('recall_tenant_state')").fetchone()[0] is None:
        return None
    row = conn.execute(
        "SELECT s.active_generation_id FROM recall_tenant_state s "
        "JOIN recall_generations g ON g.tenant_id = s.tenant_id "
        "AND g.generation_id = s.active_generation_id "
        "WHERE s.tenant_id = %s AND g.state = 'active'",
        (tenant,),
    ).fetchone()
    if not row:
        return None
    generation_id = str(row[0])
    try:
        (count,) = conn.execute(
            "SELECT count(*) FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s",
            (tenant, generation_id),
        ).fetchone()
    except Error:
        return generation_id, None
    return generation_id, int(count)


def _generation_corpus_check(conn: Any, tenant: str) -> tuple[Check, str | None]:
    try:
        generation = _active_generation(conn, tenant)
    except Error:
        return Check(
            "corpus", "warn", f"could not establish the active generation for {tenant!r}",
            "check database access and run recall generation list for this tenant",
        ), None
    if generation is None:
        return Check(
            "corpus", "fail", f"tenant {tenant!r} has no active generation",
            "build and promote a generation for this tenant with recall generation",
        ), None
    generation_id, count = generation
    label = f"active generation {generation_id!r} of {tenant!r}"
    if count is None:
        return Check(
            "corpus", "warn", f"could not count chunks in {label}",
            "check database access or re-run against a quieter database",
        ), generation_id
    if count == 0:
        return Check(
            "corpus", "fail", f"{label} holds no chunks",
            "build and promote a populated generation for this tenant",
        ), generation_id
    return Check("corpus", "ok", f"{count} chunk(s) in {label}"), generation_id


def managed_table_repair(table: str) -> str:
    """The repair for a managed name: no migration or other version makes it a chunk table."""
    return f"point --table at a chunk table; {table!r} is one RE-call manages itself"


def _schema_repair(table: str, otherwise: str) -> str:
    if table in MANAGED_RELATIONS:
        return managed_table_repair(table)
    return f"recall --table {table} --migration-dsn <owner dsn> schema apply   ({otherwise})"


def _corpus_checks(conn: Any, *, table: str, tenant: str) -> Iterator[Check]:
    """⚠️ The headline check, and the one the other tools cannot substitute for.

    `recall search` answers "what did you find". This answers "where were you looking", which is
    the question nobody thinks to ask, because a search against the wrong table succeeds. When the
    configured corpus is empty and some OTHER corpus in the same database is not, the detail names
    the populated one with its exact table and tenant, so the repair is a copy rather than a hunt.
    """
    columns = _chunk_tables(conn)
    table = _table_identifier(table)

    if table not in columns:
        yield Check(
            "schema",
            "fail",
            f"table {table!r} does not exist anywhere on this connection's search_path",
            _schema_repair(table, "or point --table at a table that does exist"),
        )
        populated, unreadable = _populated_corpora(conn, columns)
        yield from _scan_caveats(conn, unreadable)
        yield Check(
            "corpus",
            "skip",
            "skipped: there is no such table. "
            + (
                f"What does hold rows: {populated}"
                if populated
                else "No corpus this role can read holds rows."
            ),
        )
        return

    present_columns = columns[table]
    missing = CHUNK_SHAPE - present_columns
    if missing:
        # F20: the old code assumed `tenant_id` existed and let psycopg's UndefinedColumn escape
        # as a traceback. Naming a table that is not a recall table is EXACTLY the input this
        # command advertises catching, so it has to be a Check rather than a crash.
        yield Check(
            "schema",
            "fail",
            f"table {table!r} exists but is not a recall corpus: missing {sorted(missing)}",
            _schema_repair(table, "or point --table at a real corpus"),
        )
        populated, unreadable = _populated_corpora(conn, columns)
        yield from _scan_caveats(conn, unreadable)
        yield Check(
            "corpus",
            "skip",
            "skipped: that table is not a corpus. "
            + (
                f"What does hold rows: {populated}"
                if populated
                else "No corpus this role can read holds rows."
            ),
        )
        return

    dim = _embedding_width(conn, table)
    if dim is None:
        yield Check(
            "schema", "fail",
            f"table {table!r} has no dimensioned pgvector embedding column",
            "choose a migrated recall corpus or check the embedding column definition",
        )
        yield Check("corpus", "skip", "skipped: the embedding column is incompatible")
        return
    yield Check("schema", "ok", f"table {table!r} exists at vector({dim})")

    held = _count_for_tenant(conn, table, tenant)
    if held is None:
        yield Check(
            "corpus",
            "warn",
            f"{table!r}/{tenant!r} could not be counted within "
            f"{STATEMENT_TIMEOUT_MS / 1000:.0f}s. That is not the same as empty, and this command "
            "will not guess which",
            "re-run against a quieter database, or count it directly with psql",
        )
        return
    if held:
        yield Check("corpus", "ok", f"{held} chunk(s) in {table!r}/{tenant!r}")
        return
    populated, unreadable = _populated_corpora(conn, columns)
    yield from _scan_caveats(conn, unreadable)
    yield Check(
        "corpus",
        "fail",
        f"{table!r}/{tenant!r} holds NO chunks, so every search returns nothing and says "
        "nothing about why. "
        + (
            f"These do hold rows: {populated}"
            if populated
            else "No corpus this role can read holds rows."
        ),
        repair_command("index <folder>", before=(("--table", table), ("--tenant", tenant)))
        if not populated
        # ⚠️ The two audiences take DIFFERENT knobs, and conflating them made this line inert (F02).
        # `RECALL_TABLE` is read by the MCP server and by nothing in this CLI, so a reader who
        # exported it and re-ran got byte-identical output. Naming a variable the command ignores
        # is worse than naming none.
        else "re-run this command with --table/--tenant, or set RECALL_TABLE/RECALL_TENANT in the "
        "MCP server's env block and restart the client",
    )


def _populated_corpora(conn: Any, columns: dict[str, set[str]]) -> tuple[str, list[str]]:
    """Every corpus in this database that actually holds chunks, as one printable string.

    Deliberately scans every candidate rather than only the configured one: the entire point is to
    be able to say "not there, but here", and a check that could only inspect where it was already
    looking could never say that. Candidates come from the catalog and are composed as identifiers,
    so the scan cannot be steered by anything a caller passes.
    """
    found: list[str] = []
    slow: list[str] = []
    for candidate in sorted(name for name, cols in columns.items() if CHUNK_SHAPE <= cols):
        query = sql.SQL("SELECT tenant_id, count(*) FROM {} GROUP BY tenant_id ORDER BY 2 DESC")
        try:
            rows = conn.execute(query.format(sql.Identifier(candidate))).fetchall()
        except Exception:  # BROAD-CATCH: fail-open
            # A corpus too large to count inside the session bound, or one this role may not read.
            # Named rather than dropped: silently omitting a table from "these do hold rows" is how
            # this check would come to give the confidently wrong answer it exists to prevent.
            slow.append(candidate)
            continue
        found.extend(f"{candidate}/{name} ({count})" for name, count in rows if count)
    # ⛔ **Returned SEPARATELY, and the type is the point.** Twice now a "could not read this" note
    # was appended to `found`, which every caller tests for truth — so a role that could read
    # nothing was told `These do hold rows: [not counted: chunks, ...]` about tables nobody had
    # read, and lost the one instruction it needed (`recall index <folder>`). The first repair moved
    # the RLS caveat out and left this appender; the defect came straight back through it.
    #
    # Patching producers one at a time was the wrong move. A pair cannot be mixed up: there is no
    # longer any string that means both "here is what I found" and "here is what I could not
    # check", so a future caller cannot reintroduce the confusion by accident.
    return ", ".join(found), slow
