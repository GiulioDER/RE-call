"""One indexing process per corpus, enforced in the database rather than asked for in a doc.

⛔ **Why this is a lock and not a convention.** Embedding is the expensive half of indexing and it
is the half that allocates: bge-large at sequence 512 costs `batch x 16 heads x 512 x 512 x 4
bytes` for the attention scores alone, so one long chunk in a 256-item batch asks onnxruntime for
4.3 GB. Two indexers against one corpus therefore do not merely race on rows, they multiply the
peak allocation on whichever host is embedding, and the machine that hosts this project's corpus
also runs live services. The second cost is correctness: `Indexer.index_path` reads
`source_content_hashes()` once, decides what to skip, then prunes what is no longer on disk. Two
runs interleaved on that sequence both read the same "what is already here", and the one that
finishes second replaces rows the first had just written, having decided to skip them.

**Session-scoped, not `pg_advisory_xact_lock`.** An index run spans many transactions, so a
transaction lock is released at the first commit, before the interesting part starts. This holds
`pg_try_advisory_lock` on its OWN connection for the whole run, and closing that connection
releases it — so a killed indexer never leaves a lock behind, which is what makes it safe to have
no `--force` for stale locks. There is nothing to make stale.

The idiom is `GenerationManager.tenant_ingest_lock` (`recall/generations.py`), which serialises the
MCP upload path for the same reason. This is its sibling for the `index` path, keyed on
`(table, tenant)` rather than on the tenant alone, because two tables in one database are two
corpora.

⚠️ **What it does NOT cover, stated because a guard that overclaims is worse than none.** It
serialises indexing *into one corpus in one database*. It does not know about an embedding process
that writes nowhere — a benchmark sweep, a calibration run — and it cannot: those share the host's
memory, not the corpus, so they are the host's problem and belong to a host-level lock (on the
embedding host, `flock`). Two indexers against *different* tenants still run at once by design:
they are different corpora, and refusing that would serialise unrelated work.

**It refuses rather than waits, after a bounded poll.** A short wait absorbs the ordinary case of
two sessions closing seconds apart. Past that, an unbounded wait on an interactive command is
indistinguishable from a hang, and the refusal names the holder so the next question ("whose run is
it?") has an answer.
"""
from __future__ import annotations

import os
import socket
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext, suppress

import psycopg

from recall._env import truthy
from recall.db_constants import DEFAULT_TABLE, DEFAULT_TENANT
from recall.observability import get_logger
from recall.errors import RecallError

_log = get_logger(__name__)

#: Bare word that lets a run proceed while another holds the lock. Loud rather than silent: it
#: logs a warning naming itself, because an escape nobody can see is an escape nobody audits.
ENV_ALLOW_CONCURRENT = "RECALL_INDEX_ALLOW_CONCURRENT"

#: How long to poll before refusing. Chosen for the case this actually protects: two sessions
#: closing within seconds of each other, where the second waits and then proceeds. It is NOT
#: sized to outwait a real index run (those are minutes to hours), and it must not be — waiting
#: out a long run is what makes a command look hung.
DEFAULT_WAIT_SECONDS = 20.0

_POLL_SECONDS = 0.25


class ConcurrentIndex(RuntimeError, RecallError):
    """Another process holds this corpus's index lock. Carries the holder's identity in its message."""

    def __init__(self, message: str, *, holder: str = "") -> None:
        super().__init__(message)
        self.holder = holder


def lock_name(table: str, tenant: str) -> str:
    """The advisory-lock name for one corpus, given its canonical table identifier.

    `\\x1f` (unit separator) joins the parts rather than `:`, so a tenant that contains the
    separator cannot be made to collide with another table's key.
    """
    return f"index\x1f{table}\x1f{tenant}"


def _application_name(table: str, tenant: str, purpose: str = "index") -> str:
    """What a blocked run will read in `pg_stat_activity` when it asks who holds the lock.

    Postgres truncates `application_name` at 63 bytes, so the identifying part (host and pid)
    comes FIRST: a truncated name that still says which machine and which process is useful,
    while one truncated to "recall index chunks/very-long-tena…" is not. `purpose` follows them:
    what the lock is held for.

    The server does not store a non-ASCII name as sent: it rewrites every byte outside printable
    ASCII as a four character `\\xNN` escape and only then clips to 63 (measured on PostgreSQL
    18.6, where one 2-byte character becomes 8 characters). So the name is built in that stored
    form here and clipped in it, never mid-escape. What is sent is printable ASCII within 63
    characters, which the server keeps unchanged, so the host's 20 and the pid after it are
    what `pg_stat_activity` shows.
    """
    host = _clip(_server_form(socket.gethostname()), _HOST_BUDGET)
    name = f"{host} pid={os.getpid()} recall {purpose} {table}/{tenant}"
    return _clip(_server_form(name), _APPLICATION_NAME_BUDGET)


#: `NAMEDATALEN - 1`: the most of `application_name` that `pg_stat_activity` keeps.
_APPLICATION_NAME_BUDGET = 63
#: The share of that budget the host may spend, so the pid after it always fits.
_HOST_BUDGET = 20


def _server_form(text: str) -> list[str]:
    """`text` as the server stores it in `application_name`, one piece per UTF-8 byte.

    A printable ASCII byte stays itself and any other byte becomes `\\xNN`, which is what
    PostgreSQL's `pg_clean_ascii` does to `application_name`. Printable ASCII maps to itself, so
    applying this to its own joined output changes nothing.
    """
    return [chr(b) if 32 <= b <= 126 else f"\\x{b:02x}" for b in text.encode("utf-8", "replace")]


def _clip(pieces: list[str], budget: int) -> str:
    """Join whole pieces while they fit in `budget` characters, so no escape is cut in half."""
    out: list[str] = []
    used = 0
    for piece in pieces:
        used += len(piece)
        if used > budget:
            break
        out.append(piece)
    return "".join(out)


def _holder(conn: "psycopg.Connection", key: str) -> str:
    """Describe whoever holds `key`, or say plainly that it could not be identified.

    The join is on the lock's own classid/objid rather than on a `<<`-recombined bigint:
    `hashtextextended` returns a signed bigint, and the two halves land in unsigned `oid` columns,
    so recombining them gets the sign wrong for half of all keys. Masking each half instead is
    correct for both signs.
    """
    sql = """
        WITH k AS (SELECT hashtextextended(%s, 0) AS key)
        SELECT a.pid, a.application_name, a.client_addr::text, a.backend_start::text, a.state
        FROM pg_locks l
        JOIN pg_stat_activity a USING (pid), k
        WHERE l.locktype = 'advisory'
          AND l.granted
          -- pg_locks is cluster-wide; scope it to this database, exactly as the acquire is.
          AND l.database = (SELECT oid FROM pg_database WHERE datname = current_database())
          AND l.objsubid = 1
          AND l.classid = ((k.key >> 32) & 4294967295)::oid
          AND l.objid = (k.key & 4294967295)::oid
        LIMIT 1
    """
    try:
        row = conn.execute(sql, (key,)).fetchone()
    except Exception:  # noqa: BLE001 - diagnostics must never REPLACE the refusal  # BROAD-CATCH: fail-closed
        # Deliberately wider than `psycopg.Error`. This runs inside the branch that is about to
        # raise `ConcurrentIndex`, so anything raised here would take the place of the error the
        # caller needs, and the caller would be told the wrong thing about their own run.
        return "another connection (the holder could not be looked up)"
    if row is None:
        # Reachable and not an error: the holder released between the failed acquire and this
        # query, or `pg_stat_activity` hides it because it belongs to a different role.
        return "another connection (it did not appear in pg_stat_activity)"
    pid, app, addr, started, state = row
    where = f" from {addr}" if addr else ""
    return (
        f"pid {pid}{where}, connected {started}, state {state}, "
        f"application_name {app or '(unset)'!s}"
    )


@contextmanager
def single_writer(
    store: object,
    *,
    wait_seconds: float = DEFAULT_WAIT_SECONDS,
    env: Mapping[str, str] | None = None,
    purpose: str = "index",
) -> Iterator[bool]:
    """Hold this corpus's index lock for the duration of the block. Yields whether it was taken.

    Yields `False`, having locked nothing, in exactly two cases. One of them logs a warning; the
    other is silent, and its bullet says so:

    * **the store has no `_dsn` and no `_index_connection` factory**: any store shaped that way,
      not only a stubbed one used by a test. The lock runs on a connection, so with neither
      attribute there is no way to take it here. The shipped case is the lite store, which sets
      neither; a lite file IS shared between processes, and what serialises a write to it is its
      write lane, `recall.lite.writer_lock.lite_lane`, not this lock.
      `recall.backends.write_session` wraps that lane for the CLI and MCP write paths, and
      `recall.lite.refresh` takes it directly. This branch yields `False` and logs nothing: a
      caller that took that lane first is serialised, while anything that reaches here without
      it, the lite store included, is unguarded and this branch says nothing about it;
    * **the escape hatch is set** — `RECALL_INDEX_ALLOW_CONCURRENT` to 1, true, yes or on (any
      other value, `0` included, keeps the lock), which logs a warning.

    A failure to CONNECT is not one of those cases and is not swallowed: the caller is about to
    write to that same database, so a DSN this cannot reach is a problem the caller wants raised
    now rather than discovered halfway through an embedding run.
    """
    dsn = getattr(store, "_dsn", None)
    connect = getattr(store, "_index_connection", None)
    # `str(... or default)`: a store is duck-typed here on purpose (tests pass stubs, and the
    # generation store is a subclass), so neither attribute is guaranteed to be a string. A `None`
    # tenant reaching the key would build a lock name that reads plausibly and matches nothing.
    table = str(getattr(store, "_table", None) or DEFAULT_TABLE)
    tenant = str(getattr(store, "_tenant", None) or getattr(store, "tenant", None) or DEFAULT_TENANT)
    if not dsn and connect is None:
        yield False
        return
    source = os.environ if env is None else env
    if truthy(source.get(ENV_ALLOW_CONCURRENT)):
        _log.warning(
            "%s is set: indexing %s/%s WITHOUT the single-writer lock. Two runs against one "
            "corpus multiply the embedder's peak memory and can overwrite each other's rows.",
            ENV_ALLOW_CONCURRENT, table, tenant,
        )
        yield False
        return

    if connect is not None:
        conn = connect()
    else:
        assert dsn is not None  # the no-DSN/no-factory case returned above
        conn = psycopg.connect(dsn, autocommit=True, connect_timeout=10)
    try:
        conn.execute(
            "SELECT set_config('application_name', %s, false)",
            (_application_name(table, tenant, purpose),),
        )
        # Ask PostgreSQL to fold and truncate the unquoted identifier exactly as
        # the store's SQL does, including the server encoding's byte limit.
        canonical = conn.execute(
            "SELECT (parse_ident(%s))[1]::name::text", (table,)
        ).fetchone()
        if canonical is None or not canonical[0]:
            raise ValueError("could not resolve the indexing table identifier")
        key = lock_name(canonical[0], tenant)
        # Embedding can take longer than a server's idle-session timeout. This
        # setting is confined to the dedicated guard; unexpected loss still fails
        # closed because actual store operations use this same session below.
        conn.execute("SET idle_session_timeout = 0")
        deadline = time.monotonic() + wait_seconds
        while True:
            row = conn.execute(
                "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)
            ).fetchone()
            if row is not None and row[0]:
                break
            if time.monotonic() >= deadline:
                holder = _holder(conn, key)
                raise ConcurrentIndex(
                    f"another process holds the index lock of {table}/{tenant}: {holder}.\n"
                    "Index runs, approvals and route changes take this lock in turn, because two at "
                    "once can undo each other's writes; two index runs also multiply the embedder's "
                    "peak memory.\n"
                    "Wait for that process to finish and try again.\n"
                    f"Set {ENV_ALLOW_CONCURRENT}=1 only if the holder is another index run and the two runs "
                    "cannot touch the same files.",
                    holder=holder,
                )
            time.sleep(_POLL_SECONDS)
        try:
            bind = getattr(store, "_indexing_session", None)
            with bind(conn) if bind is not None else nullcontext():
                yield True
        finally:
            with suppress(Exception):
                conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))
    finally:
        with suppress(Exception):
            conn.close()
