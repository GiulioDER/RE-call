"""Moving a tenant's supersession standing with its route.

What a tenant's `supersedes:` declarations are worth belongs to the tenant: which are in effect,
which wait for a person, and what a removed memo keeps retired. It is stored per chunk table (row
metadata, `recall_pruned_supersession_holds`, and `SupersessionRecord`s scoped to a table), so a
route change that only names another table would serve that table's own answer. `ControlPlane`
calls `carry_supersession_state` in the transaction that moves the route.

The outgoing generation decides, because it is what was served and what a person approved from:

- a reference it has in effect or on hold has that standing in the incoming generation too, with
  the time it was approved. A reference it does not know keeps the incoming generation's standing,
  except that a hold in the incoming generation's archive of removed notes is dropped when all the
  outgoing one has of the note is a removal record. A prune with nothing on hold and an erase leave
  the same kind of record, so that hold may be one an erase meant to remove. A note erased in the
  outgoing generation alone and indexed there again is present, so the incoming archive keeps its hold;
- where the incoming generation has the note at a revision that does not declare the reference, its
  rows keep that standing apart (`SUPERSEDES_CARRIED_KEY`): it retires nothing and is not listed,
  and the next write of the note applies it. The next route change into that generation keeps the
  holds among it, and an approval only where the generation it leaves still has one;
- its record for a removed memo becomes the incoming generation's record. A record only the
  incoming generation has is voided: it retires a memo that was served as current;
- a memo it holds and the incoming generation left out counts as pruned, as a memo a promoted
  corpus generation left out does (`SupersessionRecord`).
"""
# The SQL identifiers here pass the registry's allowlist (`validate_table_name`); values are bound.
# ruff: noqa: S608
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence, Set
from typing import Any

from recall.frontmatter import SUPERSEDES, SUPERSEDES_CARRIED_KEY, SUPERSEDES_HELD_KEY, reference_path_key
from recall.sql_identifiers import validate_table_name
from recall.store_sparse import _lock_sparse_writes
from recall.supersession import (
    FORGOTTEN_RECORD,
    SupersessionRecord,
    chunk_supersedes_targets,
    supersession_rows_sql,
)
from recall.supersession_hold import (
    BUMP_REVISION_SQL,
    SupersessionStanding,
    _carried,
    carry_undeclared,
    held_targets,
    hold_unapproved,
    pruned_hold_rows,
    standing_of,
)
from recall.supersession_records import pending_records, pg_append_records, pg_archive_pruned_holds, pg_records

#: Who wrote a carried record, as the audit ledger's `actor` names it.
CARRY_ACTOR = "route_change"


def _declaring_rows(
    conn: Any, tenant: str, table: str, lock: str, sources: Iterable[str],
) -> list[tuple[str, str, dict[str, Any]]]:
    """`(id, source, metadata)` of every chunk that declares or carries a reference, and of every
    chunk of `sources`, locked to the end of the transaction, so an approval either commits before
    this read or waits for the route."""
    rows: list[tuple[str, str, dict[str, Any]]] = conn.execute(
        f"SELECT id, source, metadata FROM {table} WHERE tenant_id = %s "
        f"AND (metadata ? '{SUPERSEDES}' OR metadata ? '{SUPERSEDES_HELD_KEY}' "
        f"OR metadata ? '{SUPERSEDES_CARRIED_KEY}' OR source = ANY(%s)) ORDER BY id FOR {lock}",
        (tenant, sorted(sources)),
    ).fetchall()
    return rows


def _live(conn: Any, tenant: str, table: str, sources: Iterable[str]) -> set[str]:
    rows = conn.execute(
        f"SELECT DISTINCT source FROM {table} WHERE tenant_id = %s AND source = ANY(%s)",
        (tenant, sorted(set(sources))),
    ).fetchall()
    return {str(row[0]) for row in rows}


def _archived_holds(conn: Any, tenant: str, table: str) -> list[tuple[str, str, str, list[str]]]:
    rows: list[tuple[str, str, str, list[str]]] = conn.execute(
        "SELECT source, file, policy_digest, targets FROM recall_pruned_supersession_holds "
        "WHERE tenant_id = %s AND scope = %s",
        (tenant, table),
    ).fetchall()
    return rows


def _known(standing: SupersessionStanding) -> set[str]:
    return {reference_path_key(target) for target in (*standing.effective, *standing.held)}


def _merged(own: SupersessionStanding, served: SupersessionStanding) -> SupersessionStanding:
    """`served`, plus `own` for each reference `served` does not know."""
    known = _known(served)

    def unknown(targets: Sequence[str]) -> tuple[str, ...]:
        return tuple(target for target in targets if reference_path_key(target) not in known)

    return SupersessionStanding(
        effective=(*served.effective, *unknown(own.effective)),
        held=(*served.held, *unknown(own.held)),
        approved_at=(*served.approved_at, *(
            (target, when) for target, when in own.approved_at if reference_path_key(target) not in known
        )),
    )


def carry_supersession_state(conn: Any, tenant: str, outgoing: str, incoming: str) -> None:
    """Give `tenant`'s rows in the `incoming` table the standing they have in `outgoing`.

    Runs inside the caller's READ COMMITTED transaction, whose session is set to `tenant`. Does
    nothing when `outgoing` holds nothing of the tenant's: it has no answer to carry.
    """
    for table in sorted({validate_table_name(outgoing), validate_table_name(incoming)}):
        _lock_sparse_writes(conn, table, tenant, exclusive=True)
    served_records = {record.source: record for record in pg_records(conn, tenant, outgoing)}
    served_pruned = _archived_holds(conn, tenant, outgoing)
    has_rows = conn.execute(
        f"SELECT EXISTS (SELECT 1 FROM {outgoing} WHERE tenant_id = %s)", (tenant,)
    ).fetchone()[0]
    if not (has_rows or served_records or served_pruned):
        return

    served_rows = [
        (source, metadata) for _id, source, metadata in _declaring_rows(conn, tenant, outgoing, "SHARE", ())
    ]
    removed = {*served_records, *(row[0] for row in served_pruned)}
    gone = removed - _live(conn, tenant, outgoing, removed)
    standing = standing_of(
        served_rows,
        [record for source, record in served_records.items() if source in gone],
        [(source, targets) for source, _file, _digest, targets in served_pruned if source in gone],
    )
    changed = _carry_declarations(conn, tenant, incoming, standing)

    # A note removed once and live again may declare nothing now, so `served_rows` can lack it.
    present = {*(source for source, _metadata in served_rows), *(removed - gone)}
    dropped = present - _live(conn, tenant, incoming, present)
    recorded = _carry_records(conn, tenant, outgoing, incoming, served_records, sorted(dropped))

    pruned = [row for row in served_pruned if row[0] in gone]
    pruned += pruned_hold_rows((source, metadata) for source, metadata in served_rows if source in dropped)
    # An erase clears the note's archived holds, so one still in the outgoing table was not erased since.
    keeping = {*present, *(row[0] for row in served_pruned)}
    pruned = _with_unknown_holds(pruned, _archived_holds(conn, tenant, incoming), standing, keeping)
    pg_archive_pruned_holds(conn, tenant, incoming, pruned, replacing=sorted({*standing, *removed}))
    if changed or recorded:
        conn.execute(BUMP_REVISION_SQL, (tenant,))


def _with_unknown_holds(
    served: Iterable[tuple[str, str, str, list[str]]], own: Iterable[tuple[str, str, str, list[str]]],
    standing: Mapping[str, SupersessionStanding], keeping: Set[str],
) -> list[tuple[str, str, str, list[str]]]:
    """The archive rows `served`, plus each hold in `own` of a source in `keeping` whose reference
    `standing` does not know. A source with such a hold keeps all its `own` rows, as in
    `pruned_hold_rows`: each names a subject an erase must be authorized for."""
    merged = {(source, file, digest): set(targets) for source, file, digest, targets in served}
    unknown: dict[tuple[str, str, str], set[str]] = {}
    for source, file, digest, archived in own:
        if source in keeping:
            known = _known(standing.get(source, SupersessionStanding()))
            unknown[source, file, digest] = {
                target for target in archived if reference_path_key(target) not in known
            }
    holding = {subject[0] for subject, targets in unknown.items() if targets}
    for subject, targets in unknown.items():
        if subject[0] in holding:
            merged.setdefault(subject, set()).update(targets)
    return [(*subject, sorted(targets)) for subject, targets in merged.items()]


def _carry_declarations(
    conn: Any, tenant: str, incoming: str, standing: Mapping[str, SupersessionStanding],
) -> bool:
    """Apply `standing` to the notes indexed in `incoming`; whether any row changed."""
    from psycopg.types.json import Jsonb  # here, so a lite store never loads psycopg for this

    rows = _declaring_rows(conn, tenant, incoming, "UPDATE", standing)
    own = standing_of(
        ((source, {**metadata, SUPERSEDES_CARRIED_KEY: None}) for _id, source, metadata in rows),
        pruned_holds=[(source, held_targets(_carried(metadata))) for _id, source, metadata in rows],
    )
    declared: defaultdict[str, set[str]] = defaultdict(set)
    for _id, source, metadata in rows:
        declared[source].update(
            reference_path_key(target) for target in (*chunk_supersedes_targets(metadata), *held_targets(metadata))
        )
    changed: list[tuple[Jsonb, str, str]] = []
    for chunk_id, source, metadata in rows:
        if source not in standing and SUPERSEDES_CARRIED_KEY not in metadata:
            continue
        before = dict(metadata)
        merged = _merged(own[source], standing.get(source, SupersessionStanding()))
        hold_unapproved(metadata, merged, hold_new=False)
        carry_undeclared(metadata, merged, declared[source])
        if metadata != before:
            changed.append((Jsonb(metadata), tenant, chunk_id))
    if changed:
        with conn.cursor() as cursor:
            cursor.executemany(
                f"UPDATE {incoming} SET metadata = %s WHERE tenant_id = %s AND id = %s", changed,
            )
    return bool(changed)


def _carry_records(
    conn: Any, tenant: str, outgoing: str, incoming: str,
    served: Mapping[str, SupersessionRecord], dropped: Sequence[str],
) -> bool:
    """Make `incoming`'s latest record of each source the one `outgoing` has, or would leave by
    pruning a `dropped` source; whether any was appended."""
    dropped_rows = conn.execute(
        supersession_rows_sql(
            outgoing, source_column="source", scope="c.tenant_id = %s AND c.source = ANY(%s)", include_approval=True,
        ),
        (tenant, list(dropped)),
    ).fetchall()
    left = pending_records(
        dropped_rows, dropped, withdraw=False, standing=[served[source] for source in dropped if source in served],
    )
    wanted = {**served, **{record.source: record for record in left}}
    own = {record.source: record for record in pg_records(conn, tenant, incoming)}
    for source, record in own.items():
        wanted.setdefault(source, SupersessionRecord(FORGOTTEN_RECORD, record.file, source))
    missing = [
        record for source, record in wanted.items()
        if source not in own
        or (record.kind, record.payload(incoming)) != (own[source].kind, own[source].payload(incoming))
    ]
    pg_append_records(conn, tenant=tenant, scope=incoming, records=missing, actor=CARRY_ACTOR)
    return bool(missing)
