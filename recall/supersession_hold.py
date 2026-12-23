"""The hold on `supersedes:` declarations that arrive through an agent's write tools.

A declaration written through `recall_ingest` or `recall_index` is stored under `supersedes_held`
instead of `supersedes`. Every reader of the index resolves `supersedes` alone, so a held
declaration retires nothing, and a person's approval moves it to `supersedes`, where it takes
effect (owner decision, 2026-12-23; the case is GiulioDER/RE-call issue 882).

The rule for each reference a source declares (`hold_unapproved`), in order:

- it is in effect for that source already: it stays in effect, whichever channel writes the source;
- it is held for that source already: it stays held, whichever channel writes the source, so a
  folder refresh or `recall index` cannot release it;
- the write is an agent's (`HOLDING_CHANNELS`), or the source lies under `uploads/<tenant>/`: held.
  The path decides as well as the channel, because a folder refresh can index an upload before
  the tool that staged it does, and because a generation build has no channel;
- otherwise it takes effect, as it did before the hold.

A file written straight into an indexed folder is therefore outside the hold: the refresh and
`recall index` cannot tell who wrote it.
"""
# The SQL identifiers here are fixed by the calling store, never a request value; values are bound.
# ruff: noqa: S608
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple
from uuid import uuid4

from recall.errors import RecallError
from recall.frontmatter import SUPERSEDES, SUPERSEDES_HELD_KEY, supersedes_targets
from recall.supersession import (
    FORGOTTEN_RECORD,
    SupersessionGraph,
    SupersessionRecord,
    chunk_supersedes_targets,
    reference_path_key,
)

#: The `Indexer(indexed_via=...)` channels an agent writes through.
HOLDING_CHANNELS = frozenset({"recall_ingest", "recall_index"})
#: The audit event an approval appends: who approved, and which references of which source.
APPROVED_EVENT = "supersession_approved"

_BUMP_REVISION_SQL = (
    "INSERT INTO recall_supersession_revisions (tenant_id, revision) VALUES (%s, 1) "
    "ON CONFLICT (tenant_id) DO UPDATE SET revision = recall_supersession_revisions.revision + 1"
)


class SupersessionStanding(NamedTuple):
    """What the store holds for one source: the references in effect, and those held."""

    effective: tuple[str, ...] = ()
    held: tuple[str, ...] = ()


@dataclass(frozen=True)
class HeldSupersession:
    """One source's held references. `revision` is the content hash they were read with, so an
    approval applies to the text the person was shown and to no later one."""

    source: str
    file: str
    targets: tuple[str, ...]
    revision: str | None = None


class SupersessionNotHeld(ValueError, RecallError):
    """An approval of declarations that are no longer held as they were shown."""

    def __init__(self, claim: HeldSupersession) -> None:
        super().__init__(
            f"{claim.file} no longer holds these supersedes declarations as you were shown them: "
            f"{', '.join(claim.targets)}. List the held declarations again"
        )


def held_targets(metadata: Mapping[str, object]) -> tuple[str, ...]:
    """The references a chunk's metadata declares that wait for a person."""
    return supersedes_targets(metadata.get(SUPERSEDES_HELD_KEY))


def _set_targets(metadata: dict[str, Any], key: str, targets: Sequence[str]) -> None:
    """Write `targets` in the shape the frontmatter parser stores: one as text, several as a list."""
    if targets:
        metadata[key] = targets[0] if len(targets) == 1 else list(targets)
    else:
        metadata.pop(key, None)


def hold_unapproved(metadata: dict[str, Any], standing: SupersessionStanding, *, hold_new: bool) -> None:
    """Split what `metadata` declares into its effective and held references, by the module's rule."""
    waiting = held_targets(metadata)
    declared = {
        reference_path_key(target): target for target in (*chunk_supersedes_targets(metadata), *waiting)
    }
    effective = {reference_path_key(target) for target in standing.effective}
    already_held = {reference_path_key(target) for target in standing.held}
    held = {
        key: target for key, target in declared.items()
        if key not in effective and (hold_new or key in already_held)
    }
    if not held and not waiting:
        return
    _set_targets(metadata, SUPERSEDES, [target for key, target in declared.items() if key not in held])
    _set_targets(metadata, SUPERSEDES_HELD_KEY, list(held.values()))


def standing_of(
    rows: Iterable[tuple[str, Mapping[str, Any]]], records: Iterable[SupersessionRecord] = ()
) -> dict[str, SupersessionStanding]:
    """`{source: SupersessionStanding}` from ``(source, metadata)`` rows and the records of sources
    with no row. What a forgotten or pruned memo retired is still retired, so its references are
    in effect when the memo comes back; a withdrawn memo's are not."""
    found: dict[str, SupersessionStanding] = {}
    for source, metadata in rows:
        prior = found.get(source, SupersessionStanding())
        found[source] = SupersessionStanding(
            (*prior.effective, *chunk_supersedes_targets(metadata)), (*prior.held, *held_targets(metadata))
        )
    for record in records:
        if record.kind == FORGOTTEN_RECORD:
            found.setdefault(record.source, SupersessionStanding(tuple(claim[0] for claim in record.claims)))
    return found


def held_claims(rows: Iterable[tuple[str, Mapping[str, Any]]]) -> list[HeldSupersession]:
    """The held declarations of ``(source, metadata)`` rows, one per source and revision."""
    found: dict[tuple[str, object], HeldSupersession] = {}
    for source, metadata in rows:
        targets = held_targets(metadata)
        if targets:
            revision, file = metadata.get("content_hash"), metadata.get("file")
            found.setdefault((source, revision), HeldSupersession(
                source, file if isinstance(file, str) else source, targets,
                revision if isinstance(revision, str) else None,
            ))
    return sorted(found.values(), key=lambda claim: (claim.file, claim.source))


def held_note(claims: Sequence[HeldSupersession]) -> str:
    """What a write receipt says about the declarations a person has not approved."""
    return (
        f" {len(claims)} source(s) declare supersedes and wait for a person's approval, so they replace "
        "nothing yet: ask the user, through recall_approve_supersession or `recall supersession list`."
    ) if claims else ""


def claims_named(claims: Iterable[HeldSupersession], name: str) -> list[HeldSupersession]:
    """The claims of the source `name` spells: its source, its file, or its file without `.md`."""
    return [claim for claim in claims if name in (claim.source, claim.file, claim.file.removesuffix(".md"))]


def approve_in(metadata: dict[str, Any], claim: HeldSupersession) -> bool:
    """Move `claim`'s references to `supersedes` in this chunk; False when it holds other text."""
    if metadata.get("content_hash") != claim.revision or held_targets(metadata) != claim.targets:
        return False
    in_effect = (*chunk_supersedes_targets(metadata), *claim.targets)
    hold_unapproved(metadata, SupersessionStanding(effective=in_effect), hold_new=False)
    return True


def approval_payload(claim: HeldSupersession, approved_by: str, scope: str) -> dict[str, Any]:
    return {
        "scope": scope, "file": claim.file, "targets": list(claim.targets), "revision": claim.revision,
        "approved_by": approved_by,
    }


def with_held_claims(graph: SupersessionGraph, rows: Iterable[Sequence[object]]) -> SupersessionGraph:
    """`graph` with `held`, from ``(file, source, held references)`` rows, each reference matched
    by the graph's own rule. One that names several memos is filed under each of them."""
    if graph.references is None:
        return graph
    held: dict[str, set[str]] = {}
    for file, source, value in rows:
        if not isinstance(file, str):
            continue
        claimant = graph.key(file, source if isinstance(source, str) else None)
        for target in supersedes_targets(value):
            for older in graph.references.match(target, claimant)[1]:
                held.setdefault(older, set()).add(claimant)
    return replace(graph, held={older: tuple(sorted(claimants)) for older, claimants in held.items()})


def pg_with_held_claims(
    conn: Any, graph: SupersessionGraph, table: str, *, source_column: str, scope: str, params: Sequence[object]
) -> SupersessionGraph:
    """`with_held_claims` over the rows of `table` that `scope` selects."""
    return with_held_claims(graph, conn.execute(
        f"SELECT DISTINCT metadata->>'file', {source_column}, metadata->'{SUPERSEDES_HELD_KEY}' "
        f"FROM {table} WHERE {scope} AND metadata ? '{SUPERSEDES_HELD_KEY}'", tuple(params),
    ).fetchall())


def pg_approve(
    conn: Any, claim: HeldSupersession, *, tenant: str, table: str, id_columns: Sequence[str],
    source_column: str, approved_by: str,
) -> list[tuple[Any, ...]]:
    """Approve `claim` in every row of `table` that holds it, inside the caller's transaction.

    Returns the `id_columns` of the rows changed. The record revision moves with it: that is what
    a running server's cached supersession graph is checked against (`PG_RECORD_REVISION_SQL`),
    and an update of metadata alone moves nothing else.
    """
    from psycopg.types.json import Jsonb  # here, so a lite store never loads psycopg for this

    changed: list[tuple[Any, ...]] = []
    for *ids, metadata in conn.execute(
        f"SELECT {', '.join(id_columns)}, metadata FROM {table} WHERE tenant_id = %s "
        f"AND {source_column} = %s AND metadata ? '{SUPERSEDES_HELD_KEY}' FOR UPDATE",
        (tenant, claim.source),
    ).fetchall():
        if approve_in(metadata, claim):
            conn.execute(
                f"UPDATE {table} SET metadata = %s WHERE tenant_id = %s"
                + "".join(f" AND {column} = %s" for column in id_columns),
                (Jsonb(metadata), tenant, *ids),
            )
            changed.append(tuple(ids))
    if not changed:
        raise SupersessionNotHeld(claim)
    conn.execute(
        "INSERT INTO recall_audit_events "
        "(tenant_id, event_id, event_type, actor, generation_id, source_uri, payload) "
        "VALUES (%s, %s, %s, %s, NULL, %s, %s)",
        (tenant, f"evt_{uuid4().hex}", APPROVED_EVENT, approved_by, claim.source,
         Jsonb(approval_payload(claim, approved_by, table))),
    )
    conn.execute(_BUMP_REVISION_SQL, (tenant,))
    return changed
