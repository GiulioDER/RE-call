"""The hold on `supersedes:` declarations that arrive through an agent's write tools.

A declaration written through `recall_ingest` or `recall_index` is stored under `supersedes_held`
instead of `supersedes`. Every reader of the index resolves `supersedes` alone, so a held
declaration retires nothing, and a person's approval moves it to `supersedes`, where it takes
effect (owner decision, 2026-12-23; the case is GiulioDER/RE-call issue 882).

The rule for each reference a source declares (`hold_unapproved`), in order:

- it is in effect for that source already: it stays in effect, whichever channel writes the source.
  A PostgreSQL v1 generation build is narrower for an upload: only the same content revision keeps
  it, by its approval or because it was indexed before the hold
  (`GenerationValidationMixin._hold_staged_supersession`);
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

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, NamedTuple
from uuid import uuid4

from recall.errors import RecallError
from recall.frontmatter import SUPERSEDES, SUPERSEDES_CARRIED_KEY, SUPERSEDES_HELD_KEY, supersedes_targets
from recall.security_policy import stored_subject
from recall.supersession import (
    FORGOTTEN_RECORD,
    SupersessionGraph,
    SupersessionRecord,
    chunk_supersedes_targets,
    reference_path_key,
)
from recall.supersession_model import SUPERSEDES_APPROVED_AT_KEY, supersession_approval_time

#: The `Indexer(indexed_via=...)` channels an agent writes through.
HOLDING_CHANNELS = frozenset({"recall_ingest", "recall_index"})
#: The audit event an approval appends: who approved, and which references of which source.
APPROVED_EVENT = "supersession_approved"

BUMP_REVISION_SQL = (
    "INSERT INTO recall_supersession_revisions (tenant_id, revision) VALUES (%s, 1) "
    "ON CONFLICT (tenant_id) DO UPDATE SET revision = recall_supersession_revisions.revision + 1"
)


class SupersessionStanding(NamedTuple):
    """What the store holds for one source: the references in effect, and those held."""

    effective: tuple[str, ...] = ()
    held: tuple[str, ...] = ()
    approved_at: tuple[tuple[str, datetime], ...] = ()


@dataclass(frozen=True)
class HeldSupersession:
    """One source's held references. `revision` is the content hash they were read with, so an
    approval applies to the text the person was shown and to no later one. `subjects` are what a
    source policy authorizes its rows by (`recall.security_policy.stored_subject`)."""

    source: str
    file: str
    targets: tuple[str, ...]
    revision: str | None = None
    subjects: frozenset[tuple[str, str | None]] = field(default=frozenset(), compare=False)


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


def _carried(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    """The standing a route change left in this chunk for references it does not declare."""
    carried = metadata.get(SUPERSEDES_CARRIED_KEY)
    return carried if isinstance(carried, Mapping) else {}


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
    active = {key: target for key, target in declared.items() if key not in held}
    if held or waiting:
        _set_targets(metadata, SUPERSEDES, list(active.values()))
        _set_targets(metadata, SUPERSEDES_HELD_KEY, list(held.values()))
    stamps = {reference_path_key(target): when for target, when in standing.approved_at}
    approved = {
        target: stamps[key].astimezone(UTC).isoformat(timespec="microseconds")
        for key, target in active.items() if key in stamps
    }
    if approved:
        metadata[SUPERSEDES_APPROVED_AT_KEY] = approved
    else:
        metadata.pop(SUPERSEDES_APPROVED_AT_KEY, None)


def carry_undeclared(metadata: dict[str, Any], standing: SupersessionStanding, declared: Set[str]) -> None:
    """Keep in `metadata` the part of `standing` whose reference path keys are not in `declared`."""
    carried: dict[str, Any] = {}
    _set_targets(carried, SUPERSEDES, [
        target for target in (*standing.effective, *standing.held) if reference_path_key(target) not in declared
    ])
    if not carried:
        metadata.pop(SUPERSEDES_CARRIED_KEY, None)
        return
    hold_unapproved(carried, standing, hold_new=False)
    metadata[SUPERSEDES_CARRIED_KEY] = carried


def standing_of(
    rows: Iterable[tuple[str, Mapping[str, Any]]], records: Iterable[SupersessionRecord] = (),
    pruned_holds: Iterable[tuple[str, Sequence[str]]] = (),
) -> dict[str, SupersessionStanding]:
    """Combine live metadata, effective removal records, and pending targets of absent sources."""
    found: defaultdict[str, tuple[dict[str, datetime | None], dict[str, None]]] = defaultdict(lambda: ({}, {}))
    for source, metadata in rows:
        effective, held = found[source]
        for claims in (metadata, _carried(metadata)):
            for target in chunk_supersedes_targets(claims):
                when = supersession_approval_time(claims, target)
                prior = effective.get(target, when)
                effective[target] = min(prior, when) if prior is not None and when is not None else None
            for target in held_targets(claims):
                held[target] = None
    for record in records:
        if record.kind == FORGOTTEN_RECORD:
            stamps = dict(record.approved_at)
            found.setdefault(record.source, ({claim[0]: stamps.get(claim[0]) for claim in record.claims}, {}))
    for source, targets in pruned_holds:
        _, held = found[source]
        for target in targets:
            held[target] = None
    return {
        source: SupersessionStanding(tuple(effective), tuple(held), tuple(
            (target, when) for target, when in effective.items() if when is not None
        ))
        for source, (effective, held) in found.items()
    }


def pruned_hold_rows(
    rows: Iterable[tuple[str, Mapping[str, Any]]],
) -> list[tuple[str, str, str, list[str]]]:
    """Keep the held targets and authorization subjects of each removed source with a hold."""
    subjects: dict[str, dict[tuple[str, str], set[str]]] = {}
    for source, metadata in rows:
        file, digest = metadata.get("file"), metadata.get("security_policy_digest")
        name = file if isinstance(file, str) and file else source
        policy = digest if isinstance(digest, str) else ""
        subjects.setdefault(source, {}).setdefault((name, policy), set()).update(
            held_targets(metadata), held_targets(_carried(metadata)),
        )
    return [
        (source, file, digest, sorted(targets))
        for source, source_subjects in subjects.items()
        if any(source_subjects.values())
        for (file, digest), targets in source_subjects.items()
    ]


def held_claims(rows: Iterable[tuple[str, Mapping[str, Any]]]) -> list[HeldSupersession]:
    """The held declarations of ``(source, metadata)`` rows, one per source and revision."""
    found: dict[tuple[str, object], HeldSupersession] = {}
    for source, metadata in rows:
        targets = held_targets(metadata)
        if targets:
            revision, file = metadata.get("content_hash"), metadata.get("file")
            claim = found.setdefault((source, revision), HeldSupersession(
                source, file if isinstance(file, str) else source, targets,
                revision if isinstance(revision, str) else None,
            ))
            found[source, revision] = replace(claim, subjects=claim.subjects | {stored_subject(source, metadata)})
    return sorted(found.values(), key=lambda claim: (claim.file, claim.source))


def held_note(claims: Sequence[HeldSupersession]) -> str:
    """What a write receipt says about the declarations a person has not approved."""
    return (
        f" {len({claim.source for claim in claims})} source(s) declare supersedes and wait "
        "for a person's approval, so they replace nothing yet: ask the user, through "
        "recall_approve_supersession or `recall supersession list`."
    ) if claims else ""


def claims_named(claims: Iterable[HeldSupersession], name: str) -> list[HeldSupersession]:
    """The claims of the source `name` spells: its source, its file, or its file without `.md`."""
    return [claim for claim in claims if name in (claim.source, claim.file, claim.file.removesuffix(".md"))]


def approve_in(
    metadata: dict[str, Any], claim: HeldSupersession, approved_at: datetime, *, allow_partial: bool = False,
) -> bool:
    """Move reviewed references into effect for the same revision, optionally on a partial match."""
    waiting = held_targets(metadata)
    if metadata.get("content_hash") != claim.revision or (not allow_partial and waiting != claim.targets):
        return False
    targets = tuple(target for target in claim.targets if target in waiting)
    if not targets:
        return False
    standing = standing_of([(claim.source, metadata)])[claim.source]
    effective = {reference_path_key(target) for target in standing.effective}
    new_stamps = tuple((target, approved_at) for target in targets if reference_path_key(target) not in effective)
    hold_unapproved(metadata, SupersessionStanding(
        effective=(*standing.effective, *targets), held=standing.held,
        approved_at=(*standing.approved_at, *new_stamps),
    ), hold_new=False)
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


def pg_approve(
    conn: Any, claim: HeldSupersession, *, tenant: str, table: str, id_columns: Sequence[str],
    source_column: str, approved_by: str, generation_ids: Sequence[str] | None = None,
    approved_at: datetime | None = None, allow_partial: bool = False,
) -> list[tuple[Any, ...]]:
    """Approve `claim` in matching rows of `table`, inside the caller's transaction.

    A generation caller passes only the generation IDs it locked for this update. It can apply
    a reviewed staged claim to matching targets of a broader hold after checking the exact claim.

    Returns the `id_columns` of the rows changed. The record revision moves with it: that is what
    a running server's cached supersession graph is checked against (`PG_RECORD_REVISION_SQL`),
    and an update of metadata alone moves nothing else.
    """
    from psycopg.types.json import Jsonb  # here, so a lite store never loads psycopg for this

    scope = ""
    params: tuple[object, ...] = (tenant, claim.source)
    if generation_ids is not None:
        scope = " AND generation_id = ANY(%s)"
        params += (list(generation_ids),)
    rows = conn.execute(
        f"SELECT {', '.join(id_columns)}, metadata FROM {table} WHERE tenant_id = %s "
        f"AND {source_column} = %s AND metadata ? '{SUPERSEDES_HELD_KEY}'"
        f"{scope} ORDER BY {', '.join(id_columns)} FOR UPDATE",
        params,
    ).fetchall()
    if approved_at is None:
        approved_at = conn.execute("SELECT clock_timestamp()").fetchone()[0]
    changed: list[tuple[Any, ...]] = []
    for *ids, metadata in rows:
        if approve_in(metadata, claim, approved_at, allow_partial=allow_partial):
            conn.execute(
                f"UPDATE {table} SET metadata = %s WHERE tenant_id = %s"
                + "".join(f" AND {column} = %s" for column in id_columns),
                (Jsonb(metadata), tenant, *ids),
            )
            changed.append(tuple(ids))
    if not changed:
        raise SupersessionNotHeld(claim)
    revision = conn.execute(BUMP_REVISION_SQL + " RETURNING revision", (tenant,)).fetchone()
    assert revision is not None
    payload = approval_payload(claim, approved_by, table)
    payload["record_revision"] = int(revision[0])
    conn.execute(
        "INSERT INTO recall_audit_events "
        "(tenant_id, event_id, event_type, actor, generation_id, source_uri, payload, created_at) "
        "VALUES (%s, %s, %s, %s, NULL, %s, %s, %s)",
        (tenant, f"evt_{uuid4().hex}", APPROVED_EVENT, approved_by, claim.source,
         Jsonb(payload), approved_at),
    )
    return changed
