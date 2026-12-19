"""What each activation of a generation changed in the authored state of a tenant's memos.

A promote or a rollback compares the generation it activates with the one it replaces and appends
one `generation_state_changes` event to `recall_audit_events`
(`GenerationManager._record_state_changes_after_activation`). The outgoing generation is read as of
the moment it was activated, so the event also names a memo that only time changed, such as one
that expired since the last activation. Both sides are read when the event is written: a source
erased since, or a supersession recorded since, counts on both.

The event names a memo by `source_id`, a digest of its source URI, and holds no name and no text.
A record's own key is a path relative to the directory its manifest's objects share, which moves
when an object is added outside it, so the records are keyed by URI before they are compared.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from recall.current_state import CurrentStateRecord, project_current_state
from recall.lineage import canonical_sha256

if TYPE_CHECKING:
    import psycopg

    from recall.generation_types import GenerationRecord

__all__ = ["STATE_CHANGES_EVENT", "compare_states", "content_id", "source_id", "state_changes"]

STATE_CHANGES_EVENT = "generation_state_changes"
STATE_CHANGES_SCHEMA_VERSION = 1
#: How many changed memos one event lists; its `counts` always cover every memo.
MAX_LISTED_CHANGES = 1000


def source_id(source: str) -> str:
    """The id an event gives the memo whose source is `source`."""
    return f"src_{canonical_sha256(source)[:24]}"


def content_id(record: CurrentStateRecord) -> str:
    """A digest of what the memo's file says, its dates and links included, and not of its state.

    It is read off the chunk ids, each of which covers the file's bytes, its URI and the pipeline
    that built it, so a generation built by another pipeline changes the id of every memo. What
    other memos say of this one, such as which one supersedes it, is not its content.
    """
    return f"cnt_{canonical_sha256(record.chunk_ids)[:24]}"


def compare_states(
    before: Iterable[CurrentStateRecord],
    after: Iterable[CurrentStateRecord],
    *,
    limit: int = MAX_LISTED_CHANGES,
) -> dict[str, Any]:
    """The `counts` of the five ways a memo compares, and up to `limit` `changes`, by source.

    A memo counts once: a changed state hides that its content changed too, and its two content ids
    still tell.
    """
    old = {record.source: record for record in before}
    new = {record.source: record for record in after}
    counts = {"added": 0, "removed": 0, "state_changed": 0, "content_changed": 0, "unchanged": 0}
    changes: list[dict[str, str | None]] = []
    for source in sorted(old.keys() | new.keys()):
        was, now = old.get(source), new.get(source)
        was_id = content_id(was) if was else None
        now_id = content_id(now) if now else None
        if was is None:
            kind = "added"
        elif now is None:
            kind = "removed"
        elif was.state != now.state:
            kind = "state_changed"
        else:
            kind = "unchanged" if was_id == now_id else "content_changed"
        counts[kind] += 1
        if kind != "unchanged" and len(changes) < limit:
            changes.append(
                {
                    "source_id": source_id(source),
                    "change": kind,
                    "state_before": was.state if was else None,
                    "state_after": now.state if now else None,
                    "content_before": was_id,
                    "content_after": now_id,
                }
            )
    changed = sum(counts.values()) - counts["unchanged"]
    return {"counts": counts, "changes": changes, "changes_omitted": changed - len(changes)}


def state_changes(
    conn: psycopg.Connection,
    dsn: str,
    incoming: GenerationRecord,
    outgoing: GenerationRecord | None,
) -> Mapping[str, Any]:
    """The event payload for `incoming` replacing `outgoing`, None for a tenant's first activation.

    `conn` is a connection of the tenant; the generations themselves are opened from `dsn`.
    """
    compared = compare_states(
        _records(conn, dsn, outgoing) if outgoing else (), _records(conn, dsn, incoming)
    )
    return {
        "schema_version": STATE_CHANGES_SCHEMA_VERSION,
        "previous_generation_id": outgoing.generation_id if outgoing else None,
        "previous_as_of": _instant(outgoing) if outgoing else None,
        "as_of": _instant(incoming),
        "pipeline_changed": outgoing is not None
        and outgoing.pipeline_fingerprint != incoming.pipeline_fingerprint,
        **compared,
    }


def _instant(generation: GenerationRecord) -> str | None:
    return generation.activated_at.isoformat() if generation.activated_at else None


def _records(
    conn: psycopg.Connection, dsn: str, generation: GenerationRecord
) -> tuple[CurrentStateRecord, ...]:
    """The state of every memo of `generation` as of its activation, keyed by source URI."""
    from recall.generation_store import GenerationStore

    # A metadata-only dimension, as `GenerationManager.record_stated_facts` opens it: no vector is
    # read. Kept in its own name because the inherited `__enter__` answers a plain PgVectorStore.
    store = GenerationStore(dsn, 1, tenant=generation.tenant_id)
    with store:
        store.set_fixed_generation(generation.generation_id)
        records = project_current_state(store, as_of=generation.activated_at).records
    uris = _uri_by_file(conn, generation)
    return tuple(
        replace(record, source=uris.get(record.source, record.source)) for record in records
    )


def _uri_by_file(conn: psycopg.Connection, generation: GenerationRecord) -> dict[str, str]:
    """The source URI of each relative path, for the paths one source alone holds.

    A path two sources hold is already keyed by source in the projection.
    """
    rows = conn.execute(
        "SELECT metadata->>'file', min(source_uri) FROM recall_chunks_v1 "
        "WHERE tenant_id = %s AND generation_id = %s AND metadata->>'file' IS NOT NULL "
        "GROUP BY metadata->>'file' HAVING count(DISTINCT source_uri) = 1",
        (generation.tenant_id, generation.generation_id),
    ).fetchall()
    return {str(file): str(uri) for file, uri in rows}
