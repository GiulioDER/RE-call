"""Which of the full stored addresses one memory can have the stores hold, for an exact erasure.

An address is matched by a stored source only, never by the `file` another memory carries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

from recall.confinement import is_full_source
from recall.fact_retraction import RecordReader, read_each, recorded_names, stored_subject_rows
from recall.security_policy import stored_subject

if TYPE_CHECKING:
    from recall.control_plane import ControlPlane
    from recall.security_policy import AccessContext, SourceSecurityPolicy
    from recall.store import PgVectorStore


def held_addresses(targets: Sequence[PgVectorStore | None], addresses: list[str]) -> list[str]:
    """Those of `addresses` the stores hold as a source: in a row, a build's manifest, or a record alone."""
    held = read_each(targets, (
        lambda store, asked: store.sources_for_identifiers(asked),
        lambda store, asked: store.pruned_sources_for_erasure(asked),
    ), addresses)
    recorded = recorded_names([target for target in targets if target is not None], addresses)
    return [address for address in addresses if address in recorded or address in held.get(address, ())]


def found_addresses(targets: Sequence[PgVectorStore | None], held: list[str], *, withdraw: bool) -> list[str]:
    """Those of `held` an erasure finds: with a row, a removal that waits for a person or, in a withdrawal, a
    record of what the memory superseded. A build's manifest goes on listing an erased source, so it is no find."""
    readers: list[RecordReader] = [lambda store, asked: store.pruned_sources_for_erasure(asked)]
    if withdraw:
        readers.append(lambda store, asked: store.recorded_sources_for_identifiers(asked))
    kept = read_each(targets, tuple(readers), held)
    rows = {row[0] for target in targets if target is not None for row in stored_subject_rows(target, held)}
    return [address for address in held if address in rows or address in kept.get(address, ())]


def erasure_outbox(
    store: PgVectorStore,
    control_plane: ControlPlane | None,
    sources: list[str],
    policy: SourceSecurityPolicy | None,
    context: AccessContext | None,
    *,
    exact: bool,
    counted_operations: set[str] | None,
) -> AbstractContextManager[Callable[[list[str]], int] | None]:
    """Authorize pending-only copies inside the locked journal cleanup, outside the store target set."""
    if control_plane is None:
        return nullcontext(None)
    if not exact or policy is None or context is None:
        return control_plane.erasure_session(store.tenant, counted_operations=counted_operations)

    def allows_pending(source: str, metadata: Mapping[str, object]) -> bool:
        subject, digest = stored_subject(source, metadata)
        if digest != policy.digest:
            return False
        decision = policy.decide(source, context)
        if decision.classification is not None and not decision.allowed:
            return False
        return policy.decide(subject, context).allowed

    return control_plane.erasure_session(
        store.tenant, counted_operations=counted_operations,
        pending_addresses=[source for source in sources if is_full_source(source)],
        allows_pending=allows_pending,
    )
