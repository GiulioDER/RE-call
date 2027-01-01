"""Which of the full stored addresses one memory can have the stores hold, for an exact erasure.

An address is matched by a stored source only, never by the `file` another memory carries.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from recall.fact_retraction import RecordReader, read_each, recorded_names, stored_subject_rows

if TYPE_CHECKING:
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
