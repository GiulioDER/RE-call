"""The lifecycle of a v1 Generation: its states, the steps between them, and which ones are kept.

`recall.generations` uses the step guards to check input states. The declared destinations
describe the transitions applied by its SQL. `GenerationManager.gc` and
`recall.generation_rescue.prune_superseded` use the retention functions to choose what to delete.
The guards and retention rules are tested as plain values in `tests/test_generation_lifecycle.py`.
Migration 0008 defines the states in the CHECK constraint on `recall_generations.state`.
`recall.control_plane` routes `recall_index_generations`, which has its own five states.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recall.generation_types import GenerationRecord


class GenerationState(StrEnum):
    BUILDING = "building"
    VALIDATING = "validating"
    READY = "ready"
    ACTIVE = "active"
    RETIRED = "retired"
    FAILED = "failed"
    LEGACY_UNVERIFIED = "legacy_unverified"


_S = GenerationState


@dataclass(frozen=True)
class Step:
    """One lifecycle step: the states it may start from, the state it moves to, and its refusal.

    `to` is None for a step that works on a generation without moving it (`BUILD`,
    `REBUILD_GRAPH`). `refusal` is formatted with the current state's value.
    """

    name: str
    allowed_from: frozenset[GenerationState]
    to: GenerationState | None
    refusal: str

    def allows(self, state: GenerationState) -> bool:
        return state in self.allowed_from

    def refused(self, state: GenerationState) -> str | None:
        """The refusal for a generation in `state`, or None when the step may start from it."""
        return None if self.allows(state) else self.refusal.format(state=state.value)


BUILD = Step(
    "build", frozenset({_S.BUILDING}), None, "build requires building state, found {state}"
)
MARK_VALIDATING = Step(
    "mark_validating",
    frozenset({_S.BUILDING}),
    _S.VALIDATING,
    "generation changed to {state} during build",
)
VALIDATE = Step(
    "validate",
    frozenset({_S.VALIDATING}),
    _S.READY,
    "validate requires validating state, found {state}",
)
FAIL = Step(
    "fail",
    frozenset({_S.BUILDING, _S.VALIDATING, _S.FAILED}),
    _S.FAILED,
    "cannot fail generation in {state} state",
)
#: Also refused for a protected generation (the active or previous pointer); `abandon` checks that.
ABANDON = Step(
    "abandon", frozenset({_S.READY}), _S.FAILED, "abandon requires ready state, found {state}"
)
#: `legacy_unverified` is refused before this step is asked, with its own reason.
REBUILD_GRAPH = Step(
    "rebuild_graph",
    frozenset({_S.READY, _S.ACTIVE, _S.RETIRED, _S.FAILED}),
    None,
    "graph rebuild requires a stable generation, found {state}",
)
PROMOTE = Step(
    "promote", frozenset({_S.READY}), _S.ACTIVE, "promotion requires ready state, found {state}"
)
#: The outgoing active generation of a promotion.
RETIRE = Step(
    "retire", frozenset({_S.ACTIVE}), _S.RETIRED, "retire requires active state, found {state}"
)
#: The previous pointer, made active again; a generation rolled back from is left `ready`.
ROLLBACK = Step(
    "rollback",
    frozenset({_S.RETIRED, _S.READY}),
    _S.ACTIVE,
    "rollback target is {state}, expected retired or ready",
)
#: The outgoing active generation of a rollback.
DEMOTE = Step(
    "demote", frozenset({_S.ACTIVE}), _S.READY, "demote requires active state, found {state}"
)

STEPS: tuple[Step, ...] = (
    BUILD, MARK_VALIDATING, VALIDATE, FAIL, ABANDON, REBUILD_GRAPH, PROMOTE, RETIRE, ROLLBACK, DEMOTE,
)

#: The generation states whose manifests describe the CORPUS, for erasure purposes.
#:
#: One list, read by every query that answers "does the tenant hold this source". It was
#: written twice once, and the second copy was unguarded: the test that pins the `failed`
#: exclusion drives the CLI, so adding `failed` to the other copy left the whole forget
#: suite green while an MCP erasure could tombstone a URI only a failed build ever named.
#: A tombstone is permanent and bars that URI from every future build, so admitting a URI
#: that was never in the corpus is irreversible. Dropping a state is the mirror harm:
#: a genuine right-to-erasure request answered "check for typos".
#:
#: `failed` is the only exclusion. `building` MUST be included: it is the state a
#: generation occupies for the whole of its ingest, and `build()` re-checks `_is_tombstoned`
#: per object exactly so an erasure issued mid-build lands.
#:
#: Plain strings, not members: psycopg dumps an Enum member by its name.
LIVE_MANIFEST_STATES = ("building", "validating", "ready", "active", "retired")

#: The generation states whose rows may be READ: served, pinned, fixed for a benchmark, reused by
#: a build, or dated by one. One list for the same reason as `LIVE_MANIFEST_STATES`: it was written
#: out as an SQL literal five times across `recall.generation_store` and `recall.generations`, so a
#: change to whether `retired` rows are readable could reach the pin and miss the reuse (CCA
#: CODE-007).
READABLE_GENERATION_STATES = ("ready", "active", "retired")

#: The states `gc` may delete a generation in; every other state is kept whatever its age.
COLLECTABLE_STATES = frozenset({_S.RETIRED, _S.FAILED})

DEFAULT_RETENTION_DAYS = 7
DEFAULT_RETAIN_PREVIOUS = 2


def _utc_instant(timestamp: datetime) -> datetime:
    return timestamp.astimezone(UTC)


def collectable(
    candidates: Iterable[tuple[str, GenerationState, datetime]],
    *,
    protected: Collection[str],
    previous: str | None,
    retain_previous: int,
    cutoff: datetime,
) -> list[str]:
    """The generations `gc` deletes, newest first, from (id, state, age) candidates.

    Kept: a `protected` generation (the active and previous pointers, and every hold), which takes
    no `retain_previous` place; the newest retired generations until `retain_previous` are kept,
    the previous pointer counting as one of them; anything whose age is at or after `cutoff`; and
    any generation outside `COLLECTABLE_STATES`. Age is `retired_at`, else `created_at`.
    """
    kept_retired = 1 if previous else 0
    delete: list[str] = []
    for generation_id, state, age in sorted(
        candidates, key=lambda row: _utc_instant(row[2]), reverse=True
    ):
        if generation_id in protected or state not in COLLECTABLE_STATES:
            continue
        if state is _S.RETIRED and kept_retired < retain_previous:
            kept_retired += 1
            continue
        if age >= cutoff:
            continue
        delete.append(generation_id)
    return delete


def rescue_prunable(
    records: Iterable[GenerationRecord], *, protected: Collection[str], collected: Collection[str]
) -> set[str]:
    """The generations whose atomic rescue artifacts `prune_superseded` may remove.

    Removed: every retired generation but the latest by `retired_at`, every failed one, and every
    one `gc` has already collected. Kept: the `protected` pointers (active and previous), the
    latest retirement, and every generation not retired or failed. Holds are not consulted: a hold
    keeps a generation's row, and a retired generation that is not the previous pointer cannot
    become active again, so its artifact can never serve.
    """
    records = tuple(records)
    oldest = datetime.min.replace(tzinfo=UTC)
    retired = sorted(
        (record for record in records if record.state is _S.RETIRED),
        key=lambda record: _utc_instant(record.retired_at or oldest),
    )
    doomed = {record.generation_id for record in retired[:-1]}
    doomed |= {record.generation_id for record in records if record.state is _S.FAILED}
    doomed.update(collected)
    doomed.difference_update(protected)
    return doomed
