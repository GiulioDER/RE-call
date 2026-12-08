"""The Generation lifecycle (``recall/generation_lifecycle.py``) as plain values, with no database.

Invariant: a step starts only from the states the write paths in ``recall/generations.py`` accept;
``gc`` keeps the protected pointers, the newest retired generations up to ``retain_previous`` and
everything younger than its cutoff, whatever order the rows arrive in; the rescue prune keeps the
latest retirement and the protected pointers; and ``docs/GENERATIONS.md`` lists exactly the moves
the steps allow. Failure mode caught: a state rule widened in one place and not the others, which
is how a served generation could be failed, or a doc describe a lifecycle the code does not have.

Each test cites its row of the ledger in its docstring (``red_proofs.toml#lifecycle-...``).
"""

from __future__ import annotations

import ast
import inspect
import random
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from recall.generation_lifecycle import (
    ABANDON,
    DEMOTE,
    FAIL,
    MARK_VALIDATING,
    PROMOTE,
    RETIRE,
    ROLLBACK,
    STEPS,
    VALIDATE,
    GenerationState,
    collectable,
    rescue_prunable,
)
from recall.generation_types import GenerationRecord
from recall.generations import GenerationManager
from scripts.mutmut_type_filter import GENERATED_MARKER, GENERATED_SEPARATOR, is_generated_name

NOW = datetime(2026, 12, 1, tzinfo=UTC)
OLD = NOW - timedelta(days=30)
CUTOFF = NOW - timedelta(days=7)


def _record(generation_id: str, state: GenerationState, retired_at: datetime | None = None) -> GenerationRecord:
    return GenerationRecord(
        tenant_id="t", generation_id=generation_id, state=state, pipeline_fingerprint="p" * 64,
        corpus_fingerprint="c" * 64, manifest_digest="m" * 64, corpus_version="v1",
        parent_generation_id=None, failure_reason=None, created_at=OLD, activated_at=None,
        retired_at=retired_at,
    )


def test_only_a_ready_generation_is_promoted() -> None:
    """red_proofs.toml#lifecycle-promote-allows-any-state"""
    assert PROMOTE.refused(GenerationState.READY) is None
    for state in set(GenerationState) - {GenerationState.READY}:
        assert PROMOTE.refused(state) == f"promotion requires ready state, found {state.value}"


def test_a_generation_that_is_ready_or_has_served_is_never_failed() -> None:
    """red_proofs.toml#lifecycle-fail-allows-any-state"""
    for state in (
        GenerationState.READY, GenerationState.ACTIVE, GenerationState.RETIRED,
        GenerationState.LEGACY_UNVERIFIED,
    ):
        assert FAIL.refused(state) == f"cannot fail generation in {state.value} state"
    for state in (GenerationState.BUILDING, GenerationState.VALIDATING, GenerationState.FAILED):
        assert FAIL.refused(state) is None


def test_the_documented_lifecycle_is_exactly_the_moves_the_steps_allow() -> None:
    """red_proofs.toml#lifecycle-abandon-allows-any-state"""
    text = (Path(__file__).parents[1] / "docs" / "GENERATIONS.md").read_text(encoding="utf-8")
    block = text.split("## Lifecycle", 1)[1].split("```text", 1)[1].split("```", 1)[0]
    documented = set(re.findall(r"^(\w+) +-> +(\w+)", block, flags=re.MULTILINE))
    allowed = {
        (state.value, step.to.value)
        for step in STEPS
        if step.to is not None
        for state in GenerationState
        if step.allows(state)
    }
    assert documented == allowed


def test_lifecycle_destinations_match_generation_sql() -> None:
    """red_proofs.toml#lifecycle-sql-writes-a-different-destination and red_proofs.toml#lifecycle-sql-in-a-mixin-writes-a-different-destination"""
    state_update = re.compile(r"UPDATE\s+recall_generations\s+SET\s+state\s*=\s*'([a-z_]+)'")
    destinations: dict[str, list[str]] = {}
    for cls in reversed(GenerationManager.__mro__):
        if not cls.__module__.startswith("recall"):
            continue
        source = Path(inspect.getsourcefile(cls) or "").read_text(encoding="utf-8")
        node_of_class = next(
            node for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name == cls.__name__
        )
        methods = {
            method.name: method for method in node_of_class.body if isinstance(method, ast.FunctionDef)
        }
        for name, method in methods.items():
            if is_generated_name(name):
                continue
            prefix = f"x{GENERATED_SEPARATOR}{cls.__name__}{GENERATED_SEPARATOR}{name}"
            original = methods.get(f"{prefix}{GENERATED_MARKER}_orig", method)
            writes = sorted(
                (node.lineno, match[1])
                for node in ast.walk(original)
                if isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and (match := state_update.match(node.value))
            )
            destinations.pop(name, None)
            if writes:
                destinations[name] = [state for _, state in writes]

    assert destinations == {
        "_mark_validating": [MARK_VALIDATING.to],
        "_validate": [VALIDATE.to],
        "fail": [FAIL.to],
        "abandon": [ABANDON.to],
        "promote": [RETIRE.to, PROMOTE.to],
        "rollback": [DEMOTE.to, ROLLBACK.to],
    }


def test_gc_keeps_retain_previous_retired_with_the_previous_pointer_as_one_and_no_failed() -> None:
    """red_proofs.toml#failed-generations-are-retained-by-the-garbage-collector"""
    candidates = [
        ("retired-new", GenerationState.RETIRED, OLD + timedelta(days=3)),
        ("retired-mid", GenerationState.RETIRED, OLD + timedelta(days=2)),
        ("failed", GenerationState.FAILED, OLD + timedelta(days=1)),
        ("retired-old", GenerationState.RETIRED, OLD),
    ]
    deleted = collectable(
        candidates, protected={"active", "previous"}, previous="previous", retain_previous=2,
        cutoff=CUTOFF,
    )
    assert deleted == ["retired-mid", "failed", "retired-old"]


def test_gc_keeps_protected_and_young_generations_and_gives_a_protected_one_no_place() -> None:
    """red_proofs.toml#lifecycle-gc-collects-a-protected-generation"""
    candidates = [
        ("held", GenerationState.RETIRED, OLD + timedelta(days=2)),
        ("young", GenerationState.FAILED, NOW),
        ("retired", GenerationState.RETIRED, OLD + timedelta(days=1)),
        ("retired-old", GenerationState.RETIRED, OLD),
    ]
    deleted = collectable(
        candidates, protected={"held"}, previous=None, retain_previous=1, cutoff=CUTOFF
    )
    assert deleted == ["retired-old"]


def test_gc_ranks_by_age_whatever_order_the_rows_arrive_in() -> None:
    """red_proofs.toml#lifecycle-gc-trusts-row-order"""
    candidates = [
        (f"retired-{day}", GenerationState.RETIRED, OLD + timedelta(days=day)) for day in range(6)
    ]
    random.Random(7).shuffle(candidates)
    deleted = collectable(
        candidates, protected=set(), previous=None, retain_previous=2, cutoff=CUTOFF
    )
    assert deleted == ["retired-3", "retired-2", "retired-1", "retired-0"]


def test_gc_keeps_the_newest_retirement_across_a_daylight_saving_fold() -> None:
    """red_proofs.toml#lifecycle-retention-sorts-by-local-wall-time"""
    zone = ZoneInfo("Europe/Rome")
    older = datetime(2026, 10, 25, 2, 45, tzinfo=zone, fold=0)
    newer = datetime(2026, 10, 25, 2, 15, tzinfo=zone, fold=1)
    candidates = [
        ("newer", GenerationState.RETIRED, newer),
        ("older", GenerationState.RETIRED, older),
    ]
    assert collectable(
        candidates,
        protected={"active", "previous"},
        previous="previous",
        retain_previous=2,
        cutoff=CUTOFF,
    ) == ["older"]


def test_rescue_prune_keeps_the_latest_retirement_pointers_and_unfinished_generations() -> None:
    """red_proofs.toml#lifecycle-prune-dooms-the-latest-retirement"""
    records = [
        _record("retired-new", GenerationState.RETIRED, OLD + timedelta(days=2)),
        _record("retired-old", GenerationState.RETIRED, OLD),
        _record("retired-previous", GenerationState.RETIRED, OLD - timedelta(days=1)),
        _record("failed", GenerationState.FAILED),
        _record("ready", GenerationState.READY),
        _record("building", GenerationState.BUILDING),
        _record("active", GenerationState.ACTIVE),
    ]
    doomed = rescue_prunable(
        records, protected={"active", "retired-previous"}, collected={"collected"}
    )
    assert doomed == {"retired-old", "failed", "collected"}


def test_rescue_prune_keeps_the_newest_retirement_across_a_daylight_saving_fold() -> None:
    """red_proofs.toml#lifecycle-retention-sorts-by-local-wall-time"""
    zone = ZoneInfo("Europe/Rome")
    older = datetime(2026, 10, 25, 2, 45, tzinfo=zone, fold=0)
    newer = datetime(2026, 10, 25, 2, 15, tzinfo=zone, fold=1)
    records = [
        _record("active", GenerationState.ACTIVE),
        _record("previous", GenerationState.READY),
        _record("newer", GenerationState.RETIRED, newer),
        _record("older", GenerationState.RETIRED, older),
    ]

    assert rescue_prunable(
        records, protected={"active", "previous"}, collected=set()
    ) == {"older"}
