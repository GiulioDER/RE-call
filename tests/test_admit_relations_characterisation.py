"""Characterisation of `_admit_relations`, pinned before it was split into steps.

Each relation below meets exactly one admission rule, so the rejection counts name every rule the
admission applies, in both the undirected and the directional mode. The values were observed on
the unsplit function.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from recall.application.graph_expansion import ExpansionStats, _admit_relations

AS_OF = datetime(2026, 6, 1, tzinfo=UTC)
LATER = AS_OF + timedelta(days=1)
EARLIER = AS_OF - timedelta(days=1)


def _relation(
    subject: str = "s",
    obj: str = "n",
    kind: str = "depends_on",
    *,
    status: str = "authored",
    effective_at: datetime | None = None,
    valid_from: datetime | None = None,
    valid_until: datetime | None = None,
    evidence: tuple[str, ...] = ("t1",),
) -> SimpleNamespace:
    return SimpleNamespace(
        subject_id=subject,
        object_id=obj,
        relation=kind,
        status=status,
        effective_at=effective_at,
        valid_from=valid_from,
        valid_until=valid_until,
        evidence_chunk_ids=evidence,
    )


def _admit(relations: list[SimpleNamespace], *, use_directional: bool) -> tuple[ExpansionStats, Any]:
    indexes = SimpleNamespace(
        ambiguous_entities=frozenset({"amb"}),
        chunks_by_entity={"n": frozenset({"c1"}), "hub": frozenset({"h1", "h2"})},
        relation_indexes_by_entity={"s": tuple(range(len(relations)))},
    )
    authored = SimpleNamespace(
        chunks_by_entity={"n": frozenset({"c1"}), "hub": frozenset({"h1", "h2"})}
    )
    stats = ExpansionStats(relation_seed_activations=defaultdict(int))
    admission = _admit_relations(
        store=SimpleNamespace(supersession=lambda: ({}, frozenset())),
        semantic=SimpleNamespace(relations=relations),
        indexes=indexes,
        authored_indexes=authored,
        seed_entities={"s", "hub"},
        resolved_query_entities=set(),
        trusted_seed_ids={"t1"},
        as_of=AS_OF,
        entity_budget=4,
        use_directional=use_directional,
        graph_directional_relations=frozenset({"depends_on"}),
        graph_diagnostic_only_relations=frozenset({"mentions"}),
        use_hub_suppression=True,
        hub_threshold=1,
        stats=stats,
    )
    return stats, admission


def test_undirected_admission_names_each_rule_once() -> None:
    """Nine relations each fail one rule, and the tenth is admitted.

    red_proofs.toml#admit-relations-expired-reads-as-not-yet-valid
    """
    admitted = _relation()
    stats, admission = _admit(
        [
            _relation(status="proposed"),
            _relation(effective_at=LATER),
            _relation(valid_from=LATER),
            _relation(valid_until=EARLIER),
            _relation(obj="amb"),
            _relation(subject="x", obj="s", kind="supersedes"),
            _relation(evidence=("other",)),
            _relation(subject="x", obj="y"),
            _relation(subject="hub", obj="z"),
            admitted,
        ],
        use_directional=False,
    )
    assert stats.rejections == {
        "relation_non_authored": 1,
        "relation_not_yet_effective": 1,
        "relation_not_yet_valid": 1,
        "relation_expired": 1,
        "ambiguous_entity": 1,
        "relation_direction": 1,
        "relation_evidence_not_trusted": 1,
        "relation_not_seeded": 1,
        "hub_entity": 1,
    }
    assert admission.relation_count == 1
    assert {
        chunk_id: tuple(relations)
        for chunk_id, relations in admission.candidate_relations_by_chunk.items()
    } == {"c1": (admitted,)}
    assert dict(stats.relation_seed_activations) == {"depends_on": 1}


def test_directional_admission_refuses_types_and_reversed_edges() -> None:
    """In directional mode a diagnostic or unlisted type, an edge into the seed, and an unseeded
    edge are each refused, and an edge out of the seed is admitted.

    red_proofs.toml#admit-relations-directional-accepts-reversed-edge
    """
    stats, admission = _admit(
        [
            _relation(kind="mentions"),
            _relation(kind="cites"),
            _relation(subject="x", obj="s"),
            _relation(subject="x", obj="y"),
            _relation(),
        ],
        use_directional=True,
    )
    assert stats.rejections == {
        "relation_type": 2,
        "relation_direction": 1,
        "relation_not_seeded": 1,
    }
    assert admission.relation_count == 1
    assert sorted(admission.candidate_relations_by_chunk) == ["c1"]
