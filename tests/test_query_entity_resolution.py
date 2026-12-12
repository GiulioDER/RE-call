from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from recall.query_entity_resolution import (
    decompose_query,
    extract_query_dates,
    resolve_query_entities,
)
from recall.semantic_graph import build_semantic_graph
from recall.types import Chunk


def test_query_dates_support_equivalent_formats_and_relative_ranges() -> None:
    reference = datetime(2026, 9, 10, 12, tzinfo=UTC)

    dates = extract_query_dates(
        "changes on 2026-08-25, 25 August 2026, and last week",
        reference_time=reference,
    )

    assert [(item.start, item.end, item.precision) for item in dates] == [
        (date(2026, 8, 25), date(2026, 8, 25), "day"),
        (date(2026, 8, 31), date(2026, 9, 6), "relative"),
    ]


def test_query_dates_skip_relative_values_beyond_utc_range() -> None:
    """red_proofs.toml#query-date-utc-boundary-skips-relative"""
    reference = datetime.fromisoformat("9999-12-31T23:59:59-01:00")

    try:
        dates = extract_query_dates("2026-03-04 and today", reference_time=reference)
    except OverflowError:
        dates = None

    assert dates is not None
    assert [(item.text, item.start, item.end) for item in dates] == [
        ("2026-03-04", date(2026, 3, 4), date(2026, 3, 4))
    ]


def test_query_dates_skip_relative_year_after_maximum() -> None:
    """red_proofs.toml#query-date-next-year-skips-unrepresentable-year"""
    reference = datetime(9999, 6, 1, tzinfo=UTC)

    try:
        dates = extract_query_dates("next year", reference_time=reference)
    except ValueError:
        dates = None

    assert dates == ()


def test_query_decomposition_retains_full_query_and_bounded_clauses() -> None:
    assert decompose_query("What changed for A, and why did B change?") == (
        "What changed for A, and why did B change?",
        "What changed for A",
        "why did B change?",
    )


def test_query_resolution_matches_alias_and_date_without_mutating_graph() -> None:
    graph = build_semantic_graph(
        [
            Chunk(
                "target",
                "target.md",
                "target",
                {
                    "file": "target.md",
                    "entity_aliases": {"target.md": ["Target Run", "2026-08-25"]},
                },
            )
        ],
        tenant_id="tenant-a",
        generation_id="generation-a",
    )

    target = next(entity for entity in graph.entities if entity.canonical_name == "target.md")
    alias_result = resolve_query_entities(graph, "What happened to the Target Run?")
    date_result = resolve_query_entities(
        graph,
        "What happened on 25 August 2026?",
        reference_time=datetime(2026, 9, 10, tzinfo=UTC),
    )

    assert alias_result.entity_ids == (target.id,)
    assert {item.match_kind for item in alias_result.entities} == {"exact"}
    assert date_result.entity_ids == (target.id,)
    assert {item.match_kind for item in date_result.entities} == {"date"}
    assert date_result.dates[0].start == date(2026, 8, 25)
    assert graph.entities[0].canonical_name == "target.md"


def test_query_resolution_rejects_ambiguous_entity_labels() -> None:
    graph = build_semantic_graph(
        [
            Chunk("person", "person.md", "", {"person": "Shared"}),
            Chunk("project", "project.md", "", {"project": "Shared"}),
        ],
        tenant_id="tenant-a",
        generation_id="generation-a",
    )

    result = resolve_query_entities(graph, "Shared")

    assert result.entity_ids == ()


def _graph_with_alias(alias: str):
    return build_semantic_graph(
        [Chunk("target", "target.md", "target", {
            "file": "target.md", "entity_aliases": {"target.md": [alias]},
        })],
        tenant_id="tenant-a",
        generation_id="generation-a",
    )


@pytest.mark.parametrize(
    ("alias", "query"),
    [
        ("Release 2026-08-25", "What did the release change on 25 August 2026?"),
        ("Release 25 August 2026", "What did the release change on 2026-08-25?"),
        ("Release August 25, 2026", "What did the release change on 2026-08-25?"),
        ("Release August 2026", "What did the release change in 2026-08?"),
        ("Release last week", "What did the release change last week?"),
        ("Release 2026", "What did the release change in 2026?"),
    ],
    ids=["iso", "day-month", "month-day", "month-year", "relative", "year"],
)
def test_every_date_form_the_parser_reads_also_resolves_a_dated_label(alias: str, query: str) -> None:
    """red_proofs.toml#label-date-prefilter-misses-a-form"""
    graph = _graph_with_alias(alias)
    target = next(entity for entity in graph.entities if entity.canonical_name == "target.md")

    result = resolve_query_entities(graph, query, reference_time=datetime(2026, 9, 1, tzinfo=UTC))

    assert [(item.entity_id, item.match_kind) for item in result.entities] == [(target.id, "date")]


def test_a_dated_label_is_parsed_once_per_graph_not_per_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """red_proofs.toml#label-dates-parsed-per-query"""
    import recall.query_entity_resolution as resolution

    graph = _graph_with_alias("Release 2026-08-25")
    query = "What did the release change on 25 August 2026?"
    first = resolve_query_entities(graph, query, reference_time=datetime(2026, 9, 1, tzinfo=UTC))
    calls: list[str] = []
    real = resolution.extract_query_dates

    def counting(value: str, **kwargs: object):
        calls.append(value)
        return real(value, **kwargs)

    monkeypatch.setattr(resolution, "extract_query_dates", counting)
    second = resolve_query_entities(graph, query, reference_time=datetime(2026, 9, 1, tzinfo=UTC))

    assert second == first and first.entities
    assert calls == [query]


def test_a_year_followed_by_a_count_is_a_year_not_a_month() -> None:
    """red_proofs.toml#iso-date-reads-a-space-as-a-separator"""
    dates = extract_query_dates("what failed in 2024 3 runs")
    assert [(item.text, item.precision) for item in dates] == [("2024", "year")]
    assert [item.precision for item in extract_query_dates("what failed on 2024-03")] == ["month"]
