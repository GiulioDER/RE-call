"""Shards of a ledger selection: complete, disjoint, balanced by rows, and node sets kept whole.

Proofs: red_proofs.toml#shard-count-at-least-one, red_proofs.toml#shard-count-rounds-up,
red_proofs.toml#shard-groups-by-node-set, red_proofs.toml#shard-index-is-one-based,
red_proofs.toml#shard-largest-node-set-first, red_proofs.toml#shard-parse-refuses-zero,
red_proofs.toml#shard-sizes-count-rows.
"""

from __future__ import annotations

import pytest

from scripts.red_proof.rows import Row
from scripts.red_proof.shard import parse_shard, shard_count, shard_rows


def _row(row_id: str, nodes: str) -> Row:
    return Row(
        id=row_id, label=row_id, target="pkg/mod.py", symbol="f", find="a", replace="b",
        tests=(f"tests/test_{nodes}.py::test_{nodes}",), expect="assertion", db=False,
        timeout_seconds=240, recorded="2026-12-11",
    )


def _ids(rows: list[Row]) -> list[str]:
    return [row.id for row in rows]


def test_every_row_lands_in_exactly_one_shard_in_ledger_order() -> None:
    rows = [_row(f"r{i:02}", f"n{i % 7}") for i in range(23)]
    shards = [shard_rows(rows, index, 4) for index in range(1, 5)]
    every = [row_id for shard in shards for row_id in _ids(shard)]
    assert sorted(every) == _ids(rows)
    assert all(_ids(shard) == sorted(_ids(shard)) for shard in shards)
    assert all(shard for shard in shards)


def test_rows_that_share_nodes_stay_in_one_shard() -> None:
    rows = [_row("a", "x"), _row("b", "x"), _row("c", "x"), _row("d", "y"), _row("e", "z")]
    shards = [_ids(shard_rows(rows, index, 3)) for index in range(1, 4)]
    assert ["a", "b", "c"] in shards


def test_shards_balance_rows_not_node_sets() -> None:
    rows = [_row("a", "x"), _row("b", "x"), _row("c", "x"), _row("d", "y"), _row("e", "z"),
            _row("f", "w")]
    assert [_ids(shard_rows(rows, index, 2)) for index in (1, 2)] == [["a", "b", "c"], ["d", "e", "f"]]


def test_shard_count_rounds_up_and_never_drops_to_zero() -> None:
    assert [shard_count(n) for n in (0, 1, 150, 151, 1327)] == [1, 1, 1, 2, 9]


def test_parse_shard_accepts_k_of_n() -> None:
    assert parse_shard("2/3") == (2, 3)


@pytest.mark.parametrize("text", ["0/3", "4/3", "a/b", "3"])
def test_parse_shard_refuses_a_shard_outside_one_to_n(text: str) -> None:
    with pytest.raises(ValueError):
        parse_shard(text)
