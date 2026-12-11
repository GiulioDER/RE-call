"""Split selected ledger rows into deterministic shards, so a large selection runs as a job matrix.

Every row runs one pytest process for its mutation, and every distinct node set one more for its
baseline, about 4.8 s per row on a CI runner (measured 2026-12-11 on 1327 rows). One runner cannot
hold the complete ledger inside a job limit, so CI asks `shard_count` how many jobs the selection
needs and each job runs `shard_rows` of it. Rows that share a node set stay in one shard, so their
baseline still runs once. The split depends only on the rows and their order: every job that
selects the same rows computes the same shards, and together the shards hold each row exactly
once. Standard library only.

Red proof for `tests/test_red_proof_shard.py`: the rows its module docstring lists.
"""

from __future__ import annotations

import re

from scripts.red_proof.rows import Row

ROWS_PER_SHARD = 150

_SHARD = re.compile(r"^(\d+)/(\d+)$")


def shard_count(selected: int, rows_per_shard: int = ROWS_PER_SHARD) -> int:
    """Jobs needed for `selected` rows; at least one, so a run that selects nothing still reports."""
    return max(1, -(-selected // rows_per_shard))


def parse_shard(text: str) -> tuple[int, int]:
    """`K/N` as (K, N), with 1 <= K <= N; ValueError otherwise."""
    match = _SHARD.match(text)
    if match is None:
        raise ValueError(f"shard {text!r} is not K/N")
    index, count = int(match.group(1)), int(match.group(2))
    if not 1 <= index <= count:
        raise ValueError(f"shard {text!r} needs 1 <= K <= N")
    return index, count


def shard_rows(rows: list[Row], index: int, count: int) -> list[Row]:
    """The rows of shard `index` (1 based) of `count`, in ledger order.

    Node sets are placed largest first, each into the shard holding the fewest rows so far, the
    lowest numbered on a tie; equal sizes keep their first appearance in `rows`.
    """
    groups: dict[tuple[str, ...], list[Row]] = {}
    for row in rows:
        groups.setdefault(row.tests, []).append(row)
    sizes = [0] * count
    owner: dict[str, int] = {}
    for members in sorted(groups.values(), key=lambda members: -len(members)):
        target = min(range(count), key=lambda shard: sizes[shard])
        sizes[target] += len(members)
        owner.update((row.id, target) for row in members)
    return [row for row in rows if owner[row.id] == index - 1]
