"""A per-source chunking change that keeps the generation's TOTAL must still fail parity.

Finding NUM-001. `validate_generation_parity` compared `count()` on each generation, one total per
side, and the source map it compares is keyed by source with one file digest
(`source_raw_hashes()`): a file's hash is a property of the file, so every chunk of it carries the
same value and `DISTINCT` collapses them. Neither term can see a chunk boundary. A shadow that
splits one source and merges another therefore kept an equal total, equal hashes and equal source
sets, and was certified valid although
`docs/ENTERPRISE_RETRIEVAL.md` states that a context/chunking change must never change the raw
chunk content.

The stores here are fakes: no database runs in this test, and the store's own grouped query is
exercised by the database-backed enterprise tests. The subject is the comparison, so the fakes
feed it exactly the facts the validator reads.

Red proof: `tests/red_proofs.toml#migration-parity-counts-per-source-chunks`.
"""

from __future__ import annotations

from recall.migration import validate_generation_parity


class _FakeStore:
    """Only the surface `validate_generation_parity` reads, with per-source counts."""

    def __init__(
        self,
        tenant: str,
        hashes: dict[str, str],
        chunks: dict[str, int],
    ) -> None:
        self.tenant = tenant
        self._hashes = dict(hashes)
        self._chunks = dict(chunks)

    def source_raw_hashes(self) -> dict[str, str]:
        return dict(self._hashes)

    def source_chunk_counts(self) -> dict[str, int]:
        return dict(self._chunks)

    def count(self) -> int:
        return sum(self._chunks.values())

    def readiness_facts(self) -> dict[str, object]:
        return {"indexes_valid": True, "rls_enabled": True}


def test_a_chunking_change_whose_totals_cancel() -> None:
    """Source a 2 -> 1 and source b 1 -> 2: same total, same hashes, different chunk content."""
    active = _FakeStore("t1", {"a": "sha-a", "b": "sha-b"}, {"a": 2, "b": 1})
    shadow = _FakeStore("t1", {"a": "sha-a", "b": "sha-b"}, {"a": 1, "b": 2})

    parity = validate_generation_parity(active, shadow)

    assert parity.active_chunks == parity.shadow_chunks == 3, "the fixture does not cancel totals"
    assert parity.hash_mismatches == () and parity.missing_sources == ()
    assert parity.valid is False, parity.failures
    assert any(
        "per-source chunk counts differ" in failure and "2 sources" in failure
        for failure in parity.failures
    ), parity.failures


def test_identical_per_source_counts_are_valid() -> None:
    """Control: nothing changed, so the new term must not fire and the result stays green."""
    active = _FakeStore("t1", {"a": "sha-a", "b": "sha-b"}, {"a": 2, "b": 1})
    shadow = _FakeStore("t1", {"a": "sha-a", "b": "sha-b"}, {"a": 2, "b": 1})

    parity = validate_generation_parity(active, shadow)

    assert parity.valid is True, parity.failures
    assert not any("per-source" in failure for failure in parity.failures), parity.failures


def test_a_source_on_one_side_only_is_not_reported_as_a_chunking_change() -> None:
    """A missing source is already named by `missing_sources`; the per-source term must not repeat it."""
    active = _FakeStore("t1", {"a": "sha-a", "b": "sha-b"}, {"a": 2, "b": 1})
    shadow = _FakeStore("t1", {"a": "sha-a"}, {"a": 2})

    parity = validate_generation_parity(active, shadow)

    assert parity.missing_sources == ("b",)
    assert parity.valid is False
    assert not any("per-source" in failure for failure in parity.failures), parity.failures
