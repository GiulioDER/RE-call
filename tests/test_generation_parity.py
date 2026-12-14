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

The two tests before the last pin the record's shape rather than a verdict: they assert the new
fields, and they are not a behaviour proof, because before the fix the attributes do not exist, so a
pre-fix run errors at attribute access instead of failing an assertion. The last one is behavioural
about the record itself: it asserts that the frozen record still hashes and that its equality reads
the decision rather than the evidence it carries. The defect it names is a decorator that generates
both over the carried maps, which the mutant in
`tests/red_proofs.toml#migration-parity-equality-and-hash-read-the-evidence-map` restores: equality
then reports two verdicts with identical decision fields as unequal, because their maps differ, and
`hash(verdict)` raises `TypeError: unhashable type: 'dict'`. That mutant dies on the equality
assertion, before the hash assertion is reached.

Red proof: `tests/red_proofs.toml#migration-parity-counts-per-source-chunks`.
"""

from __future__ import annotations

from recall.migration import GenerationParity, validate_generation_parity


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

    def catalog_facts(self) -> dict[str, object]:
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


def test_the_verdict_carries_the_inputs_it_compared() -> None:
    """A caller that must explain the verdict reads neither table again: the record holds both."""
    active = _FakeStore("t1", {"a": "sha-a", "b": "sha-b"}, {"a": 2, "b": 1})
    shadow = _FakeStore("t1", {"a": "sha-a", "b": "sha-b"}, {"a": 2, "b": 1})

    parity = validate_generation_parity(active, shadow)

    assert parity.active_hashes == {"a": "sha-a", "b": "sha-b"}, parity.active_hashes
    assert parity.shadow_hashes == {"a": "sha-a", "b": "sha-b"}, parity.shadow_hashes
    assert parity.active_facts == {"indexes_valid": True, "rls_enabled": True}, parity.active_facts
    assert parity.shadow_facts == {"indexes_valid": True, "rls_enabled": True}, parity.shadow_facts


def test_the_fact_fields_stay_empty_when_the_caller_supplied_the_host_failures() -> None:
    """The caller read the catalog itself, so the record must not claim a read it did not make."""
    active = _FakeStore("t1", {"a": "sha-a"}, {"a": 1})
    shadow = _FakeStore("t1", {"a": "sha-a"}, {"a": 1})

    parity = validate_generation_parity(active, shadow, host_failures=())

    assert parity.valid is True, parity.failures
    assert parity.active_facts is None and parity.shadow_facts is None


def test_the_verdict_hashes_and_equality_ignores_the_attached_evidence() -> None:
    """The frozen record's hash must work, and equality must cover the decision, not the evidence.

    `GenerationParity` is `@dataclass(frozen=True)`, so the decorator generates `__eq__` and
    `__hash__` over every field. The fields this record added to explain a verdict (`active_hashes`,
    `shadow_hashes`: dict, `active_facts`, `shadow_facts`: dict | None) were therefore generated
    into both: `hash(verdict)` raised `TypeError: unhashable type: 'dict'`, and two verdicts that
    differed only in the maps they carried compared unequal although they decided the same thing.

    The invariant is that the record's equality and hash answer "is this the same verdict", so they
    read `valid`, the counts, the three source tuples and `failures`; the attached maps and facts are
    evidence for a caller explaining the verdict and take no part. The failure mode this catches is
    a generated hash or equality silently reverting to the evidence fields, which makes the record
    unhashable and compares verdicts on data that is not part of the decision.

    Checked against the mutant in
    `tests/red_proofs.toml#migration-parity-equality-and-hash-read-the-evidence-map`: it dies on the
    equality assertion below, which reports two verdicts with identical decision fields as unequal
    because their maps differ, so this test never reaches its own hashability assertion. The defect
    is still real under that mutant, shown directly rather than by this test: `hash(verdict)` raises
    `TypeError: unhashable type: 'dict'`. Dropping `hash=False` alone does not reproduce either
    symptom, since a dataclass field without an explicit `hash` follows `compare`.
    """
    active = _FakeStore("t1", {"a": "sha-a", "b": "sha-b"}, {"a": 2, "b": 1})
    shadow = _FakeStore("t1", {"a": "sha-a", "b": "sha-b"}, {"a": 2, "b": 1})
    verdict = validate_generation_parity(active, shadow)

    rehashed_active = _FakeStore("t1", {"a": "sha-z", "b": "sha-b"}, {"a": 2, "b": 1})
    rehashed_shadow = _FakeStore("t1", {"a": "sha-z", "b": "sha-b"}, {"a": 2, "b": 1})
    same_verdict_other_evidence = validate_generation_parity(rehashed_active, rehashed_shadow)

    assert same_verdict_other_evidence.active_hashes != verdict.active_hashes, (
        "the fixture must differ in the carried maps"
    )
    assert same_verdict_other_evidence == verdict, "the decision fields are identical"
    assert same_verdict_other_evidence.failures == verdict.failures == ()

    rechunked_shadow = _FakeStore("t1", {"a": "sha-a", "b": "sha-b"}, {"a": 1, "b": 2})
    different_decision = validate_generation_parity(active, rechunked_shadow)

    assert different_decision.valid is False and verdict.valid is True
    assert different_decision != verdict, "a different verdict is not equal to this one"

    other_failures = GenerationParity(
        valid=False,
        active_chunks=verdict.active_chunks,
        shadow_chunks=verdict.shadow_chunks,
        missing_sources=verdict.missing_sources,
        extra_sources=verdict.extra_sources,
        hash_mismatches=verdict.hash_mismatches,
        failures=("shadow generation is missing sources",),
    )
    also_invalid = GenerationParity(
        valid=False,
        active_chunks=verdict.active_chunks,
        shadow_chunks=verdict.shadow_chunks,
        missing_sources=verdict.missing_sources,
        extra_sources=verdict.extra_sources,
        hash_mismatches=verdict.hash_mismatches,
        failures=("chunk counts differ between generations",),
    )

    assert other_failures != also_invalid, "differing only in `failures` is a different verdict"

    assert isinstance(hash(verdict), int), "a frozen record must still hash"
    assert hash(same_verdict_other_evidence) == hash(verdict), "equality must keep the hash contract"
