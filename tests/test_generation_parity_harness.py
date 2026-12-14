"""`_parity` consumes the verdict's own inputs instead of re-reading the stores.

Finding PERF-002. `validate_generation_parity` returns the source-hash maps and the catalog facts
it compared, and `_parity` used to ignore them: it called `source_raw_hashes()` and
`readiness_facts()` on both stores straight after asking the validator, so controls 1 and 2
attested to a LATER read of the same tables rather than to the inputs the verdict compared. The
per-source chunk counts are the one input the verdict carries only as the count of sources that
differ, so `_parity` still reads those.

The mutation behind the call-count assertions is recorded at
`tests/red_proofs.toml#migration-parity-re-reads-the-raw-hashes`. `catalog_facts()` and `count()`
are pinned at ONE call per store, which is the validator's own read: `_parity` must add none, so a
line that re-read either to check the same number fails here even though its output is unchanged.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "benchmarks" / "check_generation_parity.py"


@pytest.fixture(scope="module")
def cgp():
    """The benchmark module, loaded by path: `benchmarks/` is not an importable package."""
    spec = importlib.util.spec_from_file_location("check_generation_parity_under_test", MODULE)
    assert spec is not None and spec.loader is not None, f"cannot load {MODULE}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _StubStore:
    """The accessors the validator and `_parity` use, each recording that it was asked."""

    tenant = "tenant-a"

    def __init__(
        self,
        hashes: dict[str, str],
        counts: dict[str, int],
        *,
        rls_enabled: bool = True,
        indexes_valid: bool = True,
    ) -> None:
        self._hashes = dict(hashes)
        self._counts = dict(counts)
        self._facts = {
            "rls_enabled": rls_enabled,
            "indexes_valid": indexes_valid,
            "dimension": 8,
        }
        self.raw_hash_calls = 0
        self.readiness_calls = 0
        self.catalog_calls = 0
        self.chunk_count_calls = 0
        self.count_calls = 0

    def source_raw_hashes(self) -> dict[str, str]:
        self.raw_hash_calls += 1
        return dict(self._hashes)

    def readiness_facts(self) -> dict[str, object]:
        self.readiness_calls += 1
        return {**self._facts, "rows": sum(self._counts.values()), "rows_without_profile": 0}

    def catalog_facts(self) -> dict[str, object]:
        self.catalog_calls += 1
        return dict(self._facts)

    def count(self) -> int:
        self.count_calls += 1
        return sum(self._counts.values())

    def source_chunk_counts(self) -> dict[str, int]:
        self.chunk_count_calls += 1
        return dict(self._counts)


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def test_parity_uses_the_verdicts_hash_maps_and_reads_each_once(cgp) -> None:
    one, two = _digest("one"), _digest("two")
    active = _StubStore({"s3://corpus/one.rst": one}, {"s3://corpus/one.rst": 2})
    shadow = _StubStore({"s3://corpus/one.rst": two}, {"s3://corpus/one.rst": 2})

    got = cgp._parity(active, shadow, 1)

    assert got["hash_mismatches"] == ["s3://corpus/one.rst"], got["hash_mismatches"]
    assert got["controls"]["sources_compared"] == 1
    assert got["controls"]["hashes_all_sha256"] is True
    assert active.raw_hash_calls == 1 and shadow.raw_hash_calls == 1, (
        "_parity re-read source_raw_hashes instead of using the verdict's own maps"
    )
    assert active.readiness_calls == 0 and shadow.readiness_calls == 0, (
        "_parity re-read readiness_facts instead of using the verdict's catalog facts"
    )
    # One catalog read per store: the validator's own, which `_parity` must take off the verdict.
    # A second read here is the regression this pins, and it leaves every output above unchanged.
    assert active.catalog_calls == 1 and shadow.catalog_calls == 1, (
        "_parity re-read catalog_facts (as `active_facts`/`shadow_facts`, or the whole catalog) "
        "instead of using the facts the validator read beside the hash maps"
    )
    # One aggregate read per store, and it is the validator's: `_parity` takes `active_chunks` and
    # `shadow_chunks` off the verdict. Two means it asked `count()` again for the same number.
    assert active.count_calls == 1 and shadow.count_calls == 1, (
        "_parity re-read count() instead of using the verdict's active_chunks and shadow_chunks"
    )


def test_parity_still_reads_the_per_source_counts_the_verdict_does_not_carry(cgp) -> None:
    source = "s3://corpus/one.rst"
    one = _digest("one")
    active = _StubStore({source: one}, {source: 2})
    shadow = _StubStore({source: one}, {source: 3})

    got = cgp._parity(active, shadow, 1)

    assert got["controls"]["sources_rechunked"] == 1, got["controls"]
    assert got["content_parity_holds"] is False
    # Twice per store on purpose: once for the validator's comparison, once for the artifact's
    # per-source evidence. This is the one later read the fix leaves in place.
    assert active.chunk_count_calls == 2 and shadow.chunk_count_calls == 2


def test_parity_reports_host_facts_from_the_verdicts_catalog_read(cgp) -> None:
    source = "s3://corpus/one.rst"
    one = _digest("one")
    active = _StubStore({source: one}, {source: 1}, indexes_valid=False)
    shadow = _StubStore({source: one}, {source: 1}, rls_enabled=False)

    got = cgp._parity(active, shadow, 1)

    assert got["content_parity_holds"] is True
    assert got["rls_enabled"] is False
    assert got["indexes_valid"] is False
    assert got["valid"] is False, got["failures"]
    assert active.readiness_calls == 0 and shadow.readiness_calls == 0, (
        "_parity re-read readiness_facts instead of using the verdict's catalog facts"
    )


def test_self_comparison_on_one_stub_store_stays_parity_holding(cgp) -> None:
    source = "s3://corpus/one.rst"
    store = _StubStore({source: _digest("one")}, {source: 3})

    got = cgp._parity(store, store, 1)

    assert got["content_parity_holds"] is True
    assert got["controls"]["coverage_ok"] is True
    assert got["controls"]["hashes_all_sha256"] is True
    # Once per store ARGUMENT, and `_parity` adds none: the validator asks the same object twice.
    assert store.raw_hash_calls == 2
    assert store.readiness_calls == 0
