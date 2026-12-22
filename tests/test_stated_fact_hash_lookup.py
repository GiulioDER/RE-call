"""Checking a stated fact reads the content hashes of the memos the facts name, not the whole corpus.

Invariant: a stated fact is current while its memo is served with the content its card recorded, so a
read of the ledger needs those memos' hashes only. The failure caught: each read loaded the hash of
every source the tenant or served generation holds, so its cost followed the corpus (A07.6 PERF-001).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from recall.application.provenance import current_facts_memory
from recall.lite import LiteStore
from recall.store import PgVectorStore
from tests.test_stated_facts import DOOR, folder, memo, reconcile, refreshed, store  # noqa: F401  # fixtures
from tests.test_stated_facts_postgres import MEMOS, _no_cache, body, manager, promote, served, uri  # noqa: F401  # fixtures


def _watched(monkeypatch: pytest.MonkeyPatch, owner: type) -> list[list[str]]:
    """The sources each hash lookup names; the lookup of every source fails the read."""
    asked: list[list[str]] = []
    real = owner.source_raw_hashes_for

    def every_source(self: object) -> dict[str, str]:
        raise AssertionError("the read loaded the hash of every source")

    def named(self: object, sources: Sequence[str]) -> dict[str, str]:
        asked.append(sorted(sources))
        return real(self, sources)

    monkeypatch.setattr(owner, "source_raw_hashes", every_source)
    monkeypatch.setattr(owner, "source_raw_hashes_for", named)
    return asked


def _read(opened: Any) -> tuple[list[str], object]:
    out: Any = current_facts_memory(opened)
    return sorted(str(item["fact"]["object"]) for item in out["facts"]), out["served_state"]


def test_a_lite_read_asks_for_the_stating_memos_hashes_only(
    store: LiteStore, folder: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811  # the imported fixtures
) -> None:
    """red_proofs.toml#stated-hash-lookup-reads-every-source"""
    door = memo(folder, "door.md", facts=[DOOR])
    refreshed(store, folder)
    reconcile(store, folder)
    assert len(store.source_raw_hashes()) > 1, "the scenario needs memos that state nothing"
    asked = _watched(monkeypatch, LiteStore)
    assert _read(store) == (["4512"], "ok")
    assert [[Path(source).name for source in sources] for sources in asked] == [[door.name]]


def test_a_generation_read_asks_for_the_stating_memos_hashes_only(
    manager: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811  # the imported fixture
) -> None:
    """red_proofs.toml#stated-hash-lookup-reads-every-source"""
    from recall.generation_store import GenerationStore

    monkeypatch.setenv("RECALL_STATED_FACT_SOURCES", uri(manager, "memory"))
    promote(manager, MEMOS, "corpus-v1")
    asked = _watched(monkeypatch, GenerationStore)
    with served(manager) as opened:
        assert _read(opened) == (["4512"], "ok")
    assert asked == [[f"{uri(manager, 'memory')}/door.md"]]


def test_the_named_lookup_agrees_with_the_whole_one_on_a_lite_store(
    store: LiteStore, folder: Path  # noqa: F811  # the imported fixtures
) -> None:
    """red_proofs.toml#stated-hash-lookup-lite-unfiltered"""
    refreshed(store, folder)
    whole = store.source_raw_hashes()
    wanted = sorted(whole)[:2]
    assert len(whole) > 2 and all(whole.values())
    assert store.source_raw_hashes_for([*wanted, "absent.md"]) == {name: whole[name] for name in wanted}
    assert store.source_raw_hashes_for([]) == {}


def test_the_named_lookup_agrees_with_the_whole_one_on_the_legacy_table(
    make_store: Callable[[int], PgVectorStore], tmp_path: Path
) -> None:
    """Two tenants hold the same source with different content, and each is answered its own.
    red_proofs.toml#stated-hash-lookup-legacy-crosses-tenants
    red_proofs.toml#stated-hash-lookup-legacy-unfiltered"""
    from recall.index import Indexer
    from tests.test_generations import _Embedder

    for name in ("door", "gate", "notes"):
        (tmp_path / f"{name}.md").write_bytes(body(text=f"About the {name}."))
    opened = make_store(64)
    tenants = [f"hashes-{uuid.uuid4().hex[:8]}" for _ in range(2)]
    whole: list[dict[str, str]] = []
    for tenant in tenants:
        opened._tenant = tenant
        (tmp_path / "door.md").write_bytes(body(text=f"The door, as {tenant} knows it."))
        Indexer(opened, _Embedder(1)).index_path(tmp_path)
        whole.append(opened.source_raw_hashes())
    door = next(source for source in whole[0] if source.endswith("door.md"))
    assert len(whole[0]) == 3 and whole[0][door] != whole[1][door]
    for tenant, hashes in zip(tenants, whole, strict=True):
        opened._tenant = tenant
        assert opened.source_raw_hashes_for([door, "absent.md"]) == {door: hashes[door]}
    assert opened.source_raw_hashes_for([]) == {}


def test_the_named_lookup_reads_the_pinned_generation_only(manager: Any) -> None:  # noqa: F811  # the imported fixture
    """Two retained generations hold `door.md` with different content, and each pin gets its own.
    red_proofs.toml#stated-hash-lookup-generation-unfiltered
    red_proofs.toml#stated-hash-lookup-generation-unscoped"""
    door = f"{uri(manager, 'memory')}/door.md"
    edited = {**MEMOS, "memory/door.md": body([{**DOOR, "object": "9001"}])}
    generations = [promote(manager, edited, "corpus-v1"), promote(manager, MEMOS, "corpus-v2")]
    seen = set()
    with served(manager) as opened:
        for generation in generations:
            with opened.pin_generation(generation):
                whole = opened.source_raw_hashes()
                assert len(whole) == 2
                assert opened.source_raw_hashes_for([door, "absent.md"]) == {door: whole[door]}
                seen.add(whole[door])
        assert opened.source_raw_hashes_for([]) == {}
    assert len(seen) == 2, "the scenario needs two contents of one source"
