"""Characterization of `recall_mcp.indexing._index_memory_unlocked`, step by step.

Each test drives the MCP indexing boundary through one refusal or one part of its receipt, with a
store and an indexer that touch no database, and records what a caller observes: the exception
type and its exact message, the arguments the indexer was built and called with, the measured
counts, and the receipt text. The expected values were taken from the function before it was
split into its steps, so the split is held to the same observable behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

import recall.stated_facts
import recall_mcp.indexing as indexing
import recall.memory_lifecycle
from recall.embeddings import HashingEmbedder
from recall.index import IndexStats
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.store_sources import SourceCatalogMixin
from recall.supersession import SupersessionGraph, resolve_supersession_graph
from recall_mcp.indexing import IndexPreflightError, _index_memory_unlocked
from recall.application.models import AmbiguousReference


class _Store:
    """A legacy (not lite) store the fake indexer never writes to."""

    tenant = "reader"

    def held_supersessions(self) -> list[Any]:
        return []


def _store() -> Any:
    return _Store()


@dataclass
class _Stated:
    enabled: bool = True

    def summary(self) -> str:
        return "2 stated, 0 malformed"


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("RECALL_EMBED_CACHE", "off")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.md").write_text("alpha memo", encoding="utf-8")
    (tmp_path / "notes" / "b.md").write_text("bravo memo text", encoding="utf-8")
    return tmp_path


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Replace the indexer, the stated facts reconciliation and the ambiguity check; record calls."""
    recorded: list[tuple[str, Any]] = []

    class _Indexer:
        def __init__(self, store: object, embedder: object, **kwargs: Any) -> None:
            recorded.append(("init", {k: kwargs[k] for k in ("shadow", "indexed_via", "env")}))

        def index_path(self, target: Path, *, files: list[Path], key_root: Path | None) -> IndexStats:
            recorded.append(("index_path", (target, sorted(f.name for f in files), key_root)))
            return IndexStats(files=2, chunks=5, skipped=1, deleted=3)

        def _index_path(self, target: Path, *, files: list[Path], key_root: Path | None) -> IndexStats:
            recorded.append(("_index_path", (target, sorted(f.name for f in files), key_root)))
            return IndexStats(files=2, chunks=5)

    def reconcile(store: object, *, write_env: object) -> _Stated:
        recorded.append(("reconcile", write_env is not None))
        return _Stated()

    monkeypatch.setattr(indexing, "Indexer", _Indexer)
    monkeypatch.setattr(recall.stated_facts, "reconcile_stated_facts", reconcile)
    return recorded


def _refusal(*args: Any, **kwargs: Any) -> BaseException:
    try:
        _index_memory_unlocked(*args, **kwargs)
    except BaseException as exc:  # noqa: BLE001 (the test records whichever exception escapes)
        return exc
    raise AssertionError("the request was not refused")


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (
            {"RECALL_INDEX_MODE": "generation"},
            "legacy filesystem indexing is disabled on the generation route; build an immutable "
            "manifest and use generation build",
        ),
        ({"RECALL_ENV": "staging"}, "RECALL_ENV='staging' is invalid; expected development or production"),
    ],
    ids=["generation-route", "bad-environment"],
)
def test_the_route_refuses_before_anything_is_read(root: Path, extra: dict[str, str], expected: str) -> None:
    """red_proofs.toml#index-memory-step-route-refusal"""
    exc = _refusal(_store(), HashingEmbedder(dim=8), str(root / "notes"), env={"RECALL_INDEX_ROOT": str(root), **extra})
    assert type(exc) is IndexPreflightError
    assert str(exc) == expected


def test_a_missing_target_is_refused_by_name(root: Path) -> None:
    """red_proofs.toml#index-memory-step-missing-target"""
    missing = str(root / "notes" / "gone.md")
    exc = _refusal(_store(), HashingEmbedder(dim=8), missing, env={"RECALL_INDEX_ROOT": str(root)})
    assert type(exc) is IndexPreflightError
    assert str(exc) == f"path not found: {missing!r}"


def test_a_policy_index_refuses_staged_uploads_and_a_missing_context(root: Path) -> None:
    """red_proofs.toml#index-memory-step-policy-preflight"""
    staged = root / "uploads" / "reader" / "pkg"
    staged.mkdir(parents=True)
    (staged / "c.md").write_text("charlie", encoding="utf-8")
    policy = SourceSecurityPolicy((SourceRule("notes", purposes=frozenset({"indexing"})),))
    env = {"RECALL_INDEX_ROOT": str(root)}

    uploads = _refusal(_store(), HashingEmbedder(dim=8), str(staged), env=env, security_policy=policy)
    no_context = _refusal(_store(), HashingEmbedder(dim=8), str(root / "notes"), env=env, security_policy=policy)

    assert (type(uploads), str(uploads)) == (
        IndexPreflightError, "staged uploads must be indexed through recall_ingest",
    )
    assert (type(no_context), str(no_context)) == (
        IndexPreflightError, "security_context is required when security_policy is configured",
    )


def test_a_policy_index_keys_names_to_the_root_and_skips_the_ambiguity_check(
    root: Path, calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#index-memory-step-policy-skips-ambiguity"""
    checked: list[object] = []

    def record(store: object, **_kwargs: object) -> list[AmbiguousReference]:
        checked.append(store)
        return []

    monkeypatch.setattr(recall.memory_lifecycle, "ambiguous_references", record)
    policy = SourceSecurityPolicy((SourceRule("notes", purposes=frozenset({"indexing"})),))
    context = AccessContext("reader", "reader", purpose="indexing")

    result = _index_memory_unlocked(
        _store(), HashingEmbedder(dim=8), str(root / "notes"),
        env={"RECALL_INDEX_ROOT": str(root)}, security_policy=policy, security_context=context,
    )

    assert calls[1] == ("index_path", (root.resolve() / "notes", ["a.md", "b.md"], root.resolve()))
    assert checked == []
    assert result.ambiguous_references == []


def test_shadow_indexing_needs_all_three_parts(root: Path, calls: list[tuple[str, Any]]) -> None:
    """red_proofs.toml#index-memory-step-shadow-parts"""
    exc = _refusal(
        _store(), HashingEmbedder(dim=8), str(root / "notes"),
        env={"RECALL_INDEX_ROOT": str(root)}, shadow_store=_store(),
    )
    assert type(exc) is ValueError
    assert str(exc) == "shadow indexing requires store, embedder, and control plane"
    assert calls == []


def test_a_namespaced_publication_needs_a_staged_directory(root: Path) -> None:
    """red_proofs.toml#index-memory-step-namespace-directory"""
    exc = _refusal(
        _store(), HashingEmbedder(dim=8), str(root / "notes" / "a.md"),
        env={"RECALL_INDEX_ROOT": str(root)}, _publication_namespace="ns",
    )
    assert type(exc) is IndexPreflightError
    assert str(exc) == "namespaced uploads require a staged directory"


def test_the_receipt_reports_each_count_and_a_failed_ambiguity_check(
    root: Path, calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#index-memory-step-receipt"""
    def broken(store: object, **_kwargs: object) -> list[AmbiguousReference]:
        raise RuntimeError("the store went away")

    monkeypatch.setattr(recall.memory_lifecycle, "ambiguous_references", broken)
    measured: list[tuple[int, int]] = []

    result = _index_memory_unlocked(
        _store(), HashingEmbedder(dim=8), str(root / "notes"),
        on_measured=lambda files, size: measured.append((files, size)),
        env={"RECALL_INDEX_ROOT": str(root)},
    )

    assert measured == [(2, 25)]
    assert calls[0] == ("init", {"shadow": None, "indexed_via": "recall_index", "env": {"RECALL_INDEX_ROOT": str(root)}})
    assert calls[1] == ("index_path", (root.resolve() / "notes", ["a.md", "b.md"], None))
    assert calls[2] == ("reconcile", True)
    assert (result.files, result.chunks, result.skipped, result.deleted) == (2, 5, 1, 3)
    assert result.message == (
        "Indexed 5 chunk(s) from 2 file(s) into memory."
        " 1 file(s) were unchanged and not re-embedded."
        " Pruned 3 source(s) whose files are gone from disk."
        " Stated facts: 2 stated, 0 malformed."
        " Supersedes references were not checked (RuntimeError)."
    )
    assert result.ambiguous_references == []


def test_the_receipt_counts_ambiguous_references(
    root: Path, calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#index-memory-step-ambiguous-count"""
    found = [AmbiguousReference(memo="a.md", reference="old"), AmbiguousReference(memo="b.md", reference="old")]
    monkeypatch.setattr(recall.memory_lifecycle, "ambiguous_references", lambda store, **_kwargs: found)

    result = _index_memory_unlocked(
        _store(), HashingEmbedder(dim=8), str(root / "notes"), env={"RECALL_INDEX_ROOT": str(root)},
    )

    assert result.message.endswith(
        " Stated facts: 2 stated, 0 malformed."
        " 2 supersedes reference(s) name more than one memo; rewrite each with the folder of the memo meant."
    )
    assert result.ambiguous_references == found


def test_an_unchanged_index_receipt_reads_the_held_catalog_once(calls: list[tuple[str, Any]]) -> None:
    """red_proofs.toml#index-memory-step-held-catalog-once"""
    source = "file:///m/new.md"
    graph = resolve_supersession_graph([
        ("a/old.md", None, None, "file:///m/a/old.md"),
        ("b/old.md", None, None, "file:///m/b/old.md"),
        ("new.md", None, None, source),
    ])
    connection = Mock()
    connection.execute.return_value.fetchall.return_value = [
        (source, {"file": "new.md", "supersedes_held": "old"}),
    ]

    class CatalogStore(SourceCatalogMixin):
        _SOURCE_COL = "source"
        _table = "chunks"
        _tenant = "reader"

        def _with_retry(self, operation: Any) -> Any:
            return operation(connection)

        def _row_scope_args(self, alias: str = "") -> tuple[str, tuple[Any, ...]]:
            return "", ()

        def supersession_graph(self) -> SupersessionGraph:
            return graph

    store: Any = CatalogStore()
    result = indexing._index_receipt(store, HashingEmbedder(dim=8), {}, IndexStats(0, 0, skipped=2), None)

    assert result.ambiguous_references == [AmbiguousReference(memo="new.md", reference="old")]
    assert "1 source(s) declare supersedes and wait for a person's approval" in result.message
    assert connection.execute.call_count == 1


def test_a_failed_approval_check_does_not_fail_a_committed_index(
    root: Path, calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#supersession-hold-receipt-fails-a-committed-index"""
    monkeypatch.setattr(recall.memory_lifecycle, "ambiguous_references", lambda store, **_kwargs: [])

    def broken(self: object) -> list[Any]:
        raise RuntimeError("the store went away")

    monkeypatch.setattr(_Store, "held_supersessions", broken)
    result = failure = None
    try:
        result = _index_memory_unlocked(
            _store(), HashingEmbedder(dim=8), str(root / "notes"), env={"RECALL_INDEX_ROOT": str(root)},
        )
    except RuntimeError as exc:
        failure = exc
    assert failure is None and result is not None, "an index that committed was reported as failed"
    assert " Supersedes references were not checked (RuntimeError)." in result.message


def test_a_malformed_budget_and_a_failed_walk_are_refused(root: Path) -> None:
    """red_proofs.toml#index-memory-step-measure-refusals"""
    def unreadable(target: Path) -> list[Path]:
        raise PermissionError("the walk was denied")

    budget = _refusal(
        _store(), HashingEmbedder(dim=8), str(root / "notes"),
        env={"RECALL_INDEX_ROOT": str(root), "RECALL_INDEX_MAX_FILES": "many"},
    )
    walk = _refusal(
        _store(), HashingEmbedder(dim=8), str(root / "notes"),
        env={"RECALL_INDEX_ROOT": str(root)}, candidate_files_fn=unreadable,
    )

    assert (type(budget), str(budget)) == (
        IndexPreflightError, "RECALL_INDEX_MAX_FILES must be a whole number, got 'many'",
    )
    assert (type(walk), str(walk)) == (IndexPreflightError, "the walk was denied")


def test_a_caller_walk_and_a_whole_shadow_reach_the_indexer(
    root: Path, calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#index-memory-step-shadow-and-walk"""
    monkeypatch.setattr(recall.memory_lifecycle, "ambiguous_references", lambda store, **_kwargs: [])
    shadow_store, shadow_embedder = _store(), HashingEmbedder(dim=8)
    control_plane: Any = object()
    asked: list[tuple[Path, ...]] = []

    def walk(target: Path, *args: str) -> list[Path]:
        asked.append((target, *map(Path, args)))
        return [target / "b.md"]

    _index_memory_unlocked(
        _store(), HashingEmbedder(dim=8), str(root / "notes"),
        env={"RECALL_INDEX_ROOT": str(root)}, candidate_files_fn=walk, glob="*.md",
        shadow_store=shadow_store, shadow_embedder=shadow_embedder, control_plane=control_plane,
    )

    assert asked == [(root.resolve() / "notes", Path("*.md"))]
    assert calls[1] == ("index_path", (root.resolve() / "notes", ["b.md"], None))
    shadow = calls[0][1]["shadow"]
    assert (shadow.store, shadow.embedder, shadow.control_plane) == (
        shadow_store, shadow_embedder, control_plane,
    )
    assert (shadow.context_policy.mode, shadow.context_policy.version) == ("none", "v1")
