"""Characterization of `GenerationManager.build`: what every step leaves behind, in order.

Each test drives the public `build` through one branch of its loop (reuse, embedding, empty,
tombstoned, a context group taken back and encoded whole) or stops it at one step, and records
what a caller and the database can observe: the progress events with their counters, the
`BuildStats`, the validation summary, the rows written and the fingerprints stamped on them, and
the cleanup after a failure. The expected values were taken from the build before it was split
into its steps, so the split is held to the same observable behaviour.
"""

from __future__ import annotations

import hashlib
from dataclasses import astuple, replace

import psycopg
import pytest

from recall import generation_build_execution
from recall.cache import text_digest
from recall.generation_types import GenerationError, _StepPrecondition
from recall.generation_validation import SUPERSESSION_HOLD_REVISION
from recall.generations import GenerationManager
from recall.lineage import GenerationState, IndexManifestV1, ManifestObjectV1
from recall.manifest import S3Allowlist, S3ObjectReader
from recall.supersession_hold import _BUMP_REVISION_SQL
from recall.supersession_records import pg_record_revision
from tests.conftest import TEST_DSN, _db_available, db_unreachable_reason, requires_db
from tests.test_generations import _S3, _ContextGroupEmbedder, _Embedder, _pipeline


def _chunker(text: str) -> list[str]:
    return [] if text.startswith("EMPTY") else [text]


def _cleanup(tenant: str) -> None:
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        for table in (
            "recall_source_tombstones", "recall_audit_events", "recall_ingest_jobs",
            "recall_tenant_state", "recall_generations", "chunks",
            "recall_supersession_revisions",
        ):
            conn.execute(f"DELETE FROM {table} WHERE tenant_id = %s", (tenant,))


@pytest.fixture
def fixed_manager(request):
    """A manager on a tenant of its own; the corpus URIs do not name it, so fingerprints repeat."""
    if not _db_available():
        pytest.skip(db_unreachable_reason())
    tenant = "gen-steps-" + hashlib.sha256(request.node.name.encode()).hexdigest()[:10]
    _cleanup(tenant)
    yield GenerationManager(TEST_DSN, tenant, actor="pytest", environment="test")
    _cleanup(tenant)


def _corpus(tenant: str, bodies: dict[str, bytes], groups: dict[str, str] | None = None):
    objects = tuple(
        ManifestObjectV1(
            f"s3://approved/corpora/steps/{name}.md", "v1", "text/markdown",
            len(body), hashlib.sha256(body).hexdigest(),
            (f"s3://approved/corpora/steps/{groups[name]}" if groups and name in groups else None),
        )
        for name, body in bodies.items()
    )
    reader = S3ObjectReader(
        _S3({("approved", f"corpora/steps/{name}.md", "v1"): body for name, body in bodies.items()}),
        S3Allowlist.parse("approved/corpora/"),
    )
    return IndexManifestV1(tenant, "steps-v1", objects), reader


class _Trace:
    """A progress sink that keeps every event with its counters, in order."""

    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.plan = None

    def planned(self, plan) -> None:
        self.plan = plan
        self.events.append(("planned", plan.total, plan.reusable, plan.full_re_embed))

    def update(self, counters, *, stage, current=None) -> None:
        name = None if current is None else current.rsplit("/", 1)[-1]
        self.events.append(("update", stage, name, astuple(counters)[:7]))

    def finished(self, counters) -> None:
        self.events.append(("finished", astuple(counters)[:7]))


def _rows(manager: GenerationManager, generation_id: str) -> list[tuple]:
    """Each chunk row as (file, text, first coordinate, group fingerprint, whether it was reused)."""
    with manager._connect() as conn:
        rows = conn.execute(
            "SELECT source_uri, text, embedding::real[], metadata FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s ORDER BY source_uri, text",
            (manager.tenant_id, generation_id),
        ).fetchall()
    return [
        (
            uri.rsplit("/", 1)[-1], text, vector[0], metadata.get("context_group_fingerprint"),
            "reused_from_generation" in metadata,
        )
        for uri, text, vector, metadata in rows
    ]


def _summary(manager: GenerationManager, generation_id: str) -> dict:
    with manager._connect() as conn:
        summary = conn.execute(
            "SELECT validation_summary FROM recall_generations WHERE tenant_id = %s AND generation_id = %s",
            (manager.tenant_id, generation_id),
        ).fetchone()[0]
    summary["indexed_sources"] = [uri.rsplit("/", 1)[-1] for uri in summary["indexed_sources"]]
    return summary


@requires_db
def test_an_ungrouped_build_takes_each_branch_in_manifest_order(fixed_manager, monkeypatch, tmp_path) -> None:
    """Reused, embedded, empty and tombstoned sources: events, counters, stats and summary.

    Red proofs: `red_proofs.toml#generation-build-step-counters-follow-each-branch`,
    `red_proofs.toml#generation-build-step-hold-revision-recorded`.
    """
    manager = fixed_manager
    monkeypatch.setenv("RECALL_EMBED_CACHE", str(tmp_path / "emb.sqlite"))
    pipeline = _pipeline("model-a")
    first_manifest, first_reader = _corpus(manager.tenant_id, {"a": b"kept body", "d": b"forgotten body"})
    first = manager.create(first_manifest, pipeline)
    manager.build(first.generation_id, first_reader, _Embedder(1), _chunker)
    manager.validate(first.generation_id)
    manager.promote(first.generation_id, unsafe_development=True)
    manager.forget(first_manifest.objects[1].uri)

    manifest, reader = _corpus(
        manager.tenant_id,
        {"a": b"kept body", "b": b"new body", "c": b"EMPTY body", "d": b"forgotten body"},
    )
    second = manager.create(manifest, pipeline)
    with manager._connect() as conn:
        conn.execute(_BUMP_REVISION_SQL, (manager.tenant_id,))
    trace = _Trace()
    embedder = _Embedder(2)
    stats = manager.build(second.generation_id, reader, embedder, _chunker, progress=trace)

    assert astuple(stats)[1:] == (4, 2, 1, 1, 1, 1)
    assert embedder.calls == 1
    assert trace.events == [
        ("planned", 4, 1, False),
        ("update", "reading", "a.md", (4, 0, 0, 0, 0, 0, 0)),
        ("update", "reading", "b.md", (4, 1, 1, 0, 0, 0, 1)),
        ("update", "embedding", "b.md", (4, 1, 1, 0, 0, 0, 1)),
        ("update", "reading", "c.md", (4, 2, 1, 1, 0, 0, 2)),
        ("update", "reading", "d.md", (4, 3, 1, 1, 1, 0, 2)),
        ("update", "building semantic graph", None, (4, 4, 1, 1, 1, 1, 2)),
        ("finished", (4, 4, 1, 1, 1, 1, 2)),
    ]
    summary = _summary(manager, second.generation_id)
    assert {key: summary[key] for key in (
        "objects", "chunks", "reused_objects", "reused_chunks", "tombstoned_objects",
        "empty_objects", "indexed_sources",
    )} == {
        "objects": 4, "chunks": 2, "reused_objects": 1, "reused_chunks": 1,
        "tombstoned_objects": 1, "empty_objects": 1, "indexed_sources": ["a.md", "b.md"],
    }
    assert set(summary) == {
        "objects", "chunks", "reused_objects", "reused_chunks", "tombstoned_objects",
        "empty_objects", "indexed_sources", "semantic_graph", "dependency_projection",
        SUPERSESSION_HOLD_REVISION,
    }
    with manager._connect() as conn:
        revision = pg_record_revision(conn, manager.tenant_id)
    assert revision > 0
    assert type(summary[SUPERSESSION_HOLD_REVISION]) is int
    assert summary[SUPERSESSION_HOLD_REVISION] == revision
    rows = _rows(manager, second.generation_id)
    assert [(row[0], row[1], row[2], row[4]) for row in rows] == [
        ("a.md", "kept body", 1.0, True),
        ("b.md", "new body", 2.0, False),
    ]
    assert manager.get(second.generation_id).state == GenerationState.VALIDATING


@requires_db
def test_a_group_member_that_cannot_be_reused_takes_its_siblings_back(fixed_manager) -> None:
    """Reused members are withdrawn when a sibling cannot be reused, then the group is encoded whole.

    The first generation's rows for `c` are made unreusable (their `file` moved), so `a` and `b`
    are copied, then deleted and queued again once `c` is read, and the three are encoded in
    manifest order in one call; `z`, alone in its group, stays reused.

    The group fingerprints stamped on the rows are held byte for byte to the values the unsplit
    build produced for the same inputs.

    Red proof: `red_proofs.toml#generation-build-step-group-taken-back-whole`.
    """
    manager = fixed_manager
    pipeline = _pipeline("model-a")
    groups = {"a": "g", "b": "g", "c": "g", "z": "h"}
    first_manifest, first_reader = _corpus(
        manager.tenant_id,
        {"a": b"alpha", "b": b"beta", "c": b"gamma", "z": b"zeta"},
        groups,
    )
    first = manager.create(first_manifest, pipeline)
    manager.build(first.generation_id, first_reader, _ContextGroupEmbedder(), _chunker)
    manager.validate(first.generation_id)
    manager.promote(first.generation_id, unsafe_development=True)
    with manager._connect() as conn:
        conn.execute(
            "UPDATE recall_chunks_v1 SET metadata = metadata || '{\"file\": \"elsewhere.md\"}' "
            "WHERE tenant_id = %s AND generation_id = %s AND source_uri = %s",
            (manager.tenant_id, first.generation_id, first_manifest.objects[2].uri),
        )

    manifest, reader = first_manifest, first_reader
    second = manager.create(manifest, pipeline)
    trace = _Trace()
    embedder = _ContextGroupEmbedder()
    stats = manager.build(second.generation_id, reader, embedder, _chunker, progress=trace)

    assert astuple(stats)[1:] == (4, 4, 1, 1, 0, 0)
    assert embedder.groups == [[["alpha", "beta", "gamma"]]]
    assert trace.events == [
        ("planned", 4, 4, False),
        ("update", "reading", "a.md", (4, 0, 0, 0, 0, 0, 0)),
        ("update", "reading", "b.md", (4, 1, 1, 0, 0, 0, 1)),
        ("update", "reading", "c.md", (4, 2, 2, 0, 0, 0, 2)),
        ("update", "reading", "z.md", (4, 3, 0, 0, 0, 0, 0)),
        ("update", "reading", "a.md", (4, 0, 1, 0, 0, 0, 1)),
        ("update", "reading", "b.md", (4, 1, 1, 0, 0, 0, 1)),
        ("update", "embedding context group 1/1", "g", (4, 4, 1, 0, 0, 0, 1)),
        ("update", "building semantic graph", None, (4, 4, 1, 3, 0, 0, 4)),
        ("finished", (4, 4, 1, 3, 0, 0, 4)),
    ]
    assert _rows(manager, second.generation_id) == [
        ("a.md", "alpha", 3.0, "56c91dbf9a080fd705ca39cb0be941e5e39cbafbce72c58413a86af35d79e489", False),
        ("b.md", "beta", 3.0, "56c91dbf9a080fd705ca39cb0be941e5e39cbafbce72c58413a86af35d79e489", False),
        ("c.md", "gamma", 3.0, "56c91dbf9a080fd705ca39cb0be941e5e39cbafbce72c58413a86af35d79e489", False),
        ("z.md", "zeta", 1.0, "fe4ef1d1ef16ac230090d2d71a594f7818f86ae5efa3d930fdc1c6f7046cb998", True),
    ]
    assert _summary(manager, second.generation_id)["indexed_sources"] == ["a.md", "b.md", "c.md", "z.md"]


class _ClosingCache:
    """A cache double that records what the build asks of it."""

    def __init__(self) -> None:
        self.hits = self.misses = 0
        self.closed = False
        self.erased: set[str] = set()

    def get_many(self, keys, *, texts=None):
        self.misses += len(keys)
        return {}

    def put_many(self, pairs, *, texts=None):
        return None

    def erase_digests(self, digests):
        self.erased |= set(digests)

    def close(self):
        self.closed = True


class _Stop(RuntimeError):
    pass


@requires_db
@pytest.mark.parametrize(
    "step", ["reading", "embedding", "group encoding", "semantic graph", "mark validating"],
)
def test_a_failure_at_each_step_fails_the_generation_and_releases_the_cache(
    fixed_manager, monkeypatch, step,
) -> None:
    """Whatever step raises, the generation ends FAILED with that error and the cache is closed.

    Only an embedding failure leaves digests to erase: they are the source's texts.

    Red proof: `red_proofs.toml#generation-build-step-failure-cleanup`.
    """
    manager = fixed_manager
    cache = _ClosingCache()
    monkeypatch.setattr(generation_build_execution, "open_default_cache", lambda: cache)
    grouped = step == "group encoding"
    manifest, reader = _corpus(
        manager.tenant_id, {"a": b"alpha", "b": b"beta"}, {"a": "g", "b": "g"} if grouped else None,
    )
    embedder = _ContextGroupEmbedder() if grouped else _Embedder(1)

    def stop(*args, **kwargs):
        raise _Stop(step)

    if step == "reading":
        monkeypatch.setattr(reader, "fetch", stop)
    elif step == "embedding":
        monkeypatch.setattr(embedder, "embed", stop)
    elif step == "group encoding":
        monkeypatch.setattr(embedder, "embed_document_groups", stop)
    elif step == "semantic graph":
        monkeypatch.setattr(manager, "_build_semantic_graph", stop)
    else:
        monkeypatch.setattr(manager, "_mark_validating", stop)
    generation = manager.create(manifest, _pipeline("model-a"))

    with pytest.raises(_Stop):
        manager.build(generation.generation_id, reader, embedder, _chunker)

    record = manager.get(generation.generation_id)
    assert record.state == GenerationState.FAILED
    assert step in (record.failure_reason or "")
    assert cache.closed
    assert cache.erased == ({text_digest("alpha")} if step == "embedding" else set())


@requires_db
def test_a_generation_that_is_not_building_is_refused_and_left_as_it_was(fixed_manager, monkeypatch) -> None:
    """The state precondition raises before anything is read, and does not fail the generation.

    Red proof: `red_proofs.toml#generation-build-step-precondition-leaves-state`.
    """
    manager = fixed_manager
    cache = _ClosingCache()
    monkeypatch.setattr(generation_build_execution, "open_default_cache", lambda: cache)
    manifest, reader = _corpus(manager.tenant_id, {"a": b"alpha"})
    generation = manager.create(manifest, _pipeline("model-a"))
    manager.build(generation.generation_id, reader, _Embedder(1), _chunker)
    embedder = _Embedder(1)

    with pytest.raises(_StepPrecondition):
        manager.build(generation.generation_id, reader, embedder, _chunker)

    assert manager.get(generation.generation_id).state == GenerationState.VALIDATING
    assert embedder.calls == 0
    assert cache.closed


@requires_db
def test_a_group_whose_corpus_changed_before_encoding_is_refused(fixed_manager, monkeypatch) -> None:
    """The fingerprint check before each group raises GenerationError and fails the generation.

    Red proof: `red_proofs.toml#generation-build-step-group-refuses-moved-corpus`.
    """
    manager = fixed_manager
    manifest, reader = _corpus(manager.tenant_id, {"a": b"alpha", "b": b"beta"}, {"a": "g", "b": "g"})
    generation = manager.create(manifest, _pipeline("model-a"))
    original = manager._require_generation
    calls = 0

    def moved(conn, generation_id, **kwargs):
        nonlocal calls
        calls += 1
        record = original(conn, generation_id, **kwargs)
        return record if calls == 1 else replace(record, corpus_fingerprint="moved")

    monkeypatch.setattr(manager, "_require_generation", moved)
    embedder = _ContextGroupEmbedder()
    with pytest.raises(GenerationError, match="corpus changed during grouped build"):
        manager.build(generation.generation_id, reader, embedder, _chunker)
    assert embedder.groups == []
    assert manager.get(generation.generation_id).state == GenerationState.FAILED
