from __future__ import annotations

import hashlib
import gc
import time
import re
import threading
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from io import BytesIO

import psycopg
import pytest

from recall.chunk_records import FORGET_SOURCE_ALIASES
from recall.derived_block import DerivedEntry, render_derived_block
from recall.generations import (
    manifest_relative_paths,
    GenerationError,
    GenerationManager,
    InvalidGenerationTransition,
    NoActiveGeneration,
    UnsafePromotion,
    _body_rule_changed,
)
from psycopg.pq import TransactionStatus

from recall.generation_store import GenerationStore, ImmutableGenerationError
from recall.cli import main as cli_main
from recall.lineage import (
    ChunkerIdentity,
    EmbedderIdentity,
    GenerationState,
    IndexManifestV1,
    ManifestObjectV1,
    PipelineIdentity,
    UnverifiedPipelineError,
)
from recall.manifest import ManifestVerificationError, S3Allowlist, S3ObjectReader
from recall.memory_lifecycle import forget_memory
from recall.source_status import source_status
from tests.conftest import TEST_DSN, db_unreachable_reason, requires_db, _db_available


class _S3:
    def __init__(self, objects: dict[tuple[str, str, str], bytes]) -> None:
        self.objects = objects

    def get_object(self, **kwargs):
        key = (kwargs["Bucket"], kwargs["Key"], kwargs["VersionId"])
        data = self.objects[key]
        return {
            "Body": BytesIO(data),
            "ContentLength": len(data),
            "VersionId": kwargs["VersionId"],
        }


class _Embedder:
    def __init__(self, salt: int, model: str = "model-a", dim: int = 64) -> None:
        self.salt = salt
        self.model = model
        self._dim = dim
        self.calls = 0

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return self.model

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [
            [float((index + self.salt) % 7) for index in range(self._dim)] for _ in texts
        ]


def _pipeline(
    model: str, *, overlap: int = 80, fts_language: str = "english"
) -> PipelineIdentity:
    return PipelineIdentity(
        EmbedderIdentity("fixture", model, 64, revision=f"{model}-commit"),
        ChunkerIdentity(
            "paragraph-pack", 1, {"max_chars": 800, "overlap": overlap}
        ),
        fts_configuration={"language": fts_language, "schema_version": 1},
    )


def _manifest(
    tenant: str,
    data: bytes,
    *,
    version: str = "object-v1",
    corpus_version: str = "corpus-v1",
) -> IndexManifestV1:
    """A one-object manifest.

    ⛔ `version` is the OBJECT's `version_id`; `corpus_version` is the manifest-level field. They
    are separate parameters because conflating them made a test vacuous: it stamped `version=` and
    asserted on a filter that reads `corpus_version`, so both generations carried the default and
    the filter's result was empty by construction. The assertion then held against a filter that
    returned nothing at all, which is exactly the mutation that disables the reclaim.
    """
    return IndexManifestV1(
        tenant,
        corpus_version,
        (
            ManifestObjectV1(
                f"s3://approved/corpora/{tenant}/memo.md",
                version,
                "text/markdown",
                len(data),
                hashlib.sha256(data).hexdigest(),
            ),
        ),
    )


def _reader(manifest: IndexManifestV1, data: bytes) -> S3ObjectReader:
    entry = manifest.objects[0]
    key = ("approved", f"corpora/{manifest.tenant_id}/memo.md", entry.version_id)
    return S3ObjectReader(_S3({key: data}), S3Allowlist.parse("approved/corpora/"))


@pytest.fixture
def manager():
    if not _db_available():
        pytest.skip(db_unreachable_reason())
    tenant = "gen-test-" + uuid.uuid4().hex[:10]
    value = GenerationManager(TEST_DSN, tenant, actor="pytest", environment="test")
    yield value
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        conn.execute("DELETE FROM recall_source_tombstones WHERE tenant_id = %s", (tenant,))
        conn.execute("DELETE FROM recall_audit_events WHERE tenant_id = %s", (tenant,))
        conn.execute("DELETE FROM recall_ingest_jobs WHERE tenant_id = %s", (tenant,))
        conn.execute("DELETE FROM recall_tenant_state WHERE tenant_id = %s", (tenant,))
        conn.execute("DELETE FROM recall_generations WHERE tenant_id = %s", (tenant,))
        conn.execute("DELETE FROM chunks WHERE tenant_id = %s", (tenant,))


def _ready(manager: GenerationManager, manifest, pipeline, reader, embedder) -> str:
    generation = manager.create(manifest, pipeline)
    manager.build(generation.generation_id, reader, embedder, lambda text: [text])
    manager.validate(generation.generation_id)
    return generation.generation_id


class _ContextGroupEmbedder(_Embedder):
    """Offline encoder whose first coordinate records complete group membership."""

    def __init__(self):
        super().__init__(1)
        self.groups = []
        self.before_embedding = None

    def embed_document_groups(self, groups):
        self.groups.append([list(group) for group in groups])
        if self.before_embedding is not None:
            self.before_embedding()
        return [
            [[float(len(group)), float(index + 1)] + [0.0] * 62
             for index, _text in enumerate(group)]
            for group in groups
        ]


def _context_group_inputs(tenant):
    bodies = (b"first group member", b"second group member")
    objects = tuple(
        ManifestObjectV1(
            f"s3://approved/corpora/{tenant}/{name}.md", "v1", "text/markdown",
            len(body), hashlib.sha256(body).hexdigest(), "conversation",
        )
        for name, body in zip(("a", "b"), bodies, strict=True)
    )
    manifest = IndexManifestV1(tenant, "context-group-v1", objects)
    reader = S3ObjectReader(
        _S3({("approved", f"corpora/{tenant}/{name}.md", "v1"): body
             for name, body in zip(("a", "b"), bodies, strict=True)}),
        S3Allowlist.parse("approved/corpora/"),
    )
    return manifest, reader


@requires_db
@pytest.mark.parametrize(
    ("buffer_kind", "boundary"),
    [("prepared", "between_groups"), ("prepared", "before_graph"),
     ("vectors", "between_groups"), ("vectors", "before_graph")],
)
def test_grouped_build_releases_completed_buffers(manager, monkeypatch, buffer_kind, boundary):
    """PERF-001: completed group buffers must not survive into later build phases.

    Red-proof baseline ac4732a0: these exact parameter nodes fail weak-reference
    lifetime assertions in GenerationManager.build, at the next encoding boundary
    or before the real graph builder. No RSS, timing or peak-memory claim is made.
    """
    import recall.generation_build_execution as build_execution

    class Buffer(list):
        pass

    manifest, reader = _context_group_inputs(manager.tenant_id)
    manifest = replace(
        manifest,
        objects=tuple(replace(entry, context_group_id=entry.uri) for entry in manifest.objects),
    )
    prepared_refs = []
    vector_refs = []
    encoding_calls = 0
    original_chunks = manager._chunks_for_source
    original_encode = build_execution.embed_document_groups
    original_graph = manager._build_semantic_graph

    def tracked_chunks(*args, **kwargs):
        result = original_chunks(*args, **kwargs)
        if result is None:
            return None
        chunks, texts = (Buffer(values) for values in result)
        prepared_refs.append((weakref.ref(chunks), weakref.ref(texts)))
        return chunks, texts

    def check_released():
        gc.collect()
        watched = (
            [ref for pair in prepared_refs[:encoding_calls] for ref in pair]
            if buffer_kind == "prepared" else vector_refs
        )
        assert watched, "the fixture must observe actual allocated build buffers"
        assert all(ref() is None for ref in watched), (
            f"completed {buffer_kind} buffers remain alive at {boundary}"
        )

    def tracked_encode(embedder, groups):
        nonlocal encoding_calls
        if boundary == "between_groups" and encoding_calls:
            check_released()
        result = [Buffer(Buffer(vector) for vector in group)
                  for group in original_encode(embedder, groups)]
        vector_refs.extend(weakref.ref(group) for group in result)
        vector_refs.extend(weakref.ref(vector) for group in result for vector in group)
        encoding_calls += 1
        return result

    def checked_graph(*args, **kwargs):
        if boundary == "before_graph":
            check_released()
        return original_graph(*args, **kwargs)

    monkeypatch.setattr(manager, "_chunks_for_source", tracked_chunks)
    monkeypatch.setattr(build_execution, "embed_document_groups", tracked_encode)
    monkeypatch.setattr(manager, "_build_semantic_graph", checked_graph)
    embedder = _ContextGroupEmbedder()
    generation = manager.create(manifest, _pipeline("model-a"))
    stats = manager.build(generation.generation_id, reader, embedder, lambda text: [text])
    manager.validate(generation.generation_id)
    assert stats.chunks == 2
    assert embedder.groups == [[["first group member"]], [["second group member"]]]


@requires_db
def test_erasure_reembeds_surviving_context_group_members(manager) -> None:
    """DAT-001: surviving vectors must describe the effective, non-erased group.

    Red proof: baseline 63e89b1d0, this exact node fails reused_objects == 0:
    GenerationManager.build reuses B under the old [A, B] group fingerprint.
    The corrected build re-encodes B alone and changes its group provenance.
    """
    manifest, reader = _context_group_inputs(manager.tenant_id)
    pipeline = _pipeline("model-a")
    first_embedder = _ContextGroupEmbedder()
    first = _ready(manager, manifest, pipeline, reader, first_embedder)
    assert first_embedder.groups == [[["first group member", "second group member"]]]

    def surviving_vector(generation_id):
        with manager._connect() as conn:
            return conn.execute(
                "SELECT metadata ->> 'context_group_fingerprint', embedding::real[] "
                "FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s "
                "AND source_uri = %s",
                (manager.tenant_id, generation_id, manifest.objects[1].uri),
            ).fetchone()

    before = surviving_vector(first)
    manager.forget(manifest.objects[0].uri)
    second = manager.create(manifest, pipeline)
    second_embedder = _ContextGroupEmbedder()
    stats = manager.build(second.generation_id, reader, second_embedder, lambda text: [text])
    manager.validate(second.generation_id)
    after = surviving_vector(second.generation_id)

    assert stats.reused_objects == 0, "survivor reused its pre-erasure contextual vector"
    assert second_embedder.groups == [[["second group member"]]]
    assert before[0] != after[0]
    assert before[1][0] == 2.0
    assert after[1][0] == 1.0


@requires_db
@pytest.mark.parametrize("erasure_stage", ["before_embedding", "during_embedding"])
def test_grouped_build_refuses_erasure_after_preparation(manager, erasure_stage) -> None:
    """DAT-001: erasure cannot leave a publishable candidate with stale group vectors.

    Red proof: baseline 63e89b1d0, both exact parameter nodes fail the expected
    GenerationError assertion: build returns a validating candidate after erasure.
    The corrected build explicitly fails the candidate when its corpus changes.
    """
    manifest, reader = _context_group_inputs(manager.tenant_id)
    generation = manager.create(manifest, _pipeline("model-a"))
    embedder = _ContextGroupEmbedder()

    def erase():
        manager.forget(manifest.objects[0].uri)

    class Progress:
        def planned(self, plan):
            pass

        def update(self, counters, *, stage, current=None):
            if erasure_stage == "before_embedding" and stage.startswith("embedding context group"):
                erase()

        def finished(self, counters):
            pass

    if erasure_stage == "during_embedding":
        embedder.before_embedding = erase
    with pytest.raises(GenerationError, match="corpus changed"):
        manager.build(
            generation.generation_id, reader, embedder, lambda text: [text], progress=Progress()
        )
    assert manager.get(generation.generation_id).state == GenerationState.FAILED


@requires_db
def test_same_dimensional_model_change_cannot_reuse_embeddings(manager) -> None:
    data = b"---\nstatus: current\n---\nfirst immutable memo"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    first_embedder = _Embedder(1)
    first = _ready(manager, manifest, _pipeline("model-a"), reader, first_embedder)
    manager.promote(first, unsafe_development=True)

    incompatible = _Embedder(2, "model-b")
    second = manager.create(manifest, _pipeline("model-b"))
    stats = manager.build(
        second.generation_id, reader, incompatible, lambda text: [text]
    )

    assert stats.reused_objects == 0
    assert incompatible.calls == 1


@requires_db
def test_exact_pipeline_and_source_hash_reuses_chunks_without_embedding(manager) -> None:
    data = b"unchanged source"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)

    must_not_run = _Embedder(9)
    second = manager.create(manifest, pipeline)
    stats = manager.build(
        second.generation_id, reader, must_not_run, lambda text: [text]
    )

    assert stats.reused_objects == 1
    assert stats.reused_chunks == 1
    assert must_not_run.calls == 0


@requires_db
def test_reused_chunks_get_this_servers_tsvector(manager) -> None:
    """A reused chunk's `tsv` is derived by the server running the build, never copied.

    `tsv` is the server's stemming of the chunk text, and PostgreSQL 19 stems some English words
    differently from 17 and 18. A copied `tsv` survives a major upgrade into every rebuild, while
    the generation records the new server's stemmer probe, so the probe check passes on stale
    lexemes. The earlier generation's `tsv` is overwritten here to stand in for another server's.

    Red proof: on master 47613dfbb, where `_reuse_source` copies `tsv`, this test fails on the
    `stale == []` assertion with every reused row still holding the planted lexemes.
    """
    data = b"the organization pasted an interval into the evening report"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)
    with manager._connect() as conn:
        conn.execute(
            "UPDATE recall_chunks_v1 SET tsv = to_tsvector('simple', 'stemmed elsewhere') "
            "WHERE tenant_id = %s AND generation_id = %s",
            (manager.tenant_id, first),
        )

    second = manager.create(manifest, pipeline)
    stats = manager.build(second.generation_id, reader, _Embedder(9), lambda text: [text])

    assert stats.reused_objects == 1, "the test must exercise the reuse path"
    with manager._connect() as conn:
        stale = conn.execute(
            "SELECT chunk_id FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s AND tsv <> to_tsvector('english', text)",
            (manager.tenant_id, second.generation_id),
        ).fetchall()
    assert stale == [], "a reused chunk kept a tsvector this server did not derive"


@requires_db
@pytest.mark.parametrize("prior", [None, {"project": "old", "indexed_commit": "oldcommit"}])
def test_reused_chunks_receive_current_build_provenance(manager, prior) -> None:
    """DAT-001: baseline 61b428432 fails persisted project/commit after source reuse."""
    data = b"unchanged source"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    pipeline = _pipeline("model-a")
    first = manager.create(manifest, pipeline)
    manager.build(first.generation_id, reader, _Embedder(1), lambda text: [text], provenance=prior)
    manager.validate(first.generation_id)
    manager.promote(first.generation_id, unsafe_development=True)
    original_times = _chunk_times(manager.tenant_id, first.generation_id)
    requested = {"project": "current", "indexed_commit": "newcommit"}
    second = manager.create(manifest, pipeline)
    embedder = _Embedder(9)
    stats = manager.build(
        second.generation_id, reader, embedder, lambda text: [text], provenance=requested,
    )
    assert stats.reused_objects == 1
    assert embedder.calls == 0
    with manager._connect() as conn:
        metadata = conn.execute(
            "SELECT metadata FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s",
            (manager.tenant_id, second.generation_id),
        ).fetchone()[0]
    assert {key: metadata.get(key) for key in requested} == requested
    assert metadata["reused_from_generation"] == first.generation_id
    assert _chunk_times(manager.tenant_id, second.generation_id)[0][0] == original_times[0][0]


@requires_db
def test_a_fingerprint_change_that_leaves_the_text_identical_re_embeds_nothing(
    manager, monkeypatch, tmp_path
) -> None:
    """The case `_reuse_source` cannot cover, and the reason the build path is cached.

    Reuse is keyed on the PIPELINE FINGERPRINT, so bumping a derivation rule, a chunker version or
    a context mode invalidates every source at once — including the ones whose chunk text comes out
    byte-identical, which on this corpus is nearly all of them. Before the content-addressed cache
    was wired into `build`, that was a full pass through a metered API for vectors already paid
    for. Here the chunker IDENTITY changes while the chunker itself still yields the same one
    chunk, so reuse is refused (asserted, not assumed) and the embedder is still never called.
    """
    monkeypatch.setenv("RECALL_EMBED_CACHE", str(tmp_path / "emb.sqlite"))
    data = b"unchanged source"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    first = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)

    must_not_run = _Embedder(1)
    second = manager.create(manifest, _pipeline("model-a", overlap=40))
    stats = manager.build(second.generation_id, reader, must_not_run, lambda text: [text])

    assert stats.reused_objects == 0  # reuse did not save this build
    assert must_not_run.calls == 0  # the cache did


@requires_db
def test_a_disabled_cache_leaves_the_build_paying_for_every_vector(
    manager, monkeypatch, tmp_path
) -> None:
    """The other half of the pair: with `RECALL_EMBED_CACHE` off, the build embeds as it always did.

    Without this, the test above would still pass if the cache were somehow serving from a stale
    file rather than from what the first build wrote, and the off switch would be untested.
    """
    monkeypatch.setenv("RECALL_EMBED_CACHE", "0")
    data = b"unchanged source"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    first = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)

    embedder = _Embedder(1)
    second = manager.create(manifest, _pipeline("model-a", overlap=40))
    manager.build(second.generation_id, reader, embedder, lambda text: [text])

    assert embedder.calls == 1


class _RecordingSink:
    """A `BuildProgressSink` that records every event, in order, into a shared log."""

    def __init__(self, events: list) -> None:
        self.events = events
        self.plan = None
        self.final = None

    def planned(self, plan) -> None:
        self.plan = plan
        self.events.append("planned")

    def update(self, counters, *, stage, current=None) -> None:
        self.events.append(("update", stage))

    def finished(self, counters) -> None:
        self.final = counters
        self.events.append("finished")


class _LoggingEmbedder(_Embedder):
    def __init__(self, salt: int, events: list) -> None:
        super().__init__(salt)
        self.events = events

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.events.append("embed")
        return super().embed(texts)


@requires_db
def test_the_build_plan_counts_reusable_objects_and_the_final_count_matches_the_stats(
    manager,
) -> None:
    """Invariant: the plan's reuse estimate sees a reusable source, and the final line is the truth.

    Red proof:
    `tests/test_generations.py::test_the_build_plan_counts_reusable_objects_and_the_final_count_matches_the_stats`
    failed on `assert sink.plan.reusable == 1` (it got 0) with the metadata-rule condition in
    `GenerationManager._build_plan` mutated from `==` to `!=`, and passed restored.
    """
    data = b"unchanged source"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)

    events: list = []
    sink = _RecordingSink(events)
    second = manager.create(manifest, pipeline)
    stats = manager.build(
        second.generation_id, reader, _Embedder(9), lambda text: [text], progress=sink
    )

    assert sink.plan is not None
    assert sink.plan.total == 1
    assert sink.plan.reusable == 1
    assert sink.plan.full_re_embed is False
    assert sink.plan.active_generation_id == first
    assert sink.final is not None
    assert (sink.final.done, sink.final.reused, sink.final.chunks_written) == (
        stats.objects,
        stats.reused_objects,
        stats.chunks,
    )
    assert events[0] == "planned" and events[-1] == "finished"


@requires_db
def test_a_moved_fingerprint_is_announced_as_a_full_re_embed_before_the_first_embed_call(
    manager, monkeypatch
) -> None:
    """Invariant: when no generation shares the new fingerprint, the plan says FULL re-embed, first.

    Red proof:
    `tests/test_generations.py::test_a_moved_fingerprint_is_announced_as_a_full_re_embed_before_the_first_embed_call`
    failed on `assert sink.plan.full_re_embed is True` with the `pipeline_fingerprint = %s`
    filter dropped from the generations query in `GenerationManager._build_plan` (the old
    generation then counted as sharing the fingerprint), and passed restored.
    """
    monkeypatch.setenv("RECALL_EMBED_CACHE", "0")
    data = b"unchanged source"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    first = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)

    events: list = []
    sink = _RecordingSink(events)
    second = manager.create(manifest, _pipeline("model-a", overlap=40))
    manager.build(
        second.generation_id,
        reader,
        _LoggingEmbedder(1, events),
        lambda text: [text],
        progress=sink,
    )

    assert sink.plan is not None
    assert sink.plan.full_re_embed is True
    assert sink.plan.reusable == 0
    assert sink.plan.cache_enabled is False
    assert events.index("planned") < events.index("embed")
    assert events.index(("update", "embedding")) < events.index("embed")
    assert sink.final is not None and sink.final.embedded == 1


@requires_db
def test_failed_build_never_changes_the_active_generation(manager) -> None:
    data = b"known good"
    manifest = _manifest(manager.tenant_id, data)
    first = _ready(manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1))
    manager.promote(first, unsafe_development=True)

    bad_manifest = _manifest(manager.tenant_id, b"manifest claims different bytes")
    failed = manager.create(bad_manifest, _pipeline("model-a"))
    with pytest.raises(ManifestVerificationError):
        manager.build(
            failed.generation_id,
            _reader(bad_manifest, b"mutated object bytes"),
            _Embedder(1),
            lambda text: [text],
        )

    assert manager.active_generation_id() == first
    assert manager.get(failed.generation_id).state == GenerationState.FAILED


@requires_db
def test_embedder_implementation_mismatch_fails_the_generation(manager) -> None:
    data = b"identity mismatch"
    manifest = _manifest(manager.tenant_id, data)
    generation = manager.create(manifest, _pipeline("model-a"))

    with pytest.raises(GenerationError, match="does not match pipeline model"):
        manager.build(
            generation.generation_id,
            _reader(manifest, data),
            _Embedder(1, "model-b"),
            lambda text: [text],
        )

    assert manager.get(generation.generation_id).state == GenerationState.FAILED


@requires_db
def test_sparse_search_uses_the_generation_fts_configuration(manager) -> None:
    data = b"the"
    manifest = _manifest(manager.tenant_id, data)
    generation = _ready(
        manager,
        manifest,
        _pipeline("model-a", fts_language="simple"),
        _reader(manifest, data),
        _Embedder(1),
    )
    manager.promote(generation, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        hits = store.query_sparse("the", 1)

    assert [hit.chunk.text for hit in hits] == ["the"]


@requires_db
def test_cosines_for_matches_query_dense_on_the_generation_store(manager) -> None:
    """`GenerationStore` overrides `_cosines_for`; the base implementation selects a column,

    `id`, that `recall_chunks_v1` does not have. Without this override the call raises
    `UndefinedColumn`, and `RECALL_ENV=production` selects `GenerationStore`.
    """
    data = b"alpha generation text"
    manifest = _manifest(manager.tenant_id, data)
    generation = _ready(
        manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1)
    )
    manager.promote(generation, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        vec = [1.0] * 64
        dense = store.query_dense(vec, k=1)
        chunk_id = dense[0].chunk.id

        rescored = store.cosines_for([chunk_id], vec)

    assert rescored[chunk_id] == pytest.approx(dense[0].score, abs=1e-6)


@requires_db
def test_generation_store_reports_the_generation_it_reads(manager) -> None:
    """`GenerationStore.generation_id` names the served generation, never the `"legacy"` default.

    Database form of `tests/test_generation_store_identity.py`, which records the failure mode.
    Red proof, 2026-10-01, against origin/master 5a8fcaba: failed at the first assertion with
    `'legacy' == '<the promoted generation id>'`.
    """
    data = b"alpha generation text"
    manifest = _manifest(manager.tenant_id, data)
    generation = _ready(
        manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1)
    )
    manager.promote(generation, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        assert store.generation_id == generation
        with store.snapshot() as pinned:
            assert store.generation_id == pinned == generation


_LEGACY_TABLE_ONLY = [
    ("migrate_schema", (), {}, ImmutableGenerationError),
    ("delete_tenant_data", (), {}, ImmutableGenerationError),
    ("delete_sources_across", (["recall_chunks_v1"], ["a.md"]), {}, ImmutableGenerationError),
    ("upsert_sparse", ("profile", {"chunk": ("digest", {1: 1.0})}), {}, ImmutableGenerationError),
    ("chunks_for_source", ("a.md",), {}, NotImplementedError),
    ("compiled_chunks_for_source_newest_first", ("a.md",), {"limit": 1}, NotImplementedError),
    ("sparse_covered_sources", ("profile",), {}, NotImplementedError),
    ("project_file_hashes", ("project",), {}, NotImplementedError),
    ("query_learned_sparse", ({1: 1.0}, 1, "profile"), {}, NotImplementedError),
]


@requires_db
@pytest.mark.parametrize(
    ("method", "args", "kwargs", "error"),
    _LEGACY_TABLE_ONLY,
    ids=[row[0] for row in _LEGACY_TABLE_ONLY],
)
def test_legacy_table_methods_are_refused_by_name_on_the_generation_store(
    manager, method, args, kwargs, error
) -> None:
    """Methods that address the legacy table's `id`/`source` columns, or write, are refused.

    Invariant: a `GenerationStore` refuses, with a message naming the method or the supported
    route, every inherited method that cannot work against `recall_chunks_v1`.
    Failure mode caught: inherited unchanged, these raised `psycopg.errors.UndefinedColumn`
    (`recall_chunks_v1` has no `id` or `source` column), and `migrate_schema` ran migrations
    against the shared generation table.

    Red proof, 2026-10-01, against origin/master 5a8fcaba (no overrides), each case run alone;
    every one failed at `pytest.raises`:

    * `delete_tenant_data`, `chunks_for_source`, `compiled_chunks_for_source_newest_first`:
      `UndefinedColumn: column "id" does not exist`.
    * `delete_sources_across`: `UndefinedColumn: column "source" does not exist`.
    * `sparse_covered_sources`: `UndefinedColumn: column c.id does not exist`.
    * `migrate_schema`: `SchemaIncompatible ... missing columns ['id', 'source']`.
    * `upsert_sparse`: `DID NOT RAISE`. It wrote sidecar rows keyed to `recall_chunks_v1`.
    * `project_file_hashes`: `DID NOT RAISE`. It answered an empty mapping.
    * `query_learned_sparse`: `LookupError` from the empty-sidecar check, which runs before the
      `c.id` join that fails once any sidecar row exists.
    """
    data = b"alpha generation text"
    manifest = _manifest(manager.tenant_id, data)
    generation = _ready(
        manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1)
    )
    manager.promote(generation, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        with pytest.raises(error):
            getattr(store, method)(*args, **kwargs)


def test_the_tenant_delete_refusal_names_routes_that_exist() -> None:
    """The refusal of `delete_tenant_data` sends the reader to commands the CLI registers.

    Invariant: the message names `recall forget` (and the `recall_forget` tool) for erasure and
    `recall generation gc` for retired generations. Failure mode caught: it named
    `recall generation forget`, which no parser registers, so the reader was sent nowhere. No
    database: the refusal raises before any connection is used.

    Red proof, 2026-10-28, on the Linux test host, against the message #852 added (6ad74ece):
    failed at `pytest.raises(match=...)`, the message read "generation rows are removed by
    `recall generation forget` and `generation gc`".
    """
    with pytest.raises(ImmutableGenerationError, match=r"`recall forget`") as raised:
        GenerationStore.delete_tenant_data(object.__new__(GenerationStore))
    assert "`recall generation gc`" in str(raised.value)
    assert "generation forget" not in str(raised.value)


@requires_db
def test_scored_chunk_for_query_scores_a_parent_exactly_as_dense_search_does(manager) -> None:
    """The one-query parent load for atomic rescue must carry the dense cosine, not an approximation.

    The query vector is deliberately not parallel to the stored embedding, so a constant or a
    different distance would not coincide with the dense score. Red proof 2026-09-23: replacing
    `<=>` (cosine distance) with `<->` (L2 distance) in `GenerationStore.scored_chunk_for_query`
    fails the `approx` assertion.
    """
    data = b"alpha generation text"
    manifest = _manifest(manager.tenant_id, data)
    generation = _ready(
        manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1)
    )
    manager.promote(generation, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        vec = [float(index % 5) + 0.5 for index in range(64)]
        dense = store.query_dense(vec, k=1)
        loaded = store.scored_chunk_for_query(dense[0].chunk.id, vec)

    assert loaded is not None
    assert 0.0 < dense[0].score < 0.999
    assert loaded.chunk.id == dense[0].chunk.id
    assert loaded.chunk.text == dense[0].chunk.text
    assert loaded.score == pytest.approx(dense[0].score, abs=1e-6)


@requires_db
def test_scored_chunk_for_query_does_not_load_a_retired_generations_parent(manager) -> None:
    """Red proof 2026-09-23: dropping `AND generation_id = %s` (and its parameter) from
    `GenerationStore.scored_chunk_for_query` returns the retired row instead of None."""
    pipeline = _pipeline("model-a")
    first_data = b"first generation text"
    first_manifest = _manifest(manager.tenant_id, first_data, version="v1")
    first = _ready(
        manager, first_manifest, pipeline, _reader(first_manifest, first_data), _Embedder(1)
    )
    manager.promote(first, unsafe_development=True)
    vec = [1.0] * 64
    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        retired_chunk_id = store.query_dense(vec, k=1)[0].chunk.id

    second_data = b"second generation text"
    second_manifest = _manifest(manager.tenant_id, second_data, version="v2")
    second = _ready(
        manager, second_manifest, pipeline, _reader(second_manifest, second_data), _Embedder(1)
    )
    manager.promote(second, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        assert store.scored_chunk_for_query(retired_chunk_id, vec) is None


@requires_db
def test_cosines_for_omits_a_chunk_from_a_generation_that_is_no_longer_active(manager) -> None:
    """The row for a retired generation's chunk still physically exists in `recall_chunks_v1`

    (`LIVE_MANIFEST_STATES` keeps it until `gc`), so an unscoped query would find it. `cosines_for`
    must filter by the ACTIVE generation the same way `_query_dense` and `_query_sparse` do, or a
    rescore could report a cosine for a chunk that is not part of what is being searched.
    """
    pipeline = _pipeline("model-a")

    first_data = b"first generation text"
    first_manifest = _manifest(manager.tenant_id, first_data, version="v1")
    first = _ready(
        manager, first_manifest, pipeline, _reader(first_manifest, first_data), _Embedder(1)
    )
    manager.promote(first, unsafe_development=True)

    vec = [1.0] * 64
    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        retired_chunk_id = store.query_dense(vec, k=1)[0].chunk.id

    second_data = b"second generation text"
    second_manifest = _manifest(manager.tenant_id, second_data, version="v2")
    second = _ready(
        manager, second_manifest, pipeline, _reader(second_manifest, second_data), _Embedder(1)
    )
    manager.promote(second, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        assert store.cosines_for([retired_chunk_id], vec) == {}


@requires_db
def test_dense_search_survives_a_filtered_walk_that_finds_no_matching_rows(
    manager, monkeypatch
) -> None:
    """CI run 32988012712 (2026-08-26, commit aecc9dc1): three tests in this file drew ZERO rows
    from `query_dense` against one-chunk generations that a green run of the same commit, with
    identical resolved wheels, had found. The shared HNSW index is global and its walk is
    filter-blind, so a filtered scan can spend its whole candidate budget on rows belonging to
    other tenants or retired generations and report an occupied generation as empty.
    `ef_search` / `iterative_scan` push that boundary out but cannot remove it: an iterative scan
    still ends at `hnsw.max_scan_tuples`, and a graph region the walk cannot reach is unreachable
    at any setting.

    Here the truncation is forced deterministically — a candidate budget of one, iteration off, a
    decoy row in ANOTHER tenant sitting exactly at the query point, and the planner pushed onto
    the index (seqscan and sort disabled, so the ordering index is the only plan without a
    disabled node) — and the search must still return the generation's chunk, which is
    `_dense_exact_fallback` doing its job.
    """
    data = b"alpha generation text"
    manifest = _manifest(manager.tenant_id, data)
    generation = _ready(
        manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1)
    )
    manager.promote(generation, unsafe_development=True)

    class _QueryPointEmbedder(_Embedder):
        """Embeds every chunk exactly at the query vector, so the decoy is strictly nearest."""

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            return [[1.0] * self._dim for _ in texts]

    decoy_tenant = "gen-decoy-" + uuid.uuid4().hex[:10]
    decoy = GenerationManager(TEST_DSN, decoy_tenant, actor="pytest", environment="test")
    try:
        decoy_data = b"decoy text"
        decoy_manifest = _manifest(decoy_tenant, decoy_data)
        built = decoy.create(decoy_manifest, _pipeline("model-a"))
        decoy.build(
            built.generation_id,
            _reader(decoy_manifest, decoy_data),
            _QueryPointEmbedder(1),
            lambda text: [text],
        )

        # The HNSW path on purpose: generation-scoped dense search is exact by default, and this
        # test exists for the fallback that the HNSW path still needs when an operator opts in.
        monkeypatch.setenv("RECALL_GENERATION_DENSE_SEARCH", "hnsw")
        monkeypatch.setenv("RECALL_HNSW_EF_SEARCH_FILTERED", "1")
        monkeypatch.setenv("RECALL_HNSW_ITERATIVE_SCAN_FILTERED", "off")
        separator = "&" if "?" in TEST_DSN else "?"
        forced = f"{TEST_DSN}{separator}options=-c%20enable_seqscan%3Doff%20-c%20enable_sort%3Doff"
        with GenerationStore(forced, 64, tenant=manager.tenant_id) as store:
            hits = store.query_dense([1.0] * 64, 1)
        assert [hit.chunk.text for hit in hits] == [data.decode()], (
            "the walk's only candidate is the decoy and the filter rejects it, so an empty "
            "answer here means the exact fallback did not run"
        )
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (decoy_tenant,))
            conn.execute(
                "DELETE FROM recall_source_tombstones WHERE tenant_id = %s", (decoy_tenant,)
            )
            conn.execute("DELETE FROM recall_audit_events WHERE tenant_id = %s", (decoy_tenant,))
            conn.execute("DELETE FROM recall_ingest_jobs WHERE tenant_id = %s", (decoy_tenant,))
            conn.execute("DELETE FROM recall_tenant_state WHERE tenant_id = %s", (decoy_tenant,))
            conn.execute("DELETE FROM recall_generations WHERE tenant_id = %s", (decoy_tenant,))


@requires_db
def test_forget_survives_rollback_and_tombstone_survives_gc(manager) -> None:
    first_data = b"first revision"
    first_manifest = _manifest(manager.tenant_id, first_data, version="v1")
    pipeline = _pipeline("model-a")
    first = _ready(
        manager, first_manifest, pipeline, _reader(first_manifest, first_data), _Embedder(1)
    )
    manager.promote(first, unsafe_development=True)

    second_data = b"second revision"
    second_manifest = _manifest(manager.tenant_id, second_data, version="v2")
    second = _ready(
        manager, second_manifest, pipeline, _reader(second_manifest, second_data), _Embedder(1)
    )
    manager.promote(second, unsafe_development=True)
    source = second_manifest.objects[0].uri

    erased = manager.forget(source)
    assert erased.chunks_removed == 2
    assert manager.rollback() == first
    manager.gc(retention_days=0, retain_previous=0)

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute(
            "SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,)
        )
        remaining = conn.execute(
            "SELECT count(*) FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s",
            (manager.tenant_id, source),
        ).fetchone()[0]
        tombstone = conn.execute(
            "SELECT event_id FROM recall_source_tombstones "
            "WHERE tenant_id = %s AND source_uri = %s",
            (manager.tenant_id, source),
        ).fetchone()
    assert remaining == 0
    assert tombstone == (erased.event_id,)


@requires_db
def test_generation_forget_distinguishes_erased_from_never_known(manager: GenerationManager) -> None:
    """Keep only an erasure marker. See `red_proofs.toml#generation-forget-omits-source-tombstone`."""
    remembered_text = b"Current decision uses the green fixture."
    erased_text = b"Private evidence for the discarded violet fixture."
    first = _manifest(manager.tenant_id, remembered_text)
    remembered = first.objects[0].uri
    prefix = remembered.removesuffix("memo.md")
    erased, unknown = prefix + "erased.md", prefix + "never-indexed.md"
    removed = replace(
        _manifest(manager.tenant_id, erased_text).objects[0],
        uri=erased,
    )
    manifest = replace(first, objects=(first.objects[0], removed))
    reader = S3ObjectReader(
        _S3({
            ("approved", f"corpora/{manager.tenant_id}/memo.md", "object-v1"): remembered_text,
            ("approved", f"corpora/{manager.tenant_id}/erased.md", "object-v1"): erased_text,
        }),
        S3Allowlist.parse("approved/corpora/"),
    )
    generation = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))
    manager.promote(generation, unsafe_development=True)
    sources = [remembered, erased, unknown]
    query = [1.0] * 64

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        assert store.sources_present(sources) == {remembered, erased}
        assert manager.tombstoned_sources(sources) == set()
        indexed = {hit.chunk.source: hit.chunk for hit in store.query_dense(query, 2)}
        erased_chunk = indexed[erased]
        assert erased_chunk.text == erased_text.decode()

        receipt = forget_memory(store, [erased, unknown])

        assert receipt.sources_removed == [erased]
        assert receipt.sources_not_found == [unknown]
        assert store.sources_present(sources) == {remembered}
        assert manager.tombstoned_sources(sources) == {erased}
        assert [source_status(store, source) for source in sources] == ["remembered", "erased", "unknown"]
        assert store.scored_chunk_for_query(erased_chunk.id, query) is None
        assert [hit.chunk.text for hit in store.query_dense(query, 2)] == [remembered_text.decode()]


@requires_db
def test_gc_retains_two_previous_active_generations_not_failed_builds(manager) -> None:
    pipeline = _pipeline("model-a")
    generations: list[str] = []
    for ordinal in range(3):
        data = f"revision {ordinal}".encode()
        manifest = _manifest(manager.tenant_id, data, version=f"v{ordinal}")
        generation = _ready(
            manager, manifest, pipeline, _reader(manifest, data), _Embedder(1)
        )
        manager.promote(generation, unsafe_development=True)
        generations.append(generation)

    failed = manager.create(
        _manifest(manager.tenant_id, b"failed", version="failed"), pipeline
    )
    manager.fail(failed.generation_id, "fixture failure")
    collected = manager.gc(
        now=datetime.now(timezone.utc) + timedelta(days=1),
        retention_days=0,
        retain_previous=2,
    )

    assert collected == (failed.generation_id,)
    assert {record.generation_id for record in manager.list_generations()} == set(generations)


def _promoted(manager, count: int) -> list[str]:
    pipeline = _pipeline("model-a")
    generations: list[str] = []
    for ordinal in range(count):
        data = f"revision {ordinal}".encode()
        manifest = _manifest(manager.tenant_id, data, version=f"v{ordinal}")
        generation = _ready(manager, manifest, pipeline, _reader(manifest, data), _Embedder(1))
        manager.promote(generation, unsafe_development=True)
        generations.append(generation)
    return generations


@requires_db
def test_a_held_retired_generation_survives_gc_until_released(manager) -> None:
    """A hold keeps a retired generation past both retention limits, and a release lets gc take it.

    Red proof (2026-11-29): with `| set(self._holds(conn))` deleted from `GenerationManager.gc`,
    this failed at `held not in collected`: the first gc collected the held generation, as the
    2026-11-28 gc did to a generation an experiment had pinned. The gc runs on a fresh manager, so
    the hold is read from the database, not from the instance that placed it.
    """
    held, unheld, _previous, _active = _promoted(manager, 4)
    manager.hold(held, "pinned by an experiment")
    later = datetime.now(timezone.utc) + timedelta(days=1)
    restarted = GenerationManager(TEST_DSN, manager.tenant_id, actor="pytest", environment="test")

    collected = restarted.gc(now=later, retention_days=0, retain_previous=0)

    assert unheld in collected, "an unheld generation as old must go, or the limits did not bite"
    assert held not in collected
    assert restarted.holds() == {held: "pinned by an experiment"}

    restarted.release_hold(held)
    assert restarted.holds() == {}
    with pytest.raises(InvalidGenerationTransition, match="not held"):
        restarted.release_hold(held)
    assert restarted.gc(now=later, retention_days=0, retain_previous=0) == (held,)


@requires_db
def test_a_held_generation_takes_no_retain_previous_place(manager) -> None:
    """Holding an old generation must not push a newer retired one out of `retain_previous`.

    Red proof (2026-11-29): with gc changed to count a held generation as kept
    (`if generation_id in holds: kept_retired += 1; continue` in place of adding the holds to
    `protected`), this failed at `assert collected == ()`: `oldest` was collected because the
    held `newer` used the one retained place left after the previous generation.
    """
    oldest, newer, _previous, _active = _promoted(manager, 4)
    manager.hold(newer, "kept for a comparison")

    collected = manager.gc(
        now=datetime.now(timezone.utc) + timedelta(days=1), retention_days=0, retain_previous=2
    )

    assert collected == ()
    assert {oldest, newer} <= {record.generation_id for record in manager.list_generations()}


@requires_db
def test_generation_cli_places_shows_and_releases_a_hold(manager, capsys) -> None:
    """`recall generation hold` and `release` reach the manager, and `list` and `gc` show the hold.

    Red proof (2026-11-29): with the `held=` suffix removed from the `list` branch of
    `recall.cli_commands.generation_cmd._cmd_generation`, this failed at the `list` assertion.
    """
    held, *_ = _promoted(manager, 3)
    base = ["--serving-dsn", TEST_DSN, "--tenant", manager.tenant_id]

    cli_main([*base, "generation", "hold", held, "--reason", "pinned by an experiment"])
    assert f"held {held}" in capsys.readouterr().out
    cli_main([*base, "generation", "list"])
    assert f"{held} retired" in (listing := capsys.readouterr().out)
    assert "held='pinned by an experiment'" in listing
    cli_main([*base, "generation", "gc", "--retention-days", "0", "--retain-previous", "0"])
    assert f"held, not collected: {held} (pinned by an experiment)" in capsys.readouterr().out

    cli_main([*base, "generation", "release", held])
    assert f"released {held}" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not released"):
        cli_main([*base, "generation", "release", held])


@requires_db
def test_promotion_is_explicitly_unsafe_and_unavailable_in_production(manager) -> None:
    data = b"ready generation"
    manifest = _manifest(manager.tenant_id, data)
    generation = _ready(
        manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1)
    )
    with pytest.raises(UnsafePromotion):
        manager.promote(generation)

    production = GenerationManager(
        TEST_DSN, manager.tenant_id, actor="pytest", environment="production"
    )
    with pytest.raises(UnsafePromotion, match="served under production"):
        production.promote(generation, unsafe_development=True)


@requires_db
def test_promotion_refuses_a_generation_that_is_not_ready(manager) -> None:
    data = b"generation still building"
    manifest = _manifest(manager.tenant_id, data)
    generation = manager.create(manifest, _pipeline("model-a"))

    with pytest.raises(InvalidGenerationTransition, match="requires ready"):
        manager.promote(generation.generation_id, unsafe_development=True)


@requires_db
def test_the_gate_follows_the_serving_environment_not_the_build_one(manager) -> None:
    """⛔ The wizard's shape: BUILD under development, SERVE under production.

    This combination is not exotic — it is every install this project ships. A production build
    demands a verifiable embedder identity that the bundled FastEmbed model does not have, so the
    wizard builds under `development`; a calibrated corpus is then served with
    `RECALL_ENV=production`, because that is the only environment that reads the generation store.

    While `promote` keyed on the BUILD environment, the certification gate therefore ran on nothing
    the installer produces. Both assertions below failed before `serving_environment` existed: the
    flag was accepted, and the promotion went through ungated.
    """
    data = b"ready generation"
    manifest = _manifest(manager.tenant_id, data)
    generation = _ready(
        manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1)
    )
    split = GenerationManager(
        TEST_DSN,
        manager.tenant_id,
        actor="pytest",
        environment="development",
        serving_environment="production",
    )
    assert split.certification_required, "a production-served tenant is gated wherever it was built"

    with pytest.raises(UnsafePromotion, match="served under production"):
        split.promote(generation, unsafe_development=True)

    # And without the flag it reaches the certification check rather than sailing through: this
    # generation has no published calibration at all.
    with pytest.raises(UnsafePromotion, match="calibration is"):
        split.promote(generation)


@requires_db
def test_serving_environment_defaults_to_the_build_environment(manager) -> None:
    """Every existing caller passes one environment and must keep the behaviour it had."""
    for environment in ("development", "test", "production"):
        instance = GenerationManager(
            TEST_DSN, manager.tenant_id, actor="pytest", environment=environment
        )
        assert instance.serving_environment == environment
        assert instance.certification_required == (environment == "production")

    with pytest.raises(ValueError, match="serving_environment must be"):
        GenerationManager(
            TEST_DSN, manager.tenant_id, actor="pytest", serving_environment="prod"
        )


@requires_db
def test_search_snapshot_sees_one_generation_during_concurrent_promotion(manager) -> None:
    first_data = b"first generation searchable text"
    first_manifest = _manifest(manager.tenant_id, first_data, version="v1")
    pipeline = _pipeline("model-a")
    first = _ready(
        manager, first_manifest, pipeline, _reader(first_manifest, first_data), _Embedder(1)
    )
    manager.promote(first, unsafe_development=True)

    second_data = b"second generation replacement text"
    second_manifest = _manifest(manager.tenant_id, second_data, version="v2")
    second = _ready(
        manager, second_manifest, pipeline, _reader(second_manifest, second_data), _Embedder(1)
    )
    entered = threading.Event()
    promoted = threading.Event()

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        store.check_schema()

        def search_while_promoting() -> tuple[str, str]:
            with store.snapshot() as generation_id:
                entered.set()
                assert promoted.wait(timeout=10)
                dense = store.query_dense([1.0] * 64, 5)[0]
                sparse = store.query_sparse("generation text", 5, vec=[1.0] * 64)[0]
                assert generation_id == first
                return dense.chunk.text, sparse.chunk.text

        def promote() -> None:
            assert entered.wait(timeout=10)
            manager.promote(second, unsafe_development=True)
            promoted.set()

        with ThreadPoolExecutor(max_workers=2) as executor:
            search_future = executor.submit(search_while_promoting)
            promotion_future = executor.submit(promote)
            promotion_future.result(timeout=15)
            dense_text, sparse_text = search_future.result(timeout=15)

        assert dense_text == first_data.decode()
        assert sparse_text == first_data.decode()
        assert store.query_dense([1.0] * 64, 5)[0].chunk.text == second_data.decode()

        entered.clear()
        promoted.clear()

        def search_while_rolling_back() -> tuple[str, str]:
            with store.snapshot() as generation_id:
                entered.set()
                assert promoted.wait(timeout=10)
                dense = store.query_dense([1.0] * 64, 5)[0]
                sparse = store.query_sparse("generation text", 5, vec=[1.0] * 64)[0]
                assert generation_id == second
                return dense.chunk.text, sparse.chunk.text

        def rollback() -> None:
            assert entered.wait(timeout=10)
            assert manager.rollback() == first
            promoted.set()

        with ThreadPoolExecutor(max_workers=2) as executor:
            search_future = executor.submit(search_while_rolling_back)
            rollback_future = executor.submit(rollback)
            rollback_future.result(timeout=15)
            dense_text, sparse_text = search_future.result(timeout=15)

        assert dense_text == second_data.decode()
        assert sparse_text == second_data.decode()
        assert store.query_dense([1.0] * 64, 5)[0].chunk.text == first_data.decode()


@requires_db
def test_fixed_generation_snapshot_overrides_active_generation(manager) -> None:
    data = b"fixed benchmark snapshot"
    manifest = _manifest(manager.tenant_id, data)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, _reader(manifest, data), _Embedder(1))
    manager.promote(first, unsafe_development=True)
    second = _ready(manager, manifest, pipeline, _reader(manifest, data), _Embedder(1))
    manager.promote(second, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        store.set_fixed_generation(first)
        with store.snapshot() as generation_id:
            assert generation_id == first
        assert store.generation_binding()["generation_id"] == first


@requires_db
def test_generation_store_refuses_mutation_and_legacy_is_never_an_active_fallback(manager) -> None:
    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        with pytest.raises(NoActiveGeneration, match="no active generation"):
            store.query_dense([1.0] * 64, 1)
        with pytest.raises(ImmutableGenerationError):
            store.upsert([], [])


@requires_db
def test_production_rejects_an_unverified_embedder_identity(manager) -> None:
    data = b"unverified development source"
    manifest = _manifest(manager.tenant_id, data)
    unverified = PipelineIdentity(
        EmbedderIdentity(
            "fixture",
            "mutable-model-alias",
            64,
            unverified_reason="development-only test identity",
        ),
        ChunkerIdentity("paragraph-pack", 1, {"max_chars": 800, "overlap": 80}),
    )
    production = GenerationManager(
        TEST_DSN, manager.tenant_id, actor="pytest", environment="production"
    )

    with pytest.raises(UnverifiedPipelineError):
        production.create(manifest, unverified)
    with pytest.raises(GenerationError, match="allow_unverified=True"):
        manager.create(manifest, unverified)
    generation = manager.create(manifest, unverified, allow_unverified=True)
    assert generation.state == GenerationState.BUILDING


@requires_db
def test_production_refuses_an_unverified_embedder_identity_even_when_allowed(manager) -> None:
    """`allow_unverified=True` never admits a mutable embedder identity to a production build.

    The test above also meets the development check that demands `allow_unverified=True`, so
    without the production identity check it fails with that check's error instead. Passing the
    flag leaves `require_production_identity` as the only refusal.
    Red proof: `red_proofs.toml#production-identity-enforcement-is-removed`.
    """
    manifest = _manifest(manager.tenant_id, b"unverified production source")
    unverified = PipelineIdentity(
        EmbedderIdentity(
            "fixture",
            "mutable-model-alias",
            64,
            unverified_reason="development-only test identity",
        ),
        ChunkerIdentity("paragraph-pack", 1, {"max_chars": 800, "overlap": 80}),
    )
    production = GenerationManager(
        TEST_DSN, manager.tenant_id, actor="pytest", environment="production"
    )

    with pytest.raises(UnverifiedPipelineError, match="immutable embedder revision"):
        production.create(manifest, unverified, allow_unverified=True)


@requires_db
def test_generation_cli_build_validate_promote_and_list(
    manager, tmp_path, monkeypatch, capsys
) -> None:
    data = b"CLI generation source"
    manifest = _manifest(manager.tenant_id, data)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    reader = _reader(manifest, data)
    monkeypatch.setattr(
        S3ObjectReader,
        "from_environment",
        classmethod(lambda cls: reader),
    )
    base = [
        "--serving-dsn",
        TEST_DSN,
        "--tenant",
        manager.tenant_id,
        "--embedder",
        "hashing",
    ]

    cli_main([*base, "generation", "build", str(manifest_path)])
    output = capsys.readouterr().out
    match = re.search(r"built (gen_[0-9a-f]+):", output)
    assert match is not None
    generation_id = match.group(1)

    cli_main([*base, "generation", "validate", generation_id])
    assert f"ready {generation_id}" in capsys.readouterr().out
    cli_main(
        [
            *base,
            "generation",
            "promote",
            generation_id,
            "--unsafe-development-promotion",
        ]
    )
    assert f"active generation: {generation_id}" in capsys.readouterr().out
    cli_main([*base, "generation", "list"])
    listing = capsys.readouterr().out
    assert generation_id in listing and "active" in listing


@requires_db
def test_generation_build_reports_progress_on_stderr_and_keeps_stdout_to_the_summary(
    manager, tmp_path, monkeypatch, capsys
) -> None:
    """Invariant: progress goes to stderr; stdout stays the one summary line scripts parse.

    Red proof:
    `tests/test_generations.py::test_generation_build_reports_progress_on_stderr_and_keeps_stdout_to_the_summary`
    failed on `assert "[build]" not in captured.out` with the CLI's reporter mutated to
    `BuildProgressReporter(sys.stdout)` in `recall/cli_commands/generation_cmd.py`, and passed
    restored.
    """
    data = b"CLI generation source"
    manifest = _manifest(manager.tenant_id, data)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    reader = _reader(manifest, data)
    monkeypatch.setattr(S3ObjectReader, "from_environment", classmethod(lambda cls: reader))

    cli_main(
        [
            "--serving-dsn",
            TEST_DSN,
            "--tenant",
            manager.tenant_id,
            "--embedder",
            "hashing",
            "generation",
            "build",
            str(manifest_path),
        ]
    )
    captured = capsys.readouterr()

    assert "[build]" not in captured.out
    assert re.fullmatch(
        r"built (?P<generation_id>gen_[0-9a-f]+): 1 objects, 1 chunks, 0 objects reused; "
        r"run `recall --tenant TENANT generation validate GENERATION_ID` with "
        rf"tenant {re.escape(repr(manager.tenant_id))} and generation '(?P=generation_id)', "
        r"using the same database selection\n",
        captured.out.split("\n", 1)[0] + "\n",
    )
    assert "[build] plan: 1 objects; up to 0 reusable" in captured.err
    assert "[build] done: object 1/1, reused 0, embedded 1" in captured.err


@requires_db
def test_forget_erases_a_source_that_has_left_the_active_generation(
    manager, monkeypatch, capsys
) -> None:
    """Erasure must not be filtered by what the ACTIVE generation can currently see.

    A source that dropped out of the newest build still has rows in the previous
    generation, and it is exactly that source whose erasure request most needs the
    tombstone: without one, `_is_tombstoned` returns False and the next build happily
    re-ingests it. Filtering the request through `source_content_hashes()` (which is
    scoped to one generation) classified such a source as "not found", so no tombstone
    was written, nothing was deleted, and the command reported success.
    """
    embedder = _Embedder(1)
    first_data = b"---\nstatus: current\n---\nthe memo to erase"
    first_manifest = _manifest(manager.tenant_id, first_data, version="v1")
    first = _ready(
        manager, first_manifest, _pipeline("model-a"), _reader(first_manifest, first_data), embedder
    )
    manager.promote(first, unsafe_development=True)
    memo_uri = first_manifest.objects[0].uri

    # A newer generation built from a corpus that no longer contains memo.md.
    second_data = b"a different document"
    second_manifest = IndexManifestV1(
        manager.tenant_id,
        "corpus-v2",
        (
            ManifestObjectV1(
                f"s3://approved/corpora/{manager.tenant_id}/notes.md",
                "v2",
                "text/markdown",
                len(second_data),
                hashlib.sha256(second_data).hexdigest(),
            ),
        ),
    )
    second_reader = S3ObjectReader(
        _S3({("approved", f"corpora/{manager.tenant_id}/notes.md", "v2"): second_data}),
        S3Allowlist.parse("approved/corpora/"),
    )
    second = _ready(manager, second_manifest, _pipeline("model-a"), second_reader, embedder)
    manager.promote(second, unsafe_development=True)

    store = GenerationStore(TEST_DSN, embedder.dim, tenant=manager.tenant_id)
    try:
        # Invisible to the active generation, which is what the old filter keyed on...
        assert memo_uri not in store.source_content_hashes()
    finally:
        store.close()
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        # ...but its rows are still on disk in the previous generation.
        before = conn.execute(
            "SELECT count(*) FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s",
            (manager.tenant_id, memo_uri),
        ).fetchone()[0]
    assert before > 0

    monkeypatch.setenv("RECALL_ENV", "production")
    cli_main(
        ["--serving-dsn", TEST_DSN, "--tenant", manager.tenant_id, "--embedder", "hashing",
         "forget", memo_uri, "--yes"]
    )
    capsys.readouterr()

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        after = conn.execute(
            "SELECT count(*) FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s",
            (manager.tenant_id, memo_uri),
        ).fetchone()[0]
        tombstoned = conn.execute(
            "SELECT count(*) FROM recall_source_tombstones WHERE tenant_id = %s AND source_uri = %s",
            (manager.tenant_id, memo_uri),
        ).fetchone()[0]
    assert after == 0, "chunks in a non-active generation survived the erasure"
    assert tombstoned == 1, "no tombstone was written, so the next build will re-ingest it"


@requires_db
def test_forget_refuses_a_source_no_generation_ever_held(manager, monkeypatch, capsys) -> None:
    """A typo must not write a tombstone, because a tombstone cannot be undone.

    Nothing in the package deletes from `recall_source_tombstones`, there is no `unforget`
    command, and `build()` skips every manifest entry a tombstone matches. So tombstoning an
    unknown URI would silently and irreversibly bar it from every future build. Erasure must
    widen its existence check to all generations, not abandon it.
    """
    embedder = _Embedder(1)
    data = b"---\nstatus: current\n---\nkeep me"
    manifest = _manifest(manager.tenant_id, data, version="v1")
    generation = _ready(manager, manifest, _pipeline("model-a"), _reader(manifest, data), embedder)
    manager.promote(generation, unsafe_development=True)
    typo = manifest.objects[0].uri + "d"

    monkeypatch.setenv("RECALL_ENV", "production")
    cli_main(
        ["--serving-dsn", TEST_DSN, "--tenant", manager.tenant_id, "--embedder", "hashing",
         "forget", typo, "--yes"]
    )
    out = capsys.readouterr().out

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        tombstones = conn.execute(
            "SELECT count(*) FROM recall_source_tombstones WHERE tenant_id = %s",
            (manager.tenant_id,),
        ).fetchone()[0]
    assert tombstones == 0, "a typo wrote an irreversible tombstone"
    assert "NOT tombstoned" in out
    # The real source is untouched and still erasable.
    assert manager.get(generation).state == "active"


@requires_db
def test_forget_refuses_a_blank_source_before_erasing_anything(
    manager, monkeypatch, capsys
) -> None:
    """`recall forget "$A" "$B" --yes` with one variable unset must erase nothing.

    delete_sources commits one transaction per source, so validating late meant the first
    source was erased, GenerationManager.forget raised on the empty string, the remaining
    sources were never reached, and the report line never printed because it sat inside the
    statement that raised.
    """
    embedder = _Embedder(1)
    data = b"---\nstatus: current\n---\nkeep me"
    manifest = _manifest(manager.tenant_id, data, version="v1")
    generation = _ready(manager, manifest, _pipeline("model-a"), _reader(manifest, data), embedder)
    manager.promote(generation, unsafe_development=True)
    real = manifest.objects[0].uri

    monkeypatch.setenv("RECALL_ENV", "production")
    with pytest.raises(SystemExit, match="empty source argument"):
        cli_main(
            ["--serving-dsn", TEST_DSN, "--tenant", manager.tenant_id, "--embedder", "hashing",
             "forget", real, "", "--yes"]
        )
    capsys.readouterr()

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        survived = conn.execute(
            "SELECT count(*) FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s",
            (manager.tenant_id, real),
        ).fetchone()[0]
        tombstones = conn.execute(
            "SELECT count(*) FROM recall_source_tombstones WHERE tenant_id = %s",
            (manager.tenant_id,),
        ).fetchone()[0]
    assert survived > 0, "the valid source was erased despite the malformed request"
    assert tombstones == 0


@requires_db
def test_forget_erases_a_source_that_chunked_to_nothing(manager, monkeypatch, capsys) -> None:
    """Chunk rows are not the corpus; the manifest is.

    An object whose body chunks to nothing is built as `empty_objects` and writes no row to
    recall_chunks_v1. Checking only chunk rows therefore called it a typo, refused the
    erasure, wrote no tombstone, and let the next build ingest it the moment its content
    changed: the same class STAKES-001 closed, reached from a different direction.
    """
    embedder = _Embedder(1)
    body = b"---\nstatus: current\n---\nreal content"
    blank = b"---\nstatus: current\n---\n"
    tenant = manager.tenant_id
    manifest = IndexManifestV1(
        tenant,
        "corpus-v1",
        (
            ManifestObjectV1(f"s3://approved/corpora/{tenant}/memo.md", "v1", "text/markdown",
                             len(body), hashlib.sha256(body).hexdigest()),
            ManifestObjectV1(f"s3://approved/corpora/{tenant}/blank.md", "v1", "text/markdown",
                             len(blank), hashlib.sha256(blank).hexdigest()),
        ),
    )
    reader = S3ObjectReader(
        _S3({
            ("approved", f"corpora/{tenant}/memo.md", "v1"): body,
            ("approved", f"corpora/{tenant}/blank.md", "v1"): blank,
        }),
        S3Allowlist.parse("approved/corpora/"),
    )
    # IndexManifestV1 sorts its objects by URI, so pick by name, not by position.
    blank_uri = next(o.uri for o in manifest.objects if o.uri.endswith("blank.md"))

    generation = manager.create(manifest, _pipeline("model-a"))
    # Mirrors the real chunker: an empty body yields no chunks at all.
    manager.build(generation.generation_id, reader, embedder,
                  lambda text: [] if not text.strip() else [text])
    manager.validate(generation.generation_id)
    manager.promote(generation.generation_id, unsafe_development=True)

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        rows = conn.execute(
            "SELECT count(*) FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s",
            (tenant, blank_uri),
        ).fetchone()[0]
    assert rows == 0, "fixture no longer produces a zero-chunk source"

    monkeypatch.setenv("RECALL_ENV", "production")
    cli_main(["--serving-dsn", TEST_DSN, "--tenant", tenant, "--embedder", "hashing",
              "forget", blank_uri, "--yes"])
    out = capsys.readouterr().out

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        tombstoned = conn.execute(
            "SELECT count(*) FROM recall_source_tombstones "
            "WHERE tenant_id = %s AND source_uri = %s",
            (tenant, blank_uri),
        ).fetchone()[0]
    assert tombstoned == 1, "a source the corpus contains was refused as a typo"
    assert "NOT erased" not in out


@requires_db
def test_forget_refuses_a_url_only_a_failed_generation_names(manager, monkeypatch, capsys) -> None:
    """A FAILED generation's manifest entries must not be tombstonable.

    A failed build may name objects that never existed at the source, and a tombstone is
    permanent, so admitting them would let a URI that was never in the corpus be barred from
    every future build. `building` is deliberately NOT excluded: see the test below.
    """
    data = b"---\nstatus: current\n---\nnever built"
    manifest = _manifest(manager.tenant_id, data, version="v1")
    uri = manifest.objects[0].uri
    generation = manager.create(manifest, _pipeline("model-a"))
    manager.fail(generation.generation_id, "the source object could not be fetched")
    assert manager.get(generation.generation_id).state == "failed"

    monkeypatch.setenv("RECALL_ENV", "production")
    cli_main(
        ["--serving-dsn", TEST_DSN, "--tenant", manager.tenant_id, "--embedder", "hashing",
         "forget", uri, "--yes"]
    )
    out = capsys.readouterr().out

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        tombstoned = conn.execute(
            "SELECT count(*) FROM recall_source_tombstones WHERE tenant_id = %s",
            (manager.tenant_id,),
        ).fetchone()[0]
    assert tombstoned == 0, "a failed generation's manifest entry got a permanent tombstone"
    assert "NOT tombstoned" in out


@requires_db
def test_every_live_state_is_erasable_and_only_failed_is_not(manager) -> None:
    """Both directions of the state list, pinned per state.

    Admitting a state too many is a permanent tombstone on a URI that was never in the
    corpus. Dropping one is the mirror harm and the quieter one: a genuine right-to-erasure
    request answered "check for typos" while the data stays on disk. Only `building` was
    pinned, so `retired` could be dropped with the suite green.

    The iteration domain is EVERY state the schema allows, with the expectation written per
    state, and it is deliberately not derived from `LIVE_MANIFEST_STATES` nor from any
    literal that mirrors it. An earlier version looped over a copy of the live list, so
    dropping `retired` from both the constant and the copy (the edit its own failure message
    invited) removed that state's behavioural check in the same stroke and stayed green.
    Here, dropping a state from the constant leaves its `True` entry standing and turns this
    red; making it green again means writing `False` next to that state, which is an explicit,
    reviewable claim that such a source is not erasable.
    """
    erasable_by_state = {
        "building": True,
        "validating": True,
        "ready": True,
        "active": True,
        "retired": True,
        # A failed build may name objects that never existed at the source, and a tombstone
        # is permanent, so these must never resolve.
        "failed": False,
        # Migration 0008's adopted rows carry a `{"legacy_table": ...}` manifest with no
        # objects; `_legacy_rows_for_identifiers()` is what finds them, not this query.
        "legacy_unverified": False,
    }
    # A state added to EITHER domain must force a decision here rather than fall outside the
    # sweep unnoticed. Both are checked because they fail differently: the enum is what the
    # code can produce, the CHECK constraint is what the database will accept, and a state
    # can be added to one without the other.
    assert {s.value for s in GenerationState} == set(erasable_by_state), (
        "GenerationState and this sweep disagree; decide whether the new state is erasable "
        "and add it above"
    )
    # Found by the COLUMN it covers, not by name. `LIKE '%state%'` matched any constraint whose
    # text merely mentions the column; hardcoding `conname` traded that for a different
    # brittleness, since a later migration that drops and re-adds the constraint under another
    # name would report "found 0" and blame the wrong thing. `state = ANY(conkey)` (membership,
    # not equality) also keeps working if the constraint grows to cover a second column.
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        rows = conn.execute(
            "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conrelid = 'recall_generations'::regclass AND contype = 'c' "
            "AND (SELECT attnum FROM pg_attribute "
            "     WHERE attrelid = 'recall_generations'::regclass AND attname = 'state') "
            "    = ANY(conkey)"
        ).fetchall()
    assert len(rows) == 1, (
        "expected exactly one CHECK constraint covering recall_generations.state, found "
        f"{len(rows)}: {sorted(name for name, _ in rows)}"
    )
    # The definition's SHAPE is matched whole and its members compared as a set, rather than a
    # sub-expression being scraped out of it. Three separate defects came from reading a
    # fragment and treating it as the domain, and each failed OPEN, which is the direction that
    # leaves a live state's erasability undecided:
    #   * `state = ANY (ARRAY[` has no left boundary, so it also matched inside
    #     `prev_state = ANY (ARRAY[`, and `re.search` takes the FIRST hit. The same constraint
    #     with the same widened domain passed or failed on the order of its conjuncts alone.
    #   * a sub-expression is the domain only in a CONJUNCTIVE position. `... OR state =
    #     'archived_v2'` widened what the database accepts to eight states while the scrape
    #     still reported the seven inside the ARRAY.
    #   * the non-greedy `(.*?)\]\)` stopped at the first `])`, including one inside a state
    #     literal, silently truncating the member list.
    # Pinning the rendered SHAPE costs the tolerance for a benign tightening that the fragment
    # scrape was written to buy. That tolerance is what admitted all three, and this constraint
    # guards a PERMANENT tombstone, so any edit to it should be re-read against this map rather
    # than waved through. Narrowing was already caught; it is widening that must not slip.
    #
    # Three assertions, each doing one job, because pinning the definition BYTE for byte did one
    # job too many: it tied the verdict to this map's insertion order, so merely reordering the
    # map (or the migration's ARRAY) without changing either one's CONTENTS went red, carrying
    # the identical message a real widening carries. The only instruction that message offers is
    # "update the map", which is precisely the reflex that must never be applied to a widening.
    shape = re.fullmatch(r"CHECK \(\(state = ANY \(ARRAY\[(.*)\]\)\)\)", rows[0][1])
    assert shape is not None, (
        "the state constraint is no longer a plain membership test over `state` alone. It may "
        "have gained a clause, an OR, or another column, and a sub-expression of it is NOT the "
        f"domain. Re-read it against the map above before changing this.\n  {rows[0][1]}"
    )
    literals = re.findall(r"'((?:[^']|'')*)'::text", shape.group(1))
    # Proves the parse accounted for every byte of the member list rather than stopping early,
    # which is how a `]` inside a literal silently truncated it before.
    assert ", ".join(f"'{literal}'::text" for literal in literals) == shape.group(1), (
        f"could not read the state list as a plain sequence of quoted literals: {shape.group(1)}"
    )
    schema_states = {literal.replace("''", "'") for literal in literals}
    assert schema_states == set(erasable_by_state), (
        "the schema's state domain and this sweep disagree "
        f"(only in schema: {sorted(schema_states - set(erasable_by_state))}; "
        f"only in sweep: {sorted(set(erasable_by_state) - schema_states)}); decide whether "
        "each is erasable and update the map above"
    )

    for state, should_resolve in erasable_by_state.items():
        data = f"---\nstatus: current\n---\nnamed only by a {state} generation".encode()
        manifest = _manifest(manager.tenant_id, data, version="v1")
        uri = manifest.objects[0].uri
        generation = manager.create(manifest, _pipeline("model-a"))
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
            conn.execute(
                "UPDATE recall_generations SET state = %s "
                "WHERE tenant_id = %s AND generation_id = %s",
                (state, manager.tenant_id, generation.generation_id),
            )
        with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
            resolved = store.manifest_uris_matching([uri])
        # `_manifest` derives the URI from the TENANT, so every iteration names the same
        # source. Left in place, the live generations from earlier iterations would keep it
        # resolving and the `failed` case would pass for the wrong reason.
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
            conn.execute(
                "DELETE FROM recall_generations WHERE tenant_id = %s AND generation_id = %s",
                (manager.tenant_id, generation.generation_id),
            )
        if should_resolve:
            assert resolved == frozenset({uri}), (
                f"a source named only by a {state!r} generation did not resolve, so erasing "
                "it would be refused as a typo while the data stays on disk"
            )
        else:
            assert resolved == frozenset(), (
                f"a {state!r} generation's manifest entry resolved, and resolving is what "
                "earns a permanent tombstone"
            )


@requires_db
def test_the_store_itself_refuses_a_url_only_a_failed_generation_names(manager) -> None:
    """The same exclusion, asserted on the surface MCP erasures actually resolve through.

    The test above drives the CLI. When the resolver moved to its own SQL query with its own
    copy of the live-state list, adding `failed` to that copy left the whole forget suite
    green, because nothing drove `sources_for_identifiers` through a failed generation. A
    resolved identifier is exactly what `forget()` converts into a permanent tombstone, so
    the gap was one mutation away from barring a URI that was never in the corpus.
    """
    data = b"---\nstatus: current\n---\nnever built"
    manifest = _manifest(manager.tenant_id, data, version="v1")
    uri = manifest.objects[0].uri
    generation = manager.create(manifest, _pipeline("model-a"))
    manager.fail(generation.generation_id, "the source object could not be fetched")
    assert manager.get(generation.generation_id).state == "failed"

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        assert store.manifest_uris_matching([uri]) == frozenset()
        assert store.sources_for_identifiers([uri]) == {}


@requires_db
def test_a_non_string_manifest_uri_does_not_resolve(manager) -> None:
    """`->>` casts a JSON number to text; `isinstance(uri, str)` does not.

    The manifest column is raw JSONB and nothing revalidates its shape on read, so a
    manifest carrying `{"uri": 123}` made the identifier `123` resolve through SQL while the
    Python path rejected it. Resolving is what earns a permanent tombstone.
    """
    data = b"---\nstatus: current\n---\nshape check"
    manifest = _manifest(manager.tenant_id, data, version="v1")
    generation = manager.create(manifest, _pipeline("model-a"))
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        conn.execute(
            "UPDATE recall_generations SET manifest = %s::jsonb, state = 'ready' "
            "WHERE tenant_id = %s AND generation_id = %s",
            ('{"objects": [{"uri": 123}]}', manager.tenant_id, generation.generation_id),
        )

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        assert store.manifest_uris_matching(["123"]) == frozenset()
        assert store.sources_for_identifiers(["123"]) == {}


@requires_db
@pytest.mark.parametrize("objects", ["null", "5", '"a string"', "true"])
def test_a_malformed_objects_value_does_not_abort_the_erasure(manager, objects) -> None:
    """`jsonb_array_elements` RAISES on a scalar, and this query is now on the CLI path too.

    The `jsonb_typeof(g.manifest->'objects') = 'array'` guard reads like the trap where a
    WHERE clause cannot protect a FROM clause, and nothing could see it: deleting it left the
    whole suite green. It is load-bearing. The manifest column is raw JSONB and nothing
    revalidates its shape on read, so one row like this would turn a right-to-erasure request
    into `InvalidParameterValue: cannot extract elements from a scalar`, aborting the request
    rather than answering it. A MISSING `objects` key is already safe (SQL NULL, zero rows)
    and is NOT what this guards.
    """
    data = b"---\nstatus: current\n---\nmalformed manifest"
    manifest = _manifest(manager.tenant_id, data, version="v1")
    uri = manifest.objects[0].uri
    generation = manager.create(manifest, _pipeline("model-a"))
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        conn.execute(
            "UPDATE recall_generations SET manifest = %s::jsonb, state = 'ready' "
            "WHERE tenant_id = %s AND generation_id = %s",
            (f'{{"objects": {objects}}}', manager.tenant_id, generation.generation_id),
        )

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        assert store.manifest_uris_matching([uri]) == frozenset()


@requires_db
def test_forget_during_a_build_is_honoured_by_that_build(manager, monkeypatch, capsys) -> None:
    """An erasure issued while a generation is BUILDING must land in that build.

    `building` is the state a generation occupies for the whole of its ingest, and build()
    re-checks `_is_tombstoned` per object exactly so a concurrent erasure takes effect.
    Excluding `building` from the existence check made the request answer "check for typos",
    write no tombstone, and let the build index the content the user asked to erase.
    """
    embedder = _Embedder(1)
    data = b"---\nstatus: current\n---\nthe user asked for this to be erased"
    manifest = _manifest(manager.tenant_id, data, version="v1")
    uri = manifest.objects[0].uri
    generation = manager.create(manifest, _pipeline("model-a"))
    assert manager.get(generation.generation_id).state == "building"

    monkeypatch.setenv("RECALL_ENV", "production")
    cli_main(
        ["--serving-dsn", TEST_DSN, "--tenant", manager.tenant_id, "--embedder", "hashing",
         "forget", uri, "--yes"]
    )
    capsys.readouterr()

    stats = manager.build(
        generation.generation_id, _reader(manifest, data), embedder, lambda text: [text]
    )
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        surviving = conn.execute(
            "SELECT count(*) FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s",
            (manager.tenant_id, uri),
        ).fetchone()[0]
        tombstoned = conn.execute(
            "SELECT count(*) FROM recall_source_tombstones WHERE tenant_id = %s",
            (manager.tenant_id,),
        ).fetchone()[0]
    assert tombstoned == 1, "the erasure was refused, so the build had nothing to honour"
    assert stats.tombstoned_objects == 1
    assert surviving == 0, "the build indexed content the user had asked to erase"


@requires_db
def test_forget_erases_rows_adopted_from_the_v08_table(manager, monkeypatch, capsys) -> None:
    """Migration 0008 adopts a v0.8 install's rows IN PLACE, and they must stay erasable.

    Those rows never enter recall_chunks_v1, and the `legacy_unverified` generation carries a
    `{"legacy_table": ...}` manifest with no `objects`, so neither the chunk probe nor the
    manifest probe can see them. Production `forget` answered an erasure request for one with
    "check for typos" about data the tenant demonstrably holds, and widening the check alone
    would have written the tombstone while leaving the rows on disk.
    """
    tenant = manager.tenant_id
    uri = "/legacy/adopted-note.md"
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        conn.execute(
            "INSERT INTO chunks (tenant_id, id, source, text, embedding) "
            "VALUES (%s, %s, %s, %s, %s)",
            # `chunks` is vector(64) here: the CLI below runs with --embedder hashing.
            (tenant, f"legacy-{uuid.uuid4().hex[:8]}", uri, "adopted body",
             "[" + ",".join(["0.0"] * 63) + ",1.0]"),
        )
        seeded = conn.execute(
            "SELECT count(*) FROM chunks WHERE tenant_id = %s AND source = %s", (tenant, uri)
        ).fetchone()[0]
    assert seeded == 1

    monkeypatch.setenv("RECALL_ENV", "production")
    cli_main(
        ["--serving-dsn", TEST_DSN, "--tenant", tenant, "--embedder", "hashing",
         "forget", uri, "--yes"]
    )
    out = capsys.readouterr().out

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        surviving = conn.execute(
            "SELECT count(*) FROM chunks WHERE tenant_id = %s AND source = %s", (tenant, uri)
        ).fetchone()[0]
        tombstoned = conn.execute(
            "SELECT count(*) FROM recall_source_tombstones "
            "WHERE tenant_id = %s AND source_uri = %s",
            (tenant, uri),
        ).fetchone()[0]
    assert surviving == 0, "the adopted v0.8 rows survived an erasure that reported success"
    assert tombstoned == 1, "no tombstone, so a later build could reintroduce the source"
    assert "NOT erased" not in out


@requires_db
def test_mcp_and_cli_erasure_agree_on_an_adopted_v08_tenant(manager) -> None:
    """The two erasure surfaces must not disagree about the same tenant's data.

    Migration 0008 adopts a v0.8 install's rows IN PLACE, so a tenant can hold data with no
    active generation at all. `sources_for_identifiers` was scoped to the ACTIVE generation of
    recall_chunks_v1, so the MCP `recall_forget` raised NoActiveGeneration and left the rows on
    disk, while `recall forget` erased them. A hosted deployment exposes the MCP surface.
    """
    from recall_mcp.service import forget_memory

    tenant = manager.tenant_id
    uri = "/legacy/mcp-adopted.md"
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        for suffix in ("a", "b"):
            conn.execute(
                "INSERT INTO chunks (tenant_id, id, source, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                (tenant, f"legacy-{suffix}-{uuid.uuid4().hex[:8]}", uri, "adopted body",
                 "[" + ",".join(["0.0"] * 63) + ",1.0]"),
            )

    store = GenerationStore(TEST_DSN, 64, tenant=tenant)
    try:
        # The tenant genuinely has no active generation; this must resolve, not raise.
        assert store.sources_for_identifiers([uri]) == {uri: [uri]}
        result = forget_memory(store, [uri])
    finally:
        store.close()

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        surviving = conn.execute(
            "SELECT count(*) FROM chunks WHERE tenant_id = %s AND source = %s", (tenant, uri)
        ).fetchone()[0]
        tombstoned = conn.execute(
            "SELECT count(*) FROM recall_source_tombstones "
            "WHERE tenant_id = %s AND source_uri = %s",
            (tenant, uri),
        ).fetchone()[0]
    assert surviving == 0, "the MCP erasure surface left adopted v0.8 rows on disk"
    assert tombstoned == 1
    assert result.chunks_removed == 2
    assert uri in result.sources_removed


@requires_db
def test_mcp_forget_during_a_build_is_honoured_by_that_build(manager) -> None:
    """The MCP erasure surface must honour a mid-build erasure, as the CLI does.

    `build()` opens a transaction per manifest entry, so mid-build NOTHING has rows yet for an
    object it has not reached. Resolving erasure identifiers on chunk rows alone therefore
    answered "not found", wrote no tombstone, and let the build index the very content the user
    asked to erase -- while `recall forget`, which consults the manifest, erased it. Two
    erasure surfaces disagreeing on the same request.
    """
    from recall_mcp.service import forget_memory

    embedder = _Embedder(1)
    data = b"---\nstatus: current\n---\nthe user asked for this to be erased"
    manifest = _manifest(manager.tenant_id, data, version="v1")
    uri = manifest.objects[0].uri
    generation = manager.create(manifest, _pipeline("model-a"))
    assert manager.get(generation.generation_id).state == "building"

    store = GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id)
    try:
        # No chunk rows exist yet, so this only resolves via the manifest.
        assert store.sources_for_identifiers([uri]) == {uri: [uri]}
        result = forget_memory(store, [uri])
    finally:
        store.close()
    assert result.sources_removed == [uri]

    stats = manager.build(
        generation.generation_id, _reader(manifest, data), embedder, lambda text: [text]
    )
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        surviving = conn.execute(
            "SELECT count(*) FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s",
            (manager.tenant_id, uri),
        ).fetchone()[0]
        tombstoned = conn.execute(
            "SELECT count(*) FROM recall_source_tombstones WHERE tenant_id = %s",
            (manager.tenant_id,),
        ).fetchone()[0]
    assert tombstoned == 1, "the MCP erasure wrote no tombstone, so the build had nothing to honour"
    assert stats.tombstoned_objects == 1
    assert surviving == 0, "the build indexed content the user had asked to erase via MCP"


@requires_db
def test_repeating_an_erasure_does_not_move_when_it_happened(manager) -> None:
    """`erased_at` records WHEN an irreversible action occurred; a repeat must not move it.

    The tombstone was written `ON CONFLICT DO UPDATE SET erased_at = EXCLUDED.erased_at`, so
    re-issuing a forget rewrote the timestamp and the event id. Once the manifest fallback
    made an already-erased source resolve again, any repeat silently drifted the recorded
    moment of a right-to-erasure action forward. The repeat is still recorded, as its own
    audit event.
    """
    embedder = _Embedder(1)
    data = b"---\nstatus: current\n---\nerase me"
    manifest = _manifest(manager.tenant_id, data, version="v1")
    uri = manifest.objects[0].uri
    generation = _ready(manager, manifest, _pipeline("model-a"), _reader(manifest, data), embedder)
    manager.promote(generation, unsafe_development=True)

    first = manager.forget(uri)
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        original = conn.execute(
            "SELECT erased_at, event_id FROM recall_source_tombstones "
            "WHERE tenant_id = %s AND source_uri = %s",
            (manager.tenant_id, uri),
        ).fetchone()
    assert first.chunks_removed > 0

    second = manager.forget(uri)
    assert second.chunks_removed == 0
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        after = conn.execute(
            "SELECT erased_at, event_id FROM recall_source_tombstones "
            "WHERE tenant_id = %s AND source_uri = %s",
            (manager.tenant_id, uri),
        ).fetchone()
        events = conn.execute(
            "SELECT count(*) FROM recall_audit_events "
            "WHERE tenant_id = %s AND event_type = 'source_forgotten'",
            (manager.tenant_id,),
        ).fetchone()[0]
    assert after == original, "repeating the erasure moved when it was recorded as happening"
    assert events == 2, "the repeat should still be audited, just not restamp the tombstone"


class _AsymmetricEmbedder(_Embedder):
    """Records which encoder the generation builder reached for.

    Indexing writes PASSAGES. A generation built with the query encoder stores vectors from the
    wrong side of an asymmetric model: same width, plausible cosines, quietly worse retrieval,
    and no error anywhere to say so.
    """

    def __init__(self) -> None:
        super().__init__(1)
        self.used: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.used.append("embed")
        return super().embed(texts)

    def embed_query(self, text: str) -> list[float]:
        self.used.append("embed_query")
        return super().embed([text])[0]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        self.used.append("embed_passages")
        return super().embed(texts)


@requires_db
def test_a_generation_is_built_with_the_passage_encoder(manager) -> None:
    data = b"---\nstatus: current\n---\nan immutable memo indexed as a passage"
    manifest = _manifest(manager.tenant_id, data)
    embedder = _AsymmetricEmbedder()

    _ready(manager, manifest, _pipeline("model-a"), _reader(manifest, data), embedder)

    assert embedder.used == ["embed_passages"]


# --- reuse must not carry a pre-fix body into a new generation --------------------------------
#
# `_reuse_source` is keyed on (tenant, uri, sha256, pipeline_fingerprint) and returns BEFORE
# `parse_frontmatter` runs. None of those four terms moved when the frontmatter pairing rule
# changed, so a markdown object whose leading `---` stopped being read as a fence would carry
# its truncated chunk set into every future generation. `recall.index`'s own trigger does not
# reach this path: it is a different freshness guard entirely.
#
# These three are pure. The call site is covered by the DB-gated test directly below them: the
# two pre-existing reuse tests do NOT reach it, because neither uses a payload for which
# `_body_rule_changed` is True, so without that test the guard could be deleted outright and the
# whole suite would stay green, database or no database.


def test_a_markdown_object_whose_pairing_changed_refuses_reuse() -> None:
    text = "---\n\n# Release notes\n\nProse the old rule deleted.\n\n---\n\nTail.\n"
    assert _body_rule_changed("text/markdown", text) is True


def test_an_ordinary_markdown_object_still_reuses() -> None:
    # The common case. A spurious True here rebuilds a whole corpus for nothing.
    assert _body_rule_changed("text/markdown", "---\nvalid_until: 2030-01-01\n---\nbody\n") is False
    assert _body_rule_changed("text/markdown", "# Title\n\nbody\n") is False


@requires_db
def test_legacy_derived_evidence_is_rebuilt_once_before_generation_reuse(manager) -> None:
    """FIX-001: d8d0bc04c fails reused_objects == 0 after a pre-fix chunk set is seeded.

    The unchanged source and pipeline must not carry an old contaminated chunk into a new
    generation. The repaired generation must then be reusable without embedding again.
    """
    data = b"# Memo\n\nAuthored evidence.\n\n<!-- recall:derived -->\nstatus: adopted\n<!-- /recall:derived -->\n"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)
    with manager._connect() as conn, conn.transaction():
        conn.execute(
            "UPDATE recall_chunks_v1 SET text = %s, metadata = metadata - %s "
            "WHERE tenant_id = %s AND generation_id = %s",
            (data.decode(), "body_rule_version", manager.tenant_id, first),
        )
    second = manager.create(manifest, pipeline)
    stats = manager.build(second.generation_id, reader, _Embedder(9), lambda text: [text])
    assert stats.reused_objects == 0, "pre-fix machine evidence was reused"
    with manager._connect() as conn:
        texts = conn.execute(
            "SELECT text FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s",
            (manager.tenant_id, second.generation_id),
        ).fetchall()
    assert texts and all("recall:derived" not in row[0] for row in texts)
    manager.validate(second.generation_id)
    manager.promote(second.generation_id, unsafe_development=True)
    third = manager.create(manifest, pipeline)
    embedder = _Embedder(11)
    assert manager.build(third.generation_id, reader, embedder, lambda text: [text]).reused_objects == 1
    assert embedder.calls == 0


def test_a_non_markdown_object_is_never_reparsed_so_it_always_reuses() -> None:
    # `parse_frontmatter` is only applied to markdown media types, so a text/plain object
    # carrying the same bytes never had a frontmatter block to lose.
    text = "---\n\n# Release notes\n\nProse.\n\n---\n\nTail.\n"
    assert _body_rule_changed("text/plain", text) is False


@requires_db
def test_a_thematic_break_object_is_never_reused_into_a_new_generation(manager) -> None:
    """The assertion that dies if `_body_rule_changed` is removed from the build loop.

    Reuse is keyed on the object's bytes, and those did not change when the frontmatter pairing
    rule did. Without the guard this object would carry the chunk set built under the old rule,
    with its whole first section missing, into every generation built afterwards.
    """
    data = b"---\n\n# Release notes\n\nProse the old rule deleted.\n\n---\n\nTail.\n"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)
    with manager._connect() as conn, conn.transaction():
        conn.execute(
            "UPDATE recall_chunks_v1 SET metadata = metadata - %s "
            "WHERE tenant_id = %s AND generation_id = %s",
            ("body_rule_version", manager.tenant_id, first),
        )

    must_run = _Embedder(9)
    second = manager.create(manifest, pipeline)
    stats = manager.build(second.generation_id, reader, must_run, lambda text: [text])

    assert stats.reused_objects == 0, "an object whose body moved must not be reused"
    assert must_run.calls == 1, "it must be re-chunked and re-embedded, not copied"

    manager.validate(second.generation_id)
    manager.promote(second.generation_id, unsafe_development=True)

    reused_after_repair = _Embedder(11)
    third = manager.create(manifest, pipeline)
    third_stats = manager.build(third.generation_id, reader, reused_after_repair, lambda text: [text])

    assert third_stats.reused_objects == 1, "the repaired source should reuse on later generations"
    assert reused_after_repair.calls == 0, "reuse should avoid a second repair re-embed"


@requires_db
def test_markdown_build_strips_the_derived_block_before_chunking(manager) -> None:
    """`recall/generations.py:501` is the site the design doc calls "not optional": `recall
    index` is refused under RECALL_ENV=production (`recall/cli.py:1209`), so this S3 build path
    is the one build path that runs in production. Two markdown objects carry the SAME prose;
    one also carries a well-formed derived block. If the markdown branch regressed to
    `body = text`, or reordered to chunk before stripping, the blocked object's chunk would carry
    the fence lines and this comparison would diverge.
    """
    tenant = manager.tenant_id
    frontmatter = "---\nstatus: current\n---\n"
    prose = (
        "# Retention\n\n"
        "The 90 day retention window is fully documented in this paragraph, long enough to "
        "stand as a chunk of its own.\n"
    )
    block = render_derived_block(
        [
            DerivedEntry(
                head="status",
                value="adopted",
                proposal="a" * 64,
                provider="recall.deterministic@session3-v1",
                reviewer="giulio",
                at="2026-08-11T09:14:22Z",
            )
        ]
    )
    plain_data = (frontmatter + prose).encode("utf-8")
    blocked_data = (frontmatter + prose + "\n" + block).encode("utf-8")
    plain_uri = f"s3://approved/corpora/{tenant}/plain.md"
    blocked_uri = f"s3://approved/corpora/{tenant}/blocked.md"
    manifest = IndexManifestV1(
        tenant,
        "corpus-v1",
        (
            ManifestObjectV1(plain_uri, "v1", "text/markdown", len(plain_data),
                             hashlib.sha256(plain_data).hexdigest()),
            ManifestObjectV1(blocked_uri, "v1", "text/markdown", len(blocked_data),
                             hashlib.sha256(blocked_data).hexdigest()),
        ),
    )
    reader = S3ObjectReader(
        _S3({
            ("approved", f"corpora/{tenant}/plain.md", "v1"): plain_data,
            ("approved", f"corpora/{tenant}/blocked.md", "v1"): blocked_data,
        }),
        S3Allowlist.parse("approved/corpora/"),
    )
    embedder = _Embedder(1)

    generation_id = _ready(manager, manifest, _pipeline("model-a"), reader, embedder)

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        rows = conn.execute(
            "SELECT source_uri, chunk_ordinal, text FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s ORDER BY source_uri, chunk_ordinal",
            (tenant, generation_id),
        ).fetchall()

    plain_texts = [text for uri, _, text in rows if uri == plain_uri]
    blocked_texts = [text for uri, _, text in rows if uri == blocked_uri]
    assert plain_texts, "the plain source produced no chunks"
    assert blocked_texts == plain_texts


@requires_db
def test_iter_chunks_wraps_its_server_side_cursor_in_a_transaction(manager) -> None:
    """`GenerationStore.iter_chunks` overrides the base method and dropped its transaction.

    `PgVectorStore.iter_chunks` opens `conn.transaction()` around the named cursor, and says why
    four lines above it: "a server-side cursor is transaction-scoped, and under autocommit each
    FETCH would otherwise land in its own transaction, where the cursor no longer exists". The
    override kept the cursor and lost the transaction, so on the autocommit connections this store
    uses, `DECLARE CURSOR` fails outright.

    Measured on the host before this test existed: **five of the ten MCP tools** were unusable under
    `RECALL_ENV=production` — `recall_reasoning_query`, `_projection`, `_proposals`, `_audit` and
    `recall_rewrite_plan` — every one of them reporting `DECLARE CURSOR can only be used in
    transaction blocks`. The same tools worked under `development`, because that path builds a
    `PgVectorStore` instead. Production is the ONLY mode that selects `GenerationStore`, so the
    defect was invisible to any test that did not ask for it.

    Sibling of `test_cosines_for_matches_query_dense_on_the_generation_store`: both are overrides
    that inherited a behaviour and silently discarded part of it.
    """
    data = b"alpha generation text"
    manifest = _manifest(manager.tenant_id, data)
    generation = _ready(
        manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1)
    )
    manager.promote(generation, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        # Consuming the iterator is the point: the failure is raised by DECLARE, and a lazy
        # generator that is never advanced would pass while the tool it backs still breaks.
        chunks = list(store.iter_chunks())

        # ⚠️ AND the transaction must be RELEASED, which is a separate claim from "one was open".
        # `conn.execute("BEGIN")` in place of `conn.transaction()` satisfies DECLARE and returns
        # every row, so the assertions above alone cannot tell a fix from a leak — it just leaves
        # the connection `idle in transaction` forever. This repository has already lost days to
        # exactly that shape: a 5-day idle-in-transaction backend pinned the xmin horizon of a
        # 205 GB production database and blocked every vacuum on it.
        assert store._direct.info.transaction_status == TransactionStatus.IDLE, (
            "iter_chunks left the connection in a transaction after the iterator was exhausted"
        )

    assert chunks, "iter_chunks yielded nothing for an active generation"
    assert all(c.text for c in chunks)


@requires_db
def test_the_reclaim_never_touches_a_generation_another_path_built(manager) -> None:
    """⛔ **Critical: the desktop reclaim could destroy a corpus it did not create.**

    `superseded_ready_generations` selected on STATE ALONE, and `abandon` protects only the
    tenant's active and previous generations. A generation that was built and validated but
    deliberately NEVER promoted is in neither — and that is exactly what a degraded wizard install
    leaves behind, because `recall/wizard/pipeline.py` skips `promote` when the corpus did not
    certify so an operator can promote it later.

    One refused desktop upload would abandon it, `gc` would collect it, and the chunk rows would
    cascade away. The only previous test asserted on `inspect.getsource(...)` containing a literal
    string, which cannot observe what the loop selects — so this one builds the two generations and
    asks.
    """
    data = b"ready generation"

    def ready(payload: bytes, corpus_version: str) -> str:
        manifest = _manifest(manager.tenant_id, payload, corpus_version=corpus_version)
        return _ready(manager, manifest, _pipeline("model-a"), _reader(manifest, payload), _Embedder(1))

    somebody_elses = ready(data, "wizard-2026-01-01")
    also_mine = ready(data + b" two", "desktop-aaa111")
    mine = ready(data + b" three", "desktop-bbb222")

    unconfined = manager.superseded_ready_generations(mine)
    confined = manager.superseded_ready_generations(mine, corpus_version_prefix="desktop-")

    assert somebody_elses in unconfined, "the fixture must actually reproduce the hazard"
    assert somebody_elses not in confined, (
        "a generation another path built and deliberately left READY must survive the desktop "
        "reclaim; abandoning it makes gc delete a corpus this path never created"
    )
    # ⛔ **The positive half, which the first version of this test did not have.** Without it a
    # filter that returns NOTHING satisfies every other assertion here, and that filter is precisely
    # the mutation that disables the reclaim and reopens the unbounded-growth leak the confinement
    # was added alongside. An exclusion test with no inclusion test cannot tell a working guard from
    # a disabled one.
    assert also_mine in confined, (
        "a generation THIS path built must still be reclaimed; a filter that excludes everything "
        "passes the exclusion assertions above while leaking a full corpus copy per upload"
    )
    assert mine not in confined, "the generation being kept must never be in its own reclaim list"


def test_two_ingests_into_one_tenant_cannot_overlap(manager: GenerationManager) -> None:
    """⛔ **The lost update, reproduced — this is what took the finding out of UNCERTAIN.**

    Nothing serialised `servable_manifest()` through `promote`. Two uploads to one tenant both read
    the same base manifest M, built M+A and M+B, and whichever promoted second retired the other.
    The loser's files were gone from the live corpus while its tool call had already returned
    success. Nothing counted it, because nothing had vanished — `_vanished_note` reports 0 and is
    right to, which is why this shape is worse than a drop.

    `recall_ingest` runs each tool body through `anyio.to_thread.run_sync`, so two calls genuinely
    execute in parallel worker threads; this drives the same primitive from two threads.
    """
    import threading

    order: list[str] = []
    inside = threading.Event()
    release = threading.Event()
    failed: list[BaseException] = []

    def first() -> None:
        try:
            with manager.tenant_ingest_lock():
                order.append("first-in")
                inside.set()
                release.wait(timeout=10)
                order.append("first-out")
        except BaseException as exc:  # noqa: BLE001 - reported through `failed`
            failed.append(exc)

    def second() -> None:
        try:
            inside.wait(timeout=10)
            with manager.tenant_ingest_lock(wait_seconds=10):
                order.append("second-in")
        except BaseException as exc:  # noqa: BLE001 - reported through `failed`
            failed.append(exc)

    one = threading.Thread(target=first)
    two = threading.Thread(target=second)
    one.start()
    two.start()
    inside.wait(timeout=10)
    # The second thread is now blocked on the lock. Give it room to get it wrong.
    time.sleep(1.0)
    assert "second-in" not in order, (
        "the second ingest entered while the first still held the tenant: both would seed from the "
        "same base manifest and the second to promote would silently retire the first"
    )
    release.set()
    one.join(timeout=15)
    two.join(timeout=15)

    assert not failed, failed
    assert order == ["first-in", "first-out", "second-in"], order


def test_a_second_ingest_refuses_rather_than_hanging(manager: GenerationManager) -> None:
    """⚠️ A bounded wait, then a refusal that says what to do.

    The caller is an interactive upload inside an MCP tool call, where an unbounded wait is
    indistinguishable from a hang. A short wait absorbs two clicks in quick succession; past that,
    saying so is honest. The message must name the tenant and tell the user to retry.
    """
    import threading

    from recall.generations import ConcurrentIngest

    holding = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with manager.tenant_ingest_lock():
            holding.set()
            release.wait(timeout=10)

    keeper = threading.Thread(target=hold)
    keeper.start()
    try:
        assert holding.wait(timeout=10)
        started = time.monotonic()
        with pytest.raises(ConcurrentIngest) as caught:
            with manager.tenant_ingest_lock(wait_seconds=0.5):
                pass
        waited = time.monotonic() - started
    finally:
        release.set()
        keeper.join(timeout=15)

    assert waited < 5, f"it must refuse promptly, not hang; waited {waited:.1f}s"
    assert manager.tenant_id in str(caught.value)
    assert "try again" in str(caught.value).lower()


def test_the_lock_is_released_when_the_ingest_raises(manager: GenerationManager) -> None:
    """A failed upload must not wedge the tenant against every later one."""
    with pytest.raises(RuntimeError):
        with manager.tenant_ingest_lock():
            raise RuntimeError("the build blew up")

    # Immediately re-acquirable: if the finally did not fire, this refuses.
    with manager.tenant_ingest_lock(wait_seconds=1.0):
        pass


def test_forget_scrubs_the_learned_sparse_sidecar_rows(manager) -> None:
    """Erasure reaches the sidecar for generation chunks too: `GenerationManager.forget` is
    the path `GenerationStore.delete_sources` routes through, and before this it removed the
    chunk rows while their SPLADE term weights stayed addressable under recall_chunks_v1."""
    embedder = _Embedder(1)
    data = b"---\nstatus: current\n---\nthe memo to erase"
    manifest = _manifest(manager.tenant_id, data, version="v1")
    generation = _ready(
        manager, manifest, _pipeline("model-a"), _reader(manifest, data), embedder
    )
    manager.promote(generation, unsafe_development=True)
    memo_uri = manifest.objects[0].uri

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        chunk_ids = [
            row[0]
            for row in conn.execute(
                "SELECT chunk_id FROM recall_chunks_v1 WHERE tenant_id = %s AND source_uri = %s",
                (manager.tenant_id, memo_uri),
            ).fetchall()
        ]
        assert chunk_ids, "the promoted generation must hold the memo's chunks"
        for chunk_id in chunk_ids:
            conn.execute(
                "INSERT INTO recall_sparse_v1 (tenant_id, chunk_table, profile_id, id, vec, nnz) "
                "VALUES (%s, 'recall_chunks_v1', 'test-splade', %s, %s::sparsevec, 1)",
                (manager.tenant_id, chunk_id, "{7:1.0}/30522"),
            )

    result = manager.forget(memo_uri)
    assert result.chunks_removed >= 1

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        remaining = conn.execute(
            "SELECT count(*) FROM recall_sparse_v1 WHERE tenant_id = %s AND id = ANY(%s)",
            (manager.tenant_id, chunk_ids),
        ).fetchone()[0]
    assert remaining == 0, "the forgotten chunks' sidecar rows must not survive"


def test_gc_scrubs_the_sidecar_rows_of_collected_generations(manager) -> None:
    """gc() deletes generations and lets chunks cascade; the learned-sparse sidecar has no
    cascade, so before this fix a collected generation's term-weight rows orphaned
    permanently. Red before the fix: `first`'s sidecar row survived gc as an orphan.

    Three generations so `first` is neither the active nor the previous generation (gc always
    protects both); with retain_previous=0 it is then collectable, each with distinct content
    so its chunk_ids are unique to it and genuinely cascade away."""
    pipeline = _pipeline("model-a")
    ids: list[str] = []
    for ordinal, body in enumerate((b"first content", b"second content", b"third content")):
        manifest = _manifest(manager.tenant_id, body, version=f"v{ordinal}")
        generation = _ready(
            manager, manifest, pipeline, _reader(manifest, body), _Embedder(1)
        )
        manager.promote(generation, unsafe_development=True)
        ids.append(generation)
    first = ids[0]

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        chunk_ids = [
            row[0]
            for row in conn.execute(
                "SELECT chunk_id FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s",
                (manager.tenant_id, first),
            ).fetchall()
        ]
        assert chunk_ids, "the generation to collect must hold chunks"
        for chunk_id in chunk_ids:
            conn.execute(
                "INSERT INTO recall_sparse_v1 (tenant_id, chunk_table, profile_id, id, vec, nnz) "
                "VALUES (%s, 'recall_chunks_v1', 'test-splade', %s, %s::sparsevec, 1) "
                "ON CONFLICT DO NOTHING",
                (manager.tenant_id, chunk_id, "{7:1.0}/30522"),
            )

    collected = manager.gc(
        now=datetime.now(timezone.utc) + timedelta(days=1),
        retention_days=0,
        retain_previous=0,
    )
    assert first in collected, "the test needs `first` actually collected to exercise the scrub"

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (manager.tenant_id,))
        gone = conn.execute(
            "SELECT count(*) FROM recall_chunks_v1 WHERE tenant_id = %s AND chunk_id = ANY(%s)",
            (manager.tenant_id, chunk_ids),
        ).fetchone()[0]
        assert gone == 0, "gc must cascade-delete the collected generation's chunks"
        orphaned = conn.execute(
            "SELECT count(*) FROM recall_sparse_v1 WHERE tenant_id = %s AND id = ANY(%s)",
            (manager.tenant_id, chunk_ids),
        ).fetchone()[0]
    assert orphaned == 0, "gc left sidecar rows for chunks it cascade-deleted"


@requires_db
def test_a_chunk_without_the_metadata_rule_version_is_never_reused(manager) -> None:
    """The general form of the body-rule guard, and the assertion that dies if it is removed.

    Reuse is keyed on tenant, URI, sha256 and pipeline fingerprint. None of those moves when the
    code that DERIVES metadata from a document changes, so without this term a parser change is
    stale forever for every source whose bytes are unchanged. Measured on the memory tenant on
    2026-08-29: recognising a `type:` facet reached 0.3% of a 10,155-chunk corpus, and no
    `--force` rebuild could reach the rest, because force builds a new generation while reuse is
    decided per source.
    """
    data = b"---\ntype: reference\n---\n\n# Title\n\nBody.\n"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)
    with manager._connect() as conn, conn.transaction():
        conn.execute(
            "UPDATE recall_chunks_v1 SET metadata = metadata - %s "
            "WHERE tenant_id = %s AND generation_id = %s",
            ("metadata_rule_version", manager.tenant_id, first),
        )

    must_run = _Embedder(9)
    second = manager.create(manifest, pipeline)
    stats = manager.build(second.generation_id, reader, must_run, lambda text: [text])

    assert stats.reused_objects == 0, "a chunk predating the stamp must not be reused"
    assert must_run.calls == 1, "it must be re-derived, not copied"

    manager.validate(second.generation_id)
    manager.promote(second.generation_id, unsafe_development=True)

    reused_after_repair = _Embedder(11)
    third = manager.create(manifest, pipeline)
    third_stats = manager.build(
        third.generation_id, reader, reused_after_repair, lambda text: [text]
    )

    assert third_stats.reused_objects == 1, "one re-derivation, not one per generation forever"
    assert reused_after_repair.calls == 0


@requires_db
def test_a_stale_metadata_rule_version_is_never_reused(manager) -> None:
    """Bumping the constant is what makes a future metadata change land."""
    data = b"---\ntype: project\n---\n\n# Title\n\nBody.\n"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)
    with manager._connect() as conn, conn.transaction():
        conn.execute(
            "UPDATE recall_chunks_v1 SET metadata = jsonb_set(metadata, %s, %s) "
            "WHERE tenant_id = %s AND generation_id = %s",
            ("{metadata_rule_version}", '"an-older-rule"', manager.tenant_id, first),
        )

    must_run = _Embedder(9)
    second = manager.create(manifest, pipeline)
    stats = manager.build(second.generation_id, reader, must_run, lambda text: [text])

    assert stats.reused_objects == 0
    assert must_run.calls == 1


@requires_db
def test_the_authored_facet_reaches_chunk_metadata_on_the_production_build_path(manager) -> None:
    """`recall index` is refused under RECALL_ENV=production, so this is the path that matters.

    Without this the facet dimension can be complete on the index path and absent from every
    corpus anyone actually serves, which is exactly what happened.
    """
    data = b"---\nname: memo\ntype: Feedback\n---\n\n# Title\n\nBody.\n"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    generation = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))

    with manager._connect() as conn:
        rows = conn.execute(
            "SELECT metadata ->> 'type', metadata ->> 'metadata_rule_version' "
            "FROM recall_chunks_v1 WHERE tenant_id = %s AND generation_id = %s",
            (manager.tenant_id, generation),
        ).fetchall()

    assert rows, "the build produced no chunks"
    assert all(facet == "Feedback" for facet, _v in rows), rows
    assert all(version for _f, version in rows), "every chunk carries the derivation version"


def test_manifest_relative_paths_derives_a_root_from_the_common_prefix() -> None:
    """The folder dimension needs a path, and a manifest carries no root; this derives one."""
    manifest = IndexManifestV1(
        "t",
        "corpus-v1",
        (
            ManifestObjectV1("s3://b/corpora/t/recall/a.md", "v1", "text/markdown", 1, "33112ee14ee469c3eb52fe90322ec81dd404a0093d565a6d71ce77cbc8124e3b"),
            ManifestObjectV1("s3://b/corpora/t/recall/lib/b.md", "v1", "text/markdown", 1, "f998fe06afa0cfbe73e0449dc2b1698309e1b5714960f027b2858312b152c275"),
            ManifestObjectV1("s3://b/corpora/t/infra/c.md", "v1", "text/markdown", 1, "97fb5f8538b89f6c1accfd19836b65a73b61fbc2e0cbf84bb858a0fffa3f1592"),
        ),
    )
    assert manifest_relative_paths(manifest) == {
        "s3://b/corpora/t/recall/a.md": "recall/a.md",
        "s3://b/corpora/t/recall/lib/b.md": "recall/lib/b.md",
        "s3://b/corpora/t/infra/c.md": "infra/c.md",
    }


def test_a_single_object_manifest_still_yields_the_bare_name() -> None:
    """The degenerate case must not change: one object's own directory IS the common prefix."""
    manifest = _manifest("t", b"x")
    assert list(manifest_relative_paths(manifest).values()) == ["memo.md"]


def test_objects_from_different_origins_fall_back_to_the_basename() -> None:
    """Two schemes share no root, and an invented one would be worse than none."""
    manifest = IndexManifestV1(
        "t",
        "corpus-v1",
        (
            ManifestObjectV1("s3://b/x/a.md", "v1", "text/markdown", 1, "33112ee14ee469c3eb52fe90322ec81dd404a0093d565a6d71ce77cbc8124e3b"),
            # A file:// object's version_id MUST equal its digest: a local file has no
            # version other than its contents.
            ManifestObjectV1("file:///srv/y/b.md", "f998fe06afa0cfbe73e0449dc2b1698309e1b5714960f027b2858312b152c275", "text/markdown", 1, "f998fe06afa0cfbe73e0449dc2b1698309e1b5714960f027b2858312b152c275"),
        ),
    )
    assert manifest_relative_paths(manifest) == {
        "s3://b/x/a.md": "a.md",
        "file:///srv/y/b.md": "b.md",
    }


@requires_db
def test_the_folder_dimension_is_populated_on_the_production_build_path(manager) -> None:
    """The test I owed the folder dimension, and did not write when I wrote the facet's.

    `recall index` is refused under RECALL_ENV=production, so the generation build is the only
    path that runs there. It stored `file` as a BASENAME while the index path stored a
    root-relative path, which made `recall.scope`'s folder dimension silently empty in
    production: `folder=recall` matched nothing and returned zero hits, indistinguishable from a
    corpus with no answer. Measured 2026-08-29: 0 of 31 controls retained under an oracle folder
    scope that should have retained every one.
    """
    data = b"# Title\n\nBody.\n"
    manifest = IndexManifestV1(
        manager.tenant_id,
        "corpus-v1",
        (
            ManifestObjectV1(
                f"s3://approved/corpora/{manager.tenant_id}/recall/memo.md",
                "object-v1",
                "text/markdown",
                len(data),
                hashlib.sha256(data).hexdigest(),
            ),
            ManifestObjectV1(
                f"s3://approved/corpora/{manager.tenant_id}/infra/other.md",
                "object-v1",
                "text/markdown",
                len(data),
                hashlib.sha256(data).hexdigest(),
            ),
        ),
    )
    reader = S3ObjectReader(
        _S3(
            {
                ("approved", f"corpora/{manager.tenant_id}/recall/memo.md", "object-v1"): data,
                ("approved", f"corpora/{manager.tenant_id}/infra/other.md", "object-v1"): data,
            }
        ),
        S3Allowlist.parse("approved/corpora/"),
    )
    generation = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))

    with manager._connect() as conn:
        files = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT metadata ->> 'file' FROM recall_chunks_v1 "
                "WHERE tenant_id = %s AND generation_id = %s",
                (manager.tenant_id, generation),
            ).fetchall()
        }

    assert files == {"recall/memo.md", "infra/other.md"}, files
    assert all("/" in f for f in files), "a basename here means the folder dimension is empty"


def _planner_rows_for_generation(generation_id: str) -> float:
    """The planner's row estimate for one generation, the predicate every serving query carries."""
    with psycopg.connect(TEST_DSN) as conn:
        plan = conn.execute(
            "EXPLAIN (FORMAT JSON) SELECT 1 FROM recall_chunks_v1 WHERE generation_id = %s",
            (generation_id,),
        ).fetchone()[0]
    return float(plan[0]["Plan"]["Plan Rows"])


@requires_db
def test_a_finished_build_leaves_the_planner_able_to_see_the_new_generation(manager) -> None:
    """A build refreshes planner statistics, so the new generation is not estimated at ~1 row.

    Invariant: after `GenerationManager.build`, the planner's estimate for the new generation is
    within a factor of two of its real size, even though the generation is too small to trigger
    autovacuum's analyze (50 rows plus 10% of the table). Measured on the host on 2026-09-23 without
    this: 11,825 rows estimated at 41.

    Red proof, 2026-09-23, VPS3 testbench: against the pre-fix `recall/generations.py` from
    `origin/master` `d9e661d7` (no statistics refresh), it failed in the estimate assertion with
    `the planner estimates 1 rows for a 20-row generation built after the last ANALYZE`
    (`assert 1.0 >= 10`). Green with the refresh in place.
    """
    # A chunk must be text that occurs in its source, so each generation is one document of
    # distinct lines and the chunker returns those lines.
    first_data = b"---\nstatus: current\n---\n" + "\n".join(
        f"large generation line {index}" for index in range(400)
    ).encode()
    first_manifest = _manifest(manager.tenant_id, first_data, corpus_version="corpus-big")
    first = manager.create(first_manifest, _pipeline("model-a"))
    manager.build(
        first.generation_id,
        _reader(first_manifest, first_data),
        _Embedder(1),
        lambda text: [line for line in text.splitlines() if line.startswith("large generation")],
    )
    # Statistics that predate the new generation, exactly the production condition.
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("ANALYZE recall_chunks_v1")

    second_data = b"---\nstatus: current\n---\n" + "\n".join(
        f"small generation line {index}" for index in range(20)
    ).encode()
    second_manifest = _manifest(manager.tenant_id, second_data, corpus_version="corpus-small")
    second = manager.create(second_manifest, _pipeline("model-a"))
    manager.build(
        second.generation_id,
        _reader(second_manifest, second_data),
        _Embedder(2),
        lambda text: [line for line in text.splitlines() if line.startswith("small generation")],
    )

    estimate = _planner_rows_for_generation(second.generation_id)
    assert estimate >= 10, (
        f"the planner estimates {estimate:.0f} rows for a 20-row generation built after the last "
        "ANALYZE; the build did not refresh the statistics"
    )


@requires_db
def test_a_finished_build_leaves_the_planner_able_to_see_the_new_graph_entities(manager) -> None:
    """A build refreshes the graph tables' statistics too, not only the chunks'.

    Invariant: after `GenerationManager.build`, the planner's estimate of the new generation's
    rows in `recall_graph_entities_v1` is within a factor of two of the real count, although the
    generation is too small to trigger autovacuum. On the serving host on 2026-11-27 the estimate was 1 for
    generations of 4,538 and 3,144 entities, and the dashboard's corpus graph timed out.

    Red proof, 2026-11-27, the testbench: with `GRAPH_STATISTICS_SQL` in `recall/generations.py` mutated
    to `()`, it failed in the estimate assertion below with `the planner estimates 1 entity rows
    for a 20-entity generation built after the last ANALYZE`. Green with the refresh in place.
    """
    def headings(prefix: str, count: int) -> bytes:
        return b"---\nstatus: current\n---\n" + "\n".join(
            f"# {prefix} heading {index}" for index in range(count)
        ).encode()

    first_data = headings("large", 400)
    first_manifest = _manifest(manager.tenant_id, first_data, corpus_version="graph-big")
    first = manager.create(first_manifest, _pipeline("model-a"))
    manager.build(
        first.generation_id, _reader(first_manifest, first_data), _Embedder(1),
        lambda text: [line for line in text.splitlines() if line.startswith("# large")],
    )
    # Statistics that predate the new generation, exactly the production condition.
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("ANALYZE recall_graph_entities_v1")

    second_data = headings("small", 20)
    second_manifest = _manifest(manager.tenant_id, second_data, corpus_version="graph-small")
    second = manager.create(second_manifest, _pipeline("model-a"))
    manager.build(
        second.generation_id, _reader(second_manifest, second_data), _Embedder(2),
        lambda text: [line for line in text.splitlines() if line.startswith("# small")],
    )

    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        actual = conn.execute(
            "SELECT count(*) FROM recall_graph_entities_v1 WHERE generation_id = %s AND entity_kind = 'concept'",
            (second.generation_id,),
        ).fetchone()[0]
        plan = conn.execute(
            "EXPLAIN (FORMAT JSON) SELECT 1 FROM recall_graph_entities_v1 WHERE generation_id = %s",
            (second.generation_id,),
        ).fetchone()[0]
    estimate = float(plan[0]["Plan"]["Plan Rows"])
    assert actual == 20, f"the fixture built {actual} concept entities, not 20"
    assert estimate >= 10, (
        f"the planner estimates {estimate:.0f} entity rows for a {actual}-entity generation built "
        "after the last ANALYZE; the build did not refresh the graph statistics"
    )


@requires_db
def test_a_failed_statistics_refresh_never_fails_a_correct_build(
    manager, monkeypatch, caplog
) -> None:
    """The statistics refresh is best-effort: the build still completes and says why it could not.

    Red proof, 2026-09-23, VPS3 testbench: against a mutation of
    `GenerationManager._refresh_chunk_statistics` whose `except psycopg.Error` was changed to
    `except ZeroDivisionError`, it failed in the "build raised" assertion below with
    `Failed: build raised UndefinedTable('relation "recall_no_such_table_for_this_test" does not
    exist') because the statistics refresh failed`. Green against the fix.
    """
    import logging

    import recall.generation_build_execution as build_execution

    # `recall.observability` sets `propagate = False` on the package logger once logging is
    # configured, so caplog's root handler cannot be relied on to see this module's records.
    logger = logging.getLogger("recall.generations")
    monkeypatch.setattr(logger, "handlers", [*logger.handlers, caplog.handler])
    monkeypatch.setattr(logger, "level", logging.WARNING)
    monkeypatch.setattr(
        build_execution, "CHUNK_STATISTICS_SQL", "ANALYZE recall_no_such_table_for_this_test"
    )
    data = b"---\nstatus: current\n---\na build whose statistics refresh fails"
    manifest = _manifest(manager.tenant_id, data)
    generation = manager.create(manifest, _pipeline("model-a"))
    try:
        stats = manager.build(
            generation.generation_id, _reader(manifest, data), _Embedder(1), lambda text: [text]
        )
    except Exception as exc:  # noqa: BLE001 - the assertion is that nothing escapes
        pytest.fail(f"build raised {exc!r} because the statistics refresh failed")

    assert stats.chunks == 1
    assert manager.get(generation.generation_id).state == "validating"
    assert any("could not refresh planner statistics" in r.getMessage() for r in caplog.records)


@requires_db
def test_the_textless_timed_reader_matches_the_public_one_except_for_text(manager) -> None:
    """`GenerationStore._iter_chunks_with_times(include_text=False)` is the public reader minus text.

    Same rows, same order, same metadata and first-indexed times; only the text is "".
    Red proof (2026-09-23, VPS3): with ``text_column`` forced to ``"text"`` for the textless form,
    it fails ``assert [chunk.text for chunk, _ in textless] == [""]``.
    """
    data = b"the generation text"
    manifest = _manifest(manager.tenant_id, data)
    generation = _ready(
        manager,
        manifest,
        _pipeline("model-a", fts_language="simple"),
        _reader(manifest, data),
        _Embedder(1),
    )
    manager.promote(generation, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        public = list(store.iter_chunks_with_times())
        textless = list(store._iter_chunks_with_times(1000, include_text=False))

    assert [chunk.text for chunk, _ in public] == ["the generation text"]
    assert [chunk.text for chunk, _ in textless] == [""]
    assert [(c.id, c.source, c.metadata, at) for c, at in textless] == [
        (c.id, c.source, c.metadata, at) for c, at in public
    ]


@requires_db
def test_a_reused_non_markdown_source_is_verified_but_never_extracted(manager, monkeypatch) -> None:
    """Reuse needs the verified bytes, not the extracted text, for anything but markdown.

    `GenerationManager.build` fetched every source through the extracting reader before asking
    whether it could be reused, so an unchanged PDF paid for pdfplumber on every rebuild only to
    have its chunks copied forward. The bytes must still be verified: a changed object fails.

    Red proof (2026-09-23, VPS3, base ``35ff7477``), node
    ``tests/test_generations.py::test_a_reused_non_markdown_source_is_verified_but_never_extracted``:
    against the unchanged build the reusing rebuild extracts again, failing
    ``assert extractions == ["memo.txt"]``.
    """
    import recall.manifest_readers as manifest_module
    from recall.manifest import ExtractingS3ObjectReader
    from recall.lineage import IndexManifestV1, ManifestObjectV1

    data = b"an unchanged plain text source"
    uri = f"s3://approved/corpora/{manager.tenant_id}/memo.txt"
    manifest = IndexManifestV1(
        manager.tenant_id,
        "corpus-v1",
        (
            ManifestObjectV1(
                uri, "object-v1", "text/plain", len(data), hashlib.sha256(data).hexdigest()
            ),
        ),
    )
    key = ("approved", f"corpora/{manager.tenant_id}/memo.txt", "object-v1")
    reader = ExtractingS3ObjectReader(
        S3ObjectReader(_S3({key: data}), S3Allowlist.parse("approved/corpora/"))
    )
    extractions: list[str] = []
    real_extract = manifest_module.extract_document

    def counting_extract(path, payload):
        extractions.append(path.name)
        return real_extract(path, payload)

    monkeypatch.setattr(manifest_module, "extract_document", counting_extract)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)
    assert extractions == ["memo.txt"]

    second = manager.create(manifest, pipeline)
    stats = manager.build(second.generation_id, reader, _Embedder(9), lambda text: [text])

    assert stats.reused_objects == 1
    assert extractions == ["memo.txt"]

    # Verification still runs before reuse: the same entry over changed bytes is refused.
    changed = ExtractingS3ObjectReader(
        S3ObjectReader(_S3({key: b"changed bytes, same manifest"}), S3Allowlist.parse("approved/corpora/"))
    )
    third = manager.create(manifest, pipeline)
    with pytest.raises(Exception, match="mismatch"):
        manager.build(third.generation_id, changed, _Embedder(9), lambda text: [text])


def test_a_source_s_chunks_reach_the_database_as_one_batch() -> None:
    """`GenerationManager._write_source` hands every chunk of a source to the driver at once.

    It issued one INSERT round trip per chunk. The same statement and the same rows now go through
    one ``executemany``, which psycopg pipelines. No database: the connection records calls.

    Red proof (2026-09-23, base ``35ff7477``), node
    ``tests/test_generations.py::test_a_source_s_chunks_reach_the_database_as_one_batch``: the
    unchanged method calls ``conn.execute`` once per chunk, failing ``assert executes == []``.
    Since 2026-09-30 the method runs ONE lookup per source before the batch (the
    ``first_indexed_at`` carry), so the assertion names that single call instead of none.
    """
    from contextlib import contextmanager

    from recall.types import Chunk

    executes: list[tuple] = []
    batches: list[list[tuple]] = []

    class _Cursor:
        def executemany(self, query, rows):
            batches.append([tuple(row) for row in rows])

    class _Result:
        def fetchall(self):
            return []

    class _Connection:
        def execute(self, query, params):
            # The publication guard is separate from looking up dates or writing chunks.
            if "pg_advisory_xact_lock_shared" not in query:
                executes.append(tuple(params))
            return _Result()

        @contextmanager
        def cursor(self):
            yield _Cursor()

    manager = object.__new__(GenerationManager)
    manager.tenant_id = "tenant-a"
    chunks = [
        Chunk(f"c{index}", "memo.md", f"text {index}", {"ord": index, "file": "memo.md"})
        for index in range(3)
    ]
    written = manager._write_source(
        _Connection(), "gen-1", "s3://b/memo.md", "v1", "a" * 64, chunks,
        [[float(index)] for index in range(3)], "simple",
    )

    assert written == 3
    # One lookup per SOURCE, not per chunk: the `first_indexed_at` carry
    # (`_first_indexed_by_ordinal`). A per-chunk loop would make this 3. The readable states are
    # bound as a parameter since CCA CODE-007 (one named list instead of an SQL literal).
    assert executes == [
        ("a" * 64, "tenant-a", "s3://b/memo.md", "tenant-a", ["ready", "active", "retired"])
    ]
    assert len(batches) == 1
    assert [row[2] for row in batches[0]] == ["c0", "c1", "c2"]
    assert [row[6] for row in batches[0]] == [0, 1, 2]



@pytest.mark.parametrize("same_bytes", [True, False])
def test_a_new_ordinal_of_unchanged_bytes_keeps_the_sources_date(same_bytes: bool) -> None:
    """Owner decision 2026-10-28, CCA BUG-001 of #835. No database: the connection is scripted.

    Invariant: when a source's bytes are unchanged and it now has more chunks (a changed chunker),
    an ordinal it never had takes the earliest date held for those bytes; when the bytes changed,
    the new ordinal still takes no carried date (the build dates it). Failure caught: the extra
    ordinals of an unchanged memo were dated to the rebuild, so `known_as_of` replay and the dated
    answer profile treated text that had always been there as new. Red against the pre-change
    `_first_indexed_by_ordinal` on "a new ordinal of unchanged bytes lost the source's date".
    """
    from contextlib import contextmanager

    from recall.types import Chunk

    first = datetime(2026, 1, 1, tzinfo=timezone.utc)
    batches: list[list[tuple]] = []

    class _Cursor:
        def executemany(self, query, rows):
            batches.append([tuple(row) for row in rows])

    class _Result:
        def __init__(self, query: str) -> None:
            self._query = query

        def fetchall(self):
            # Ordinal 0 was written once; whether at these bytes is the parameter. The columns
            # are the ones the query asks for, as a database would answer it.
            if "FILTER" in self._query:
                return [(0, first, first if same_bytes else None)]
            return [(0, first)]

    class _Connection:
        def execute(self, query, params):
            return _Result(query)

        @contextmanager
        def cursor(self):
            yield _Cursor()

    manager = object.__new__(GenerationManager)
    manager.tenant_id = "tenant-a"
    chunks = [Chunk(f"c{index}", "memo.md", f"text {index}", {"ord": index, "file": "memo.md"}) for index in range(2)]
    manager._write_source(
        _Connection(), "gen-2", "s3://b/memo.md", "v1", "a" * 64, chunks, [[0.0], [1.0]], "simple",
    )
    dates = [row[10] for row in batches[0]]
    assert dates[0] == first
    if same_bytes:
        kept = dates[1] == first
        assert kept, "a new ordinal of unchanged bytes lost the source's date"
    else:
        assert dates[1] is None, "an edited source's new ordinal was back-dated"


# --- first_indexed_at across generations ------------------------------------------------------


def _chunk_times(tenant: str, generation_id: str) -> dict[int, tuple[datetime, datetime]]:
    """`{chunk_ordinal: (first_indexed_at, indexed_at)}` for one generation, read raw."""
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        return {
            int(ordinal): (first, indexed)
            for ordinal, first, indexed in conn.execute(
                "SELECT chunk_ordinal, first_indexed_at, indexed_at FROM recall_chunks_v1 "
                "WHERE tenant_id = %s AND generation_id = %s",
                (tenant, generation_id),
            ).fetchall()
        }


def _paragraphs(text: str) -> list[str]:
    return [piece for piece in text.split("\n\n") if piece.strip()]


@requires_db
def test_a_rebuild_that_reuses_nothing_keeps_each_chunks_first_indexed_at(manager) -> None:
    """A build that re-writes a source must carry `first_indexed_at` from the generation before.

    Invariant: `first_indexed_at` is the FIRST write, preserved across re-indexing, as
    `recall.trust` and `PgVectorStore.replace_sources` already treat it. Failure mode: a moved
    pipeline fingerprint makes `_reuse_source` find nothing, every source goes through
    `_write_source`, and the column default stamps the build time; measured 2026-09-30 on a
    production tenant, build `gen_b994d440` (2026-09-23, 0 of 1,663 sources reused) dated 532 of
    672 memos to that afternoon.

    Red proof (2026-09-30), node
    ``tests/test_generations.py::test_a_rebuild_that_reuses_nothing_keeps_each_chunks_first_indexed_at``:
    against ``recall/generations.py`` at ``e459b514`` (the pre-fix ``_write_source``, which omits
    the column) it fails ``assert second_first == first_first`` with the second build's
    timestamp on the left.
    """
    data = b"a memo whose text never changes"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    first = _ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)
    first_first, _ = _chunk_times(manager.tenant_id, first)[0]

    second = manager.create(manifest, _pipeline("model-a", overlap=40))
    stats = manager.build(second.generation_id, reader, _Embedder(1), lambda text: [text])
    second_first, second_indexed = _chunk_times(manager.tenant_id, second.generation_id)[0]

    assert stats.reused_objects == 0, "the fixture must take the write path, not reuse"
    assert second_indexed > first_first, "the second build must be later, or equality is vacuous"
    assert second_first == first_first


@requires_db
def test_an_edited_source_keeps_its_dates_and_a_new_ordinal_is_new(manager) -> None:
    """Carry is per `(source_uri, chunk_ordinal)`, the identity legacy `md5(path:ordinal)` ids had.

    Invariant: editing a memo keeps the first write of the chunks it already had, and a chunk
    ordinal the source never had before is dated by this build. Failure mode guarded here: a
    carry keyed per SOURCE would back-date an appended passage to the memo's creation, so a replay
    before the edit would show text that did not exist yet.

    Red proof (2026-09-30), node
    ``tests/test_generations.py::test_an_edited_source_keeps_its_dates_and_a_new_ordinal_is_new``:
    mutating ``_first_indexed_by_ordinal`` to return the source's minimum for every ordinal fails
    ``assert second[1][0] > first_first``; against ``e459b514`` it fails
    ``assert second[0][0] == first_first``.
    """
    original = b"the first paragraph"
    edited = b"the first paragraph, edited\n\na paragraph appended later"
    old_manifest = _manifest(manager.tenant_id, original, version="object-v1")
    first = manager.create(old_manifest, _pipeline("model-a"))
    manager.build(
        first.generation_id, _reader(old_manifest, original), _Embedder(1), _paragraphs
    )
    manager.validate(first.generation_id)
    manager.promote(first.generation_id, unsafe_development=True)
    first_first, _ = _chunk_times(manager.tenant_id, first.generation_id)[0]

    new_manifest = _manifest(manager.tenant_id, edited, version="object-v2")
    rebuilt = manager.create(new_manifest, _pipeline("model-a"))
    stats = manager.build(
        rebuilt.generation_id, _reader(new_manifest, edited), _Embedder(1), _paragraphs
    )
    second = _chunk_times(manager.tenant_id, rebuilt.generation_id)

    assert stats.reused_objects == 0
    assert sorted(second) == [0, 1]
    assert second[0][0] == first_first
    assert second[1][0] > first_first


@requires_db
def test_generation_hits_serve_first_indexed_at_not_the_build_time(manager) -> None:
    """Every `GenerationStore` read that builds a hit must return the stored first write.

    Invariant: `ScoredChunk.first_indexed_at` on a generation hit is the row's
    `first_indexed_at`. Failure mode: `_generation_rows` passed `indexed_at` for both, and a reused
    row's `indexed_at` is the time of the build that copied it, so `known_as_of` replay called the
    whole corpus `not_yet_known` before the last rebuild and the dated answer profile dated every
    passage to it. Also covers supersession edge dating, which read `min(indexed_at)`.

    Red proof (2026-09-30), node
    ``tests/test_generations.py::test_generation_hits_serve_first_indexed_at_not_the_build_time``:
    against ``recall/generation_store.py`` at ``e459b514`` it fails the dense assertion with the
    rebuild time on the left; restoring ``first_indexed_at=indexed_at`` in ``_generation_rows``
    alone fails the same assertion, and restoring ``min(indexed_at)`` in ``supersession_all``
    alone fails ``assert candidates`` on the rebuild time.
    """
    data = b"---\nsupersedes: older-memo.md\n---\nalpha memo text about lanterns"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)
    first_first, _ = _chunk_times(manager.tenant_id, first)[0]

    second = _ready(manager, manifest, pipeline, reader, _Embedder(9))
    manager.promote(second, unsafe_development=True)
    _, rebuilt_at = _chunk_times(manager.tenant_id, second)[0]
    assert rebuilt_at > first_first, "the reused row must carry a later indexed_at"

    vec = [1.0] * 64
    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        dense = store.query_dense(vec, k=1)
        exact = store.query_dense_exact(vec, k=1)
        sparse = store.query_sparse("lanterns", k=1)
        chunk_id = dense[0].chunk.id
        by_id = store.scored_chunk_by_id(chunk_id, 0.5)
        for_query = store.scored_chunk_for_query(chunk_id, vec)
        _, _, candidates = store.supersession_all()

    assert dense[0].first_indexed_at == first_first
    assert dense[0].indexed_at == rebuilt_at
    assert exact[0].first_indexed_at == first_first
    assert sparse[0].first_indexed_at == first_first
    assert by_id is not None and by_id.first_indexed_at == first_first
    assert for_query is not None and for_query.first_indexed_at == first_first
    assert candidates == {"older-memo.md": [("memo.md", first_first)]}


@requires_db
def test_a_chunk_built_under_a_security_policy_is_not_reused_without_one(manager) -> None:
    """DAT-003 (CCA deferred run 20261030T140522Z): reuse must match the policy, absent included.

    A chunk built under a source security policy may carry redacted text. Before the fix a build
    with no policy matched any digest, so removing an over-broad policy kept serving its redactions.
    Red proof: failed on 4fc690924 (recall.generations GenerationManager._reuse_source matched
    `%s IS NULL OR digest = %s`) with AssertionError: reused_objects was 1.
    """
    data = b"policy bound source"
    manifest = _manifest(manager.tenant_id, data)
    reader = _reader(manifest, data)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _Embedder(1))
    manager.promote(first, unsafe_development=True)
    with manager._connect() as conn, conn.transaction():
        conn.execute(
            "UPDATE recall_chunks_v1 SET metadata = metadata || %s::jsonb "
            "WHERE tenant_id = %s AND generation_id = %s",
            ('{"security_policy_digest": "an-earlier-policy"}', manager.tenant_id, first),
        )

    must_run = _Embedder(9)
    second = manager.create(manifest, pipeline)
    stats = manager.build(second.generation_id, reader, must_run, lambda text: [text])

    assert stats.reused_objects == 0, "a chunk built under another policy must not be reused"
    assert must_run.calls == 1


@requires_db
def test_validate_on_a_building_generation_leaves_the_build_alone(manager) -> None:
    """CCA STAKES-001: a call in the wrong state says nothing about the generation.

    Red against `6eee13d87` (pre-fix `GenerationManager.validate`, which fails the generation on
    any exception): node
    tests/test_generations.py::test_validate_on_a_building_generation_leaves_the_build_alone
    fails on "validate failed a build it was called too early on".
    """
    data = b"---\nstatus: current\n---\na memo still being built"
    manifest = _manifest(manager.tenant_id, data)
    generation = manager.create(manifest, _pipeline("model-a"))
    with pytest.raises(InvalidGenerationTransition, match="validate requires validating state"):
        manager.validate(generation.generation_id)
    assert manager.get(generation.generation_id).state == GenerationState.BUILDING, (
        "validate failed a build it was called too early on"
    )
    manager.build(generation.generation_id, _reader(manifest, data), _Embedder(1), lambda text: [text])
    assert manager.validate(generation.generation_id).state == GenerationState.READY


@requires_db
def test_a_context_group_is_reused_or_encoded_whole(manager) -> None:
    """CCA BUG-001: one member that cannot be reused takes its whole group back to the encoder.

    Generation 1 encodes the group [a, b]. Generation 1's rows for b are then made unreusable (its
    `file` no longer matches, as when a manifest's common directory moves for one member), so a is
    reusable and b is not. Red against `6eee13d87` (pre-fix `GenerationManager.build`, per-source
    reuse): node tests/test_generations.py::test_a_context_group_is_reused_or_encoded_whole fails
    on "a group was encoded without its reused member", the encoder seeing [b] alone.
    """
    manifest, reader = _context_group_inputs(manager.tenant_id)
    pipeline = _pipeline("model-a")
    first = _ready(manager, manifest, pipeline, reader, _ContextGroupEmbedder())
    with manager._connect() as conn:
        conn.execute(
            "UPDATE recall_chunks_v1 SET metadata = metadata || '{\"file\": \"elsewhere.md\"}' "
            "WHERE tenant_id = %s AND generation_id = %s AND source_uri = %s",
            (manager.tenant_id, first, manifest.objects[1].uri),
        )
    second = manager.create(manifest, pipeline)
    embedder = _ContextGroupEmbedder()
    stats = manager.build(second.generation_id, reader, embedder, lambda text: [text])
    assert embedder.groups == [[["first group member", "second group member"]]], (
        "a group was encoded without its reused member"
    )
    assert stats.reused_objects == 0
    assert manager.validate(second.generation_id).state == GenerationState.READY
    with manager._connect() as conn:
        widths = conn.execute(
            "SELECT DISTINCT (embedding::real[])[1] FROM recall_chunks_v1 "
            "WHERE tenant_id = %s AND generation_id = %s",
            (manager.tenant_id, second.generation_id),
        ).fetchall()
    assert widths == [(2.0,)], f"a stored vector was not encoded with the whole group: {widths}"


@requires_db
def test_a_member_with_no_chunks_does_not_send_its_group_back(manager) -> None:
    """CCA BUG-001, the repair L5.5 asked for: only a member that contributes text breaks reuse.

    A member that chunks to nothing has no rows to copy on any build, and the group encoding never
    saw it, so its siblings stay reusable. Red by mutation of `GenerationManager.build`: the
    whole-group block moved back above the empty-source check (marking the group unreused as soon
    as `_reuse_source` returns 0), node
    tests/test_generations.py::test_a_member_with_no_chunks_does_not_send_its_group_back fails on
    "an empty member re-embedded its whole group".
    """
    bodies = {"a": b"first group member", "b": b"second group member", "c": b"   "}
    tenant = manager.tenant_id
    objects = tuple(
        ManifestObjectV1(
            f"s3://approved/corpora/{tenant}/{name}.md", "v1", "text/markdown",
            len(body), hashlib.sha256(body).hexdigest(), "conversation",
        )
        for name, body in bodies.items()
    )
    manifest = IndexManifestV1(tenant, "context-group-empty-v1", objects)
    reader = S3ObjectReader(
        _S3({("approved", f"corpora/{tenant}/{name}.md", "v1"): body for name, body in bodies.items()}),
        S3Allowlist.parse("approved/corpora/"),
    )

    def chunker(text: str) -> list[str]:
        return [text] if text.strip() else []

    pipeline = _pipeline("model-a")
    first = manager.create(manifest, pipeline)
    manager.build(first.generation_id, reader, _ContextGroupEmbedder(), chunker)
    manager.validate(first.generation_id)
    second = manager.create(manifest, pipeline)
    embedder = _ContextGroupEmbedder()
    stats = manager.build(second.generation_id, reader, embedder, chunker)
    assert embedder.groups == [], "an empty member re-embedded its whole group"
    assert stats.reused_objects == 2
    assert manager.validate(second.generation_id).state == GenerationState.READY


@requires_db
def test_a_fixed_generation_stops_serving_once_abandoned(manager) -> None:
    """DEF-7 (CCA DAT-005): a store fixed to a generation re-checks it is still readable.

    Red against `beb08a605` (the fixed branch of `snapshot` reads the fingerprint with no state
    filter): node
    tests/test_generations.py::test_a_fixed_generation_stops_serving_once_abandoned fails on
    "DID NOT RAISE NoActiveGeneration".
    """
    data = b"---\nstatus: current\n---\na memo pinned for a benchmark"
    manifest = _manifest(manager.tenant_id, data)
    generation_id = _ready(manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1))
    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        store.set_fixed_generation(generation_id)
        with store.snapshot() as pinned:
            assert pinned == generation_id
        manager.abandon(generation_id, "superseded benchmark snapshot")
        with pytest.raises(NoActiveGeneration):
            with store.snapshot():
                pass


@requires_db
@pytest.mark.parametrize("missing", ["none-active", "pinned-gone"])
def test_a_store_with_no_readable_generation_still_checks_a_receipt(manager, missing: str) -> None:
    """With no readable generation the store serves no memo: a source no forget recorded keeps its
    receipt and a forgotten one is refused (`red_proofs.toml#receipt-check-needs-a-generation`,
    `red_proofs.toml#receipt-check-reads-an-unreadable-generation`)."""
    data = b"---\nstatus: current\n---\na memo reported stale"
    manifest = _manifest(manager.tenant_id, data)
    forgotten = manifest.objects[0].uri
    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        if missing == "pinned-gone":
            generation_id = _ready(
                manager, manifest, _pipeline("model-a"), _reader(manifest, data), _Embedder(1)
            )
            store.set_fixed_generation(generation_id)
            manager.abandon(generation_id, "superseded benchmark snapshot")
        with pytest.raises(NoActiveGeneration):
            store.count()
        store.append_audit_event(FORGET_SOURCE_ALIASES, {"aliases": [forgotten]}, source_uri=forgotten)
        refused = ""
        kept: dict[str, bool] = {}
        try:
            for source in ("notes/never-forgotten.md", forgotten):
                kept[source] = store.record_operation_receipt(source, "{}", held_sources=[source])
        except NoActiveGeneration as exc:
            refused = str(exc)
    assert not refused, f"the receipt check needed a readable generation: {refused}"
    assert kept == {"notes/never-forgotten.md": True, forgotten: False}


@requires_db
def test_a_forget_that_fails_validation_names_the_source_and_the_repair(manager) -> None:
    """Item 4 (DAT-001, owner decision 2026-11-01): a forget that lands after the build wrote a
    source erases its rows, so validation still fails closed, but the error names the forgotten
    source and says that re-running the build fixes it.

    Red against `d56661c71` (the error was the bare "generation source mismatch" diff): node
    tests/test_generations.py::test_a_forget_that_fails_validation_names_the_source_and_the_repair
    fails on the assertion that the message says the source was forgotten.
    """
    data = b"a source erased after the build wrote it"
    manifest = _manifest(manager.tenant_id, data)
    uri = manifest.objects[0].uri
    generation = manager.create(manifest, _pipeline("model-a"))
    manager.build(generation.generation_id, _reader(manifest, data), _Embedder(1), lambda t: [t])
    manager.forget(uri)

    with pytest.raises(GenerationError) as caught:
        manager.validate(generation.generation_id)
    message = str(caught.value)
    assert uri in message and "forgotten" in message and "re-run the build" in message, message
    assert manager.get(generation.generation_id).state == GenerationState.FAILED


@requires_db
def test_sparse_search_breaks_rank_ties_by_position_in_the_corpus(manager) -> None:
    """Item 10: twelve chunks with one text tie on `ts_rank`, and the top four must be ordinals
    0 to 3 of their source, in that order, whatever order the rows were written in.

    The key is the root-relative file and the ordinal, not the chunk id: a generation chunk id
    hashes the `source_uri` (absolute for a `file://` manifest) and the pipeline fingerprint, so
    ordering ties by it made the same corpus rank its ties differently under another directory or
    after a pipeline change. The legacy store had the same defect (PR 1253).

    Red against `d56661c71` (`ORDER BY rank DESC` only) and against `ffa918217`
    (`ORDER BY rank DESC, chunk_id`): node
    tests/test_generations.py::test_sparse_search_breaks_rank_ties_by_position_in_the_corpus
    fails on "tied ranks were not ordered by position in the corpus" (a chance pass against the
    chunk id order is 1 in 11,880).
    """
    data = b"tie"
    manifest = _manifest(manager.tenant_id, data)
    generation = manager.create(manifest, _pipeline("model-a", fts_language="simple"))
    manager.build(
        generation.generation_id, _reader(manifest, data), _Embedder(1), lambda t: [t] * 12
    )
    manager.validate(generation.generation_id)
    manager.promote(generation.generation_id, unsafe_development=True)

    with GenerationStore(TEST_DSN, 64, tenant=manager.tenant_id) as store:
        hits = store.query_sparse("tie", 4)

    assert len({hit.score for hit in hits}) == 1, "the fixture did not produce a tie"
    assert [hit.chunk.metadata["ord"] for hit in hits] == [0, 1, 2, 3], (
        "tied ranks were not ordered by position in the corpus"
    )
