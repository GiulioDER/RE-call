"""An image memory a search serves goes out as the reference to its original plus its text.

Driven through `search_memory`, with `retrieve` standing in for the trusted retrieval, and for the
federated case through `prepare_federated_execution` as `tests/test_federation_adapter.py` does.
No store, no embedding provider and no network.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from recall.embeddings import HashingEmbedder
from recall.federation import FederationConfig
from recall.manifest import local_path_for
from recall.multimodal import MULTIMODAL_TENANT, MediaObjectRef
from recall.profiles import resolve_retrieval_profile
from recall.retrieval_plan import RetrievalLeg, RetrievalPlan, TenantIdentity
from recall.security_policy import SOURCE_POLICY_ENV, AccessContext, SourceRule, SourceSecurityPolicy
from recall.timing import TimedEmbedder
from recall.types import (
    Chunk,
    Provenance,
    RetrievalDiagnostics,
    StalenessReport,
    TrustedHit,
    TrustedResult,
    Validity,
)
from recall.vision_rerank import VisionReranker
from recall_mcp.federation_adapter import prepare_federated_execution
from recall.application import retrieval
from recall.application.retrieval import _Retrieval, search_memory

NOW = datetime.now(timezone.utc)
MIB = 1024 * 1024
IMAGE_POLICY = SourceSecurityPolicy((SourceRule("a.md"), SourceRule("b.md")))


def _image_metadata(root: str, digest: str, *, byte_size: int = 1000) -> dict[str, object]:
    """An image row's metadata; its original is kept under ``root`` when that directory exists."""
    ref = MediaObjectRef(
        content_digest=digest,
        media_type="image/png",
        byte_size=byte_size,
        object_uri=f"{root}/{digest}.png",
        tenant_id=MULTIMODAL_TENANT,
        caption="the whiteboard after the review",
    )
    if root.startswith("file://"):
        original = local_path_for(ref.object_uri)
        if original.parent.is_dir():
            original.write_bytes(b"PNG original")
    return {**ref.metadata(), "record_type": "image", "modality": "image"}


def _hit(chunk_id: str, text: str, metadata: dict[str, object] | None = None) -> TrustedHit:
    return TrustedHit(
        chunk=Chunk(chunk_id, f"{chunk_id}.md", text, metadata or {}),
        cosine=0.2,
        confidence=0.9,
        verdict="ok",
        provenance=Provenance(f"{chunk_id}.md", f"{chunk_id}.md", 1, NOW),
        validity=Validity(None, None, None),
    )


def _result(tenant: str, hits: list[TrustedHit]) -> TrustedResult:
    return TrustedResult(
        query="q",
        hits=hits,
        abstained=False,
        reason="",
        gap_warning=False,
        staleness=StalenessReport(False, NOW, timedelta(days=1), timedelta(days=2)),
        diagnostics=RetrievalDiagnostics(embedding_profile="hashing-64"),
        calibration_id=f"{tenant}-calibration",
        calibration_status="certified",
        tenant_id=tenant,
        generation_id=f"{tenant}-generation",
        trust_state="trusted",
    )


def _retrieval(result: TrustedResult) -> _Retrieval:
    return _Retrieval(
        result=result,
        timed=TimedEmbedder(HashingEmbedder(dim=64)),
        profile=resolve_retrieval_profile({}),
        request_started=0.0,
        admission_wait_ms=0.0,
        effective_k=5,
    )


class _Registry:
    def _get_federation_store(self, tenant: str, expected_profile: str) -> object:
        return f"store:{tenant}"


def _image_plan() -> RetrievalPlan:
    def identity(tenant: str) -> TenantIdentity:
        return TenantIdentity(
            tenant=tenant,
            generation=f"{tenant}-generation",
            embedding_profile="hashing-64",
            calibration=f"{tenant}-calibration",
            calibration_status="certified",
            trust_state="trusted",
            provenance_identity=f"{tenant}:generation",
        )

    return RetrievalPlan(
        route_id="data-gated-tenant-v1",
        primary_tenant="memory",
        allowed_tenants=frozenset({"memory", MULTIMODAL_TENANT}),
        rescue_tenant=MULTIMODAL_TENANT,
        primary_limit=3,
        rescue_limit=1,
        max_fanout=2,
        selected_legs=(
            RetrievalLeg("primary", "memory", 3, identity("memory")),
            RetrievalLeg("rescue", MULTIMODAL_TENANT, 1, identity(MULTIMODAL_TENANT)),
        ),
    )


def test_a_served_image_memory_carries_its_original_and_its_text(tmp_path: Path) -> None:
    """The image tenant's hit, served by an active merge, names its original; a text hit does not.

    Red proof: red_proofs.toml#image-reference-never-delivered.
    """
    root = tmp_path.as_uri()
    digest = "a" * 64
    by_tenant = {
        "memory": [_hit("memory-chunk", "the review moved to Thursday")],
        MULTIMODAL_TENANT: [_hit("image-chunk", "the whiteboard after the review", _image_metadata(root, digest))],
    }

    def retrieve(store: object, _embedder: object, _query: str, *_args: object, **_kwargs: object) -> _Retrieval:
        tenant = str(store).split(":", 1)[1]
        return _retrieval(_result(tenant, by_tenant[tenant]))

    env = {"RECALL_MULTIMODAL_OBJECT_ROOT": root}
    execution = prepare_federated_execution(
        _image_plan(),
        config=FederationConfig(mode="active", max_legs=2, result_k=2, primary_prefix=1, rescue_slots=1),
        registry=_Registry(),  # type: ignore[arg-type]  # the adapter reads only _get_federation_store
        current_store="store:memory",
        current_embedder=HashingEmbedder(dim=64),
        env=env,
        retrieve_trusted_fn=retrieve,
    )

    searched = search_memory(
        execution.store, execution.embedder, "q", k=5, env=env,
        retrieve=execution.retrieve_trusted, media_tenants=execution.tenants,
    )

    by_id = {hit.chunk_id: hit for hit in searched.hits}
    assert by_id["memory-chunk"].image is None
    image = by_id["image-chunk"].image
    assert image is not None
    assert (image.object_uri, image.content_digest) == (f"{root}/{digest}.png", digest)
    assert by_id["image-chunk"].text == "the whiteboard after the review"


def test_an_image_row_naming_a_tenant_this_search_did_not_read_goes_out_as_text(tmp_path: Path) -> None:
    """A row's own claim to an image tenant does not open that tenant's originals to this search.

    Red proof: red_proofs.toml#image-reference-ignores-search-tenants.
    """
    root = tmp_path.as_uri()
    hit = _hit("claimed", "a caption", _image_metadata(root, "b" * 64))

    searched = search_memory(
        "store:memory", HashingEmbedder(dim=64), "q", k=5,
        env={"RECALL_MULTIMODAL_OBJECT_ROOT": root},
        retrieve=lambda *_a, **_k: _retrieval(_result("memory", [hit])),
    )

    assert [(h.chunk_id, h.text, h.image) for h in searched.hits] == [("claimed", "a caption", None)]


def test_originals_stop_at_the_response_byte_budget_and_their_text_still_goes_out(tmp_path: Path) -> None:
    """Two 20 MiB originals do not both fit the 30 MiB response budget: the second goes out as text.

    Red proof: red_proofs.toml#image-reference-budget-not-charged.
    """
    root = tmp_path.as_uri()
    hits = [
        _hit("first", "first caption", _image_metadata(root, "c" * 64, byte_size=20 * MIB)),
        _hit("second", "second caption", _image_metadata(root, "d" * 64, byte_size=20 * MIB)),
    ]

    searched = search_memory(
        "store:image", HashingEmbedder(dim=64), "q", k=5,
        env={"RECALL_MULTIMODAL_OBJECT_ROOT": root},
        retrieve=lambda *_a, **_k: _retrieval(_result(MULTIMODAL_TENANT, hits)),
    )

    assert sorted(h.text for h in searched.hits) == ["first caption", "second caption"]
    assert sum(h.image is not None for h in searched.hits) == 1


@pytest.mark.parametrize(
    "invalid", [{"media_byte_size": None}, {"media_byte_size": 31 * MIB}, {"authoritative_timestamp": "invalid"}],
    ids=["invalid-size", "over-budget", "invalid-date"],
)
def test_invalid_image_metadata_keeps_the_caption(tmp_path: Path, invalid: dict[str, object]) -> None:
    """Red proof: red_proofs.toml#image-reference-invalid-metadata."""
    root = tmp_path.as_uri()
    hit = _hit("image", "caption", {**_image_metadata(root, "a" * 64), **invalid})
    outcome = None
    try:
        outcome = search_memory(
            "store:image", HashingEmbedder(dim=64), "q", env={"RECALL_MULTIMODAL_OBJECT_ROOT": root},
            retrieve=lambda *_a, **_k: _retrieval(_result(MULTIMODAL_TENANT, [hit])),
        )
    except (TypeError, ValueError) as exc:
        outcome = exc
    assert not isinstance(outcome, Exception)
    assert [(item.text, item.image) for item in outcome.hits] == [("caption", None)]


def test_image_projection_uses_only_the_request_object_root(monkeypatch) -> None:
    """Red proof: red_proofs.toml#image-reference-missing-request-root."""
    root = "s3://image-bucket/originals"
    monkeypatch.setenv("RECALL_MULTIMODAL_OBJECT_ROOT", root)
    hit = _hit("image", "caption", _image_metadata(root, "a" * 64))

    def search(env):
        return search_memory(
            "store:image", HashingEmbedder(dim=64), "q", env=env,
            retrieve=lambda *_a, **_k: _retrieval(_result(MULTIMODAL_TENANT, [hit])),
        )

    assert search({"RECALL_MULTIMODAL_OBJECT_ROOT": root}).hits[0].image is not None
    assert [(item.text, item.image) for item in search({}).hits] == [("caption", None)]


def test_federated_response_uses_the_minimum_search_depth() -> None:
    """Red proof: red_proofs.toml#image-federation-unclamped-depth."""
    def retrieve(store, *_args, **_kwargs):
        tenant = store.removeprefix("store:")
        hits = [_hit("primary", "caption")] if tenant == "memory" else []
        return _retrieval(_result(tenant, hits))

    execution = prepare_federated_execution(
        _image_plan(), config=FederationConfig(mode="active"), registry=_Registry(),
        current_store="store:memory", current_embedder=HashingEmbedder(dim=64), env={},
        retrieve_trusted_fn=retrieve,
    )
    result = search_memory(
        execution.store, execution.embedder, "q", k=0, env={}, retrieve=execution.retrieve_trusted,
    )
    assert ([item.chunk_id for item in result.hits], result.abstained) == (["primary"], False)



def test_vision_orders_only_admitted_images_in_search_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red proofs: red_proofs.toml#vision-rerank-presentation-skipped and red_proofs.toml#vision-rerank-presentation-slot-bypassed."""
    import recall.vision_rerank as vision
    from recall.multimodal import media_digest

    image = pytest.importorskip("PIL.Image")
    hits = []
    for i, thickness in enumerate((16, 24, 32)):
        path = tmp_path / f"image{i}.png"
        image.new("RGB", (thickness, 8), "blue").save(path)
        data = path.read_bytes()
        ref = MediaObjectRef(
            content_digest=media_digest(data),
            media_type="image/png",
            byte_size=len(data),
            object_uri=path.as_uri(),
            tenant_id=MULTIMODAL_TENANT,
        )
        hits.append(_hit(f"image{i}", "a blue rectangle", {**ref.metadata(), "record_type": "image"}))
    hits[-1] = replace(hits[-1], verdict="low_confidence")
    sent = []

    def transport(body: dict[str, object]) -> str:
        sent.append(body)
        return '{"ranking": [2, 1]}'

    monkeypatch.setattr(vision, "_RATE_GATE", vision.CallRateGate(vision.RATE_VARIABLE, "vision", vision.VisionRerankRateLimited))
    monkeypatch.setattr(vision, "openrouter_transport", lambda _key: transport)
    result = _result(MULTIMODAL_TENANT, hits)
    env = {"RECALL_VISION_RERANK": "m", "OPENROUTER_API_KEY": "k",
           "RECALL_MULTIMODAL_OBJECT_ROOT": tmp_path.as_uri()}
    served = search_memory(
        "store:images", HashingEmbedder(dim=64), "q", env=env,
        retrieve=lambda *_a, **_kw: _retrieval(result),
    )

    assert [hit.chunk_id for hit in served.hits] == ["image1", "image0", "image2"]
    assert [hit.verdict for hit in served.hits] == ["ok", "ok", "low_confidence"]
    assert not served.abstained
    assert len(sent) == 1

    from threading import BoundedSemaphore

    import recall.application.retrieval as retrieval

    busy = BoundedSemaphore(1)
    assert busy.acquire(blocking=False)
    monkeypatch.setattr(retrieval, "_VISION_RANK_SLOTS", busy, raising=False)

    fallback = search_memory(
        "store:images", HashingEmbedder(dim=64), "q", env=env,
        retrieve=lambda *_a, **_kw: _retrieval(result),
    )

    assert [hit.chunk_id for hit in fallback.hits] == ["image0", "image1", "image2"]
    assert len(sent) == 1


@pytest.mark.parametrize(
    ("configured", "policy", "caller", "calls"),
    [
        (True, None, None, 0),
        (True, None, AccessContext("alice", MULTIMODAL_TENANT, egress_allowed=True), 0),
        (True, IMAGE_POLICY, None, 0),
        (True, IMAGE_POLICY, AccessContext("alice", MULTIMODAL_TENANT), 0),
        (True, IMAGE_POLICY, AccessContext("alice", MULTIMODAL_TENANT, egress_allowed=True), 1),
        (False, None, None, 1),
        (False, None, AccessContext("alice", MULTIMODAL_TENANT), 0),
    ],
    ids=["policy-not-passed", "policy-not-passed-egress", "unidentified", "no-egress", "egress-allowed",
         "no-policy", "no-policy-no-egress"],
)
def test_the_source_policy_decides_whether_images_reach_the_hosted_reranker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: bool,
    policy: SourceSecurityPolicy | None, caller: AccessContext | None, calls: int,
) -> None:
    """red_proofs.toml#vision-rerank-ignores-source-policy and
    red_proofs.toml#vision-rerank-ignores-context-egress"""
    asked: list[str] = []

    class Hosted(VisionReranker):
        def reorder(self, query: str, hits: list[TrustedHit], *, principal: str) -> list[TrustedHit]:
            asked.append(query)
            return hits[::-1]

    hosted = Hosted(model="m", transport=lambda _body: "", object_root=tmp_path.as_uri())
    monkeypatch.setattr(retrieval, "vision_reranker_for", lambda *_a: hosted)
    served = search_memory(
        "store:images", HashingEmbedder(dim=64), "q",
        env={SOURCE_POLICY_ENV: "policy.json"} if configured else {},
        security_policy=policy, access_context=caller,
        retrieve=lambda *_a, **_kw: _retrieval(_result(MULTIMODAL_TENANT, [_hit("a", "one"), _hit("b", "two")])),
    )
    assert len(asked) == calls, f"{len(asked)} hosted re-rank calls carried the query and images"
    assert [hit.chunk_id for hit in served.hits] == (["b", "a"] if calls else ["a", "b"])
