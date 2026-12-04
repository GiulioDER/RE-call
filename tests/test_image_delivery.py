"""An image memory a search serves goes out as the reference to its original plus its text.

Driven through `search_memory`, with `retrieve` standing in for the trusted retrieval, and for the
federated case through `prepare_federated_execution` as `tests/test_federation_adapter.py` does.
No store, no embedding provider and no network.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from recall.embeddings import HashingEmbedder
from recall.federation import FederationConfig
from recall.multimodal import MULTIMODAL_TENANT, MediaObjectRef
from recall.profiles import resolve_retrieval_profile
from recall.retrieval_plan import RetrievalLeg, RetrievalPlan, TenantIdentity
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
from recall_mcp.federation_adapter import prepare_federated_execution
from recall_mcp.retrieval import _Retrieval, search_memory

NOW = datetime.now(timezone.utc)
MIB = 1024 * 1024


def _image_metadata(root: str, digest: str, *, byte_size: int = 1000) -> dict[str, object]:
    ref = MediaObjectRef(
        content_digest=digest,
        media_type="image/png",
        byte_size=byte_size,
        object_uri=f"{root}/{digest}.png",
        tenant_id=MULTIMODAL_TENANT,
        caption="the whiteboard after the review",
    )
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
