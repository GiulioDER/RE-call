"""A search asked with an image embeds that image, with its text, on the legs that hold images.

The federated legs are bound through `prepare_federated_execution` with `retrieve` standing in for
the trusted retrieval, as `tests/test_image_delivery.py` does; the tool tests call `recall_search`
in process with the execution stubbed, as `tests/test_mcp_auth_hunt_regressions.py` does. The
Voyage client is a fake that records what it was sent: no store, no provider and no network.
"""

from __future__ import annotations

import base64
from io import BytesIO
from types import SimpleNamespace

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

from recall.embeddings import HashingEmbedder, embed_query, embedding_profile_id
from recall.federation import FederationConfig
from recall.images import ImageQueryEmbedder, image_query
from recall.multimodal import MULTIMODAL_TENANT, MultimodalQuery, VoyageMultimodalEmbedder
from recall.retrieval_plan import RetrievalLeg, RetrievalPlan, TenantIdentity
from recall_mcp.federation_adapter import ImageQueryUnserved, prepare_federated_execution
from recall_mcp.retrieval import search_memory
from tests.server_modules import setattr_on_server
from tests.test_image_delivery import _hit, _Registry, _result, _retrieval
from tests.test_mcp_auth_hunt_regressions import _authenticated, _run, _Token
from tests.test_mcp_auth_hunt_regressions import _Registry as _AuthRegistry
from recall_mcp.auth import SCOPE_READ


def _png_data_url() -> str:
    out = BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


class _Client:
    """Records every multimodal request; each vector is 1024 wide, as the probe expects."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, list[dict]]] = []

    def multimodal_embed(self, *, inputs, model, input_type, **_kwargs):
        self.requests.append((input_type, [dict(item) for item in inputs]))
        return SimpleNamespace(embeddings=[[1.0] + [0.0] * 1023 for _ in inputs])


def _multimodal() -> tuple[VoyageMultimodalEmbedder, _Client]:
    client = _Client()
    embedder = VoyageMultimodalEmbedder(client=client, token_counter=lambda texts: [len(t) for t in texts])
    client.requests.clear()
    return embedder, client


def _plan(image_profile: str) -> RetrievalPlan:
    def identity(tenant: str, profile: str) -> TenantIdentity:
        return TenantIdentity(
            tenant=tenant,
            generation=f"{tenant}-generation",
            embedding_profile=profile,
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
            RetrievalLeg("primary", "memory", 3, identity("memory", "hashing-64")),
            RetrievalLeg("rescue", MULTIMODAL_TENANT, 1, identity(MULTIMODAL_TENANT, image_profile)),
        ),
    )


def _execute(mode: str, image: MultimodalQuery, retrieve=None):
    embedder, client = _multimodal()
    execution = prepare_federated_execution(
        _plan(embedding_profile_id(embedder)),
        config=FederationConfig(mode=mode, max_legs=2, result_k=2, primary_prefix=1, rescue_slots=1),  # type: ignore[arg-type]  # the mode under test
        registry=_Registry(),  # type: ignore[arg-type]  # the adapter reads only _get_federation_store
        current_store="store:memory",
        current_embedder=HashingEmbedder(dim=64),
        env={},
        multimodal_enabled=True,
        make_embedder_fn=lambda _profile, _env: embedder,
        retrieve_trusted_fn=retrieve or (lambda *_a, **_k: None),
        image=image,
    )
    return execution, client


def test_an_image_query_is_embedded_with_its_text_on_the_image_leg_only() -> None:
    """The image tenant's leg sends the query's text and image together; the text leg sends neither.

    Red proof: red_proofs.toml#image-query-image-dropped.
    """
    data_url = _png_data_url()
    embedders: dict[str, object] = {}

    def retrieve(store: object, embedder: object, query: str, *_args: object, **_kwargs: object):
        tenant = str(store).split(":", 1)[1]
        embedders[tenant] = embedder
        embed_query(embedder, query)  # type: ignore[arg-type]  # both legs' embedders embed
        return _retrieval(_result(tenant, [_hit(f"{tenant}-chunk", "a caption")]))

    execution, client = _execute("active", image_query(data_url), retrieve)
    search_memory(
        execution.store, execution.embedder, "the whiteboard", k=5, env={},
        retrieve=execution.retrieve_trusted, media_tenants=execution.tenants,
    )

    assert client.requests == [
        ("query", [{"content": [
            {"type": "text", "text": "the whiteboard"},
            {"type": "image_base64", "image_base64": data_url},
        ]}]),
    ]
    assert not isinstance(embedders["memory"], ImageQueryEmbedder)


def test_an_image_query_whose_image_leg_is_only_shadowed_is_refused() -> None:
    """Shadow mode serves the primary leg alone, so the image would never shape what is served.

    Red proof: red_proofs.toml#image-query-shadow-leg-counts.
    """
    with pytest.raises(ImageQueryUnserved, match="embeds images"):
        _execute("shadow", image_query(_png_data_url()))


def test_an_image_query_on_a_text_only_search_is_refused() -> None:
    """With federation off a text embedder serves alone: the image is refused, never dropped.

    Red proof: red_proofs.toml#image-query-unserved-answered.
    """
    with pytest.raises(ImageQueryUnserved, match="embeds images"):
        _execute("off", image_query(_png_data_url()))


def _stub_search(monkeypatch, seen: dict[str, object], prepare=None) -> None:
    plan = RetrievalPlan(route_id="acme-route", primary_tenant="acme", allowed_tenants=frozenset({"acme"}))
    setattr_on_server(monkeypatch, "_retrieval_plan_for", lambda *args, **kwargs: plan)

    def prepared(*_args, **kwargs):
        seen["image"] = kwargs.get("image")
        return SimpleNamespace(store=kwargs["current_store"], embedder=None, retrieve_trusted=None, tenants=frozenset())

    setattr_on_server(monkeypatch, "prepare_federated_execution", prepare or prepared)
    setattr_on_server(monkeypatch, "federation_diagnostics", lambda _: None)
    setattr_on_server(
        monkeypatch, "search_memory",
        lambda **kwargs: SimpleNamespace(model_copy=lambda update: SimpleNamespace(model_dump_json=lambda **opts: "{}")),
    )


def test_recall_search_hands_the_image_it_was_asked_with_to_the_execution(monkeypatch) -> None:
    """The decoded image, with its media type, reaches the legs' binding.

    Red proof: red_proofs.toml#image-query-not-forwarded.
    """
    seen: dict[str, object] = {}
    _stub_search(monkeypatch, seen)
    data_url = _png_data_url()

    _run("recall_search", _authenticated(_AuthRegistry()), monkeypatch, _Token([SCOPE_READ]), query="q", image=data_url)

    image = seen["image"]
    assert isinstance(image, MultimodalQuery)
    assert (image.media_type, image.image_bytes) == ("image/png", base64.b64decode(data_url.split(",", 1)[1]))


@pytest.mark.parametrize(
    "image",
    ["not a data url", "data:image/png;base64," + base64.b64encode(b"not a png").decode("ascii")],
    ids=["not-a-data-url", "unreadable-png"],
)
def test_recall_search_refuses_an_image_it_cannot_read(monkeypatch, image: str) -> None:
    """Bytes that are not a readable image of their declared type are refused before any embedding.

    Red proof: red_proofs.toml#image-query-admission-not-strict.
    """
    _stub_search(monkeypatch, {})

    with pytest.raises(ToolError, match="image"):
        _run("recall_search", _authenticated(_AuthRegistry()), monkeypatch, _Token([SCOPE_READ]), query="q", image=image)


def test_recall_search_reports_an_image_no_served_tenant_can_embed(monkeypatch) -> None:
    """The refusal reaches the caller as a tool error that says why, not as a bare failure.

    Red proof: red_proofs.toml#image-query-refusal-unreported.
    """

    def unserved(*_args, **_kwargs):
        raise ImageQueryUnserved("an image query needs a served tenant that embeds images; this search has none")

    _stub_search(monkeypatch, {}, prepare=unserved)

    with pytest.raises((ToolError, ImageQueryUnserved)) as raised:
        _run(
            "recall_search", _authenticated(_AuthRegistry()), monkeypatch, _Token([SCOPE_READ]),
            query="q", image=_png_data_url(),
        )
    assert isinstance(raised.value, ToolError)
    assert "embeds images" in str(raised.value)
