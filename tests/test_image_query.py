"""A search asked with an image embeds that image, with its text, on the legs that hold images.

The federated legs are bound through `prepare_federated_execution` with `retrieve` standing in for
the trusted retrieval, as `tests/test_image_delivery.py` does; the tool tests call `recall_search`
in process with the execution stubbed, as `tests/test_mcp_auth_hunt_regressions.py` does. The
Voyage client is a fake that records what it was sent: no store, no provider and no network.
"""

from __future__ import annotations

import base64
import builtins
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

import recall.images
import recall.multimodal
from recall.embeddings import HashingEmbedder, embed_query, embedding_profile_id
from recall.federation import FederationConfig, FederationLegRejected
from recall.images import ImageQueryEmbedder, image_query
from recall.multimodal import MULTIMODAL_TENANT, MultimodalError, MultimodalQuery, VoyageMultimodalEmbedder
from recall.retrieval_plan import (
    MAX_RETRIEVAL_LATENCY_BUDGET_MS,
    RetrievalLeg,
    RetrievalPlan,
    TenantIdentity,
)
from recall.scope import Scope
from recall.security_policy import SourceRule, SourceSecurityPolicy
from recall_mcp import federation_adapter, server_search
from recall_mcp.federation_adapter import ImageQueryUnserved, prepare_federated_execution
from recall.application.retrieval import search_memory
from recall_mcp.settings import Settings
from tests.server_modules import setattr_on_server
from tests.test_image_delivery import _hit, _Registry, _result, _retrieval
from tests.test_image_tenant_routing import _Registry as _RoutingRegistry
from tests.test_mcp_auth_hunt_regressions import _authenticated, _run, _Token
from tests.test_mcp_auth_hunt_regressions import _Registry as _AuthRegistry
from recall_mcp.auth import SCOPE_FEDERATE, SCOPE_READ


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
        latency_budget_ms=MAX_RETRIEVAL_LATENCY_BUDGET_MS,
    )


def _execute(mode: str, image: MultimodalQuery, retrieve=None, *, rescue_slots: int = 1, discovered: bool = False):
    embedder, client = _multimodal()
    plan = _plan(embedding_profile_id(embedder))
    if discovered:
        plan = replace(plan, selection_reason="default+tenant_holds_images")
    execution = prepare_federated_execution(
        plan,
        config=FederationConfig(mode=mode, max_legs=2, result_k=2, primary_prefix=1, rescue_slots=rescue_slots),  # type: ignore[arg-type]  # the mode under test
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


@pytest.mark.parametrize("discovered", [False, True], ids=["configured", "discovered"])
def test_an_image_query_is_embedded_with_its_text_on_the_image_leg_only(discovered: bool) -> None:
    """The image tenant's leg sends the query's text and image together; the text leg sends neither.

    Red proof: red_proofs.toml#image-query-image-dropped.
    """
    data_url = _png_data_url()
    embedders: dict[str, object] = {}

    def retrieve(store: object, embedder: object, query: str, *_args: object, **_kwargs: object):
        tenant = str(store).split(":", 1)[1]
        embedders[tenant] = embedder
        embed_query(embedder, query)  # type: ignore[arg-type]  # both legs' embedders embed
        result = _result(tenant, [_hit(f"{tenant}-chunk", "a caption")])
        diagnostics = replace(result.diagnostics, embedding_profile=embedding_profile_id(embedder))
        return _retrieval(replace(result, diagnostics=diagnostics))

    execution, client = _execute("active", image_query(data_url), retrieve, discovered=discovered)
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


@pytest.mark.parametrize("case", ["failed-leg", "zero-slots", "short-window"])
def test_image_queries_require_an_eligible_image_result_leg(case: str) -> None:
    """Red proof: red_proofs.toml#image-query-serving-failed-leg,
    red_proofs.toml#image-query-serving-window, red_proofs.toml#image-query-serving-zero-slots.
    """
    def retrieve(store, embedder, _query, *_args, **_kwargs):
        tenant = store.removeprefix("store:")
        if case == "failed-leg" and tenant == MULTIMODAL_TENANT:
            raise RuntimeError("specialist temporarily unavailable")
        result = _result(tenant, [_hit(tenant, "a caption")])
        diagnostics = replace(result.diagnostics, embedding_profile=embedding_profile_id(embedder))
        return _retrieval(replace(result, diagnostics=diagnostics))

    outcome = None
    try:
        execution, _client = _execute(
            "active", image_query(_png_data_url()), retrieve,
            rescue_slots=0 if case == "zero-slots" else 1,
        )
        outcome = search_memory(
            execution.store, execution.embedder, "q", k=1 if case == "short-window" else 5,
            env={}, retrieve=execution.retrieve_trusted,
        )
    except ImageQueryUnserved as exc:
        outcome = exc
    assert isinstance(outcome, ImageQueryUnserved)


def test_image_queries_keep_the_retained_image_when_the_tail_is_truncated() -> None:
    """Red proof: red_proofs.toml#image-query-retained-image."""
    def retrieve(store, embedder, _query, *_args, **_kwargs):
        tenant = store.removeprefix("store:")
        hits = [_hit("text", "text")] if tenant == "memory" else [_hit("image", "first"), _hit("spare", "second")]
        result = _result(tenant, hits)
        diagnostics = replace(result.diagnostics, embedding_profile=embedding_profile_id(embedder))
        return _retrieval(replace(result, diagnostics=diagnostics))

    embedder, _client = _multimodal()
    plan = _plan(embedding_profile_id(embedder))
    plan = replace(plan, rescue_limit=2, selected_legs=(
        plan.selected_legs[0], replace(plan.selected_legs[1], limit=2),
    ))
    execution = prepare_federated_execution(
        plan, config=FederationConfig(mode="active", result_k=3, primary_prefix=1, rescue_slots=2),
        registry=_Registry(),
        current_store="store:memory", current_embedder=HashingEmbedder(dim=64), env={},
        multimodal_enabled=True, make_embedder_fn=lambda _profile, _env: embedder,
        retrieve_trusted_fn=retrieve, image=image_query(_png_data_url()),
    )
    outcome = None
    try:
        outcome = search_memory(
            execution.store, execution.embedder, "q", k=2, env={}, retrieve=execution.retrieve_trusted,
        )
    except ImageQueryUnserved as exc:
        outcome = exc
    assert not isinstance(outcome, ImageQueryUnserved)
    assert [item.chunk_id for item in outcome.hits] == ["text", "image"]


@pytest.mark.parametrize("ask_with_image", [False, True], ids=["text", "image"])
@pytest.mark.parametrize("policy", ["omit", "fail_closed"])
def test_optional_image_embedder_setup_failure_keeps_the_primary(ask_with_image: bool, policy) -> None:
    """Red proof: red_proofs.toml#image-query-rescue-setup-isolation."""
    prepared = False

    def unavailable(_profile, _env):
        assert prepared, "optional image setup must run inside federation"
        raise RuntimeError("image provider unavailable during initialization")

    def retrieve(store, _embedder, _query, *_args, **_kwargs):
        assert store == "store:memory"
        return _retrieval(_result("memory", [_hit("text", "text")]))

    embedder, _ = _multimodal()
    plan = replace(_plan(embedding_profile_id(embedder)), selection_reason="default+tenant_holds_images")
    image = image_query(_png_data_url()) if ask_with_image else None
    config = FederationConfig(mode="active", result_k=2, primary_prefix=1, rescue_slots=1, invalid_leg_policy=policy)
    execution = prepare_federated_execution(
        plan, config=config,
        registry=_Registry(), current_store="store:memory", current_embedder=HashingEmbedder(dim=64),
        env={}, multimodal_enabled=True, make_embedder_fn=unavailable, retrieve_trusted_fn=retrieve,
        image=image,
    )
    prepared = True

    if policy == "fail_closed":
        with pytest.raises(FederationLegRejected, match="failed: RuntimeError"):
            search_memory(execution.store, execution.embedder, "q", k=2, env={}, retrieve=execution.retrieve_trusted)
    elif ask_with_image:
        with pytest.raises(ImageQueryUnserved, match="no served image leg completed"):
            search_memory(execution.store, execution.embedder, "q", k=2, env={}, retrieve=execution.retrieve_trusted)
    else:
        outcome = search_memory(
            execution.store, execution.embedder, "q", k=2, env={}, retrieve=execution.retrieve_trusted,
        )
        assert [item.chunk_id for item in outcome.hits] == ["text"]


def test_optional_image_setup_cannot_start_retrieval_after_the_deadline(monkeypatch) -> None:
    """Red proof: red_proofs.toml#image-query-deadline-before-retrieval."""
    embedder, _ = _multimodal()
    now = 0.0
    searched = []

    def finish_setup_late(_profile, _env):
        nonlocal now
        now = 61.0
        return embedder

    def retrieve(store, leg_embedder, _query, *_args, **_kwargs):
        tenant = store.removeprefix("store:")
        searched.append(tenant)
        result = _result(tenant, [_hit(tenant, "caption")])
        diagnostics = replace(result.diagnostics, embedding_profile=embedding_profile_id(leg_embedder))
        return _retrieval(replace(result, diagnostics=diagnostics))

    monkeypatch.setattr(federation_adapter, "perf_counter", lambda: now, raising=False)
    plan = replace(_plan(embedding_profile_id(embedder)), selection_reason="default+tenant_holds_images")
    execution = prepare_federated_execution(
        plan, config=FederationConfig(mode="active", result_k=2, primary_prefix=1, rescue_slots=1),
        registry=_Registry(), current_store="store:memory", current_embedder=HashingEmbedder(dim=64),
        env={}, multimodal_enabled=True, make_embedder_fn=finish_setup_late, retrieve_trusted_fn=retrieve,
    )
    outcome = search_memory(
        execution.store, execution.embedder, "q", k=2, env={}, retrieve=execution.retrieve_trusted,
    )

    assert now == 61.0
    assert searched == ["memory"]
    assert [item.chunk_id for item in outcome.hits] == ["memory"]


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


def test_image_admission_follows_the_authorized_read(monkeypatch) -> None:
    """Red proof: red_proofs.toml#image-query-read-gate-order."""
    events: list[str] = []

    class ReadRegistry(_AuthRegistry):
        def get(self, tenant: str):
            events.append("read")
            return super().get(tenant)

    def admit(data_url: str):
        events.append("image")
        return image_query(data_url)

    _stub_search(monkeypatch, {})
    setattr_on_server(monkeypatch, "image_query", admit)
    _run("recall_search", _authenticated(ReadRegistry()), monkeypatch, _Token([SCOPE_READ]),
         query="q", image=_png_data_url())

    assert events == ["read", "image"]


def test_image_availability_uses_the_authorized_source_scope(monkeypatch, tmp_path) -> None:
    """Red proof: red_proofs.toml#image-tenant-source-policy."""
    seen: list[Scope | None] = []
    policy = SourceSecurityPolicy((SourceRule("photos"),))

    def holds(_record_type: str, *, scope: Scope | None = None) -> bool:
        seen.append(scope)
        return True

    class ScopedRegistry(_RoutingRegistry):
        def get(self, tenant: str):
            return SimpleNamespace(tenant=tenant, holds_record_type=holds)

        def _get_federation_store(self, tenant: str, expected_profile: str):
            return self.get(tenant)

    plan_for = server_search._retrieval_plan_for
    _stub_search(monkeypatch, {})
    setattr_on_server(monkeypatch, "_retrieval_plan_for", plan_for)
    state = _authenticated(ScopedRegistry())
    state["source_security_policy"] = policy
    state["settings"] = Settings.from_env({
        "RECALL_FEDERATION_MODE": "active",
        "RECALL_MULTIMODAL_ENABLED": "1",
        "RECALL_MULTIMODAL_OBJECT_ROOT": tmp_path.as_uri(),
    })

    _run("recall_search", state, monkeypatch, _Token([SCOPE_READ, SCOPE_FEDERATE], "memory"),
         query="q", source="photos/board.png")

    assert seen == [Scope(source="photos/board.png", source_prefixes=("photos",),
                          security_policy_digest=policy.digest)]


def test_image_search_passes_the_verified_read_principal(monkeypatch) -> None:
    """Red proof: red_proofs.toml#image-reference-authenticated-principal."""
    seen = []
    _stub_search(monkeypatch, {})

    def search(**kwargs):
        seen.append(kwargs.get("media_principal"))
        return SimpleNamespace(model_copy=lambda **_: SimpleNamespace(model_dump_json=lambda **_: "{}"))

    setattr_on_server(monkeypatch, "search_memory", search)
    _run("recall_search", _authenticated(_AuthRegistry()), monkeypatch, _Token([SCOPE_READ]), query="q")
    assert seen == ["agent-1"]


def test_image_query_bounds_the_input_before_decoding(monkeypatch) -> None:
    """Red proof: red_proofs.toml#image-query-predecode-budget."""
    data_url = _png_data_url()
    decode = recall.images._split_data_url
    decoded = []

    def capture(value):
        decoded.append(True)
        return decode(value)

    monkeypatch.setattr(recall.images, "DEFAULT_MAX_MEDIA_BYTES", 3, raising=False)
    monkeypatch.setattr(recall.images, "_split_data_url", capture)
    try:
        image_query(data_url)
    except MultimodalError:
        pass
    assert decoded == []


def test_image_query_rejects_an_incomplete_jpeg_before_embedding() -> None:
    """Red proof: red_proofs.toml#image-query-pixel-validation."""
    out = BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(out, format="JPEG")
    data_url = "data:image/jpeg;base64," + base64.b64encode(out.getvalue()[:-2]).decode("ascii")
    rejected = False
    try:
        image_query(data_url)
    except MultimodalError:
        rejected = True
    assert rejected


def test_image_query_keeps_its_admission_fit(monkeypatch) -> None:
    """Red proof: red_proofs.toml#image-query-repeats-fitting."""
    monkeypatch.setattr(recall.multimodal, "VOYAGE_MAX_IMAGE_PIXELS", 16)
    query = image_query(_png_data_url())
    with Image.open(BytesIO(query.image_bytes)) as image:
        assert image.size == (4, 4)


def test_image_search_reports_missing_decoder(monkeypatch) -> None:
    """Red proof: red_proofs.toml#image-query-decoder-unavailable."""
    data_url = _png_data_url()
    initial_import = builtins.__import__

    def without_pillow(name, *args, **kwargs):
        if name == "PIL":
            raise ImportError("Pillow unavailable")
        return initial_import(name, *args, **kwargs)

    _stub_search(monkeypatch, {})
    monkeypatch.setattr(builtins, "__import__", without_pillow)
    outcome = None
    try:
        _run("recall_search", _authenticated(_AuthRegistry()), monkeypatch, _Token([SCOPE_READ]),
             query="q", image=data_url)
    except (ImportError, ToolError) as exc:
        outcome = exc
    assert isinstance(outcome, ToolError) and "Pillow" in str(outcome)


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
