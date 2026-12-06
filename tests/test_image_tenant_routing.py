"""A search reaches the image tenant because that tenant holds images, not because of its words.

`_retrieval_plan_for` is called with a real `RetrievalPlanResolver` and no configured route, so
without the image tenant every query gets the single tenant compatibility plan. The registry is a
`StoreRegistry` that opens no pool: it reports whether the image tenant holds an image row, and
refuses a plan whose image leg has no certified calibration, as the real one does.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Any

import pytest

import recall.generation_store
import recall.schema
import recall_mcp.server as server
from recall.embeddings import HashingEmbedder
from recall.federation import FederationConfig, FederationLeg, federate
from recall.multimodal import MULTIMODAL_DIMENSION, MULTIMODAL_EMBEDDING_PROFILE, MULTIMODAL_TENANT
from recall.retrieval_plan import RetrievalPlan, RetrievalPlanResolver, TenantIdentity
from recall.types import (
    Chunk,
    Provenance,
    RetrievalDiagnostics,
    StalenessReport,
    TrustedHit,
    TrustedResult,
    Validity,
)
from recall_mcp.auth import SCOPE_FEDERATE, SCOPE_READ
from recall_mcp.settings import Settings
from recall_mcp.stores import StoreRegistry
from tests.server_modules import setattr_on_server

NOW = datetime.now(timezone.utc)
TEXT_TENANT = "memory"


class _Registry(StoreRegistry):
    def __init__(self, *, holds_images: bool = True, certified: bool = True, deferred: bool = False) -> None:  # noqa: D107 - skips the real pools on purpose
        self._allowed = frozenset({TEXT_TENANT, MULTIMODAL_TENANT})
        self._holds_images = holds_images
        self._certified = certified
        self._deferred = deferred
        self.image_reads: list[str | None] = []
        self.validation_count = 0

    def get(self, tenant: str) -> Any:
        if tenant == MULTIMODAL_TENANT:
            self.image_reads.append(None)
        return self._store()

    def _get_federation_store(self, tenant: str, expected_profile: str) -> Any:
        if tenant == MULTIMODAL_TENANT:
            self.image_reads.append(expected_profile)
        return self._store()

    def _store(self):
        return SimpleNamespace(
            holds_record_type=lambda record_type, **_kwargs: self._holds_images and record_type == "image",
        )

    def validate_retrieval_plan(self, plan: RetrievalPlan) -> RetrievalPlan:
        if MULTIMODAL_TENANT not in plan.selected_tenants:
            return plan
        self.validation_count += 1
        if not self._certified:
            raise RuntimeError(f"retrieval plan tenant {MULTIMODAL_TENANT!r} has no certified calibration")
        if self._deferred:
            return plan
        return plan.with_identities({
            tenant: TenantIdentity(
                tenant=tenant, generation=f"{tenant}-generation", calibration=f"{tenant}-calibration",
                embedding_profile=MULTIMODAL_EMBEDDING_PROFILE if tenant == MULTIMODAL_TENANT else "hashing-64",
                calibration_status="certified", trust_state="trusted",
            )
            for tenant in plan.selected_tenants
        })


def _plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    modality: str | None = None,
    registry: _Registry | None = None,
    scopes: tuple[str, ...] = (SCOPE_READ, SCOPE_FEDERATE),
    claims: dict[str, object] | None = None,
    federation: FederationConfig | None = None,
    query: str = "what was on the whiteboard after the review",
    image_attached: bool = False,
) -> RetrievalPlan:
    token = SimpleNamespace(scopes=list(scopes), claims=claims or {"tenant": TEXT_TENANT}, client_id="agent-1")
    setattr_on_server(monkeypatch, "get_access_token", lambda: token)
    settings = Settings.from_env(
        {"RECALL_MULTIMODAL_ENABLED": "1", "RECALL_MULTIMODAL_OBJECT_ROOT": tmp_path.as_uri()}
    )
    state = {
        "retrieval_plan_resolver": RetrievalPlanResolver.from_env({}),
        "stores": registry or _Registry(),
        "settings": settings,
        "federation_config": federation or FederationConfig(mode="active"),
    }
    return server._retrieval_plan_for(
        state,
        SimpleNamespace(tenant=TEXT_TENANT),
        query,
        scope=None,
        source=None,
        modality=modality,
        route_id=None,
        image_attached=image_attached,
    )


def _tenants_or_error(call: Callable[[], RetrievalPlan]) -> object:
    """The plan's tenants, or the exception the call raised, so a refusal fails an assertion."""
    try:
        return call().selected_tenants
    except (PermissionError, RuntimeError) as exc:
        return exc


def _hit(chunk_id: str, source: str, text: str, *, metadata: dict[str, object] | None = None) -> TrustedHit:
    return TrustedHit(
        chunk=Chunk(chunk_id, source, text, metadata or {}),
        cosine=0.5,
        confidence=0.9,
        verdict="ok",
        provenance=Provenance(source, source, 1, NOW),
        validity=Validity(None, None, None),
    )


def _leg(tenant: str, hits: list[TrustedHit]) -> FederationLeg:
    result = TrustedResult(
        query="query",
        hits=hits,
        abstained=not hits,
        reason="" if hits else "no memory retrieved at all",
        gap_warning=False,
        staleness=StalenessReport(False, NOW, None, timedelta(days=2)),
        diagnostics=RetrievalDiagnostics(embedding_profile=f"{tenant}-profile"),
        calibration_id=f"{tenant}-calibration",
        calibration_status="certified",
        tenant_id=tenant,
        generation_id=f"{tenant}-generation",
        trust_state="trusted",
    )
    return FederationLeg(
        tenant_id=tenant,
        generation_id=f"{tenant}-generation",
        embedding_profile=f"{tenant}-profile",
        calibration_id=f"{tenant}-calibration",
        calibration_status="certified",
        route="primary" if tenant == TEXT_TENANT else "image",
        retrieve=lambda _query, _k: result,
    )


def test_a_query_with_no_modality_hint_finds_an_image_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A plain text question, with no hint, is served the image row the image tenant holds.

    Red proof: red_proofs.toml#image-tenant-never-joins.
    """
    plan = _plan(monkeypatch, tmp_path)

    by_tenant = {
        TEXT_TENANT: [_hit("t1", "notes.md", "the review moved to Thursday")],
        MULTIMODAL_TENANT: [
            _hit("image:abc", "board.jpg", "the whiteboard after the review", metadata={"record_type": "image"})
        ],
    }
    result = federate(
        "what was on the whiteboard after the review",
        [_leg(tenant, by_tenant[tenant]) for tenant in plan.selected_tenants],
        FederationConfig(mode="active"),
    )

    served = [(candidate.tenant_id, candidate.hit.chunk.id) for candidate in result.served]
    assert (MULTIMODAL_TENANT, "image:abc") in served, served
    assert plan.selection_reason.endswith("tenant_holds_images")


def test_a_text_hint_keeps_image_memories_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An explicit ``text`` modality narrows the search to the caller's tenant.

    Red proof: red_proofs.toml#image-tenant-ignores-text-hint.
    """
    assert _plan(monkeypatch, tmp_path, modality="text").selected_tenants == (TEXT_TENANT,)


def test_a_temporal_question_does_not_join_the_image_tenant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A question that asks when something happened is not sent to the image tenant.

    Red proof: red_proofs.toml#temporal-question-joins-image-tenant.
    """
    registry = _Registry()
    plan = _plan(monkeypatch, tmp_path, registry=registry, query="When did I photograph the whiteboard?")
    assert plan.selected_tenants == (TEXT_TENANT,)
    assert registry.image_reads == []


def test_a_temporal_question_with_an_image_still_joins_the_image_tenant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A search that sends an image reaches the image tenant whatever its words ask.

    Red proof: red_proofs.toml#temporal-question-with-image-skips-image-tenant.
    """
    plan = _plan(
        monkeypatch, tmp_path, query="When did I photograph the whiteboard?", image_attached=True
    )
    assert plan.selected_tenants == (TEXT_TENANT, MULTIMODAL_TENANT)


def test_an_image_tenant_without_images_is_not_searched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The gate is the data: an empty image tenant adds no leg.

    Red proof: red_proofs.toml#image-tenant-joins-without-images.
    """
    plan = _plan(monkeypatch, tmp_path, registry=_Registry(holds_images=False))
    assert plan.selected_tenants == (TEXT_TENANT,)


def test_an_uncertified_image_tenant_leaves_the_search_as_it_was(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An image tenant with no certified calibration is left out, and the text search still runs.

    Red proof: red_proofs.toml#image-tenant-unvalidated-join.
    """
    registry = _Registry(certified=False)
    assert _tenants_or_error(lambda: _plan(monkeypatch, tmp_path, registry=registry)) == (TEXT_TENANT,)


def test_image_route_uses_the_specialist_profile_and_validates_once(monkeypatch, tmp_path) -> None:
    """Red proof: red_proofs.toml#image-tenant-specialist-binding,
    red_proofs.toml#image-tenant-validates-twice.
    """
    registry = _Registry()
    plan = _plan(monkeypatch, tmp_path, registry=registry)
    assert (registry.image_reads, registry.validation_count) == ([MULTIMODAL_EMBEDDING_PROFILE], 1)
    assert plan.selected_tenants == (TEXT_TENANT, MULTIMODAL_TENANT)


def test_a_deferred_tenant_identity_keeps_the_compatibility_route(monkeypatch, tmp_path) -> None:
    """Red proof: red_proofs.toml#image-tenant-deferred-identity."""
    plan = _plan(monkeypatch, tmp_path, registry=_Registry(deferred=True))
    assert plan.selected_tenants == (TEXT_TENANT,)


def test_generation_plan_reads_the_recorded_embedding_profile(monkeypatch) -> None:
    """Red proof: red_proofs.toml#image-tenant-generation-binding."""
    registry = object.__new__(StoreRegistry)
    registry._allowed = frozenset({TEXT_TENANT, MULTIMODAL_TENANT})
    registry._control_plane = None
    registry._embedding_profile = "hashing-64"
    registry._multimodal_enabled = False

    def store_for(tenant):
        profile = MULTIMODAL_EMBEDDING_PROFILE if tenant == MULTIMODAL_TENANT else "hashing-64"
        resolution = SimpleNamespace(
            status=SimpleNamespace(value="certified"), artifact=SimpleNamespace(calibration_id="calibration"),
        )
        return SimpleNamespace(
            generation_binding=lambda: {"generation_id": tenant, "embedder_profile_id": profile},
            resolve_calibration=lambda: resolution,
        )

    monkeypatch.setattr(registry, "get", store_for)
    plan = RetrievalPlan(
        route_id="single-tenant-compat-v1",
        primary_tenant=TEXT_TENANT, allowed_tenants=frozenset({TEXT_TENANT}),
    ).with_data_tenant(MULTIMODAL_TENANT, "tenant_holds_images")
    resolved = registry.validate_retrieval_plan(plan)
    assert resolved.selected_legs[1].identity.embedding_profile == MULTIMODAL_EMBEDDING_PROFILE


def test_readiness_get_uses_the_configured_image_generation_identity(monkeypatch) -> None:
    """Red proof: red_proofs.toml#image-tenant-readiness-profile."""
    registry = object.__new__(StoreRegistry)
    registry._allowed = frozenset({MULTIMODAL_TENANT})
    registry._generation_mode = False
    registry._embedding_profile = "hashing-64"
    registry._multimodal_enabled = True
    registry._dim = 64
    registry._lock = Lock()
    registry._closed = False
    image_store = SimpleNamespace(tenant=MULTIMODAL_TENANT)
    registry._stores = {(MULTIMODAL_TENANT, "image-generation"): image_store}
    generation = SimpleNamespace(
        state="active", generation_id="image-generation", physical_table="image_chunks",
        dimension=MULTIMODAL_DIMENSION, embedding_profile=MULTIMODAL_EMBEDDING_PROFILE,
    )
    monkeypatch.setattr(registry, "_route", lambda _tenant: SimpleNamespace(active=generation))
    outcome = None
    try:
        outcome = registry._get_federation_store(MULTIMODAL_TENANT, MULTIMODAL_EMBEDDING_PROFILE)
    except RuntimeError as exc:
        outcome = exc
    assert outcome is image_store


def test_shared_generation_store_keeps_the_schema_width(monkeypatch) -> None:
    """Red proof: red_proofs.toml#image-tenant-shared-generation-width."""
    registry = object.__new__(StoreRegistry)
    registry._allowed = frozenset({MULTIMODAL_TENANT})
    registry._generation_mode = True
    registry._embedding_profile = "hashing-64"
    registry._dim = 64
    registry._lock = Lock()
    registry._closed = False
    registry._stores = {}
    registry._table = None
    registry._dsn = "postgresql:///unused"
    registry._shared = None
    registry._statement_timeout_ms = 100
    monkeypatch.setattr(registry, "_route", lambda _tenant: None)
    checked = []

    def store_factory(_dsn, *, dim, **_kwargs):
        return SimpleNamespace(check_schema=lambda: checked.append(dim))

    monkeypatch.setattr(recall.generation_store, "GenerationStore", store_factory)
    registry._get_federation_store(MULTIMODAL_TENANT, MULTIMODAL_EMBEDDING_PROFILE)
    assert checked == [64]


def test_enterprise_readiness_uses_a_primary_compatible_probe(monkeypatch, tmp_path) -> None:
    """Red proof: red_proofs.toml#image-tenant-primary-readiness-probe."""
    text_tenant = "text"
    tenants = frozenset({MULTIMODAL_TENANT, text_tenant})
    settings = Settings.from_env({
        "RECALL_DSN": "postgresql:///unused",
        "RECALL_EMBEDDER": "hashing",
        "RECALL_ENV": "development",
        "RECALL_INDEX_MODE": "generation",
        "RECALL_ENTERPRISE_CONTROL_PLANE": "1",
        "RECALL_MULTIMODAL_ENABLED": "1",
        "RECALL_MULTIMODAL_OBJECT_ROOT": tmp_path.as_uri(),
    })
    reads = []
    checked = []

    def probe(tenant_id):
        reads.append(tenant_id)
        return SimpleNamespace(tenant=tenant_id, check_rls_effective=lambda: True)

    registry = SimpleNamespace(
        allowed_tenants=tenants, get=probe, _get_federation_store=lambda tenant_id, _profile: probe(tenant_id),
        max_connections=lambda: 1, connection_budget=1, control_plane=None, close=lambda: None,
    )
    setattr_on_server(monkeypatch, "StoreRegistry", lambda **_kwargs: registry)
    setattr_on_server(monkeypatch, "make_embedder", lambda *_args, **_kwargs: HashingEmbedder(dim=64))
    setattr_on_server(monkeypatch, "load_source_policy", lambda _env: object())
    setattr_on_server(monkeypatch, "calibration_load_for", lambda _profile: None)
    monkeypatch.setattr(recall.schema, "schema_status", lambda *_args, **_kwargs: SimpleNamespace(compatible=True))

    class StopAtReadiness(Exception):
        pass

    def readiness(store, _embedder, **_kwargs):
        checked.append(store.tenant)
        raise StopAtReadiness

    setattr_on_server(monkeypatch, "check_enterprise_readiness", readiness)

    async def drive():
        async with server._make_lifespan(SimpleNamespace(tenants=tenants), settings=settings)(None):
            raise AssertionError("startup skipped the enterprise gate")

    with pytest.raises(StopAtReadiness):
        asyncio.run(drive())
    assert checked == [text_tenant]
    assert sorted(reads) == sorted(tenants)


@pytest.mark.parametrize("federation", [
    FederationConfig(mode="off"),
    FederationConfig(mode="active", max_legs=1, max_concurrency=1),
], ids=["off", "one-leg"])
def test_plans_without_federation_capacity_do_not_probe_images(monkeypatch, tmp_path, federation) -> None:
    """Red proof: red_proofs.toml#image-tenant-effective-fanout."""
    registry = _Registry()
    plan = _plan(monkeypatch, tmp_path, registry=registry, federation=federation)
    assert (plan.selected_tenants, registry.image_reads) == ((TEXT_TENANT,), [])


@pytest.mark.parametrize(
    ("scopes", "claims"),
    [
        ((SCOPE_READ,), {"tenant": TEXT_TENANT}),
        ((SCOPE_READ, SCOPE_FEDERATE), {"tenant": TEXT_TENANT, "bound_tenants": [TEXT_TENANT]}),
    ],
    ids=["without-federate-scope", "bound-to-its-own-tenant"],
)
def test_a_caller_who_may_not_read_the_image_tenant_keeps_its_own_search(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    scopes: tuple[str, ...],
    claims: dict[str, object],
) -> None:
    """The image tenant joins only a search whose caller could have named it; otherwise the
    caller's own search runs unchanged, rather than being refused for a leg it did not ask for.

    Red proof: red_proofs.toml#image-tenant-ignores-federate-scope,
    red_proofs.toml#image-tenant-ignores-subject-binding.
    """
    outcome = _tenants_or_error(lambda: _plan(monkeypatch, tmp_path, scopes=scopes, claims=claims))
    assert outcome == (TEXT_TENANT,)
