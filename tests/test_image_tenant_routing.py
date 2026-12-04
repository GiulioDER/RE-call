"""A search reaches the image tenant because that tenant holds images, not because of its words.

`_retrieval_plan_for` is called with a real `RetrievalPlanResolver` and no configured route, so
without the image tenant every query gets the single tenant compatibility plan. The registry is a
`StoreRegistry` that opens no pool: it reports whether the image tenant holds an image row, and
refuses a plan whose image leg has no certified calibration, as the real one does.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import recall_mcp.server as server
from recall.federation import FederationConfig, FederationLeg, federate
from recall.multimodal import MULTIMODAL_TENANT
from recall.retrieval_plan import RetrievalPlan, RetrievalPlanResolver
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
    def __init__(self, *, holds_images: bool = True, certified: bool = True) -> None:  # noqa: D107 - skips the real pools on purpose
        self._allowed = frozenset({TEXT_TENANT, MULTIMODAL_TENANT})
        self._holds_images = holds_images
        self._certified = certified

    def get(self, tenant: str) -> Any:
        return SimpleNamespace(holds_record_type=lambda record_type: self._holds_images and record_type == "image")

    def validate_retrieval_plan(self, plan: RetrievalPlan) -> RetrievalPlan:
        if MULTIMODAL_TENANT in plan.selected_tenants and not self._certified:
            raise RuntimeError(f"retrieval plan tenant {MULTIMODAL_TENANT!r} has no certified calibration")
        return plan


def _plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    modality: str | None = None,
    registry: _Registry | None = None,
    scopes: tuple[str, ...] = (SCOPE_READ, SCOPE_FEDERATE),
    claims: dict[str, object] | None = None,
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
    }
    return server._retrieval_plan_for(
        state,
        SimpleNamespace(tenant=TEXT_TENANT),
        "what was on the whiteboard after the review",
        scope=None,
        source=None,
        modality=modality,
        route_id=None,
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
