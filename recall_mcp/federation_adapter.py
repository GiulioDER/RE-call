"""Serving adapter from versioned route plans to bounded specialist federation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from threading import Lock
from time import perf_counter
from typing import Any

from recall.embeddings import Embedder, embedding_profile_id
from recall.federation import (
    MAX_FEDERATION_CANDIDATE_K,
    FederatedCandidate,
    FederationConfig,
    FederationLeg,
    FederationResult,
    federate,
)
from recall.delivery import DeliveryOmission, FederatedDelivery
from recall.images import ImageQueryEmbedder
from recall.multimodal import MultimodalQuery, VoyageMultimodalEmbedder
from recall.retrieval_plan import (
    DEFAULT_RETRIEVAL_ROUTE_ID,
    RetrievalLeg,
    RetrievalPlan,
    RetrievalPlanError,
    TenantIdentity,
)
from recall.support import merge_calibration_coverage
from recall.trust import decision_state_for
from recall.types import TrustedResult
from recall.security_policy import AccessContext
from recall.model_factories import make_profile_embedder
from recall.application.retrieval import _Retrieval, _retrieve_trusted
from recall_mcp.stores import StoreRegistry


RetrieveTrusted = Callable[..., _Retrieval]
IMAGE_TENANT_SELECTION_REASON = "tenant_holds_images"


class ImageQueryUnserved(RetrievalPlanError):
    """A search asked with an image, and no tenant it serves from can embed one."""


@dataclass
class FederationExecution:
    """The selected primary execution boundary and optional bounded merge callback."""

    store: Any
    embedder: Embedder
    retrieve_trusted: RetrieveTrusted | None
    diagnostics: dict[str, object]
    #: The tenants an active merge may serve hits from; empty when only the primary is served.
    tenants: frozenset[str] = frozenset()


@dataclass(frozen=True)
class _ResolvedIdentity:
    """A leg identity whose every field `_identity_for` has proven present and certified."""

    generation: str
    embedding_profile: str
    calibration: str
    calibration_status: str


def _identity_for(tenant: str, identity: TenantIdentity | None) -> _ResolvedIdentity:
    if identity is None:
        raise RetrievalPlanError(
            f"retrieval plan tenant {tenant!r} has no resolved generation identity"
        )
    required = {
        "generation": identity.generation,
        "embedding_profile": identity.embedding_profile,
        "calibration": identity.calibration,
        "calibration_status": identity.calibration_status,
        "trust_state": identity.trust_state,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise RetrievalPlanError(
            f"retrieval plan tenant {tenant!r} has unresolved identity fields: "
            + ", ".join(missing)
        )
    if identity.calibration_status != "certified" or identity.trust_state != "trusted":
        raise RetrievalPlanError(
            f"retrieval plan tenant {tenant!r} is not certified for federation"
        )
    return _ResolvedIdentity(
        generation=str(identity.generation),
        embedding_profile=str(identity.embedding_profile),
        calibration=str(identity.calibration),
        calibration_status=str(identity.calibration_status),
    )


def _asking_with(
    embedders: Mapping[str, Embedder],
    served: frozenset[str],
    image: MultimodalQuery | None,
    *,
    deferred_image_tenant: str | None = None,
) -> dict[str, Embedder]:
    """Each leg's embedder, with the image a search asks with given to every multimodal one.

    An image no served leg can embed is refused rather than dropped: the search would otherwise
    answer the query's text alone as though it had looked at the image.
    """
    if image is None:
        return dict(embedders)
    asking: dict[str, Embedder] = {
        tenant: ImageQueryEmbedder(embedder, image) if isinstance(embedder, VoyageMultimodalEmbedder) else embedder
        for tenant, embedder in embedders.items()
    }
    if deferred_image_tenant not in served and not any(
        isinstance(asking[tenant], ImageQueryEmbedder) for tenant in served
    ):
        raise ImageQueryUnserved("an image query needs a served tenant that embeds images; this search has none")
    return asking


def _check_optional_budget(deadline: float | None) -> None:
    if deadline is not None and perf_counter() >= deadline:
        raise TimeoutError("the optional image leg exhausted its latency budget during setup")


def _federated_delivery(
    result: FederationResult, retrievals: Mapping[str, _Retrieval], primary_tenant: str, limit: int,
) -> FederatedDelivery:
    if result.active:
        served = result.served[:limit]
        hit_tenants = tuple(candidate.tenant_id for candidate in served)
        sent = {(candidate.tenant_id, candidate.hit.chunk.id) for candidate in served}
        tenants = [leg.tenant_id for leg in result.diagnostics.legs if leg.accepted]
    else:
        hits = retrievals[primary_tenant].result.hits[:limit]
        hit_tenants = (primary_tenant,) * len(hits)
        sent = {(primary_tenant, hit.chunk.id) for hit in hits}
        tenants = [primary_tenant]

    omitted: list[DeliveryOmission] = []
    for tenant in tenants:
        leg = retrievals[tenant].result
        for hit in leg.hits:
            if (tenant, hit.chunk.id) not in sent:
                reason = f"verdict:{hit.verdict}" if result.active and hit.verdict != "ok" else "federation_cut"
                omitted.append(DeliveryOmission(tenant, hit.chunk.id, reason, hit.confidence))
        omitted.extend(DeliveryOmission(tenant, chunk_id, "rank_cut") for chunk_id in leg.diagnostics.rank_cut_ids)
    return FederatedDelivery(hit_tenants, tuple(omitted))


@dataclass(frozen=True)
class _EmbedderBinder:
    """Bind an embedding profile to an embedder: the current one when it matches, else a cached one."""

    current_profile: str
    current_embedder: Embedder
    cache: dict[str, Embedder]
    cache_lock: Lock
    env: Mapping[str, str]
    make_embedder_fn: Callable[..., Embedder] | None

    def __call__(self, profile: str, *, deadline: float | None = None) -> Embedder:
        if self.current_profile == profile:
            return self.current_embedder
        cached = self.cache.get(profile)
        if cached is not None:
            return cached
        with self.cache_lock:
            embedder = self.cache.get(profile)
            if embedder is None:
                _check_optional_budget(deadline)
                if self.make_embedder_fn is None:
                    embedder = make_profile_embedder(profile, env=dict(self.env))
                else:
                    embedder = self.make_embedder_fn(profile, dict(self.env))
                self.cache[profile] = embedder
        return embedder


def _bind_legs(
    plan: RetrievalPlan,
    registry: StoreRegistry,
    multimodal_enabled: bool,
    bind_embedder: _EmbedderBinder,
    optional_image_tenant: str | None,
) -> tuple[dict[str, Any], dict[str, Embedder], dict[str, _ResolvedIdentity]]:
    """Resolve every leg's identity, and bind a store and embedder to each leg bound up front."""

    stores: dict[str, Any] = {}
    embedders: dict[str, Embedder] = {}
    identities: dict[str, _ResolvedIdentity] = {}
    for leg in plan.selected_legs:
        identity = _identity_for(leg.tenant, leg.identity)
        if identity.embedding_profile.startswith("voyage-multimodal") and not multimodal_enabled:
            raise RetrievalPlanError("multimodal federation requires explicit feature enablement")
        identities[leg.tenant] = identity
        # A discovered specialist can fail to initialize. Bind it under the same deadline and
        # failure handling as its retrieval, including the provider's cold-cache width probe.
        if leg.tenant == optional_image_tenant:
            continue
        stores[leg.tenant] = registry._get_federation_store(
            leg.tenant,
            identity.embedding_profile,
        )
        embedders[leg.tenant] = bind_embedder(identity.embedding_profile)
    return stores, embedders, identities


@dataclass
class _FederatedRequest:
    """One search's arguments, and what its legs leave behind for the merge."""

    query: str
    source: str | None
    k: int
    calibration: object | None
    policy: object | None
    security_policy: object | None
    access_context: object | None
    env: Mapping[str, str] | None
    native: dict[str, bool]
    retrievals: dict[str, _Retrieval] = field(default_factory=dict)
    failures: dict[str, Exception] = field(default_factory=dict)
    optional_deadline: float | None = None


def _check_image_window(
    result: FederationResult,
    candidates: tuple[FederatedCandidate, ...],
    limit: int,
    primary_tenant: str,
    image_tenants: set[str],
) -> None:
    """Refuse an image search whose served window holds no hit from a leg that saw the image."""

    accepted = {leg.tenant_id for leg in result.diagnostics.legs if leg.accepted}
    if not (accepted & image_tenants):
        raise ImageQueryUnserved("no served image leg completed a trusted retrieval")
    if primary_tenant not in image_tenants and (
        limit <= result.diagnostics.primary_prefix_count
        or any(candidate.tenant_id in image_tenants for candidate in result.served[limit:])
    ) and not any(candidate.tenant_id in image_tenants for candidate in candidates):
        raise ImageQueryUnserved("the requested result window has no room for an image leg")


def _merged_result(
    result: FederationResult,
    primary_retrieval: _Retrieval,
    retrievals: Mapping[str, _Retrieval],
    candidates: tuple[FederatedCandidate, ...],
    limit: int,
    primary_tenant: str,
) -> TrustedResult:
    """The primary result carrying the served hits and the calibration coverage they need."""

    primary_result = primary_retrieval.result
    if not result.active:
        return replace(primary_result, hits=primary_result.hits[:limit])

    served_hits = [candidate.hit for candidate in candidates]
    secondary_tenants = {candidate.tenant_id for candidate in candidates} - {primary_tenant}
    coverage = merge_calibration_coverage(
        primary_result.calibration_coverage,
        *(retrievals[tenant].result.calibration_coverage for tenant in secondary_tenants),
    )
    return replace(
        primary_result,
        hits=served_hits,
        calibration_coverage=coverage,
        abstained=not served_hits,
        reason="" if served_hits else "no trustworthy federated memory",
        decision_state=decision_state_for(served_hits, gap_warning=primary_result.gap_warning),
    )


@dataclass(frozen=True, eq=False)
class _BoundFederation:
    """A route plan bound to its legs' stores and embedders, callable as a trusted retrieval."""

    plan: RetrievalPlan
    config: FederationConfig
    registry: StoreRegistry
    image: MultimodalQuery | None
    retrieve_trusted_fn: RetrieveTrusted
    bind_embedder: _EmbedderBinder
    optional_image_tenant: str | None
    identities: Mapping[str, _ResolvedIdentity]
    stores: Mapping[str, Any]
    embedders: Mapping[str, Embedder]
    image_tenants: set[str]
    primary_store: Any
    primary_embedder: Embedder
    holder: dict[str, object]

    def __call__(
        self,
        store: Any,
        embedder: Embedder,
        query: str,
        source: str | None = None,
        k: int = 5,
        calibration: object | None = None,
        policy: object | None = None,
        security_policy: object | None = None,
        access_context: object | None = None,
        env: Mapping[str, str] | None = None,
        **kwargs: object,
    ) -> _Retrieval:
        # Native Jira expansion goes to the control run and the primary leg only: the merge serves
        # the primary's native items, so a secondary leg's expansion would call Voyage for nothing.
        # The check of upcoming memories goes with it in shadow mode only: an active merge serves no
        # upcoming memory, and the check would spend the primary leg's latency budget.
        forwarded = ("native_jira",) if self.config.mode == "active" else ("native_jira", "upcoming")
        native = {name: True for name in forwarded if kwargs.get(name) is True}
        del store, embedder, kwargs
        request = _FederatedRequest(
            query, source, k, calibration, policy, security_policy, access_context, env, native
        )
        federation_legs = [self._federation_leg(leg, request) for leg in self.plan.selected_legs]
        # Federation can stop waiting, but it cannot interrupt a worker already in provider setup.
        request.optional_deadline = (
            perf_counter() + self.plan.latency_budget_ms / 1000.0
            if self.optional_image_tenant is not None else None
        )
        result = federate(
            query,
            federation_legs,
            self.config,
            latency_budget_ms=self.plan.latency_budget_ms,
        )
        return self._serve(result, request)

    def _run_control(self, request: _FederatedRequest) -> _Retrieval:
        return self.retrieve_trusted_fn(
            self.primary_store,
            self.primary_embedder,
            request.query,
            request.source,
            request.k,
            request.calibration,
            request.policy,
            request.security_policy,
            request.access_context,
            request.env,
            **request.native,
        )

    def _federation_leg(self, leg: RetrievalLeg, request: _FederatedRequest) -> FederationLeg:
        identity = self.identities[leg.tenant]
        return FederationLeg(
            tenant_id=leg.tenant,
            generation_id=identity.generation,
            embedding_profile=identity.embedding_profile,
            calibration_id=identity.calibration,
            calibration_status=identity.calibration_status,
            route=self.plan.route_id,
            retrieve=self._leg_retriever(leg.tenant, request),
            # The primary leg is also the control result, so it must cover the caller's k.
            candidate_k=(
                min(max(leg.limit, request.k), MAX_FEDERATION_CANDIDATE_K)
                if leg.tenant == self.plan.primary_tenant
                else leg.limit
            ),
        )

    def _leg_store_and_embedder(
        self, tenant: str, request: _FederatedRequest
    ) -> tuple[Any, Embedder]:
        """The leg's bound store and embedder; the optional image leg binds its own here."""

        if tenant != self.optional_image_tenant:
            return self.stores[tenant], self.embedders[tenant]
        _check_optional_budget(request.optional_deadline)
        profile = self.identities[tenant].embedding_profile
        leg_store = self.registry._get_federation_store(tenant, profile)
        bound = {tenant: self.bind_embedder(profile, deadline=request.optional_deadline)}
        leg_embedder = _asking_with(bound, frozenset({tenant}), self.image)[tenant]
        _check_optional_budget(request.optional_deadline)
        return leg_store, leg_embedder

    def _leg_retriever(
        self, tenant: str, request: _FederatedRequest
    ) -> Callable[[str, int], TrustedResult]:
        access_context = request.access_context

        def retrieve(query_text: str, candidate_k: int) -> TrustedResult:
            leg_context = (
                AccessContext(
                    principal=access_context.principal,
                    tenant=tenant,
                    purpose=access_context.purpose,
                    clearance=access_context.clearance,
                    egress_allowed=access_context.egress_allowed,
                )
                if isinstance(access_context, AccessContext)
                else access_context
            )
            try:
                leg_store, leg_embedder = self._leg_store_and_embedder(tenant, request)
                retrieval = self.retrieve_trusted_fn(
                    leg_store,
                    leg_embedder,
                    query_text,
                    request.source,
                    candidate_k,
                    request.calibration,
                    request.policy,
                    request.security_policy,
                    leg_context,
                    request.env,
                    **(request.native if tenant == self.plan.primary_tenant else {}),
                )
            except Exception as exc:  # BROAD-CATCH: fail-closed
                # federate() omits a failed leg; the primary's own error is re-raised below
                # so a trust refusal or overload keeps its type at the tool boundary.
                request.failures[tenant] = exc
                raise
            request.retrievals[tenant] = retrieval
            return retrieval.result

        return retrieve

    def _serve(self, result: FederationResult, request: _FederatedRequest) -> _Retrieval:
        primary_tenant = self.plan.primary_tenant
        k = request.k
        retrievals = request.retrievals
        primary_timed_out = any(
            leg.tenant_id == primary_tenant and leg.rejection_reason == "latency_budget_exceeded"
            for leg in result.diagnostics.legs
        )
        primary_retrieval = None if primary_timed_out else retrievals.get(primary_tenant)
        if primary_retrieval is None:
            primary_failure = None if primary_timed_out else request.failures.get(primary_tenant)
            if primary_failure is not None:
                raise primary_failure
            if not result.active:
                # Shadow only observes: a primary leg that overran the plan budget must not fail
                # a request that the control path would have served.
                self.holder["result"] = result
                return self._run_control(request)
            raise RuntimeError("primary federation leg did not produce a trusted retrieval")
        limit = min(max(k, 1), primary_retrieval.effective_k)
        candidates = result.served[:limit]
        if self.image is not None:
            _check_image_window(result, candidates, limit, primary_tenant, self.image_tenants)
        merged = _merged_result(
            result, primary_retrieval, retrievals, candidates, limit, primary_tenant
        )
        if result.active:
            result = replace(
                result,
                diagnostics=replace(
                    result.diagnostics,
                    primary_prefix_count=min(result.diagnostics.primary_prefix_count, len(candidates)),
                    rescue_count=sum(candidate.tenant_id != primary_tenant for candidate in candidates),
                ),
            )
        self.holder["result"] = replace(result, served=candidates)
        return replace(
            primary_retrieval,
            result=merged,
            federation_delivery=_federated_delivery(result, retrievals, primary_tenant, limit),
            related_seed_in_store=not (
                result.active and candidates and candidates[0].tenant_id != primary_tenant
            ),
        )


def prepare_federated_execution(
    plan: RetrievalPlan,
    *,
    config: FederationConfig,
    registry: StoreRegistry | None,
    current_store: Any,
    current_embedder: Embedder,
    env: Mapping[str, str],
    multimodal_enabled: bool = False,
    embedder_cache: dict[str, Embedder] | None = None,
    embedder_cache_lock: Lock | None = None,
    make_embedder_fn: Callable[..., Embedder] | None = None,
    retrieve_trusted_fn: RetrieveTrusted = _retrieve_trusted,
    image: MultimodalQuery | None = None,
) -> FederationExecution:
    """Bind a validated route plan to isolated stores and profile specific embedders.

    The compatibility route remains the existing single tenant path. Configured specialist routes
    require complete generation, profile, calibration, and trust identities before a request can
    execute. This prevents a plan from becoming an implicit cross tenant fallback when one leg is
    not independently servable. ``image``, when a search asks with one, goes to every leg whose
    embedder is multimodal, and is refused when no served leg has one.
    """

    empty: dict[str, object] = {}
    if config.mode == "off" or plan.route_id == DEFAULT_RETRIEVAL_ROUTE_ID:
        only = frozenset({plan.primary_tenant})
        current = _asking_with({plan.primary_tenant: current_embedder}, only, image)[plan.primary_tenant]
        return FederationExecution(current_store, current, None, empty)
    if registry is None:
        raise RetrievalPlanError("configured federation requires an authenticated store registry")
    if len(plan.selected_legs) > config.max_legs:
        raise RetrievalPlanError(
            f"retrieval plan fanout {len(plan.selected_legs)} exceeds federation max "
            f"{config.max_legs}"
        )

    bind_embedder = _EmbedderBinder(
        current_profile=embedding_profile_id(current_embedder),
        current_embedder=current_embedder,
        cache=embedder_cache if embedder_cache is not None else {},
        cache_lock=embedder_cache_lock or Lock(),
        env=env,
        make_embedder_fn=make_embedder_fn,
    )
    optional_image_tenant = (
        plan.rescue_tenant if plan.selection_reason.endswith(f"+{IMAGE_TENANT_SELECTION_REASON}") else None
    )
    stores, embedders, identities = _bind_legs(
        plan, registry, multimodal_enabled, bind_embedder, optional_image_tenant
    )

    primary_tenant = plan.primary_tenant
    served = frozenset(plan.selected_tenants) if config.mode == "active" and config.rescue_slots else frozenset({primary_tenant})
    embedders = _asking_with(embedders, served, image, deferred_image_tenant=optional_image_tenant)
    image_tenants = {
        tenant for tenant in served if isinstance(embedders.get(tenant), ImageQueryEmbedder)
        or (image is not None and tenant == optional_image_tenant)
    }
    primary_store = stores[primary_tenant]
    primary_embedder = embedders[primary_tenant]
    if len(plan.selected_legs) == 1:
        return FederationExecution(primary_store, primary_embedder, None, empty)

    holder: dict[str, object] = {}
    retrieve_trusted = _BoundFederation(
        plan=plan,
        config=config,
        registry=registry,
        image=image,
        retrieve_trusted_fn=retrieve_trusted_fn,
        bind_embedder=bind_embedder,
        optional_image_tenant=optional_image_tenant,
        identities=identities,
        stores=stores,
        embedders=embedders,
        image_tenants=image_tenants,
        primary_store=primary_store,
        primary_embedder=primary_embedder,
        holder=holder,
    )
    return FederationExecution(
        primary_store,
        primary_embedder,
        retrieve_trusted,
        holder,
        served if config.mode == "active" else frozenset(),
    )


def federation_diagnostics(execution: FederationExecution) -> dict[str, object] | None:
    """Return JSON safe bounded federation diagnostics after execution."""
    value = execution.diagnostics.get("result")
    if not isinstance(value, FederationResult):
        return None
    return {
        "active": value.active,
        "mode": value.diagnostics.mode,
        "fanout_count": value.diagnostics.fanout_count,
        "executed_leg_count": value.diagnostics.executed_leg_count,
        "candidate_count": value.diagnostics.candidate_count,
        "fused_candidate_count": value.diagnostics.fused_candidate_count,
        "primary_prefix_count": value.diagnostics.primary_prefix_count,
        "rescue_count": value.diagnostics.rescue_count,
        "rejected_leg_count": value.diagnostics.rejected_leg_count,
        "rejected_candidate_count": value.diagnostics.rejected_candidate_count,
        "latency_ms": value.diagnostics.latency_ms,
        "max_concurrency": value.diagnostics.max_concurrency,
        "legs": [
            {
                "tenant": leg.tenant_id,
                "route": leg.route,
                "embedding_profile": leg.embedding_profile,
                "generation": leg.generation_id,
                "candidate_count": leg.candidate_count,
                "trusted_candidate_count": leg.trusted_candidate_count,
                "rejected_candidate_count": leg.rejected_candidate_count,
                "latency_ms": leg.latency_ms,
                "accepted": leg.accepted,
                "rejection_reason": leg.rejection_reason,
            }
            for leg in value.diagnostics.legs
        ],
        # A served hit carries no tenant of its own, and an active merge serves it inside the
        # primary result, so its lineage is reported here, keyed by chunk id.
        "served": [
            {
                "chunk_id": candidate.hit.chunk.id,
                "tenant": candidate.tenant_id,
                "generation": candidate.generation_id,
                "embedding_profile": candidate.embedding_profile,
                "calibration": candidate.calibration_id,
                "leg_rank": candidate.leg_rank,
            }
            for candidate in value.served
        ]
        if value.active
        else [],
    }


__all__ = ["FederationExecution", "federation_diagnostics", "prepare_federated_execution"]
