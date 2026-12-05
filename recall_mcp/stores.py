"""One `PgVectorStore` per tenant, over ONE connection pool per process.

Why a registry rather than a tenant argument
--------------------------------------------
A store is bound to one tenant for its lifetime, so the registry hands each request a store that
cannot name another tenant. What changed is what backs that store: every one of them now borrows
from a single process-wide `recall.pool.SharedPool` instead of owning a pool of its own.

How the tenant is enforced, and where that logic lives
------------------------------------------------------
It is NOT connection session state any more. The tenant is applied per TRANSACTION with
`SET LOCAL`, and PostgreSQL discards it at COMMIT or ROLLBACK. `recall.pool` documents the full
argument for why that is safe to share; the short version is that the database, not application
code, is what unsets it, so no exception, cancellation or timeout can leave a connection carrying
the previous caller's tenant.

The consequence for anyone editing this file: a bare `pool.connection()` carries NO tenant. Under
RLS that reads as "match nothing" rather than as an error, which is a silent empty result. Every
database operation must go through `SharedPool.tenant_transaction` (which `PgVectorStore` does for
you in shared-pool mode).

Bounded by configuration, and now by a constant
-----------------------------------------------
`allowed_tenants` comes from the token registry, so a tenant exists only if an operator
provisioned a token for it; there is no request-driven growth. The connection ceiling used to be
`len(tenants) * generations * pool_size`, which grew every time a tenant was provisioned. It is
now just the shared pool's `max_size` — a constant, independent of how many tenants exist, which
is what makes a thousand of them a configuration question rather than a capacity one.
"""

from __future__ import annotations

import threading
import time

from recall.control_plane import (
    SERVABLE_ACTIVE_STATES,
    SERVABLE_STATES,
    ControlPlane,
    TenantRoute,
)
from recall.multimodal import MULTIMODAL_DIMENSION, MULTIMODAL_EMBEDDING_PROFILE, MULTIMODAL_TENANT
from recall.pool import DEFAULT_MIN_POOL_SIZE, SharedPool
from recall.observability import get_logger
from recall.retrieval_plan import (
    DEFAULT_RETRIEVAL_ROUTE_ID,
    RetrievalPlan,
    TenantIdentity,
)
from recall.store import DEFAULT_TABLE, PgVectorStore

_log = get_logger("mcp.stores")

DEFAULT_MAX_TENANTS = 1000


class StoreRegistry:
    """Lazily opens and caches one store per allowed tenant. Thread-safe.

    Tool bodies run in worker threads (`anyio.to_thread` in `server.py`), so `get` is called
    concurrently. The lock is held across store construction — which opens connections and can
    block — deliberately: without it, two threads racing on a cold tenant both build a store and
    one is silently dropped, leaking its entire pool for the life of the process.
    """

    def __init__(
        self,
        *,
        dsn: str,
        dim: int,
        allowed_tenants: frozenset[str],
        pool_size: int,
        connection_budget: int | None = None,
        max_tenants: int = DEFAULT_MAX_TENANTS,
        statement_timeout_ms: int,
        table: str | None = None,
        generation_mode: bool = False,
        control_plane: ControlPlane | None = None,
        embedding_profile: str | None = None,
        route_poll_seconds: float = 5.0,
        multimodal_enabled: bool = False,
    ) -> None:
        self._dsn = dsn
        self._table = table
        self._dim = dim
        self._allowed = frozenset(allowed_tenants)
        if max_tenants < 1:
            raise ValueError("max_tenants must be >= 1")
        if len(self._allowed) > max_tenants:
            raise ValueError(
                f"configured tenant count {len(self._allowed)} exceeds max_tenants={max_tenants}"
            )
        if connection_budget is not None and connection_budget < 1:
            raise ValueError("connection_budget must be >= 1")
        if connection_budget is not None and pool_size > connection_budget:
            raise ValueError(
                f"pool_size={pool_size} exceeds connection_budget={connection_budget}"
            )
        self._connection_budget = connection_budget or pool_size
        self._statement_timeout_ms = statement_timeout_ms
        self._generation_mode = generation_mode
        self._control_plane = control_plane
        self._embedding_profile = embedding_profile
        self._multimodal_enabled = multimodal_enabled
        self._route_poll_seconds = route_poll_seconds
        self._stores: dict[tuple[str, str], PgVectorStore] = {}
        self._routes: dict[str, tuple[float, TenantRoute | None]] = {}
        #: Certified plan-time calibration per (tenant, generation): (resolved_at, status, id).
        self._plan_calibrations: dict[tuple[str, str], tuple[float, str, str]] = {}
        self._lock = threading.Lock()
        self._closed = False
        #: ONE pool for the process, shared by every tenant and every generation. The old
        #: design opened one per (tenant, generation) and computed its own ceiling as
        #: `len(allowed) * generations * pool_size`, which at the 1,000-tenant target is a
        #: denial of service against your own database rather than a pool.
        self._shared = SharedPool(
            dsn,
            min_size=min(DEFAULT_MIN_POOL_SIZE, pool_size),
            max_size=pool_size,
            statement_timeout_ms=statement_timeout_ms,
        )
        self._listener_stop = threading.Event()
        self._listener: threading.Thread | None = None
        if control_plane is not None:
            self._listener = threading.Thread(
                target=control_plane.watch_routes,
                args=(self.invalidate_route, self._listener_stop),
                daemon=True,
                name="recall-route-listener",
            )
            self._listener.start()

    @property
    def allowed_tenants(self) -> frozenset[str]:
        return self._allowed

    @property
    def control_plane(self) -> ControlPlane | None:
        return self._control_plane

    @property
    def open_tenants(self) -> frozenset[str]:
        with self._lock:
            return frozenset(tenant for tenant, _generation in self._stores)

    def max_connections(self) -> int:
        """Worst-case connection count for this process.

        Now a CONSTANT, not a product. It used to be
        `len(allowed_tenants) * generations * pool_size`, which grew with provisioning and had to
        be checked against the server's `max_connections` at startup. One shared pool makes the
        ceiling independent of how many tenants exist, which is what allows the 1,000-tenant
        target to be a configuration question rather than a capacity one.
        """
        return self._shared.max_size

    @property
    def connection_budget(self) -> int:
        """Configured database connection ceiling for this registry."""
        return self._connection_budget

    def invalidate_route(self, tenant: str) -> None:
        """Drop routing metadata, globally for an empty payload. Acquired stores remain valid."""
        with self._lock:
            if not tenant:
                self._routes.clear()
                self._plan_calibrations.clear()
                return
            self._routes.pop(tenant, None)
            for key in [key for key in self._plan_calibrations if key[0] == tenant]:
                del self._plan_calibrations[key]

    def _route(self, tenant: str) -> TenantRoute | None:
        if self._control_plane is None:
            return None
        now = time.monotonic()
        cached = self._routes.get(tenant)
        if cached is not None and now - cached[0] < self._route_poll_seconds:
            return cached[1]
        route = self._control_plane.route(tenant)
        if route is None:
            raise RuntimeError(f"tenant {tenant!r} has no configured index generation route")
        current = {route.active.generation_id}
        if route.shadow is not None:
            current.add(route.shadow.generation_id)
        # Drop registry references only; in-flight requests may still hold these stores.
        for key in list(self._stores):
            if key[0] == tenant and key[1] not in current:
                del self._stores[key]
        self._routes[tenant] = (now, route)
        return route

    def _get_generation(
        self,
        tenant: str,
        *,
        shadow: bool = False,
        expected_profile: str | None = None,
    ) -> PgVectorStore | None:
        route = self._route(tenant)
        generation = route.shadow if shadow and route is not None else route.active if route else None
        if shadow and generation is None:
            return None
        expected_profile = expected_profile or self._embedding_profile
        expected_dim = (
            MULTIMODAL_DIMENSION
            if generation is not None and expected_profile == MULTIMODAL_EMBEDDING_PROFILE
            else self._dim
        )
        if generation is None and self._generation_mode:
            from recall.generation_store import GenerationStore

            key = (tenant, "v1")
            store = self._stores.get(key)
            if store is None:
                _log.info("opening immutable generation store for tenant %r", tenant)
                store = GenerationStore(
                    self._dsn,
                    dim=expected_dim,
                    tenant=tenant,
                    migration_target=self._table or DEFAULT_TABLE,
                    shared_pool=self._shared,
                    statement_timeout_ms=self._statement_timeout_ms,
                )
                try:
                    store.check_schema()
                except Exception:  # BROAD-CATCH: fail-closed
                    store.close()
                    raise
                self._stores[key] = store
            return store
        servable = SERVABLE_STATES if shadow else SERVABLE_ACTIVE_STATES
        if generation is not None and generation.state not in servable:
            # `docs/ENTERPRISE_RETRIEVAL.md`: "Never allow a request field to name a retired
            # table." A request cannot name one directly, because the table comes from the
            # registry. But a route left pointing at a generation that was retired afterwards
            # reaches the same place by a different road, and `retire_generation` cannot see
            # every tenant's route to stop it (routes carry FORCE row level security, per
            # tenant). So the refusal lives here, where the state is read anyway, and binds per
            # request rather than per operator action.
            raise RuntimeError(
                f"generation {generation.generation_id!r} is {generation.state!r} and cannot "
                f"serve tenant {tenant!r}"
            )
        table = generation.physical_table if generation is not None else self._table or DEFAULT_TABLE
        generation_id = generation.generation_id if generation is not None else "legacy"
        dimension = generation.dimension if generation is not None else expected_dim
        if dimension != expected_dim:
            raise RuntimeError(
                f"generation {generation_id!r} dimension {dimension} does not match runtime {expected_dim}"
            )
        if (generation is not None and expected_profile is not None
                and not shadow and generation.embedding_profile != expected_profile):
            raise RuntimeError(
                f"generation {generation_id!r} profile {generation.embedding_profile!r} does not "
                f"match runtime {expected_profile!r}"
            )
        key = (tenant, generation_id)
        store = self._stores.get(key)
        if store is None:
            _log.info("opening store for tenant %r generation %r", tenant, generation_id)
            store = PgVectorStore(
                self._dsn,
                dim=dimension,
                table=table,
                tenant=tenant,
                shared_pool=self._shared,
                statement_timeout_ms=self._statement_timeout_ms,
                generation_id=generation_id,
            )
            try:
                if self._control_plane is None:
                    # Read-only, as at single-store startup: serving never runs DDL. A pending
                    # migration surfaces here as SchemaTooOld, naming `recall schema apply`.
                    # `ensure_schema` used to run here, with the serving DSN, on a tenant's first
                    # request: under a least-privilege role that failed the request with a
                    # permission error, and under a privileged one it migrated the live database
                    # mid-request, past the `--with-migrations` discipline.
                    store.check_schema()
                else:
                    # Enterprise tables are created by the dedicated migration role.
                    # The runtime role has DML privileges only, so opening a routed store
                    # must validate catalogs without attempting CREATE TABLE or ALTER TABLE.
                    facts = store.readiness_facts()
                    if facts["dimension"] != dimension:
                        raise RuntimeError(
                            f"generation {generation_id!r} physical vector dimension does not "
                            "match its control plane metadata"
                        )
                    if not facts["rls_enabled"] or not store.check_rls_effective():
                        raise RuntimeError(
                            f"generation {generation_id!r} has ineffective row level security"
                        )
                    if not facts["indexes_valid"]:
                        raise RuntimeError(
                            f"generation {generation_id!r} has missing or invalid indexes"
                        )
            except Exception:  # BROAD-CATCH: fail-closed
                store.close()
                raise
            self._stores[key] = store
        return store

    def get(self, tenant: str) -> PgVectorStore:
        """Return the store for `tenant`, opening it on first use.

        Raises PermissionError for a tenant outside `allowed_tenants`. That should be impossible
        — the tenant comes from a verified token — so reaching it means an authorisation bug
        upstream, and it fails closed rather than opening a fresh namespace on demand.
        """
        if tenant not in self._allowed:
            raise PermissionError(f"tenant {tenant!r} is not provisioned on this server")
        with self._lock:
            if self._closed:
                raise RuntimeError("StoreRegistry is closed")
            store = self._get_generation(tenant)
            assert store is not None
            return store

    def _get_federation_store(self, tenant: str, expected_profile: str) -> PgVectorStore:
        """Resolve a federation leg without exposing route selection to request callers.

        The public ``get`` surface intentionally accepts only the authenticated tenant.  A
        federated leg may use a different embedder profile, but that profile is supplied by the
        already validated control-plane route and is checked against its generation here.
        """
        if tenant not in self._allowed:
            raise PermissionError(f"tenant {tenant!r} is not provisioned on this server")
        with self._lock:
            if self._closed:
                raise RuntimeError("StoreRegistry is closed")
            store = self._get_generation(tenant, expected_profile=expected_profile)
            assert store is not None
            return store

    def get_shadow(self, tenant: str) -> PgVectorStore | None:
        if tenant not in self._allowed:
            raise PermissionError(f"tenant {tenant!r} is not provisioned on this server")
        with self._lock:
            if self._closed:
                raise RuntimeError("StoreRegistry is closed")
            return self._get_generation(tenant, shadow=True)

    def _plan_calibration(self, tenant: str, generation_id: str) -> tuple[str, str | None]:
        """Resolve a routed leg's calibration for plan validation, caching certified verdicts.

        `CalibrationRepository.resolve` opens a fresh connection, and plan validation runs on
        every configured-route request, so a certified verdict is reused for the same TTL that
        `GenerationStore.resolve_calibration` applies on the search path. The generation in the
        key retires the entry on promotion; `invalidate_route` drops it with the route.
        """
        from recall.calibration_v2 import CalibrationRepository
        from recall.generation_store import CALIBRATION_RESOLUTION_TTL_S

        key = (tenant, generation_id)
        now = time.monotonic()
        with self._lock:
            cached = self._plan_calibrations.get(key)
        if cached is not None and now - cached[0] < CALIBRATION_RESOLUTION_TTL_S:
            return cached[1], cached[2]
        resolution = CalibrationRepository(
            self._dsn, tenant, actor="retrieval-plan"
        ).resolve(generation_id)
        status_value = resolution.status.value
        calibration = getattr(resolution.artifact, "calibration_id", None)
        if status_value == "certified" and calibration:
            with self._lock:
                self._plan_calibrations[key] = (now, status_value, str(calibration))
        return status_value, None if calibration is None else str(calibration)

    def validate_retrieval_plan(self, plan: RetrievalPlan) -> RetrievalPlan:
        """Validate planned legs against the process tenant and serving boundaries.

        This is deliberately a planning check, not federation.  It opens no rescue query and
        returns the same plan with the identities that the registry can resolve.  The selected
        tenants must be provisioned here, active generations are checked through the existing
        route path, and generation stores must expose a certified calibration for configured
        routes.  Legacy callers receive the compatibility plan unchanged.
        """
        outside = plan.allowed_tenants - self._allowed
        if outside:
            raise PermissionError(
                "retrieval plan names tenant(s) outside the server allowlist: "
                + ", ".join(sorted(outside))
            )
        selected_outside = set(plan.selected_tenants) - self._allowed
        if selected_outside:
            raise PermissionError(
                "selected retrieval leg is outside the server allowlist: "
                + ", ".join(sorted(selected_outside))
            )
        if plan.route_id == DEFAULT_RETRIEVAL_ROUTE_ID:
            return plan

        identities: dict[str, TenantIdentity] = {}
        for leg in plan.selected_legs:
            route = self._route(leg.tenant)
            if route is not None:
                generation = route.active
                if generation.state not in SERVABLE_ACTIVE_STATES:
                    raise RuntimeError(
                        f"retrieval plan selected generation {generation.generation_id!r} in "
                        f"state {generation.state!r} for tenant {leg.tenant!r}"
                    )
                status_value, calibration = self._plan_calibration(
                    leg.tenant, generation.generation_id
                )
                if status_value != "certified" or not calibration:
                    raise RuntimeError(
                        f"retrieval plan tenant {leg.tenant!r} has no certified calibration "
                        f"for generation {generation.generation_id!r}"
                    )
                identities[leg.tenant] = TenantIdentity(
                    tenant=leg.tenant,
                    generation=generation.generation_id,
                    embedding_profile=generation.embedding_profile,
                    calibration=str(calibration),
                    calibration_status=status_value,
                    trust_state="trusted",
                    provenance_identity=f"{leg.tenant}:{generation.generation_id}",
                )
                continue

            store = (
                self._get_federation_store(leg.tenant, MULTIMODAL_EMBEDDING_PROFILE)
                if self._multimodal_enabled and leg.tenant == MULTIMODAL_TENANT
                else self.get(leg.tenant)
            )
            binding_reader = getattr(store, "generation_binding", None)
            binding = binding_reader() if callable(binding_reader) else {}
            if not isinstance(binding, dict):
                binding = {}
            calibration_reader = getattr(store, "resolve_calibration", None)
            legacy_resolution = calibration_reader() if callable(calibration_reader) else None
            legacy_status_value = getattr(
                getattr(legacy_resolution, "status", None), "value", None
            )
            legacy_calibration = getattr(
                getattr(legacy_resolution, "artifact", None), "calibration_id", None
            )
            if callable(calibration_reader) and legacy_status_value != "certified":
                raise RuntimeError(
                    f"retrieval plan tenant {leg.tenant!r} has no certified calibration"
                )
            generation_id = binding.get("generation_id") or getattr(store, "generation_id", "legacy")
            profile = binding.get("embedder_profile_id") or binding.get("embedding_profile")
            identities[leg.tenant] = TenantIdentity(
                tenant=leg.tenant,
                generation=str(generation_id) if generation_id else "legacy",
                embedding_profile=str(profile) if profile else self._embedding_profile,
                calibration=str(legacy_calibration) if legacy_calibration else None,
                calibration_status=legacy_status_value or "deferred_to_trust",
                trust_state=(
                    "trusted" if legacy_status_value == "certified" else "deferred_to_trust"
                ),
                provenance_identity=f"{leg.tenant}:{generation_id or 'legacy'}",
            )
        return plan.with_identities(identities)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            stores = list(self._stores.items())
            self._stores.clear()
        try:
            self._listener_stop.set()
            if self._listener is not None:
                self._listener.join(timeout=6.0)
                if self._listener.is_alive():
                    # Not silent: a listener that outlives its 6s grace keeps running with
                    # its own connection against a registry that believes itself shut down.
                    _log.warning("route listener did not stop within 6s; abandoning it")
            for (tenant, generation), store in stores:
                try:
                    store.close()
                except Exception:  # pragma: no cover - best effort on shutdown  # BROAD-CATCH: cleanup-only
                    _log.warning(
                        "error closing store for tenant %r generation %r",
                        tenant, generation, exc_info=True,
                    )
        finally:
            # Those stores are views over the shared pool and own no connections, so their
            # `close()` is a no-op on the sockets. The registry owns the pool, so shutdown is
            # this line — in a `finally`, because omitting it (or skipping it via a raise
            # above) leaks the pool's background maintenance thread for the process's life.
            self._shared.close()
