from __future__ import annotations

import uuid
from datetime import UTC, datetime

import psycopg
import pytest

from recall.control_plane import ControlPlane, IndexGeneration, TenantRoute
from recall.schema import apply_migrations
from recall.store import PgVectorStore
from recall.types import Chunk
from recall_mcp import stores as stores_module
from recall_mcp.stores import StoreRegistry
from tests.conftest import TEST_DSN, requires_db
from tests.test_enterprise_integration import DIM as ENTERPRISE_DIM
from tests.test_enterprise_integration import enterprise as enterprise
from tests.test_enterprise_integration import suffix as suffix
from tests.server_modules import setattr_on_server


@requires_db
def test_control_plane_migration_route_outbox_and_cutover() -> None:
    suffix = uuid.uuid4().hex[:12]
    active = f"g_active_{suffix}"
    shadow = f"g_shadow_{suffix}"
    tenant = f"tenant-{suffix}"
    operation = f"operation-{suffix}"
    control = ControlPlane(TEST_DSN)
    control.apply_migrations()
    control.apply_migrations()  # checksum verified idempotency
    try:
        # Real physical tables holding the SAME corpus. Before the parity gate was wired,
        # this test cut over between two table names that did not exist, which is what made
        # the old `state == 'ready'` check look sufficient.
        active_table, shadow_table = f"chunks_active_{suffix}", f"chunks_shadow_{suffix}"
        for table in (active_table, shadow_table):
            apply_migrations(TEST_DSN, table=table, dim=8)
            with PgVectorStore(TEST_DSN, dim=8, table=table, tenant=tenant) as store:
                store.upsert(
                    [Chunk(id="c1", source="s3://x/one.md", text="body",
                           metadata={"content_hash": "h1"})],
                    [[1.0, 0, 0, 0, 0, 0, 0, 0]],
                )
        control.register_generation(active, active_table, "profile-a", 8)
        control.register_generation(shadow, shadow_table, "profile-b", 8)
        control.set_generation_state(active, "ready", chunk_count=10, source_count=2)
        control.set_route(tenant, active, shadow)
        route = control.route(tenant)
        assert route is not None
        assert route.active.generation_id == active
        assert route.shadow is not None and route.shadow.generation_id == shadow

        sequence = control.append_event(
            tenant, operation, "index", {"sources": ["secret.md"]}, active_count=1
        )
        assert [event.sequence_id for event in control.pending_events(tenant)] == [sequence]
        control.complete_event(tenant, operation, 1)
        assert control.pending_events(tenant) == []
        with psycopg.connect(TEST_DSN) as conn:
            # The tenant GUC again, for the same reason as the teardown below.
            # `recall_migration_events` is FORCE row level security keyed on
            # `current_setting('recall.tenant_id', true)`, so without it this SELECT returns NO
            # ROW at all and `payload is None` is read as "the payload was cleared" when it is
            # really "the policy hid the record". On a superuser DSN the two are
            # indistinguishable, which is why it survived: the assertion passed for the wrong
            # reason there and failed outright under an unprivileged role.
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
            payload = conn.execute(
                "SELECT payload FROM recall_migration_events "
                "WHERE tenant_id = %s AND operation_id = %s", (tenant, operation)
            ).fetchone()
        assert payload is not None, "the completed event row is not visible to this connection"
        assert payload[0] is None, "the completed event still carries its replay payload"

        control.set_generation_state(shadow, "ready", chunk_count=10, source_count=2)
        control.cutover(tenant)
        promoted = control.route(tenant)
        assert promoted is not None and promoted.active.generation_id == shadow
        assert promoted.shadow is not None and promoted.shadow.generation_id == active
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            # The tenant GUC is required, and its absence here was invisible for as long as this
            # test only ever ran as a superuser. `recall_tenant_routes` and
            # `recall_migration_events` carry FORCE ROW LEVEL SECURITY keyed on
            # `current_setting('recall.tenant_id', true)`; with it unset the policy matches
            # nothing, so both DELETEs removed zero rows and reported success, and the surviving
            # route then failed the generation DELETE on a foreign key. Under an unprivileged
            # role this teardown raised ForeignKeyViolation on the first run.
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
            conn.execute("DELETE FROM recall_migration_events WHERE tenant_id = %s", (tenant,))
            conn.execute("DELETE FROM recall_tenant_routes WHERE tenant_id = %s", (tenant,))
            conn.execute(
                "DELETE FROM recall_index_generations WHERE generation_id = ANY(%s)",
                ([active, shadow],),
            )
            for table in (f"chunks_active_{suffix}", f"chunks_shadow_{suffix}"):
                conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
                conn.execute(
                    "DELETE FROM recall_schema_migrations WHERE target_table = %s", (table,)
                )


def test_set_route_establishes_tenant_before_forced_rls_write() -> None:
    class _Transaction:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    class _Cursor:
        def __init__(self, rows=()):
            self._rows = rows

        def fetchone(self):
            return next(iter(self._rows), None)

        def fetchall(self):
            return self._rows

    class _Connection:
        def __init__(self):
            self.sql: list[str] = []
            self.transaction = _Transaction

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, sql, _params=None):
            self.sql.append(sql)
            if sql.startswith("SELECT generation_id, state"):
                return _Cursor((("active", "ready"),))
            return _Cursor()

    connection = _Connection()
    control = ControlPlane("postgresql:///unused")
    control._connect = lambda: connection  # type: ignore[method-assign]

    control.set_route("acme", "active")

    assert connection.sql[0].startswith("SELECT set_config('recall.tenant_id'")
    assert any(sql.startswith("INSERT INTO recall_tenant_routes") for sql in connection.sql)


def test_enterprise_registry_opens_with_read_only_catalog_validation(monkeypatch) -> None:
    generation = IndexGeneration(
        "active", "chunks_active", "profile-a", 8, "ready", 0, 0,
        datetime.now(UTC), datetime.now(UTC),
    )
    route = TenantRoute("acme", generation, None, datetime.now(UTC))

    class _Control:
        def route(self, _tenant):
            return route

        def watch_routes(self, _callback, _stop):
            return None

    class _Store:
        ensure_called = False

        def __init__(self, *_args, **_kwargs):
            pass

        def ensure_schema(self):
            self.ensure_called = True

        def readiness_facts(self):
            return {"dimension": 8, "rls_enabled": True, "indexes_valid": True}

        def check_rls_effective(self):
            return True

        def close(self):
            return None

    monkeypatch.setattr(stores_module, "PgVectorStore", _Store)
    registry = StoreRegistry(
        dsn="postgresql:///unused", dim=8, allowed_tenants=frozenset({"acme"}),
        pool_size=1, statement_timeout_ms=1000, control_plane=_Control(),
        embedding_profile="profile-a",
    )
    try:
        store = registry.get("acme")
        assert store.ensure_called is False
    finally:
        registry.close()


@pytest.mark.parametrize("blank", ["", "  ", "\t"], ids=["empty", "spaces", "tab"])
def test_set_tenant_refuses_a_blank_tenant_before_setting_the_guc(blank) -> None:
    """A blank tenant GUC matches no row under RLS, so control plane reads come back empty.

    red_proofs.toml#control-plane-set-tenant-accepts-whitespace
    """
    executed: list[str] = []

    class _Connection:
        def execute(self, sql, _params=None):
            executed.append(sql)

    raised: Exception | None = None
    try:
        ControlPlane._set_tenant(_Connection(), blank)  # type: ignore[arg-type]  # a recording double, not a psycopg connection
    except ValueError as exc:
        raised = exc
    assert executed == []
    assert type(raised) is ValueError


@requires_db
def test_cutover_refuses_a_shadow_that_does_not_match_the_active_generation() -> None:
    """`state = 'ready'` is an operator assertion, so something must check the tables.

    `mark-ready` stores its `--chunks`/`--sources` argparse ints verbatim and compares them to
    nothing, so an EMPTY generation could be marked ready and cut over, pointing every read
    for the tenant at an empty index. `validate_generation_parity` existed for exactly this
    and had no caller anywhere in the package.
    """
    suffix = uuid.uuid4().hex[:12]
    active, shadow = f"g_active_{suffix}", f"g_shadow_{suffix}"
    active_table, shadow_table = f"chunks_a_{suffix}", f"chunks_s_{suffix}"
    tenant = f"tenant-{suffix}"
    control = ControlPlane(TEST_DSN)
    control.apply_migrations()
    try:
        for table in (active_table, shadow_table):
            apply_migrations(TEST_DSN, table=table, dim=8)
        # Active and shadow each hold ONE DIFFERENT source, so parity is the first gate
        # that can fire. (Emptiness has its own test; were the shadow empty here,
        # _require_non_empty_shadow would raise first and this test would prove nothing.)
        with PgVectorStore(TEST_DSN, dim=8, table=active_table, tenant=tenant) as store:
            store.upsert(
                [Chunk(id="c1", source="s3://x/one.md", text="body",
                       metadata={"content_hash": "h1"})],
                [[1.0, 0, 0, 0, 0, 0, 0, 0]],
            )
        control.register_generation(active, active_table, "profile-a", 8)
        control.register_generation(shadow, shadow_table, "profile-a", 8)
        control.set_generation_state(active, "ready", chunk_count=1, source_count=1)
        # Fabricated counts, exactly as the CLI would accept them.
        control.set_generation_state(shadow, "ready", chunk_count=1_000_000, source_count=120_000)
        control.set_route(tenant, active, shadow)

        # Give the shadow a DIVERGENT row before the first attempt. Without it the shadow is
        # empty, `_require_non_empty_shadow` raises first, and a bare match="cutover refused"
        # is satisfied by the emptiness message while the parity gate goes untested — proven
        # by mutation: `_require_parity` could be reduced to `return` with the suite green.
        with PgVectorStore(TEST_DSN, dim=8, table=shadow_table, tenant=tenant) as store:
            store.upsert(
                [Chunk(id="c2", source="s3://x/two.md", text="different",
                       metadata={"content_hash": "h2"})],
                [[0, 1.0, 0, 0, 0, 0, 0, 0]],
            )
        # Matched on the PARITY wording specifically, not the generic prefix.
        with pytest.raises(RuntimeError, match="shadow generation contains extra sources"):
            control.cutover(tenant)
        # The route is untouched: the tenant still serves the generation that has the data.
        route = control.route(tenant)
        assert route is not None and route.active.generation_id == active

        # The escape hatch covers a corpus that legitimately CHANGED, and this one has.
        control.cutover(tenant, allow_divergent_corpus=True)
        promoted = control.route(tenant)
        assert promoted is not None and promoted.active.generation_id == shadow
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            # The tenant GUC, for the same reason as the first teardown in this file:
            # `recall_tenant_routes` is FORCE RLS, so without it this DELETE removes zero rows,
            # reports success, and the generation DELETE below fails on the foreign key. Only
            # visible under an unprivileged role.
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
            conn.execute("DELETE FROM recall_tenant_routes WHERE tenant_id = %s", (tenant,))
            conn.execute(
                "DELETE FROM recall_index_generations WHERE generation_id = ANY(%s)",
                ([active, shadow],),
            )
            for table in (active_table, shadow_table):
                conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
                conn.execute(
                    "DELETE FROM recall_schema_migrations WHERE target_table = %s", (table,)
                )


@requires_db
def test_cutover_refuses_an_empty_shadow_even_when_the_active_is_also_empty() -> None:
    """Set-difference parity passes vacuously on two empty generations: 0 == 0.

    That is the exact case the gate exists to stop, so it cannot be the case it waves through.
    The declared `mark-ready` counts are never consulted by parity, so without this an empty
    shadow with a fabricated chunk_count of 999999 was promoted whenever the active happened to
    be empty too, and the gate reported success having verified nothing.
    """
    suffix = uuid.uuid4().hex[:12]
    active, shadow = f"g_active_{suffix}", f"g_shadow_{suffix}"
    active_table, shadow_table = f"chunks_ea_{suffix}", f"chunks_es_{suffix}"
    tenant = f"tenant-{suffix}"
    control = ControlPlane(TEST_DSN)
    control.apply_migrations()
    try:
        for table in (active_table, shadow_table):
            apply_migrations(TEST_DSN, table=table, dim=8)  # both remain EMPTY
        control.register_generation(active, active_table, "profile-a", 8)
        control.register_generation(shadow, shadow_table, "profile-a", 8)
        control.set_generation_state(active, "ready", chunk_count=0, source_count=0)
        control.set_generation_state(shadow, "ready", chunk_count=999_999, source_count=999_999)
        control.set_route(tenant, active, shadow)

        with pytest.raises(RuntimeError, match="holds no rows"):
            control.cutover(tenant)
        route = control.route(tenant)
        assert route is not None and route.active.generation_id == active
        # The divergence escape hatch must NOT override emptiness: it is documented for a
        # corpus that changed, and an empty index is never a corpus worth serving.
        with pytest.raises(RuntimeError, match="holds no rows"):
            control.cutover(tenant, allow_divergent_corpus=True)
        still = control.route(tenant)
        assert still is not None and still.active.generation_id == active
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            # The tenant GUC, for the same reason as the first teardown in this file:
            # `recall_tenant_routes` is FORCE RLS, so without it this DELETE removes zero rows,
            # reports success, and the generation DELETE below fails on the foreign key. Only
            # visible under an unprivileged role.
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
            conn.execute("DELETE FROM recall_tenant_routes WHERE tenant_id = %s", (tenant,))
            conn.execute(
                "DELETE FROM recall_index_generations WHERE generation_id = ANY(%s)",
                ([active, shadow],),
            )
            for table in (active_table, shadow_table):
                conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
                conn.execute(
                    "DELETE FROM recall_schema_migrations WHERE target_table = %s", (table,)
                )


@requires_db
def test_cutover_refuses_when_the_route_moved_while_parity_was_running(monkeypatch) -> None:
    """Parity now runs OUTSIDE the route transaction, so the swap must re-check the route.

    Moving the comparison out of the locked region is what stops the tenant's route row being
    pinned across two unbounded full-table reads. The cost is that what parity verified may no
    longer be what gets swapped, so the swap re-reads under FOR UPDATE and refuses on a
    mismatch. This drives that branch by re-routing the tenant from inside the parity call.
    """
    suffix = uuid.uuid4().hex[:12]
    first, second, third = (f"g_{n}_{suffix}" for n in ("one", "two", "three"))
    tables = {name: f"chunks_{name}" for name in (first, second, third)}
    tenant = f"tenant-{suffix}"
    control = ControlPlane(TEST_DSN)
    control.apply_migrations()
    try:
        for generation, table in tables.items():
            apply_migrations(TEST_DSN, table=table, dim=8)
            with PgVectorStore(TEST_DSN, dim=8, table=table, tenant=tenant) as store:
                store.upsert(
                    [Chunk(id="c1", source="s3://x/one.md", text="body",
                           metadata={"content_hash": "h1"})],
                    [[1.0, 0, 0, 0, 0, 0, 0, 0]],
                )
            control.register_generation(generation, table, "profile-a", 8)
            control.set_generation_state(generation, "ready", chunk_count=1, source_count=1)
        control.set_route(tenant, first, second)

        original = ControlPlane._require_parity

        def racing(self, conn, tenant_id, active, shadow):
            original(self, conn, tenant_id, active, shadow)
            # A concurrent operator re-points the tenant after parity passed.
            self.set_route(tenant_id, first, third)

        monkeypatch.setattr(ControlPlane, "_require_parity", racing)
        with pytest.raises(RuntimeError, match="route changed between verification and the swap"):
            control.cutover(tenant)

        # The swap did not happen: the route is exactly what the racer left it as.
        route = control.route(tenant)
        assert route is not None
        assert route.active.generation_id == first
        assert route.shadow is not None and route.shadow.generation_id == third
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            # The tenant GUC, for the same reason as the first teardown in this file:
            # `recall_tenant_routes` is FORCE RLS, so without it this DELETE removes zero rows,
            # reports success, and the generation DELETE below fails on the foreign key. Only
            # visible under an unprivileged role.
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
            conn.execute("DELETE FROM recall_tenant_routes WHERE tenant_id = %s", (tenant,))
            conn.execute(
                "DELETE FROM recall_index_generations WHERE generation_id = ANY(%s)",
                (list(tables),),
            )
            for table in tables.values():
                conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
                conn.execute(
                    "DELETE FROM recall_schema_migrations WHERE target_table = %s", (table,)
                )


@requires_db
def test_the_in_transaction_guards_still_refuse_when_the_pre_phase_cannot_see_it(
    monkeypatch,
) -> None:
    """The in-transaction copies must be killable, not merely present.

    `cutover` checks pending events and shadow readiness twice: a fast-fail in the pre-phase,
    and again inside the route transaction, which is the copy that actually closes the window
    between the pre-phase read and the swap. Single-threaded, the pre-phase always fires first
    and hides the second, so BOTH in-transaction guards could be deleted with the whole suite
    green. This opens the window deliberately, mutating state from inside the parity call after
    the pre-phase has already passed.
    """
    for breaker, expected in (
        ("pending", "migration events remain pending"),
        ("unready", "requires a ready shadow generation"),
    ):
        suffix = uuid.uuid4().hex[:12]
        active, shadow = f"g_a_{suffix}", f"g_s_{suffix}"
        active_table, shadow_table = f"chunks_ta_{suffix}", f"chunks_ts_{suffix}"
        tenant = f"tenant-{suffix}"
        control = ControlPlane(TEST_DSN)
        control.apply_migrations()
        try:
            for table in (active_table, shadow_table):
                apply_migrations(TEST_DSN, table=table, dim=8)
                with PgVectorStore(TEST_DSN, dim=8, table=table, tenant=tenant) as store:
                    store.upsert(
                        [Chunk(id="c1", source="s3://x/one.md", text="body",
                               metadata={"content_hash": "h1"})],
                        [[1.0, 0, 0, 0, 0, 0, 0, 0]],
                    )
            control.register_generation(active, active_table, "profile-a", 8)
            control.register_generation(shadow, shadow_table, "profile-a", 8)
            control.set_generation_state(active, "ready", chunk_count=1, source_count=1)
            control.set_generation_state(shadow, "ready", chunk_count=1, source_count=1)
            control.set_route(tenant, active, shadow)

            original = ControlPlane._require_parity

            def breaking(self, conn, tenant_id, a, sh, _b=breaker, _s=shadow):
                original(self, conn, tenant_id, a, sh)
                # After the pre-phase has passed, make the condition true.
                if _b == "pending":
                    self.append_event(tenant_id, f"op-{uuid.uuid4().hex[:8]}", "index", {})
                else:
                    self.set_generation_state(_s, "building")

            monkeypatch.setattr(ControlPlane, "_require_parity", breaking)
            with pytest.raises(RuntimeError, match=expected):
                control.cutover(tenant)
            route = control.route(tenant)
            assert route is not None and route.active.generation_id == active
        finally:
            monkeypatch.undo()
            with psycopg.connect(TEST_DSN, autocommit=True) as conn:
                conn.execute("DELETE FROM recall_migration_events WHERE tenant_id = %s", (tenant,))
                conn.execute("DELETE FROM recall_tenant_routes WHERE tenant_id = %s", (tenant,))
                conn.execute(
                    "DELETE FROM recall_index_generations WHERE generation_id = ANY(%s)",
                    ([active, shadow],),
                )
                for table in (active_table, shadow_table):
                    conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
                    conn.execute(
                        "DELETE FROM recall_schema_migrations WHERE target_table = %s", (table,)
                    )


@requires_db
def test_a_still_building_shadow_is_refused_for_the_right_reason() -> None:
    """The pre-phase fast-fail is the BUG-R001 fix, and nothing pinned it.

    With the expensive checks first, a shadow that was merely still building paid two
    full-table scans and was then told "holds no rows ... --allow-divergent-corpus does not
    override this", when the real answer was that indexing had not finished. Deleting the
    fast-fail restored that, and no test noticed.
    """
    suffix = uuid.uuid4().hex[:12]
    active, shadow = f"g_a_{suffix}", f"g_s_{suffix}"
    active_table, shadow_table = f"chunks_ba_{suffix}", f"chunks_bs_{suffix}"
    tenant = f"tenant-{suffix}"
    control = ControlPlane(TEST_DSN)
    control.apply_migrations()
    try:
        for table in (active_table, shadow_table):
            apply_migrations(TEST_DSN, table=table, dim=8)
        with PgVectorStore(TEST_DSN, dim=8, table=active_table, tenant=tenant) as store:
            store.upsert(
                [Chunk(id="c1", source="s3://x/one.md", text="body",
                       metadata={"content_hash": "h1"})],
                [[1.0, 0, 0, 0, 0, 0, 0, 0]],
            )
        control.register_generation(active, active_table, "profile-a", 8)
        # Shadow is still BUILDING and, as during any real build, still empty.
        control.register_generation(shadow, shadow_table, "profile-a", 8, state="building")
        control.set_generation_state(active, "ready", chunk_count=1, source_count=1)
        control.set_route(tenant, active, shadow)

        # The cause must be "not ready yet", not "holds no rows": both are true, and only one
        # tells the operator what to do about it.
        with pytest.raises(RuntimeError, match="requires a ready shadow generation"):
            control.cutover(tenant)
        # The flag skips parity only; it must not turn this into a different refusal either.
        with pytest.raises(RuntimeError, match="requires a ready shadow generation"):
            control.cutover(tenant, allow_divergent_corpus=True)
    finally:
        with psycopg.connect(TEST_DSN, autocommit=True) as conn:
            conn.execute("DELETE FROM recall_tenant_routes WHERE tenant_id = %s", (tenant,))
            conn.execute(
                "DELETE FROM recall_index_generations WHERE generation_id = ANY(%s)",
                ([active, shadow],),
            )
            for table in (active_table, shadow_table):
                conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
                conn.execute(
                    "DELETE FROM recall_schema_migrations WHERE target_table = %s", (table,)
                )


def test_route_refresh_releases_only_unroutable_generation_references(monkeypatch) -> None:
    """PERF-001 red proof: 5302950e4 retains old acme generations in _stores.

    Target: StoreRegistry._route. Retention is bounded by active and shadow routes;
    a caller holding the old store may finish without its store or pool being closed.
    """
    from dataclasses import replace

    generation = IndexGeneration(
        "g0", "chunks_g0", "profile-a", 8, "ready", 0, 0,
        datetime.now(UTC), datetime.now(UTC),
    )
    routes = {
        tenant: TenantRoute(tenant, replace(generation, generation_id=tenant), None, datetime.now(UTC))
        for tenant in ("acme", "other")
    }

    class Control:
        def route(self, tenant):
            return routes[tenant]

        def watch_routes(self, _callback, _stop):
            pass

    class Store:
        def __init__(self, *_args, **_kwargs):
            self.closed = False

        def check_schema(self):
            pass

        def readiness_facts(self):
            return {"dimension": 8, "rls_enabled": True, "indexes_valid": True}

        def check_rls_effective(self):
            assert not self.closed
            return True

        def close(self):
            self.closed = True

    monkeypatch.setattr(stores_module, "PgVectorStore", Store)
    registry = StoreRegistry(
        dsn="postgresql:///unused", dim=8, allowed_tenants=frozenset(routes),
        pool_size=1, statement_timeout_ms=1000, control_plane=Control(),
        embedding_profile="profile-a",
    )
    try:
        held = registry.get("acme")
        other = registry.get("other")
        for i in range(3):
            active = replace(generation, generation_id=f"g{i}")
            shadow = replace(generation, generation_id=f"shadow{i}")
            routes["acme"] = TenantRoute("acme", active, shadow, datetime.now(UTC))
            registry.invalidate_route("acme")
            registry.get("acme")
            registry.get_shadow("acme")
            assert set(registry._stores) == {("acme", f"g{i}"), ("acme", f"shadow{i}"), ("other", "other")}
        assert held.check_rls_effective()
        assert not held.closed
        assert registry.get("other") is other
    finally:
        registry.close()


@requires_db
@pytest.mark.parametrize("option_source", ["dsn", "environment"])
def test_serving_control_plane_inherits_the_configured_query_timeout(monkeypatch, option_source) -> None:
    """PERF-002 red proof: 5302950e4 omits the serving control-plane timeout.

    Target: the real ControlPlane built by the MCP lifespan. PostgreSQL must cancel
    a statement under the supplied limit while preserving unrelated DSN options.
    """
    import asyncio
    from types import SimpleNamespace
    from psycopg.conninfo import make_conninfo
    from recall.embeddings import HashingEmbedder
    from recall_mcp import server
    from recall_mcp.settings import Settings
    import recall.schema

    options = "-c statement_timeout=5000 -c application_name=route-timeout-test"
    if option_source == "dsn":
        dsn = make_conninfo(TEST_DSN, options=options)
    else:
        monkeypatch.setenv("PGOPTIONS", options)
        dsn = TEST_DSN
    settings = Settings.from_env({
        "RECALL_DSN": dsn, "RECALL_EMBEDDER": "hashing", "RECALL_ENV": "development",
        "RECALL_INDEX_MODE": "generation", "RECALL_ENTERPRISE_CONTROL_PLANE": "1",
        "RECALL_STATEMENT_TIMEOUT_MS": "73", "RECALL_EMBED_CACHE": "off",
    })
    setattr_on_server(monkeypatch, "load_source_policy", lambda _env: object())
    setattr_on_server(monkeypatch, "make_embedder", lambda *_args, **_kwargs: HashingEmbedder(dim=8))
    monkeypatch.setattr(recall.schema, "schema_status", lambda *_args, **_kwargs: SimpleNamespace(compatible=True))
    observed = {}

    class StopStartup(Exception):
        pass

    def inspect_registry(**kwargs):
        control = kwargs["control_plane"]
        with control._connect() as conn:
            observed["timeout"] = conn.execute("SHOW statement_timeout").fetchone()[0]
            observed["application"] = conn.execute("SHOW application_name").fetchone()[0]
            try:
                conn.execute("SELECT pg_sleep(0.2)")
            except psycopg.errors.QueryCanceled:
                observed["cancelled"] = True
            else:
                observed["cancelled"] = False
        raise StopStartup

    setattr_on_server(monkeypatch, "StoreRegistry", inspect_registry)

    async def drive():
        async with server._make_lifespan(SimpleNamespace(tenants=frozenset({"acme"})), settings=settings)(None):
            raise AssertionError("startup must stop after observing its real control plane")

    with pytest.raises(StopStartup):
        asyncio.run(drive())
    assert observed["application"] == "route-timeout-test"
    assert observed["cancelled"], "the serving timeout must govern actual PostgreSQL statements"
    assert observed["timeout"] == "73ms"



def _tenant_outbox_is_locked(control, tenant):
    with psycopg.connect(TEST_DSN, autocommit=True) as observer:
        return not observer.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))",
            (control._outbox_lock_key(tenant),),
        ).fetchone()[0]


@requires_db
def test_final_cutover_check_holds_the_tenant_outbox_lock(enterprise, monkeypatch):
    """red_proofs.toml#cutover-check-holds-outbox-lock"""
    control = enterprise.control
    control.set_generation_state(enterprise.shadow_id, "ready")
    control.set_route(enterprise.tenant, enterprise.active_id, enterprise.shadow_id)
    original = control._require_no_pending_events
    observed = []

    def observe(conn, tenant):
        original(conn, tenant)
        observed.append(_tenant_outbox_is_locked(control, tenant))

    monkeypatch.setattr(control, "_require_no_pending_events", observe)
    monkeypatch.setattr(control, "_require_non_empty_shadow", lambda *args: None)

    control.cutover(enterprise.tenant, allow_divergent_corpus=True)

    assert observed == [False, True]


@requires_db
def test_live_index_writes_hold_the_tenant_outbox_lock(enterprise, monkeypatch, tmp_path):
    """red_proofs.toml#live-index-holds-erasure-exclusion"""
    from recall.embeddings import HashingEmbedder
    from recall.index import Indexer, ShadowIndexTarget

    (tmp_path / "note.md").write_text("ordinary synthetic memory", encoding="utf-8")
    embedder = HashingEmbedder(dim=ENTERPRISE_DIM)
    observed = []

    with (
        enterprise.store(enterprise.active_id, enterprise.active_table) as active,
        enterprise.store(enterprise.shadow_id, enterprise.shadow_table) as shadow,
    ):
        original = active.replace_sources

        def observe(*args, **kwargs):
            observed.append(_tenant_outbox_is_locked(enterprise.control, enterprise.tenant))
            return original(*args, **kwargs)

        monkeypatch.setattr(active, "replace_sources", observe)
        Indexer(active, embedder, shadow=ShadowIndexTarget(shadow, embedder, enterprise.control)).index_path(tmp_path)

    assert observed == [True]


@requires_db
@pytest.mark.parametrize(("wire_source", "source"), [(7, "7"), (True, "True")])
def test_erasure_removes_records_using_the_replay_source_identity(enterprise, wire_source, source):
    """red_proofs.toml#outbox-scrub-normalizes-source"""
    control = enterprise.control
    control.append_event(
        enterprise.tenant, "mixed-sources", "index",
        {
            "sources": ["keep"],
            "active_chunks": [{"source": wire_source}, {"source": "keep"}],
            "chunks": [{"source": wire_source}, {"source": "keep"}],
        },
    )

    assert control.erase_sources_from_pending(enterprise.tenant, [source]) == 1
    [event] = control.pending_events(enterprise.tenant)
    assert event.payload == {
        "sources": ["keep"],
        "active_chunks": [{"source": "keep"}],
        "chunks": [{"source": "keep"}],
    }


@requires_db
@pytest.mark.parametrize("kind", ["index", "forget"])
def test_replay_checks_tenant_before_mutating_a_store(enterprise, kind):
    """red_proofs.toml#outbox-replay-checks-store-tenant
    red_proofs.toml#outbox-replay-checks-delete-tenant
    """
    from unittest.mock import Mock

    control = enterprise.control
    selected = Mock(spec=PgVectorStore, tenant="separate", **{
        "replace_sources.return_value": 0, "delete_sources.return_value": 0,
    })
    correct = Mock(spec=PgVectorStore, tenant=enterprise.tenant, **{
        "replace_sources.return_value": 0,
    })
    active = correct if kind == "index" else selected
    control.append_event(
        enterprise.tenant, "replay-with-mismatched-store", kind,
        {"sources": ["ordinary.md"], "active_generation": enterprise.active_id,
         "shadow_generation": enterprise.shadow_id},
    )
    try:
        control.replay_pending(
            enterprise.tenant, {enterprise.active_id: active, enterprise.shadow_id: selected}
        )
    except ValueError:
        pass

    assert not active.replace_sources.called
    assert not selected.replace_sources.called
    assert not selected.delete_sources.called
    assert control.pending_count(enterprise.tenant) == 1


@requires_db
def test_a_generation_cannot_fill_both_route_slots(enterprise):
    """red_proofs.toml#control-plane-distinct-route-slots"""
    control = enterprise.control
    active = enterprise.active_id
    control.set_generation_state(active, "ready")
    control.set_route(enterprise.tenant, active, enterprise.shadow_id)
    try:
        control.set_route(enterprise.tenant, active, active)
    except ValueError:
        pass

    route = control.route(enterprise.tenant)
    assert route is not None and route.shadow is not None
    assert route.shadow.generation_id == enterprise.shadow_id




@requires_db
@pytest.mark.parametrize("operation", ["assign", "retire"])
def test_route_assignment_and_retirement_share_tenant_exclusion(enterprise, monkeypatch, operation):
    """red_proofs.toml#control-plane-set-route-lock
    red_proofs.toml#control-plane-retire-route-lock
    """
    from contextlib import contextmanager
    from unittest.mock import Mock

    control = enterprise.control
    control.set_route(enterprise.tenant, enterprise.active_id)
    connect = control._connect
    observed = []

    @contextmanager
    def track_lock():
        with connect() as conn:
            wrapper = Mock(wraps=conn)

            def execute(query, params=None):
                if query.startswith("SELECT generation_id, state") or (
                    "FROM recall_tenant_routes" in query and "FOR UPDATE" in query
                ):
                    observed.append(_tenant_outbox_is_locked(control, enterprise.tenant))
                return conn.execute(query, params)

            wrapper.execute.side_effect = execute
            yield wrapper

    monkeypatch.setattr(control, "_connect", track_lock)
    if operation == "assign":
        control.set_route(enterprise.tenant, enterprise.active_id, enterprise.shadow_id)
    else:
        control.retire_generation(enterprise.shadow_id, enterprise.tenant)

    assert observed == [True]


@requires_db
def test_pending_event_generations_returns_distinct_generation_ids(enterprise):
    """red_proofs.toml#pending-event-generations-are-distinct"""
    control = enterprise.control
    tenant = enterprise.tenant
    for index in range(100):
        control.append_event(
            tenant,
            f"pending-generation-{index}",
            "index",
            {"active_generation": enterprise.active_id, "shadow_generation": enterprise.shadow_id},
        )

    assert control.pending_event_generations(tenant) == sorted(
        [enterprise.active_id, enterprise.shadow_id]
    )


@requires_db
def test_replay_fetches_one_payload_at_a_time_in_sequence(enterprise, monkeypatch):
    """red_proofs.toml#outbox-replay-bounds-payload-query
    red_proofs.toml#outbox-replay-resumes-after-completed-sequence
    """
    from unittest.mock import Mock

    control = enterprise.control
    tenant = enterprise.tenant
    sources = ["first.md", "second.md", "third.md"]
    sequences = [
        control.append_event(
            tenant, source, "forget",
            {"sources": [source], "active_generation": enterprise.active_id},
        )
        for source in sources
    ]
    connect = control._connect
    payload_rowcounts = []
    sequence_bounds = []

    class ObservedCursor(psycopg.Cursor):
        def execute(self, query, params=None, *, prepare=None, binary=None):
            result = super().execute(query, params, prepare=prepare, binary=binary)
            if isinstance(query, str) and query.startswith(
                "SELECT sequence_id, tenant_id, operation_id, operation_kind, status, payload, "
            ):
                payload_rowcounts.append(result.rowcount)
                sequence_bounds.append(params[1] if "AND sequence_id > %s" in query else None)
            return result

    def observed_connect():
        conn = connect()
        conn.cursor_factory = ObservedCursor
        return conn

    store = Mock(spec=PgVectorStore, tenant=tenant)
    store.delete_sources.return_value = 0
    monkeypatch.setattr(control, "_connect", observed_connect)

    assert control.replay_pending(tenant, {enterprise.active_id: store}) == len(sources)
    assert [call.args[0] for call in store.delete_sources.call_args_list] == [[s] for s in sources]
    assert [count for count in payload_rowcounts if count] == [1, 1, 1]
    assert sequence_bounds == [None, *sequences]
    assert control.pending_count(tenant) == 0
