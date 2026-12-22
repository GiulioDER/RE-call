"""The headless installer's side effects: the schema, grants and fact boundary it applies, the
corpora it builds or indexes, and the smoke search it runs against each served tenant.

Split out of `recall.wizard.headless` as a pure move; that module re-exports every name. The
driver takes a `_Services`, so its tests run without a database.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol
from urllib.parse import unquote, urlsplit

from recall.calibration_v2 import CalibrationRepository
from recall.embeddings import Embedder, resolve_embedder
from recall.generations import GenerationManager
from recall.store import require_secure_dsn, scrub_dsn_secrets
from recall.wizard.corpora import CorpusSpec
from recall.wizard.pipeline import CorpusOutcome, run_corpus
from recall.wizard.wiring import ServerBlock, SmokeResult

if TYPE_CHECKING:
    from recall.wizard.headless_config import HeadlessConfig


@dataclass(frozen=True)
class LegacyIndex:
    """An uncalibrated corpus written into the legacy `chunks` table, and what it wrote.

    Reported with its counts rather than as a skip, because `memory` is a third of the install and
    the report used to assert it had been "indexed into the legacy chunks table" while the driver
    did nothing at all with it. Counts are the difference between a claim and a result.
    """

    tenant: str
    files: int
    chunks: int


class _Services(Protocol):
    """The side-effecting operations, injected so the driver is testable without a database."""

    def dim(self) -> int: ...
    def apply_schema(self, dsn: str, *, dim: int) -> None: ...
    def grant(self, dsn: str, *, role: str) -> None: ...
    def configure_fact_boundary(
        self, dsn: str, *, serving_role: str | None, controller_dsn: str
    ) -> None: ...
    def run(
        self, spec: CorpusSpec, *, progress: Callable[[str], None] | None = None
    ) -> CorpusOutcome: ...
    def index_legacy(self, spec: CorpusSpec) -> LegacyIndex: ...
    def active_generation(self, tenant: str) -> str | None: ...
    def server_embedding_env(self) -> dict[str, str]: ...
    def smoke(self, block: ServerBlock) -> SmokeResult: ...


@dataclass
class _RealServices:
    """The production wiring. Constructed lazily so importing this module opens no connection."""

    config: HeadlessConfig
    #: `init=False` so it is not a public constructor keyword, and `compare=False` so two services
    #: built from one config do not start equal and become unequal the moment one is used.
    _embedder: Embedder | None = field(default=None, repr=False, compare=False, init=False)
    #: The atomic rescue settings the corpora are built and served under (`_atomic_rescue_env`).
    atomic_env: dict[str, str] = field(default_factory=dict, compare=False, init=False)

    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = resolve_embedder(self.config.embedder)
        return self._embedder

    def dim(self) -> int:
        """Asked of the wiring, so the ONE embedder it holds answers it.

        `run_headless` used to call `resolve_embedder` itself for the dimension and throw the
        instance away, so a real install built two embedders — two eagerly-loaded ONNX sessions for
        the default local model — and an injected fake still triggered a real model load, which is
        the opposite of what injecting services is for.
        """
        return self.embedder().dim

    def server_embedding_env(self) -> dict[str, str]:
        """The settings a server needs to resolve the embedder this run builds with.

        Clear an inherited profile unless `RECALL_EMBED_PROFILE` is set. Otherwise send the profile
        and what it needs (a hosted
        profile's key, a local profile's model path and `RECALL_MODEL_SHA256`), exactly as
        `recall setup --lite` writes them, refusing when they cannot be reproduced. Without it
        the registered servers resolved the plain `RECALL_EMBEDDER` while the corpora were built
        under the profile.
        """
        if not os.environ.get("RECALL_EMBED_PROFILE", "").strip():
            return {"RECALL_EMBED_PROFILE": ""}
        from recall.lite.setup import _embedding_environment

        values = _embedding_environment(
            self.embedder(), self.config.embedder, registration_required=True
        )
        return dict(values or {})

    def active_generation(self, tenant: str) -> str | None:
        """The generation `tenant` serves now in the configured database, or None if it serves none."""
        from recall.generation_types import NoActiveGeneration

        try:
            return GenerationManager(
                self.config.resolved_dsn, tenant, actor="recall-wizard"
            ).active_generation_id()
        except NoActiveGeneration:
            return None

    def apply_schema(self, dsn: str, *, dim: int) -> None:
        from recall.schema import apply_migrations

        apply_migrations(dsn, dim=dim)

    def grant(self, dsn: str, *, role: str) -> None:
        """Grant the serving role its privileges, over the DDL-owner connection that can.

        No migration emits a GRANT to a serving role (`recall.schema.serving_grants` says so and says why), and
        `serving_grants` had exactly one caller in the package: a CLI subcommand that only PRINTS
        the SQL. So a two-role install — the deployment the two DSN keys exist for — completed
        "successfully" and then failed at the first query with `permission denied`. It cannot fail
        locally or in CI, where both DSNs are the same superuser.
        """
        import psycopg

        from recall.schema import serving_grants

        with psycopg.connect(dsn, connect_timeout=10) as conn, conn.transaction():
            for statement in serving_grants(role):
                conn.execute(statement)

    def configure_fact_boundary(
        self, dsn: str, *, serving_role: str | None, controller_dsn: str
    ) -> None:
        """Install the strict two-role fact boundary over the DDL-owner connection."""
        # Guarded here as well as by the CLI, because the desktop installer calls `run_headless`
        # directly, and this DSN's password is what the LOGIN role below is created with.
        require_secure_dsn(controller_dsn)
        if not serving_role:
            raise ValueError("serving_role is required")
        controller_parts = urlsplit(controller_dsn)
        controller_role = controller_parts.username
        controller_password = unquote(controller_parts.password) if controller_parts.password else None
        if controller_parts.scheme not in {"postgresql", "postgres"} or not controller_role:
            raise ValueError(
                "fact_write_dsn must be a PostgreSQL URL with a controller username"
            )
        if not controller_role.isidentifier():
            raise ValueError("the fact controller username must be a valid PostgreSQL role name")
        if controller_password is None:
            raise ValueError(
                "fact_write_dsn must include a password when the wizard creates a controller role"
            )
        import psycopg
        from psycopg import sql

        from recall.schema import controller_grants, serving_grants

        with psycopg.connect(dsn, connect_timeout=10) as conn:
            role_state = conn.execute(
                "SELECT rolcanlogin FROM pg_roles WHERE rolname = %s",
                (controller_role,),
            ).fetchone()
            conn.commit()
            if role_state is not None and not role_state[0]:
                raise ValueError(
                    f"controller role {controller_role!r} exists but cannot LOGIN; refusing to "
                    "alter an existing role implicitly"
                )
            if role_state is not None:
                with psycopg.connect(controller_dsn, connect_timeout=10) as controller:
                    controller.execute("SELECT 1")
            if role_state is None:
                # Hashed here, so the statement carries a SCRAM verifier rather than the password:
                # a server that logs DDL, or shows it in pg_stat_activity, would otherwise record
                # the plaintext. The server stores a verifier either way, so login is unchanged.
                verifier = conn.pgconn.encrypt_password(
                    controller_password.encode(), controller_role.encode(), b"scram-sha-256"
                ).decode()
                with conn.transaction():
                    conn.execute(
                        sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                            sql.Identifier(controller_role), sql.Literal(verifier)
                        )
                    )
                # Verified BEFORE anything is granted to it. PostgreSQL refuses `DROP ROLE` for a
                # role that still holds privileges, so when the grants committed first this
                # rollback raised DependentObjectsStillExist, hid the real login failure and left
                # a LOGIN role holding the fact-ledger grants behind.
                try:
                    with psycopg.connect(controller_dsn, connect_timeout=10) as controller:
                        controller.execute("SELECT 1")
                except Exception as login_error:  # BROAD-CATCH: fail-closed
                    try:
                        with psycopg.connect(dsn, autocommit=True, connect_timeout=10) as cleanup:
                            cleanup.execute(
                                sql.SQL("DROP ROLE IF EXISTS {}").format(
                                    sql.Identifier(controller_role)
                                )
                            )
                    except Exception as cleanup_error:  # BROAD-CATCH: fail-closed
                        # The login failure is the cause the operator must see; the failed
                        # cleanup rides along with it rather than replacing it.
                        login_error.add_note(
                            f"also could not remove the new role {controller_role!r}: "
                            f"{scrub_dsn_secrets(str(cleanup_error))}"
                        )
                    raise
            with conn.transaction():
                for statement in serving_grants(serving_role, strict=True):
                    conn.execute(statement)
                for statement in controller_grants(controller_role):
                    conn.execute(statement)

    def index_legacy(self, spec: CorpusSpec) -> LegacyIndex:
        """Index an uncalibrated corpus into the legacy `chunks` table, under ITS OWN tenant.

        `recall.setup.index_memory_directory` exists and is deliberately not used: it swallows
        every exception to print a suggestion, which is right for an interactive scaffolder and
        wrong for a driver whose report is the only thing a CI job reads.

        The directory is created when absent, because `memory_corpus`'s docstring says the wizard
        creates it and `CorpusSpec` deliberately permits an absent root on that basis. A fresh
        install therefore gets an empty, working memory tenant rather than a refusal.
        """
        from recall.cache import default_cache
        from recall.index import Indexer, chunk_text
        from recall.store import DEFAULT_TABLE, PgVectorStore

        spec.root.mkdir(parents=True, exist_ok=True)
        embedder = self.embedder()
        with PgVectorStore(
            self.config.resolved_dsn, dim=embedder.dim, table=DEFAULT_TABLE, tenant=spec.tenant
        ) as store:
            store.check_schema()
            with default_cache() as cache:
                stats = Indexer(store, embedder, chunker=chunk_text, cache=cache).index_path(
                    spec.root, glob=spec.glob
                )
        return LegacyIndex(tenant=spec.tenant, files=stats.files, chunks=stats.chunks)

    def has_legacy_rows(self, tenant: str) -> bool:
        """Whether `tenant` holds any row in the legacy `chunks` table of the configured database.

        Asked before a recorded legacy index is reused, for the reason `active_generation` is asked
        for a generation: a removed volume or a recreated database keeps the config digest, so the
        state file alone would report an empty tenant as indexed.
        """
        import psycopg

        with psycopg.connect(self.config.resolved_dsn, connect_timeout=10) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
            row = conn.execute(
                "SELECT 1 FROM chunks WHERE tenant_id = %s LIMIT 1", (tenant,)
            ).fetchone()
        return row is not None

    def smoke(self, block: ServerBlock) -> SmokeResult:
        """Run a host-side smoke search for one configured tenant.

        The store is chosen from the BLOCK's own `RECALL_ENV`, mirroring the `generation_mode`
        branch in `recall_mcp.server` that selects `GenerationStore`, because the point is to
        exercise the configured store and trust settings. This search uses the wizard's embedder.
        It does not start the configured MCP process or establish container runtime compatibility.

        The query is drawn from the tenant's OWN indexed text. A fixed question would abstain on
        every corpus and prove only that nothing raised; a phrase the corpus actually contains can
        produce a hit, so an empty result is informative instead of expected.
        """
        import psycopg

        from recall.generation_store import GenerationStore
        from recall.store import DEFAULT_TABLE, PgVectorStore
        from recall.trust import trusted_search
        from recall.trust_policy import TrustPolicy

        production = block.env.get("RECALL_ENV") == "production"
        table = "recall_chunks_v1" if production else DEFAULT_TABLE
        # Written out per branch rather than interpolated: a query built by f-string is the shape
        # that goes wrong later, even when today's value is a constant.
        statement = (
            "SELECT text FROM recall_chunks_v1 WHERE tenant_id = %s LIMIT 1"
            if production
            else "SELECT text FROM chunks WHERE tenant_id = %s LIMIT 1"
        )
        try:
            with psycopg.connect(self.config.resolved_dsn, connect_timeout=10) as conn:
                conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (block.tenant,))
                row = conn.execute(statement, (block.tenant,)).fetchone()
        except Exception as exc:  # noqa: BLE001 - a failure to look is a failure, and it is reported  # BROAD-CATCH: error-translation
            return _failed_smoke(self.config, block.tenant, "", exc)

        if not row or not str(row[0]).strip():
            return SmokeResult(
                tenant=block.tenant,
                query="",
                hits=0,
                abstained=True,
                trust_state="unknown",
                failure_code=None,
                empty=True,
            )

        # A short phrase, not the whole chunk: a chunk-length query is a different retrieval problem
        # and would not resemble anything a user types.
        query = " ".join(str(row[0]).split()[:8])
        embedder = self.embedder()
        try:
            # Annotated as the base, matching `recall_mcp/server.py`'s own `store: PgVectorStore`.
            # `GenerationStore` subclasses it, and `trusted_search` takes the base.
            store: PgVectorStore
            if production:
                store = GenerationStore(self.config.resolved_dsn, dim=embedder.dim, tenant=block.tenant)
            else:
                store = PgVectorStore(
                    self.config.resolved_dsn, dim=embedder.dim, table=table, tenant=block.tenant
                )
            with store:
                # ⚠️ **The BLOCK's trust mode, not this process's.** `trusted_search` resolves its
                # policy from `TrustPolicy.from_env()` when none is passed, which reads the WIZARD's
                # environment — and the wizard sets no `RECALL_TRUST_MODE`, so every smoke ran
                # strict regardless of what the server being smoke-tested was configured with.
                #
                # Measured on a clean install: `default-memory` is written with
                # `RECALL_TRUST_MODE=development` and its smoke reported
                # `TrustRefusal: INDEX_NOT_READY: refused in strict trust mode`, then the run
                # concluded "install incomplete". The corpus was fine and the server as configured
                # would have answered it; the check was testing a configuration nobody runs, while
                # its own message says "a query through this server's own configuration".
                result = trusted_search(
                    store, embedder, query, k=5, policy=TrustPolicy.from_env(block.env),
                    # And its atomic rescue, which reads the environment the same way.
                    env={**_rescue_base_env(), **block.env},
                )
        except Exception as exc:  # noqa: BLE001 - THIS is the failure the smoke test exists for  # BROAD-CATCH: error-translation
            return _failed_smoke(self.config, block.tenant, query, exc)

        return SmokeResult(
            tenant=block.tenant,
            query=query,
            hits=len(result.hits),
            abstained=result.abstained,
            trust_state=result.trust_state,
            failure_code=result.failure_code,
        )

    def run(
        self, spec: CorpusSpec, *, progress: Callable[[str], None] | None = None
    ) -> CorpusOutcome:
        return run_corpus(
            spec,
            # `development` for the BUILD, and the corpus's own value for SERVING. A production
            # build requires a verifiable embedder identity, which the wizard's embedders do not
            # have; a calibrated corpus is nonetheless served with `RECALL_ENV=production` and
            # `RECALL_INDEX_MODE=generation`, because the runtime route (`RECALL_INDEX_MODE`, or its
            # `RECALL_ENV` compatibility default when unset) is what selects the generation store,
            # and the server block pins both. The two coexist
            # because each MCP server gets its own env block. (This comment used to blame a file://
            # manifest. Nothing gates file:// on the environment — see `_BUILD_ENVIRONMENTS` in
            # pipeline.py for the correction.)
            #
            # ⛔ **`serving_environment` is not cosmetic here: without it the certification gate ran
            # on nothing the wizard produces.** `promote` keyed on the build environment, which is
            # `development` for every corpus this installer creates, so every real first install
            # took the ungated branch and was then served as production. Passing the spec's own
            # value makes the installed path the gated one.
            manager=GenerationManager(
                self.config.resolved_dsn,
                spec.tenant,
                actor="recall-wizard",
                environment="development",
                serving_environment=spec.serving_environment,
                rescue_env=_rescue_env(self.atomic_env),
            ),
            calibrations=CalibrationRepository(self.config.resolved_dsn, spec.tenant),
            embedder=self.embedder(),
            corpus_version=self.config.corpus_version,
            project=self.config.project,
            progress=progress,
        )

    def _rescue_builder(self, tenant: str) -> Callable[[str], str | None]:
        """Rebuild a reused generation's atomic rescue, and its compiled graph when that is on for
        the tenant, under the settings its server gets; a promotion builds them itself."""
        from recall.application.generation_artifacts import ensure_for_promotion

        return lambda generation_id: ensure_for_promotion(
            self.config.resolved_dsn, tenant, generation_id, self.embedder, env=_rescue_env(self.atomic_env)
        )


def _rescue_env(atomic_env: Mapping[str, str]) -> dict[str, str]:
    """The environment a generation's atomic rescue and compiled graph are built under: the
    settings its server gets. The rescue mode is this run's alone, so one this process carries
    cannot turn on a rescue that `atomic_env` left off, which would refuse for want of a root."""
    from recall.atomic_artifact import atomic_rescue_when_missing
    from recall.rescue_build import MODE_ENV, WHEN_MISSING_ENV

    return {
        **_rescue_base_env(),
        **atomic_env,
        MODE_ENV: atomic_env.get(MODE_ENV, "off"),
        WHEN_MISSING_ENV: atomic_rescue_when_missing(atomic_env),
    }


def _rescue_base_env() -> dict[str, str]:
    """This process's environment without RECALL_ATOMIC_RESCUE_MODE_BY_TENANT: the base of the
    rescue builder's and the smoke test's. A re-run from the project directory holds the previous
    run's, from the `.env` the CLI loads, and it would override the mode this run registers (CCA
    ENV-003)."""
    from recall.rescue_build import MODE_BY_TENANT_ENV

    return {key: value for key, value in os.environ.items() if key != MODE_BY_TENANT_ENV}


def _failed_smoke(config: HeadlessConfig, tenant: str, query: str, exc: Exception) -> SmokeResult:
    """The smoke result for a query that raised, scrubbed of every DSN the run holds."""
    return SmokeResult(
        tenant=tenant,
        query=query,
        hits=0,
        abstained=True,
        trust_state="unknown",
        failure_code=None,
        error=scrub_dsn_secrets(
            f"{type(exc).__name__}: {exc}", config.resolved_dsn, config.resolved_migration_dsn
        ),
    )
