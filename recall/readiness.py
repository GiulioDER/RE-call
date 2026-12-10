"""Fail-closed enterprise readiness checks.

Readiness is deliberately two questions that used to be one:

- `process_readiness` — can this process serve *anyone*? Depends only on SHARED dependencies
  (database, object store). This is what a Kubernetes readiness probe should call.
- `tenant_readiness` — can this process serve *this tenant*? Depends on that tenant's generation
  and calibration.

Folding the second into the first is a fleet-wide outage waiting to happen: one tenant with a
stale calibration would fail the probe, the pod would leave the Service endpoints, and every
healthy tenant would lose that capacity. A per-tenant fault must cost exactly one tenant, so
`process_readiness` *reports* unready tenants without ever becoming unready because of them.

Neither function returns corpus text. They answer questions about the system, and a status
endpoint that could be induced to echo a chunk would be a retrieval side channel around the
trust gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import psycopg

from recall.calibration import Calibration
from recall.control_plane import SERVABLE_ACTIVE_STATES, ControlPlane
from recall.embeddings import (
    HOSTED_UNVERIFIED_DIGEST,
    Embedder,
    artifact_is_pinned,
    embedding_profile,
    embedding_profile_id,
)
from recall.store import PgVectorStore
from recall.trust_policy import TrustFailureCode, TrustState, code_for_status


@dataclass(frozen=True)
class ReadinessResult:
    ready: bool
    degraded: bool
    failures: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class DependencyStatus:
    """One shared dependency. `name` is an operator-facing label, never a connection string."""

    name: str
    healthy: bool
    detail: str = ""


@dataclass(frozen=True)
class TenantReadiness:
    """Whether one tenant can be served, and the stable code when it cannot."""

    tenant_id: str
    ready: bool
    trust_state: str
    failure_code: str | None
    generation_id: str | None
    calibration_id: str | None
    calibration_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "ready": self.ready,
            "trust_state": self.trust_state,
            "failure_code": self.failure_code,
            "generation_id": self.generation_id,
            "calibration_id": self.calibration_id,
            "calibration_status": self.calibration_status,
        }


@dataclass(frozen=True)
class ProcessReadiness:
    """Whether the PROCESS can serve at all. Never false because of one tenant."""

    ready: bool
    failure_code: str | None
    unavailable: tuple[str, ...]
    tenants_ready: tuple[str, ...]
    tenants_unready: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "failure_code": self.failure_code,
            "unavailable": list(self.unavailable),
            "tenants_ready": list(self.tenants_ready),
            "tenants_unready": list(self.tenants_unready),
        }


def tenant_readiness(
    tenant_id: str,
    *,
    generation_id: str | None,
    calibration_status: str,
    calibration_id: str | None = None,
) -> TenantReadiness:
    """Trust readiness for one tenant, with no corpus access and no corpus text in the answer.

    The two failure conditions are checked in the order an operator would act on them. A tenant
    with no active generation is `INDEX_NOT_READY` regardless of its calibration state, because
    telling someone to recalibrate against a generation that does not exist is useless advice.

    `calibration_id` is required even when the status says `certified`: a status string on its own
    is a claim, not evidence, and the same conjunction guards `TrustedResult.calibrated`.
    """
    if not generation_id:
        return TenantReadiness(
            tenant_id=tenant_id,
            ready=False,
            trust_state=TrustState.REFUSED.value,
            failure_code=TrustFailureCode.INDEX_NOT_READY.value,
            generation_id=None,
            calibration_id=calibration_id,
            calibration_status=calibration_status,
        )
    code = code_for_status(calibration_status)
    if code is None and calibration_id is None:
        code = TrustFailureCode.CALIBRATION_MISSING
    ready = code is None
    return TenantReadiness(
        tenant_id=tenant_id,
        ready=ready,
        trust_state=TrustState.TRUSTED.value if ready else TrustState.REFUSED.value,
        failure_code=None if ready else code.value,  # type: ignore[union-attr]
        generation_id=generation_id,
        calibration_id=calibration_id,
        calibration_status=calibration_status,
    )


def process_readiness(
    dependencies: list[DependencyStatus],
    *,
    tenants: list[TenantReadiness] | None = None,
) -> ProcessReadiness:
    """Whether the process can serve at all.

    `tenants` is reported, never counted. That asymmetry IS requirement 12: a tenant-scoped fault
    is visible to an operator here, but it can never flip `ready` to False and evict a pod that is
    still serving every other tenant correctly.
    """
    unavailable = tuple(dep.name for dep in dependencies if not dep.healthy)
    states = tenants or []
    return ProcessReadiness(
        ready=not unavailable,
        failure_code=TrustFailureCode.DEPENDENCY_UNAVAILABLE.value if unavailable else None,
        unavailable=unavailable,
        tenants_ready=tuple(t.tenant_id for t in states if t.ready),
        tenants_unready=tuple(t.tenant_id for t in states if not t.ready),
    )


def _check_control_plane(
    control_plane: ControlPlane,
    store: PgVectorStore,
    embedder: Embedder,
    failures: list[str],
    warnings: list[str],
) -> None:
    """Check the tenant route against the acquired store, and the control plane schema ledger."""
    try:
        route = control_plane.route(store.tenant)
    except Exception as exc:  # BROAD-CATCH: fail-open
        # An unreachable control plane used to propagate out of `check_enterprise_readiness`, so
        # the caller got a traceback instead of `ready=False`. Startup treats a readiness FAILURE
        # and an exception differently, and "the database is down" is the readiness question, not
        # an unexpected condition.
        route = None
        failures.append(f"control plane query failed: {type(exc).__name__}")
    else:
        if route is None:
            failures.append("tenant route is missing")
    if route is not None:
        if route.active.generation_id != store.generation_id:
            failures.append("acquired store does not match the active tenant generation")
        if route.active.embedding_profile != embedding_profile_id(embedder):
            failures.append("active generation embedding profile does not match runtime")
        if route.active.dimension != embedder.dim:
            failures.append("active generation vector dimension does not match runtime")
        if route.active.state not in SERVABLE_ACTIVE_STATES:
            failures.append(
                f"active generation is {route.active.state} and cannot serve requests"
            )
    # The SECOND ledger. `store.check_schema` covers `recall_schema_migrations`, which is
    # scoped per chunk table; `recall_schema_versions` is database-global and nothing checked
    # it, so an enterprise process could boot against a control plane that was behind, or
    # whose applied SQL no longer matched the bytes this package ships. The two ledgers stay
    # separate by decision (docs/MIGRATIONS.md); readiness is where that decision is made
    # safe, by verifying both rather than one.
    try:
        ledger = control_plane.ledger_state()
    except Exception as exc:  # BROAD-CATCH: fail-open
        # `str(exc)` for catalog and permission errors, which name a TABLE and are the
        # ones an operator can act on ("InsufficientPrivilege" alone does not say which
        # GRANT is missing). NOT for a connection failure: psycopg puts the host, port and
        # role into that message, and this string is joined into a startup RuntimeError.
        # The earlier version of this comment claimed the whole class was DSN-free, which
        # is false, and it was written in the same commit that corrected three other
        # comments for overclaiming.
        detail = "" if isinstance(exc, psycopg.OperationalError) else f": {exc}"
        failures.append(f"control plane ledger query failed: {type(exc).__name__}{detail}")
    else:
        if not ledger.current:
            failures.append(f"control plane schema is not current: {ledger.describe()}")
        elif ledger.ahead:
            # Reported through the EXISTING degraded channel, which the server's lifespan
            # (`recall_mcp/server_lifespan.py`) already logs. Making `unknown` non-fatal without wiring this left a database
            # ahead of its package booting in total silence, which is worse than the fatal
            # behaviour it replaced: the operator loses the one signal that a rollback is in
            # progress.
            warnings.append(
                f"control plane schema is AHEAD of this package: {ledger.describe()}. "
                f"Serving continues; upgrade the package rather than rolling the schema back."
            )


def _check_database(
    store: PgVectorStore, embedder: Embedder, allow_legacy_profile: bool, failures: list[str]
) -> None:
    """Check row level security, the indexes, the vector width and the row profiles."""
    try:
        facts = store.readiness_facts()
        rls_effective = facts["rls_enabled"] and store.check_rls_effective()
    except Exception as exc:  # BROAD-CATCH: fail-open
        failures.append(f"database readiness query failed: {type(exc).__name__}")
    else:
        if not rls_effective:
            failures.append("row level security is ineffective for the runtime database role")
        if not facts["indexes_valid"]:
            failures.append("required HNSW or full text index is missing or invalid")
        if facts["dimension"] != embedder.dim:
            failures.append("physical table vector dimension does not match runtime")
        if facts["rows"] and facts["rows_without_profile"] and not allow_legacy_profile:
            failures.append("table has rows without an explicit embedding profile")


def check_enterprise_readiness(
    store: PgVectorStore,
    embedder: Embedder,
    *,
    control_plane: ControlPlane | None = None,
    calibration: Calibration | None = None,
    allow_legacy_profile: bool = False,
) -> ReadinessResult:
    """Check model identity, generation metadata, both schema ledgers, indexes, RLS, calibration.

    Every branch here is a FAILURE except the two calibration warnings, and the split is
    deliberate. A failure means the process must not serve: it cannot prove which model wrote the
    vectors it is about to search, or which schema they live in, or that another tenant cannot
    read them. A warning means retrieval still works and one capability is degraded.

    The calibration branches are warnings for a reason worth stating, because the opposite reading
    is tempting. An uncertified calibration does not make retrieval wrong; it makes ABSTENTION
    unreliable, because the abstention threshold is what a calibration certifies. Refusing to
    serve would trade a degraded capability for no capability. What must never happen is the third
    option: quietly using the uncertified numbers as if they were certified. This function reports
    and returns; it holds no reference through which it could adjust a threshold, and
    `tests/test_enterprise_readiness.py` asserts that the embedder and store are unchanged across
    the call, so "reports degraded" cannot drift into "silently modifies retrieval".
    """
    failures: list[str] = []
    warnings: list[str] = []
    profile = embedding_profile(embedder)
    if profile.dimension != embedder.dim:
        failures.append("embedding profile dimension does not match the runtime embedder")
    if not artifact_is_pinned(profile) and not allow_legacy_profile:
        # Semantic rather than a comparison against one literal, because there are now two ways to
        # have no pinned artifact and only one of them was enumerated here. A HOSTED profile is
        # the second: the provider serves weights it can replace behind a stable model name, so
        # nothing this process can reach says which weights wrote the vectors it is about to
        # search. That is the same question the legacy branch asks and deserves the same answer.
        #
        # The message splits them because the REMEDY differs and an operator reading a failure
        # needs to know which one they have: a legacy profile can be pinned by provisioning the
        # artifact and supplying its digest, and a hosted one cannot be pinned at all, and accepting
        # it is a standing decision about attestation, not a configuration step.
        #
        # `allow_legacy_profile` is the single escape for both. It is named for the older case but
        # has always meant "serve anyway despite an unpinned artifact", and splitting it into two
        # flags would let a deployment opt into the weaker guarantee while believing it had opted
        # into the stronger one.
        if profile.artifact_digest == HOSTED_UNVERIFIED_DIGEST:
            failures.append(
                "model is served by a hosted API and its weights cannot be attested"
            )
        else:
            failures.append("model artifact is not pinned by an immutable digest")
    if control_plane is not None:
        _check_control_plane(control_plane, store, embedder, failures, warnings)
    _check_database(store, embedder, allow_legacy_profile, failures)
    try:
        store.check_schema()
    except Exception as exc:  # BROAD-CATCH: fail-open
        # Same reasoning: SchemaTooOld names the pending migration versions, and
        # MigrationChecksumMismatch names the file. Dropping that left the operator with
        # a class name and no next step.
        failures.append(f"chunk table schema is not current: {type(exc).__name__}: {exc}")
    if calibration is None:
        warnings.append(
            "no profile matched calibration is loaded, so abstention capability is degraded"
        )
    elif calibration.embedder != embedding_profile_id(embedder):
        failures.append("calibration identity does not match the embedding profile")
    elif calibration.certified is not True:
        warnings.append(
            "calibration is present but not certified, so abstention capability is degraded"
        )
    return ReadinessResult(
        ready=not failures,
        degraded=bool(warnings),
        failures=tuple(failures),
        warnings=tuple(warnings),
    )
