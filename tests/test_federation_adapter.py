from __future__ import annotations

import contextlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import Event, Lock
from typing import Literal, cast

import pytest

from recall import federation
from recall.embeddings import Embedder, HashingEmbedder, embedding_profile_id
from recall.federation import FederationConfig, FederationLeg
from recall.multimodal import MULTIMODAL_TENANT
from recall.retrieval_plan import (
    DEFAULT_RETRIEVAL_ROUTE_ID,
    RetrievalLeg,
    RetrievalPlan,
    TenantIdentity,
)
from recall.retrieval_plan import RetrievalPlanError
from recall.support import CalibrationCoverage
from recall.temporal_scope import out_of_scope_result
from recall.types import (
    Chunk,
    Provenance,
    RetrievalDiagnostics,
    StalenessReport,
    TrustedHit,
    TrustedResult,
    Validity,
)
from recall.timing import TimedEmbedder
from recall_mcp import federation_adapter
from recall_mcp.federation_adapter import (
    federation_diagnostics,
    prepare_federated_execution,
)
from recall.application.retrieval import _Retrieval, search_memory
from recall_mcp.stores import StoreRegistry
from recall.profiles import resolve_retrieval_profile


NOW = datetime.now(timezone.utc)


class _Registry:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def get(self, tenant: str, *, embedding_profile: str | None = None) -> object:
        self.calls.append((tenant, embedding_profile))
        return f"store:{tenant}"

    def _get_federation_store(self, tenant: str, expected_profile: str) -> object:
        return self.get(tenant, embedding_profile=expected_profile)


def _result(tenant: str, chunk_id: str, *, profile_id: str = "hashing-64") -> TrustedResult:
    return TrustedResult(
        query="q",
        hits=[
            TrustedHit(
                chunk=Chunk(chunk_id, f"{tenant}.md", tenant),
                cosine=0.2,
                confidence=0.9,
                verdict="ok",
                provenance=Provenance(f"{tenant}.md", f"{tenant}.md", 1, NOW),
                validity=Validity(None, None, None),
            )
        ],
        abstained=False,
        reason="",
        gap_warning=False,
        staleness=StalenessReport(False, NOW, timedelta(days=1), timedelta(days=2)),
        diagnostics=RetrievalDiagnostics(embedding_profile=profile_id),
        calibration_id=f"{tenant}-calibration",
        calibration_status="certified",
        tenant_id=tenant,
        generation_id=f"{tenant}-generation",
        trust_state="trusted",
    )


def _plan() -> RetrievalPlan:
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
        route_id="memory-specialists",
        primary_tenant="memory",
        allowed_tenants=frozenset({"memory", "code"}),
        rescue_tenant="code",
        primary_limit=3,
        rescue_limit=1,
        max_fanout=2,
        selected_legs=(
            RetrievalLeg("primary", "memory", 3, identity("memory")),
            RetrievalLeg("rescue", "code", 1, identity("code")),
        ),
    )


@pytest.mark.parametrize(
    ("mode", "expected_chunks", "expected_active"),
    [
        ("active", ("memory-chunk", "code-chunk"), True),
        ("shadow", ("memory-chunk",), False),
    ],
)
def test_plan_adapter_binds_each_leg_and_returns_federation_diagnostics(
    mode: Literal["active", "shadow"],
    expected_chunks: tuple[str, ...],
    expected_active: bool,
) -> None:
    """Mutation proof: skipping the second selected leg must remove its retrieval and diagnostics.

    The targeted production symbol is ``prepare_federated_execution``. The assertion observes the
    actual per tenant callback calls and the bounded serving diagnostics, not only a plan object.
    See also red_proofs.toml#federated-answer-check-mixed-coverage.
    """
    registry = _Registry()
    embedder = HashingEmbedder(dim=64)
    profile = resolve_retrieval_profile({})

    def retrieve(store: object, _embedder: object, query: str, *_args: object, **_options: object) -> _Retrieval:
        tenant = str(store).split(":", 1)[1]
        trusted = _result(tenant, f"{tenant}-chunk")
        if tenant == "memory":
            trusted = replace(trusted, calibration_coverage=CalibrationCoverage(
                calibration_id=trusted.calibration_id, status="measured",
                report={"provisional_in_vocabulary": False},
            ))
        return _Retrieval(
            result=trusted,
            timed=TimedEmbedder(embedder),
            profile=profile,
            request_started=0.0,
            admission_wait_ms=0.0,
            effective_k=5,
        )

    execution = prepare_federated_execution(
        _plan(),
        config=FederationConfig(
            mode=mode, max_legs=2, result_k=2, primary_prefix=1, rescue_slots=1
        ),
        registry=cast(StoreRegistry, registry),
        current_store="store:memory",
        current_embedder=embedder,
        env={},
        retrieve_trusted_fn=retrieve,
    )
    assert execution.retrieve_trusted is not None

    searched = search_memory(
        execution.store, execution.embedder, "q", k=5, env={}, retrieve=execution.retrieve_trusted,
    )

    assert tuple(hit.chunk_id for hit in searched.hits) == expected_chunks
    assert searched.evidence is not None and tuple(searched.evidence.citable) == expected_chunks
    assert searched.answer_check == ("unconfirmed" if expected_active else "calibration_covered")
    assert registry.calls == [("memory", "hashing-64"), ("code", "hashing-64")]
    diagnostics = federation_diagnostics(execution)
    assert diagnostics is not None
    assert diagnostics["active"] is expected_active
    assert diagnostics["fanout_count"] == 2
    assert diagnostics["rescue_count"] == 1


def test_federation_primary_deadline_beats_late_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#federation-primary-deadline-beats-late-worker."""
    embedder = HashingEmbedder(dim=64)
    profile = resolve_retrieval_profile({})

    def retrieve(
        store: object, _embedder: object, _query: str, _source: object, k: int, *_args: object
    ) -> _Retrieval:
        tenant = str(store).split(":", 1)[1]
        return _Retrieval(
            result=_result(tenant, f"{tenant}-k{k}"),
            timed=TimedEmbedder(embedder),
            profile=profile,
            request_started=0.0,
            admission_wait_ms=0.0,
            effective_k=k,
        )

    def execute_legs(
        legs: tuple[FederationLeg, ...], query: str, *_args: object
    ) -> tuple[dict[int, tuple[TrustedResult, float]], set[int]]:
        primary, rescue = legs
        deadline_outcome = ({1: (rescue.retrieve(query, 1), 0.0)}, {0})
        primary.retrieve(query, 3)
        return deadline_outcome

    monkeypatch.setattr(federation, "_execute_legs", execute_legs)

    def execute(mode: Literal["active", "shadow"]) -> _Retrieval:
        execution = prepare_federated_execution(
            _plan(),
            config=FederationConfig(mode=mode, max_legs=2),
            registry=cast(StoreRegistry, _Registry()),
            current_store="store:memory",
            current_embedder=embedder,
            env={},
            retrieve_trusted_fn=retrieve,
        )
        assert execution.retrieve_trusted is not None
        return execution.retrieve_trusted(execution.store, execution.embedder, "q", k=1, env={})

    with pytest.raises(RuntimeError, match="^primary federation leg did not produce a trusted retrieval$"):
        execute("active")

    assert [hit.chunk.id for hit in execute("shadow").result.hits] == ["memory-k1"]


def test_shadow_preserves_the_primary_out_of_scope_decision() -> None:
    """Red proof: red_proofs.toml#federated-shadow-preserves-scope."""
    embedder = HashingEmbedder(dim=64)
    plan = _plan()
    primary, rescue = plan.selected_legs
    assert primary.identity is not None
    plan = replace(
        plan,
        primary_tenant=MULTIMODAL_TENANT,
        allowed_tenants=frozenset({MULTIMODAL_TENANT, rescue.tenant}),
        selected_legs=(
            replace(
                primary,
                tenant=MULTIMODAL_TENANT,
                identity=replace(primary.identity, tenant=MULTIMODAL_TENANT),
            ),
            rescue,
        ),
    )
    query = "When did I take this photo?"
    scoped = out_of_scope_result(query, MULTIMODAL_TENANT)

    def retrieve(store: object, _embedder: object, _query: str, *_args: object, **_options: object) -> _Retrieval:
        tenant = str(store).split(":", 1)[1]
        return _Retrieval(
            result=scoped if tenant == MULTIMODAL_TENANT else _result(tenant, "code-chunk"),
            timed=TimedEmbedder(embedder),
            profile=resolve_retrieval_profile({}),
            request_started=0.0,
            admission_wait_ms=0.0,
            effective_k=5,
        )

    execution = prepare_federated_execution(
        plan,
        config=FederationConfig(mode="shadow", max_legs=2),
        registry=cast(StoreRegistry, _Registry()),
        current_store=f"store:{MULTIMODAL_TENANT}",
        current_embedder=embedder,
        env={},
        retrieve_trusted_fn=retrieve,
    )
    assert execution.retrieve_trusted is not None
    searched = search_memory(
        execution.store, execution.embedder, query, k=5, env={}, retrieve=execution.retrieve_trusted,
    )

    assert searched.decision_state == "out_of_scope"
    assert searched.reason == scoped.reason
    assert searched.hits == []
    diagnostics = federation_diagnostics(execution)
    assert diagnostics is not None
    assert diagnostics["active"] is False
    assert diagnostics["fanout_count"] == 2


@pytest.mark.parametrize(
    ("mode", "requested", "asked"),
    [
        ("active", {"native_jira": True}, {"native_jira": True}),
        ("shadow", {"native_jira": True, "upcoming": True}, {"native_jira": True, "upcoming": True}),
        ("active", {"native_jira": True, "upcoming": True}, {"native_jira": True}),
        ("active", {}, {}),
    ],
    ids=["True", "upcoming-shadow", "upcoming-active", "False"],
)
def test_adapter_asks_only_the_served_leg_for_native_jira_items(
    mode: Literal["active", "shadow"], requested: dict[str, bool], asked: dict[str, bool],
) -> None:
    """STAKES-003: a federated search asks the primary leg, whose native items it serves, exactly
    when its caller did, and never a secondary leg, whose native items the merge discards.

    Red proof, 2026-11-28: with the adapter dropping the keyword (`native = {}`), the
    requested case failed at the final assertion, `assert ([{}, {}] and False)`.
    The check of upcoming memories is asked for the same way in shadow mode, and of no leg in
    active mode, whose merge serves no upcoming memory:
    red_proofs.toml#search-upcoming-federation-drops-the-check,
    red_proofs.toml#search-upcoming-federation-checks-in-active-mode
    """
    registry = _Registry()
    profile = resolve_retrieval_profile({})
    seen: list[tuple[str, dict[str, object]]] = []

    def retrieve(store: object, _embedder: object, query: str, *_args: object, **kwargs: object) -> _Retrieval:
        tenant = str(store).split(":", 1)[1]
        seen.append((tenant, kwargs))
        return _Retrieval(
            result=_result(tenant, f"{tenant}-chunk"), timed=cast(TimedEmbedder, object()),
            profile=profile, request_started=0.0, admission_wait_ms=0.0, effective_k=5,
        )

    execution = prepare_federated_execution(
        _plan(),
        config=FederationConfig(mode=mode, max_legs=2, result_k=2, primary_prefix=1, rescue_slots=1),
        registry=registry,  # type: ignore[arg-type]  # a two-method double, not a StoreRegistry
        current_store="store:memory",
        current_embedder=HashingEmbedder(dim=64),
        env={},
        retrieve_trusted_fn=retrieve,
    )
    assert execution.retrieve_trusted is not None
    execution.retrieve_trusted(
        execution.store, execution.embedder, "q", None, 5, None, None, None, None, {},
        **requested,
    )
    assert {tenant for tenant, _ in seen} == {"memory", "code"}
    assert all(
        call == (asked if tenant == "memory" else {})
        for tenant, call in seen
    )


def test_active_federation_answers_when_the_upcoming_check_would_overrun_the_leg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """red_proofs.toml#search-upcoming-federation-checks-in-active-mode"""
    embedder = HashingEmbedder(dim=64)
    late: set[int] = set()

    def retrieve(store: object, *_args: object, upcoming: bool = False) -> _Retrieval:
        tenant = str(store).split(":", 1)[1]
        if upcoming:
            late.add(0)
        return _Retrieval(
            result=_result(tenant, f"{tenant}-chunk"), timed=TimedEmbedder(embedder),
            profile=resolve_retrieval_profile({}), request_started=0.0, admission_wait_ms=0.0, effective_k=5,
        )

    def execute_legs(
        legs: tuple[FederationLeg, ...], query: str, *_args: object
    ) -> tuple[dict[int, tuple[TrustedResult, float]], set[int]]:
        done = {index: (leg.retrieve(query, 1), 0.0) for index, leg in enumerate(legs)}
        return {index: outcome for index, outcome in done.items() if index not in late}, late

    monkeypatch.setattr(federation, "_execute_legs", execute_legs)
    env = {"RECALL_UPCOMING_EVIDENCE": "on"}
    execution = prepare_federated_execution(
        _plan(), config=FederationConfig(mode="active", max_legs=2),
        registry=cast(StoreRegistry, _Registry()), current_store="store:memory",
        current_embedder=embedder, env=env, retrieve_trusted_fn=retrieve,
    )
    assert execution.retrieve_trusted is not None
    served: list[str] = []
    with contextlib.suppress(RuntimeError):
        served = [hit.chunk_id for hit in search_memory(
            execution.store, execution.embedder, "q", k=5, env=env, retrieve=execution.retrieve_trusted,
        ).hits]
    assert served == ["memory-chunk", "code-chunk"], "the check cost the whole answer"


def test_adapter_keeps_tenant_generation_and_profile_bound_per_leg() -> None:
    registry = _Registry()
    primary_embedder = HashingEmbedder(dim=64)
    profile = resolve_retrieval_profile({})

    def identity(tenant: str, profile_id: str) -> TenantIdentity:
        return TenantIdentity(
            tenant=tenant,
            generation=f"{tenant}-generation",
            embedding_profile=profile_id,
            calibration=f"{tenant}-calibration",
            calibration_status="certified",
            trust_state="trusted",
            provenance_identity=f"{tenant}:generation",
        )

    plan = RetrievalPlan(
        route_id="profile-specialists",
        primary_tenant="memory",
        allowed_tenants=frozenset({"memory", "code"}),
        rescue_tenant="code",
        primary_limit=2,
        rescue_limit=1,
        max_fanout=2,
        selected_legs=(
            RetrievalLeg("primary", "memory", 2, identity("memory", "hashing-64")),
            RetrievalLeg("rescue", "code", 1, identity("code", "hashing-32")),
        ),
    )
    seen: list[tuple[str, str, int]] = []

    def make_embedder(profile_id: str, _env: dict[str, str]) -> HashingEmbedder:
        return HashingEmbedder(dim=int(profile_id.rsplit("-", 1)[1]))

    def retrieve(store: object, embedder: object, query: str, *_args: object) -> _Retrieval:
        tenant = str(store).split(":", 1)[1]
        profile_id = embedding_profile_id(cast(HashingEmbedder, embedder))
        seen.append((tenant, profile_id, cast(int, _args[1])))
        return _Retrieval(
            result=_result(tenant, f"{tenant}-chunk", profile_id=profile_id),
            timed=cast(TimedEmbedder, object()),
            profile=profile,
            request_started=0.0,
            admission_wait_ms=0.0,
            effective_k=5,
        )

    execution = prepare_federated_execution(
        plan,
        config=FederationConfig(
            mode="active",
            max_legs=2,
            candidate_k=3,
            result_k=2,
            primary_prefix=1,
            rescue_slots=1,
        ),
        registry=cast(StoreRegistry, registry),
        current_store="store:memory",
        current_embedder=primary_embedder,
        env={},
        make_embedder_fn=make_embedder,
        retrieve_trusted_fn=retrieve,
    )
    assert execution.retrieve_trusted is not None

    merged = execution.retrieve_trusted(
        execution.store,
        execution.embedder,
        "q",
        None,
        5,
        None,
        None,
        None,
        None,
        {},
    )

    # NUM-001 (CCA, PRs 699 to 690): the primary leg is the control result, so it is asked for the
    # request's k (5) rather than its plan limit (2); the rescue leg keeps its own limit.
    # The legs run concurrently on the shared leg pool, so `seen` is in completion order; the
    # binding per leg is what this asserts, not which leg finished first.
    assert sorted(seen) == sorted([("memory", "hashing-64", 5), ("code", "hashing-32", 1)])
    assert registry.calls == [("memory", "hashing-64"), ("code", "hashing-32")]
    assert [hit.chunk.id for hit in merged.result.hits] == ["memory-chunk", "code-chunk"]
    diagnostics = federation_diagnostics(execution)
    assert diagnostics is not None
    legs = cast(list[dict[str, object]], diagnostics["legs"])
    assert legs == [
        {
            "tenant": "memory",
            "route": "profile-specialists",
            "embedding_profile": "hashing-64",
            "generation": "memory-generation",
            "candidate_count": 1,
            "trusted_candidate_count": 1,
            "rejected_candidate_count": 0,
            "latency_ms": legs[0]["latency_ms"],
            "accepted": True,
            "rejection_reason": None,
        },
        {
            "tenant": "code",
            "route": "profile-specialists",
            "embedding_profile": "hashing-32",
            "generation": "code-generation",
            "candidate_count": 1,
            "trusted_candidate_count": 1,
            "rejected_candidate_count": 0,
            "latency_ms": legs[1]["latency_ms"],
            "accepted": True,
            "rejection_reason": None,
        },
    ]


def test_adapter_rejects_multimodal_leg_when_feature_is_disabled() -> None:
    identity = TenantIdentity(
        tenant="re-call-multimodal",
        generation="multimodal-generation",
        embedding_profile="voyage-multimodal-3.5-v1",
        calibration="multimodal-calibration",
        calibration_status="certified",
        trust_state="trusted",
        provenance_identity="multimodal:generation",
    )
    plan = RetrievalPlan(
        route_id="multimodal-specialist",
        primary_tenant="re-call-multimodal",
        allowed_tenants=frozenset({"re-call-multimodal"}),
        primary_limit=1,
        selected_legs=(RetrievalLeg("primary", "re-call-multimodal", 1, identity),),
    )

    with pytest.raises(RetrievalPlanError, match="feature enablement"):
        prepare_federated_execution(
            plan,
            config=FederationConfig(mode="active", max_legs=1, max_concurrency=1),
            registry=cast(StoreRegistry, _Registry()),
            current_store="store:re-call-multimodal",
            current_embedder=HashingEmbedder(dim=64),
            env={},
            multimodal_enabled=False,
        )


@pytest.mark.parametrize("mode", ["active", "shadow"])
def test_federation_preserves_the_delivered_result_window(mode: Literal["active", "shadow"]) -> None:
    """Red proofs: red_proofs.toml#federated-shadow-preserves-scope,
    red_proofs.toml#federated-served-lineage-matches-delivery, and
    red_proofs.toml#federation-diagnostics-use-delivered-active-counts.
    """
    embedder = HashingEmbedder(dim=64)
    control = _result("memory", "memory-chunk")
    if mode == "shadow":
        control = replace(
            control,
            hits=[replace(control.hits[0], verdict="low_confidence")],
            abstained=True,
            reason="no trustworthy memory",
            decision_state="no_supporting_evidence",
        )
    else:
        extra_primary = _result("memory", "memory-next").hits[0]
        control = replace(control, hits=[*control.hits, extra_primary])

    def retrieve(store: object, _embedder: object, _query: str, *_args: object, **_options: object) -> _Retrieval:
        return _Retrieval(
            result=control if store == "store:memory" else _result("code", "code-chunk"),
            timed=TimedEmbedder(embedder),
            profile=resolve_retrieval_profile({}),
            request_started=0.0,
            admission_wait_ms=0.0,
            effective_k=5,
        )

    execution = prepare_federated_execution(
        _plan(),
        config=FederationConfig(mode=mode, max_legs=2, result_k=3, primary_prefix=2, rescue_slots=1),
        registry=cast(StoreRegistry, _Registry()),
        current_store="store:memory",
        current_embedder=embedder,
        env={},
        retrieve_trusted_fn=retrieve,
    )
    assert execution.retrieve_trusted is not None
    searched = search_memory(
        execution.store, execution.embedder, "q", k=1, env={}, retrieve=execution.retrieve_trusted,
    )
    if mode == "shadow":
        assert searched.abstained is True
        assert searched.reason == control.reason
        assert searched.decision_state == control.decision_state
    else:
        diagnostics = federation_diagnostics(execution)
        assert diagnostics is not None
        assert [hit.chunk_id for hit in searched.hits] == ["memory-chunk"]
        assert [item["chunk_id"] for item in diagnostics["served"]] == ["memory-chunk"]
        assert (diagnostics["primary_prefix_count"], diagnostics["rescue_count"]) == (1, 0)



def _refusal(call: Callable[[], object]) -> str | None:
    """What a preparation raised, as ``Type: message``, or None when it returned."""
    try:
        call()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _two_profile_plan() -> RetrievalPlan:
    plan = _plan()
    code = plan.selected_legs[1]
    assert code.identity is not None
    other = RetrievalLeg("rescue", "code", 1, replace(code.identity, embedding_profile="hashing-32"))
    return replace(plan, selected_legs=(plan.selected_legs[0], other))


@pytest.mark.parametrize("control", ["off-mode", "default-route"])
def test_the_control_route_keeps_the_current_store_and_embedder(control: str) -> None:
    """Cites red_proofs.toml#federation-split-adapter-control-route."""
    embedder = HashingEmbedder(dim=64)
    plan = _plan() if control == "off-mode" else replace(_plan(), route_id=DEFAULT_RETRIEVAL_ROUTE_ID)
    mode: Literal["off", "active"] = "off" if control == "off-mode" else "active"

    execution = prepare_federated_execution(
        plan,
        config=FederationConfig(mode=mode, max_legs=2),
        registry=cast(StoreRegistry, _Registry()),
        current_store="store:current",
        current_embedder=embedder,
        env={},
    )

    assert execution.store == "store:current"
    assert execution.embedder is embedder
    assert execution.retrieve_trusted is None
    assert execution.diagnostics == {}
    assert execution.tenants == frozenset()


@pytest.mark.parametrize(
    ("registry", "max_legs", "expected"),
    [
        (False, 2, "RetrievalPlanError: configured federation requires an authenticated store registry"),
        (True, 1, "RetrievalPlanError: retrieval plan fanout 2 exceeds federation max 1"),
    ],
    ids=["no-registry", "over-fanout"],
)
def test_a_configured_route_is_refused_without_a_registry_or_over_its_fanout(
    registry: bool, max_legs: int, expected: str
) -> None:
    """Cites red_proofs.toml#federation-split-adapter-needs-registry and
    red_proofs.toml#federation-split-adapter-fanout-bound.
    """
    config = FederationConfig(mode="active", max_legs=max_legs, max_concurrency=1)

    refusal = _refusal(
        lambda: prepare_federated_execution(
            _plan(),
            config=config,
            registry=cast(StoreRegistry, _Registry()) if registry else None,
            current_store="store:memory",
            current_embedder=HashingEmbedder(dim=64),
            env={},
        )
    )

    assert refusal == expected


def test_a_plan_of_one_selected_leg_is_served_without_a_merge() -> None:
    """Cites red_proofs.toml#federation-split-adapter-single-leg."""
    plan = _plan()
    single = replace(
        plan, rescue_tenant=None, rescue_limit=0, max_fanout=1, selected_legs=plan.selected_legs[:1]
    )
    embedder = HashingEmbedder(dim=64)

    execution = prepare_federated_execution(
        single,
        config=FederationConfig(mode="active", max_legs=2),
        registry=cast(StoreRegistry, _Registry()),
        current_store="store:current",
        current_embedder=embedder,
        env={},
    )

    assert execution.store == "store:memory"
    assert execution.embedder is embedder
    assert execution.retrieve_trusted is None
    assert execution.diagnostics == {}


def test_a_leg_profile_unlike_the_current_one_is_built_once_and_cached() -> None:
    """Cites red_proofs.toml#federation-split-adapter-embedder-cache."""
    built: list[str] = []
    cache: dict[str, Embedder] = {}

    def make_embedder(profile_id: str, _env: dict[str, str]) -> HashingEmbedder:
        built.append(profile_id)
        return HashingEmbedder(dim=32)

    for _ in range(2):
        prepare_federated_execution(
            _two_profile_plan(),
            config=FederationConfig(mode="active", max_legs=2),
            registry=cast(StoreRegistry, _Registry()),
            current_store="store:memory",
            current_embedder=HashingEmbedder(dim=64),
            env={},
            embedder_cache=cache,
            make_embedder_fn=make_embedder,
        )

    assert built == ["hashing-32"]
    assert list(cache) == ["hashing-32"]


def test_a_cached_federation_profile_does_not_wait_for_an_unrelated_build() -> None:
    """Cites red_proofs.toml#federation-cached-profile-does-not-wait-for-another-build."""
    cold_started = Event()
    release_cold = Event()
    warm_started = Event()
    warm_returned = Event()
    cold_embedder = HashingEmbedder(dim=16)
    warm_embedder = HashingEmbedder(dim=32)

    def build_cold(profile: str, _env: dict[str, str]) -> HashingEmbedder:
        assert profile == "hashing-16"
        cold_started.set()
        assert release_cold.wait(timeout=15), "the cold build was not released"
        return cold_embedder

    cold_binder = federation_adapter._EmbedderBinder(
        current_profile="hashing-64",
        current_embedder=HashingEmbedder(dim=64),
        cache={"hashing-32": warm_embedder},
        cache_lock=Lock(),
        env={},
        make_embedder_fn=build_cold,
    )
    warm_binder = replace(cold_binder)

    def read_warm() -> Embedder:
        warm_started.set()
        embedder = warm_binder("hashing-32")
        warm_returned.set()
        return embedder

    with ThreadPoolExecutor(max_workers=2) as executor:
        cold = executor.submit(cold_binder, "hashing-16")
        try:
            assert cold_started.wait(timeout=5), "the cold build did not start"
            warm = executor.submit(read_warm)
            assert warm_started.wait(timeout=5), "the warm lookup did not start"
            assert warm_returned.wait(timeout=5), "the warm lookup waited for the unrelated build"
        finally:
            release_cold.set()

    assert cold.result() is cold_embedder
    assert warm.result() is warm_embedder


def test_a_leg_profile_is_built_from_the_environment_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cites red_proofs.toml#federation-split-adapter-default-embedder-env."""
    built: list[tuple[str, dict[str, str]]] = []

    def make_profile_embedder(profile_id: str, *, env: dict[str, str]) -> HashingEmbedder:
        built.append((profile_id, env))
        return HashingEmbedder(dim=32)

    monkeypatch.setattr(federation_adapter, "make_profile_embedder", make_profile_embedder)

    prepare_federated_execution(
        _two_profile_plan(),
        config=FederationConfig(mode="active", max_legs=2),
        registry=cast(StoreRegistry, _Registry()),
        current_store="store:memory",
        current_embedder=HashingEmbedder(dim=64),
        env={"RECALL_PROBE": "1"},
    )

    assert built == [("hashing-32", {"RECALL_PROBE": "1"})]
