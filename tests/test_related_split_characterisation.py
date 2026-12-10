"""Characterisation of `recall.related.trusted_related` branches no other test reached."""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from recall.calibration import Calibration
from recall.calibration_v2_artifact import CalibrationStatus
from recall.related import trusted_related
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.trust_policy import TrustPolicy, TrustRefusal
from recall.types import Chunk

NOW = datetime(2026, 8, 24, tzinfo=UTC)


class _Store:
    tenant = "tenant-a"
    generation_id = "gen-1"

    def __init__(self) -> None:
        self.chunks = [
            Chunk("seed", "notes.md", "seed", {"file": "notes.md", "ord": 1}),
            Chunk("neighbor", "notes.md", "neighbor", {"file": "notes.md", "ord": 2}),
            Chunk("other", "other.md", "other", {"file": "other.md", "ord": 1}),
        ]
        self.edges: dict[str, str] = {}
        self.scans = 0

    def iter_chunks(self, batch_size=1000):
        del batch_size
        self.scans += 1
        return iter(self.chunks)

    def supersession_all(self):
        return dict(self.edges), frozenset(), {}


def _raised(**kwargs: object) -> BaseException | None:
    store = kwargs.pop("store", None) or _Store()
    seed = kwargs.pop("seed", "seed")
    try:
        trusted_related(store, seed, **kwargs)
    except Exception as error:
        return error
    return None


def _ids(result) -> list[str]:
    return [item.chunk.id for item in result.items]


def test_a_zero_or_boolean_limit_is_refused() -> None:
    """red_proofs.toml#related-split-zero-limit-admitted"""
    for limit in (0, True):
        error = _raised(max_items=limit)
        assert isinstance(error, ValueError)
        assert str(error) == "max_items must be a positive int"


def test_a_certified_resolution_runs_the_gate_and_reports_trusted() -> None:
    """red_proofs.toml#related-split-resolved-calibration-dropped"""
    store = _Store()
    store.resolve_calibration = lambda: SimpleNamespace(
        status=CalibrationStatus.CERTIFIED,
        artifact=SimpleNamespace(runtime=Calibration(embedder="fixture", threshold=0.0)),
    )
    result = trusted_related(store, "seed", policy=TrustPolicy.development(), now=NOW)
    assert _ids(result) == ["neighbor"]
    assert [item.confidence for item in result.items] == [0.5]
    assert (result.trust_state, result.failure_code, result.rejected_count) == ("trusted", None, 0)


def test_a_binding_without_a_generation_reports_the_index_not_ready() -> None:
    """red_proofs.toml#related-split-index-not-ready-lost"""
    store = _Store()
    store.generation_binding = lambda: {"tenant_id": "tenant-a"}
    result = trusted_related(store, "seed", policy=TrustPolicy.development(), now=NOW)
    assert (result.trust_state, result.failure_code) == ("degraded", "INDEX_NOT_READY")
    assert result.generation_id == "legacy"


def test_a_strict_policy_refuses_a_missing_calibration() -> None:
    """red_proofs.toml#related-split-strict-refusal-skipped"""
    error = _raised(policy=TrustPolicy.strict_policy(), now=NOW)
    assert isinstance(error, TrustRefusal)
    assert (error.code.value, error.calibration_status) == ("CALIBRATION_MISSING", "missing")
    assert (error.tenant_id, error.generation_id) == ("tenant-a", "gen-1")


def test_an_unknown_seed_is_refused_by_name() -> None:
    """red_proofs.toml#related-split-unknown-seed-not-refused"""
    error = _raised(seed="ghost", policy=TrustPolicy.development(), now=NOW)
    assert isinstance(error, ValueError)
    assert str(error) == "seed chunk not found: 'ghost'"


def test_a_security_policy_without_an_access_context_is_refused() -> None:
    """red_proofs.toml#related-split-missing-context-admitted"""
    policy = SourceSecurityPolicy((SourceRule("*"),))
    error = _raised(policy=TrustPolicy.development(), now=NOW, security_policy=policy)
    assert isinstance(error, ValueError)
    assert str(error) == "access_context is required when security_policy is configured"


def test_an_access_context_for_another_tenant_is_refused() -> None:
    """red_proofs.toml#related-split-tenant-mismatch-admitted"""
    policy = SourceSecurityPolicy((SourceRule("*"),))
    error = _raised(
        policy=TrustPolicy.development(), now=NOW, security_policy=policy,
        access_context=AccessContext("reader", "tenant-b"),
    )
    assert isinstance(error, PermissionError)
    assert str(error) == "access context tenant does not match the serving store"


def test_a_seed_outside_the_authorized_scope_is_refused() -> None:
    """red_proofs.toml#related-split-denied-seed-admitted"""
    policy = SourceSecurityPolicy((SourceRule("other.md"),))
    error = _raised(
        policy=TrustPolicy.development(), now=NOW, security_policy=policy,
        access_context=AccessContext("reader", "tenant-a"),
    )
    assert isinstance(error, PermissionError)
    assert str(error) == "related seed is outside the authorized source scope"


def test_a_bounded_supersession_window_is_matched_without_a_scan() -> None:
    """red_proofs.toml#related-split-bounded-lineage-rescanned"""
    store = _Store()
    store.chunks = [
        Chunk("seed", "old.md", "seed", {"file": "old.md", "ord": 1}),
        Chunk("successor", "new.md", "successor", {"file": "new.md", "ord": 1}),
        Chunk("other", "other.md", "other", {"file": "other.md", "ord": 1}),
    ]
    store.edges = {"old.md": "new.md"}
    store.related_chunks = lambda seed_id, relation, limit: (
        store.chunks[0], [store.chunks[1]]
    )
    result = trusted_related(
        store, "seed", relation="supersession",
        calibration=Calibration(embedder="fixture", threshold=0.5),
        policy=TrustPolicy.development(), now=NOW,
    )
    assert _ids(result) == ["successor"]
    assert store.scans == 0


def test_caused_by_from_a_seed_without_a_record_reads_nothing() -> None:
    """red_proofs.toml#related-split-recordless-seed-scans"""
    store = _Store()
    result = trusted_related(
        store, "seed", relation="caused_by",
        calibration=Calibration(embedder="fixture", threshold=0.5),
        policy=TrustPolicy.development(), now=NOW,
    )
    assert _ids(result) == []
    assert store.scans == 1


def test_a_naive_now_is_read_as_utc() -> None:
    store = _Store()
    result = trusted_related(
        store, "seed", calibration=Calibration(embedder="fixture", threshold=0.5),
        policy=TrustPolicy.development(), now=datetime(2026, 8, 24),
    )
    assert _ids(result) == ["neighbor"]
