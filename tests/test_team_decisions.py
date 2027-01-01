"""Regression coverage for the reviewed decision publication boundary."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import psycopg
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from recall.application.generation_build import BuildRequest
from recall.application.team_generation import build_team_candidate
from recall.calibration_v2 import CalibrationRepository
from recall.generation_store import GenerationStore
from recall.generation_types import NoActiveGeneration, UnsafePromotion
from recall.generations import GenerationManager
from recall.source_scope import Scope
from recall.team_decisions import DecisionError, TeamDecisions, decision_source

from .conftest import TEST_DSN, requires_db, role_is_unprivileged
from .test_calibration_v2 import _CalibrationEmbedder, _labels


def _allowed(_source: str) -> bool:
    return True


@requires_db
def test_exact_review_requires_distinct_actor_and_current_predecessor() -> None:
    tenant = f"team-{uuid4().hex}"
    author = TeamDecisions(TEST_DSN, tenant, actor="oidc:author")
    reviewer = TeamDecisions(TEST_DSN, tenant, actor="oidc:reviewer")
    author.initialize()
    author.enable()
    first = author.propose("database", "Use the west database.")
    assert author.propose("database", first.content, revision=first.revision) == first
    with pytest.raises(DecisionError, match="already in use"):
        author.propose("database", "Edited text.", revision=first.revision)
    second = author.propose("database", "Use the east database.")

    with pytest.raises(DecisionError, match="different principal"):
        author.review(first.revision, first.content_hash, approve=True, reason="Reviewed", may_read=_allowed)
    with pytest.raises(DecisionError, match="digest"):
        reviewer.review(first.revision, second.content_hash, approve=True, reason="Reviewed", may_read=_allowed)
    with pytest.raises(DecisionError, match="unavailable"):
        reviewer.inspect(first.revision, may_read=lambda _: False)
    reviewed = reviewer.review(
        first.revision, first.content_hash, approve=True, reason="Reviewed", may_read=_allowed,
    )
    assert reviewed == reviewer.review(
        first.revision, first.content_hash, approve=True, reason="Reviewed", may_read=_allowed,
    )
    with pytest.raises(DecisionError, match="predecessor changed"):
        reviewer.review(second.revision, second.content_hash, approve=True, reason="Reviewed", may_read=_allowed)
    rejected = reviewer.review(
        second.revision, second.content_hash, approve=False, reason="Stale", may_read=_allowed,
    )
    assert rejected.status == "rejected"
    other = TeamDecisions(TEST_DSN, f"team-{uuid4().hex}", actor=reviewer.actor)
    with pytest.raises(DecisionError, match="unavailable"):
        other.inspect(first.revision, may_read=_allowed)
    assert reviewer.inventory() == (1, 0, (reviewed,))


@requires_db
def test_candidate_excludes_pending_and_withdrawal_blocks_older_generation() -> None:
    tenant = f"team-{uuid4().hex}"
    author = TeamDecisions(TEST_DSN, tenant, actor="author")
    reviewer = TeamDecisions(TEST_DSN, tenant, actor="reviewer")
    manager = GenerationManager(TEST_DSN, tenant, serving_environment="production")
    author.initialize()
    author.enable()
    current = author.propose("database", "# Database\nUse the west database.")
    stable = author.propose("backups", "# Backups\nRun nightly backups for the west database.")
    author.propose("draft", "Read the pending east project.")
    for decision in (current, stable):
        reviewer.review(
            decision.revision, decision.content_hash, approve=True, reason="Reviewed", may_read=_allowed,
        )
    embedder = _CalibrationEmbedder()
    request = BuildRequest(provider="test", revision="fixture-v1", commit_root=None)
    calibrations = CalibrationRepository(TEST_DSN, tenant, actor="operator")

    def certify(generation_id: str) -> None:
        artifact = calibrations.calibrate(generation_id, _labels(), embedder)
        assert artifact.certified
        calibrations.publish(artifact.calibration_id)
    candidate = build_team_candidate(manager, embedder, request)
    assert candidate.state == "ready"
    assert candidate.sources == 2

    with pytest.raises(UnsafePromotion, match="calibration"):
        manager.promote(candidate.generation_id)
    certify(candidate.generation_id)
    manager.promote(candidate.generation_id)
    with GenerationStore(TEST_DSN, embedder.dim, tenant=tenant) as store:
        assert store.active_generation_id() == candidate.generation_id
        stale = build_team_candidate(manager, embedder, request)
        certify(stale.generation_id)
        reviewer.withdraw(current.revision, reason="Wrong environment", may_read=_allowed)
        assert author.status()["withdrawal_blocks_active_generation"] is True
        with pytest.raises(NoActiveGeneration):
            store.active_generation_id()
        with pytest.raises(UnsafePromotion, match="current decision inventory"):
            manager.promote(stale.generation_id)
        replacement = build_team_candidate(manager, embedder, request)
        assert replacement.sources == 1
        certify(replacement.generation_id)
        manager.promote(replacement.generation_id)
        assert author.status()["withdrawal_blocks_active_generation"] is False
        assert {chunk.source for chunk in store.iter_scoped_chunks(Scope())} == {
            decision_source(tenant, "backups"),
        }
        with pytest.raises(UnsafePromotion, match="current decision inventory"):
            manager.rollback()


@requires_db
def test_team_tables_apply_rls_to_a_nonprivileged_role(unprivileged_dsn: str) -> None:
    tenant = f"team-{uuid4().hex}"
    author = TeamDecisions(TEST_DSN, tenant, actor="author")
    author.initialize()
    proposal = author.propose("database", "An unpublished decision.")
    assert role_is_unprivileged(unprivileged_dsn)
    with psycopg.connect(unprivileged_dsn) as reader:
        reader.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        assert reader.execute("SELECT revision FROM recall_team_decisions").fetchall() == [(proposal.revision,)]
        reader.execute("SELECT set_config('recall.tenant_id', %s, false)", (f"team-{uuid4().hex}",))
        assert reader.execute("SELECT revision FROM recall_team_decisions").fetchall() == []


@requires_db
def test_two_reviews_of_sibling_revisions_cannot_both_win() -> None:
    tenant = f"team-{uuid4().hex}"
    author = TeamDecisions(TEST_DSN, tenant, actor="author")
    author.initialize()
    author.enable()
    first = author.propose("database", "West database")
    second = author.propose("database", "East database")

    def review(decision):
        reviewer = TeamDecisions(TEST_DSN, tenant, actor="reviewer")
        try:
            reviewer.review(decision.revision, decision.content_hash, approve=True, reason="Checked", may_read=_allowed)
        except DecisionError as exc:
            assert "predecessor changed" in str(exc)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(review, (first, second))) == [False, True]
    assert author.inventory()[0] == 1


def _team_config() -> dict[str, str]:
    return {
        "RECALL_TEAM_DECISIONS": "1",
        "RECALL_ENV": "production",
        "RECALL_TRANSPORT": "streamable-http",
        "RECALL_RATE_LIMIT_BACKEND": "redis",
        "RECALL_REDIS_URL": "redis://localhost:6379",
        "RECALL_OIDC_ISSUER": "https://identity.example",
        "RECALL_OIDC_AUDIENCE": "recall-team",
        "RECALL_OIDC_TENANTS": "notes",
        "RECALL_OIDC_SUBJECT_TENANTS": "author:notes,reviewer:notes",
        "RECALL_SOURCE_POLICY_FILE": "test-policy.json",
        "RECALL_AUTH_RESOURCE_URL": "https://recall.example/mcp",
    }


def test_team_tools_are_opt_in_and_displace_general_mutations() -> None:
    from recall_mcp.server import build_server
    from recall_mcp.settings import Settings

    def tools(env: dict[str, str]) -> set[str]:
        return {tool.name for tool in build_server(Settings.from_env(env))._tool_manager.list_tools()}

    assert "recall_team_decision" not in tools({})
    assert tools(_team_config()) == {"recall_search", "recall_evidence", "recall_team_decision"}
    with pytest.raises(ValueError, match="requires strict production PostgreSQL"):
        tools({**_team_config(), "RECALL_TRANSPORT": "stdio"})
    with pytest.raises(ValueError, match="requires strict production PostgreSQL"):
        tools({**_team_config(), "RECALL_OIDC_SUBJECT_TENANTS": "", "RECALL_OIDC_TRUST_TENANT_CLAIM": "1"})


def test_authenticated_reviewer_is_bound_to_issuer_subject_and_tenant(monkeypatch) -> None:
    from types import SimpleNamespace

    from recall_mcp import server_team
    from recall_mcp.auth import SCOPE_TEAM_REVIEW, SCOPE_WRITE, authorize

    claims = {"iss": "https://identity.example", "principal": "reviewer", "bound_tenants": ["notes"], "tenant": "notes"}
    monkeypatch.setattr(server_team, "get_access_token", lambda: SimpleNamespace(claims=claims))
    assert server_team._actor("notes") == 'oidc:["https://identity.example","reviewer"]'
    with pytest.raises(ToolError, match="no explicit subject binding"):
        server_team._actor("another-team")
    with pytest.raises(PermissionError):
        authorize([SCOPE_WRITE], claims, SCOPE_TEAM_REVIEW)
    assert authorize([SCOPE_TEAM_REVIEW], claims, SCOPE_TEAM_REVIEW) == "notes"


@requires_db
def test_withdrawing_the_served_predecessor_preserves_a_new_approval() -> None:
    tenant = f"team-{uuid4().hex}"
    author = TeamDecisions(TEST_DSN, tenant, actor="author")
    reviewer = TeamDecisions(TEST_DSN, tenant, actor="reviewer")
    author.initialize()
    author.enable()
    first = author.propose("database", "West database")
    reviewer.review(first.revision, first.content_hash, approve=True, reason="Checked", may_read=_allowed)
    second = author.propose("database", "East database", expected=first.revision)
    approved = reviewer.review(second.revision, second.content_hash, approve=True, reason="Checked", may_read=_allowed)
    reviewer.withdraw(first.revision, reason="West is unsafe", may_read=_allowed)
    assert reviewer.inventory() == (3, 1, (approved,))
