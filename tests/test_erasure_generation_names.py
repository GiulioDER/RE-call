"""`recall forget` and `recall withdraw` on the generation route accept the names RE-call prints.

`recall provenance current` and a search hit name a memo by its root-relative `file`, while a
generation stores it by its URI. The preview and the erasure must resolve a name the same way: a
preview that calls the memo a typo, or a `--yes` that erases it and then says it was NOT erased,
tells an operator that nothing happened when it did or will.

Invariants:
- G1 the name `recall provenance current` prints previews as found, and `--yes` erases the memo
  and does not report it unseen.
- G2 a name two memos share is refused by the preview and by `--yes`, and nothing is deleted.
- G3 with a source policy, the preview refuses a relative name whose memo carries no verified
  identity, as `--yes` does.

Runs on the checkout's own test database, under a fresh tenant.

Red proof: red_proofs.toml#generation-erasure-matches-stored-uri-only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import psycopg
import pytest

from recall.fact_ledger import PostgresFactLedger
from recall.generations import GenerationManager
from recall.lineage import IndexManifestV1, ManifestObjectV1
from recall.manifest import S3Allowlist, S3ObjectReader
from recall.provenance_cards import PostgresEvidenceCardStore
from recall.provenance_controller import FactApplicationRequest, ProvenanceController
from recall.types import AtomicFact
from tests.conftest import TEST_DSN, requires_db
from tests.fact_fixtures import NOW, evidence_card
from tests.lite_cli_support import _offline, run_cli  # noqa: F401  # _offline: autouse fixture
from tests.test_generations import _S3, _Embedder, _pipeline, _ready, manager  # noqa: F401  # manager: fixture

BODY = b"---\nstatus: current\n---\nThe API rate limit is 100 requests per minute."
RATE = AtomicFact(namespace="memory", subject="api", predicate="rate_limit", object="100")

pytestmark = requires_db


def _promote(manager: GenerationManager, folder: str) -> str:  # noqa: F811  # takes the fixture's value
    """Serve a generation holding `<folder>/memo.md` alone, and return the memo's stored URI."""
    key = f"corpora/{manager.tenant_id}/{folder}/memo.md"
    memo = ManifestObjectV1(
        f"s3://approved/{key}", "v1", "text/markdown", len(BODY), hashlib.sha256(BODY).hexdigest()
    )
    reader = S3ObjectReader(_S3({("approved", key, "v1"): BODY}), S3Allowlist.parse("approved/corpora/"))
    manifest = IndexManifestV1(manager.tenant_id, "corpus-v1", (memo,))
    manager.promote(_ready(manager, manifest, _pipeline("model-a"), reader, _Embedder(1)), unsafe_development=True)
    return memo.uri


def _rows(tenant: str, table: str, columns: str) -> list[tuple[str, ...]]:
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
        return conn.execute(
            f"SELECT DISTINCT {columns} FROM {table} WHERE tenant_id = %s ORDER BY 1", (tenant,)
        ).fetchall()


def _apply(tenant: str) -> None:
    """Apply `RATE` with one card citing the tenant's one chunk by its root-relative `file`."""
    [(chunk, file, generation)] = _rows(tenant, "recall_chunks_v1", "chunk_id, metadata->>'file', generation_id")
    card = evidence_card(RATE, tenant=tenant, generation=generation, chunk=chunk, source=file)
    cards = PostgresEvidenceCardStore(TEST_DSN, tenant_id=tenant)
    cards.put((card,))
    ProvenanceController(
        tenant_id=tenant, generation_id=generation, cards=cards,
        ledger=PostgresFactLedger(TEST_DSN, tenant_id=tenant),
        source_digest_for=lambda _card: "digest", now=lambda: NOW, writer="generation-names-test",
    ).apply_fact(FactApplicationRequest(RATE, (card.card_id,), "r1"))


@pytest.fixture
def cli(manager: GenerationManager, monkeypatch: pytest.MonkeyPatch) -> list[str]:  # noqa: F811  # the parameter is the fixture imported above
    """The CLI's global arguments for the tenant, on the generation route."""
    monkeypatch.setenv("RECALL_INDEX_MODE", "generation")
    return ["--dsn", TEST_DSN, "--tenant", manager.tenant_id, "--embedder", "hashing"]


@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_g1_the_name_provenance_prints_previews_as_found(
    manager: GenerationManager, cli: list[str], command: str  # noqa: F811  # the parameter is the fixture imported above
) -> None:
    """Red proof: red_proofs.toml#generation-erasure-matches-stored-uri-only."""
    uri = _promote(manager, "a")
    _apply(manager.tenant_id)
    listing = run_cli([*cli, "provenance", "current"])
    assert '"memo.md"' in listing and uri not in listing, listing

    out = run_cli([*cli, command, "memo.md"])
    assert f"DRY RUN: would {command} 1 source(s): memo.md" in out, out
    assert "NOT erased" not in out, out
    assert _rows(manager.tenant_id, "recall_chunks_v1", "source_uri") == [(uri,)], "the preview deleted the memo"


@pytest.mark.parametrize("command", ["forget", "withdraw"])
def test_g1_an_erasure_by_that_name_is_not_reported_as_not_erased(
    manager: GenerationManager, cli: list[str], command: str  # noqa: F811  # the parameter is the fixture imported above
) -> None:
    """Red proof: red_proofs.toml#generation-erasure-matches-stored-uri-only."""
    uri = _promote(manager, "a")
    out = run_cli([*cli, command, "memo.md", "--yes"])
    assert _rows(manager.tenant_id, "recall_chunks_v1", "source_uri") == [], out
    assert _rows(manager.tenant_id, "recall_source_tombstones", "source_uri") == [(uri,)], out
    assert "1 chunk(s) from 1 source(s)" in out, out
    assert "NOT erased" not in out, out


@pytest.mark.parametrize(("command", "verb"), [("forget", "forgot"), ("withdraw", "withdrew")])
def test_generation_erasure_reports_cleanup_failure(
    manager: GenerationManager, cli: list[str], monkeypatch: pytest.MonkeyPatch, command: str, verb: str,  # noqa: F811  # takes the manager fixture
) -> None:
    """red_proofs.toml#cli-erasure-partial-receipt-exit"""
    from recall import memory_lifecycle

    for name in ("RECALL_SOURCE_POLICY_FILE", "RECALL_COMPILED_GRAPH_ARTIFACT_ROOT",
                 "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT"):
        monkeypatch.delenv(name, raising=False)

    clean_uri = _promote(manager, "a")
    clean = run_cli([*cli, command, clean_uri, "--yes"])
    assert clean.strip() == f"{verb} 1 chunk(s) from 1 source(s).", clean

    uri = _promote(manager, "b")

    def fail_cleanup(*_args: object) -> int:
        raise OSError("synthetic staged upload cleanup failure")

    monkeypatch.setattr(memory_lifecycle, "delete_staged_sources", fail_cleanup)
    out = run_cli([*cli, command, uri, "--yes"])
    assert out.startswith(f"{verb} 1 chunk(s) from 1 source(s)."), out
    assert "staged upload cleanup failed" in out, out
    assert _rows(manager.tenant_id, "recall_chunks_v1", "source_uri") == [], out
    assert _rows(manager.tenant_id, "recall_source_tombstones", "source_uri") == [(clean_uri,), (uri,)], out
    assert out.endswith("\nEXIT: 1"), out


@pytest.mark.parametrize("flags", [[], ["--yes"]], ids=["preview", "yes"])
def test_g2_a_name_two_memos_share_is_refused(
    manager: GenerationManager, cli: list[str], flags: list[str]  # noqa: F811  # the parameter is the fixture imported above
) -> None:
    """Red proof: red_proofs.toml#generation-erasure-matches-stored-uri-only (the preview case)."""
    uris = [_promote(manager, "a"), _promote(manager, "b")]
    out = run_cli([*cli, "forget", "memo.md", *flags])
    assert "EXIT: forget: source 'memo.md' is ambiguous" in out, out
    assert all(uri in out for uri in uris), out
    assert _rows(manager.tenant_id, "recall_chunks_v1", "source_uri") == [(uri,) for uri in uris]


@pytest.mark.parametrize("flags", [[], ["--yes"]], ids=["preview", "yes"])
def test_g3_the_policy_refuses_a_relative_name_with_no_verified_identity(
    manager: GenerationManager, cli: list[str], flags: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811  # the parameter is the fixture imported above
) -> None:
    """Red proof: red_proofs.toml#generation-erasure-matches-stored-uri-only (the preview case)."""
    uri = _promote(manager, "a")
    policy = tmp_path / "policy.json"
    rule = {"prefix": "memo.md", "purposes": ["erasure"], "principals": [], "redactions": []}
    policy.write_text(json.dumps({"default_deny": True, "rules": [rule]}), encoding="utf-8")
    monkeypatch.setenv("RECALL_SOURCE_POLICY_FILE", str(policy))
    monkeypatch.setenv("RECALL_PRINCIPAL", "alice")
    out = run_cli([*cli, "forget", "memo.md", *flags])
    assert "EXIT: forget: source identity must be verified before erasure" in out, out
    assert _rows(manager.tenant_id, "recall_chunks_v1", "source_uri") == [(uri,)]
