"""Characterisation of `generation_ingest`, pinned before it was split into steps.

A scripted generation manager stands in for the database, and each test reaches one branch no
other test reached: an empty upload, each source policy refusal, and a promotion refused after
the build. The values were observed on the unsplit function.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from psycopg import OperationalError

import recall.application.generation_promotion as generation_promotion
from recall.embeddings import HashingEmbedder
from recall.generations import NoActiveGeneration, UnsafePromotion
from recall.security_policy import AccessContext, SourceRule, SourceSecurityPolicy
from recall.supersession_hold import HeldSupersession
from recall_mcp import desktop_ingest

STORE = SimpleNamespace(tenant="team", _dsn="unused")
CONTEXT = AccessContext("writer", "team", purpose="indexing")
POLICY = SourceSecurityPolicy((SourceRule("uploads/team", purposes=frozenset({"indexing"})),))


class _Manager:
    certification_required = False

    def __init__(self, base: Any = None) -> None:
        self.base = base
        self.events: list[str] = []

    def tenant_ingest_lock(self) -> Any:
        return nullcontext()

    def servable_manifest(self) -> Any:
        if self.base is None:
            raise NoActiveGeneration("no active generation")
        return self.base

    def create(self, manifest: Any, _pipeline: Any, **_kwargs: Any) -> Any:
        self.events.append(f"create {manifest.corpus_version[:18]} {len(manifest.objects)}")
        return SimpleNamespace(generation_id="gen-new")

    def build(self, generation_id: str, *_args: Any, **_kwargs: Any) -> Any:
        self.events.append(f"build {generation_id}")
        return SimpleNamespace(objects=1, chunks=2)

    def validate(self, generation_id: str) -> None:
        self.events.append(f"validate {generation_id}")

    def held_supersessions(self) -> list[Any]:
        return []

    def superseded_ready_generations(self, keep: str, **_kwargs: Any) -> list[str]:
        return ["gen-old"]

    def abandon(self, generation_id: str, reason: str) -> None:
        self.events.append(f"abandon {generation_id}: {reason}")


def _job(tmp_path: Path, tenant: str = "team", files: bool = True) -> Path:
    job = tmp_path / "uploads" / tenant / "job-1"
    job.mkdir(parents=True)
    if files:
        (job / "note.md").write_text("an uploaded note", encoding="utf-8")
    return job


def _ingest(monkeypatch, job: Path, manager: _Manager, **kwargs: Any) -> str:
    monkeypatch.setattr(desktop_ingest, "GenerationManager", lambda *_a, **_k: manager)
    try:
        result = desktop_ingest.generation_ingest(
            STORE,  # type: ignore[arg-type]  # the manager is scripted, so no store is read
            HashingEmbedder(dim=64),
            str(job),
            "memory",
            env={},
            **kwargs,
        )
    except Exception as exc:  # noqa: BLE001 (the test reports whichever refusal was raised)
        return f"{type(exc).__name__}: {exc}"
    return result.message


def test_an_upload_with_no_files_is_refused_before_any_generation(monkeypatch, tmp_path) -> None:
    """red_proofs.toml#desktop-ingest-empty-upload-reaches-manager"""
    manager = _Manager()
    assert _ingest(monkeypatch, _job(tmp_path, files=False), manager) == (
        "ValueError: the staged upload contains no files"
    )
    assert manager.events == []


def test_policy_upload_outside_its_tenant_directory_is_refused(monkeypatch, tmp_path) -> None:
    """red_proofs.toml#desktop-ingest-policy-location-unchecked"""
    manager = _Manager()
    outcome = _ingest(
        monkeypatch, _job(tmp_path, tenant="other"), manager,
        security_policy=POLICY, security_context=CONTEXT,
    )
    assert outcome == "IndexPreflightError: invalid policy-protected upload location"
    assert manager.events == []


def test_policy_upload_whose_paths_cannot_be_named_is_refused(monkeypatch, tmp_path) -> None:
    """red_proofs.toml#desktop-ingest-namespace-error-escapes"""

    def unnamed(*_args: Any, **_kwargs: Any) -> dict[str, str]:
        raise ValueError("outside the root")

    monkeypatch.setattr(desktop_ingest, "manifest_relative_paths", unnamed)
    outcome = _ingest(
        monkeypatch, _job(tmp_path), _Manager(), security_policy=POLICY, security_context=CONTEXT
    )
    assert outcome == "IndexPreflightError: upload requires a compatible source policy namespace"


def test_policy_upload_over_another_policy_root_is_refused(monkeypatch, tmp_path) -> None:
    """red_proofs.toml#desktop-ingest-foreign-policy-root-accepted"""
    monkeypatch.setattr(desktop_ingest, "manifest_relative_paths", lambda *_a, **_k: {})
    manager = _Manager(SimpleNamespace(objects=(), corpus_version="desktop-policy-v2-elsewhere-1"))
    outcome = _ingest(
        monkeypatch, _job(tmp_path), manager, security_policy=POLICY, security_context=CONTEXT
    )
    assert outcome == "IndexPreflightError: upload would change existing source identities"
    assert manager.events == []


def test_policy_upload_without_an_access_context_is_refused(monkeypatch, tmp_path) -> None:
    """red_proofs.toml#desktop-ingest-missing-context-admitted"""
    manager = _Manager()
    outcome = _ingest(monkeypatch, _job(tmp_path), manager, security_policy=POLICY)
    assert outcome == "IndexPreflightError: upload is outside the source security policy"
    assert manager.events == []


def test_refused_promotion_leaves_the_build_ready_and_says_why(monkeypatch, tmp_path) -> None:
    """red_proofs.toml#desktop-ingest-unsafe-promotion-fails-upload"""

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise UnsafePromotion("the compiled graph did not build")

    monkeypatch.setattr(generation_promotion, "promote", refuse)
    manager = _Manager()
    assert _ingest(monkeypatch, _job(tmp_path), manager) == (
        "Indexed 2 chunk(s) from 1 file(s) into generation gen-new, built and validated but not "
        "live. It carries forward everything previously uploaded; 1 superseded build(s) "
        "released. the compiled graph did not build"
    )
    assert manager.events == [
        "create desktop-026ab639c2 1",
        "build gen-new",
        "validate gen-new",
        "abandon gen-old: superseded by a later desktop upload",
    ]


def test_held_diagnostics_failure_does_not_block_activation(monkeypatch, tmp_path) -> None:
    """See `red_proofs.toml#desktop-ingest-held-diagnostics-block-activation`."""
    def unreadable_catalog() -> list[Any]:
        raise OperationalError("held catalog read failed")

    def promote(manager: _Manager, generation_id: str, _embedder: Any) -> None:
        manager.events.append(f"promote {generation_id}")

    manager = _Manager()
    monkeypatch.setattr(manager, "held_supersessions", unreadable_catalog)
    monkeypatch.setattr(generation_promotion, "promote", promote)

    outcome = _ingest(monkeypatch, _job(tmp_path), manager)

    assert "promote gen-new" in manager.events, outcome
    assert outcome.startswith("Built and activated generation gen-new")
    assert "diagnostics unavailable" in outcome.lower()


@pytest.mark.parametrize(
    ("promotion_refused", "receipt_status"),
    [
        pytest.param(False, "Built and activated generation gen-new", id="activated"),
        pytest.param(True, "built and validated but not live", id="activation-refused"),
    ],
)
def test_held_receipt_excludes_released_builds(
    monkeypatch, tmp_path, promotion_refused: bool, receipt_status: str,
) -> None:
    manager = _Manager()
    retained = HeldSupersession("retained.md", "retained.md", ("target.md",))
    superseded = HeldSupersession("superseded.md", "superseded.md", ("target.md",))

    def held_supersessions() -> list[HeldSupersession]:
        if any(event.startswith("abandon gen-old:") for event in manager.events):
            return [retained]
        return [retained, superseded]

    def promote(*_args: Any, **_kwargs: Any) -> None:
        if promotion_refused:
            raise UnsafePromotion("the compiled graph did not build")

    monkeypatch.setattr(manager, "held_supersessions", held_supersessions)
    monkeypatch.setattr(generation_promotion, "promote", promote)

    outcome = _ingest(monkeypatch, _job(tmp_path), manager)

    assert receipt_status in outcome
    assert " 1 source(s) declare supersedes and wait for a person's approval" in outcome
