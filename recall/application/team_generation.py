"""Build a normal generation from a snapshot of the approved decision inventory."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from recall.application.generation_build import BuildRequest, build_generation
from recall.embeddings import embedder_is_hosted
from recall.manifest_types import IndexManifestV1, ManifestObjectV1
from recall.object_readers import VerifiedObject
from recall.team_decisions import DecisionError, TeamDecisions, decision_source

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.generation_types import ValidationResult
    from recall.generations import GenerationManager
    from recall.security_policy import AccessContext, SourceSecurityPolicy


class _DecisionReader:
    def __init__(self, content: dict[str, bytes]) -> None:
        self._content = content

    def fetch(self, entry: ManifestObjectV1) -> VerifiedObject:
        data = self._content[entry.version_id]
        if len(data) != entry.size or hashlib.sha256(data).hexdigest() != entry.sha256:
            raise DecisionError("a decision did not match its stored content digest")
        return VerifiedObject(entry, data)

    def verify(self, manifest: IndexManifestV1) -> tuple[VerifiedObject, ...]:
        return tuple(self.fetch(entry) for entry in manifest.objects)


def build_team_candidate(
    manager: GenerationManager,
    embedder: Embedder,
    request: BuildRequest,
    *,
    security_policy: SourceSecurityPolicy | None = None,
    security_context: AccessContext | None = None,
) -> ValidationResult:
    if embedder_is_hosted(embedder):
        raise DecisionError("reviewed decision builds require a local embedder")
    service = TeamDecisions(manager.dsn, manager.tenant_id, actor=manager.actor)
    version, withdrawal, decisions = service.inventory()
    content = {decision.revision: decision.content.encode("utf-8") for decision in decisions}
    manifest = IndexManifestV1(manager.tenant_id, f"reviewed-decisions-{version}", tuple(
        ManifestObjectV1(
            decision_source(manager.tenant_id, decision.decision_key), decision.revision,
            "text/markdown", len(content[decision.revision]), decision.content_hash,
        )
        for decision in decisions
    ))
    stats = build_generation(
        manager, manifest, _DecisionReader(content), embedder, request,
        security_policy=security_policy, security_context=security_context,
    )
    validated = manager.validate(stats.generation_id)
    try:
        if validated.sources != len(decisions):
            raise DecisionError("the candidate could not index every approved source; check policy and erasure")
        service.register_candidate(manager.get(stats.generation_id), version, withdrawal)
    except DecisionError:
        manager.abandon(stats.generation_id, "candidate did not match the reviewed inventory")
        raise
    return validated
