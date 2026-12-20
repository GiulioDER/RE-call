"""Immutable identities for retrieval pipelines, corpora, and index generations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from recall.digests import is_sha256_hex as is_sha256_hex
from recall.generation_binding import store_generation_id as store_generation_id
from recall.generation_lifecycle import (
    GenerationState,  # noqa: F401 (re-exported: the state's home before recall.generation_lifecycle)
)
from recall.manifest_types import (
    MANIFEST_SCHEMA_VERSION as MANIFEST_SCHEMA_VERSION,
    IndexManifestV1 as IndexManifestV1,
    ManifestObjectV1 as ManifestObjectV1,
    _sha256,
)
from recall.identity_json import (
    FrozenJson as FrozenJson,
    JsonPrimitive as JsonPrimitive,
    LineageError as LineageError,
    _freeze_json,
    _thaw_json,
    canonical_json as canonical_json,
    canonical_sha256 as canonical_sha256,
)


PIPELINE_SCHEMA_VERSION = 1
DEFAULT_FTS_CONFIGURATION: Mapping[str, FrozenJson] = MappingProxyType(
    {"language": "english", "schema_version": 1}
)


#: The context identity of a raw generation. `EmbedderIdentity.to_dict` omits both when they
#: hold these values, which keeps every raw pipeline fingerprint as it was; the field defaults,
#: that omission test and `from_dict` must agree, so all three read these names.
DEFAULT_CONTEXT_MODE = "none"
DEFAULT_CONTEXT_VERSION = "raw-v1"


class UnverifiedPipelineError(LineageError):
    """Production was asked to use an embedder without immutable provenance."""


@dataclass(frozen=True)
class EmbedderIdentity:
    """One provider artifact at one immutable revision and vector width."""

    provider: str
    model: str
    dimension: int
    revision: str | None = None
    artifact_digest: str | None = None
    unverified_reason: str | None = None
    #: Registered profile identity, when the runtime embedder carries one. Legacy identities omit it.
    profile_id: str | None = None
    #: Fingerprint of the complete runtime profile, including provider grouping limits.
    profile_fingerprint: str | None = None
    #: Context identity is optional for backward compatible raw generations. A contextual profile
    #: records both values so a generation cannot reuse a raw pipeline fingerprint accidentally.
    context_mode: str = DEFAULT_CONTEXT_MODE
    context_version: str = DEFAULT_CONTEXT_VERSION
    #: Whether a provider's API produced these vectors rather than a local artifact tree.
    #:
    #: ⛔ **Deliberately absent from `to_dict`, and therefore from the fingerprint.** Adding a field
    #: to the serialized shape re-partitions every pipeline identity in existence, which would hand
    #: each live corpus a new `pipeline_fingerprint` and strand it from its own calibration history
    #: the moment this shipped. Default serialization therefore continues to omit this flag;
    #: the fingerprint always uses that default. Storage retains the classification separately
    #: so a hosted identity without a profile or unverified reason can be reloaded for a build.
    #:
    #: `PipelineIdentity.to_dict(for_storage=True)` adds the flag only to the stored record.
    #: Known registered hosted profiles also recover it when reading older records. A default
    #: fingerprint payload alone need not retain it; generation persistence uses the storage form.
    #: `production_admissible` remains the creation gate for a freshly built pipeline.
    hosted: bool = False

    def __post_init__(self) -> None:
        if not self.provider.strip() or not self.model.strip():
            raise LineageError("embedder provider and model must be non-empty")
        if self.dimension < 1:
            raise LineageError("embedder dimension must be positive")
        if self.profile_id is not None and not self.profile_id.strip():
            raise LineageError("profile_id must be non-empty when supplied")
        if self.profile_fingerprint is not None and not self.profile_fingerprint.strip():
            raise LineageError("profile_fingerprint must be non-empty when supplied")
        if not self.context_mode.strip() or not self.context_version.strip():
            raise LineageError("context mode and context version must be non-empty")
        if self.artifact_digest is not None:
            object.__setattr__(
                self,
                "artifact_digest",
                _sha256(self.artifact_digest, field_name="artifact_digest"),
            )
        immutable = bool(self.revision or self.artifact_digest)
        if immutable and self.unverified_reason is not None:
            raise LineageError("an immutable embedder identity cannot also be marked unverified")
        # ⛔ A hosted endpoint cannot pin an artifact, so claiming both is incoherent provenance.
        # `RegisteredProfile.__post_init__` already refuses this for the profile; refusing it here
        # too closes the hand-built path, which is the one a caller reaches by passing flags.
        if self.hosted and self.artifact_digest is not None:
            raise LineageError(
                "a hosted embedder identity cannot pin an artifact digest: the provider serves "
                "weights it may replace behind this model name, so the digest would be a claim "
                "nothing can check"
            )
        if self.hosted and self.revision is not None:
            raise LineageError(
                "a hosted embedder identity cannot pin a revision: provider release names "
                "do not attest immutable model bytes"
            )
        # A hosted identity is exempt, and the exemption is the point of this field. It is not
        # missing a reason: its reason is permanent and structural rather than a developer's
        # shortcut, and demanding `unverified_reason` here forced every hosted caller to describe
        # itself as a development build in order to run at all.
        if not immutable and not self.unverified_reason and not self.hosted:
            raise LineageError(
                "embedder identity needs an immutable revision or artifact digest; "
                "development-only identities must state unverified_reason explicitly"
            )

    @property
    def verified(self) -> bool:
        """Whether the exact BYTES behind this identity are pinned.

        Unchanged by the hosted work, deliberately. A hosted endpoint can never be `verified`, and
        making it so would be the false-immutability trap the registry already refuses: a pinned
        digest or revision for a model the provider can replace records a verification that never
        happened. Every existing caller asking "is this pinned?" keeps its answer.
        """
        return bool(self.revision or self.artifact_digest)

    @property
    def production_admissible(self) -> bool:
        """Whether this identity may back a PRODUCTION generation. A build-time question.

        🔑 **The distinction this property exists to draw: "pinned" and "admissible" are different
        claims, not two grades of one claim.** Conflating them made hosted embedders permanently
        unusable in production, because `verified` is false for them and always will be, so the
        only way to run a hosted corpus was `RECALL_ENV=development`. That is a workaround with no
        retiring condition, which is exactly the shape that outlives its problem silently: it also
        redirects the CLI to the legacy `chunks` table, so a corpus could be indexed and served
        from two different tables with nothing reporting the split.

        A hosted identity is admissible because provider, model and width ARE its identity, and
        they are recorded. It is not pinned, `verified` still says so, and the lineage record still
        carries `verified: false`. Nothing is claimed here that cannot be checked.
        """
        return self.verified or self.hosted

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "provider": self.provider,
            "model": self.model,
            "revision": self.revision,
            "artifact_digest": self.artifact_digest,
            "dimension": self.dimension,
            "verified": self.verified,
            "unverified_reason": self.unverified_reason,
        }
        # Omitting the default values preserves the serialized shape and fingerprint of existing
        # raw generations. Contextual generations carry explicit identity so they cannot collide
        # with those older records.
        if self.profile_id is not None:
            payload["profile_id"] = self.profile_id
        if self.profile_fingerprint is not None:
            payload["profile_fingerprint"] = self.profile_fingerprint
        if (
            self.context_mode != DEFAULT_CONTEXT_MODE
            or self.context_version != DEFAULT_CONTEXT_VERSION
        ):
            payload["context_mode"] = self.context_mode
            payload["context_version"] = self.context_version
        return payload


@dataclass(frozen=True)
class ChunkerIdentity:
    """One chunking algorithm with a versioned, deeply immutable configuration."""

    algorithm: str
    schema_version: int
    configuration: Mapping[str, FrozenJson] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.algorithm.strip():
            raise LineageError("chunker algorithm must be non-empty")
        if self.schema_version < 1:
            raise LineageError("chunker schema_version must be positive")
        frozen = _freeze_json(self.configuration, path="$.chunker.configuration")
        if not isinstance(frozen, Mapping):  # pragma: no cover, Mapping input guarantees this
            raise LineageError("chunker configuration must be an object")
        object.__setattr__(self, "configuration", frozen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "schema_version": self.schema_version,
            "configuration": _thaw_json(self.configuration),
        }


@dataclass(frozen=True)
class PipelineIdentity:
    """Every input that can change chunks, embeddings, or sparse retrieval semantics."""

    embedder: EmbedderIdentity
    chunker: ChunkerIdentity
    fts_configuration: Mapping[str, FrozenJson] = field(
        default_factory=lambda: DEFAULT_FTS_CONFIGURATION
    )
    schema_version: int = PIPELINE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version < 1:
            raise LineageError("pipeline schema_version must be positive")
        frozen = _freeze_json(self.fts_configuration, path="$.fts_configuration")
        if not isinstance(frozen, Mapping):  # pragma: no cover, Mapping input guarantees this
            raise LineageError("FTS configuration must be an object")
        object.__setattr__(self, "fts_configuration", frozen)

    @property
    def verified(self) -> bool:
        return self.embedder.verified

    @property
    def production_admissible(self) -> bool:
        """See `EmbedderIdentity.production_admissible`. A build-time question, not a stored fact."""
        return self.embedder.production_admissible

    @property
    def fingerprint(self) -> str:
        return canonical_sha256(self.to_dict())

    def require_production_identity(self) -> None:
        if not self.production_admissible:
            raise UnverifiedPipelineError(
                "production generation builds require an immutable embedder revision or "
                "artifact digest, or a hosted provider endpoint"
            )

    def to_dict(self, *, for_storage: bool = False) -> dict[str, Any]:
        """Keep fingerprint bytes stable; storage also retains hosted classification for reload."""
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "embedder": self.embedder.to_dict(),
            "chunker": self.chunker.to_dict(),
            "fts_configuration": _thaw_json(self.fts_configuration),
        }
        if for_storage and self.embedder.hosted:
            payload["embedder"]["hosted"] = True
        return payload

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PipelineIdentity":
        embedder = value.get("embedder")
        chunker = value.get("chunker")
        if not isinstance(embedder, Mapping) or not isinstance(chunker, Mapping):
            raise LineageError("pipeline embedder and chunker must be objects")
        chunker_configuration = chunker.get("configuration")
        if not isinstance(chunker_configuration, Mapping):
            chunker_configuration = {}
        fts_configuration = value.get("fts_configuration")
        if not isinstance(fts_configuration, Mapping):
            fts_configuration = DEFAULT_FTS_CONFIGURATION
        profile_id = str(embedder["profile_id"]) if embedder.get("profile_id") else None
        revision = str(embedder["revision"]) if embedder.get("revision") else None
        artifact_digest = (
            str(embedder["artifact_digest"]) if embedder.get("artifact_digest") else None
        )
        hosted = bool(embedder.get("hosted", False))
        if not hosted and profile_id and not revision and not artifact_digest:
            # `hosted` is a build-time fact and is intentionally absent from the serialized
            # fingerprint, so old records cannot carry it back through JSON. A known registered
            # hosted profile is nevertheless enough to reconstruct the admissibility decision.
            # Unknown profiles keep the old strict failure below rather than gaining an implicit
            # exemption from the immutable identity requirement.
            try:
                from recall.embedding_registry import registered_profile

                hosted = registered_profile(profile_id).hosted
            except ValueError:
                hosted = False
        return cls(
            schema_version=int(value.get("schema_version", PIPELINE_SCHEMA_VERSION)),
            embedder=EmbedderIdentity(
                provider=str(embedder.get("provider", "")),
                model=str(embedder.get("model", "")),
                revision=revision,
                artifact_digest=artifact_digest,
                dimension=int(embedder.get("dimension", 0)),
                unverified_reason=(
                    str(embedder["unverified_reason"])
                    if embedder.get("unverified_reason")
                    else None
                ),
                profile_id=profile_id,
                profile_fingerprint=(
                    str(embedder["profile_fingerprint"])
                    if embedder.get("profile_fingerprint")
                    else None
                ),
                context_mode=str(embedder.get("context_mode", DEFAULT_CONTEXT_MODE)),
                context_version=str(embedder.get("context_version", DEFAULT_CONTEXT_VERSION)),
                hosted=hosted,
            ),
            chunker=ChunkerIdentity(
                algorithm=str(chunker.get("algorithm", "")),
                schema_version=int(chunker.get("schema_version", 0)),
                configuration=chunker_configuration,
            ),
            fts_configuration=fts_configuration,
        )
