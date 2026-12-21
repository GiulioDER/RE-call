"""Build embedders from the shared registry of profile specifications."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from recall.embedding_core import _log, Embedder, EmbeddingProfile, _package_version
from recall.embedding_profiles import (
    CONTEXT_POLICY_VERSION as CONTEXT_POLICY_VERSION,
    HOSTED_BACKENDS as HOSTED_BACKENDS,
    PROFILE_SPECS,
    Backend as Backend,
    ContextMode as ContextMode,
    ProfileSpec,
    _unique_profiles as _unique_profiles,
    RejectionRecord as RejectionRecord,
    context_version_for as context_version_for,
)
from recall.embedding_providers.local import FastEmbedEmbedder, Qwen3EmbeddingEmbedder
from recall.embedding_providers.openai_compat import OpenAICompatEmbedder
from recall.embedding_providers.voyage import (
    VOYAGE_CONTEXT_MAX_CHARS,
    VOYAGE_CONTEXT_MAX_CHUNKS,
    VOYAGE_CONTEXT_MAX_INPUTS,
    VOYAGE_CONTEXT_WINDOW_TOKENS,
    VoyageContextualizedEmbedder,
    VoyageEmbedder,
    _voyage_parallel_requests as _voyage_parallel_requests,
    _voyage_timeout as _voyage_timeout,
)


@dataclass(frozen=True)
class RegisteredProfile(ProfileSpec):
    """A profile specification that can build its configured provider."""

    def build(
        self,
        *,
        artifact_path: str | Path | None = None,
        artifact_digest: str | None = None,
        api_key: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> Embedder:
        """Construct this profile's embedder, local or hosted.

        The single construction site for a registered profile. It exists so that the identity
        the runtime carries and the identity the registry declares are the same object rather
        than two builds of the same fields: `make_embedder` parses environment variables and
        delegates here, and nothing else assembles an `EmbeddingProfile` for a registered ID.

        For a LOCAL backend, offline is not optional: the digest is verified against the artifact
        tree before any model loads, and the backend is told to refuse a network fetch.

        For a HOSTED backend there is no artifact and no offline mode, so the guarantee is a
        narrower one and worth naming exactly. What this path still gives is that the identity the
        runtime carries is the identity the registry declared (the profile id, the width, the
        context version and the encoder modes), so a generation and a calibration registered under
        that id can be matched against the running process. What it cannot give is any evidence
        about WHICH weights answered, which is why `recall.readiness` refuses to certify one.

        The returned embedder always carries the identity. An earlier attempt at this feature
        built the identity here, validated it, and then dropped it on the floor because the hosted
        classes took no ``identity`` parameter; every consumer silently fell back to
        `legacy_embedding_profile`, the profile id reverted to ``voyage:voyage-code-3``, and the
        readiness check comparing it against the active generation could never match. The
        assertion below is what makes that failure loud instead of decorative.
        """
        if self.hosted:
            if artifact_path is not None or artifact_digest is not None:
                raise ValueError(
                    f"profile {self.profile_id!r} is hosted; it takes an api_key, not an "
                    "artifact path or digest"
                )
        elif not artifact_path or not artifact_digest:
            raise ValueError(
                f"profile {self.profile_id!r} is local and needs both an artifact path and an "
                "artifact digest"
            )
        if self.hosted and env is not None and not api_key:
            api_key = env.get(self.api_key_env)
            if not api_key:
                raise ValueError(f"profile {self.profile_id!r} requires {self.api_key_env}")
        identity = self.identity(
            artifact_digest=artifact_digest,
            dependencies=((self._dependency, _package_version(self._dependency)),),
        )
        embedder = self._construct(identity, artifact_path, api_key, env)
        # Not defensive programming: this is the single defect that made the previous attempt
        # decorative, and a class that silently drops the identity fails here rather than three
        # subsystems away when a generation refuses to match.
        #
        # Compared by `profile_id`, NOT by object identity. `FastEmbedEmbedder` legitimately
        # replaces the identity with an enriched copy (`_with_provider_dependency` folds the
        # resolved ONNX providers into `dependencies`), so an `is` check would refuse the one
        # backend that has always done this correctly. The id is what the defect destroyed and
        # what every downstream consumer matches on.
        built = getattr(embedder, "profile", None)
        if not isinstance(built, EmbeddingProfile) or built.profile_id != self.profile_id:
            raise AssertionError(
                f"{type(embedder).__name__} did not carry the identity {self.profile_id!r} "
                "built for it; every downstream consumer would fall back to a legacy profile"
            )
        return embedder

    def _construct(
        self,
        identity: EmbeddingProfile,
        artifact_path: str | Path | None,
        api_key: str | None,
        env: Mapping[str, str] | None,
    ) -> Embedder:
        if self.backend == "fastembed":
            return FastEmbedEmbedder(
                cache_dir=artifact_path,
                artifact_sha256=identity.artifact_digest,
                require_local=True,
                identity=identity,
                env=env,
            )
        if self.backend == "qwen3":
            # `build` refuses a local profile with no artifact path before reaching here; the
            # assert states that for the type checker rather than widening the constructor.
            assert artifact_path is not None
            return Qwen3EmbeddingEmbedder(
                artifact_path, identity.artifact_digest, identity=identity, env=env
            )
        if self.backend == "voyage":
            return VoyageEmbedder(
                api_key=api_key,
                identity=identity,
                max_parallel_requests=_voyage_parallel_requests(env),
                timeout=_voyage_timeout(env),
            )
        if self.backend == "voyage-context":
            return VoyageContextualizedEmbedder(
                api_key=api_key,
                output_dimension=self.output_dimensions or self.dimension,
                max_request_inputs=self.request_limit_inputs or VOYAGE_CONTEXT_MAX_INPUTS,
                max_request_chunks=self.request_limit_chunks or VOYAGE_CONTEXT_MAX_CHUNKS,
                max_request_chars=self.request_limit_chars or VOYAGE_CONTEXT_MAX_CHARS,
                max_request_tokens=self.request_limit_tokens or VOYAGE_CONTEXT_WINDOW_TOKENS,
                timeout=_voyage_timeout(env),
                identity=identity,
                max_parallel_requests=_voyage_parallel_requests(env),
            )
        if self.backend == "voyage-multimodal":
            from recall.multimodal import VoyageMultimodalEmbedder

            return VoyageMultimodalEmbedder(
                api_key=api_key,
                identity=identity,
                timeout=_voyage_timeout(env),
                max_parallel_requests=_voyage_parallel_requests(env),
            )
        # Not checked at registration: __post_init__ only refuses a base_url on a local profile.
        # Every registered openai-compat profile declares one, and this assert is the only
        # thing that fails if one does not.
        assert self.base_url is not None
        return OpenAICompatEmbedder(
            api_key=api_key,
            base_url=self.base_url,
            dimensions=self.output_dimensions,
            name_prefix=self.name_prefix,
            identity=identity,
        )

    @property
    def _dependency(self) -> str:
        """The package whose version is key material for this profile's vectors.

        Folded into the identity's `dependencies`, so an upgrade re-partitions the embedding
        cache. For a hosted backend this names the CLIENT library, which is weaker than it looks:
        the client does not determine the vector, the provider does, and the provider is free to
        change it without changing anything recorded here. Stated rather than papered over,
        because it is the same gap `HOSTED_UNVERIFIED_DIGEST` exists to declare.
        """
        return {
            "fastembed": "fastembed",
            "qwen3": "sentence-transformers",
            "voyage": "voyageai",
            "voyage-context": "voyageai",
            "voyage-multimodal": "voyageai",
            "openai-compat": "openai",
        }[self.backend]


REGISTERED_PROFILES: Mapping[str, RegisteredProfile] = MappingProxyType(
    {
        name: RegisteredProfile(**{field.name: getattr(spec, field.name) for field in fields(ProfileSpec)})
        for name, spec in PROFILE_SPECS.items()
    }
)


def registered_profile_ids() -> tuple[str, ...]:
    return tuple(REGISTERED_PROFILES)


def registered_profile(profile_id: str) -> RegisteredProfile:
    """Look one up, refusing an unknown ID rather than defaulting it."""
    try:
        return REGISTERED_PROFILES[profile_id]
    except KeyError:
        raise ValueError(
            f"unknown embedding profile: {profile_id!r} "
            f"(registered: {', '.join(REGISTERED_PROFILES)})"
        ) from None


def find_registered_profile(profile_id: str) -> RegisteredProfile | None:
    """Look one up without refusing. For paths that must tolerate a legacy embedder."""
    return REGISTERED_PROFILES.get(profile_id)


def resolve_registered_embedder(
    profile_id: str,
    env: Mapping[str, str] | None = None,
    *,
    shadow: bool = False,
) -> Embedder:
    """Build one registered profile from its operator supplied artifact settings.

    The registry owns the profile identity and the profile class owns artifact construction. This
    small environment adapter is shared by the CLI and MCP boundaries so a profile cannot resolve
    differently merely because the caller is local or remote. Shadow builds may use the explicitly
    mapped shadow artifact variables, while retaining the same profile ID and context policy.
    """
    values = dict(os.environ if env is None else env)
    if shadow:
        for source, target in (
            ("RECALL_SHADOW_MODEL_CACHE", "RECALL_MODEL_CACHE"),
            ("RECALL_SHADOW_MODEL_SHA256", "RECALL_MODEL_SHA256"),
            ("RECALL_SHADOW_QWEN_MODEL_PATH", "RECALL_QWEN_MODEL_PATH"),
        ):
            if source in values:
                values[target] = values[source]
    try:
        entry = registered_profile(profile_id)
    except ValueError:
        raise ValueError(
            f"unknown RECALL_EMBED_PROFILE: {profile_id!r} "
            f"(registered: {', '.join(registered_profile_ids())})"
        ) from None
    if entry.rejected:
        record = entry.rejection
        assert record is not None
        _log.warning(
            "embedding profile %s was REJECTED on %s (%s) and is being loaded anyway; "
            "the measured reason was %s",
            entry.profile_id,
            record.decided_on,
            record.reason,
            ", ".join(f"{key}={value}" for key, value in record.measurements),
        )
    artifact_digest = values.get("RECALL_MODEL_SHA256", "")
    artifact_path = values.get(entry.artifact_path_env, "")
    if entry.hosted:
        return entry.build(api_key=values.get(entry.api_key_env) or None, env=values)
    if not artifact_path or not artifact_digest:
        raise ValueError(
            f"profile {profile_id!r} requires {entry.artifact_path_env} and "
            "RECALL_MODEL_SHA256"
        )
    return entry.build(artifact_path=artifact_path, artifact_digest=artifact_digest, env=values)
