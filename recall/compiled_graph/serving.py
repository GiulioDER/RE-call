"""Read compiled graph artifacts for the current corpus and access policy."""
from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from recall._env import modes_by_tenant
from recall.compiled_graph.artifact import ArtifactUnconfigured, CompiledGraphArtifact, load_artifact
from recall.compiled_graph.config import ENV_PREFIX, CompiledGraphConfigError
from recall.compiled_graph.records import prompt_digest
from recall.embedding_core import Embedder, embedding_profile_id
from recall.security_policy import (
    SOURCE_POLICY_ENV, AccessContext, SourceSecurityPolicy,
    access_context_from_environment, load_source_policy,
)


MODE_ENV = f"{ENV_PREFIX}_MODE"
MODE_BY_TENANT_ENV = f"{ENV_PREFIX}_MODE_BY_TENANT"
ROOT_ENV = f"{ENV_PREFIX}_ARTIFACT_ROOT"
MODES = ("off", "shadow", "active")


Mode = Literal["off", "shadow", "active"]


def _parse_mode(value: str, variable: str) -> Mode:
    mode = value.strip().lower() or "off"
    if mode not in MODES:
        raise ValueError(f"{variable} must be one of {', '.join(MODES)}, not {value!r}")
    return mode  # type: ignore[return-value]  # narrowed by the membership check above


def compiled_graph_mode(env: Mapping[str, str], tenant: str | None) -> Mode:
    """The mode for ``tenant``: its entry in the per-tenant map, else the global mode.

    The whole map is parsed, so a malformed entry (``memory=off``) raises instead of leaving that
    tenant on the global mode, which may be ``active``. The MCP server refuses such a value at
    startup (``recall_mcp.settings``).
    """
    by_tenant = modes_by_tenant(env, MODE_BY_TENANT_ENV, MODES)
    chosen = by_tenant.get(tenant) if tenant is not None else None
    return _parse_mode(chosen if chosen is not None else env.get(MODE_ENV, ""), MODE_ENV)


def artifact_root(env: Mapping[str, str]) -> Path | None:
    """The configured root; refuses a relative one, which each process would resolve differently."""
    value = env.get(ROOT_ENV, "").strip()
    if not value:
        return None
    root = Path(value).expanduser()
    if not root.is_absolute():
        raise CompiledGraphConfigError(f"{ROOT_ENV} must be an absolute path, not {value!r}")
    return root


def tenant_folder(root: Path, tenant: str) -> Path:
    return root / f"tenant-{hashlib.sha256(tenant.encode('utf-8')).hexdigest()[:16]}"


def serving_lineage(
    tenant: str, binding: Mapping[str, str], embedder: Embedder, env: Mapping[str, str]
) -> dict[str, str] | None:
    """The lineage a search of this corpus loads; None without a generation or a model.

    With a source policy configured it names the policy's digest, so a policy change builds a new
    artifact and a search under another policy loads none; an unreadable policy raises
    ``ArtifactUnconfigured``.
    """
    generation, model = binding.get("generation_id"), env.get(f"{ENV_PREFIX}_MODEL", "").strip()
    if not generation or not model:
        return None
    lineage = {
        "tenant": tenant,
        "generation": str(generation),
        "corpus": str(binding.get("corpus_fingerprint", "")),
        "embedder": embedding_profile_id(embedder),
        "model": model,
        "prompt": prompt_digest(),
    }
    policy = _source_policy(env)
    if policy is not None:
        context = _compile_context(tenant, env)
        lineage["policy"] = policy.digest
        # What else decides `_admitted`, so changing it builds again instead of finding the
        # artifact of the old decisions in force.
        lineage["compile_context"] = f"{context.principal}|{context.clearance}|{int(context.egress_allowed)}"
    return lineage


#: The last policy file read, keyed on its path, mtime and size: a search reads the lineage on
#: every query, and the policy is part of it.
_POLICY_MEMO: dict[tuple[str, int, int], SourceSecurityPolicy] = {}


def _source_policy(env: Mapping[str, str]) -> SourceSecurityPolicy | None:
    """The configured source policy, None without one; an unreadable one is ``ArtifactUnconfigured``,
    which a build reports and a search skips the graph on."""
    path = env.get(SOURCE_POLICY_ENV, "").strip()
    if not path:
        return None
    try:
        stat = os.stat(path)
        key = (path, stat.st_mtime_ns, stat.st_size)
        policy = _POLICY_MEMO.get(key)
        if policy is None:
            policy = load_source_policy(dict(env))
            assert policy is not None
            _POLICY_MEMO.clear()
            _POLICY_MEMO[key] = policy
    except (OSError, ValueError) as exc:
        raise ArtifactUnconfigured(f"the source policy could not be read: {exc}") from exc
    return policy


def _compile_context(tenant: str, env: Mapping[str, str]) -> AccessContext:
    """The operator context a source is admitted for compile under; an invalid one is
    ``ArtifactUnconfigured``, as an unreadable policy is."""
    try:
        return access_context_from_environment(tenant, dict(env), purpose="compile")
    except ValueError as exc:
        raise ArtifactUnconfigured(f"the compile access context is invalid: {exc}") from exc


def load_serving_artifact(
    tenant: str, binding: Mapping[str, str], embedder: Embedder, env: Mapping[str, str]
) -> CompiledGraphArtifact:
    """The artifact a search of this corpus serves; raises a ``CompiledGraphArtifactError``."""
    lineage = serving_lineage(tenant, binding, embedder, env)
    root = artifact_root(env)
    if lineage is None or root is None:
        raise ArtifactUnconfigured(
            f"a search needs a generation, {ENV_PREFIX}_MODEL and {ROOT_ENV} to load the graph"
        )
    return load_artifact(tenant_folder(root, tenant), lineage)


def clear_source_policy_cache() -> None:
    """Refresh the compile policy on the next read."""
    _POLICY_MEMO.clear()
