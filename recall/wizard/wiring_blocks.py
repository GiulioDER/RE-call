"""Choose the MCP server blocks that serve the wizard’s installed corpora."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from recall.wizard.corpora import CorpusPlan, CorpusSpec


@dataclass(frozen=True)
class ServerBlock:
    """One MCP server, its tenant, and the reason it is configured the way it is."""

    name: str
    tenant: str
    env: dict[str, str]
    #: Why this block looks like this, carried so the report can say it and a reader of the JSON is
    #: not left guessing why one tenant is strict and another is not.
    rationale: str


@dataclass(frozen=True)
class UnservableTenant:
    """A tenant deliberately given no server, and why. Reported, never silently omitted."""

    tenant: str
    reason: str


def server_blocks(
    plan: CorpusPlan,
    *,
    dsn: str,
    promoted: frozenset[str],
    serving: frozenset[str],
    fact_write_dsn: str | None = None,
    embedding_env: Mapping[str, str] | None = None,
) -> tuple[tuple[ServerBlock, ...], tuple[UnservableTenant, ...]]:
    """The blocks to write, and the tenants deliberately left out.

    `embedding_env` is what reproduces the embedder that built the corpora (a selected
    `RECALL_EMBED_PROFILE` and the settings it needs); every block carries it, because a server
    whose client environment lacks it would resolve a different model than the one that indexed.

    `promoted` is the tenants whose freshly built generation went live. `serving` is the tenants that
    have SOME active generation, which includes a predecessor left in place by a degraded run. The
    two are different questions and collapsing them is what produces a server that raises.
    """
    blocks: list[ServerBlock] = []
    unservable: list[UnservableTenant] = []

    for spec in plan.corpora:
        if not spec.calibrated:
            blocks.append(
                _legacy_block(
                    spec,
                    dsn=dsn,
                    embedder=plan.embedder,
                    fact_write_dsn=fact_write_dsn,
                )
            )
            continue
        if spec.tenant in promoted:
            blocks.append(
                _generation_block(
                    spec,
                    dsn=dsn,
                    embedder=plan.embedder,
                    trust="strict",
                    fact_write_dsn=fact_write_dsn,
                    rationale=(
                        "certified and promoted, so the published calibration backs strict trust"
                    ),
                )
            )
            continue
        if spec.tenant in serving:
            blocks.append(
                _generation_block(
                    spec,
                    dsn=dsn,
                    embedder=plan.embedder,
                    trust="development",
                    fact_write_dsn=fact_write_dsn,
                    rationale=(
                        "certification fell short, so an EARLIER generation is what serves this "
                        "tenant. Trust is relaxed for this server only, because the calibration "
                        "that is published no longer describes the corpus on disk. Re-run once the "
                        "corpus can certify, then tighten this back to strict."
                    ),
                )
            )
            continue
        unservable.append(
            UnservableTenant(
                tenant=spec.tenant,
                reason=(
                    "certification fell short and this tenant has no earlier generation, so nothing "
                    "is promoted and nothing can answer. A production server would raise "
                    "NoActiveGeneration from outside the trust gate, with no failure code and no "
                    "advice, so no server is configured for it. Add content and re-run, or promote "
                    "the built generation deliberately to serve it uncertified."
                ),
            )
        )

    for block in blocks:
        block.env.update(embedding_env or {})
    return tuple(blocks), tuple(unservable)


def _base_env(spec: CorpusSpec, *, dsn: str, embedder: str) -> dict[str, str]:
    return {
        "RECALL_DSN": dsn,
        # Clear an inherited override; settings then use the selected (or Docker-translated) DSN.
        "RECALL_SERVING_DSN": "",
        "RECALL_EMBEDDER": embedder,
        "RECALL_TENANT": spec.tenant,
        # The wizard indexes under this shell's embedding cache settings; the server's own index
        # calls must too, or a cache the user switched off or moved comes back at the default, as
        # `recall.lite.setup` records. `stack.tenant_service` drops them inside a container.
        **{
            key: os.environ[key]
            for key in ("RECALL_EMBED_CACHE", "RECALL_EMBED_CACHE_MAX_MB")
            if key in os.environ
        },
    }


def _generation_block(
    spec: CorpusSpec,
    *,
    dsn: str,
    embedder: str,
    trust: str,
    fact_write_dsn: str | None,
    rationale: str,
) -> ServerBlock:
    env = _base_env(spec, dsn=dsn, embedder=embedder)
    # The runtime route selects `GenerationStore`, from RECALL_INDEX_MODE or, when that is unset,
    # the RECALL_ENV=production default, so this block pins both. Without the route the server
    # would read the legacy `chunks` table, which a generation build never wrote to, and answer
    # nothing while looking configured.
    env["RECALL_ENV"] = "production"
    # Pinned for the same reason the legacy block pins its own: the client lays this block over
    # its environment, and an inherited RECALL_INDEX_MODE=legacy beside production is refused by
    # `resolve_runtime_route`, which leaves the server with no tools.
    env["RECALL_INDEX_MODE"] = "generation"
    env["RECALL_TRUST_MODE"] = trust
    if fact_write_dsn:
        env["RECALL_FACT_WRITE_DSN"] = fact_write_dsn
    return ServerBlock(
        name=spec.tenant, tenant=spec.tenant, env=env, rationale=rationale
    )


def _legacy_block(
    spec: CorpusSpec,
    *,
    dsn: str,
    embedder: str,
    fact_write_dsn: str | None,
) -> ServerBlock:
    env = _base_env(spec, dsn=dsn, embedder=embedder)
    # Override the client's inherited route: memory was indexed into the legacy table.
    env["RECALL_ENV"] = "development"
    env["RECALL_INDEX_MODE"] = "legacy"
    env["RECALL_TRUST_MODE"] = "development"
    # The MCP index path only writes under RECALL_INDEX_ROOT, defaulting to the server's working
    # directory, so without this the agent could not index the memory folder this block serves.
    env["RECALL_INDEX_ROOT"] = str(spec.root)
    if fact_write_dsn:
        env["RECALL_FACT_WRITE_DSN"] = fact_write_dsn
    return ServerBlock(
        name=spec.tenant,
        tenant=spec.tenant,
        env=env,
        rationale=(
            "writable and never calibrated, so it has no generation and no calibration to be "
            "strict about. A fresh memory directory cannot meet the certification floor, and this "
            "is the one corpus that must accept writes after install, which production mode refuses."
        ),
    )
