"""Setup model and provider choices based on detected capabilities and user policy."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

from recall.answer_provider import OPENROUTER_BASE_URL
from recall.embeddings import OPENAI_DIRECT_BASE_URL as OPENAI_BASE_URL
from recall.rerank import DEFAULT_RERANKER_MODEL, DEFAULT_RERANKER_REVISION


#: Below this the install proceeds but the two heaviest local models are withheld: the bge-large
#: embedder (~1.2 GB of weights) and the bge reranker (~1.1 GB). Either one, resident beside
#: PostgreSQL in a container and the OS, leaves a 4 to 8 GB machine no headroom. The ms marco
#: reranker (~90 MB) and bge-base (~210 MB) stay offered. Read through
#: `heavy_local_models_are_feasible`, which the menus below ask before they are shown.
COMFORTABLE_RAM_BYTES = 8 * 1024**3


#: How far under its nominal size a machine may report and still count as that size. The OS
#: reports total physical memory net of firmware, kernel and integrated-GPU reservations, so a
#: machine sold with 8 GB reads as somewhat less than 8 GiB, and a strict `>= 8 GiB` would
#: withhold the heavy models from the machines this gate means to keep. One GiB keeps an 8 GB
#: machine in and a 6 GB one out. The size of the shortfall varies by machine and only one point
#: is measured: 2026-09-27, a 16 GiB Windows workstation reported 15.99 GiB through `probe_ram`
#: (`python -c "from recall.wizard.probe import probe_ram; print(probe_ram()[0] / 1024**3)"`).
RAM_REPORTING_SLACK_BYTES = 1 * 1024**3


def heavy_local_models_are_feasible(*, total_ram_bytes: int | None) -> bool:
    """Whether the bge-large embedder and the bge reranker are worth offering as selectable.

    Asked before the menu is shown, and unknown
    memory counts as NOT feasible: a false "feasible" gives the user a selectable model that
    exhausts memory at index or query time. This is deliberately the opposite of `blockers`, where
    unknown never refuses the install: withholding one option on a diagnostic costs a user a
    choice, refusing the install on one costs them the product.
    """
    if total_ram_bytes is None:
        return False
    return total_ram_bytes >= COMFORTABLE_RAM_BYTES - RAM_REPORTING_SLACK_BYTES


#: Sentinel for "ask me for a base URL", distinct from any real URL.
LOCAL_PROVIDER = "local"


#: Sentinel value for the "type an id yourself" entry in `reasoning_model_choices`. The empty
#: string cannot collide with a real model id, so it needs no separate flag on `Choice`.
MANUAL_MODEL = ""


MODEL_DOWNLOAD_FLOOR_BYTES = 1_500_000_000


@dataclass(frozen=True)
class HardwareProbe:
    cpu_count: int | None
    gpu: str | None
    free_bytes: int
    internet: bool
    fastembed_available: bool
    sentence_transformers_available: bool
    #: Total physical memory, `None` when it could not be read. Read by `recall.wizard.probe`,
    #: which owns the platform code. `None` withholds the heaviest local models rather than
    #: offering them: see `heavy_local_models_are_feasible` above.
    total_ram_bytes: int | None = None
    fastembed_free_bytes: int | None = None


@dataclass(frozen=True)
class Choice:
    label: str
    value: str
    description: str
    #: False when this machine cannot run the option yet. It is still offered, because hiding it
    #: makes the product look like it does not have the feature, and leaves no way to ask for it.
    available: bool = True
    #: What to install to make an unavailable option work. Shown when it is selected.
    unavailable_note: str = ""
    #: The short marker printed beside an unavailable option in the menu. Most are unavailable
    #: because an extra is missing; one withheld for memory must not tell the reader to install
    #: something, since nothing they install would reveal it.
    unavailable_tag: str = "not installed yet"
    #: Vector width this option produces, where it is fixed and known. Declared rather than
    #: derived, because deriving it means constructing the embedder, and constructing a fastembed
    #: one downloads its weights. Asking "would this fit your table" must not cost 1.2 GB.
    dim: int | None = None


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _heavy_model_shortfall(probe: HardwareProbe) -> str | None:
    """Why the heaviest local models are withheld on this machine, or None when memory allows them.

    The single place `embedder_choices` and `reranker_choices` ask, so the two menus cannot
    disagree about the same machine.
    """
    if heavy_local_models_are_feasible(total_ram_bytes=probe.total_ram_bytes):
        return None
    wanted = f"it wants a machine with {COMFORTABLE_RAM_BYTES // 1024**3} GB of memory"
    if probe.total_ram_bytes is None:
        return f"this machine's memory could not be read, and {wanted}"
    gib = probe.total_ram_bytes / 1024**3
    return f"this machine reports {gib:.1f} GB of memory, and {wanted}"


def _needs_more_memory_tag() -> str:
    """The menu marker for an option withheld by `_heavy_model_shortfall`."""
    return f"needs {COMFORTABLE_RAM_BYTES // 1024**3} GB of memory"


def _can_download_models(probe: HardwareProbe) -> bool:
    return probe.internet and probe.free_bytes >= MODEL_DOWNLOAD_FLOOR_BYTES


def embedder_choices(
    probe: HardwareProbe,
    *,
    security_required: bool,
    cloud_keys: dict[str, str],
) -> list[Choice]:
    choices = [
        Choice(
            label="hashing",
            value="hashing",
            description="No model download, no network, works anywhere",
            dim=64,
        ),
    ]
    fastembed_bytes = probe.free_bytes if probe.fastembed_free_bytes is None else probe.fastembed_free_bytes
    if probe.fastembed_available and probe.internet:
        fastembed_fits = fastembed_bytes >= MODEL_DOWNLOAD_FLOOR_BYTES
        choices.append(
            Choice(
                label="fastembed",
                value="fastembed",
                description="Local bge-small embedder, best default when offline matters",
                available=fastembed_fits,
                unavailable_note="" if fastembed_fits else "Free disk space on the FastEmbed cache volume is insufficient.",
                unavailable_tag="needs free disk",
                dim=384,
            )
        )
        # Larger bge models, gated on their own download size rather than the shared floor: the
        # floor is 1.5 GB and bge-large alone is 1.2 GB, so a machine can clear the floor and
        # still have no room left. Each needs its weights plus headroom to unpack them.
        if fastembed_bytes >= 2 * 1024**3:
            choices.append(
                Choice(
                    label="fastembed base",
                    value="fastembed:BAAI/bge-base-en-v1.5",
                    description="Local bge-base, 768 dims, ~210 MB, the best size for quality",
                    dim=768,
                )
            )
        # Disk decides whether it is listed; memory decides whether it can be picked. Short of
        # memory it stays visible, like an unavailable reranker, so the reader can see it exists.
        if fastembed_bytes >= 4 * 1024**3:
            shortfall = _heavy_model_shortfall(probe)
            choices.append(
                Choice(
                    label="fastembed large",
                    value="fastembed:BAAI/bge-large-en-v1.5",
                    description="Local bge-large, 1024 dims, ~1.2 GB, best quality and slowest",
                    dim=1024,
                    available=shortfall is None,
                    unavailable_note=(
                        f"bge-large is withheld here: {shortfall}. fastembed base (bge-base, "
                        "~210 MB) runs comfortably on this machine."
                        if shortfall
                        else ""
                    ),
                    unavailable_tag=_needs_more_memory_tag(),
                )
            )
    if probe.sentence_transformers_available and _can_download_models(probe):
        choices.append(
            Choice(
                label="sentence transformers",
                value="st:sentence-transformers/all-MiniLM-L6-v2",
                description="Local transformer embedder, good if you already have the extra",
                dim=384,
            )
        )
    voyage_key = cloud_keys.get("VOYAGE_API_KEY", "")
    openai_key = cloud_keys.get("OPENAI_API_KEY", "") or cloud_keys.get(
        "OPENROUTER_API_KEY", ""
    )
    if (
        not security_required
        and probe.internet
        and voyage_key
        and module_available("voyageai")
    ):
        choices.append(
            Choice(
                label="voyage cloud",
                value="voyage:voyage-3",
                description="Cloud embedder, only when data may leave the machine",
                dim=1024,
            )
        )
    if (
        not security_required
        and probe.internet
        and openai_key
        and module_available("openai")
    ):
        choices.append(
            Choice(
                label="openai compatible cloud",
                value="openai:text-embedding-3-small",
                description="OpenAI compatible cloud path through OpenRouter or OpenAI",
                dim=1536,
            )
        )
    return choices


def _why_unavailable(probe: HardwareProbe) -> str:
    """The conditions that actually failed, not the one that usually fails.

    These mirror the guards the callers use to compute `runnable`, and must stay in step with
    them: a note naming sentence-transformers to somebody who already has it, when the real
    blocker is free disk, sends them to fix the wrong thing.
    """
    missing: list[str] = []
    if not probe.sentence_transformers_available:
        missing.append("sentence-transformers is not installed")
    if not _can_download_models(probe):
        missing.append("there is not enough internet or free disk to download the model")
    return "; ".join(missing) if missing else "this machine cannot run it"


def reranker_choices(
    probe: HardwareProbe, *, security_required: bool
) -> list[Choice]:
    runnable = probe.sentence_transformers_available and _can_download_models(probe)
    note = (
        f"Reranking is unavailable here: {_why_unavailable(probe)}. The extra is "
        'pip install "recall-rag[rerank]". Rerun setup and choose it again once it can run.'
    )
    choices = [Choice(label="none", value="", description="Skip reranking for speed")]
    choices.append(
        Choice(
            label="ms marco reranker",
            value=(
                f"RECALL_RERANK=1;RECALL_RERANK_MODEL={DEFAULT_RERANKER_MODEL};"
                f"RECALL_RERANK_REVISION={DEFAULT_RERANKER_REVISION}"
            ),
            description="Default local cross encoder, the measured rerank win",
            available=runnable,
            unavailable_note=note,
        )
    )
    # `security_required` hides bge as a policy decision rather than a capability one, so it stays
    # hidden rather than being listed as unavailable: nothing the reader installs would reveal it.
    if not security_required:
        shortfall = _heavy_model_shortfall(probe)
        if shortfall is None:
            bge_note, bge_tag = note, "not installed yet"
        elif runnable:
            bge_note = (
                f"The bge reranker is withheld here: {shortfall}. The ms marco reranker runs on "
                "this machine and is the measured rerank win."
            )
            bge_tag = _needs_more_memory_tag()
        else:
            # Both reasons, not the usual one: naming only memory sends somebody who also lacks
            # the extra to buy RAM, and naming only the extra hides that installing it is not
            # enough.
            bge_note = (
                f"The bge reranker is unavailable here: {_why_unavailable(probe)}; and "
                f"{shortfall}. The extra is pip install \"recall-rag[rerank]\"."
            )
            bge_tag = "not installed yet"
        choices.append(
            Choice(
                label="bge reranker",
                # With its revision: the server refuses an unpinned reranker model. This is the
                # revision the LoCoMo arms were measured with (`scripts/run_locomo_arms.sh`).
                value=(
                    "RECALL_RERANK=1;RECALL_RERANK_MODEL=BAAI/bge-reranker-base;"
                    "RECALL_RERANK_REVISION=2cfc18c9415c912f9d8155881c133215df768a70"
                ),
                description=(
                    "Heavier local reranker: about 6.3 times the ms marco cost per search, "
                    "measured no better (docs/USING_WITH_CLAUDE.md)"
                ),
                available=runnable and shortfall is None,
                unavailable_note=bge_note,
                unavailable_tag=bge_tag,
            )
        )
    return choices


def reasoning_provider_choices(
    probe: HardwareProbe,
    *,
    security_required: bool,
) -> list[Choice]:
    """Providers for the optional reasoning arm, local first.

    Local leads because `_choose` refuses a menu whose first entry is unavailable, and a local
    endpoint is the only option that needs neither a key nor internet. It is therefore the only
    entry that can be offered unconditionally.

    Cloud entries are withheld entirely under `security_required`, rather than being offered and
    marked. That differs from how an uninstalled package is handled, and deliberately: a missing
    package is a thing the user can go and fix, whereas the security answer is a decision they
    already made, and re-offering it invites them to undo it by accident.
    """
    choices = [
        Choice(
            label="local endpoint",
            value=LOCAL_PROVIDER,
            description="An OpenAI compatible server you run yourself, such as Ollama or vLLM",
        )
    ]
    if security_required:
        return choices

    openai_installed = module_available("openai")
    blockers: list[str] = []
    if not openai_installed:
        blockers.append('the openai package is not installed, pip install "recall-rag[extract]"')
    if not probe.internet:
        blockers.append("no internet connection was detected")
    note = "; ".join(blockers)
    runnable = openai_installed and probe.internet

    choices.append(
        Choice(
            label="openrouter",
            value=OPENROUTER_BASE_URL,
            description="Many providers behind one key, including cheap models",
            available=runnable,
            unavailable_note=note,
        )
    )
    choices.append(
        Choice(
            label="openai",
            value=OPENAI_BASE_URL,
            description="OpenAI directly, for an existing OpenAI key",
            available=runnable,
            unavailable_note=note,
        )
    )
    return choices


def reasoning_model_choices(base_url: str) -> list[Choice]:
    """Models offered for a cloud provider, default first, always ending in manual entry.

    The OpenRouter ids were verified against its live catalogue on 2026-08-14, which is how a
    sixth candidate that no longer exists was caught before shipping. The default moved from
    `openai/gpt-4o-mini` to `deepseek/deepseek-v4.1-flash` on 2026-11-06, read from the same
    catalogue that day. They will still go stale:
    this is a static list inside a released artifact, and the provider's roster is not ours. The
    manual entry is the mitigation and must stay last on every provider.

    Descriptions carry no prices. Prices were read during design and left out on purpose, because
    a number in a shipped menu is a measurement nothing re-checks.
    """
    manual = Choice(
        label="enter a model id",
        value=MANUAL_MODEL,
        description="Type an id yourself, for anything not listed",
    )
    if base_url == OPENAI_BASE_URL:
        return [
            Choice(
                label="gpt-4o mini",
                value="gpt-4o-mini",
                description="Cheap and fast, a good default",
            ),
            Choice(
                label="gpt-4o",
                value="gpt-4o",
                description="Higher quality and several times the price",
            ),
            manual,
        ]
    return [
        Choice(
            label="deepseek v4.1 flash",
            value="deepseek/deepseek-v4.1-flash",
            description="Small, fast and inexpensive, the default",
        ),
        Choice(
            label="deepseek chat",
            value="deepseek/deepseek-chat",
            description="Low cost general model, strong for the price",
        ),
        Choice(
            label="deepseek r1",
            value="deepseek/deepseek-r1",
            description="Reasoning tuned, slower and dearer than chat",
        ),
        Choice(
            label="llama 3.3 70b",
            value="meta-llama/llama-3.3-70b-instruct",
            description="Open weights, the cheapest option here",
        ),
        Choice(
            label="claude sonnet 4.5",
            value="anthropic/claude-sonnet-4.5",
            description="Best quality and the dearest, matching the truth extraction default",
        ),
        manual,
    ]
