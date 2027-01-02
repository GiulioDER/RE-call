"""Result models for tenant memory administration."""

from __future__ import annotations

from pydantic import BaseModel, Field

#: What a forget or a withdrawal whose fact step failed must be repeated with. A policy can refuse
#: on the repeat a path it allowed while the memo was stored (docs/SECURITY_MODEL.md).
REPEAT_NAMES = (
    "the same source names, with the memo's full source path if a name is refused because another "
    "memo had it, or with its file name if the path is refused and no other memo has or had that name"
)


def unmatched_sources_summary(sources: list[str]) -> str:
    """Describe an erasure request that matched no sources."""
    return f"No matching source(s) found — nothing deleted: {', '.join(sources)}."


class ForgetResult(BaseModel):
    cleanup_incomplete: bool = Field(default=False, exclude=True)
    chunks_removed: int = Field(
        description="Number of chunks permanently deleted, across every matched source."
    )
    sources_removed: list[str] = Field(
        description="Requested sources that had at least one chunk and were deleted."
    )
    sources_not_found: list[str] = Field(
        default_factory=list,
        description="Requested sources that matched no chunk for this tenant — a typo, or a "
        "source that was already forgotten. Reported separately from sources_removed so a "
        "caller can never mistake 'matched nothing' for 'successfully forgotten'.",
    )
    message: str = Field(description="Human-readable summary of what was forgotten.")
    outbox_events_scrubbed: int = Field(
        default=0,
        description="Number of distinct pending migration-outbox records scrubbed of these "
        "sources. -1 means the chunk deletion succeeded but the scrub FAILED and must be "
        "re-run before the next replay. On an irreversible path the receipt has to name "
        "every store that was swept, so that 'not consulted' cannot read as 'clean'.",
    )
    staged_files_removed: int = Field(
        default=0,
        description="Staged upload files removed from the tenant upload tree after erasure. "
        "-1 means cleanup failed; surviving staged files must be removed before re-indexing.",
    )
    facts_retracted: int = Field(
        default=0,
        description="Facts the retraction took off the fact ledger's listing for every date: no "
        "remaining memo supports a statement of them still in force. A value another value had "
        "replaced everywhere is retracted but not counted. -1 means the retraction FAILED and "
        f"this forget must be re-run with {REPEAT_NAMES}.",
    )
    facts_redacted: int = Field(
        default=0,
        description="Fact values erased from the fact ledger because these sources supplied them: "
        "the value and every evidence card citing these sources are rewritten in place under "
        "fresh ids, so the ledger no longer holds the value or a hash of it, and the replay "
        "receipts naming them are deleted. A value a surviving memo also states stays. -1 means the erasure FAILED (or "
        "was not attempted because the retraction failed) and this forget must be re-run with "
        f"{REPEAT_NAMES}.",
    )


class WithdrawResult(BaseModel):
    cleanup_incomplete: bool = Field(default=False, exclude=True)
    chunks_removed: int = Field(
        description="Number of chunks permanently deleted, across every matched source."
    )
    sources_withdrawn: list[str] = Field(
        description="Requested sources that were withdrawn: indexed ones are deleted, and one "
        "already forgotten or pruned has its record turned into a withdrawal."
    )
    sources_not_found: list[str] = Field(
        default_factory=list,
        description="Requested sources that matched no chunk and no record of what a removed memo "
        "superseded, for this tenant: a typo, a source never indexed here, a file name its memo no "
        "longer has, or a removed memo that superseded nothing. The facts of such a removed memo "
        "may still have been withdrawn: read facts_withdrawn and message.",
    )
    message: str = Field(description="Human-readable summary of what was withdrawn.")
    outbox_events_scrubbed: int = Field(
        default=0,
        description="As recall_forget's: distinct pending migration-outbox records scrubbed of these "
        "sources; -1 means the scrub FAILED and must be re-run before the next replay.",
    )
    staged_files_removed: int = Field(
        default=0,
        description="Staged upload files removed after erasure; -1 means cleanup failed.",
    )
    facts_withdrawn: int = Field(
        default=0,
        description="Facts in the fact ledger withdrawn that no remaining memo lists for any date. "
        "What a withdrawn statement superseded is current again only if no other statement keeps it "
        "retired. -1 means "
        f"the withdrawal FAILED and this withdraw must be re-run with {REPEAT_NAMES}.",
    )
    facts_redacted: int = Field(
        default=0,
        description="As recall_forget's: fact values erased from the fact ledger because these "
        "sources supplied them. -1 means the erasure FAILED (or was not attempted because the "
        f"withdrawal failed) and this withdraw must be re-run with {REPEAT_NAMES}.",
    )


class MemoryStatsResult(BaseModel):
    chunks: int = Field(description="Total chunks currently in memory.")
    newest_indexed_at: str | None = Field(
        description="ISO-8601 timestamp of the newest chunk, or null if memory is empty."
    )
    stale: bool = Field(
        description="True when the newest chunk is older than the freshness window."
    )
    metrics: dict = Field(
        default_factory=dict,
        description="Process metrics since start: counters (searches, abstentions, gap warnings, "
        "verdicts by kind, database reconnects) and latency percentiles. Surfaced here so an "
        "operator can read them without a scrape endpoint.",
    )
    refresh: dict[str, object] | None = Field(
        default=None,
        description="Lite store only: the last refresh from the memo folder that ran, automatic "
        "or `recall lite refresh` (outcome, reason, counts, calibration status and its reason). A "
        "check that found nothing changed is not recorded. Null on any other store, and before "
        "the first refresh.",
    )


class CurrentStateRecordModel(BaseModel):
    """One authored source state in a generation bound projection."""

    state_id: str = Field(description="Stable identity of this state record.")
    source: str = Field(description="Canonical authored source identity.")
    state: str = Field(
        description="current | superseded | expired | not_yet_valid | ambiguous | invalid."
    )
    chunk_ids: list[str] = Field(description="Evidence chunks contributing to this source state.")
    successor_chain: list[str] = Field(
        default_factory=list, description="Authored successor source identities in order."
    )
    valid_from: str | None = Field(
        default=None, description="Earliest authored validity start; null when any chunk has none."
    )
    valid_until: str | None = Field(
        default=None, description="Latest authored validity end; null when any chunk has none."
    )
    diagnostics: list[str] = Field(
        default_factory=list, description="Stable fail closed diagnostic codes."
    )


class CurrentStateResult(BaseModel):
    """Bounded deterministic authored state projection returned by the MCP surface."""

    schema_version: int = Field(description="Projection schema version.")
    projection_id: str = Field(description="Stable identity of this projection.")
    tenant_id: str = Field(description="Tenant boundary used for every record.")
    generation_id: str = Field(description="Index generation identity.")
    pipeline_fingerprint: str | None = Field(default=None, description="Pipeline identity.")
    corpus_fingerprint: str | None = Field(default=None, description="Corpus identity.")
    as_of: str = Field(description="Exact UTC instant used for the projection.")
    records: list[CurrentStateRecordModel] = Field(description="Projected source states.")


class ReferenceCandidate(BaseModel):
    file: str = Field(description="The memo's root-relative file name.")
    source: str | None = Field(default=None, description="The memo's source URI, when the store records one.")


class ReferenceResolution(BaseModel):
    reference: str = Field(description="The reference asked about, as given.")
    status: str = Field(
        description="`resolved` (it names one memo), `ambiguous` (inspect `candidates`), "
        "`dangling` (it names none) or `self` (it names `written_in`)."
    )
    candidates: list[ReferenceCandidate] = Field(
        default_factory=list, description="The readable memos the reference could mean."
    )
    write: str | None = Field(
        default=None,
        description="A verified reference to write in `supersedes:` when supplied. "
        "It is absent when a source security policy applies.",
    )
    message: str = Field(description="What to do next, in a sentence.")


class AmbiguousReference(BaseModel):
    memo: str = Field(description="The memo that declares the reference.")
    reference: str = Field(description="The `supersedes:` reference that names more than one memo.")


class InventoryEntry(BaseModel):
    source: str
    sha256: str


class InventoryResult(BaseModel):
    entries: list[InventoryEntry]
    truncated: bool
