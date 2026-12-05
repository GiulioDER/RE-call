"""MCP tenant lifecycle and bounded administrative operations."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall.cache import erase_cached_digests, text_digests
from recall.current_state import MAX_CURRENT_STATE_RECORDS, project_current_state
from recall.errors import RecallError
from recall.fact_retraction import FactErasure, fact_ledger_for, prepare_fact_erasure
from recall.guards import staleness
from recall.lineage import canonical_sha256
from recall.observability import METRICS, get_logger
from recall.provenance_controller import erasure_lock_for
from recall.uploads import delete_staged_sources
from recall_mcp.models import (
    CurrentStateRecordModel,
    CurrentStateResult,
    ForgetResult,
    InventoryEntry,
    WithdrawResult,
    InventoryResult,
    MemoryStatsResult,
    AmbiguousReference,
    ReferenceCandidate,
    ReferenceResolution,
)
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.supersession import ReferenceIndex, reference_stem_key, stored_supersession_graph

if TYPE_CHECKING:
    from recall.control_plane import ControlPlane
    from recall.current_state import CurrentStateProjection
    from recall.embeddings import Embedder
    from recall.store import PgVectorStore

_log = get_logger("mcp.service")
MAX_FORGET_SOURCES = 1000


class ErasurePreflightRefused(RecallError):
    """An erasure refused before its first write, so a caller may release its reservation.

    Raised only at refusals that precede `_forget_retractions`; a plain `ValueError` or
    `PermissionError` from later in the erasure may follow a write and must not be read as this.
    """


class ErasureRequestInvalid(ErasurePreflightRefused, ValueError):
    """A forget or withdraw request refused as malformed or ambiguous before anything was written."""


class ErasureNotAuthorized(ErasurePreflightRefused, PermissionError):
    """A forget or withdraw refused by the source policy or tenant check before anything was written."""

    def __init__(self, message: str, *, denied_subjects: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.denied_subjects = denied_subjects


def _validate_security_context(
    store: PgVectorStore,
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> None:
    if security_policy is None:
        return
    if access_context is None:
        raise ValueError("access_context is required when security_policy is configured")
    store_tenant = getattr(store, "tenant", None)
    if isinstance(store_tenant, str) and store_tenant != access_context.tenant:
        raise PermissionError("access context tenant does not match the serving store")


def current_state_memory(
    store: PgVectorStore,
    *,
    as_of: datetime | None = None,
    source: str | None = None,
    max_records: int = MAX_CURRENT_STATE_RECORDS,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> CurrentStateResult:
    """Return a bounded, deterministic authored current state projection."""
    _validate_security_context(store, security_policy, access_context)

    def source_allowed(file: str) -> bool:
        assert security_policy is not None and access_context is not None
        return security_policy.decide(file, access_context).allowed

    projection: CurrentStateProjection = project_current_state(
        store, as_of=as_of, source=source, max_records=max_records,
        source_allowed=source_allowed if security_policy is not None else None,
    )
    result = CurrentStateResult(
        schema_version=projection.schema_version,
        projection_id=projection.projection_id,
        tenant_id=projection.tenant_id,
        generation_id=projection.generation_id,
        pipeline_fingerprint=projection.pipeline_fingerprint,
        corpus_fingerprint=projection.corpus_fingerprint,
        as_of=projection.as_of.isoformat(),
        records=[
            CurrentStateRecordModel(
                state_id=record.state_id,
                source=record.source,
                state=record.state,
                chunk_ids=list(record.chunk_ids),
                successor_chain=[
                    successor for successor in record.successor_chain
                    if security_policy is None or source_allowed(successor)
                ],
                valid_from=record.valid_from.isoformat() if record.valid_from else None,
                valid_until=record.valid_until.isoformat() if record.valid_until else None,
                diagnostics=list(record.diagnostics),
            )
            for record in projection.records
        ],
    )
    if security_policy is not None:
        # The raw IDs include hidden dependency records. Bind the public IDs only to fields
        # the caller can see, while retaining the trust verdict for each visible record.
        lineage = (result.schema_version, result.tenant_id, result.generation_id, result.as_of)
        for record in result.records:
            record.state_id = "state_" + canonical_sha256(
                (lineage, record.model_dump(exclude={"state_id"}))
            )[:24]
        result.corpus_fingerprint = None
        result.projection_id = "csp_" + canonical_sha256(
            result.model_dump(exclude={"projection_id"})
        )[:24]
    return result


def _fact_ledger_for(store: object) -> Any | None:
    """The fact ledger `recall_apply_fact` writes for `store`, or None for a store that has none.

    Resolved with the server's environment (`RECALL_FACT_WRITE_DSN`), as `recall_apply_fact` is.
    """
    from recall_mcp.settings import runtime_environment

    return fact_ledger_for(store, runtime_environment())


def _erasure_lock(store: PgVectorStore) -> AbstractContextManager[Any]:
    """The fact ledger's erasure lock, held exclusively for a whole forget or withdraw.

    Every fact application holds it shared from its card checks to its append
    (`recall.fact_ledger.PostgresFactLedger.erasure_lock`), so an assertion is either in this
    erase's plan or checked after its memo is gone, never appended in between and left
    unretracted (STAKES-003). Taken before anything is deleted; a lock that cannot be taken
    raises, and nothing is deleted. Nothing for a store with no ledger.
    """
    return erasure_lock_for(_fact_ledger_for(store), shared=False)


def _forget_retractions(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    requested: list[str],
    to_delete: list[str],
    withdraw: bool = False,
) -> FactErasure | None:
    """Prepare, before any chunk is deleted, the retraction and redaction this forget owes the
    fact ledger (with `withdraw`, a withdrawal in place of the retraction).

    None for a store with no ledger; otherwise `recall.fact_retraction.prepare_fact_erasure`,
    which states the rule, with the redactor `recall.fact_redaction.fact_redactor_for` resolves
    from the same environment.
    """
    from recall.fact_redaction import fact_redactor_for
    from recall_mcp.settings import runtime_environment

    ledger = _fact_ledger_for(store)
    if ledger is None:
        return None
    redactor = fact_redactor_for(store, runtime_environment())
    return prepare_fact_erasure(
        ledger, store, shadow_store, named=requested, erased=to_delete, redactor=redactor,
        withdraw=withdraw,
    )


def forget_memory(
    store: PgVectorStore,
    sources: list[str],
    shadow_store: PgVectorStore | None = None,
    control_plane: ControlPlane | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    security_context: AccessContext | None = None,
    *,
    erase_memo_requests: bool = True,
    name_rescue_roots: bool = True,
    embedder: Embedder | None = None,
) -> ForgetResult:
    """Permanently delete every indexed chunk for the given sources, and erase the fact values
    they supplied.

    Every fact the fact ledger holds whose evidence was only in these sources is retracted with
    them (`recall.fact_ledger.plan_retractions`), so `recall_current_facts` stops listing it, and
    then its value is erased in place (`recall.fact_redaction`): from the ledger events, from every
    evidence card citing these sources, and from the replay receipts that echo them. The history
    keeps its shape (event types, times, memo names, one redaction record).

    On a lite store the resolve and the delete hold the file's write lane (`recall.lite.writer_lock`),
    and everything runs inside `LiteStore.erasing()`, so the bytes it frees are zeroed in the file
    and its write-ahead log.

    A source that is an assistant memo (`recall.lite.assistant_memos.forget_memo_requests`) also
    loses its request journal hashes, whether or not its file is still on disk.
    `erase_memo_requests=False` is for `recall_forget_memo`, which erases them itself just before
    it deletes the file, and puts them back if the delete fails.

    `name_rescue_roots=False` (an authenticated server) puts the atomic rescue roots the erasure
    could not reach in the server log and only their number in the message.

    With `embedder`, a lite store gets the upkeep every other write gives it once the erasure has
    committed (`_after_lite_erasure`), so strict search does not refuse until somebody refreshes.
    It runs here, after this call's own lane: a caller that holds a lane around this call, or still
    owes a receipt, passes no embedder and calls `defer_lite_erasure_upkeep` once it is done.
    """
    from recall.backends import write_session
    from recall.lite import LiteStore

    # A request that is invalid or names a memo the caller may not erase is refused before the
    # locks: under them it held the exclusive erasure lock for its refusal, and waiting for it
    # queued every fact application behind a request that erased nothing (2026-11-05 deferred
    # pass, SEC-003).
    _preflight_erasure(store, sources, security_policy, security_context, verb="deletion")
    erasing = store.erasing() if isinstance(store, LiteStore) else nullcontext()
    pending = control_plane.erasure_session(store.tenant) if control_plane else nullcontext(None)
    with write_session(store, "forget"), _erasure_lock(store), erasing, pending as scrub_pending:
        result = _forget_memory_unlocked(
            store, sources, shadow_store, scrub_pending, security_policy, security_context,
            erase_memo_requests=erase_memo_requests, name_rescue_roots=name_rescue_roots,
        )
    message = _with_checkpoint_note(store, result.message)
    if result.chunks_removed:
        message = _after_lite_erasure(store, embedder, message)
    return result.model_copy(update={"message": message})


def _other_model(store: PgVectorStore, embedder: Embedder) -> str | None:
    """The model a lite store is bound to, when it is not `embedder`'s: its threshold would not be
    the store's."""
    from recall.lite import LiteStore

    assert isinstance(store, LiteStore)
    bound = store.bound_embedder()
    return bound[0] if bound is not None and bound != (str(embedder.name), int(embedder.dim)) else None


def defer_lite_erasure_upkeep(store: PgVectorStore, embedder: Embedder | None) -> None:
    """Queue `_after_lite_erasure`'s upkeep in the background (`recall.lite.calibration.schedule_upkeep`).

    For the server, which calls it after storing the erasure's receipt and releasing the write
    lane: the upkeep can wait on the provider (a first or replacement fit, the compiled graph), and
    under the lane it held every writer of the file, and a replay of the request, behind it. Under
    the server's environment, so the rescue artifact is built for its mode and root.
    """
    from recall.lite import LiteStore

    if not isinstance(store, LiteStore) or embedder is None:
        return
    if (other := _other_model(store, embedder)) is not None:
        _log.warning("calibration not refreshed after an erasure: the store is bound to the model %r", other)
        return
    from recall.lite.calibration import schedule_upkeep
    from recall_mcp.settings import runtime_environment

    schedule_upkeep(store, embedder, env=runtime_environment())


def _after_lite_erasure(store: PgVectorStore, embedder: Embedder | None, message: str) -> str:
    """`message`, after the upkeep `recall.lite.upkeep.after_write` gives a lite store whose
    memory an erasure changed, with the calibration it left in force.

    The erasure deletes the evidence of every fit measured on an erased source
    (`LiteStore.delete_sources`: its test questions quote that source's text), so the threshold
    cannot be carried forward and only a refit restores trust. Index and refresh run this upkeep
    after every write; without it here, strict search refused (`CALIBRATION_STALE`) until a
    person ran `recall lite refresh`. Nothing runs for another store or without an embedder, and
    `after_write(erasure=True)` refits nothing for an embedder or profile other than the one the
    store is bound to, whose threshold would not be the store's. The erasure has committed, so a
    failed upkeep, or one that fails to start, is reported in the message and not raised: raising
    would lose the receipt of an erasure that happened. Only the exception's type is reported,
    since a provider error may quote input.
    """
    from recall.lite import LiteStore

    if not isinstance(store, LiteStore) or embedder is None:
        return message
    from recall.lite.upkeep import ATOMIC_RESCUE, after_write
    from recall_mcp.settings import runtime_environment

    try:
        env = runtime_environment()
        upkeep = after_write(store, embedder, env=env, write_env=env, erasure=True)
    except Exception as exc:  # BROAD-CATCH: fail-open  # the erasure committed; raising would lose its receipt
        return f"{message} Lite upkeep failed to start ({type(exc).__name__}); run `recall lite refresh`."
    if upkeep.calibration is not None:
        message += f" Calibration: {upkeep.calibration.status.value}. {upkeep.calibration.reason}"
    if upkeep.failure is not None:
        stage, error = upkeep.failure
        consequence = (
            "active searches refuse until a refresh builds it"
            if stage == ATOMIC_RESCUE
            else "run `recall lite refresh`"
        )
        message += f" The {stage} upkeep after the erasure failed ({type(error).__name__}); {consequence}."
    return message


def _with_checkpoint_note(store: object, message: str) -> str:
    """`message`, saying so when a lite erase's closing checkpoint was blocked by a reader or its
    one-time VACUUM failed (`recall.lite.store.erase_note`)."""
    from recall.lite.store import erase_note

    note = erase_note(store, "recall forget --vacuum")
    return f"{message} {note}" if note else message


def withdraw_memory(
    store: PgVectorStore,
    sources: list[str],
    shadow_store: PgVectorStore | None = None,
    control_plane: ControlPlane | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    security_context: AccessContext | None = None,
    *,
    erase_memo_requests: bool = True,
    name_rescue_roots: bool = True,
    embedder: Embedder | None = None,
) -> WithdrawResult:
    """Withdraw memos that were a mistake: erase them as `forget_memory` does, and give back what
    they superseded (owner decision, 2026-10-22).

    Forgetting keeps retired what a memo retired; withdrawing does not. At the document layer the
    memo's `supersedes:` claims become void and whatever superseded it supersedes what it
    superseded instead (`recall.supersession.SupersessionRecord`); in the fact ledger each fact
    it alone supported gets a `withdrawn` event, which also undoes the supersession it made
    (`recall.fact_ledger.plan_withdrawals`). Withdrawing the head of a line makes its predecessor
    current, withdrawing the middle splices the chain, and a memo forgotten or pruned earlier can
    be withdrawn by the name it had.

    `erase_memo_requests=False` is for an assistant memo withdrawn by its id
    (`recall_mcp.assistant.AssistantMemos.withdraw`), as `forget_memory`'s is for one forgotten.
    `embedder` is `forget_memory`'s.
    """
    from recall.backends import write_session
    from recall.lite import LiteStore

    _preflight_erasure(store, sources, security_policy, security_context, verb="withdrawal")
    erasing = store.erasing() if isinstance(store, LiteStore) else nullcontext()
    pending = control_plane.erasure_session(store.tenant) if control_plane else nullcontext(None)
    with write_session(store, "forget"), _erasure_lock(store), erasing, pending as scrub_pending:
        result = _forget_memory_unlocked(
            store, sources, shadow_store, scrub_pending, security_policy, security_context,
            withdraw=True, erase_memo_requests=erase_memo_requests, name_rescue_roots=name_rescue_roots,
        )
    message = _with_checkpoint_note(store, result.message)
    if result.chunks_removed:
        message = _after_lite_erasure(store, embedder, message)
    return WithdrawResult(
        chunks_removed=result.chunks_removed,
        sources_withdrawn=result.sources_removed,
        sources_not_found=result.sources_not_found,
        message=message,
        outbox_events_scrubbed=result.outbox_events_scrubbed,
        staged_files_removed=result.staged_files_removed,
        facts_withdrawn=result.facts_retracted,
        facts_redacted=result.facts_redacted,
    )


#: The audit event a forget writes, just before deleting them, for the assistant memos it removes.
MEMO_JOURNAL_EVENT = "forget_memo_journal"


def _record_memo_journals(
    store: PgVectorStore, sources: list[str], shadow_store: PgVectorStore | None = None
) -> None:
    """Record assistant memo sources and verified indexing roots before their rows go.

    A store with no audit ledger records nothing, and its re-run then erases only what it deletes.
    An append that fails raises before any row is deleted.
    """
    from pathlib import Path

    from recall.lite.assistant_memos import is_assistant_memo
    from recall.source_identity import nfc, source_identity
    from recall.uploads import source_location

    append = getattr(store, "append_audit_event", None)
    if not callable(append):
        return
    memos = sorted(source for source in set(sources) if is_assistant_memo(source))
    if not memos:
        return
    roots: dict[str, set[str]] = {}
    for target in (store, shadow_store):
        subjects = getattr(target, "erasure_subjects", None)
        if not callable(subjects):
            continue
        for source, files in subjects(memos, recorded=True).items():
            if source not in memos:
                continue
            for file in files:
                identity = source_identity(source, file)
                if (
                    not identity.root or not Path(identity.root).is_absolute() or Path(identity.file).is_absolute()
                    or Path(identity.root) == Path(nfc(source_location(source)))
                ):
                    continue
                if Path(identity.root) / identity.file != Path(nfc(source_location(source))):
                    continue
                roots.setdefault(source, set()).add(str(Path(identity.root)))
    for source in memos:
        index_roots = sorted(roots.get(source, ()))
        event_identity = json.dumps([getattr(store, "tenant", None), source, index_roots], ensure_ascii=False)
        append(
            MEMO_JOURNAL_EVENT, {"index_roots": index_roots}, source_uri=source,
            event_id="forget_memo_journal_" + hashlib.sha256(event_identity.encode()).hexdigest(),
        )


def _recorded_memo_journals(store: PgVectorStore, names: list[str]) -> set[str]:
    """The `names` this store recorded deleting as assistant memos (`_record_memo_journals`)."""
    recorded = getattr(store, "recorded_memo_journals", None)
    return set(recorded(names)) if callable(recorded) and names else set()


def authorize_erasure_sources(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    to_delete: list[str],
    security_policy: SourceSecurityPolicy,
    security_context: AccessContext,
    *,
    withdraw: bool,
    requested: list[str],
) -> None:
    """Refuse an erasure unless the policy allows every name the sources about to go are
    authorized by, before anything is deleted.

    Allowing the names a caller asked for is not enough: a name resolves to every source whose
    `file` or `source` it matches, and each of those rows is authorized by its own `file` (or its
    `source` without one), which can be a name the policy denies. A source with no row and no
    record (resolved from a build's manifest) is decided by its own name, which is a requested one.
    """
    subjects: dict[str, set[str]] = {}
    for target in (store, shadow_store):
        if target is None:
            continue
        for source, names in target.erasure_subjects(to_delete, recorded=withdraw).items():
            subjects.setdefault(source, set()).update(names)
    denied = sorted({
        name for source in to_delete for name in subjects.get(source) or {source}
        if not security_policy.decide(name, security_context).allowed
    })
    if denied:
        known_names = set(requested).union(*subjects.values())
        reportable = tuple(name for name in denied if name in known_names)
        if not reportable:
            raise ErasureNotAuthorized("source authorization denied for an unverified source identity")
        raise ErasureNotAuthorized(
            f"source {reportable[0]!r} is not authorized for erasure", denied_subjects=reportable
        )
    for target in (store, shadow_store):
        if target is None or not to_delete:
            continue
        rows = target._erasure_subject_rows(to_delete)
        current = {source for source, _file, digest in rows if digest == security_policy.digest}
        if any(
            source not in current and (digest is not None or source not in requested)
            for source, _file, digest in rows
        ):
            raise ErasureNotAuthorized("source identity must be verified before erasure; reindex under the current policy")


def _preflight_erasure(
    store: PgVectorStore,
    sources: list[str],
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    *,
    verb: str,
) -> list[str]:
    """The requested names, deduplicated, once the request is valid and every one of them is the
    caller's to erase; raises otherwise. The names a request resolves to are authorized later,
    under the locks (`authorize_erasure_sources`)."""
    if not sources:
        raise ErasureRequestInvalid("sources must be a non-empty list")
    if len(sources) > MAX_FORGET_SOURCES:
        raise ErasureRequestInvalid(
            f"{len(sources)} sources requested, over the {MAX_FORGET_SOURCES} limit for one "
            f"call. A {verb} is irreversible; split the request so each one stays reviewable."
        )
    requested = list(dict.fromkeys(sources))
    if security_policy is not None:
        if security_context is None:
            raise ErasureRequestInvalid(
                "security_context is required when security_policy is configured"
            )
        if getattr(store, "tenant", None) != security_context.tenant:
            raise ErasureNotAuthorized("source security context tenant does not match the store")
        for source in requested:
            if not security_policy.decide(source, security_context).allowed:
                raise ErasureNotAuthorized(f"source {source!r} is not authorized for erasure")
    return requested


def _erasure_texts(store: Any, sources: list[str]) -> list[tuple[str, dict[str, Any]]]:
    read = getattr(store, "texts_for_sources", None)
    return list(read(sources)) if sources and callable(read) else []


def _erase_compiled_graph(store: PgVectorStore, sources: list[str]) -> tuple[int, list[str]]:
    """Erase `sources` from the tenant's compiled graph under the configured root and every root a
    build of this store recorded; the artifacts removed and the roots not usable. On a failure the
    `CompiledGraphErasureIncomplete` raised carries those roots too."""
    from recall.compiled_graph.service import CompiledGraphErasureIncomplete, erase_forgotten_sources
    from recall_mcp.settings import runtime_environment

    read = getattr(store, "compiled_graph_roots", None)
    recorded: list[str] = []
    unread: list[str] = []
    try:
        recorded = list(read()) if callable(read) else []
    except Exception:  # BROAD-CATCH: fail-closed  # the configured root is still erased, and the message names the unread record
        _log.exception("the compiled graph roots of tenant %r could not be read", store.tenant)
        unread = ["(the roots its builds recorded could not be read)"]
    try:
        removed, unreached = erase_forgotten_sources(
            sources, tenant=store.tenant, env=runtime_environment(), recorded_roots=recorded
        )
    except CompiledGraphErasureIncomplete as exc:
        exc.unreached.extend(unread)
        raise
    return removed, [*unreached, *unread]


def resolve_erasure_sources(
    store: PgVectorStore,
    requested: list[str],
    shadow_store: PgVectorStore | None = None,
    *,
    withdraw: bool = False,
) -> dict[str, list[str]]:
    """`{name: [source, ...]}` for each of `requested` an erasure would act on; a name it would
    report not found is absent.

    The one resolution `recall forget` previews and `forget_memory` and `withdraw_memory` erase by:
    a name matches a row's `source` or its root-relative `file`, which is what a search hit shows.
    """
    resolved = store.sources_for_identifiers(requested)
    if shadow_store is not None:
        shadow_resolved = shadow_store.sources_for_identifiers(requested)
        for identifier, values in shadow_resolved.items():
            bucket = resolved.setdefault(identifier, [])
            bucket.extend(value for value in values if value not in bucket)
    if withdraw:
        # A memo forgotten or pruned earlier has no rows left, only the record that keeps what it
        # retired retired; withdrawing it by the name it had is how that is undone.
        for target in (store, shadow_store):
            recorded = getattr(target, "recorded_sources_for_identifiers", None)
            if target is None or not callable(recorded):
                continue
            for identifier, values in recorded(requested).items():
                bucket = resolved.setdefault(identifier, [])
                bucket.extend(value for value in values if value not in bucket)
    return resolved


def refuse_ambiguous_names(resolved: dict[str, list[str]], names: list[str]) -> None:
    """Raise `ErasureRequestInvalid` for the first of `names` that `resolved` maps to more than one
    source. Called after authorization, so the sources it names are ones the caller may erase."""
    for identifier in names:
        matches = sorted(set(resolved[identifier]))
        if len(matches) > 1:
            raise ErasureRequestInvalid(
                f"source {identifier!r} is ambiguous; use an exact canonical source identifier "
                f"from {matches!r}"
            )


def _forget_memory_unlocked(
    store: PgVectorStore,
    sources: list[str],
    shadow_store: PgVectorStore | None = None,
    scrub_pending: Callable[[list[str]], int] | None = None,
    security_policy: SourceSecurityPolicy | None = None,
    security_context: AccessContext | None = None,
    *,
    withdraw: bool = False,
    erase_memo_requests: bool = True,
    name_rescue_roots: bool = True,
) -> ForgetResult:
    """`forget_memory` (or with `withdraw`, `withdraw_memory`) without the lite store's write
    lane; call one of those."""
    verb, did = ("withdrawal", "Withdrew") if withdraw else ("deletion", "Forgot")
    requested = _preflight_erasure(store, sources, security_policy, security_context, verb=verb)
    resolved = resolve_erasure_sources(store, requested, shadow_store, withdraw=withdraw)
    found = [source for source in requested if source in resolved]
    not_found = [source for source in requested if source not in resolved]
    to_delete = sorted({source for identifier in found for source in resolved[identifier]})
    if security_policy is not None:
        assert security_context is not None
        authorize_erasure_sources(
            store, shadow_store, to_delete, security_policy, security_context,
            withdraw=withdraw, requested=requested
        )
    refuse_ambiguous_names(resolved, found)
    facts_retracted = 0
    facts_redacted = 0
    erasure: FactErasure | None = None
    try:
        erasure = _forget_retractions(store, shadow_store, requested, to_delete, withdraw)
    except Exception:  # BROAD-CATCH: error-translation
        _log.exception(
            "fact retraction plan failed before chunk deletion for tenant %r",
            getattr(store, "tenant", None),
        )
        # A deletion without its recovery aliases would make an absolute-source retry
        # irrecoverable. A preparation failure therefore leaves the chunks in place.
        raise
    from recall.generation_store import GenerationStore
    from recall.lite import LiteStore
    from recall.rescue_build import RescueStore
    from recall_mcp.settings import runtime_environment

    rescue_store = store if isinstance(store, RescueStore) else None
    # Both caches need the primary texts before deletion, even when a rescue root is only
    # discovered afterwards. The embedding cache also needs contextual embedding metadata.
    primary_texts = _erasure_texts(store, to_delete)
    cached_digests = text_digests(primary_texts)
    cached_digests.update(text_digests(_erasure_texts(shadow_store, to_delete)))
    rescue_texts = [text for text, _ in primary_texts] if rescue_store is not None else []
    del primary_texts
    rescue_roots: list[Path] = []
    unreached_roots: dict[Path, tuple[str, bool]] = {}
    roots_unread = False

    def refresh_rescue_roots(rescuer: RescueStore) -> None:
        nonlocal rescue_roots, roots_unread
        found = rescuer.atomic_rescue_roots(runtime_environment())
        roots_unread = found.unread
        usable = set(found.usable)
        unavailable = {Path(raw): (raw, False) for raw in found.unchecked}
        unavailable.update({Path(raw): (raw, True) for raw in found.unreached})
        rescue_roots = sorted((set(rescue_roots) - unavailable.keys()) | usable)
        unreached_roots.update(unavailable)
        for root in usable:
            unreached_roots.pop(root, None)

    if rescue_store is not None and to_delete:
        refresh_rescue_roots(rescue_store)
    if erase_memo_requests:
        # Before the rows go, for the same reason: the record is how a re-run, which finds no
        # rows, may still name these memos to the journal erasure below.
        _record_memo_journals(store, to_delete, shadow_store)
    if to_delete and isinstance(store, GenerationStore) and shadow_store is None:
        erased_texts: list[tuple[str, dict[str, Any]]] = []
        try:
            chunks_removed = store.delete_sources(to_delete, withdraw=withdraw, erased_texts=erased_texts)
        except BaseException:
            # Sources commit independently. A later failure must not orphan the earlier
            # committed rows' cache entries, which a retry can no longer discover.
            if erased_texts:
                try:
                    erase_cached_digests(text_digests(erased_texts))
                except Exception:  # BROAD-CATCH: error-translation
                    _log.exception("embedding cache cleanup failed after partial deletion for tenant %r", store.tenant)
                try:
                    refresh_rescue_roots(store)
                    store.erase_atomic_rescue(rescue_roots, [text for text, _ in erased_texts], to_delete)
                except Exception:  # BROAD-CATCH: error-translation
                    _log.exception("atomic rescue cleanup failed after partial deletion for tenant %r", store.tenant)
                try:
                    _erase_compiled_graph(store, to_delete)
                except Exception:  # BROAD-CATCH: error-translation
                    _log.exception("compiled graph cleanup failed after partial deletion for tenant %r", store.tenant)
            raise
        # A build can commit while deletion waits for its source lock. Purge those actual rows.
        cached_digests.update(text_digests(erased_texts))
        rescue_texts.extend(text for text, _ in erased_texts)
    elif to_delete and shadow_store is not None:
        chunks_removed = store.delete_sources_across(
            [store.table, shadow_store.table], to_delete, withdraw=withdraw
        )
    elif isinstance(store, LiteStore):
        # A person's forget or withdraw, so the file stays out of the next refresh of its folder.
        chunks_removed = store.delete_sources(to_delete, withdraw=withdraw, mark_forgotten=True) if to_delete else 0
    else:
        chunks_removed = store.delete_sources(to_delete, withdraw=withdraw) if to_delete else 0
    outbox_events_scrubbed = 0
    if scrub_pending is not None:
        try:
            outbox_events_scrubbed = scrub_pending(sorted({*requested, *to_delete}))
        except Exception:  # BROAD-CATCH: error-translation
            _log.exception("outbox scrub failed after chunk deletion for tenant %r", store.tenant)
            outbox_events_scrubbed = -1
    if erasure is not None:
        try:
            facts_retracted = erasure.retract()
        except Exception:  # BROAD-CATCH: error-translation
            _log.exception(
                "fact retraction failed after chunk deletion for tenant %r", store.tenant
            )
            facts_retracted = -1
        if facts_retracted < 0:
            # A value erased before its retraction is appended would leave the retraction nothing
            # to pair with; the re-run does both.
            facts_redacted = -1
        else:
            try:
                facts_redacted = erasure.redact()
            except Exception:  # BROAD-CATCH: error-translation
                _log.exception(
                    "fact value redaction failed after chunk deletion for tenant %r", store.tenant
                )
                facts_redacted = -1
    staged_files_removed = 0
    try:
        staged_files_removed = delete_staged_sources(store.tenant, to_delete)
    except Exception:  # BROAD-CATCH: error-translation
        _log.exception(
            "staged upload cleanup failed after chunk deletion for tenant %r", store.tenant
        )
        staged_files_removed = -1
    cache_entries_erased = cache_entries_undigested = 0
    try:
        # The vectors of the deleted text, which the content-addressed embedding cache would
        # otherwise keep until eviction, under every embedder identity that embedded it.
        cache_entries_erased, cache_entries_undigested = erase_cached_digests(cached_digests)
    except Exception:  # BROAD-CATCH: error-translation
        _log.exception(
            "embedding cache erasure failed after chunk deletion for tenant %r", store.tenant
        )
        cache_entries_erased = -1
    rescue_views_erased = rescue_artifacts_removed = 0
    failed_roots: list[str] = []
    rescue_failure = ""
    if rescue_store is not None and chunks_removed:
        from recall.atomic_rescue import AtomicRescueArtifactError

        try:
            # A writer can record a new root between the first lookup and committed deletion.
            refresh_rescue_roots(rescue_store)
            rescue_views_erased, rescue_artifacts_removed, failed_roots = rescue_store.erase_atomic_rescue(
                rescue_roots, rescue_texts, to_delete,
            )
        except Exception as exc:  # BROAD-CATCH: error-translation
            _log.exception(
                "atomic rescue erasure failed after chunk deletion for tenant %r", store.tenant
            )
            rescue_views_erased = -1
            if isinstance(exc, AtomicRescueArtifactError):
                # The message reaches MCP clients, so it names only the type, as a failed refresh
                # does (#1379); the text is in the log line above.
                rescue_failure = f"The rescue raised {type(exc).__name__}; its message is in this host's log."
    # Whether or not rows went now: a re-run after a failed erasure finds none, and the requested
    # names are how it still reaches what the compiled graph kept of them.
    compiled_graph_names = sorted({*requested, *to_delete})
    compiled_graph_removed, compiled_graph_unreached = 0, list[str]()
    try:
        compiled_graph_removed, compiled_graph_unreached = _erase_compiled_graph(store, compiled_graph_names)
    except Exception as exc:  # BROAD-CATCH: error-translation  # the chunks are gone; the message names what is left
        _log.exception("compiled graph erasure failed after chunk deletion for tenant %r", store.tenant)
        compiled_graph_removed = -1
        compiled_graph_unreached = list(getattr(exc, "unreached", []))
    memo_requests_erased = 0
    if erase_memo_requests:
        from recall.lite.assistant_memos import forget_memo_requests

        try:
            # Only memos this store held: what it deleted now, and requested names it recorded
            # deleting earlier (a re-run after a failure here finds no rows left).
            journal_sources = sorted({*to_delete, *_recorded_memo_journals(store, requested)})
            recorded_roots = getattr(store, "recorded_memo_journal_roots", None)
            index_roots = recorded_roots(journal_sources) if callable(recorded_roots) else {}
            memo_requests_erased = forget_memo_requests(journal_sources, index_roots=index_roots)
        except Exception:  # BROAD-CATCH: error-translation
            _log.exception(
                "memo request journal erasure failed after chunk deletion for tenant %r", store.tenant
            )
            memo_requests_erased = -1
    source_count = len(to_delete)
    if found and not_found:
        message = (
            f"{did} {chunks_removed} chunk(s) from {source_count} source(s); "
            f"{len(not_found)} source(s) not found: {', '.join(not_found)}."
        )
    elif found:
        message = f"{did} {chunks_removed} chunk(s) from {source_count} source(s)."
    else:
        message = f"No matching source(s) found — nothing deleted: {', '.join(not_found)}."
    if outbox_events_scrubbed < 0:
        message += (
            " WARNING: the chunk deletion succeeded but scrubbing the migration outbox failed; "
            "re-run this forget before the next replay or the text may be restored."
        )
    elif outbox_events_scrubbed:
        message += f" Scrubbed {outbox_events_scrubbed} pending replay record(s)."
    if facts_retracted < 0 and withdraw:
        message += (
            " WARNING: withdrawing the facts these sources supported failed; re-run this "
            "withdraw with the same source names, or recall_current_facts keeps their state."
        )
    elif facts_retracted < 0:
        message += (
            " WARNING: retracting the facts these sources supported failed; re-run this forget "
            "with the same source names, or recall_current_facts keeps listing them."
        )
    elif facts_retracted and withdraw:
        message += f" Withdrew {facts_retracted} fact(s) that had no other evidence."
    elif facts_retracted:
        message += f" Retracted {facts_retracted} fact(s) that had no other evidence."
    if facts_redacted < 0:
        message += (
            " WARNING: erasing the fact values these sources supplied failed, so they stay in the "
            f"fact ledger; re-run this {'withdraw' if withdraw else 'forget'} with the same "
            "source names to erase them."
        )
    elif facts_redacted:
        message += f" Erased the values of {facts_redacted} fact(s) from the fact ledger."
    if staged_files_removed < 0:
        message += (
            " WARNING: the chunk deletion succeeded but staged upload cleanup failed; "
            "remove the surviving staged files before the next index or the text may be restored."
        )
    elif staged_files_removed:
        message += f" Removed {staged_files_removed} staged upload file(s)."
    if cache_entries_erased < 0:
        message += (
            " WARNING: the chunk deletion succeeded but erasing their vectors from the embedding "
            "cache failed, so it still holds them, and a re-run finds no rows to erase them by; "
            "delete the cache file (RECALL_EMBED_CACHE, or the platform default), which costs "
            "only a re-embed."
        )
    elif cache_entries_erased:
        message += f" Erased {cache_entries_erased} cached embedding(s) of the deleted text."
    if cache_entries_undigested:
        message += (
            f" WARNING: the embedding cache holds {cache_entries_undigested} embedding(s) that "
            "record no digest of their text (written by 0.15.0 or earlier), which a forget cannot "
            "find, so the deleted text's vectors may be among them; delete the cache file "
            "(RECALL_EMBED_CACHE, or the platform default) once to clear them, which costs only "
            "a re-embed."
        )
    if compiled_graph_removed < 0:
        from recall.compiled_graph.service import ROOT_ENV as COMPILED_GRAPH_ROOT_ENV

        if name_rescue_roots:
            names = ", ".join(compiled_graph_names)
        else:
            # The resolved names are host paths, which stay in the server log (CCA SEC-002, #1379).
            _log.warning(
                "compiled graph erasure to re-run for tenant %r: %s", store.tenant, compiled_graph_names
            )
            names = f"the {len(compiled_graph_names)} source name(s) the server log names"
        message += (
            " WARNING: the chunk deletion succeeded but erasing them from the compiled graph failed, "
            f"so records quoting them may remain under {COMPILED_GRAPH_ROOT_ENV}; re-run this forget "
            f"naming {names}."
        )
    elif compiled_graph_removed:
        message += f" Removed {compiled_graph_removed} compiled graph artifact(s) quoting the deleted text."
    if compiled_graph_unreached:
        if name_rescue_roots:
            where = ", ".join(compiled_graph_unreached)
        else:
            # Host paths stay on the host, as for the rescue roots below (CCA SEC-002, #1379).
            _log.warning(
                "compiled graph roots left unerased for tenant %r: %s", store.tenant, compiled_graph_unreached
            )
            where = f"{len(compiled_graph_unreached)} root(s) the server log names"
        message += (
            " WARNING: compiled graph roots that are not usable or not reachable from this host "
            f"(configured or recorded by a build) were not erased, so records quoting the deleted "
            f"text may remain there: {where}."
        )
    if rescue_views_erased < 0:
        message += (
            " WARNING: the chunk deletion succeeded but erasing them from the atomic rescue failed, "
            "so cleanup under RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT remains incomplete. "
            "Confirm artifact ownership before removing shared folders."
        )
        if rescue_failure:
            message += f" {rescue_failure}"
    elif rescue_views_erased or rescue_artifacts_removed:
        message += (
            f" Erased {rescue_views_erased} atomic rescue view set(s) and removed "
            f"{rescue_artifacts_removed} rescue artifact(s) built with the deleted text."
        )
    unreachable_names = sorted(name for name, recorded in unreached_roots.values() if recorded)
    unchecked_names = sorted(name for name, recorded in unreached_roots.values() if not recorded)
    if (failed_roots or unreachable_names or unchecked_names) and not name_rescue_roots:
        # Host paths stay on the host: an authenticated caller is told how many, and the server
        # log names them (CCA SEC-002, as #1379 does for a failed refresh).
        _log.warning(
            "atomic rescue roots left unerased for tenant %r, failed %s, unreachable %s, unchecked %s",
            store.tenant, failed_roots, unreachable_names, unchecked_names,
        )
    if failed_roots:
        named = ", ".join(failed_roots) if name_rescue_roots else f"{len(failed_roots)} root(s) the server log names"
        message += (
            f" WARNING: the chunk deletion succeeded but erasing them from the atomic rescue under "
            f"{named} failed. A view store or artifact folder there may still "
            "hold the deleted vectors, and a re-run finds no rows to erase them by. Wait for "
            "active rescue builds to finish and confirm artifact ownership before removing affected files."
        )
    if chunks_removed and roots_unread:
        message += (
            " WARNING: the record of where this tenant's atomic rescue was built could not be read, "
            "so it may still hold the deleted text's vectors in micro-views.sqlite and the generation "
            "folders under its root; delete them there, which costs only a rebuild."
        )
    if chunks_removed:
        for root_names, recorded in ((unreachable_names, True), (unchecked_names, False)):
            if not root_names:
                continue
            where = ", ".join(root_names) if name_rescue_roots else f"{len(root_names)} root(s) the server log names"
            if recorded:
                message += f" NOTE: an atomic rescue may have been built under {where}, which this process cannot reach. "
            else:
                message += f" NOTE: this process cannot reach {where} for atomic rescue erasure. "
            message += (
                "Erasure could not check for deleted vectors there, so they may remain. "
                "Verify the root and artifact ownership before removing any affected files."
            )
    if memo_requests_erased < 0:
        message += (
            " WARNING: the chunk deletion succeeded but erasing the memo request journal failed, "
            "so it still holds hashes of the memo; re-run this forget with the same source names."
        )
    return ForgetResult(
        chunks_removed=chunks_removed,
        sources_removed=found,
        sources_not_found=not_found,
        message=message,
        outbox_events_scrubbed=outbox_events_scrubbed,
        staged_files_removed=staged_files_removed,
        facts_retracted=facts_retracted,
        facts_redacted=facts_redacted,
    )


def memory_stats(store: PgVectorStore, max_age: timedelta = timedelta(days=2)) -> MemoryStatsResult:
    """Report memory size and freshness."""
    newest = store.newest_indexed_at()
    stale = staleness(newest, datetime.now(UTC), max_age).stale
    return MemoryStatsResult(
        chunks=store.count(),
        newest_indexed_at=newest.isoformat() if newest else None,
        stale=stale,
        metrics=METRICS.snapshot(),
    )


def _check_access(
    store: object, security_policy: SourceSecurityPolicy | None, access_context: AccessContext | None
) -> None:
    """Refuse a policy without a context, or a context for another tenant, as `memory_inventory` does."""
    if security_policy is None:
        return
    if access_context is None:
        raise ValueError("access_context is required when security_policy is configured")
    if getattr(store, "tenant", None) != access_context.tenant:
        raise PermissionError("access context tenant does not match the store")


def _readable_keys(
    index: ReferenceIndex,
    keys: list[str],
    security_policy: SourceSecurityPolicy | None,
    access_context: AccessContext | None,
) -> list[str]:
    """The keys among `keys` whose memo the caller may read; all of them when no policy is set.

    Matching stays on the served index, so an answer is search's own; only what is SHOWN is
    narrowed, and a memo the caller cannot read is never named or counted (2026-11-04 hunt,
    SEC-001). A memo with no source cannot be asked about, so a policy never admits it.
    """
    if security_policy is None or access_context is None:
        return keys
    return [
        key
        for key in keys
        if (source := index.nodes[key][2]) is not None and security_policy.decide(source, access_context).allowed
    ]


def resolve_served_reference(
    store: object,
    reference: str,
    *,
    written_in: str = "",
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> ReferenceResolution:
    """Which memo a `supersedes:` reference names in this tenant, by search's own rule, before it is written.

    The rule is `ReferenceIndex.match`, the one search resolves every stored reference with: a
    reference that names a folder is matched by path, a bare name only when no other memo shares
    it. `written_in` is the memo the reference will be written in, so a reference to itself says so.

    Under a policy the answer counts only memos the caller may read, and `write` is always the
    file with its folder: a bare name that is unique among readable memos may still be shared
    with one the caller cannot see, and search, which sees every memo, would resolve it to none.
    """
    _check_access(store, security_policy, access_context)
    graph = stored_supersession_graph(store)
    index = graph.references if graph is not None else None
    if index is None:
        return ReferenceResolution(
            reference=reference, status="dangling",
            message="this store resolves no supersedes references, so none can be checked",
        )
    status, keys = index.match(reference, written_in)
    keys = [key for key in keys if key in index.nodes]
    shown = _readable_keys(index, keys, security_policy, access_context)
    if security_policy is not None and status in ("resolved", "ambiguous"):
        status = "dangling" if not shown else "resolved" if len(shown) == 1 else "ambiguous"
    candidates = [ReferenceCandidate(file=index.nodes[key][0], source=index.nodes[key][2]) for key in sorted(shown)]
    write = None
    if status == "resolved" and len(candidates) == 1:
        file = candidates[0].file
        stem = reference_stem_key(file)
        namesakes = sum(1 for named, _root, _source in index.nodes.values() if reference_stem_key(named) == stem)
        write = file.rsplit("/", 1)[-1] if namesakes == 1 and security_policy is None else file
    message = {
        "resolved": f"it names one memo; write `supersedes: {write}`",
        "ambiguous": f"it names {len(candidates)} memos; write the one meant with its folder, as listed",
        "dangling": "it names no memo in this tenant",
        "self": "it names the memo it would be written in",
    }.get(status, status)
    return ReferenceResolution(reference=reference, status=status, candidates=candidates, write=write, message=message)


def ambiguous_references(
    store: object,
    *,
    limit: int = 50,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> list[AmbiguousReference]:
    """The tenant's `supersedes:` references that name more than one memo, which search resolves to none.

    Under a policy a reference is listed only when the caller may read the memo it is written in
    and every memo it names: one ambiguous only because of a memo the caller cannot read would
    otherwise say that memo exists.
    """
    _check_access(store, security_policy, access_context)
    graph = stored_supersession_graph(store)
    index = graph.references if graph is not None else None
    if graph is None or index is None:
        return []
    found = []
    for claimant, references in sorted(graph.ambiguous_claims.items()):
        if claimant not in index.nodes:
            continue
        for reference in references:
            status, keys = index.match(reference, claimant)
            named = [claimant, *keys]
            if status == "ambiguous" and _readable_keys(index, named, security_policy, access_context) == named:
                found.append(AmbiguousReference(memo=index.nodes[claimant][0], reference=reference))
    return found[:limit]


def memory_inventory(
    store: PgVectorStore,
    *,
    limit: int = 5000,
    security_policy: SourceSecurityPolicy | None = None,
    access_context: AccessContext | None = None,
) -> InventoryResult:
    """Return a bounded, ordered inventory keyed by raw source content digests."""
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    ordered = sorted(store.source_raw_hashes().items())
    if security_policy is not None:
        if access_context is None:
            raise ValueError("access_context is required when security_policy is configured")
        if getattr(store, "tenant", None) != access_context.tenant:
            raise PermissionError("access context tenant does not match the store")
        ordered = [
            item for item in ordered if security_policy.decide(item[0], access_context).allowed
        ]
    return InventoryResult(
        entries=[
            InventoryEntry(source=source, sha256=digest) for source, digest in ordered[:limit]
        ],
        truncated=len(ordered) > limit,
    )
