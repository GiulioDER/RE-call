"""Tenant memory lifecycle and bounded administrative operations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall._env import runtime_environment
from recall.cache import erase_cached_digests, text_digests
from recall.confinement import anchored
from recall.current_state import MAX_CURRENT_STATE_RECORDS, project_current_state
from recall.errors import RecallError
from recall.fact_retraction import (
    FactErasure, add_memos_withdrawn_by_record, fact_ledger_for,
    forgotten_under_allowed_names, prepare_fact_erasure, read_each, recorded_names, stored_subject_rows,
)
from recall.lineage import canonical_sha256
from recall.observability import get_logger
from recall.provenance_controller import erasure_lock_for
from recall.security_policy import (
    AccessContext,
    SourceSecurityPolicy,
    refuse_foreign_context as _validate_security_context,
)
from recall.supersession_hold import HeldSupersession, claims_named
from recall.supersession_records import erasure_subjects
from recall.uploads import delete_staged_sources
from recall.memory_lifecycle_results import (
    FORGET_REPEAT_NAMES,
    WITHDRAW_REPEAT_NAMES,
    CurrentStateRecordModel,
    CurrentStateResult,
    ForgetResult,
    WithdrawResult,
)

from recall.memory_inspection import (
    ambiguous_references as ambiguous_references,
    memory_inventory as memory_inventory,
    memory_stats as memory_stats,
    resolve_served_reference as resolve_served_reference,
)

if TYPE_CHECKING:
    from recall.control_plane import ControlPlane
    from recall.current_state import CurrentStateProjection
    from recall.embeddings import Embedder
    from recall.generation_store import GenerationStore
    from recall.rescue_build import RescueStore
    from recall.stated_facts import StatedFactsReport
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
    """A forget or withdraw refused by the source policy or tenant check before anything was written.

    `denied_subjects` holds the denied names on the rows of the memos still indexed that the caller named by
    their source or a name they have now. No other is told: the refusal names what the caller typed
    (`_refused_as_named`).
    """

    def __init__(self, message: str, *, denied_subjects: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.denied_subjects = denied_subjects


class ErasureLockBusy(ErasurePreflightRefused):
    """A forget or withdraw that gave up waiting for the tenant's erasure lock, with nothing written."""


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
    return fact_ledger_for(store, runtime_environment())


@contextmanager
def _erasure_lock(store: PgVectorStore) -> Iterator[Any | None]:
    """The fact ledger's erasure lock, held exclusively for a whole forget or withdraw. Yields the
    ledger it resolved, or None for a store with none.

    Every fact application holds it shared from its card checks to its append
    (`recall.fact_ledger.PostgresFactLedger.erasure_lock`), so an assertion is either in this
    erase's plan or checked after its memo is gone, never appended in between and left
    unretracted (STAKES-003). Taken before anything is deleted; a wait for it that runs out raises
    `ErasureLockBusy`, and nothing is deleted. Nothing for a store with no ledger.
    """
    import psycopg

    with ExitStack() as held:
        try:
            ledger = _fact_ledger_for(store)
            held.enter_context(erasure_lock_for(ledger, shared=False))
        except psycopg.errors.LockNotAvailable as exc:
            raise ErasureLockBusy(
                "a fact application or another erasure of this tenant did not end in time"
            ) from exc
        yield ledger


def _forget_retractions(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    requested: list[str],
    to_delete: list[str],
    withdraw: bool = False,
    ledger: Any | None = None,
    may_use: Callable[[Collection[str]], set[str]] = set,
) -> FactErasure | None:
    """Prepare, before any chunk is deleted, the retraction and redaction this forget owes the
    fact ledger (with `withdraw`, a withdrawal in place of the retraction).

    None for a store with no ledger; otherwise `recall.fact_retraction.prepare_fact_erasure`,
    which states the rule, with the redactor `recall.fact_redaction.fact_redactor_for` resolves
    from the same environment. `ledger` is the one `_erasure_lock` yielded; without it, the store's
    is resolved here, so a caller that passes none still retracts.
    """
    from recall.fact_redaction import fact_redactor_for
    if ledger is None:
        ledger = _fact_ledger_for(store)
    if ledger is None:
        return None
    redactor = fact_redactor_for(store, runtime_environment())
    return prepare_fact_erasure(
        ledger, store, shadow_store, named=requested, erased=to_delete, redactor=redactor,
        withdraw=withdraw, may_use=may_use,
    )


def held_supersessions_named(store: PgVectorStore, name: str) -> list[HeldSupersession]:
    """The `supersedes:` declarations of the source `name` spells that wait for a person."""
    return claims_named(store.held_supersessions(), name)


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
    _preflight_erasure(store, sources, shadow_store, security_policy, security_context, verb="deletion")
    erasing = store.erasing() if isinstance(store, LiteStore) else nullcontext()
    pending = control_plane.erasure_session(store.tenant) if control_plane else nullcontext(None)
    with write_session(store, "forget"), _erasure_lock(store) as ledger, erasing, pending as scrub_pending:
        result = _forget_memory_unlocked(
            store, sources, shadow_store, scrub_pending, security_policy, security_context,
            erase_memo_requests=erase_memo_requests, name_rescue_roots=name_rescue_roots, ledger=ledger,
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
    """Queue `_after_lite_erasure`'s upkeep in the background (`recall.lite.upkeep.schedule_upkeep`).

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
    from recall.lite.upkeep import schedule_upkeep
    schedule_upkeep(store, embedder, env=runtime_environment())


def _after_lite_erasure(
    store: PgVectorStore, embedder: Embedder | None, message: str, *, restate: bool = False
) -> str:
    """`message`, after the upkeep `recall.lite.upkeep.after_write` gives a lite store whose
    memory an erasure changed, with the calibration it left in force. With `restate` (a withdrawal
    that appended a `withdrawn` event), the facts the memos state are recorded too: by that upkeep,
    or by `_restate_after_withdrawal` when it stopped before recording them or did not run.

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
        return _restate_after_withdrawal(store, message) if restate else message
    from recall.lite.upkeep import ATOMIC_RESCUE, after_write
    try:
        env = runtime_environment()
        upkeep = after_write(store, embedder, env=env, write_env=env, erasure=True)
    except Exception as exc:  # BROAD-CATCH: fail-open  # the erasure committed; raising would lose its receipt
        message = f"{message} Lite upkeep failed to start ({type(exc).__name__}); run `recall lite refresh`."
        return _restate_after_withdrawal(store, message) if restate else message
    if restate:
        message = (
            _with_stated_note(upkeep.stated, message) if upkeep.stated is not None
            else _restate_after_withdrawal(store, message)
        )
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

    note = erase_note(store)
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
    withdrew: list[bool] | None = None,
) -> WithdrawResult:
    """Withdraw memos that were a mistake: erase them as `forget_memory` does, and give back what
    they superseded (owner decision, 2026-10-22).

    Forgetting keeps retired what a memo retired; withdrawing does not. At the document layer the
    memo's `supersedes:` claims become void and whatever superseded it supersedes what it
    superseded instead (`recall.supersession.SupersessionRecord`); in the fact ledger each
    statement accepted on its evidence alone gets a `withdrawn` event and stops retiring what it
    superseded. While another memo still states the fact, a statement that superseded a value can be
    left in place, with no event, and goes on retiring it; naming every memo that states the fact in
    one call takes them all back (`recall.fact_ledger.plan_withdrawals`). Otherwise withdrawing the
    head of a line makes its predecessor current, withdrawing the middle splices the chain, and a
    memo forgotten or pruned earlier can be withdrawn by its file name if no other memo had that name,
    otherwise by its full source path; a generation store decides facts by memo name, which a full path
    does not separate. On every store the facts of a memo already forgotten are decided by its memo
    name, so withdrawing any memo that had that name, by its full source path too, can also withdraw
    them, under a source policy only when a memo is recorded under that name and the caller may erase each.

    `erase_memo_requests=False` is for an assistant memo withdrawn by its id
    (`recall_mcp.assistant.AssistantMemos.withdraw`), as `forget_memory`'s is for one forgotten.
    `embedder` is `forget_memory`'s. When a statement of the named memos is withdrawn, by this call
    or by an earlier withdrawal of them whose restate failed or was cut short
    (`recall.fact_retraction.FactErasure.withdrew`), which can free a value held back, the facts the
    served memos state are recorded once it has committed: by the lite upkeep when `embedder` runs
    one that records them, else by `_restate_after_withdrawal`. A caller that runs that upkeep itself
    next (`recall withdraw` on a lite store) passes `withdrew` and no `embedder`: `withdrew` receives
    that answer, this records nothing, and the caller records them with
    `_after_lite_erasure(restate=...)`.
    """
    from recall.backends import write_session
    from recall.lite import LiteStore

    _preflight_erasure(store, sources, shadow_store, security_policy, security_context, verb="withdrawal")
    erasing = store.erasing() if isinstance(store, LiteStore) else nullcontext()
    pending = control_plane.erasure_session(store.tenant) if control_plane else nullcontext(None)
    erasures: list[FactErasure] = []
    with write_session(store, "forget"), _erasure_lock(store) as ledger, erasing, pending as scrub_pending:
        result = _forget_memory_unlocked(
            store, sources, shadow_store, scrub_pending, security_policy, security_context,
            withdraw=True, erase_memo_requests=erase_memo_requests, name_rescue_roots=name_rescue_roots,
            erasures=erasures, ledger=ledger,
        )
    freed = any(erasure.withdrew() for erasure in erasures)
    if withdrew is not None:
        withdrew.append(freed)
        freed = False
    message = _with_checkpoint_note(store, result.message)
    if result.chunks_removed:
        message = _after_lite_erasure(store, embedder, message, restate=freed)
    elif freed:
        message = _restate_after_withdrawal(store, message)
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


def _restate_after_withdrawal(store: PgVectorStore, message: str) -> str:
    """`message`, after recording the facts the served memos of `store` state
    (`recall.stated_facts.reconcile_stated_facts`), with a note when it recorded one or failed.

    A memo that returned after generation gc removed it does not state a value another value had
    replaced while that replacement stands (`recall.stated_facts._current_request_ids`). Withdrawing
    the replacement frees it, and a withdrawal records it with this, or with the lite upkeep when
    that records the stated facts, before `withdraw_memory` or `recall withdraw` returns, so no later
    index, activation or refresh is needed to list it. When this reconcile fails, the note says so,
    and withdrawing the same memos again runs it again (`withdraw_memory`), unless a keyed
    `recall_withdraw` is sent with the same idempotency key, which replays the stored receipt: a
    new key, or the next stated reconcile, records it then. It runs after the
    withdrawal released the erasure lock, since a stated reconcile takes that lock shared; a caller
    holding the lite write lane around the withdrawal (an assistant memo, a keyed MCP erasure, whose
    receipt carries this message) still holds that lane. Never raises.
    """
    from recall.stated_facts import reconcile_stated_facts
    return _with_stated_note(reconcile_stated_facts(store, write_env=runtime_environment()), message)


def _with_stated_note(stated: StatedFactsReport, message: str) -> str:
    """`message`, saying what a stated reconcile recorded when it recorded a fact or failed."""
    return f"{message} Stated facts: {stated.summary()}." if stated.enabled and stated.facts_stated else message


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


def _denied_by_a_recorded_name(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    sources: list[str],
    security_policy: SourceSecurityPolicy,
    security_context: AccessContext,
) -> list[str]:
    """Those of `sources`, absolute ones the caller may name by their path or a file name, that have no
    row and a recorded name the policy denies (`recall.chunk_records.names_by_source`), or a
    supersession record with one. With a row its names decide (`authorize_erasure_sources`), so losing
    it to a prune must not lift that denial. A source that is its own recorded name denies nothing
    here: it refuses a path no rule allows (`denied_erasure_requests`), never a file name."""
    targets = [target for target in (store, shadow_store) if target is not None]
    held = {row[0] for target in targets if sources for row in stored_subject_rows(target, sources)}
    return [
        source for source, known_as in recorded_names(targets, [name for name in sources if name not in held]).items()
        if any(not security_policy.decide(name, security_context).allowed for name in known_as - {source})
    ]


def _refused_as_named(name: str) -> ErasureNotAuthorized:
    """The refusal of `name` as the caller typed it, telling nothing else known of the memo."""
    if anchored(name) or "://" in name:
        return ErasureNotAuthorized(f"source {name!r} is not authorized for erasure")
    return ErasureNotAuthorized(
        f"source {name!r} is not authorized for erasure by that name; a full source path is decided separately"
    )


def _verified_sources(rows: list[tuple[Any, ...]], security_policy: SourceSecurityPolicy) -> set[str]:
    """The sources of `_erasure_subject_rows` that `security_policy` verified on at least one row."""
    return {source for source, _file, digest in rows if digest == security_policy.digest}


def denied_erasure_requests(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    requested: list[str],
    security_policy: SourceSecurityPolicy,
    security_context: AccessContext,
) -> list[str]:
    """The `requested` spellings the policy does not let this caller erase, before they are resolved.

    A policy decides a memo by its root-relative name, so rules written on those names match no
    absolute source, which is the only spelling left for a memo whose name another memo also had. An
    absolute source no rule matches is therefore decided by every name known for it: its rows', its
    supersession records' and those that decide it once it has no row
    (`recall.chunk_records.names_by_source`). All must be allowed. A record that kept no name, one from
    rows no policy's index wrote, and rows none of which this policy verified each give the source
    itself, which no rule matches here, so they deny. A supersession record does not say whether a
    policy verified its name, so it may deny a source and never allows one that has neither a row nor
    another record. That source is denied like one never held, so a caller cannot tell the two apart.

    A rule that matches the source and denies it decides it alone. One that allows it lifts no denial
    on a name the source's rows or, once it has none, its records hold (`authorize_erasure_sources`).
    """
    denied = [source for source in requested if not security_policy.decide(source, security_context).allowed]
    unmatched = [
        source for source in denied
        if (anchored(source) or "://" in source)
        and security_policy.decide(source, security_context).classification is None
    ]
    if not unmatched:
        return denied
    names: dict[str, set[str]] = {}
    vouched: set[str] = set()
    for target in (store, shadow_store):
        if target is None:
            continue
        rows = stored_subject_rows(target, unmatched)
        stored = {source for source, _file, _digest in rows}
        for source in stored - _verified_sources(rows, security_policy):
            # A row this policy did not verify can carry a `file` its document chose, so only its
            # source names it.
            names.setdefault(source, set()).add(source)
        recorded = target.names_once_recorded(unmatched)
        vouched |= stored | recorded.keys()
        for known in (target.erasure_subjects(unmatched, recorded=True), recorded):
            for source, found in known.items():
                names.setdefault(source, set()).update(found)
    return [
        source for source in denied
        if source not in vouched
        or not all(security_policy.decide(name, security_context).allowed for name in names[source])
    ]


def authorize_erasure_sources(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    resolved: Mapping[str, list[str]],
    security_policy: SourceSecurityPolicy,
    security_context: AccessContext,
    *,
    withdraw: bool,
    requested: list[str],
) -> None:
    """Refuse an erasure unless the policy allows every name the sources about to go, those `resolved`
    gives for the `requested` names, are authorized by, before anything is deleted.

    Allowing the names a caller asked for is not enough: a name resolves to every source whose
    `file` or `source` it matches, and each of those rows is authorized by its own `file` (or its
    `source` without one), which can be a name the policy denies. A source with no row is decided by
    the file names its records give (`recall.chunk_records.names_by_source`) and, in a withdrawal, its
    supersession record's. One whose records hold none, or with no record at all (resolved from a
    build's manifest), is decided by its own name, whether the caller asked for that source or a shared
    name reached it. A `requested` source that `resolved` does not hold has no row to go, but its facts
    may still be erased, so its recorded names must be allowed as well. So must those of the memo a
    `requested` file name stands for by its records alone (`recall.fact_retraction.sole_recorded_sources`).
    """
    from recall.fact_retraction import chunk_targets, sole_recorded_sources

    to_delete = sorted({source for sources in resolved.values() for source in sources})
    subjects: dict[str, set[str]] = {}
    rows_by_target = [
        stored_subject_rows(target, to_delete) for target in (store, shadow_store)
        if target is not None and to_delete
    ]
    on_rows = erasure_subjects([(source, file) for rows in rows_by_target for source, file, _digest in rows])
    gone = [source for source in to_delete if source not in on_rows]
    for target in (store, shadow_store):
        if target is None:
            continue
        for source, names in target.erasure_subjects(to_delete, recorded=withdraw).items():
            subjects.setdefault(source, set()).update(names)
        if gone:
            for source, names in target.names_once_recorded(gone).items():
                # A source as its own name marks a file name no policy verified, which refuses a request
                # by path (`denied_erasure_requests`). Here the file names decide, else the source.
                subjects.setdefault(source, set()).update(names - {source})
    denied = [
        (name, source) for source in to_delete for name in subjects.get(source) or {source}
        if not security_policy.decide(name, security_context).allowed
    ]
    # A name the memo only once had must not tell the one it has now, nor that no policy verified it.
    asked = {source for source, names in on_rows.items() if not {source, *names}.isdisjoint(requested)}
    reportable = tuple(sorted({name for name, source in denied if source in asked and name in on_rows[source]}))
    if reportable:
        raise ErasureNotAuthorized(
            f"source {reportable[0]!r} is not authorized for erasure", denied_subjects=reportable
        )
    refused = {source for _name, source in denied}
    if any(source in on_rows and source not in subjects for source in refused):
        raise ErasureNotAuthorized("source authorization denied for an unverified source identity")
    unverified = {
        source for rows in rows_by_target for current in [_verified_sources(rows, security_policy)]
        for source, _file, digest in rows if source not in current and (digest is not None or source not in requested)
    }
    refused |= unverified - asked
    for name in requested:
        if not refused.isdisjoint(resolved.get(name, ())):
            raise _refused_as_named(name)
    if unverified:
        raise ErasureNotAuthorized("source identity must be verified before erasure; reindex under the current policy")
    sole = sole_recorded_sources(
        chunk_targets(store, shadow_store), [name for name in requested if name not in resolved]
    )
    rowless = {source: name for name, source in sole.items()}
    rowless.update({name: name for name in requested if name not in to_delete and (anchored(name) or "://" in name)})
    for source in _denied_by_a_recorded_name(store, shadow_store, list(rowless), security_policy, security_context):
        raise _refused_as_named(rowless[source])


def _preflight_erasure(
    store: PgVectorStore,
    sources: list[str],
    shadow_store: PgVectorStore | None,
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    *,
    verb: str,
) -> list[str]:
    """The requested names, deduplicated, once the request is valid and every one of them is the
    caller's to erase (`denied_erasure_requests`); raises otherwise. The names a request resolves to
    are authorized later, under the locks (`authorize_erasure_sources`)."""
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
        denied = denied_erasure_requests(store, shadow_store, requested, security_policy, security_context)
        if denied:
            raise ErasureNotAuthorized(f"source {denied[0]!r} is not authorized for erasure")
    return requested


def _erasure_texts(store: Any, sources: list[str]) -> list[tuple[str, dict[str, Any]]]:
    read = getattr(store, "texts_for_sources", None)
    return list(read(sources)) if sources and callable(read) else []


def _erase_compiled_graph(store: PgVectorStore, sources: list[str]) -> tuple[int, list[str]]:
    """Erase `sources` from the tenant's compiled graph under the configured root and every root a
    build of this store recorded; the artifacts removed and the roots not usable. On a failure the
    `CompiledGraphErasureIncomplete` raised carries those roots too."""
    from recall.compiled_graph.service import (
        CompiledGraphErasureIncomplete,
        erase_forgotten_sources,
    )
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
    A name no row has also finds a memo pruned while its `supersedes:` waited for a person, and in a
    withdrawal any name finds a memo with no rows that left a supersession record. Either is found by every
    name recorded for it, with every other memo recorded under that name, so that `refuse_ambiguous_names`
    sees them all. A name recorded only for a memo that still has rows under another finds nothing.
    """
    resolved = store.sources_for_identifiers(requested)
    if shadow_store is not None:
        shadow_resolved = shadow_store.sources_for_identifiers(requested)
        for identifier, values in shadow_resolved.items():
            bucket = resolved.setdefault(identifier, [])
            bucket.extend(value for value in values if value not in bucket)
    targets = [target for target in (store, shadow_store) if target is not None]
    unresolved = [name for name in requested if name not in resolved]
    add_memos_withdrawn_by_record(targets, unresolved, resolved, "pruned_sources_for_erasure")
    if withdraw:
        add_memos_withdrawn_by_record(targets, requested, resolved, "recorded_sources_for_identifiers")
    return resolved


def _may_erase_each_by_path(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    sources: list[str],
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    *,
    withdraw: bool,
) -> bool:
    """Whether the caller could erase every one of `sources` by its full path, and so may be told that
    they shared a name."""
    if security_policy is None:
        return True
    assert security_context is not None
    if denied_erasure_requests(store, shadow_store, sources, security_policy, security_context):
        return False
    try:
        authorize_erasure_sources(
            store, shadow_store, {source: [source] for source in sources}, security_policy, security_context,
            withdraw=withdraw, requested=sources,
        )
    except ErasureNotAuthorized:
        return False
    return True


def refuse_ambiguous_names(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    resolved: Mapping[str, list[str]],
    names: list[str],
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    *,
    withdraw: bool,
) -> None:
    """Refuse the first of `names` that `resolved` maps to more than one source. The refusal lists the
    sources only to a caller who could erase each by its path (`_may_erase_each_by_path`)."""
    for identifier in names:
        matches = sorted(set(resolved[identifier]))
        if len(matches) > 1:
            if not _may_erase_each_by_path(
                store, shadow_store, matches, security_policy, security_context, withdraw=withdraw
            ):
                raise _refused_as_named(identifier)
            raise ErasureRequestInvalid(
                f"source {identifier!r} is ambiguous; use an exact canonical source identifier "
                f"from {matches!r}"
            )


@dataclass
class _ErasureTargets:
    """What one erasure acts on: the names asked for, split by whether they resolved, and the
    sources they resolved to, together and by name."""

    requested: list[str]
    found: list[str]
    not_found: list[str]
    to_delete: list[str]
    resolved: dict[str, list[str]]


def _erasure_targets(
    store: PgVectorStore,
    sources: list[str],
    shadow_store: PgVectorStore | None,
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    *,
    withdraw: bool,
    verb: str,
) -> _ErasureTargets:
    """The sources an erasure deletes, once the request is valid, each of them is the caller's to
    erase, and no name it found is ambiguous; raises otherwise, before anything is written."""
    requested = _preflight_erasure(store, sources, shadow_store, security_policy, security_context, verb=verb)
    resolved = resolve_erasure_sources(store, requested, shadow_store, withdraw=withdraw)
    found = [source for source in requested if source in resolved]
    not_found = [source for source in requested if source not in resolved]
    to_delete = sorted({source for identifier in found for source in resolved[identifier]})
    if security_policy is not None:
        assert security_context is not None
        authorize_erasure_sources(
            store, shadow_store, resolved, security_policy, security_context,
            withdraw=withdraw, requested=requested
        )
    refuse_ambiguous_names(
        store, shadow_store, resolved, found, security_policy, security_context, withdraw=withdraw
    )
    return _ErasureTargets(requested, found, not_found, to_delete, resolved)


def _prepared_fact_erasure(
    store: PgVectorStore, shadow_store: PgVectorStore | None, targets: _ErasureTargets,
    withdraw: bool, ledger: Any | None,
    security_policy: SourceSecurityPolicy | None, security_context: AccessContext | None,
) -> FactErasure | None:
    """`_forget_retractions` for `targets`, which raises, before any chunk is deleted, when it fails.

    Under a policy a file name reaches what an earlier erasure left, a redacted card or an unfinished
    fact step, only when a record gives a memo that name and the caller could erase each such memo by its
    full path or by every name known of it (`forgotten_under_allowed_names`)."""

    def may_use(names: Collection[str]) -> set[str]:
        if security_policy is None or not names:
            return set(names)
        assert security_context is not None
        decide = partial(security_policy.decide, context=security_context)
        had = read_each([store, shadow_store], ("sources_once_named", "sources_forgotten_as"), sorted(names))
        by_path = cache(lambda source: _may_erase_each_by_path(
            store, shadow_store, [source], security_policy, security_context, withdraw=withdraw))
        by_name = cache(lambda source: by_path(source) or forgotten_under_allowed_names(store, shadow_store, source, decide))
        return {name for name in names if (
            all(map(by_path, had.get(name, ()))) if anchored(name) or "://" in name
            else name in had and all(map(by_name, had[name])))}

    try:
        return _forget_retractions(store, shadow_store, targets.requested, targets.to_delete, withdraw, ledger, may_use)
    except Exception:  # BROAD-CATCH: error-translation
        _log.exception(
            "fact retraction plan failed before chunk deletion for tenant %r",
            getattr(store, "tenant", None),
        )
        # A deletion without its recovery aliases would make an absolute-source retry
        # irrecoverable. A preparation failure therefore leaves the chunks in place.
        raise


def _reportable_shared_names(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    shared_names: Mapping[str, set[str]],
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    *,
    withdraw: bool,
) -> list[str]:
    """The names of `FactErasure.shared_names` this caller may be told left a fact or saved evidence in place.

    That says a memo had the name, so under a policy it is said only when the policy would let the
    caller erase every memo that had it by its full source path. Any other name is answered like one
    no memo had.
    """
    return [
        name for name in sorted(shared_names)
        if _may_erase_each_by_path(
            store, shadow_store, sorted(shared_names[name]), security_policy, security_context, withdraw=withdraw
        )
    ]


@dataclass
class _ErasedText:
    """What the caches hold of the rows an erasure deletes: the digests the embedding cache keys
    them by, and the texts the atomic rescue keys its views by."""

    digests: set[str]
    rescue_texts: list[str]


def _read_erased_text(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    to_delete: list[str],
    rescue_store: RescueStore | None,
) -> _ErasedText:
    """Read, before the rows go, what the caches must erase once they have."""
    # Both caches need the primary texts before deletion, even when a rescue root is only
    # discovered afterwards. The embedding cache also needs contextual embedding metadata.
    primary_texts = _erasure_texts(store, to_delete)
    digests = text_digests(primary_texts)
    digests.update(text_digests(_erasure_texts(shadow_store, to_delete)))
    rescue_texts = [text for text, _ in primary_texts] if rescue_store is not None else []
    return _ErasedText(digests, rescue_texts)


@dataclass
class _RescueRoots:
    """The atomic rescue roots an erasure erases under, as its latest lookup found them; a root
    stays unreached from the lookup that could not use it until a later one can."""

    usable: list[Path] = field(default_factory=list)
    unreached: dict[Path, tuple[str, bool]] = field(default_factory=dict)
    unread: bool = False

    def refresh(self, rescuer: RescueStore) -> None:
        found = rescuer.atomic_rescue_roots(runtime_environment())
        self.unread = found.unread
        usable = set(found.usable)
        unavailable = {Path(raw): (raw, False) for raw in found.unchecked}
        unavailable.update({Path(raw): (raw, True) for raw in found.unreached})
        self.usable = sorted((set(self.usable) - unavailable.keys()) | usable)
        self.unreached.update(unavailable)
        for root in usable:
            self.unreached.pop(root, None)


def _delete_chunks(
    store: PgVectorStore,
    shadow_store: PgVectorStore | None,
    to_delete: list[str],
    *,
    withdraw: bool,
    erased: _ErasedText,
    roots: _RescueRoots,
) -> int:
    """Delete the rows of `to_delete`, as the store's kind deletes them: the chunks removed."""
    from recall.generation_store import GenerationStore
    from recall.lite import LiteStore
    from recall.store import PgVectorStore

    if to_delete and isinstance(store, GenerationStore) and shadow_store is None:
        return _delete_generation_sources(store, to_delete, withdraw=withdraw, erased=erased, roots=roots)
    if to_delete and shadow_store is not None:
        if isinstance(store, PgVectorStore):
            return store.delete_sources_across(
                [store.table, shadow_store.table], to_delete, withdraw=withdraw, erase=True
            )
        if isinstance(store, LiteStore):
            return store.delete_sources_across(
                [store.table, shadow_store.table], to_delete, withdraw=withdraw, mark_forgotten=True
            )
        return store.delete_sources_across(
            [store.table, shadow_store.table], to_delete, withdraw=withdraw
        )
    if isinstance(store, LiteStore):
        # A person's forget or withdraw, so the file stays out of the next refresh of its folder.
        return store.delete_sources(to_delete, withdraw=withdraw, mark_forgotten=True) if to_delete else 0
    if isinstance(store, PgVectorStore):
        return store.delete_sources(to_delete, withdraw=withdraw, erase=True) if to_delete else 0
    return store.delete_sources(to_delete, withdraw=withdraw) if to_delete else 0


def _delete_generation_sources(
    store: GenerationStore,
    to_delete: list[str],
    *,
    withdraw: bool,
    erased: _ErasedText,
    roots: _RescueRoots,
) -> int:
    """`_delete_chunks` for a generation store, which commits source by source and returns the
    text it deleted: added to `erased`, or erased from the caches when a later source fails."""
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
                roots.refresh(store)
                store.erase_atomic_rescue(roots.usable, [text for text, _ in erased_texts], to_delete)
            except Exception:  # BROAD-CATCH: error-translation
                _log.exception("atomic rescue cleanup failed after partial deletion for tenant %r", store.tenant)
            try:
                _erase_compiled_graph(store, to_delete)
            except Exception:  # BROAD-CATCH: error-translation
                _log.exception("compiled graph cleanup failed after partial deletion for tenant %r", store.tenant)
        raise
    # A build can commit while deletion waits for its source lock. Purge those actual rows.
    erased.digests.update(text_digests(erased_texts))
    erased.rescue_texts.extend(text for text, _ in erased_texts)
    return chunks_removed


def _scrub_outbox(store: PgVectorStore, scrub_pending: Callable[[list[str]], int], names: list[str]) -> int:
    """The pending replay records of `names` scrubbed from the migration outbox; -1 on a failure."""
    try:
        return scrub_pending(names)
    except Exception:  # BROAD-CATCH: error-translation
        _log.exception("outbox scrub failed after chunk deletion for tenant %r", store.tenant)
        return -1


def _erase_facts(store: PgVectorStore, erasure: FactErasure) -> tuple[int, int]:
    """The facts retracted (or withdrawn), then the facts whose values were redacted; -1 for a
    step that failed, and for the redaction when the retraction did."""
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
        return facts_retracted, -1
    try:
        return facts_retracted, erasure.redact()
    except Exception:  # BROAD-CATCH: error-translation
        _log.exception(
            "fact value redaction failed after chunk deletion for tenant %r", store.tenant
        )
        return facts_retracted, -1


def _remove_staged_uploads(store: PgVectorStore, to_delete: list[str]) -> int:
    """The staged upload files of `to_delete` removed; -1 on a failure."""
    try:
        return delete_staged_sources(store.tenant, to_delete)
    except Exception:  # BROAD-CATCH: error-translation
        _log.exception(
            "staged upload cleanup failed after chunk deletion for tenant %r", store.tenant
        )
        return -1


def _erase_embedding_cache(store: PgVectorStore, digests: set[str]) -> tuple[int, int]:
    """The embedding cache entries of `digests` erased (-1 on a failure), and the entries it
    holds with no digest, which a forget cannot check."""
    try:
        # The vectors of the deleted text, which the content-addressed embedding cache would
        # otherwise keep until eviction, under every embedder identity that embedded it.
        return erase_cached_digests(digests)
    except Exception:  # BROAD-CATCH: error-translation
        _log.exception(
            "embedding cache erasure failed after chunk deletion for tenant %r", store.tenant
        )
        return -1, 0


def _erase_rescue(
    store: PgVectorStore,
    rescue_store: RescueStore,
    roots: _RescueRoots,
    texts: list[str],
    to_delete: list[str],
) -> tuple[int, int, list[str], str]:
    """The atomic rescue view sets erased (-1 on a failure), the artifacts removed, the roots
    that failed, and the sentence that names a failure's type, or ""."""
    from recall.atomic_artifact import AtomicRescueArtifactError

    try:
        # A writer can record a new root between the first lookup and committed deletion.
        roots.refresh(rescue_store)
        views, artifacts, failed_roots = rescue_store.erase_atomic_rescue(roots.usable, texts, to_delete)
    except Exception as exc:  # BROAD-CATCH: error-translation
        _log.exception(
            "atomic rescue erasure failed after chunk deletion for tenant %r", store.tenant
        )
        if isinstance(exc, AtomicRescueArtifactError):
            # The message reaches MCP clients, so it names only the type, as a failed refresh
            # does (#1379); the text is in the log line above.
            return -1, 0, [], f"The rescue raised {type(exc).__name__}; its message is in this host's log."
        return -1, 0, [], ""
    return views, artifacts, failed_roots, ""


def _erase_from_compiled_graph(store: PgVectorStore, names: list[str]) -> tuple[int, list[str]]:
    """`_erase_compiled_graph` for `names`: the artifacts removed (-1 on a failure), and the roots
    it could not erase under."""
    try:
        return _erase_compiled_graph(store, names)
    except Exception as exc:  # BROAD-CATCH: error-translation  # the chunks are gone; the message names what is left
        _log.exception("compiled graph erasure failed after chunk deletion for tenant %r", store.tenant)
        return -1, list(getattr(exc, "unreached", []))


def _erase_memo_requests(store: PgVectorStore, requested: list[str], to_delete: list[str]) -> int:
    """The memo request journal entries erased for the assistant memos this store held; -1 on a
    failure."""
    from recall.lite.assistant_memos import forget_memo_requests

    try:
        # Only memos this store held: what it deleted now, and requested names it recorded
        # deleting earlier (a re-run after a failure here finds no rows left).
        journal_sources = sorted({*to_delete, *_recorded_memo_journals(store, requested)})
        recorded_roots = getattr(store, "recorded_memo_journal_roots", None)
        index_roots = recorded_roots(journal_sources) if callable(recorded_roots) else {}
        return forget_memo_requests(journal_sources, index_roots=index_roots)
    except Exception:  # BROAD-CATCH: error-translation
        _log.exception(
            "memo request journal erasure failed after chunk deletion for tenant %r", store.tenant
        )
        return -1


@dataclass
class _ErasureOutcome:
    """What each step after the delete did, as its count, -1 for a step that failed, the names
    `_reportable_shared_names` lets the message report, and those asked for a memo in
    `FactErasure.untraced`."""

    chunks_removed: int
    outbox_events_scrubbed: int
    facts_retracted: int
    facts_redacted: int
    staged_files_removed: int
    cache_entries_erased: int
    cache_entries_undigested: int
    rescue_views_erased: int
    rescue_artifacts_removed: int
    failed_roots: list[str]
    rescue_failure: str
    compiled_graph_names: list[str]
    compiled_graph_removed: int
    compiled_graph_unreached: list[str]
    memo_requests_erased: int
    shared_names: list[str]
    untraced_names: list[str]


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
    erasures: list[FactErasure] | None = None,
    ledger: Any | None = None,
) -> ForgetResult:
    """`forget_memory` (or with `withdraw`, `withdraw_memory`) without the lite store's write
    lane; call one of those. `erasures` receives the fact erasure it ran, if any; `ledger` is
    `_forget_retractions`'s."""
    from recall.rescue_build import RescueStore

    verb, did = ("withdrawal", "Withdrew") if withdraw else ("deletion", "Forgot")
    targets = _erasure_targets(
        store, sources, shadow_store, security_policy, security_context, withdraw=withdraw, verb=verb
    )
    erasure = _prepared_fact_erasure(store, shadow_store, targets, withdraw, ledger, security_policy, security_context)
    if erasures is not None and erasure is not None:
        erasures.append(erasure)
    shared_names = _reportable_shared_names(
        store, shadow_store, erasure.shared_names, security_policy, security_context, withdraw=withdraw
    ) if erasure is not None else []
    untraced_names = [
        name for name in targets.found if not erasure.untraced.isdisjoint(targets.resolved[name])
    ] if erasure is not None else []
    rescue_store = store if isinstance(store, RescueStore) else None
    erased = _read_erased_text(store, shadow_store, targets.to_delete, rescue_store)
    roots = _RescueRoots()
    if rescue_store is not None and targets.to_delete:
        roots.refresh(rescue_store)
    if erase_memo_requests:
        # Before the rows go, for the same reason: the record is how a re-run, which finds no
        # rows, may still name these memos to the journal erasure below.
        _record_memo_journals(store, targets.to_delete, shadow_store)
    chunks_removed = _delete_chunks(
        store, shadow_store, targets.to_delete, withdraw=withdraw, erased=erased, roots=roots
    )
    names = sorted({*targets.requested, *targets.to_delete})
    outbox_events_scrubbed = _scrub_outbox(store, scrub_pending, names) if scrub_pending is not None else 0
    facts_retracted, facts_redacted = _erase_facts(store, erasure) if erasure is not None else (0, 0)
    staged_files_removed = _remove_staged_uploads(store, targets.to_delete)
    cache_entries_erased, cache_entries_undigested = _erase_embedding_cache(store, erased.digests)
    rescue_views_erased, rescue_artifacts_removed, failed_roots, rescue_failure = 0, 0, list[str](), ""
    if rescue_store is not None and chunks_removed:
        rescue_views_erased, rescue_artifacts_removed, failed_roots, rescue_failure = _erase_rescue(
            store, rescue_store, roots, erased.rescue_texts, targets.to_delete
        )
    # Whether or not rows went now: a re-run after a failed erasure finds none, and the requested
    # names are how it still reaches what the compiled graph kept of them.
    compiled_graph_removed, compiled_graph_unreached = _erase_from_compiled_graph(store, names)
    memo_requests_erased = (
        _erase_memo_requests(store, targets.requested, targets.to_delete) if erase_memo_requests else 0
    )
    outcome = _ErasureOutcome(
        chunks_removed=chunks_removed,
        outbox_events_scrubbed=outbox_events_scrubbed,
        facts_retracted=facts_retracted,
        facts_redacted=facts_redacted,
        staged_files_removed=staged_files_removed,
        cache_entries_erased=cache_entries_erased,
        cache_entries_undigested=cache_entries_undigested,
        rescue_views_erased=rescue_views_erased,
        rescue_artifacts_removed=rescue_artifacts_removed,
        failed_roots=failed_roots,
        rescue_failure=rescue_failure,
        compiled_graph_names=names,
        compiled_graph_removed=compiled_graph_removed,
        compiled_graph_unreached=compiled_graph_unreached,
        memo_requests_erased=memo_requests_erased,
        shared_names=[name for name in shared_names if erasure is not None and name in erasure.shared_names],
        untraced_names=untraced_names,
    )
    return ForgetResult(
        chunks_removed=chunks_removed,
        sources_removed=targets.found,
        sources_not_found=targets.not_found,
        message=_erasure_message(
            store, targets, outcome, roots, did=did, withdraw=withdraw, name_rescue_roots=name_rescue_roots
        ),
        outbox_events_scrubbed=outbox_events_scrubbed,
        staged_files_removed=staged_files_removed,
        facts_retracted=facts_retracted,
        facts_redacted=facts_redacted,
    )


def _erasure_message(
    store: PgVectorStore,
    targets: _ErasureTargets,
    outcome: _ErasureOutcome,
    roots: _RescueRoots,
    *,
    did: str,
    withdraw: bool,
    name_rescue_roots: bool,
) -> str:
    """The erasure's message: what it removed, then a note or a warning for each later step.
    Without `name_rescue_roots`, host paths go to the server log and the message counts them."""
    return (
        _erasure_summary(targets, outcome, did)
        + _untraced_facts_note(outcome)
        + _shared_names_note(outcome, withdraw)
        + _cleanup_notes(outcome, withdraw)
        + _compiled_graph_notes(store, outcome, name_rescue_roots)
        + _rescue_notes(store, outcome, roots, name_rescue_roots)
        + _memo_request_note(outcome)
    )


def _erasure_summary(targets: _ErasureTargets, outcome: _ErasureOutcome, did: str) -> str:
    source_count = len(targets.to_delete)
    if targets.found and targets.not_found:
        return (
            f"{did} {outcome.chunks_removed} chunk(s) from {source_count} source(s); "
            f"{len(targets.not_found)} source(s) not found: {', '.join(targets.not_found)}."
        )
    if targets.found:
        return f"{did} {outcome.chunks_removed} chunk(s) from {source_count} source(s)."
    return f"No matching source(s) found — nothing deleted: {', '.join(targets.not_found)}."


def _untraced_facts_note(outcome: _ErasureOutcome) -> str:
    """The note for the memos of a withdrawal that left no record of their chunks, whatever it did to
    the others. They are named as the caller named them, once it may erase them."""
    if not outcome.untraced_names:
        return ""
    return (
        f" NOTE: no chunk and no record of chunks was left of {', '.join(map(repr, outcome.untraced_names))}. "
        "A fact that cites such a memo under another name could not be traced: if there is one, "
        "recall_current_facts may still list it."
    )


def _shared_names_note(outcome: _ErasureOutcome, withdraw: bool) -> str:
    """The note for the file names that left a fact or saved evidence in place (`FactErasure.shared_names`).
    None when the fact step failed: its warning asks for a repeat, which says it."""
    if not outcome.shared_names or min(outcome.facts_retracted, outcome.facts_redacted) < 0:
        return ""
    call = "withdraw" if withdraw else "forget"
    return (
        f" NOTE: this {call} left in place a fact or saved evidence of a memo that had the file name "
        f"{' or '.join(map(repr, outcome.shared_names))}, which is not enough to erase it; "
        f"to {call} that memo, repeat with its full source path."
    )


def _cleanup_notes(outcome: _ErasureOutcome, withdraw: bool) -> str:
    """The notes for the outbox, the fact ledger, the staged uploads and the embedding cache."""
    message = ""
    repeat_names = WITHDRAW_REPEAT_NAMES if withdraw else FORGET_REPEAT_NAMES
    if outcome.outbox_events_scrubbed < 0:
        message += (
            " WARNING: the chunk deletion succeeded but scrubbing the migration outbox failed; "
            "re-run this forget before the next replay or the text may be restored."
        )
    elif outcome.outbox_events_scrubbed:
        message += f" Scrubbed {outcome.outbox_events_scrubbed} pending replay record(s)."
    if outcome.facts_retracted < 0 and withdraw:
        message += (
            " WARNING: withdrawing the facts these sources supported failed; re-run this "
            f"withdraw with {repeat_names}, or recall_current_facts keeps their state."
        )
    elif outcome.facts_retracted < 0:
        message += (
            " WARNING: retracting the facts these sources supported failed; re-run this forget "
            f"with {repeat_names}, or recall_current_facts keeps listing them."
        )
    elif outcome.facts_retracted and withdraw:
        message += f" Withdrew {outcome.facts_retracted} fact(s) that no other memo currently supports."
    elif outcome.facts_retracted:
        message += f" Retracted {outcome.facts_retracted} fact(s) that no other memo currently supports."
    if outcome.facts_redacted < 0:
        message += (
            " WARNING: erasing the fact values these sources supplied failed, so they stay in the "
            f"fact ledger; re-run this {'withdraw' if withdraw else 'forget'} with {repeat_names}, "
            "to erase them."
        )
    elif outcome.facts_redacted:
        message += f" Erased the values of {outcome.facts_redacted} fact(s) from the fact ledger."
    if outcome.staged_files_removed < 0:
        message += (
            " WARNING: the chunk deletion succeeded but staged upload cleanup failed; "
            "remove the surviving staged files before the next index or the text may be restored."
        )
    elif outcome.staged_files_removed:
        message += f" Removed {outcome.staged_files_removed} staged upload file(s)."
    if outcome.cache_entries_erased < 0:
        message += (
            " WARNING: the chunk deletion succeeded but erasing their vectors from the embedding "
            "cache failed, so it still holds them, and a re-run finds no rows to erase them by; "
            "delete the cache file (RECALL_EMBED_CACHE, or the platform default), which costs "
            "only a re-embed."
        )
    elif outcome.cache_entries_erased:
        message += f" Erased {outcome.cache_entries_erased} cached embedding(s) of the deleted text."
    if outcome.cache_entries_undigested:
        message += (
            f" WARNING: the embedding cache holds {outcome.cache_entries_undigested} embedding(s) that "
            "record no digest of their text (written by 0.15.0 or earlier), which a forget cannot "
            "find, so the deleted text's vectors may be among them; delete the cache file "
            "(RECALL_EMBED_CACHE, or the platform default) once to clear them, which costs only "
            "a re-embed."
        )
    return message


def _compiled_graph_notes(store: PgVectorStore, outcome: _ErasureOutcome, name_rescue_roots: bool) -> str:
    message = ""
    if outcome.compiled_graph_removed < 0:
        from recall.compiled_graph.service import ROOT_ENV as COMPILED_GRAPH_ROOT_ENV

        if name_rescue_roots:
            names = ", ".join(outcome.compiled_graph_names)
        else:
            # The resolved names are host paths, which stay in the server log (CCA SEC-002, #1379).
            _log.warning(
                "compiled graph erasure to re-run for tenant %r: %s", store.tenant, outcome.compiled_graph_names
            )
            names = f"the {len(outcome.compiled_graph_names)} source name(s) the server log names"
        message += (
            " WARNING: the chunk deletion succeeded but erasing them from the compiled graph failed, "
            f"so records quoting them may remain under {COMPILED_GRAPH_ROOT_ENV}; re-run this forget "
            f"naming {names}."
        )
    elif outcome.compiled_graph_removed:
        message += f" Removed {outcome.compiled_graph_removed} compiled graph artifact(s) quoting the deleted text."
    if outcome.compiled_graph_unreached:
        if name_rescue_roots:
            where = ", ".join(outcome.compiled_graph_unreached)
        else:
            # Host paths stay on the host, as for the rescue roots below (CCA SEC-002, #1379).
            _log.warning(
                "compiled graph roots left unerased for tenant %r: %s", store.tenant, outcome.compiled_graph_unreached
            )
            where = f"{len(outcome.compiled_graph_unreached)} root(s) the server log names"
        message += (
            " WARNING: compiled graph roots that are not usable or not reachable from this host "
            f"(configured or recorded by a build) were not erased, so records quoting the deleted "
            f"text may remain there: {where}."
        )
    return message


def _rescue_notes(
    store: PgVectorStore, outcome: _ErasureOutcome, roots: _RescueRoots, name_rescue_roots: bool
) -> str:
    message = ""
    failed_roots = outcome.failed_roots
    if outcome.rescue_views_erased < 0:
        message += (
            " WARNING: the chunk deletion succeeded but erasing them from the atomic rescue failed, "
            "so cleanup under RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT remains incomplete. "
            "Confirm artifact ownership before removing shared folders."
        )
        if outcome.rescue_failure:
            message += f" {outcome.rescue_failure}"
    elif outcome.rescue_views_erased or outcome.rescue_artifacts_removed:
        message += (
            f" Erased {outcome.rescue_views_erased} atomic rescue view set(s) and removed "
            f"{outcome.rescue_artifacts_removed} rescue artifact(s) built with the deleted text."
        )
    unreachable_names = sorted(name for name, recorded in roots.unreached.values() if recorded)
    unchecked_names = sorted(name for name, recorded in roots.unreached.values() if not recorded)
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
    if outcome.chunks_removed and roots.unread:
        message += (
            " WARNING: the record of where this tenant's atomic rescue was built could not be read, "
            "so it may still hold the deleted text's vectors in micro-views.sqlite and the generation "
            "folders under its root; delete them there, which costs only a rebuild."
        )
    if outcome.chunks_removed:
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
    return message


def _memo_request_note(outcome: _ErasureOutcome) -> str:
    if outcome.memo_requests_erased < 0:
        return (
            " WARNING: the chunk deletion succeeded but erasing the memo request journal failed, "
            "so it still holds hashes of the memo; re-run this forget with the same source names."
        )
    return ""
