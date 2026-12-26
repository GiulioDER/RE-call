"""MCP local filesystem indexing boundary."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from pathlib import Path
import re
from typing import TYPE_CHECKING, TypedDict

from pydantic import Field

from recall._env import strict_bool
from recall.cache import default_cache
from recall.confinement import within
from recall.context import context_policy_for_profile
from recall.embeddings import Embedder, embedding_profile_id
# The budget lives in `recall.index_budget`, shared with the lite store's automatic refresh; the
# constants stay importable from here (and from `recall_mcp.service`) for existing callers.
from recall.index_budget import DEFAULT_MAX_INDEX_BYTES as DEFAULT_MAX_INDEX_BYTES
from recall.index_budget import DEFAULT_MAX_INDEX_FILES as DEFAULT_MAX_INDEX_FILES
from recall.index_budget import budget_from_env, budget_refusal
from recall.errors import RecallError
from recall.index import Chunker, Indexer, IndexStats, ShadowIndexTarget, candidate_files, chunk_text
from recall.index_lock import ConcurrentIndex, single_writer
from recall.observability import get_logger
from recall.runtime_route import RouteConfigurationError, resolve_runtime_route
from recall.security_policy import AccessContext, SourceSecurityPolicy
from recall.supersession_hold import held_note
from recall.application.models import IndexResult
from recall_mcp.settings import runtime_environment

if TYPE_CHECKING:
    from recall.control_plane import ControlPlane
    from recall.store import PgVectorStore

_log = get_logger("mcp.service")
REDACTED_PATH = "<server index root>"


def _scrub_paths(message: str, *paths: Path) -> str:
    """Replace server-side absolute paths in an indexing error."""
    for path in paths:
        raw = str(path)
        for form in (raw, raw.replace("\\", "\\\\")):
            if form:
                message = message.replace(form, REDACTED_PATH)
    return message


CandidateFiles = Callable[..., list[Path]]
CandidateFilesProvider = Callable[[], CandidateFiles]
_candidate_files_provider: CandidateFilesProvider | None = None


def _set_candidate_files_provider(provider: CandidateFilesProvider) -> None:
    """Register a compatibility provider without making this boundary import its facade."""
    global _candidate_files_provider
    _candidate_files_provider = provider


class IndexPreflightError(ValueError, RecallError):
    """Index request was refused before the indexer could write corpus state."""


class CorpusDiagnosticOptions(TypedDict, total=False):
    include_corpus_diagnostics: bool


class IndexReceipt(IndexResult):
    corpus_diagnostics_note: str = Field(default="", exclude=True)


def _is_lite(store: object) -> bool:
    from recall.lite import LiteStore

    return isinstance(store, LiteStore)


def _staged_upload_parts(uploads: Path, path: Path) -> tuple[str, ...] | None:
    resolved = within(uploads, path)
    if resolved is not None:
        return resolved.relative_to(uploads).parts
    # POSIX realpath can preserve alternate case on a case-insensitive volume.
    prefix = uploads.parts
    parts = path.parts
    if tuple(part.casefold() for part in parts[:len(prefix)]) != tuple(part.casefold() for part in prefix):
        return None
    try:
        if Path(*parts[:len(prefix)]).samefile(uploads):
            return parts[len(prefix):]
    except (FileNotFoundError, NotADirectoryError):
        return None
    return None


def _foreign_upload(uploads: Path, path: Path, tenant: str | None) -> bool:
    parts = _staged_upload_parts(uploads, path)
    return bool(parts and parts[0] != tenant)


def index_memory(
    store: PgVectorStore,
    embedder: Embedder,
    path: str,
    on_measured: Callable[[int, int], None] | None = None,
    shadow_store: PgVectorStore | None = None,
    shadow_embedder: Embedder | None = None,
    control_plane: ControlPlane | None = None,
    glob: str | None = None,
    chunker: Chunker = chunk_text,
    security_policy: SourceSecurityPolicy | None = None,
    security_context: AccessContext | None = None,
    env: Mapping[str, str] | None = None,
    candidate_files_fn: CandidateFiles | None = None,
    lane_purpose: str = "index",
    source_namespace: str | None = None,
    *,
    include_corpus_diagnostics: bool = True,
) -> IndexResult:
    """Index a markdown file or folder into memory; return counts plus a human message.

    On a lite store the whole run (read hashes, embed, write, prune, calibrate) holds the file's
    write lane, so two servers indexing one file take turns (`recall.lite.writer_lock`).

    `on_measured` receives the file count and total bytes once the writer's lock is held and before
    anything is written, so a caller that charges there never charges a run refused as busy.
    """
    from recall.backends import write_session
    from recall.lite import LiteWriterBusy

    if source_namespace is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", source_namespace):
            raise IndexPreflightError("source_namespace must contain 1 to 64 safe characters")
        if security_policy is not None:
            raise IndexPreflightError(
                "stable source namespaces are not supported with source security policies; "
                "use a reviewed source manifest instead"
            )

    try:
        with write_session(store, lane_purpose):
            guard = single_writer(store, env=env) if source_namespace is not None and not _is_lite(store) else nullcontext()
            with guard:
                return _index_memory_unlocked(
                    store, embedder, path, on_measured, shadow_store, shadow_embedder, control_plane, glob,
                    chunker, security_policy, security_context, env, candidate_files_fn,
                    lane_purpose=lane_purpose,
                    _publication_namespace=source_namespace,
                    include_corpus_diagnostics=include_corpus_diagnostics,
                )
    except (ConcurrentIndex, LiteWriterBusy) as busy:
        _log.warning("index of %r failed: %s", path, busy)
        raise


def _index_memory_unlocked(
    store: PgVectorStore,
    embedder: Embedder,
    path: str,
    on_measured: Callable[[int, int], None] | None = None,
    shadow_store: PgVectorStore | None = None,
    shadow_embedder: Embedder | None = None,
    control_plane: ControlPlane | None = None,
    glob: str | None = None,
    chunker: Chunker = chunk_text,
    security_policy: SourceSecurityPolicy | None = None,
    security_context: AccessContext | None = None,
    env: Mapping[str, str] | None = None,
    candidate_files_fn: CandidateFiles | None = None,
    *,
    lane_purpose: str = "index",
    _publication_namespace: str | None = None,
    include_corpus_diagnostics: bool = True,
) -> IndexResult:
    """`index_memory` without the lite store's write lane; call `index_memory`."""
    values = dict(runtime_environment() if env is None else env)
    _refuse_generation_route(values)
    root, target, uploads, tenant = _confined_index_target(store, path, values)
    reserve_uploads = security_policy is not None and lane_purpose == "index"
    if reserve_uploads and uploads is not None and _staged_upload_parts(uploads, target) is not None:
        raise IndexPreflightError("staged uploads must be indexed through recall_ingest")
    if uploads is not None and _foreign_upload(uploads, target, tenant):
        raise IndexPreflightError("cannot index uploads belonging to another tenant")
    if not target.exists():
        raise IndexPreflightError(f"path not found: {path!r}")

    files, total_bytes = _measured_index_files(
        path, target, uploads, tenant, reserve_uploads, values, glob, candidate_files_fn
    )
    # A caller-selected filesystem target cannot define the policy namespace. A staged package
    # has its own server-created root, so legacy ingest keeps its package-relative names.
    key_root = root if _is_lite(store) or (security_policy is not None and lane_purpose == "index") else None
    if security_policy is not None:
        _refuse_denied_sources(files, key_root, target, security_policy, security_context)

    # `index_memory` already holds the lock of a namespaced upload, and it is not reentrant.
    lock = single_writer(store, env=values) if _publication_namespace is None else nullcontext()
    with lock:
        if on_measured is not None:
            on_measured(len(files), total_bytes)
        if _publication_namespace is not None:
            target, files = _publish_staged_upload(root, target, files, _publication_namespace)
        stats = _run_indexer(
            store, embedder, path, root, target, files, key_root, values,
            shadow_store=shadow_store,
            shadow_embedder=shadow_embedder,
            control_plane=control_plane,
            chunker=chunker,
            security_policy=security_policy,
            security_context=security_context,
            lane_purpose=lane_purpose,
        )
    return _index_receipt(
        store, embedder, values, stats, security_policy,
        include_corpus_diagnostics=include_corpus_diagnostics,
    )


def _refuse_generation_route(values: Mapping[str, str]) -> None:
    """Refuse filesystem indexing when the runtime route builds immutable generations instead."""
    try:
        route = resolve_runtime_route(
            values,
            enterprise=strict_bool(
                values.get("RECALL_ENTERPRISE_CONTROL_PLANE"),
                name="RECALL_ENTERPRISE_CONTROL_PLANE",
            )
        )
    except RouteConfigurationError as exc:
        raise IndexPreflightError(str(exc)) from exc
    if route.uses_generation:
        if route.environment == "production":
            raise IndexPreflightError(
                "local filesystem indexing is development-only; production ingestion requires an "
                "immutable S3 manifest"
            )
        raise IndexPreflightError(
            "legacy filesystem indexing is disabled on the generation route; build an immutable "
            "manifest and use generation build"
        )


def _confined_index_target(
    store: PgVectorStore, path: str, values: Mapping[str, str]
) -> tuple[Path, Path, Path | None, str | None]:
    """The index root, the target confined to it, its uploads folder, and the tenant owning one."""
    root = Path(values.get("RECALL_INDEX_ROOT", ".")).resolve()
    confined_target = within(root, path)
    if confined_target is None:
        _log.warning("refused index path %r: outside the index root %s", path, root)
        raise IndexPreflightError(
            f"path {path!r} is outside the directory this server is allowed to index; "
            "an operator can widen it with RECALL_INDEX_ROOT."
        )
    target = confined_target
    uploads = within(root, root / "uploads")
    tenant = getattr(store, "tenant", None)
    if uploads is not None and uploads.is_dir():
        # Use the directory entry's spelling. A configured ID that only aliases another
        # tenant's directory on this filesystem does not own that directory.
        if not any(entry.name == tenant for entry in uploads.iterdir()):
            tenant = None
    return root, target, uploads, tenant


def _measured_index_files(
    path: str,
    target: Path,
    uploads: Path | None,
    tenant: str | None,
    reserve_uploads: bool,
    values: Mapping[str, str],
    glob: str | None,
    candidate_files_fn: CandidateFiles | None,
) -> tuple[list[Path], int]:
    """Walk the target once, drop uploads it may not index, and refuse a walk over the budget."""
    try:
        budget = budget_from_env(values)
    except ValueError as exc:
        raise IndexPreflightError(str(exc)) from exc
    if candidate_files_fn is not None:
        files_fn = candidate_files_fn
    elif _candidate_files_provider is not None:
        files_fn = _candidate_files_provider()
    else:
        files_fn = candidate_files
    try:
        files = files_fn(target, glob) if glob is not None else files_fn(target)
    except (OSError, PermissionError) as exc:
        raise IndexPreflightError(str(exc)) from exc
    if uploads is not None and uploads.is_dir():
        # Ancestor walks may discover another tenant's files, including via file aliases.
        files = [
            file for file in files
            if not (_staged_upload_parts(uploads, file) is not None if reserve_uploads else _foreign_upload(uploads, file, tenant))
        ]
    subject = f"index request for {path!r}"
    if (refusal := budget_refusal(subject, len(files), 0, budget)) is not None:
        raise IndexPreflightError(refusal)
    total_bytes = 0
    try:
        for file in files:
            try:
                total_bytes += file.stat().st_size
            except (FileNotFoundError, NotADirectoryError):
                continue
    except (OSError, PermissionError) as exc:
        raise IndexPreflightError(str(exc)) from exc
    if (refusal := budget_refusal(subject, len(files), total_bytes, budget)) is not None:
        raise IndexPreflightError(refusal)
    return files, total_bytes


def _refuse_denied_sources(
    files: list[Path],
    key_root: Path | None,
    target: Path,
    security_policy: SourceSecurityPolicy,
    security_context: AccessContext | None,
) -> None:
    """Refuse the whole request when the source policy denies any file it would index."""
    if security_context is None:
        raise IndexPreflightError(
            "security_context is required when security_policy is configured"
        )
    relative_paths = (
        [file.relative_to(key_root).as_posix() for file in files]
        if key_root is not None
        else [file.relative_to(target).as_posix() for file in files]
        if target.is_dir()
        else [file.name for file in files]
    )
    for relative in relative_paths:
        decision = security_policy.decide(relative, security_context)
        if not decision.allowed:
            raise IndexPreflightError(f"source {relative!r} denied: {decision.reason}")


def _publish_staged_upload(
    root: Path, target: Path, files: list[Path], namespace: str
) -> tuple[Path, list[Path]]:
    """Promote a measured staging folder to its stable namespace; return the published files."""
    # Admission above measured the disposable upload. Publish only after all
    # guards passed, while the caller holds the corpus's writer boundary.
    from recall.desktop.uploads import _promote_staged, discard_staging

    if not target.is_dir():
        raise IndexPreflightError("namespaced uploads require a staged directory")
    stable = target.parent / f"sync-memory-{namespace}"
    destination = within(root, stable)
    published_files = [stable / file.relative_to(target) for file in files]
    if destination is None or any(within(destination, file) is None for file in published_files):
        raise IndexPreflightError("stable upload destination escapes the index root")
    try:
        _promote_staged(target, stable)
    finally:
        discard_staging(target)
    return stable, published_files


def _run_indexer(
    store: PgVectorStore,
    embedder: Embedder,
    path: str,
    root: Path,
    target: Path,
    files: list[Path],
    key_root: Path | None,
    values: Mapping[str, str],
    *,
    shadow_store: PgVectorStore | None,
    shadow_embedder: Embedder | None,
    control_plane: ControlPlane | None,
    chunker: Chunker,
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    lane_purpose: str,
) -> IndexStats:
    """Index the measured files, scrubbing server paths from any failure it raises."""
    try:
        shadow_target = None
        if any(value is not None for value in (shadow_store, shadow_embedder, control_plane)):
            if shadow_store is None or shadow_embedder is None or control_plane is None:
                raise ValueError("shadow indexing requires store, embedder, and control plane")
            shadow_target = ShadowIndexTarget(
                store=shadow_store,
                embedder=shadow_embedder,
                control_plane=control_plane,
                context_policy=context_policy_for_profile(embedding_profile_id(shadow_embedder)),
            )
        # The shared embedding cache, as at every other indexing entry point: unchanged chunk
        # text is served from it rather than re-embedded. Opened only after preflight, so a
        # refused request never touches the cache file. `RECALL_EMBED_CACHE` moves or disables it.
        with default_cache() as cache:
            indexer = Indexer(
                store,
                embedder,
                chunker=chunker,
                cache=cache,
                context_policy=context_policy_for_profile(embedding_profile_id(embedder)),
                shadow=shadow_target,
                security_policy=security_policy,
                security_context=security_context,
                env=values,
                indexed_via="recall_ingest" if lane_purpose == "ingest" else "recall_index",
            )
            # The caller has already entered `single_writer`, which `index_path` would enter again:
            # a second PostgreSQL connection would contend with the caller's non-reentrant lock.
            return indexer._index_path(
                target,
                files=files,
                key_root=key_root,
            )
    except (RuntimeError, OSError, ValueError) as exc:
        _log.warning("index of %r failed: %s", path, exc)
        scrubbed = _scrub_paths(str(exc), target, root)
        raise type(exc)(scrubbed) from exc


def _index_receipt(
    store: PgVectorStore,
    embedder: Embedder,
    values: Mapping[str, str],
    stats: IndexStats,
    security_policy: SourceSecurityPolicy | None,
    *,
    include_corpus_diagnostics: bool = True,
) -> IndexResult:
    """Run the upkeep a committed index owes and write the receipt the caller reads."""
    message = f"Indexed {stats.chunks} chunk(s) from {stats.files} file(s) into memory."
    if stats.skipped:
        message += f" {stats.skipped} file(s) were unchanged and not re-embedded."
    if stats.deleted:
        message += f" Pruned {stats.deleted} source(s) whose files are gone from disk."
    from recall.lite import LiteStore
    from recall.lite.upkeep import ATOMIC_RESCUE, Upkeep, after_write
    from recall.stated_facts import reconcile_stated_facts

    # The facts the indexed memos state, on a lite store or the legacy table (a generation store
    # records them when its generation is promoted). The rule is read from the process
    # environment, not `values`: it is applied again whenever facts are read, there, and a private
    # env here would let recording and reading disagree. The controller role's DSN is read from
    # `values`, the runtime environment with its secrets, as `recall_apply_fact` and forget read it.
    upkeep: Upkeep | None = None
    if isinstance(store, LiteStore):
        # A local install has nobody to run a calibration by hand: keep one in force whenever the
        # memory changed, so strict search starts answering on its own. A changed memory carries
        # its calibration forward when the threshold still re-verifies (milliseconds, no
        # embedding); a refit, when one is due, runs in the background so the write returns now.
        upkeep = after_write(store, embedder, env=values, write_env=values, background_calibration=True)
        if upkeep.failure is not None and upkeep.failure[0] != ATOMIC_RESCUE:
            raise upkeep.failure[1]
        assert upkeep.calibration is not None and upkeep.stated is not None  # only the rescue can have failed
        message += f" Calibration: {upkeep.calibration.status.value}. {upkeep.calibration.reason}"
        stated = upkeep.stated
    else:
        stated = reconcile_stated_facts(store, write_env=values)
    if stated.enabled:
        message += f" Stated facts: {stated.summary()}."
    if upkeep is not None and upkeep.failure is not None:
        # The index has committed, so the failure is reported in the receipt rather than raised;
        # active searches refuse until a build succeeds, and this says why.
        error = upkeep.failure[1]
        message += (
            f" Atomic rescue was not built ({type(error).__name__}: {error});"
            " active searches refuse until a later index builds it."
        )
    elif upkeep is not None and upkeep.atomic is not None:
        message += f" Atomic rescue: {upkeep.atomic.reason}."
    from recall.memory_lifecycle import ambiguous_references

    # What search will resolve to no memo, said while the writer is still here to fix it. Advisory:
    # the index has committed by now, so a failure to check must not report the write as failed.
    read_diagnostics = include_corpus_diagnostics and security_policy is None
    diagnostic_note = ""
    try:
        if read_diagnostics:
            held = store.held_supersessions()
            ambiguous = ambiguous_references(store, held=held)
            waiting = held_note(held)
        else:
            ambiguous, waiting = [], ""
    except Exception as exc:  # noqa: BLE001  # BROAD-CATCH: fail-open; the index has committed, only the receipt is missing
        ambiguous, waiting = [], ""
        diagnostic_note = f" Supersedes references were not checked ({type(exc).__name__})."
    if ambiguous:
        diagnostic_note = f" {len(ambiguous)} supersedes reference(s) name more than one memo; rewrite each with the folder of the memo meant."
    diagnostic_note += waiting
    return IndexReceipt(
        files=stats.files,
        chunks=stats.chunks,
        skipped=stats.skipped,
        deleted=stats.deleted,
        message=message + diagnostic_note,
        ambiguous_references=ambiguous,
        corpus_diagnostics_note=diagnostic_note,
    )
