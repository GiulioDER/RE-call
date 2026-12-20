"""Keep a lite store current with its memo folders, the way the production pipeline keeps its corpus.

The production memory pipeline runs manifest, build, validate, calibrate, promote and gc on a
schedule, short-circuits when the corpus is unchanged, reports without changing anything under
`--check`, and leaves its outcome in a state file (here: each run that held the write lane). A lite store has one corpus and no generations, so
the same ideas map onto less machinery:

| production | lite |
|---|---|
| manifest of the memo folders | `snapshot`: (relative path, size, mtime_ns) of every file `index_path` would read |
| short-circuit when unchanged | the snapshot and the store's corpus equal those the last successful refresh left |
| `embed.lock` queue | the store's write lane, with same-folder coalescing for ordinary refreshes |
| build | `Indexer.index_path`, which already skips unchanged content and prunes vanished files |
| calibrate | `ensure_calibrated` (carry forward, refit when needed), through `recall.lite.upkeep` |
| semantic graph | `LiteStore.rebuild_semantic_graph`, when a write cleared it (`recall.lite.graph`), through `recall.lite.upkeep` |
| promote, gc | nothing: one corpus, no generations |
| `last-memory-refresh.json` | `<db stem>.refresh.json` beside the store |

The trigger lives in the MCP server (`recall_mcp.lite_refresh`), because it is the reader that runs
exactly when somebody may search; the CLI search, `recall doctor` and the dashboard also read the
store and do not refresh it. `recall lite refresh` is the same call for a person or a scheduler. The design record (2026-10-12) is private.

A memo folder may contain the store itself. Its files never enter a snapshot because the indexer's
default walk never reads them: the state file is `.json`, which `recall.index` excludes by default,
and the database, its `-wal`/`-shm` and its lane files are not document types. Were that to change,
each refresh would move the next snapshot and the server would refresh forever; R12 pins it.
"""

from __future__ import annotations

import enum
import hashlib
import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from recall._env import strict_bool
from recall.atomic_write import atomic_write_bytes
from recall.embedding_core import embedding_profile
from recall.index_budget import IndexBudget, budget_refusal
from recall.lite.writer_lock import LiteWriterBusy, LiteWriterCoalesced, lite_lane, lite_lane_status

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.lite.store import LiteStore
    from recall.security_policy import AccessContext, SourceSecurityPolicy
    from recall.store import PgVectorStore
    from recall.application.supersession_proposals import SupersessionProposal

__all__ = [
    "CheckReport",
    "Outcome",
    "PURPOSE",
    "RecordedEmbedderBinding",
    "RefreshReport",
    "Snapshot",
    "check",
    "embedder_refusal",
    "over_budget",
    "policy_key",
    "read_state",
    "refresh",
    "refresh_access_context",
    "refresh_purpose",
    "snapshot",
    "state_path",
]

_log = logging.getLogger(__name__)

#: The write lane purpose's prefix. Coalescing requires the same folders and embedder guard.
PURPOSE = "refresh"
STATE_SCHEMA = 1
#: A whole-second mtime this close to "now" may be followed, within the same tick, by an edit the
#: stat cannot see (FAT, exFAT, HFS+, some network shares). Such a snapshot is never recorded as
#: clean (CCA BUG-007).
_RACY_WINDOW_NS = 2_000_000_000


def refresh_purpose(roots: Sequence[str | Path]) -> str:
    """The write lane purpose for refreshing exactly `roots` (CCA STAKES-003).

    Coalescing matches a waiter by purpose, so a refresh of other folders must never count as one
    that "will see these changes".
    """
    folders = "\x00".join(sorted(str(Path(r).resolve()) for r in roots))
    return f"{PURPOSE}:{hashlib.sha256(folders.encode('utf-8')).hexdigest()[:12]}"


def profile_mismatch(recorded: str | None, current: str) -> str | None:
    """How to put RECALL_EMBED_PROFILE back when `current` differs from the `recorded` one, else
    None; a store that recorded none is not compared. The one rule every guard applies (CCA
    CODE-001)."""
    if recorded is None or current == recorded:
        return None
    return f"set RECALL_EMBED_PROFILE={recorded!r}" if recorded else "unset RECALL_EMBED_PROFILE"


@dataclass(frozen=True)
class RecordedEmbedderBinding:
    """The recorded settings used to choose the CLI refresh embedder."""

    spec: str | None
    profile: str | None
    model: str | None

    @classmethod
    def from_meta(cls, meta: Mapping[str, str]) -> RecordedEmbedderBinding:
        return cls(meta.get("embedder_spec"), meta.get("embedder_profile"), meta.get("embedder_model"))

    def refusal_if_changed(self, db: Path) -> str | None:
        from recall.lite.inspect import lite_file_meta

        meta = lite_file_meta(db)
        if meta is None:
            return "could not read the store's embedder settings; retry the command"
        if self != self.from_meta(meta):
            return "the store's embedder settings changed before indexing; retry the command"
        return None


def _configured_embedder_binding(env: Mapping[str, str]) -> tuple[str, str]:
    # The MCP server uses fastembed when no embedder was configured.
    return env.get("RECALL_EMBEDDER", "").strip() or "fastembed", env.get("RECALL_EMBED_PROFILE", "").strip()


def embedder_refusal(store: LiteStore, embedder: Embedder, env: Mapping[str, str]) -> str | None:
    """Why a refresher with no `--force` and no typed `--embedder`, the MCP server's, must not
    refresh `store` with `embedder` built from `env`; None when it may (owner decision 2026-11-06).

    The same three questions `recall lite refresh` asks before it embeds: has the store been
    switched to another spec or RECALL_EMBED_PROFILE than this environment names, and is it bound
    to another model than this embedder. A server that refreshed anyway would re-embed a store a
    person switched back to the embedder setup registered, and the two would undo each other.
    """
    from recall.lite.inspect import lite_file_meta

    meta = lite_file_meta(store.path)
    if meta is None:
        # A lite store always has its meta table, so None is a read that failed, not "nothing
        # recorded"; skipping the checks then would fail open (CCA DAT-003).
        return "the store's embedder record could not be read, so the embedder cannot be checked"
    rerun = "run `recall setup --lite` again to register the embedder the store now holds"
    configured, profile = _configured_embedder_binding(env)
    recorded = meta.get("embedder_spec")
    if recorded and configured != recorded:
        return f"the store records the embedder {recorded!r}, and this server runs {configured!r}; {rerun}"
    recorded_profile = meta.get("embedder_profile")
    if profile_mismatch(recorded_profile, profile) is not None:
        return (
            f"the store records RECALL_EMBED_PROFILE={recorded_profile!r}, and this server runs "
            f"{profile!r}; {rerun}"
        )
    bound = store.bound_embedder()
    if bound is not None and bound != (str(embedder.name), int(embedder.dim)):
        return f"the store is bound to the model {bound[0]!r}, not {embedder.name!r}; {rerun}"
    return None


def _missing_reason(missing: Sequence[Path]) -> str:
    return "memory folder not found: " + ", ".join(str(m) for m in missing)


class Outcome(str, enum.Enum):
    """What a refresh did.

    - `refreshed`: indexed what changed and recalibrated. A cold start below the calibration
      floor is still `refreshed`; its calibration reason says why trusted answers wait.
    - `unchanged`: no memo changed since the last success; nothing was taken or written.
    - `coalesced`: an ordinary refresh with matching folders and embedder guard is already queued.
    - `busy`: the write lane stayed held past the wait.
    - `failed`: nothing was recorded as current (missing folder, over the budget, denied by the
      policy, an indexing or calibration error); the reason says which.
    """

    REFRESHED = "refreshed"
    UNCHANGED = "unchanged"
    COALESCED = "coalesced"
    BUSY = "busy"
    FAILED = "failed"


@dataclass(frozen=True)
class Snapshot:
    """What the memo folders hold now, as cheaply as it can be asked: stat only, nothing read."""

    fingerprint: str
    files: dict[Path, list[Path]]
    missing: list[Path]
    total_bytes: int = 0
    racy: bool = False  # a whole-second mtime within `_RACY_WINDOW_NS` of the walk (CCA BUG-007)

    @property
    def count(self) -> int:
        return sum(len(found) for found in self.files.values())


def state_path(db: str | Path) -> Path:
    path = Path(db).resolve()
    return path.with_name(path.stem + ".refresh.json")


def refresh_access_context(tenant: str) -> AccessContext:
    """The one context a refresh applies the source policy with, whoever runs it.

    It is the context the MCP server's own `recall_index` gets on a stdio server (no token: principal
    `local`, purpose `retrieval`), because the server is what serves this store. The CLI and the
    server share one state file, so a refresh under any other context would record a "current"
    state the server then trusts (CCA FIX-001, architect REVISE).
    """
    from recall.security_policy import AccessContext

    return AccessContext(principal="local", tenant=tenant)


def policy_key(policy: SourceSecurityPolicy | None, context: AccessContext | None) -> str | None:
    """What a refresh's policy decisions and stored text depend on: the policy's build digest
    (its rules and the redaction rules version) and the deciding context."""
    if policy is None:
        return None
    assert context is not None
    material = [policy.build_digest, context.principal, context.tenant, context.purpose, context.clearance,
                str(context.egress_allowed)]
    return hashlib.sha256("\x00".join(material).encode("utf-8")).hexdigest()


def _utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def snapshot(roots: Sequence[str | Path]) -> Snapshot:
    """Fingerprint the files `Indexer.index_path` would read under each root.

    The walk is `recall.index.candidate_files_with_stats`, the indexer's own walk with the stat it
    already takes, so the snapshot can never name a different set from the one indexed. Size and `st_mtime_ns` stand in for content: a false change
    costs one pass in which the indexer skips each unchanged file by its content hash.
    """
    from recall.index import candidate_files_with_stats

    digest = hashlib.sha256()
    files: dict[Path, list[Path]] = {}
    missing: list[Path] = []
    total_bytes = 0
    racy = False
    now_ns = time.time_ns()
    for root in sorted({Path(r).resolve() for r in roots}):
        digest.update(b"root\x00" + str(root).encode("utf-8") + b"\x00")
        if not root.is_dir():
            missing.append(root)
            files[root] = []
            continue
        kept: list[Path] = []
        for path, stat in candidate_files_with_stats(root):
            # Kept exactly as the walk names it: the indexer keys rows on this spelling, so a
            # resolved path would file a symlinked memo under its target, beside the rows every
            # other indexer wrote under the link (CCA BUG-001). The stat is the one the walk took
            # to check the file is regular (it follows the link), so nothing is stat'ed twice
            # (CCA PERF-003).
            kept.append(path)
            total_bytes += stat.st_size
            # Both sides: FAT rounds mtimes up, and a future-dated file must not mark every
            # snapshot racy for as long as its date stays ahead (deferred pass, L5.5).
            if stat.st_mtime_ns % 1_000_000_000 == 0 and abs(now_ns - stat.st_mtime_ns) < _RACY_WINDOW_NS:
                racy = True
            rel = path.relative_to(root).as_posix()
            digest.update(f"{rel}\x00{stat.st_size}:{stat.st_mtime_ns}\x00".encode())
        files[root] = kept
    return Snapshot(digest.hexdigest(), files, missing, total_bytes, racy)


def over_budget(snap: Snapshot, budget: IndexBudget | None) -> str | None:
    """Why `snap` is more than `budget` allows an unattended refresh to index, or None."""
    if budget is None:
        return None
    folders = ", ".join(str(root) for root in snap.files)
    refusal = budget_refusal(f"the memory folder {folders}", snap.count, snap.total_bytes, budget)
    return None if refusal is None else refusal + " Nothing was indexed."


def read_state(db: str | Path) -> dict[str, Any]:
    """The state file, or `{}` when it is absent, unreadable, of another schema or another store's.

    Two stores whose names differ only by extension share a state file name; the store it records
    keeps one from reading the other's `last_success` as its own.
    """
    try:
        document = json.loads(state_path(db).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(document, dict) or document.get("schema") != STATE_SCHEMA:
        return {}
    recorded = document.get("store")
    if isinstance(recorded, str) and Path(recorded).resolve() != Path(db).resolve():
        return {}
    return document


#: Attempts at replacing the state file. On Windows a reader without FILE_SHARE_DELETE (Python's
#: `open`) makes the replace fail with PermissionError for as long as it holds the file open.
_REPLACE_ATTEMPTS = 5


def _write_state(db: Path, document: dict[str, Any]) -> None:
    """Replace the state file; a sharing violation that persists is logged, never raised.

    The state file reports a refresh; it is not the refresh. Raising on a reader holding the file
    would turn an index that succeeded into a traceback and a lost outcome (CCA BUG-003). Any other
    OSError (a full disk) still raises.
    """
    data = json.dumps(document, indent=2, sort_keys=True).encode("utf-8")
    for attempt in range(1, _REPLACE_ATTEMPTS + 1):
        try:
            atomic_write_bytes(state_path(db), data)
            return
        except PermissionError as exc:
            if attempt == _REPLACE_ATTEMPTS:
                _log.warning("lite refresh state %s not written: %s", state_path(db), exc)
                return
            time.sleep(0.05 * attempt)


def client_reason(reason: str, error_type: str) -> str:
    """`reason` as an MCP client is told it: only the type when an exception's text built it.

    A provider's exception can carry a request URL with a key in it, a header or the rejected
    input, and what a client is told reaches its model provider's transcript (CCA SEC-001, owner
    decision 2026-11-18). The state file, `recall doctor` and the CLI keep the whole text.
    """
    if not error_type:
        return reason
    return f"{error_type} (its message is withheld from MCP clients; `recall lite refresh --check` shows it)"


@dataclass
class RefreshReport:
    """One refresh: its outcome and reason, what it indexed, and the calibration it left.

    `fingerprint` is the snapshot the outcome is about; `to_dict` is what the state file's `last`
    carries. `recall_stats.refresh` carries it with `reason` replaced by `client_reason`, so a new
    field holding an exception's text must be withheld there too (CCA DOC-010).
    """

    outcome: Outcome
    reason: str
    fingerprint: str = ""
    files_seen: int = 0
    indexed_files: int = 0
    chunks_written: int = 0
    skipped: int = 0
    deleted: int = 0
    denied: int = 0
    #: Files a person forgot, left out of this refresh until one is indexed by name.
    forgotten: int = 0
    chunks_total: int = 0
    calibration: str = ""
    calibration_reason: str = ""
    #: The atomic rescue artifact this run left (`recall.lite.atomic`); empty while the rescue is off.
    atomic: str = ""
    facts_stated: int = 0
    facts_malformed: int = 0
    stated: str = ""
    holder: dict[str, object] | None = None
    started_utc: str = ""
    finished_utc: str = ""
    #: The type of the exception `reason` was built from (with its stage); empty when the code
    #: wrote `reason` itself. An MCP client is told this instead of `reason` (`client_reason`).
    error_type: str = ""
    #: The supersession claims this run queued for a person (`recall.supersession_proposals`).
    _proposals: list[SupersessionProposal] = field(default_factory=list)
    #: Why this run made no proposals although it indexed new memos: the error's type.
    proposal_error: str = ""

    @property
    def proposals(self) -> list[dict[str, str]]:
        return [proposal.to_dict() for proposal in self._proposals]

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["outcome"] = self.outcome.value
        values["proposals"] = values.pop("_proposals")
        return values

    def render(self) -> str:
        lines = [f"refresh      {self.outcome.value}: {self.reason}"]
        if self.outcome is Outcome.REFRESHED:
            lines.append(
                f"indexed      {self.chunks_written} chunk(s) from {self.indexed_files} file(s); "
                f"{self.skipped} unchanged; {self.deleted} pruned; {self.chunks_total} chunk(s) in memory"
            )
            if self.denied:
                lines.append(f"denied       {self.denied} file(s) refused by the source policy, not indexed")
            if self.forgotten:
                lines.append(
                    f"forgotten    {self.forgotten} file(s) you forgot, left out; "
                    "`recall index <file>` brings one back"
                )
        if self.calibration:
            lines.append(f"calibration  {self.calibration}: {self.calibration_reason}")
        if self.atomic:
            lines.append(f"atomic       {self.atomic}")
        if self.stated:
            lines.append(self.stated)
        if self._proposals:
            from recall.application.supersession_proposals import render

            lines.append(
                f"supersedes?  {len(self._proposals)} new memo(s) may replace an older one; "
                "decide with `recall lite review accept|reject <claim>`"
            )
            lines.extend("  " + line for line in render(self._proposals))
        if self.proposal_error:
            lines.append(f"supersedes?  not checked: {self.proposal_error}")
        return "\n".join(lines)


def _fail(report: RefreshReport, exc: BaseException, stage: str = "") -> None:
    """Mark `report` FAILED by `exc`: its whole text in `reason`, its type in `error_type`.

    Every handler that builds `reason` from an exception goes through here, because
    `client_reason` passes `reason` through whole when `error_type` is empty, so a handler that set
    one without the other would hand the exception's text to MCP clients (CCA CODE-001).
    """
    report.outcome = Outcome.FAILED
    report.reason = f"{stage}{type(exc).__name__}: {exc}"
    report.error_type = f"{stage}{type(exc).__name__}"


def _key_base(root: Path, key_root: Path | None) -> Path:
    """What a file under `root` is named relative to: `key_root` when `root` lies under it."""
    # Picks the key root for stored names; no file is read.
    # ast-grep-ignore: containment-via-confined
    return key_root if key_root is not None and root.is_relative_to(key_root) else root


def _finish(
    db: Path,
    roots: list[Path],
    report: RefreshReport,
    *,
    success_generation: str | None = None,
    corpus_version: int | None = None,
    embedder_fingerprint: str | None = None,
    policy: str | None = None,
    key_root: Path | None = None,
    stated: str | None = None,
) -> RefreshReport:
    """Write the state file for this run. `success_generation` marks it the new last success.

    `stated` is the stating rule the run's reconcile used (`recall.stated_facts.stated_marker`).
    """
    report.finished_utc = _utc()
    state = read_state(db)
    recorded_root = state.get("key_root")
    effective = key_root
    if effective is None and isinstance(recorded_root, str) and recorded_root:
        effective = Path(recorded_root)
    proposal_roots = sorted({_key_base(root, effective) for root in roots})
    retry_roots = _upgrade_proposal_sidecars(_sidecar_upgrades(state, proposal_roots), report)
    last_report = report.to_dict()
    last_report["proposal_count"] = len(last_report.pop("proposals"))
    document: dict[str, Any] = {
        "schema": STATE_SCHEMA,
        "store": str(db),
        "roots": [str(r) for r in roots],
        "key_root": str(effective) if effective is not None else None,
        "last_check_utc": report.finished_utc,
        "last": last_report,
        "last_success": state.get("last_success"),
    }
    if retry_roots:
        document["proposal_upgrade_roots"] = retry_roots
    if success_generation is not None:
        from recall.index_fingerprint import METADATA_RULE_VERSION

        document["last_success"] = {
            "fingerprint": report.fingerprint,
            "generation_id": success_generation,
            "corpus_version": corpus_version,
            "embedder_fingerprint": embedder_fingerprint,
            "policy": policy,
            "stated": stated,
            "metadata_rule": METADATA_RULE_VERSION,
            "finished_utc": report.finished_utc,
        }
    _write_state(db, document)
    return report


def _unchanged(
    store: LiteStore,
    db: Path,
    resolved: list[Path],
    report: RefreshReport,
    before: Snapshot | None,
    *,
    force: bool,
    key: str | None,
    upkeep_env: Mapping[str, str] | None,
    embedder_fingerprint: str,
) -> bool:
    """Whether `refresh` may stop here because nothing changed since its last success.

    When it may, `report` says so; nothing is written either way.
    """
    from recall.index_fingerprint import METADATA_RULE_VERSION
    from recall.lite.atomic import configured_root
    from recall.lite.upkeep import is_current

    # A malformed rescue setting refuses the refresh here, forced or not, before anything is indexed.
    rescue_root = configured_root(store.tenant, upkeep_env)
    state = {} if force else read_state(db)
    last = state.get("last_success") or {}
    previous_report = state.get("last")
    legacy_proposals = isinstance(previous_report, dict) and "proposals" in previous_report
    if (
        not force
        and not legacy_proposals
        and not proposal_upgrade_ready(state)
        and before is not None
        and not before.missing
        and last.get("fingerprint") == before.fingerprint
        # The store's write counter, not `lite_generation_id()`: that loads every row and
        # embedding to hash the corpus, which a scheduled check of an unchanged folder would pay
        # on every run (CCA PERF-005).
        and last.get("corpus_version") == store.corpus_revision()
        and last.get("policy") == key
        and last.get("embedder_fingerprint") == embedder_fingerprint
        and last.get("metadata_rule") == METADATA_RULE_VERSION
        and is_current(store, resolved, stated=last.get("stated"), root=rescue_root)
    ):
        # Nothing is written: this path holds no lane, and rewriting the file here could put back
        # a `last_success` that a concurrent refresh has just replaced.
        report.reason = f"no memo changed since {last.get('finished_utc')}"
        report.chunks_total = store.count()
        report.finished_utc = _utc()
        return True
    return False


def _prepare_refresh(
    store_path: str | Path, roots: Sequence[str | Path], before: Snapshot | None, *, force: bool,
) -> tuple[Path, list[Path], RefreshReport, Snapshot | None]:
    db = Path(store_path).resolve()
    resolved = [Path(r).resolve() for r in roots]
    report = RefreshReport(Outcome.UNCHANGED, "", started_utc=_utc())
    # A forced refresh never takes the short-circuit below, so its folders are walked once, under
    # the lane: a memo write (`AssistantMemos.refresh`) walked them twice (CCA PERF-002).
    if before is None and not force:
        before = snapshot(resolved)
    if before is not None:
        report.fingerprint, report.files_seen = before.fingerprint, before.count
    # A missing folder is refused under the lane (`_refresh_locked`), where the refusal is written
    # safely; nothing outside the lane writes the state file (CCA BUG-004).
    return db, resolved, report, before



def _refresh_queue_purpose(
    resolved: Sequence[Path],
    embedder: Embedder,
    coalesce: bool,
    expected_embedder_binding: RecordedEmbedderBinding | None,
    refusal_env: Mapping[str, str] | None,
) -> str:
    purpose = refresh_purpose(resolved)
    if not coalesce:
        purpose += ":explicit"
    else:
        # A waiter with a different guard can refuse work that this request could still perform.
        binding = (
            None if expected_embedder_binding is None else asdict(expected_embedder_binding),
            None if refusal_env is None else _configured_embedder_binding(refusal_env),
            str(embedder.name),
            int(embedder.dim),
            embedding_profile(embedder).fingerprint(),
        )
        purpose += ":" + hashlib.sha256(json.dumps(binding).encode("utf-8")).hexdigest()
    return purpose


def refresh(
    store: LiteStore,
    roots: Sequence[str | Path],
    embedder: Embedder,
    *,
    force: bool = False,
    wait_s: float | None = None,
    background_calibration: bool = False,
    allow_prune: bool = False,
    security_policy: SourceSecurityPolicy | None = None,
    security_context: AccessContext | None = None,
    budget: IndexBudget | None = None,
    before: Snapshot | None = None,
    key_root: str | Path | None = None,
    record_spec: str | None = None,
    record_profile: str | None = None,
    expected_embedder_binding: RecordedEmbedderBinding | None = None,
    refusal_env: Mapping[str, str] | None = None,
    rescue_env: Mapping[str, str] | None = None,
    proposal_env: Mapping[str, str] | None = None,
    indexed_via: str = "folder_refresh",
) -> RefreshReport:
    """Bring `store` up to date with `roots`. See the module docstring; never raises on a busy lane.

    `before` is a snapshot of `roots` the caller has just taken (the server's check), so the
    folder is not walked twice for one decision (CCA PERF-004).

    `key_root` is the folder stored file names are relative to (RECALL_INDEX_ROOT on a lite
    server, owner decision 2026-10-13). It applies to each root it contains; it is recorded in
    the state file, where `recall lite refresh` reads it back, so a person refreshing a subfolder
    files names exactly as the server does.

    `budget` bounds what an unattended refresh may index (`recall.index_budget`, the rule
    `recall_index` applies): a folder over it is FAILED, nothing indexed or pruned. The server
    passes it; a person running `recall lite refresh` is not bound by it (CCA SEC-002).

    `security_policy` and `security_context` are the operator's source policy, applied exactly as
    `recall_index` applies it: a file the policy denies by its own path is not indexed (and counted
    in `denied`), and the indexer redacts the rest before storing. A symlinked memo is judged by
    its target too: a link whose target the policy denies, or whose target a different rule
    governs, is refused by the indexer and fails the whole refresh instead of being counted.
    Without them a refresh would store what the policy refuses, and rewrite rows indexed under it
    without their policy digest, so search would stop returning them (CCA SEC-001).
    `allow_prune` is for a person who has confirmed a large deletion
    (`recall lite refresh --allow-prune`); the server never passes it.

    `record_spec` is the embedder spec to record with this run's re-embed, under the write lane,
    and `record_profile` the RECALL_EMBED_PROFILE recorded beside it; the profile is written only
    with a spec, so `record_profile` alone records nothing. `refusal_env` is the environment of a
    refresher that can neither `--force` nor type an embedder (the MCP server): `embedder_refusal`
    is asked with it under the lane, and a refusal is a FAILED refresh that embeds nothing. The
    atomic rescue artifact is built from it too, by this refresh and by a refit it schedules, so
    a server builds under the settings its search reads; without it, from the process
    environment. `rescue_env`, when given, replaces `refusal_env` for that build and for nothing
    else (setup's, which registers settings its own shell does not hold). The proposal switch
    uses the server environment, or the process environment for a direct refresh. A caller can
    supply its own runtime settings with proposal_env. A CLI `expected_embedder_binding` is checked
    under the write lane before indexing.

    `recall.lite.upkeep.after_write` handles calibration, an optional embedder spec, stated facts,
    the rescue artifact and the semantic graph. Errors in calibration, rescue or graph upkeep
    produce a FAILED refresh. Errors saving the embedder spec propagate. Stated-facts
    reconciliation reports errors in the facts result and the refresh can still succeed.
    """
    if security_policy is not None and security_context is None:
        raise ValueError("security_context is required when security_policy is configured")
    key = policy_key(security_policy, security_context)
    db, resolved, report, before = _prepare_refresh(store.path, roots, before, force=force)
    upkeep_env = refusal_env if rescue_env is None else rescue_env
    if _unchanged(
        store, db, resolved, report, before, force=force, key=key, upkeep_env=upkeep_env,
        embedder_fingerprint=embedding_profile(embedder).fingerprint(),
    ):
        return report
    coalesce = not (force or allow_prune or record_spec is not None)
    purpose = _refresh_queue_purpose(resolved, embedder, coalesce, expected_embedder_binding, refusal_env)
    try:
        with lite_lane(db, lane="write", purpose=purpose, wait_s=wait_s, coalesce=coalesce):
            if expected_embedder_binding and (refusal := expected_embedder_binding.refusal_if_changed(db)):
                report.outcome, report.reason, report.finished_utc = Outcome.FAILED, refusal, _utc()
                return report
            return _refresh_locked(
                store,
                db,
                resolved,
                embedder,
                report,
                background_calibration=background_calibration,
                allow_prune=allow_prune,
                security_policy=security_policy,
                security_context=security_context,
                budget=budget,
                key_root=None if key_root is None else Path(key_root).resolve(),
                record_spec=record_spec,
                record_profile=record_profile,
                refusal_env=refusal_env,
                rescue_env=upkeep_env,
                proposal_env=refusal_env if proposal_env is None else proposal_env,
                indexed_via=indexed_via,
            )
    except LiteWriterCoalesced:
        report.outcome = Outcome.COALESCED
        report.reason = "a refresh of these folders is already queued and will see these changes"
    except LiteWriterBusy as exc:
        report.outcome, report.reason, report.holder = Outcome.BUSY, str(exc), exc.holder
    # Not written: this path holds no lane (CCA BUG-004). Both are transient, and the caller
    # reports them; the next refresh records what happened.
    report.finished_utc = _utc()
    return report


def _refresh_locked(
    store: LiteStore,
    db: Path,
    roots: list[Path],
    embedder: Embedder,
    report: RefreshReport,
    *,
    background_calibration: bool,
    allow_prune: bool,
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    budget: IndexBudget | None,
    key_root: Path | None = None,
    record_spec: str | None = None,
    record_profile: str | None = None,
    refusal_env: Mapping[str, str] | None = None,
    rescue_env: Mapping[str, str] | None = None,
    proposal_env: Mapping[str, str] | None = None,
    indexed_via: str = "folder_refresh",
) -> RefreshReport:
    # Taken again inside the lane: whatever changed while this refresh queued is indexed now, and
    # whatever changes while it indexes moves the next snapshot, so it is refreshed next time.
    current = snapshot(roots)
    report.fingerprint, report.files_seen = current.fingerprint, current.count
    allowed = _admitted_files(
        store,
        embedder,
        report,
        current,
        security_policy=security_policy,
        security_context=security_context,
        budget=budget,
        key_root=key_root,
        refusal_env=refusal_env,
    )
    if allowed is None:
        return _finish(db, roots, report)
    started = time.monotonic()
    known: set[str] = set()
    if security_policy is None and _proposals_enabled(report, proposal_env):
        known = set(store.source_content_hashes())
    if not _index_roots(
        store,
        db,
        roots,
        embedder,
        report,
        allowed,
        allow_prune=allow_prune,
        security_policy=security_policy,
        security_context=security_context,
        key_root=key_root,
        indexed_via=indexed_via,
    ):
        return _failed(db, roots, report, store, key_root)
    if known:
        added = set(store.source_content_hashes()) - known
        by_root: dict[Path, set[str]] = {}
        for root, files in allowed.items():
            additions = added.intersection(str(path) for path in files)
            if additions:
                by_root.setdefault(_key_base(root, key_root), set()).update(additions)
        for proposal_root in sorted(by_root):
            _propose(store, report, by_root[proposal_root], proposal_root)
    return _refresh_upkeep(
        store,
        db,
        roots,
        embedder,
        report,
        current,
        started,
        background_calibration=background_calibration,
        security_policy=security_policy,
        security_context=security_context,
        key_root=key_root,
        record_spec=record_spec,
        record_profile=record_profile,
        rescue_env=rescue_env,
    )


def _admitted_files(
    store: LiteStore,
    embedder: Embedder,
    report: RefreshReport,
    current: Snapshot,
    *,
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    budget: IndexBudget | None,
    key_root: Path | None,
    refusal_env: Mapping[str, str] | None,
) -> dict[Path, list[Path]] | None:
    """The files of each root this refresh may index; None once `report` records a refusal."""
    if refusal_env is not None and (refusal := embedder_refusal(store, embedder, refusal_env)) is not None:
        # Asked under the lane, so a switch that committed while this refresh queued is seen
        # before anything is embedded with the embedder it replaced (CCA STAKES-002).
        report.outcome, report.reason = Outcome.FAILED, refusal
        return None
    if current.missing:
        # Gone while this refresh queued. Indexing an empty list would read as "every memo deleted".
        report.outcome = Outcome.FAILED
        report.reason = _missing_reason(current.missing)
        return None
    if (refusal := over_budget(current, budget)) is not None:
        # Refused under the lane, never before it: the refusal is written to the state file, and
        # a write outside the lane could put back a `last_success` a concurrent refresh replaced.
        report.outcome, report.reason = Outcome.FAILED, refusal
        return None
    allowed = current.files
    if security_policy is not None:
        assert security_context is not None  # checked by `refresh`
        allowed = {
            root: [
                f for f in found
                # The name the indexer judges and stores, relative to `key_root` when the folder
                # lies under it (`Indexer.index_path`), not to the walked folder.
                if security_policy.decide(f.relative_to(_key_base(root, key_root)).as_posix(), security_context).allowed
            ]
            for root, found in current.files.items()
        }
        report.denied = current.count - sum(len(found) for found in allowed.values())
        if current.count and report.denied == current.count:
            # A refresh that indexes nothing must not mark the folder's changes as consumed.
            report.outcome = Outcome.FAILED
            report.reason = (
                f"the source policy denies all {current.count} memo file(s) to principal "
                f"{security_context.principal!r}, purpose {security_context.purpose!r}; nothing was indexed"
            )
            return None
    return allowed


def _index_roots(
    store: LiteStore,
    db: Path,
    roots: list[Path],
    embedder: Embedder,
    report: RefreshReport,
    allowed: dict[Path, list[Path]],
    *,
    allow_prune: bool,
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    key_root: Path | None,
    indexed_via: str,
) -> bool:
    """Index every root into `store`, adding the counts to `report`; False once a failure is recorded."""
    from recall.cache import default_cache
    from recall.context import context_policy_for_profile
    from recall.embeddings import embedding_profile_id
    from recall.index import Indexer, PruneGuardTripped, chunk_text

    try:
        with default_cache() as cache:
            # Typed as the Postgres store, as everywhere the shared Indexer takes a lite one.
            indexer = Indexer(
                cast("PgVectorStore", store),
                embedder,
                chunker=chunk_text,
                cache=cache,
                context_policy=context_policy_for_profile(embedding_profile_id(embedder)),
                allow_prune=allow_prune,
                security_policy=security_policy,
                security_context=security_context,
                indexed_via=indexed_via,
            )
            for root in roots:
                # Picks the key root for stored names; no file is read.
                # ast-grep-ignore: containment-via-confined
                keys = key_root if key_root is not None and root.is_relative_to(key_root) else None
                stats = indexer.index_path(root, files=allowed[root], key_root=keys)
                report.indexed_files += stats.files
                report.chunks_written += stats.chunks
                report.skipped += stats.skipped
                report.deleted += stats.deleted
                report.forgotten += stats.forgotten
    except Exception as exc:  # BROAD-CATCH: fail-open  # recorded in the state file and returned
        _log.warning("lite refresh of %s failed: %s", db, exc)
        _fail(report, exc)
        if isinstance(exc, PruneGuardTripped):
            # The guard's own advice names `recall index`; a lite user runs this command.
            report.reason += " To accept the deletions, run `recall lite refresh --allow-prune`."
        return False
    return True


def _refresh_upkeep(
    store: LiteStore,
    db: Path,
    roots: list[Path],
    embedder: Embedder,
    report: RefreshReport,
    current: Snapshot,
    started: float,
    *,
    background_calibration: bool,
    security_policy: SourceSecurityPolicy | None,
    security_context: AccessContext | None,
    key_root: Path | None,
    record_spec: str | None,
    record_profile: str | None,
    rescue_env: Mapping[str, str] | None,
) -> RefreshReport:
    """Run the upkeep after a committed index and record the refresh as REFRESHED or FAILED."""
    from recall.lite.upkeep import CALIBRATION, EMBEDDER_SPEC, after_write, stated_marker

    # Under the write lane, so the embedder spec is recorded with the re-embed it describes and no
    # other writer can rebind the store between them (CCA BUG-002). Stated facts are ledger writes,
    # which do not move `_version()`, so they cannot re-trigger a refresh.
    upkeep = after_write(
        store,
        embedder,
        env=rescue_env,
        background_calibration=background_calibration,
        roots=roots,
        record_spec=record_spec,
        record_profile=record_profile,
        graph=True,
    )
    if upkeep.stated is not None:
        stated = upkeep.stated
        report.facts_stated, report.facts_malformed = stated.facts_stated, stated.facts_malformed
        report.stated = stated.render()
    if upkeep.failure is not None:
        stage, error = upkeep.failure
        if stage == EMBEDDER_SPEC:
            raise error
        # FAILED is not a success, so the next refresh runs every step again.
        _log.warning("lite refresh of %s failed at %s: %s", db, stage, error)
        _fail(report, error, "" if stage == CALIBRATION else f"{stage}: ")
        return _failed(db, roots, report, store, key_root)
    assert upkeep.calibration is not None  # every step ran, so `after_write` set it
    calibration, atomic = upkeep.calibration, upkeep.atomic
    success_generation, corpus_version = upkeep.generation_id, upkeep.corpus_version
    report.outcome = Outcome.REFRESHED
    report.reason = f"{current.count} file(s) checked in {time.monotonic() - started:.1f}s"
    report.calibration, report.calibration_reason = calibration.status.value, calibration.reason
    report.atomic = "" if atomic is None else atomic.reason
    report.chunks_total = store.count()
    if current.racy:
        # A memo may have been edited after it was read, inside the same coarse mtime tick. Record
        # the success under a fingerprint no snapshot produces, so the next check refreshes again;
        # the indexer then skips unchanged files by their content hash (CCA BUG-007).
        report.fingerprint = current.fingerprint + ":racy"
    return _finish(
        db,
        roots,
        report,
        success_generation=success_generation,
        corpus_version=corpus_version,
        embedder_fingerprint=embedding_profile(embedder).fingerprint(),
        policy=policy_key(security_policy, security_context),
        key_root=key_root,
        stated=stated_marker(store, roots) if report.facts_stated >= 0 else None,
    )


def proposals_enabled(env: Mapping[str, str]) -> bool:
    """Read the proposal switch without loading proposal generation or review."""
    name = "RECALL_SUPERSESSION_PROPOSALS"
    raw = env.get(name)
    if raw is None or not raw.strip():
        return True
    return strict_bool(raw, name=name)


def _proposals_enabled(report: RefreshReport, env: Mapping[str, str] | None) -> bool:
    try:
        return proposals_enabled(os.environ if env is None else env)
    except ValueError as exc:
        _log.warning("supersession proposal setting refused: %s", exc)
        report.proposal_error = type(exc).__name__
        return False


def _sidecar_upgrades(state: dict[str, Any], roots: Sequence[Path]) -> set[Path]:
    queued = state.get("proposal_upgrade_roots")
    retry = {Path(root) for root in queued if isinstance(root, str)} if isinstance(queued, list) else set()
    previous = state.get("last")
    if isinstance(previous, dict) and "proposals" in previous:
        recorded = state.get("roots")
        if isinstance(recorded, list):
            key = state.get("key_root")
            base = Path(key) if isinstance(key, str) and key else None
            retry.update(_key_base(Path(root), base) for root in recorded if isinstance(root, str))
        retry.update(roots)
    return retry


def proposal_upgrade_ready(state: dict[str, Any]) -> bool:
    """Whether a retained proposal queue can now be opened for migration."""
    from recall.stale_reports import default_queue_path

    return any(os.path.isfile(default_queue_path(root)) for root in _sidecar_upgrades(state, ()))


def _upgrade_proposal_sidecars(roots: set[Path], report: RefreshReport) -> list[str]:
    if not roots:
        return []
    import sqlite3

    from recall.stale_reports import StaleReportQueue, StaleReportRefused, default_queue_path

    retry = []
    for root in sorted(roots):
        path = default_queue_path(root)
        try:
            path.stat()
            with StaleReportQueue(path, timeout=0.1, create=False):
                pass
        except FileNotFoundError:
            retry.append(str(root))
        except (OSError, sqlite3.Error, StaleReportRefused) as exc:
            _log.warning("could not update the supersession queue format: %s", exc)
            report.proposal_error = type(exc).__name__
            retry.append(str(root))
    return retry


def _propose(store: LiteStore, report: RefreshReport, added: set[str], root: Path) -> None:
    """Queue proposals for the sources committed by this refresh, before optional upkeep."""
    from recall.application.supersession_proposals import propose

    if not added:
        return
    try:
        report._proposals.extend(propose(store, root, added))
    except Exception as exc:  # BROAD-CATCH: fail-open  # optional proposals cannot undo committed indexing
        _log.warning("supersession proposals for %s failed: %s", store.path, exc)
        report.proposal_error = type(exc).__name__


def _failed(
    db: Path, roots: list[Path], report: RefreshReport, store: LiteStore, key_root: Path | None
) -> RefreshReport:
    """Record a refresh `_fail` has marked FAILED. The failure may be the store's own (closed,
    corrupt, locked): counting it must not stop the failure from being recorded (CCA BUG-002)."""
    with suppress(Exception):
        report.chunks_total = store.count()
    return _finish(db, roots, report, key_root=key_root)


@dataclass
class CheckReport:
    """`recall lite refresh --check`: what a refresh would find, with nothing opened for writing."""

    store: Path
    roots: list[Path]
    current: bool
    files_seen: int
    bytes_seen: int = 0
    budget: str | None = None
    missing: list[Path] = field(default_factory=list)
    last: dict[str, Any] | None = None
    last_success_utc: str | None = None
    holder: dict[str, object] | None = None
    waiters: list[dict[str, object]] = field(default_factory=list)
    chunks: int = 0
    calibration: str = ""
    calibration_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["store"] = str(self.store)
        values["roots"] = [str(r) for r in self.roots]
        values["missing"] = [str(m) for m in self.missing]
        return values

    def render(self) -> str:
        if self.missing:
            state = _missing_reason(self.missing)
        elif self.current:
            state = f"current: no memo changed since the last refresh ({self.last_success_utc})"
        elif self.last_success_utc is None:
            state = "never refreshed"
        else:
            state = f"changed since the last refresh ({self.last_success_utc}); a refresh would index it"
        lines = [
            f"store        {self.store}",
            f"memory       {', '.join(str(r) for r in self.roots)}",
            f"files        {self.files_seen} ({self.bytes_seen} bytes)",
            f"memos        {state}",
        ]
        if self.last:
            lines.append(f"last run     {self.last.get('outcome')} at {self.last.get('finished_utc')}: {self.last.get('reason')}")
        if self.holder:
            lines.append(f"writer       held by {self.holder.get('purpose')} (pid {self.holder.get('pid')}); {len(self.waiters)} waiting")
        else:
            lines.append(f"writer       free; {len(self.waiters)} waiting")
        if self.budget:
            lines.append(f"budget       {self.budget}")
        lines.append(f"chunks       {self.chunks}")
        reason = f": {self.calibration_reason}" if self.calibration_reason else ""
        lines.append(f"calibration  {self.calibration}{reason}")
        return "\n".join(lines)


def check(
    db: str | Path,
    roots: Sequence[str | Path],
    *,
    policy: str | None = None,
    budget: IndexBudget | None = None,
) -> CheckReport:
    """Report whether the memo files, the store and the policy still match the last refresh.
    Opens the store read-only and writes nothing anywhere.

    It does not see a change to the facts a refresh would state (a stating rule changed by an
    upgrade, with no memo edited): `refresh` compares that marker and this cannot without opening
    the store, so it can report current where a refresh would still record facts.

    `policy` is the `policy_key` a refresh would apply (None for no policy): a refresh under a
    different policy or context is not current.
    """
    from recall.index_fingerprint import METADATA_RULE_VERSION
    from recall.lite.inspect import inspect_lite_file

    target = Path(db).resolve()
    resolved = [Path(r).resolve() for r in roots]
    snap = snapshot(resolved)
    state = read_state(target)
    last_success = state.get("last_success") or {}
    info = inspect_lite_file(target)
    current = (
        not snap.missing
        and info.exists
        and last_success.get("fingerprint") == snap.fingerprint
        and last_success.get("generation_id") == info.generation_id
        and last_success.get("policy") == policy
        and last_success.get("metadata_rule") == METADATA_RULE_VERSION
    )
    lane = lite_lane_status(target, "write")
    last = state.get("last")
    calibration_reason = ""
    if isinstance(last, dict) and last.get("calibration") == info.calibration.value:
        # The reason a refresh was given (the cold start text among them) still describes the store.
        calibration_reason = str(last.get("calibration_reason") or "")
    if info.error:
        calibration_reason = info.error
    return CheckReport(
        store=target,
        roots=resolved,
        current=bool(current),
        files_seen=snap.count,
        bytes_seen=snap.total_bytes,
        budget=None if budget is None else (
            over_budget(snap, budget)
            or f"within it: {snap.count} of {budget.max_files} file(s), {snap.total_bytes} of "
            f"{budget.max_bytes} byte(s) (RECALL_INDEX_MAX_FILES, RECALL_INDEX_MAX_BYTES)"
        ),
        missing=snap.missing,
        last=last if isinstance(last, dict) else None,
        last_success_utc=last_success.get("finished_utc"),
        holder=lane.holder,
        waiters=lane.waiters,
        chunks=info.chunks,
        calibration=info.calibration.value if info.exists else "no store",
        calibration_reason=calibration_reason,
    )
