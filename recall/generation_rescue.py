"""Atomic rescue on PostgreSQL: build a generation's artifact before it can serve.

`recall.trust` applies the rescue to an unscoped search once RECALL_ATOMIC_RESCUE_MODE resolves to
`active` for the tenant (`recall._env.tenant_retrieval_environment`): it loads
`<RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT>/<generation_id>.<calibration_id>/manifest.json`, or one built
before artifacts were keyed by calibration at `<generation_id>/` (`artifact_manifest`), refuses it
unless its lineage is the serving one, and refuses the search when it is missing. So in active mode
a generation must have its artifact before it serves. Under RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip
(a desktop install) a missing artifact makes the search answer without the rescue instead, and the
host server builds it (`recall_mcp.rescue_builder`). `ensure_for_promotion` is called before every certified
promotion in this package (the wizard, `recall generation promote` and `rollback`, a certified
desktop upload; a development-mode upload promotes without one) and raises when it cannot build,
which refuses the promotion; `recall generation rescue` builds one by hand, which a recalibrated
generation needs, since an artifact names the calibration it serves beside.

The artifact is built by the same build as a lite store's (`recall.rescue_build.build`), with this
module as the generation's target: the micro views of each chunk text are embedded once and kept in `<root>/micro-views.sqlite` (`recall.atomic_view_store`), keyed
by embedder profile and text, so a generation embeds only the views of texts no earlier one held.
The first build embeds every view, about `w / 12` for a chunk of `w` words, which is why it costs
more than the index build. Generation ids are unique across tenants, so one root may serve several.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from recall.atomic_rescue import (
    AtomicRescueArtifactError,
    artifact_names_any,
    load_atomic_rescue_artifact,
    remove_artifact_directories,
    require_atomic_dependency,
    rescue_parents,
    resolve_atomic_rescue_manifest,
)
from recall.file_lock import try_lock, unlock
from recall.observability import get_logger
from recall.rescue_build import (
    ROOT_ENV,
    VIEW_STORE_NAME,
    WHEN_MISSING_ENV,
    Built,
    Lineage,
    Overtaken,
    Parents,
    artifact_root,
    build,
    configured_root,
    erase,
    rescue_active,
)
from recall.state_dir import make_dir

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.generation_store import GenerationStore

_log = get_logger("generation_rescue")

__all__ = [
    "after_publish", "artifact_manifest", "artifact_serves", "build_artifact", "build_backoff", "build_lock",
    "ensure_for_promotion", "erase_forgotten", "forget_roots", "generation_artifact_dirs", "prune_superseded",
    "remove_artifacts", "set_build_backoff",
]


def _active_root(tenant: str, env: Mapping[str, str] | None) -> Path | None:
    """The artifact root when the rescue is active for `tenant`, else None; refuses a relative one,
    and an active rescue with no root, under which the promoted generation would refuse every
    unscoped search (CCA DOC-007)."""
    root = configured_root(tenant, env)
    if root is None and rescue_active(tenant, env):
        raise AtomicRescueArtifactError(
            f"the atomic rescue is active for tenant {tenant!r} but {ROOT_ENV} is not set, so its "
            "artifact cannot be built"
        )
    if root is not None and not root.is_absolute():
        # Each process resolves it against its own working directory, so the build and the server
        # would write and read different roots.
        raise AtomicRescueArtifactError(f"{ROOT_ENV} must be an absolute path, not {str(root)!r}")
    return root


def ensure_for_promotion(
    dsn: str,
    tenant: str,
    generation_id: str,
    make_embedder: Callable[[], Embedder],
    *,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Build `generation_id`'s artifact when the rescue is active for `tenant`; None when it is not.

    Raises when it cannot, an active rescue with no root included, so the caller refuses the
    promotion: promoted without one, the
    generation would refuse every unscoped search. `env` is the environment the server resolves
    its mode from; the default is this process's. The compiled graph, when it is on for `tenant`, is
    built first, which may call the paid compile provider; that build never raises. `make_embedder`
    is called only when one of the two builds runs, so a promotion with both off loads no model.
    """
    from recall.compiled_graph.service import ensure_for_generation

    # The CLI promotion and rollback, the wizard and desktop uploads pass here (an upload without
    # required certification calls `ensure_for_generation` itself), so the compiled graph is built
    # before the generation serves, whether or not the rescue is on.
    compiled = ensure_for_generation(
        dsn, tenant, generation_id, make_embedder, os.environ if env is None else env
    )
    if compiled:
        _log.info(compiled)
    root = _active_root(tenant, env)
    if root is None:
        return None
    return build_artifact(dsn, tenant, generation_id, make_embedder(), root)


def after_publish(
    dsn: str,
    tenant: str,
    generation_id: str,
    make_embedder: Callable[[], Embedder],
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Rebuild `generation_id`'s artifact for the calibration just published, and say what happened.

    An artifact names the calibration it serves beside. Until it is rebuilt, eligible unscoped
    searches under `skip` continue without it, and under `refuse` they require it.
    The calibration is already published, so report any rebuild failure with the retry command.
    "" when the rescue is off for `tenant`.
    """
    try:
        built = ensure_for_promotion(dsn, tenant, generation_id, make_embedder, env=env)
    except Exception as exc:  # BROAD-CATCH: error-translation  # the publication stands; the operator must see this
        values = os.environ if env is None else env
        skip = values.get(WHEN_MISSING_ENV, "refuse").strip().lower() == "skip"
        impact = "Eligible unscoped searches continue without the rescue" if skip else "Unscoped searches refuse"
        return (
            f"WARNING: the atomic rescue is active for tenant {tenant!r} and its artifact for "
            f"{generation_id} could not be rebuilt for the new calibration ({exc}). {impact} "
            f"until the artifact is available. Retry with `recall --tenant {tenant} generation rescue {generation_id}`"
        )
    return f"atomic rescue: {built}" if built else ""


def artifact_manifest(root: str | Path, generation_id: str, calibration_id: str | None) -> Path:
    """The manifest serving `generation_id` beside `calibration_id` under `root`.

    An artifact is keyed by both, `<generation_id>.<calibration_id>`, so a new calibration is built
    beside the old one instead of replacing a directory another server may still have mapped, which
    Windows refuses (docs/DESKTOP_ATOMIC_RESCUE_DESIGN.md). One built before that, at the old
    `<generation_id>` key, is returned when it exists and the keyed one does not, so it keeps serving;
    the loader's lineage check decides whether it serves this calibration. Otherwise the keyed path,
    which is where a build writes.
    """
    if calibration_id is None:
        raise AtomicRescueArtifactError("an atomic rescue artifact on PostgreSQL requires a certified calibration")
    keyed = _calibrated_manifest(root, generation_id, calibration_id)
    if keyed.is_file():
        return keyed
    legacy = _key_manifest(root, generation_id)
    return legacy if legacy.is_file() else keyed


def _key_manifest(root: str | Path, key: str) -> Path:
    """Resolve a manifest without letting one artifact key name another."""
    manifest = resolve_atomic_rescue_manifest(root, key)
    if manifest != Path(root).expanduser().resolve() / key / "manifest.json":
        raise AtomicRescueArtifactError("atomic rescue artifact key or manifest is redirected")
    return manifest


def _calibrated_manifest(root: str | Path, generation_id: str, calibration_id: str) -> Path:
    return _key_manifest(root, f"{generation_id}.{calibration_id}")


def generation_artifact_dirs(root: str | Path, generation_id: str) -> list[Path]:
    """Every artifact directory of `generation_id` under `root` that exists: the old `<generation_id>`
    key and each `<generation_id>.<calibration_id>`, sorted."""
    legacy = _key_manifest(root, generation_id).parent
    found = [legacy] if legacy.is_dir() else []
    found.extend(
        _key_manifest(root, entry.name).parent
        for entry in legacy.parent.glob(f"{generation_id}.*")
        if entry.is_dir()
    )
    return sorted(found)


_STAGING_SUFFIX = re.compile(r"(?:(?:cal|legacy_cal)_[0-9a-f]+\.)?[0-9a-f]{16}")


def _staging_artifact_dirs(root: Path, generation_id: str) -> list[Path]:
    """Recognize legacy and calibration-keyed writer stages for this generation."""
    prefix = f".{generation_id}."
    return [
        entry
        for entry in sorted(root.iterdir())
        if entry.name.startswith(prefix)
        and _STAGING_SUFFIX.fullmatch(entry.name[len(prefix):])
        and entry.is_dir()
    ]


@contextmanager
def _artifact_write_lock(root: Path, generation_id: str, *, already_held: bool) -> Iterator[None]:
    with (nullcontext(True) if already_held else build_lock(root, generation_id)) as held:
        if not held:
            raise AtomicRescueArtifactError(f"atomic rescue for {generation_id} is already being built or cleaned up")
        yield


def build_artifact(
    dsn: str, tenant: str, generation_id: str, embedder: Embedder, root: Path, *, _build_lock_held: bool = False,
) -> str:
    """Build the artifact `generation_id` serves beside its published calibration, and describe it.

    An artifact already in force is kept; one for another calibration is left in place, and this one
    is written beside it (`artifact_manifest`). The
    calibration must be certified and published, as the trust gate requires before it reaches the
    rescue, and the embedder must be the one the generation was built with. The host worker passes
    `_build_lock_held` when it already holds this generation's lock, which is not reentrant. A build
    a forget or a newer calibration overtook raises (`_GenerationTarget.overtaken`).
    """
    require_atomic_dependency()
    calibration_id = _published_calibration(dsn, tenant, generation_id)
    target = _GenerationTarget(dsn, tenant, generation_id, root, calibration_id, lock_held=_build_lock_held)
    return build(target, embedder).reason


class _GenerationTarget:
    """A PostgreSQL generation's artifact (`recall.rescue_build.RescueTarget`): keyed by the
    generation and its published calibration directly under the root, with the old `<generation_id>`
    key still served, guarded by the generation's build lock, which the host builder, prune and
    forget take too."""

    damaged = (
        "holds a damaged artifact and cannot be replaced "
        "while a process has its matrix open; stop that server and run `recall generation rescue`"
    )

    def __init__(
        self, dsn: str, tenant: str, generation_id: str, root: Path, calibration_id: str, *, lock_held: bool
    ) -> None:
        self.dsn, self.tenant, self.generation_id, self.root = dsn, tenant, generation_id, root
        self.calibration_id, self.lock_held = calibration_id, lock_held
        self.manifest = _calibrated_manifest(root, generation_id, calibration_id)
        self.lineage: Lineage = {}
        self.dim = 0

    def _store(self) -> GenerationStore:
        from recall.generation_store import GenerationStore

        return GenerationStore(self.dsn, self.dim, tenant=self.tenant)

    def lock(self) -> AbstractContextManager[object]:
        return _artifact_write_lock(self.root, self.generation_id, already_held=self.lock_held)

    def bind(self, embedder: Embedder) -> Lineage:
        from recall.embedding_core import profile_lineage_mismatch
        from recall.generations import GenerationManager

        self.dim = embedder.dim
        # Sampled under the lock, so a winner published since an earlier corpus snapshot cannot be
        # mistaken for damage.
        store = self._store()
        with store:
            store.set_fixed_generation(self.generation_id)
            binding = store.generation_binding()
        model, dimension = binding.get("embedder_model"), binding.get("embedder_dimension")
        if (
            (model is not None and str(embedder.name) != model)
            or (dimension is not None and str(embedder.dim) != dimension)
            or profile_lineage_mismatch(
                embedder, binding.get("embedder_profile_id"), binding.get("embedder_profile_fingerprint")
            )
        ):
            # The trust gate refuses such a server anyway; views from another model would rank nonsense.
            raise AtomicRescueArtifactError(
                f"generation {self.generation_id} was built with {model!r}, not with {embedder.name!r}; "
                "build its atomic rescue with the embedder that built it"
            )
        self.lineage = {
            "generation_id": self.generation_id,
            "calibration_id": self.calibration_id,
            "pipeline_fingerprint": binding.get("pipeline_fingerprint"),
            "corpus_fingerprint": binding.get("corpus_fingerprint"),
        }
        # Recorded before writing vectors, including when a legacy artifact is in force.
        GenerationManager(self.dsn, self.tenant, actor="recall-atomic-rescue").record_rescue_root(
            self.generation_id, str(self.root)
        )
        return self.lineage

    def serves(self, lineage: Lineage, embedder: Embedder) -> bool:
        return artifact_serves(artifact_manifest(self.root, self.generation_id, self.calibration_id), lineage, embedder)

    def siblings(self) -> list[Path]:
        return generation_artifact_dirs(self.root, self.generation_id)

    def parents(self) -> Parents:
        store = self._store()
        with store:
            store.set_fixed_generation(self.generation_id)
            return rescue_parents(store.iter_chunks())

    def moved(self, parents: Parents, *, written: Path | None = None) -> bool:
        """See `RescueTarget.moved`. A generation gc collected meanwhile has no rows to compare, so
        its committed tombstones name what was forgotten, and NoActiveGeneration is raised."""
        from recall.atomic_view_store import AtomicViewStore, chunk_view_digest
        from recall.generation_types import NoActiveGeneration

        store = self._store()
        try:
            with store:
                store.set_fixed_generation(self.generation_id)
                if store.generation_binding().get("corpus_fingerprint") == self.lineage["corpus_fingerprint"]:
                    return False
                current = {chunk.text for chunk in store.iter_chunks()}
        except NoActiveGeneration:
            from recall.generations import GenerationManager

            try:
                forgotten = GenerationManager(self.dsn, self.tenant, actor="recall-atomic-rescue").tombstoned_sources(
                    {source for _, source, _, _ in parents},
                )
                if forgotten:
                    with AtomicViewStore(self.root / VIEW_STORE_NAME) as views:
                        views.erase_digests(
                            {chunk_view_digest(text) for _, source, _, text in parents if source in forgotten}
                        )
            finally:
                if written is not None:
                    remove_artifact_directories([written], self.root)
            raise
        stale = {chunk_view_digest(text) for *_, text in parents if text not in current}
        if stale:
            with AtomicViewStore(self.root / VIEW_STORE_NAME) as views:
                views.erase_digests(stale)
        if written is not None:
            remove_artifact_directories([written], self.root)
        return True

    def calibration_current(self) -> bool:
        return _published_calibration(self.dsn, self.tenant, self.generation_id) == self.calibration_id

    def overtaken(self, why: Overtaken, counts: dict[str, int]) -> Built:
        if why == "calibration":
            # A newer calibration published while this one assembled (CCA STAKES-004).
            raise AtomicRescueArtifactError(
                f"the published calibration of generation {self.generation_id} changed while its atomic rescue "
                "was built, so it was not built; the build for the calibration now published replaces it, "
                f"or run `recall --tenant {self.tenant} generation rescue {self.generation_id}`"
            )
        raise AtomicRescueArtifactError(
            f"the corpus of generation {self.generation_id} changed while its atomic rescue was built (a "
            "forget landed), so it was not built; run it again"
        )

    def published(self) -> str:
        # The host builder prunes superseded artifacts (`prune_superseded`); a promotion keeps them.
        return ""


def _published_calibration(dsn: str, tenant: str, generation_id: str) -> str:
    """The id of `generation_id`'s certified published calibration; refuses one that is not."""
    from recall.calibration_v2 import CalibrationRepository, CalibrationStatus

    resolution = CalibrationRepository(dsn, tenant, actor="recall-atomic-rescue").resolve(generation_id)
    if resolution.status is not CalibrationStatus.CERTIFIED or resolution.artifact is None:
        raise AtomicRescueArtifactError(
            f"generation {generation_id} has no certified published calibration "
            f"({resolution.status.value}), so its atomic rescue cannot be built"
        )
    return resolution.artifact.calibration_id


def artifact_serves(manifest: Path, lineage: Mapping[str, str | None], embedder: Embedder) -> bool:
    """Whether `manifest` is an artifact with exactly this lineage, verified by the serving loader."""
    if not manifest.is_file():
        return False
    try:
        load_atomic_rescue_artifact(manifest).assert_lineage(**lineage, embedder=embedder)
    except AtomicRescueArtifactError:
        return False
    return True


def _root(env: Mapping[str, str] | None) -> Path | None:
    """The configured root whatever the mode, since a rescue turned off keeps what it built."""
    root = artifact_root(env)
    return root if root is not None and root.is_dir() else None


def forget_roots(
    dsn: str, tenant: str, *, env: Mapping[str, str] | None = None
) -> tuple[list[Path], list[str], bool]:
    """The roots a forget of `tenant` erases under, the recorded ones this process cannot reach,
    and whether the record could not be read.

    The configured root, and every root a build of the tenant recorded (`build_artifact`): the
    wizard writes the root to the project `.env` and the server blocks only, so a CLI forget run
    elsewhere would otherwise erase nothing the rescue keeps (CCA SEC-003). A recorded root that is
    a directory here is used when it holds the view store or a generation folder, and skipped
    when it holds neither, since then a forget has nothing to erase there; one that is no
    directory here, or cannot be read, is reported. The configured root is returned whatever the
    record. Never raises for a root it cannot read: the forget runs this before deleting anything.
    """
    from recall.generations import GenerationManager

    usable: list[Path] = []
    unreachable: list[str] = []
    try:
        configured = _root(env)
    except OSError:  # Python before 3.14 raises PermissionError from `is_dir`
        unreachable.append(str(artifact_root(env)))
        configured = None
    if configured is not None:
        usable.append(configured)
    try:
        recorded = sorted(GenerationManager(dsn, tenant, actor="recall-atomic-rescue").rescue_roots())
    except Exception:  # BROAD-CATCH: fail-closed  # the configured root is still erased, and the caller warns
        _log.exception("the atomic rescue roots of tenant %r could not be read", tenant)
        return usable, unreachable, True
    for raw in recorded:
        if raw.replace("\\", "/").startswith("//"):
            # A UNC or device path: probing it would open a connection to whatever host the
            # database names (CCA SEC-001), so it is reported without being touched.
            unreachable.append(raw)
            continue
        path = Path(raw)
        if path in usable:
            continue
        held = _holds_rescue(path) if path.is_absolute() else None
        if held is None:
            unreachable.append(raw)
        elif held:
            usable.append(path)
    return usable, unreachable, False


def _holds_rescue(path: Path) -> bool | None:
    """Whether the directory `path` holds anything a forget erases (the view store, or a generation
    folder); None when it is no directory here or cannot be read (CCA review NEW-001: Python before
    3.14 raises PermissionError from `is_dir`)."""
    try:
        if not path.is_dir():
            return None
        return (path / VIEW_STORE_NAME).is_file() or any(entry.is_dir() for entry in path.iterdir())
    except OSError:
        return None


@contextmanager
def build_lock(root: Path, generation_id: str) -> Iterator[bool]:
    """Try, without waiting, to hold the lock on building `generation_id`'s artifact under `root`,
    and yield whether it is held; released on exit.

    The host holds it for the whole build, and foreground builders hold it while publishing.
    Prune and forget take it before touching stages. The OS releases it when its process exits.
    """
    make_dir(root)
    with open(_lock_path(root, generation_id), "ab") as fh:
        held = try_lock(fh)
        try:
            yield held
        finally:
            if held:
                unlock(fh)


#: How a generation's lock and backoff files are named under a root, parsed back by
#: `_prune_inventory` (CCA CODE-005).
_RESCUE_PREFIX = ".rescue-"
_BACKOFF_SUFFIX = ".backoff.json"


def _lock_path(root: Path, generation_id: str) -> Path:
    return root / f"{_RESCUE_PREFIX}{generation_id}.lock"


def _backoff_path(root: Path, generation_id: str) -> Path:
    return root / f"{_RESCUE_PREFIX}{generation_id}{_BACKOFF_SUFFIX}"


def build_backoff(root: Path, generation_id: str, calibration_id: str) -> tuple[float, float] | None:
    """The backoff after a failed build of `generation_id`'s artifact for `calibration_id`, as
    ``(retry at, backoff seconds)`` on the wall clock, or None when none is recorded.

    Kept in a file beside the build lock, so every host server of the tenant waits it out: held per
    process, N servers each retried a build that always fails, N builds per window. A record for
    another calibration, or one that cannot be read, is no backoff.
    """
    try:
        record = json.loads(_backoff_path(root, generation_id).read_text(encoding="utf-8"))
        if record["calibration_id"] != calibration_id:
            return None
        return float(record["retry_at"]), float(record["backoff_s"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def set_build_backoff(
    root: Path, generation_id: str, calibration_id: str, backoff: tuple[float, float] | None
) -> None:
    """Record ``(retry at, backoff seconds)`` for `build_backoff`, or clear it with None. The caller
    holds `build_lock`, so two writers never race; the file is replaced whole, so a reader never
    sees half of one."""
    path = _backoff_path(root, generation_id)
    if backoff is None:
        path.unlink(missing_ok=True)
        return
    staging = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    staging.write_text(
        json.dumps({"calibration_id": calibration_id, "retry_at": backoff[0], "backoff_s": backoff[1]}),
        encoding="utf-8",
    )
    os.replace(staging, path)


def _known_generation_prefixes(key: str, generations: set[str]) -> Iterator[str]:
    """Find literal legacy and calibrated candidates, including custom IDs with dots."""
    while key:
        if key in generations:
            yield key
        key = key.rpartition(".")[0]


def _prune_inventory(root: Path, generations: set[str], doomed: set[str]) -> dict[str, list[Path]]:
    """Find work in one scan. A generation's empty lock sentinel alone gives us nothing to do."""
    work: dict[str, list[Path]] = {}
    with os.scandir(root) as entries:
        for entry in entries:
            name = entry.name
            if name.startswith(_RESCUE_PREFIX) and name.endswith(_BACKOFF_SUFFIX):
                generation_id = name[len(_RESCUE_PREFIX):-len(_BACKOFF_SUFFIX)]
                if generation_id in doomed:
                    work.setdefault(generation_id, [])

            owners = set(_known_generation_prefixes(name, generations))
            if name.startswith("."):
                staging_key = name[1:].rpartition(".")[0]
                owners.update(
                    candidate for candidate in _known_generation_prefixes(staging_key, generations)
                    if _STAGING_SUFFIX.fullmatch(name[len(candidate) + 2:])
                )
            # The same name can be a legacy key, a keyed artifact, or a stage.
            # An ambiguous name does not tell us which generation's lock would protect it.
            if len(owners) != 1:
                continue
            (owner,) = owners
            if owner in doomed and entry.is_dir():
                work.setdefault(owner, []).append(Path(entry.path))
    return work


def prune_superseded(dsn: str, tenant: str, root: Path) -> int:
    """Remove the artifacts under `root` of this tenant's generations that cannot serve again,
    returning how many directories went.

    Run by the host server after it builds one (`recall_mcp.rescue_builder`): a desktop install runs
    no gc, and each upload promotes a generation with a full-size artifact. Kept: the active
    generation, the rollback target, the latest retirement by timestamp, and every generation
    not yet retired or failed (one about to be promoted). Removed: older retired, failed, and those gc has
    already deleted. Best effort: a directory a process still has mapped (Windows) stays, and a later
    prune removes it. Entries that arrive after the directory inventory wait for the next prune.
    Only this tenant's generation ids are considered, though tenants share a root.
    """
    from recall.generations import GenerationManager
    from recall.lineage import GenerationState

    manager = GenerationManager(dsn, tenant, actor="recall-atomic-rescue")
    records, protected, collected = manager.rescue_prune_snapshot()
    retired = sorted(
        (record for record in records if record.state is GenerationState.RETIRED),
        key=lambda record: record.retired_at or datetime.min.replace(tzinfo=UTC),
    )
    doomed = {record.generation_id for record in retired[:-1]}
    doomed |= {record.generation_id for record in records if record.state is GenerationState.FAILED}
    doomed |= collected
    # Only a ready generation or the previous pointer can be made active after this snapshot.
    doomed -= protected
    if not doomed or not root.is_dir():
        return 0
    generations = {record.generation_id for record in records} | collected | protected
    inventory = _prune_inventory(root, generations, doomed)
    removed = 0
    for generation_id, directories in sorted(inventory.items()):
        try:
            _key_manifest(root, generation_id)
        except AtomicRescueArtifactError:
            _log.info("atomic rescue artifact keys for %s could not be resolved; skipping prune", generation_id)
            continue
        with build_lock(root, generation_id) as held:
            if not held:
                continue
            for directory in sorted(directories):
                try:
                    candidate = _key_manifest(root, directory.name).parent
                    removed += remove_artifact_directories([candidate], root)
                except AtomicRescueArtifactError:
                    _log.info("atomic rescue artifact %s could not be pruned", directory)
            # A process can already have the lock file open without holding the lock yet.
            # Keep its inode so the next opener cannot take a different lock for this key.
            _backoff_path(root, generation_id).unlink(missing_ok=True)
    return removed


def remove_artifacts(generation_ids: Collection[str], *, env: Mapping[str, str] | None = None) -> int:
    """Remove the artifacts of `generation_ids` (collected or forgotten), returning how many.

    Raises when one is left, which happens on Windows while a process has its matrix open.
    """
    root = _root(env)
    if root is None:
        return 0
    return remove_artifact_directories(
        [directory for gid in sorted(generation_ids) for directory in generation_artifact_dirs(root, gid)], root
    )


def erase_forgotten(
    generation_ids: Collection[str],
    texts: Sequence[str],
    sources: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[int, int]:
    """Erase what the rescue keeps of forgotten chunks: ``(view rows erased, artifacts removed)``.

    Run by a forget after the chunks are deleted, with their texts read before. The views are
    erased by text digest, and every artifact of the tenant's `generation_ids` whose `views.json`
    names one of `sources`, or cannot be read, is removed: the forget changed that generation's
    corpus fingerprint, so the artifact no longer serves, and it keeps the forgotten chunks' view
    vectors. Abandoned writer stages are subject to the same source check. A live writer's stage is
    left intact and reported as incomplete cleanup; the writer still checks the corpus at publication.
    """
    root = _root(env)
    if root is None:
        return 0, 0
    named = set(sources)

    def remove(root: Path) -> tuple[int, list[str]]:
        removed, failures = 0, []
        for gid in sorted(generation_ids):
            try:
                _key_manifest(root, gid)
                if (
                    not _lock_path(root, gid).exists()
                    and not generation_artifact_dirs(root, gid)
                    and not _staging_artifact_dirs(root, gid)
                ):
                    # Nothing was ever built here, so there is nothing to remove, and taking the lock
                    # would create a file for it at every forget (CCA PERF-007). A lock file that
                    # exists is taken as before: a writer may hold it before its stage is visible.
                    continue
                with build_lock(root, gid) as held:
                    if not held:
                        failures.append(f"atomic rescue for {gid} is still being built")
                        continue
                    directories = generation_artifact_dirs(root, gid)
                    directories.extend(
                        _key_manifest(root, stage.name).parent for stage in _staging_artifact_dirs(root, gid)
                    )
                    removed += remove_artifact_directories(
                        [directory for directory in directories if artifact_names_any(directory, named)], root
                    )
            except (AtomicRescueArtifactError, OSError) as exc:
                failures.append(str(exc))
        return removed, failures

    erased, removed, failures = erase([root], texts, remove)
    if failures:
        raise AtomicRescueArtifactError("; ".join(failures))
    return erased, removed
