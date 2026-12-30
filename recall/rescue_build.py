"""Build an atomic rescue artifact, and erase what the rescue keeps of forgotten chunks, on either backend.

`recall.trust` loads one artifact of micro view vectors per generation and calibration
(`recall.atomic_rescue`). Both backends build it the same way, in the same order, and this module
is that one build: take the lock, read the lineage and record the root, keep an artifact already
in force, reuse a sibling built for another calibration of the same corpus or assemble the views,
refuse when a forget or a recalibration overtook the build, publish, and verify a winner after an
`OSError`. What differs is supplied by a `RescueTarget`: a lite store's
(`recall.lite.atomic`), built after each write, and a PostgreSQL generation's
(`recall.generation_rescue`), built before a promotion. The target decides where the artifact
lives, which lock guards it, and whether an overtaken build is reported or raised.

`erase` is the forget's half: under every root a store's rescue reaches, the views of the
forgotten texts are erased by digest and the target removes the artifacts that keep them. A store
offers both through `atomic_rescue_roots` and `erase_atomic_rescue`, which `recall.memory_lifecycle`
calls without knowing the store's type.

The rescue's settings are read here as well, so neither backend reads them from the other.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, runtime_checkable

from recall._env import runtime_environment
from recall.atomic_artifact import (
    ARTIFACT_FILES,
    AtomicRescueArtifact,
    AtomicRescueArtifactError,
    evict_atomic_rescue_artifacts,
    load_atomic_rescue_artifact,
    write_atomic_rescue_artifact,
)
from recall.errors import RecallError
from recall.state_dir import make_dir, write_ignore

if TYPE_CHECKING:
    from recall.embeddings import Embedder

__all__ = [
    "CLI_RESCUE_KEYS", "MODE_BY_TENANT_ENV", "MODE_ENV", "ROOT_ENV", "VIEW_STORE_NAME", "WHEN_MISSING_ENV",
    "Built", "ErasureRescueRoots", "Lineage", "Overtaken", "Parents", "RescueRoots", "RescueSettingError", "RescueStore",
    "RescueTarget", "artifact_root", "build", "configured_root", "erase", "rescue_active",
    "rescue_settings",
]

ROOT_ENV = "RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT"
MODE_ENV = "RECALL_ATOMIC_RESCUE_MODE"
MODE_BY_TENANT_ENV = "RECALL_ATOMIC_RESCUE_MODE_BY_TENANT"
WHEN_MISSING_ENV = "RECALL_ATOMIC_RESCUE_WHEN_MISSING"
VIEW_STORE_NAME = "micro-views.sqlite"
#: The settings an installer writes for the CLI, which `recall.wizard.wiring` replaces on every run
#: (CCA CODE-010).
CLI_RESCUE_KEYS = (MODE_BY_TENANT_ENV, ROOT_ENV, WHEN_MISSING_ENV)

#: ``(chunk id, source, ordinal, text)`` of each chunk an artifact is assembled from.
Parents = list[tuple[str, str, int, str]]


class Lineage(TypedDict):
    """The four identity fields required to attest an artifact."""

    generation_id: str | None
    calibration_id: str | None
    pipeline_fingerprint: str | None
    corpus_fingerprint: str | None


#: Why a build stopped without publishing: a forget changed the corpus before it published, the
#: calibration in force changed, or a forget changed the corpus while it published.
Overtaken = Literal["corpus", "calibration", "publication"]


def configured_root(tenant: str, env: Mapping[str, str] | None = None) -> Path | None:
    """The artifact root when the rescue is active for `tenant`, else None."""
    from recall._env import tenant_retrieval_environment

    values = tenant_retrieval_environment(os.environ if env is None else env, tenant)
    root = values.get(ROOT_ENV, "").strip()
    if not root or not rescue_active(tenant, env):
        return None
    return Path(root).expanduser()


def rescue_active(tenant: str, env: Mapping[str, str] | None = None) -> bool:
    """Whether RECALL_ATOMIC_RESCUE_MODE resolves to `active` for `tenant`, with or without a root."""
    from recall._env import tenant_retrieval_environment

    values = tenant_retrieval_environment(os.environ if env is None else env, tenant)
    return values.get(MODE_ENV, "off").strip().lower() == "active"


def artifact_root(env: Mapping[str, str] | None = None) -> Path | None:
    """The configured root whatever the mode, when it is absolute; None otherwise.

    The one reading of the root for the paths that act on what a rescue built, which a rescue
    turned off keeps (a forget, gc, `recall generation rescue`). The builders refuse a relative
    root, so nothing was written under one.
    """
    value = (os.environ if env is None else env).get(ROOT_ENV, "").strip()
    root = Path(value).expanduser() if value else None
    return root if root is not None and root.is_absolute() else None


class RescueSettingError(ValueError, RecallError):
    """A rescue setting an installer refuses; `key` names the variable (CCA CODE-005)."""

    def __init__(self, key: str, message: str) -> None:
        super().__init__(message)
        self.key = key


def rescue_settings(
    default_root: Path | None, *, off_reason: str = "", env: Mapping[str, str] | None = None
) -> tuple[dict[str, str], str]:
    """The atomic rescue settings an installer registers, and a note when the rescue stays off.

    Shared by `recall setup --lite` and the PostgreSQL wizard. On by default (owner decision
    2026-11-15): active, with its artifacts under `default_root`. A mode or root the shell sets is
    used as it is, and a root is kept with `off` or `shadow` too, so a forget still erases what it
    holds. A mistyped mode or a relative root raises RescueSettingError: the server refuses to start on the
    first, and under the second the build and the server would resolve different roots. With no
    mode set, the rescue stays off, with a note, without the `atomic` dependencies, when the
    caller gives an `off_reason`, or when there is no `default_root`.
    """
    import importlib.util

    from recall._env import _ATOMIC_RESCUE_MODES

    source = os.environ if env is None else env
    mode = source.get(MODE_ENV, "").strip()
    root = source.get(ROOT_ENV, "").strip()
    if mode and mode.lower() not in _ATOMIC_RESCUE_MODES:
        raise RescueSettingError(MODE_ENV, f"{MODE_ENV} must be off, shadow, or active, not {mode!r}")
    if root and not Path(root).expanduser().is_absolute():
        raise RescueSettingError(ROOT_ENV, f"{ROOT_ENV} must be an absolute path, not {root!r}")
    if not mode:
        off = ""
        if any(importlib.util.find_spec(name) is None for name in ("numpy", "threadpoolctl")):
            off = 'atomic rescue is off: pip install "recall-rag[atomic]" and run it again to turn it on'
        elif off_reason:
            off = f"atomic rescue is off: {off_reason}"
        if off:
            # A root an earlier run built under stays registered, so a forget still erases what it
            # holds (CCA ENV-002).
            kept = root or (str(default_root) if default_root is not None and default_root.is_dir() else "")
            return ({MODE_ENV: "off", ROOT_ENV: kept} if kept else {}), off
        mode = "active"
    if mode.lower() == "active" and not root:
        if default_root is None:
            return {}, f"atomic rescue is off: set {ROOT_ENV} to turn it on"
        root = str(default_root)
    elif not root and default_root is not None and default_root.is_dir():
        root = str(default_root)
    return {MODE_ENV: mode, **({ROOT_ENV: root} if root else {})}, ""


@dataclass(frozen=True)
class Built:
    """What one build did: the manifest in force, or None and why there is none."""

    manifest: Path | None
    reason: str
    counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class RescueRoots:
    """Usable and unreachable rescue roots, whether reading the recorded roots failed, and
    settings or other paths whose provenance could not be established."""

    usable: list[Path]
    unreached: list[str]
    unread: bool = False
    unchecked: list[str] = field(default_factory=list)


@runtime_checkable
class RescueStore(Protocol):
    """A store whose atomic rescue a forget erases: `recall.lite.LiteStore` and
    `recall.generation_store.GenerationStore`."""

    def atomic_rescue_roots(self, env: Mapping[str, str] | None) -> RescueRoots:
        """The roots a forget erases under, read before the chunks are deleted and again after."""

    def erase_atomic_rescue(
        self, roots: Sequence[Path], texts: Sequence[str], sources: Sequence[str]
    ) -> tuple[int, int, list[str]]:
        """Erase what the rescue keeps of forgotten chunks under `roots`: ``(views erased,
        artifacts removed, roots that failed)``; a store may raise instead of naming roots."""


@dataclass
class ErasureRescueRoots:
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


class RescueTarget(Protocol):
    """One artifact to build: where it lives, and what its backend does at each step of `build`."""

    generation_id: str
    calibration_id: str
    root: Path
    #: Where this build publishes, `<directory>/manifest.json`.
    manifest: Path
    #: Completes "<directory> ..." when a damaged artifact cannot be removed.
    damaged: str

    def lock(self) -> AbstractContextManager[object]:
        """The lock a build holds to inspect and to publish; a forget takes it to remove."""

    def bind(self, embedder: Embedder) -> AbstractContextManager[tuple[Lineage, Callable[[], Parents]]]:
        """Enter under the lock to capture lineage and record the root before writing. Leave
        after the optional parent scan, so the parent reader releases its resources before embedding."""

    def serves(self, lineage: Lineage, embedder: Embedder) -> bool:
        """Whether an artifact already serves `lineage`, verified by the serving loader."""

    def siblings(self) -> list[Path]:
        """The directories of this generation's artifacts, of any calibration."""

    def moved(self, parents: Parents, *, written: Path | None = None) -> bool:
        """Whether a forget changed the corpus since `bind`. When it did, erase the views of
        `parents` it removed, and the artifact `written`, which a forget could not have found."""

    def calibration_current(self) -> bool:
        """Whether the calibration in force is still the one this build is for."""

    def overtaken(self, why: Overtaken, counts: dict[str, int]) -> Built:
        """Report, or raise, a build that stopped without publishing."""

    def published(self) -> None:
        """Clean up after publication while still holding the lock."""

    def publication_note(self) -> str:
        """Report after releasing the publication lock."""


def build(target: RescueTarget, embedder: Embedder) -> Built:
    """Build `target`'s artifact for its corpus and calibration, or keep the one in force.

    The caller has checked the `atomic` dependencies and that the calibration is certified, since
    an artifact is keyed by it. Raises when the build fails; an overtaken build is whatever the
    target's `overtaken` makes it.
    """
    from recall.atomic_view_store import AtomicViewStore, assemble
    from recall.embeddings import embed_document_groups, embedding_profile, embedding_profile_id
    from recall.version import __version__

    in_force = Built(target.manifest, f"in force for {target.generation_id}")
    with ExitStack() as parent_source:
        with target.lock():
            lineage, read_parents = parent_source.enter_context(target.bind(embedder))
            if target.serves(lineage, embedder):
                return in_force
            # On Windows a damaged mapped matrix cannot be removed: refuse before the scan.
            _remove_damaged(target)
        sibling = _sibling(target.siblings(), lineage, embedder)
        parents = read_parents() if sibling is None else []
    # The root holds view vectors and the sources of memo chunks, like the `.recall` directory.
    make_dir(target.root)
    write_ignore(target.root)
    profile = embedding_profile(embedder).fingerprint()
    if sibling is not None:
        # The same corpus under the calibration a recalibration replaced: the matrix and views depend
        # on the corpus and the embedder only, so they are copied rather than assembled again.
        # A concurrent forget must be able to evict the sibling's mapping on Windows.
        matrix, metadata = sibling.matrix.copy(), [dataclasses.asdict(view) for view in sibling.views]
        ordinary = sibling.ordinary_chunk_count
        counts = {"parents": sibling.parent_count, "views": sibling.view_count, "embedded_views": 0}
        del sibling
    else:
        try:
            with AtomicViewStore(target.root / VIEW_STORE_NAME) as views:
                matrix, metadata, counts = assemble(
                    parents, views, profile, int(embedder.dim), lambda groups: embed_document_groups(embedder, groups)
                )
        except Exception:  # BROAD-CATCH: cleanup-only  # earlier view batches may have committed
            target.moved(parents)
            raise
        ordinary = len(parents)
    # Assembly can commit the views of texts a forget removed while it ran.
    if target.moved(parents):
        return target.overtaken("corpus", counts)
    with target.lock():
        # A forget that finished before the lock must not get a stale artifact back.
        if target.moved(parents):
            return target.overtaken("corpus", counts)
        if not target.calibration_current():
            return target.overtaken("calibration", counts)
        if target.serves(lineage, embedder):
            return in_force
        _remove_damaged(target)
        try:
            write_atomic_rescue_artifact(
                target.manifest.parent,
                matrix=matrix,
                views=metadata,
                generation_id=target.generation_id,
                calibration_id=target.calibration_id,
                pipeline_fingerprint=str(lineage["pipeline_fingerprint"]),
                corpus_fingerprint=str(lineage["corpus_fingerprint"]),
                embedding_profile=embedding_profile_id(embedder),
                embedding_fingerprint=profile,
                ordinary_chunk_count=ordinary,
                source_commit=f"recall-rag {__version__}",
            )
        except OSError:
            # A concurrent build of the same key published first: refused before staging
            # (FileExistsError) or at the rename onto its directory (ENOTEMPTY, or access denied on
            # Windows). With no artifact there, the failure was this build's own. The winner's is
            # verified here; this build's own was, by the writer, which loads its stage with the
            # serving loader before it publishes it.
            if not target.manifest.is_file():
                raise
            load_atomic_rescue_artifact(target.manifest).assert_lineage(**lineage, embedder=embedder)
        del matrix
        # A forget that committed while this build published could not find its artifact.
        if target.moved(parents, written=target.manifest.parent):
            return target.overtaken("publication", counts)
        target.published()
    note = target.publication_note()
    return Built(
        target.manifest,
        f"built for {target.generation_id}: {counts['views']} view(s) of {counts['parents']} chunk(s), "
        f"{counts['embedded_views']} newly embedded{note}",
        counts,
    )


def _remove_damaged(target: RescueTarget) -> None:
    """Remove the directory of `target.manifest`, which serves nothing: a damaged artifact of this
    very key. Raises when it stays, which Windows makes it do while a process has its matrix mapped."""
    directory = target.manifest.parent
    if not directory.exists():
        return
    # This process's cache maps the matrix it last loaded, and Windows refuses to delete it. Only
    # this directory is evicted, so another artifact in force is not reloaded by the next search.
    evict_atomic_rescue_artifacts([directory])
    shutil.rmtree(directory, ignore_errors=True)
    if directory.exists():
        raise AtomicRescueArtifactError(f"{directory} {target.damaged}")


def _sibling(directories: Sequence[Path], lineage: Lineage, embedder: Embedder) -> AtomicRescueArtifact | None:
    """A complete artifact of this corpus under another calibration, verified; None when there is none."""
    for directory in directories:
        if not all((directory / name).is_file() for name in ARTIFACT_FILES):
            continue
        try:
            artifact = load_atomic_rescue_artifact(directory / "manifest.json")
            if artifact.calibration_id == lineage["calibration_id"]:
                continue
            sibling_lineage: Lineage = {**lineage, "calibration_id": artifact.calibration_id}
            artifact.assert_lineage(**sibling_lineage, embedder=embedder)
        except AtomicRescueArtifactError:
            continue
        return artifact
    return None


def erase(
    roots: Sequence[Path], texts: Sequence[str], remove: Callable[[Path], tuple[int, list[str]]]
) -> tuple[int, int, list[str]]:
    """Erase what the rescue keeps of forgotten chunks under the discovered `roots`:
    ``(view rows erased, artifacts removed, failures)``.

    The views are erased by the digest of each of `texts`, read before the chunks were deleted;
    `remove` removes the root's artifacts that keep them and returns how many, with its own
    failures. Every step runs whatever an earlier one did, since the views and the artifacts hold
    the same vectors (CCA STAKES-005); the caller decides how to report the failures.
    """
    from recall.atomic_view_store import AtomicViewStore, chunk_view_digest

    erased = removed = 0
    failures: list[str] = []
    digests = {chunk_view_digest(text) for text in texts}
    for root in roots:
        try:
            reachable = root.is_dir()
        except OSError as exc:
            failures.append(f"could not reach the rescue root {root}: {exc}")
            continue
        if not reachable:
            failures.append(f"the rescue root {root} is no longer reachable")
            continue
        views_path = root / VIEW_STORE_NAME
        if digests:
            try:
                if views_path.is_file():
                    with AtomicViewStore(views_path) as views:
                        erased += views.erase_digests(digests)
            except Exception as exc:  # BROAD-CATCH: error-translation  # returned, after the artifacts go
                failures.append(f"the views in {views_path} could not be erased: {exc}")
        gone, failed = remove(root)
        removed += gone
        failures += failed
    return erased, removed, failures
