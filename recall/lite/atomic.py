"""Atomic rescue on a lite store: build the artifact the trust gate serves, after each write.

`recall.trust` applies the rescue to any store once RECALL_ATOMIC_RESCUE_MODE is active: it loads
one artifact of micro-view vectors (`recall.atomic_rescue`), refuses it unless its lineage is the
serving lineage, and moves at most one parent, scored by its own cosine, to rank six. On
PostgreSQL the artifact is built before a generation is promoted
(`recall.generation_rescue.ensure_for_promotion`), or by hand with `recall generation rescue`.
A lite store has no promotion, so `ensure_rescue_artifact` builds it after every
write that keeps a calibration in force: a refresh, an index, and a background refit landing.
Both backends run one build (`recall.rescue_build.build`); this module is the lite store's target.

Off unless configured; `recall setup --lite` and the PostgreSQL wizard configure it on
(`recall.rescue_build.rescue_settings`). It builds only when RECALL_ATOMIC_RESCUE_ARTIFACT_ROOT is set and the store's
tenant resolves to the active mode exactly as the server's and the CLI's search resolve it
(`recall._env.tenant_retrieval_environment`), so the builder and the search agree.

An artifact is keyed by the generation AND the calibration. A lite store's calibration can change
while its corpus does not (a background refit lands), and an artifact is immutable once written:
a directory named by the generation alone would have to be replaced while a search may have its
matrix mapped, which Windows refuses. `LiteStore.atomic_rescue_manifest` names the same key for
the trust gate. Nothing is built without a certified calibration: strict search refuses before it
reaches the rescue, and an artifact's lineage names the calibration it serves beside.

Each store keeps its artifacts in a folder of its own under the root, `store-<digest>`, named by
its tenant and resolved file path, and a build removes old artifacts from that folder only. Two
stores sharing a root (two projects, or two MCP servers) therefore never remove each other's.
Artifacts built before this layout sit at the top of the root: a search still serves one whose key
is in force, after the same lineage check, and no build removes them, since their owner is unknown.
A refit that lands on an unchanged corpus copies the matrix and views of the artifact it
supersedes rather than assembling them again.

The views of each chunk text are embedded once and kept in `<root>/micro-views.sqlite`
(`recall.atomic_view_store`), keyed by embedder profile and text, so a build embeds only the
views of texts no earlier build saw. The first build is the expensive one: a chunk of `w` words
has about `w / 12` views, each embedded like a passage.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
from collections.abc import Callable, Container, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall.atomic_artifact import (
    ARTIFACT_FILES,
    AtomicRescueArtifactError,
    artifact_names_any,
    evict_atomic_rescue_artifacts,
    load_atomic_rescue_artifact,
    remove_artifact_directories,
    require_atomic_dependency,
    rescue_parents,
    resolve_atomic_rescue_manifest,
)
from recall.hidden_sources import including_hidden
from recall.observability import get_logger
from recall.rescue_build import (
    CLI_RESCUE_KEYS,
    MODE_BY_TENANT_ENV,
    MODE_ENV,
    ROOT_ENV,
    VIEW_STORE_NAME,
    WHEN_MISSING_ENV,
    Built,
    Lineage,
    Overtaken,
    Parents,
    RescueRoots,
    RescueSettingError,
    artifact_root,
    build,
    configured_root,
    erase,
    rescue_active,
    rescue_settings,
)

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.lite.store import CorpusSnapshot, LiteStore

_log = get_logger(__name__)

__all__ = [
    "CLI_RESCUE_KEYS", "MODE_BY_TENANT_ENV", "MODE_ENV", "ROOT_ENV", "VIEW_STORE_NAME", "WHEN_MISSING_ENV",
    "BuildReport", "RescueSettingError", "artifact_in_force", "artifact_root", "configured_root",
    "ensure_rescue_artifact", "erase_forgotten", "erase_replaced", "forget_roots", "manifest_path",
    "rescue_active", "rescue_settings", "serving_manifest", "store_default_root", "unreached_rescue_roots",
]

#: The directory names of artifacts, in a store's folder and, from the flat layout, at the top of
#: the root: a build counts them and a forget reports any that may retain erased content.
_ARTIFACT_NAME = re.compile(r"lite-[0-9a-f]{16}\.cal_[0-9a-f]+")


@dataclass(frozen=True)
class BuildReport:
    """What one `ensure_rescue_artifact` did: the artifact in force, or why there is none."""

    manifest: Path | None
    reason: str
    counts: dict[str, int] = field(default_factory=dict)

    def render(self) -> str:
        return f"atomic       {self.reason}"


def manifest_path(root: str | Path, store: LiteStore, generation_id: str, calibration_id: str | None) -> Path:
    """The manifest of `store`'s artifact serving `generation_id` beside `calibration_id`."""
    if calibration_id is None:
        raise AtomicRescueArtifactError("atomic rescue on a lite store requires a certified calibration")
    if not Path(root).expanduser().is_absolute():
        # Each process would resolve it against its own working directory, so a CLI build and an
        # MCP server started elsewhere would write and read different roots.
        raise AtomicRescueArtifactError(f"{ROOT_ENV} must be an absolute path, not {str(root)!r}")
    return resolve_atomic_rescue_manifest(_store_folder(root, store), f"{generation_id}.{calibration_id}")


def _store_folder(root: str | Path, store: LiteStore) -> Path:
    """`store`'s own folder under the root, named by its tenant and resolved file path."""
    identity = f"{store.tenant}\0{os.path.normcase(store.path.resolve())}"
    return Path(root).expanduser() / f"store-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:16]}"


def serving_manifest(root: str | Path, store: LiteStore, generation_id: str, calibration_id: str | None) -> Path:
    """The manifest a search loads: `store`'s own, else one of the same key left by the flat layout.

    So a root built before per-store folders keeps serving until the next build writes its own.
    The trust gate checks the lineage of either before serving it.
    """
    manifest = manifest_path(root, store, generation_id, calibration_id)
    if manifest.is_file():
        return manifest
    flat = resolve_atomic_rescue_manifest(root, manifest.parent.name)
    return flat if flat.is_file() else manifest


def store_default_root(store_path: Path) -> Path:
    """Where `recall setup --lite` puts a store's rescue artifacts: beside the store file."""
    return store_path.with_name(store_path.name + ".atomic")


class _EmbeddingBindingChanged(AtomicRescueArtifactError):
    """The embedding binding changed while an erasure was rebuilding rescue."""


def ensure_rescue_artifact(
    store: LiteStore,
    embedder: Embedder,
    *,
    env: Mapping[str, str] | None = None,
    snapshot: CorpusSnapshot | None = None,
) -> BuildReport | None:
    """Build the artifact for the corpus and calibration in force now; None when the rescue is off.

    Raises when a build fails, so a write that called it reports the failure instead of leaving a
    store whose every active search would refuse on a missing artifact without saying why. A
    background refit has no caller to report to: it logs the failure, and the next write that
    changes the memory, or `recall lite refresh --force`, builds again. A build a forget or a
    refit overtook is reported, not raised (`_LiteTarget.overtaken`): the write that overtook it
    builds again.
    """
    from recall.compiled_graph.service import ensure_for_store
    from recall.lite.calibration_serving import vectors_match_embedding

    def embedding_current() -> bool:
        return vectors_match_embedding(store.embedding_fingerprints(), embedder) and (
            snapshot is None or store.calibration_binding_matches(snapshot, str(embedder.name), int(embedder.dim))
        )

    moved = BuildReport(None, "not built: the embedding binding changed during upkeep")
    if not embedding_current():
        return moved

    # Every Lite write that keeps a calibration in force passes here, so the compiled graph is built
    # beside the rescue whether or not the rescue is on. It never raises into the write.
    compiled = ensure_for_store(store, embedder, os.environ if env is None else env)
    if compiled:
        _log.info(compiled)
    root = configured_root(store.tenant, env)
    if root is None:
        return None
    # Before an artifact another environment built could be taken for a damaged one and removed.
    require_atomic_dependency()
    resolution = store.resolve_calibration()
    calibration_id = _certified_calibration_id(resolution)
    if calibration_id is None:
        return BuildReport(None, f"not built: the calibration is {resolution.status.value}")
    try:
        built = build(_LiteTarget(store, root, calibration_id, embedding_current), embedder)
    except _EmbeddingBindingChanged:
        return moved
    return BuildReport(built.manifest, built.reason, built.counts)


class _LiteTarget:
    """A lite store's artifact (`recall.rescue_build.RescueTarget`): in the store's own folder,
    keyed by the corpus and calibration in force when the build starts, guarded by that folder's
    publish mutex, which a forget takes too."""

    damaged = (
        "is left from an earlier build and cannot be removed while a process (another one, or a search "
        "in flight here) has its matrix open; the next write builds it once that mapping is released"
    )

    def __init__(
        self, store: LiteStore, root: Path, calibration_id: str, embedding_current: Callable[[], bool],
    ) -> None:
        binding = store.generation_binding()
        self.embedding_current = embedding_current
        self.store, self.root, self.calibration_id = store, root, calibration_id
        self.generation_id = binding["generation_id"]
        self.manifest = manifest_path(root, store, self.generation_id, calibration_id)  # refuses a relative root
        self.lineage: Lineage = {
            "generation_id": self.generation_id,
            "calibration_id": calibration_id,
            "pipeline_fingerprint": binding.get("pipeline_fingerprint"),
            "corpus_fingerprint": binding["corpus_fingerprint"],
        }

    def lock(self) -> AbstractContextManager[object]:
        folder = self.manifest.parent.parent
        folder.mkdir(parents=True, exist_ok=True)
        return _publication_lock(self.store, folder)

    @contextmanager
    def bind(self, embedder: Embedder) -> Iterator[tuple[Lineage, Callable[[], Parents]]]:
        if not self.embedding_current():
            raise _EmbeddingBindingChanged()
        if str(self.root) not in self.store.rescue_roots():
            # Before anything is written there, so a forget from any process finds it (CCA SEC-001).
            self.store.record_rescue_root(self.root)
        yield self.lineage, self.parents

    def serves(self, lineage: Lineage, embedder: Embedder) -> bool:
        # Checked on disk first, because the loader answers a key it has cached without reading the
        # directory again, and an interrupted removal can leave part of one.
        if not all((self.manifest.parent / name).is_file() for name in ARTIFACT_FILES):
            return False
        try:
            load_atomic_rescue_artifact(self.manifest).assert_lineage(**lineage, embedder=embedder)
        except AtomicRescueArtifactError:
            return False
        return True

    def siblings(self) -> list[Path]:
        return sorted(self.manifest.parent.parent.glob(f"{self.generation_id}.*"))

    @including_hidden()
    def parents(self) -> Parents:
        return rescue_parents(self.store.iter_chunks())

    def moved(self, parents: Parents, *, written: Path | None = None) -> bool:
        if self.store.corpus_fingerprint() == self.lineage["corpus_fingerprint"]:
            if written is None or self.embedding_current():
                return False
            remove_artifact_directories([written], self.root)
            return True
        try:
            _erase_stale_views(self.store, self.root, parents)
        finally:
            if written is not None:
                remove_artifact_directories([written], self.root)
        return True

    def calibration_current(self) -> bool:
        return self.embedding_current() and _key_in_force(self.store) == self.manifest.parent.name

    def overtaken(self, why: Overtaken, counts: dict[str, int]) -> Built:
        if why == "publication":
            return Built(None, "not built: the memory changed during publication", counts)
        return Built(None, "not built: the memory or its calibration changed during the build", counts)

    def published(self) -> None:
        _remove_others(self.manifest.parent.parent, keep={self.manifest.parent.name, _key_in_force(self.store)})

    def publication_note(self) -> str:
        # Their owner is unknown, so they are reported rather than removed (docs/LITE.md).
        flat = sum(1 for entry in self.root.iterdir() if entry.is_dir() and _ARTIFACT_NAME.fullmatch(entry.name))
        return f"; {flat} artifact folder(s) from before per-store folders remain in {self.root}" if flat else ""


@contextmanager
def _publication_lock(store: LiteStore, folder: Path) -> Iterator[None]:
    """Use the same lock order as `LiteStore.erasing`, which already holds the store lock."""
    from recall.lite.writer_lock import _mutex

    with store._lock, _mutex(folder, "publish"):
        yield


@including_hidden()
def _erase_stale_views(store: LiteStore, root: Path, parents: Parents) -> None:
    """Erase committed view batches for texts a concurrent forget removed."""
    from recall.atomic_view_store import AtomicViewStore, chunk_view_digest

    if not parents:
        return
    current = {chunk.text for chunk in store.iter_chunks()}
    stale = {chunk_view_digest(text) for *_, text in parents if text not in current}
    if stale:
        with AtomicViewStore(root / VIEW_STORE_NAME) as views:
            views.erase_digests(stale)


def erase_forgotten(
    store: LiteStore, roots: Sequence[Path], texts: Sequence[str], sources: Sequence[str]
) -> tuple[int, int]:
    """Erase what the rescue keeps of forgotten chunks: ``(view rows erased, artifacts removed)``.

    Run by a forget after the chunks are deleted, with their texts read before, under the roots
    `forget_roots` names, read regardless of mode, since a rescue turned off keeps what it built.
    The views are erased by text digest from `<root>/micro-views.sqlite`, and every artifact in the
    store's own folder is removed except the one the store resolves now: each other one was built
    from a corpus that held the forgotten chunks, and keeps their view vectors and sources. An
    artifact left at the top of the root by the layout before per-store folders has an unknown
    owner. Reports any such artifact that names a forgotten source or cannot be read. Every failure
    is raised as one error after every root was tried (CCA STAKES-005).
    """
    from recall.errors import LiteStoreError

    named = set(sources)
    unowned: list[Path] = []

    def remove(root: Path) -> tuple[int, list[str]]:
        removed, failures = 0, []
        try:
            own = _store_folder(root, store)
            own.mkdir(parents=True, exist_ok=True)
            with _publication_lock(store, own):
                keep = _key_in_force(store)
                doomed = [
                    entry for entry in own.iterdir()
                    if entry.name != keep and entry.is_dir() and _ARTIFACT_NAME.fullmatch(entry.name)
                ]
                removed = remove_artifact_directories(doomed, root)
        except (AtomicRescueArtifactError, LiteStoreError, OSError) as exc:
            failures.append(str(exc))
        try:
            unowned.extend(
                entry for entry in root.iterdir()
                if entry.is_dir() and _ARTIFACT_NAME.fullmatch(entry.name) and artifact_names_any(entry, named)
            )
        except OSError as exc:
            failures.append(f"could not list rescue artifacts under {root}: {exc}")
        return removed, failures

    erased, removed, failures = erase(roots, texts, remove)
    if unowned:
        failures.append(
            "legacy atomic rescue artifact owner is unknown; confirm ownership before removing "
            + ", ".join(str(entry) for entry in sorted(unowned))
        )
    if failures:
        raise AtomicRescueArtifactError("; ".join(failures))
    return erased, removed


def erase_replaced(store: LiteStore, replaced: Sequence[tuple[str, dict[str, Any]]]) -> None:
    """Erase what the embedding cache and the rescue's view stores keep of chunk texts a write replaced.

    Run by `LiteStore.replace_sources` after its commit, with the `(text, metadata)` of the rows an
    edit removed. A forget erases by the texts the store holds when it runs, so without this an
    edited memo's earlier text would keep its vectors in both after the memo is forgotten (CCA
    STAKES-002). Another chunk or store with the same text loses only cached vectors, which costs a
    re-embed. A failure is logged, not raised: the replacement has committed, and an index run
    failed here would not replace the rows again, so raising retries nothing.
    """
    from recall.atomic_view_store import AtomicViewStore, chunk_view_digest
    from recall.cache import erase_cached_digests, text_digests

    try:
        erase_cached_digests(text_digests(replaced))
        digests = {chunk_view_digest(text) for text, _ in replaced}
        roots = forget_roots(store, None)
        unavailable = [*roots.unreached, *roots.unchecked]
        if unavailable:
            _log.warning(
                "could not reach atomic rescue roots %s while erasing replaced views of %s",
                ", ".join(unavailable), store.path,
            )
        for root in roots.usable:
            if (root / VIEW_STORE_NAME).is_file():
                with AtomicViewStore(root / VIEW_STORE_NAME) as views:
                    views.erase_digests(digests)
    except Exception:  # BROAD-CATCH: fail-open  # the replacement committed; see the docstring
        _log.exception(
            "erasing the replaced text of %s from the embedding cache or the atomic rescue failed; "
            "its vectors stay there until a forget of the same text or eviction",
            store.path,
        )


def _root_is_directory(root: Path) -> bool | None:
    try:
        return root.is_dir()
    except OSError:
        return None


def unreached_rescue_roots(store: LiteStore) -> list[str]:
    """Recorded roots this process cannot reach."""
    return [raw for raw in store.rescue_roots() if not _root_is_directory(Path(raw))]


def forget_roots(store: LiteStore, env: Mapping[str, str] | None) -> RescueRoots:
    """Check the configured, setup default, and recorded roots from one metadata snapshot."""
    unread = False
    try:
        recorded = {Path(raw): raw for raw in store.rescue_roots()}
    except (ValueError, TypeError, sqlite3.Error):
        _log.exception("the atomic rescue roots of tenant %r could not be read", store.tenant)
        recorded = {}
        unread = True

    unreached: list[str] = []
    unchecked: list[str] = []
    try:
        named = artifact_root(env)
    except RuntimeError:
        values = os.environ if env is None else env
        unchecked.append(values.get(ROOT_ENV, "").strip())
        named = None

    candidates = [named] if named is not None else []
    candidates.extend([store_default_root(store.path), *recorded])
    usable: list[Path] = []
    for root in dict.fromkeys(candidates):
        reachable = _root_is_directory(root)
        if reachable:
            usable.append(root)
        elif root in recorded:
            unreached.append(recorded[root])
        elif reachable is None:
            unchecked.append(str(root))
    return RescueRoots(usable, unreached, unread, unchecked=unchecked)


def _certified_calibration_id(resolution: Any) -> str | None:
    """The calibration a rescue artifact is built for: the resolved one when it is certified, else
    None, one rule for the builder and the in-force checks (CCA CODE-019)."""
    from recall.calibration_v2 import CalibrationStatus

    if resolution.status is not CalibrationStatus.CERTIFIED or resolution.artifact is None:
        return None
    return str(resolution.artifact.calibration_id)


def _key_in_force(store: LiteStore) -> str | None:
    """The artifact key the store resolves now (`manifest_path`); None without a certified calibration."""
    calibration_id = _certified_calibration_id(store.resolve_calibration())
    if calibration_id is None:
        return None
    return f"{store.generation_binding()['generation_id']}.{calibration_id}"


def artifact_in_force(store: LiteStore, root: Path) -> bool:
    """Whether all files for the current rescue are on disk.

    The trust gate verifies the artifact and its lineage when it loads it.
    """
    calibration_id = _certified_calibration_id(store.resolve_calibration())
    if calibration_id is None:
        return False
    generation_id = store.generation_binding()["generation_id"]
    directory = serving_manifest(root, store, generation_id, calibration_id).parent
    return all((directory / name).is_file() for name in ARTIFACT_FILES)


def _remove_others(folder: Path, *, keep: Container[str | None]) -> None:
    """Remove the artifacts this module wrote in one store's `folder` for other corpora or calibrations.

    `keep` names this build's key and the key in force when it finished: a background refit
    builds under its own lane, so the other build may have published the one a search now needs.
    The folder is this module's alone, so every directory in it is an artifact, except a dot-named
    one, which is a build still staging and is left to it.
    Best effort, for a stated reason: Windows refuses to delete a matrix a serving process still
    has mapped, and that artifact is then removed by the next build. A part left behind is never
    served: a build of its key checks every member on disk before reusing it. This process's own
    cached artifacts in them are evicted first: a refit's build loads the artifact it supersedes to
    copy it (`_sibling`), and on Windows that mapping kept the directory, as did the build's own
    references to it, which it drops before calling this.
    """
    doomed = [
        entry for entry in folder.iterdir()
        if entry.is_dir() and not entry.name.startswith(".") and entry.name not in keep
    ]
    evict_atomic_rescue_artifacts(doomed)
    for entry in doomed:
        shutil.rmtree(entry, ignore_errors=True)
