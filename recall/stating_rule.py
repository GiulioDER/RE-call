"""Operator policy for which sources may state facts."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from recall.observability import get_logger
from recall.uploads import _fold, _location, _runs_through_uploads

_log = get_logger("stated_facts")


#: Where memos may state facts, comma or space separated; `none` turns stating off. On a lite store
#: a prefix names a stored, root-relative name; on PostgreSQL it names a place: a URI, an absolute
#: path, or a path under RECALL_INDEX_ROOT. Unset, a lite store states from the folders its
#: refresh follows and PostgreSQL states nothing.
STATED_FACT_SOURCES_ENV = "RECALL_STATED_FACT_SOURCES"

def _under(path: Path, root: Path) -> bool:
    # Matches a source against configured stating prefixes; no file is read.
    # ast-grep-ignore: containment-via-confined
    return path == root or path.is_relative_to(root)


@dataclass(frozen=True)
class StatingRule:
    """Which memos may state facts: the operator's prefixes, else the folders a refresh follows.

    On a lite store `prefixes` match a memo's stored name (`metadata.file`, relative to the store's
    key root) on a path boundary, so `memos` admits `memos/x.md` and not `memos2/x.md`. On
    PostgreSQL (`by_source`) they match the memo's SOURCE, its absolute location: a stored name
    there is relative to whatever path a caller indexed, or to a manifest's common directory, so
    the same prefix would admit different folders depending on how a memo arrived (review of PR B,
    2026-10-16). `roots` match the absolute source too. An upload staged by `recall_ingest` never
    states, whatever any of them says: its text came from outside.

    An upload is recognised by where it is staged, structurally: a memo whose stored name or
    unquoted source runs through `uploads/<tenant>/` is one. The test needs no environment on
    purpose. The first version derived the uploads folder from RECALL_INDEX_ROOT, and a refresh run
    without the server's environment, or a caller passing an env of its own, did not recognise it,
    so an upload's facts became current (security review, 2026-10-15). A memo folder a person
    happens to keep at `uploads/<tenant>/` is treated as uploads too: it fails closed.
    """

    prefixes: tuple[str, ...] = ()
    roots: tuple[Path, ...] = ()
    tenant: str | None = None
    by_source: bool = False

    def admits(self, name: str, source: str) -> bool:
        location = _location(source)
        if self.tenant is not None and (
            _runs_through_uploads(Path(name).parts, self.tenant)
            or _runs_through_uploads(Path(location).parts, self.tenant)
        ):
            return False
        if self.by_source:
            return any(location == prefix or location.startswith(prefix + "/") for prefix in self.prefixes)
        if self.prefixes:
            return any(name == prefix or name.startswith(prefix + "/") for prefix in self.prefixes)
        return any(_under(Path(location), root) for root in self.roots)


def _source_prefixes(parts: Sequence[str], values: Mapping[str, str]) -> tuple[str, ...]:
    """PostgreSQL prefixes as locations. A relative one is resolved under RECALL_INDEX_ROOT and
    dropped when that is unset: a relative place with no root names nothing, so it admits nothing."""
    index_root = values.get("RECALL_INDEX_ROOT", "").strip()

    def local(path: Path) -> str:
        # A file URI and an absolute path name one folder alike: resolved, symlinks followed.
        resolved = path.resolve().as_posix().rstrip("/")
        named = _fold(path.absolute().as_posix()).rstrip("/")
        if os.path.normcase(resolved) != os.path.normcase(named):
            # Memos stored under the link's own path then state nothing, silently, so say which
            # path is used (CCA CODE-008, owner decision 2026-11-18: warn, do not widen).
            _log.warning(
                "%s prefix %s resolves to %s, which is the path it is matched on: memos stored "
                "under %s state no facts", STATED_FACT_SOURCES_ENV, named, resolved, named,
            )
        return resolved

    resolved: list[str] = []
    for part in parts:
        if "://" in part:
            location = _location(part)
            # A file URI names a local path; any other scheme is an object store key, kept as is.
            resolved.append(location.rstrip("/") if "://" in location else local(Path(location)))
        elif Path(part).is_absolute():
            resolved.append(local(Path(part)))
        elif index_root:
            # Only the root is resolved; the part below it is folded lexically, as `_location`
            # folds a stored source, so a symlink inside the part neither admits its target nor
            # stops admitting the memos stored under the link's own path.
            resolved.append(_fold((Path(index_root).resolve() / part.replace("\\", "/").strip("/")).as_posix()))
    return tuple(dict.fromkeys(prefix for prefix in resolved if prefix))


def stating_rule(
    store: object,
    *,
    roots: Sequence[Path] | None = None,
    env: Mapping[str, str] | None = None,
) -> StatingRule | str:
    """The rule for `store`, or the reason none of its memos states facts.

    A lite store states, by default, from the folders its refresh follows. A PostgreSQL store
    (generation or legacy) states only from the places the operator names: a tenant there can
    hold documents, so nothing states until somebody says which memos may.
    """
    from recall.lite import LiteStore
    from recall.store import PgVectorStore

    if not isinstance(store, (LiteStore, PgVectorStore)):
        return "stated facts are recorded on a lite or PostgreSQL store only"
    values = os.environ if env is None else env
    raw = values.get(STATED_FACT_SOURCES_ENV, "").strip()
    if raw.lower() == "none":
        return f"{STATED_FACT_SOURCES_ENV}=none"
    parts = [part for part in raw.replace(",", " ").split() if part.strip("/\\")]
    if not isinstance(store, LiteStore):
        if not parts:
            return f"{STATED_FACT_SOURCES_ENV} is unset, and a PostgreSQL tenant states nothing by default"
        located = _source_prefixes(parts, values)
        if not located:
            return (
                f"{STATED_FACT_SOURCES_ENV} names no place on PostgreSQL: give URIs, absolute paths, "
                "or paths under RECALL_INDEX_ROOT"
            )
        return StatingRule(prefixes=located, tenant=store.tenant, by_source=True)
    if parts:
        prefixes = tuple(dict.fromkeys(
            part.replace("\\", "/").strip("/") for part in parts if part.replace("\\", "/").strip("/")
        ))
        if prefixes:
            return StatingRule(prefixes=prefixes, tenant=store.tenant)
    if roots is None:
        from recall.lite.refresh_state import read_state

        roots = [Path(str(root)) for root in read_state(store.path).get("roots") or ()]
    if not roots:
        return f"no memo folder is refreshed and {STATED_FACT_SOURCES_ENV} is unset"
    return StatingRule(roots=tuple(Path(root).resolve() for root in roots), tenant=store.tenant)
