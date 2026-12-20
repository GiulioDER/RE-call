"""A folder of one-fact memos and its authorship ledger: the file half of the assistant surface.

`recall_mcp.assistant` serves this over MCP. The file writes live here, outside `recall_mcp`, which
makes no file write call of its own (`tests/test_mcp_rewrite_plan.py`); the server reaches the
folder only through these methods, and only the folder RECALL_ASSISTANT_MEMOS names.

What it writes, and nothing else:

- one memo file per `write`, created exclusively (never over an existing file), with frontmatter
  `valid_from`, `valid_until`, `supersedes`, `scope` and `recall_graph` written by this module, never
  taken from the caller's text;
- the authorship ledger `.recall-authors.json` in the folder, replaced atomically; no index reads it;
- the deletion of one memo file of the folder by `delete`, after its rows are forgotten;
- the request journal's erasure for a memo removed any other way (`forget_memo_requests`): the
  generic forget, or a deletion by hand that the indexer prunes.

Memo ids are `<kind>-<number>`, the number at least four digits and never reused: the ledger keeps
every id ever written, forgotten ones included, and a new id is one past the largest in the ledger
or the folder.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path, PurePath, PurePosixPath
from typing import TYPE_CHECKING, Any

from recall.confinement import within
from recall.frontmatter import validity_bounds
from recall.records_files import _is_junction
from recall.rule_scope import normalize_rule_scope
from recall.lite.memo_requests import (
    MEMO_ID, cancel_requests, load_ledger, restore_requests, sweep_staged, write_memo,
)

if TYPE_CHECKING:
    from recall.embeddings import Embedder
    from recall.lite import LiteStore
    from recall.lite.refresh import RefreshReport

__all__ = ["ASSISTANT_AUTHOR", "LEDGER_NAME", "MEMO_ID", "MemoFolder", "forget_memo_requests", "is_assistant_memo"]

#: The author the assistant surface writes as; only its own memos may be superseded through it.
ASSISTANT_AUTHOR = "assistant"

LEDGER_NAME = ".recall-authors.json"


def is_assistant_memo(source: str) -> bool:
    """Whether `source` is an absolute `<memo id>.md` whose folder holds an authorship ledger."""
    path = Path(source)
    if not path.is_absolute() or path.suffix != ".md" or not MEMO_ID.fullmatch(path.stem):
        return False
    ledger = path.parent / LEDGER_NAME
    return ledger.is_file() and not ledger.is_symlink()


def _journal_ledgers(root: Path) -> list[Path]:
    """Assistant ledgers under the owned root, without following directory or file links."""
    found: list[Path] = []
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as listing:
            for entry in listing:
                if entry.is_symlink():
                    if entry.name == LEDGER_NAME:
                        load_ledger(Path(entry.path))
                    continue
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    if not _is_junction(entry):
                        pending.append(path)
                elif entry.name == LEDGER_NAME and entry.is_file(follow_symlinks=False):
                    found.append(path)
    return sorted(found)


def restore_memo_requests(previous: Mapping[Path, dict[str, Any]]) -> None:
    """Restore every journal in a cancellation batch, including after a later save failed."""
    failure: Exception | None = None
    for ledger_path, entries in reversed(list(previous.items())):
        try:
            restore_requests(ledger_path, entries)
        except Exception as exc:  # BROAD-CATCH: cleanup-only  # attempt every changed ledger before raising
            if failure is None:
                failure = exc
    if failure is not None:
        raise failure


def cancel_memo_requests(
    source: str | Path, *, index_roots: Sequence[str | Path] | str | Path | None = None,
) -> dict[Path, dict[str, Any]]:
    """Cancel a memo's requests and same-root correction identities, preserving rollback data.

    The caller owns the roots and holds its store's write lane. Without explicit roots only
    the source's own ledger is touched, preserving the sources-only cleanup contract.
    """
    path = Path(source)
    configured = [index_roots] if isinstance(index_roots, (str, Path)) else index_roots or ()
    roots = list(dict.fromkeys(Path(root).resolve() for root in configured))
    for root in roots:
        located = within(root, path)
        if located is None:
            raise ValueError("memo source is outside its index root")
        path = located
    if roots and path.suffix == ".md" and MEMO_ID.fullmatch(path.stem):
        # Validate the owned journal before classification can hide a linked or malformed one.
        load_ledger(path.parent / LEDGER_NAME)
    if not is_assistant_memo(str(path)):
        return {}
    ledgers: dict[Path, list[Path]] = {}
    for root in roots:
        for ledger_path in _journal_ledgers(root):
            ledgers.setdefault(ledger_path, []).append(root)
    if not roots:
        ledgers[path.parent / LEDGER_NAME] = []
    previous: dict[Path, dict[str, Any]] = {}
    try:
        for ledger_path, boundaries in sorted(ledgers.items()):
            entries = cancel_requests(
                ledger_path, path.stem, target=path if roots else None, index_roots=boundaries,
            )
            if entries:
                previous[ledger_path] = entries
    except BaseException:
        restore_memo_requests(previous)
        raise
    return previous


def forget_memo_requests(
    sources: Iterable[str], *, index_roots: Mapping[str, Sequence[str | Path] | str | Path] | None = None,
) -> int:
    """Erase journal hashes for store-owned sources and their same-root corrections.

    Roots are keyed by exact erased source and supplied by the caller's store metadata.
    A missing root retains local cancellation. Every successful save is rolled back if a
    later source cannot be cancelled. Returns the number of changed journal entries.
    """
    previous: dict[Path, dict[str, Any]] = {}
    try:
        for source in dict.fromkeys(sources):
            changed = cancel_memo_requests(
                source, index_roots=None if index_roots is None else index_roots.get(source),
            )
            for ledger_path, entries in changed.items():
                original = previous.setdefault(ledger_path, {})
                for key, entry in entries.items():
                    original.setdefault(key, entry)
    except BaseException:
        restore_memo_requests(previous)
        raise
    return sum(len(entries) for entries in previous.values())


def _opens_a_fence(text: str) -> bool:
    """Whether the memo body written for `text` would open with a frontmatter fence.

    It is the opening test of `recall.frontmatter.frontmatter_span` (any number of leading BOMs
    removed, then whitespace, and the line must be exactly `---`), run on the first line exactly as
    `write` puts it in the file. A lighter check such as `text.lstrip().startswith("---")` misses a
    BOM before the fence, which the parser forgives and `str.strip` keeps.
    """
    first = text.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n", 1)[0]
    return first.lstrip("\ufeff").strip() == "---"


def _claim_for_storage(claim: object) -> object:
    """Snapshot a claim only if writing JSON preserves its value."""
    try:
        encoded = json.dumps(claim, ensure_ascii=False, allow_nan=False).encode("utf-8")
        decoded = json.loads(encoded)
        unchanged = decoded == claim
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("claim must be representable as UTF-8 JSON") from exc
    if not unchanged:
        raise ValueError("claim must retain its value when encoded as JSON")
    return decoded


def _prepare_memo_claim(claim: object, *, may_replay: bool) -> tuple[object, str | None]:
    from recall.lessons import _DimensionConflictError, parse_claim

    try:
        parse_claim(claim)
    except _DimensionConflictError as exc:
        if may_replay:
            return claim, f"claim is not a valid claim: {exc}"
        raise
    try:
        return _claim_for_storage(claim), None
    except ValueError as exc:
        if not may_replay:
            raise
        return claim, f"claim is not a valid claim: {exc}"


def _encode_memo_graph(graph: dict[str, Any], *, legacy_replay: bool) -> str | None:
    """Preserve the old graph spelling when checking a previously published claim."""
    if not legacy_replay:
        return json.dumps(graph, ensure_ascii=False)
    try:
        encoded = json.dumps(graph, ensure_ascii=False)
        encoded.encode("utf-8")
        return encoded
    except (TypeError, ValueError, RecursionError):
        return None


class MemoFolder:
    """One folder of one-fact memos and the ledger of who wrote each."""

    def __init__(self, folder: str | Path, *, index_root: str | Path | None = None) -> None:
        self.folder = Path(folder).resolve()
        self.index_root = Path(index_root).resolve() if index_root is not None else self.folder
        self.ledger_path = self.folder / LEDGER_NAME

    # -- authorship -------------------------------------------------------------------------------
    def authors(self) -> dict[str, str]:
        """Memo id -> who wrote it, for every memo this surface ever wrote (forgotten ones too)."""
        # The journal's own reader, so a malformed ledger fails here exactly as it fails a write.
        return {str(k): str(v) for k, v in load_ledger(self.ledger_path)["authors"].items()}

    # -- writes -----------------------------------------------------------------------------------
    def write(
        self,
        text: str,
        kind: str = "note",
        valid_from: str | None = None,
        valid_until: str | None = None,
        supersedes: str | None = None,
        fact: object = None,
        *,
        claim: object = None,
        scope: str | None = None,
        author: str = ASSISTANT_AUTHOR,
        request_id: str | None = None,
        expected_revision: str | None = None,
        include_receipt: bool = False,
        has_successor: Callable[[str, str | None], bool] | None = None,
        settled_by: str | None = None,
        settle_note: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write a memo without indexing it. Return the memo id, requested receipt, or refusal.

        Validate the text, dates, fact, claim, scope and supersession target before the write.
        A retry can recover a receipt for verified bytes already on disk even when the date or
        claim would block new publication. Hold the store's write lane across the write and refresh.
        """
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            # An empty memo indexes to no chunks, so its receipt would read `failed` on every retry.
            return {"refused": "text must not be empty"}
        if _opens_a_fence(text):
            # A memo written without frontmatter of its own would otherwise begin with the
            # caller's block, read as frontmatter: a `supersedes` the author check never saw, or a
            # `recall_graph` fact that was never validated.
            return {"refused": "text may not begin with a frontmatter delimiter (---)"}
        kind = re.sub(r"[^a-z]", "", kind.lower()) or "note"
        validity_error = None
        try:
            # The reader's own rule, so the refresh never meets a memo it refuses: an empty window
            # (`valid_from` after `valid_until`) fails the indexer like a malformed date.
            validity_bounds({"valid_from": valid_from, "valid_until": valid_until})
        except ValueError as exc:
            if request_id is None:
                return {"refused": str(exc)}
            validity_error = str(exc)
        graph: dict[str, Any] | None = None
        if fact is not None:
            from recall.types import AtomicFact

            if not isinstance(fact, dict):
                return {"refused": "fact must be an object with subject, predicate and object"}
            try:
                graph = {"facts": [AtomicFact.from_payload(fact).to_payload()]}
            except (TypeError, ValueError, KeyError) as exc:
                return {"refused": f"fact is not a valid structured fact: {exc}"}
        claim_error = None
        if claim is not None:
            try:
                claim, claim_error = _prepare_memo_claim(claim, may_replay=request_id is not None)
            except ValueError as exc:
                return {"refused": f"claim is not a valid claim: {exc}"}
            graph = {**(graph or {}), "claim": claim}
        scope, scope_error = normalize_rule_scope(scope or "")
        if scope_error is not None:
            return {"refused": f"scope is not a valid scope: {scope_error}"}
        target = None
        if supersedes is not None:
            located = self.assistant_target(supersedes)
            if isinstance(located, str):
                return {"refused": located}
            folder, memo_id = located
            if folder == self.folder:
                supersedes = memo_id  # this folder's memo, journalled by its id as a forget here names it
            path = folder / f"{memo_id}.md"
            # Its path under the index root: a bare name matches every folder's memo of that id.
            target = (path, path.relative_to(self.index_root).as_posix())
        front = []
        if valid_from:
            front.append(f"valid_from: {valid_from}")
        if valid_until:
            front.append(f"valid_until: {valid_until}")
        if target:
            front.append(f"supersedes: {target[1]}")
        if scope:
            front.append("scope: " + json.dumps(scope, ensure_ascii=False))
        if graph:
            encoded_graph = _encode_memo_graph(graph, legacy_replay=claim_error is not None)
            if encoded_graph is None:
                return {"refused": claim_error}
            front.append("recall_graph: " + encoded_graph)
        body = ("---\n" + "\n".join(front) + "\n---\n" if front else "") + text.strip() + "\n"
        return write_memo(
            self.folder, self.ledger_path, body, kind=kind, author=author, supersedes=supersedes,
            request_id=request_id, expected_revision=expected_revision, include_receipt=include_receipt,
            has_successor=has_successor, target=target,
            successor_folders=tuple(ledger.parent for ledger in _journal_ledgers(self.index_root))
            if target is not None else (),
            settled_by=settled_by, settle_note=settle_note, validity_error=validity_error or claim_error,
        )

    def target_of(self, ref: str) -> tuple[Path, str] | None:
        """The folder and memo id a `supersedes` reference names, or None.

        A memo id names a memo of this folder. A qualified id, the path under the index root that
        `recall_search` names another folder's memo by (`agent-b/note-0001`), names a memo of
        that folder, resolved, which must lie under the index root. Whether it is an assistant's
        memo is that folder's ledger's to say (`write`): a folder without one has no authors.
        """
        parent, _, memo_id = ref.rpartition("/")
        if not MEMO_ID.fullmatch(memo_id):
            return None
        if not parent:
            return self.folder, memo_id
        folder = within(self.index_root, self.index_root / parent)
        return None if folder is None else (folder, memo_id)

    def assistant_target(self, ref: str, *, ledger: Mapping[str, Any] | None = None) -> tuple[Path, str] | str:
        """The folder and memo id of the assistant's memo `ref` names (`target_of`), or why `write`
        refuses `ref` as a `supersedes`: the one rule, shared by a writer's `supersedes` and a
        settled one. `ledger` is this folder's, when the caller has already read it in the same
        write lane."""
        located = self.target_of(ref)
        if located is None:
            return f"no memo {ref!r}"
        if ledger is None or located[0] != self.folder:
            ledger = load_ledger(located[0] / LEDGER_NAME)
        authors = ledger["authors"]
        if located[1] not in authors:
            return f"no memo {ref!r}"
        if authors[located[1]] != ASSISTANT_AUTHOR:
            return f"{ref} was not written by the assistant; it cannot be superseded"
        return located

    def ref_of_source(self, source: str) -> str | None:
        """The `supersedes` reference naming exactly the memo file stored as `source` (its path under
        the index root), or None when no reference does.

        A bare memo id names this folder's memo, so a memo at the index root has no reference from a
        folder below it, and a file of another suffix is not the memo of its stem: in both cases
        `target_of` would name a different file, and a settled edge would retire it.
        """
        path = PurePosixPath(PurePath(source).as_posix())
        if path.suffix != ".md" or not MEMO_ID.fullmatch(path.stem):
            return None
        parent = path.parent.as_posix()
        ref = path.stem if parent == "." else f"{parent}/{path.stem}"
        located = self.target_of(ref)
        if located is None:
            return None
        named = (located[0] / f"{located[1]}.md").relative_to(self.index_root).as_posix()
        return ref if named == path.as_posix() else None

    def refresh(self, store: LiteStore, embedder: Embedder, **kwargs: Any) -> RefreshReport:
        """Index the folder now, through the lite refresh the server itself runs, keyed to the index root.

        Raises when the refresh does not end REFRESHED or UNCHANGED: a memo that was written and
        silently left unindexed would read, to the model, as a fact it never stored.
        """
        from recall.lite.refresh import Outcome, refresh

        report = refresh(
            store, [self.folder], embedder, force=True, key_root=self.index_root,
            indexed_via="recall_remember", **kwargs,
        )
        if report.outcome not in (Outcome.REFRESHED, Outcome.UNCHANGED):
            raise RuntimeError(f"memo refresh {report.outcome.value}: {report.reason}")
        return report

    def path_of(self, memo_id: str) -> Path | None:
        """The file of a memo id of this folder, or None for a string that is not a memo id."""
        return self.folder / f"{memo_id}.md" if MEMO_ID.fullmatch(memo_id) else None

    def delete(self, memo_id: str) -> None:
        """Delete one memo file of this folder. Forget its rows first (`recall_mcp.assistant`)."""
        path = self.path_of(memo_id)
        if path is None:
            raise ValueError(f"{memo_id!r} is not a memo id")
        self.unlink_cancelled(path, self.cancel_requests(memo_id))

    def cancel_requests(self, memo_id: str) -> dict[Path, dict[str, Any]]:
        """Cancel this memo and its same-root correction identities before erasing its rows."""
        path = self.path_of(memo_id)
        if path is None:
            raise ValueError(f"{memo_id!r} is not a memo id")
        return cancel_memo_requests(path, index_roots=[self.index_root])

    def restore_requests(self, previous: Mapping[Path, dict[str, Any]]) -> None:
        """Restore a cancelled batch when the memo or its rows could not be erased."""
        restore_memo_requests(previous)

    def unlink_cancelled(self, path: Path, previous: Mapping[Path, dict[str, Any]]) -> None:
        """Unlink a memo file whose requests `cancel_requests` already cancelled (`previous`), and
        any staging file a crash left beside it."""
        try:
            path.unlink()
        except OSError:
            # The file is still there (a Windows editor holding it, say): the request it came from
            # must stay finishable rather than read as forgotten.
            if path.exists():
                self.restore_requests(previous)
            raise
        sweep_staged(self.folder)
