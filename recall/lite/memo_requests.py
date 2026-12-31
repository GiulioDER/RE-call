"""Recoverable, explicitly authored memo writes. Call while holding the store's write lane.

The existing authorship file also journals request identities, hashes and reserved memo ids.
It never journals memo text. A retry can finish a prepared write, but cannot resurrect a
written memo that was subsequently removed or any explicitly forgotten request memo.

The hashes are unsalted SHA-256 over the memo bytes, so while a memo exists they say nothing its
file does not; once it is forgotten, a guessable template and a short value (a four-digit code)
would make them an enumeration oracle. `cancel_requests` therefore drops every hash derived from a
forgotten memo's bytes: its own requests' identities and content hashes, and the identity of each
correction that named it as its target, whose revision precondition hashed it.

A reservation is not authorship: `authors` names only memos whose file this module created, so a
file somebody else put in the folder under a reserved name is never claimed, unless its bytes are
exactly the memo the request would write, which cannot be told apart from that request's own
interrupted publication. The journal keeps every prepared entry, and a completed or cancelled
entry for at least `REQUEST_RETENTION_SECONDS` while it is among the newest
`REQUEST_RETENTION_COUNT`; once a later write prunes it, its request id is a new request.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from recall.atomic_write import _flush_directory, atomic_write_bytes
from recall.confinement import within
from recall.document import parse_document
from recall.records_files import _is_junction
from recall.frontmatter import supersedes_key, supersedes_targets
from recall.supersession import reference_path_key

MEMO_ID = re.compile(r"^[a-z]+-\d{4,}$")
_REVISION = re.compile(r"[0-9a-f]{64}")

# Request journal states: reserved, published and recorded, explicitly forgotten.
_PREPARED, _WRITTEN, _CANCELLED = "prepared", "written", "cancelled"
_DONE = frozenset({_WRITTEN, _CANCELLED})
_STATES = _DONE | {_PREPARED}
_ABSENT = object()  # no authors row, as distinct from a row holding JSON null

#: Completed and cancelled request entries older than this are pruned at the next write.
REQUEST_RETENTION_SECONDS = 30 * 24 * 3600
#: At most this many completed and cancelled entries are kept, the newest first.
REQUEST_RETENTION_COUNT = 1000

# What os.link raises where the filesystem has no hard links (FAT32 and exFAT, many SMB shares,
# some FUSE mounts): EPERM on Linux, EINVAL or ENOTSUP elsewhere, and on Windows the winerrors
# ERROR_INVALID_FUNCTION and ERROR_NOT_SUPPORTED.
_LINK_UNSUPPORTED_ERRNOS = frozenset(
    code for code in (errno.EPERM, errno.EINVAL, errno.ENOSYS, getattr(errno, "ENOTSUP", None),
                      getattr(errno, "EOPNOTSUPP", None)) if code is not None
)
_ERROR_INVALID_FUNCTION = 1
_ERROR_NOT_SUPPORTED = 50
_LINK_UNSUPPORTED_WINERRORS = frozenset({_ERROR_INVALID_FUNCTION, _ERROR_NOT_SUPPORTED})

#: Folders where `os.link` was found unsupported; later writes there skip the staging.
_NO_LINK_FOLDERS: set[str] = set()


def _memo_id(kind: str, number: int) -> str:
    return f"{kind}-{number:04d}"


def _memo_number(memo_id: str) -> int:
    return int(memo_id.rsplit("-", 1)[1])


def revision(path: Path) -> str:
    """Match Markdown content_hash: strip the UTF-8 BOM/NULs and normalize newlines."""
    return _indexed_revision(path.read_bytes())


def _indexed_revision(data: bytes) -> str:
    text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#: The newest ledger layout this module reads: 2 carries the request journal (`requests`). A
#: release older than the journal ignores the version and rewrites the ledger without it, so the
#: version cannot protect against those; it stops a newer layout being read as this one.
LEDGER_VERSION = 2
#: The longest `request_id`, in code points.
REQUEST_ID_MAX_LEN = 128


def load_ledger(path: Path) -> dict[str, Any]:
    _refuse_link(path)
    if not path.exists():
        return {"version": 1, "authors": {}}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("authors"), dict):
        raise ValueError("invalid memo authorship ledger")
    version = value.get("version", 1)
    if not isinstance(version, int) or isinstance(version, bool) or version > LEDGER_VERSION:
        raise ValueError(f"memo ledger version {version!r} is newer than this release reads")
    if not isinstance(value.get("requests", {}), dict):
        raise ValueError("invalid memo request journal")
    return value


def _refuse_link(path: Path) -> None:
    """Refuse a ledger that is a symbolic link: it would be read from, and rewritten at, its target."""
    if path.is_symlink():
        raise ValueError("the memo authorship ledger is a symbolic link; refusing to follow it")


def _save(path: Path, ledger: dict[str, Any], *, require_directory_sync: bool = False) -> None:
    _refuse_link(path)
    if "requests" in ledger:
        ledger["version"] = LEDGER_VERSION
    atomic_write_bytes(
        path, (json.dumps(ledger, sort_keys=True, indent=1) + "\n").encode(),
        require_directory_sync=require_directory_sync,
    )


def _prune(requests: dict[str, Any], now: float) -> None:
    """Drop completed and cancelled entries past the retention age or count. Prepared ones stay."""
    done = []
    for key, entry in list(requests.items()):
        if not isinstance(entry, dict) or entry.get("state") not in _DONE:
            continue
        at = entry.get("at")
        if not isinstance(at, (int, float)):
            entry["at"] = at = now  # an entry from before timestamps: its retention starts now
        if now - at > REQUEST_RETENTION_SECONDS:
            del requests[key]
        else:
            done.append((at, key))
    done.sort(reverse=True)
    for _, key in done[REQUEST_RETENTION_COUNT:]:
        del requests[key]


def _journal_target(reference: object, folder: Path, root: Path) -> Path | None:
    """Resolve the stored target without reading its bytes or changing its request fingerprint."""
    if not isinstance(reference, str):
        return None
    parent, _, memo_id = reference.replace("\\", "/").removesuffix(".md").rpartition("/")
    if not MEMO_ID.fullmatch(memo_id):
        return None
    base = root / parent if parent else folder
    return within(root, base / f"{memo_id}.md")


def cancel_requests(
    ledger_path: Path, memo_id: str, *, target: Path | None = None, index_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Persist explicit deletion intent before unlinking, including prepared publications, and
    drop every hash the journal derived from the memo's bytes.

    The memo's own requests become `cancelled` and `erased`, keeping only the memo id, the state
    and the time; a retry of one gets `memo_missing` whatever its text, since an answer that
    depended on the text would be the same oracle. A correction that named the memo as its target
    loses its identity, which hashed the memo's revision, and is marked `target_forgotten`: its
    retry is compared on the content hash alone, so a lost reply is still replayed, and a write it
    never finished is refused as `target_missing`, as before.

    Returns the changed entries as they were, for `restore_requests` when the unlink fails.
    """
    ledger = load_ledger(ledger_path)
    previous: dict[str, Any] = {}
    own = target is None or ledger_path.parent == target.parent
    now = time.time()
    for key, entry in ledger.get("requests", {}).items():
        if not isinstance(entry, dict):
            continue
        if own and entry.get("memo_id") == memo_id and not entry.get("erased"):
            previous[key] = dict(entry)
            for field in ("identity", "content", "supersedes"):
                entry.pop(field, None)
            entry.update(state=_CANCELLED, at=now, erased=True)
        elif "identity" in entry:
            matches = (
                any(_journal_target(entry.get("supersedes"), ledger_path.parent, root) == target
                    for root in index_roots)
                if target is not None
                else entry.get("supersedes") == memo_id
            )
            if matches:
                previous[key] = dict(entry)
                del entry["identity"]
                entry["target_forgotten"] = True
    if previous:
        _save(ledger_path, ledger)
    return previous


def restore_requests(ledger_path: Path, previous: dict[str, Any]) -> None:
    """Undo `cancel_requests` for a memo whose file is still there, so a retry can finish it."""
    if not previous:
        return
    ledger = load_ledger(ledger_path)
    requests = ledger.get("requests", {})
    for key, entry in previous.items():
        current = requests.get(key)
        if isinstance(current, dict) and current.get("memo_id") == entry.get("memo_id"):
            requests[key] = entry
    _save(ledger_path, ledger)


def _conflict(code: str, reason: str) -> dict[str, Any]:
    return {"refused": reason, "conflict": code}


def _names_target(reference: str, name: str, memo_id: str) -> bool:
    """Whether a `supersedes` reference names the memo stored as `name` under the index root.

    A reference with a folder is compared by path, as the store matches it; a bare one by stem,
    which over-reports for a memo of another folder, so a correction is refused rather than raced.
    """
    path = reference_path_key(reference)
    return path == reference_path_key(name) if "/" in path else supersedes_key(reference) == memo_id


def _target_conflict(
    folder: Path, target: str | None, expected: str | None,
    has_successor: Callable[[str, str | None], bool] | None = None, own: str | None = None,
    located: tuple[Path, str] | None = None, successor_folders: Sequence[Path] = (),
) -> dict[str, Any] | None:
    """The refusal a correction of `target` meets, or None. `located` is the target's file and its
    name under the index root, as the caller resolved `target` (a memo of `folder`, or of another
    assistant folder under the same root). `has_successor(target, own)` asks the store whether an
    indexed document other than memo `own` (the retried request's own memo) already supersedes the
    target, as the store resolves references; the folder scan below (the writer's folder and the
    target's) also sees successors written but not indexed yet."""
    if target is None:
        return _conflict("revision_without_target", "expected_revision requires supersedes") if expected else None
    if located is None:
        return _conflict("target_missing", "the replacement target is not an existing memo")
    path, name = located
    if path.is_symlink() or not path.is_file():
        return _conflict("target_missing", "the replacement target is not an existing memo")
    if "/" not in reference_path_key(name) and folder != path.parent:
        from recall.index_discovery import candidate_files
        from recall.supersession import resolve_reference

        files = [item.relative_to(path.parent).as_posix() for item in candidate_files(path.parent)]
        claimant = (folder / f"{own}.md").relative_to(path.parent).as_posix() if own else ""
        status, _ = resolve_reference(name, files, claimant)
        if status == "ambiguous":
            return _conflict("ambiguous_target", "the replacement target cannot be represented unambiguously")
    if expected is not None:
        try:
            current = revision(path)
        except (OSError, UnicodeDecodeError):
            # Not UTF-8 any more (re-saved in another encoding) or not readable: the indexer
            # cannot have served a revision of these bytes, so the target changed since it was read.
            current = None
        if current != expected:
            return _conflict("revision_mismatch", "the replacement target changed since it was read")
    for other in (p for scanned in dict.fromkeys((folder, path.parent, *successor_folders)) for p in scanned.glob("*.md")):
        if other.is_symlink():
            continue
        try:
            raw = other.read_bytes()
        except OSError:
            continue  # a file nobody can read declares nothing this write could honour
        if b"supersedes" not in raw:
            continue  # parse only the files that can declare a successor
        meta = parse_document(raw.decode("utf-8", errors="replace")).meta
        if any(_names_target(ref, name, path.stem) for ref in supersedes_targets(meta.get("supersedes"))):
            return _conflict("stale_target", "the replacement target already has a successor")
    if has_successor is not None and has_successor(target, own):
        return _conflict("stale_target", "the replacement target already has a successor")
    return None


def sweep_staged(folder: Path) -> bool:
    """Remove staging files a crash inside `_create` left behind (they hold a whole memo, or a
    second link to a published one). Return whether cleanup completed. Call under the write lane,
    where no `_create` is running."""
    try:
        entries = list(folder.iterdir())
    except FileNotFoundError:
        return True
    except OSError:
        return False
    complete = True
    for staged in entries:
        if staged.match(".recall-memo-*.tmp") or staged.match("..recall-memo-*.tmp.*.tmp"):
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                complete = False
    return complete


def _link_unsupported(exc: OSError) -> bool:
    if isinstance(exc, FileExistsError):
        return False
    return exc.errno in _LINK_UNSUPPORTED_ERRNOS or getattr(exc, "winerror", None) in _LINK_UNSUPPORTED_WINERRORS


def _discard(path: Path) -> None:
    """Remove a file this call created; a failure here must not hide the error being raised."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _create_exclusive(path: Path, body: bytes) -> None:
    """Exclusive create for a filesystem without hard links: never over an existing file."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
    try:
        fh = os.fdopen(fd, "wb")
    except BaseException:
        # fdopen owns the descriptor only once it returns, and an open handle makes the unlink
        # fail on Windows (as in recall.atomic_write). io.open may already have closed it, so a
        # failing close must not hide the error being raised.
        try:
            os.close(fd)
        except OSError:
            pass
        _discard(path)
        raise
    try:
        with fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        _discard(path)  # this call created it; a partial memo must not take the id
        raise


def _create(path: Path, body: bytes) -> None:
    """Publish complete bytes exclusively. A human-created destination is never replaced.

    A hard link publishes the staged bytes atomically; where the filesystem has none, an
    exclusive create writes and fsyncs them in place, as the write path did before links. Once a
    folder has refused a link, later writes there go straight to the exclusive create.
    """
    folder = str(path.parent)
    if folder in _NO_LINK_FOLDERS:
        _create_exclusive(path, body)
        _flush_directory(path.parent)
        return
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".recall-memo-", suffix=".tmp")
    staged = Path(name)
    try:
        # Written and fsynced through the descriptor mkstemp returned: one staging file, and the
        # one directory flush below, before the link publishes it.
        try:
            handle = os.fdopen(fd, "wb")
        except BaseException:
            # fdopen owns the descriptor only once it returns, and an open handle makes the
            # unlink below fail on Windows (as in `_create_exclusive`). io.open may already have
            # closed it, so a failing close must not hide the error being raised.
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        with handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(staged, path)
        except OSError as exc:
            if not _link_unsupported(exc):
                raise
            _NO_LINK_FOLDERS.add(folder)
            _create_exclusive(path, body)
        _flush_directory(path.parent)
    finally:
        # The memo may already be published; a staging file held open elsewhere (Windows) is left
        # for `sweep_staged` rather than turning that success into an error.
        _discard(staged)


def _read_regular(path: Path) -> bytes | None:
    """The bytes of a regular file at `path`, or None for no file, a symlink or a directory.

    A regular file that cannot be read now raises: it may be the request's own memo, held by
    another program, and a later retry can still adopt it.
    """
    if path.is_symlink() or not path.is_file():
        return None
    return path.read_bytes()


def _next_number(folder: Path, ledger: dict[str, Any]) -> int:
    """One past the largest id in the folder, the authorship ledger or a request reservation."""
    reserved = [e.get("memo_id") for e in ledger.get("requests", {}).values() if isinstance(e, dict)]
    names = [*ledger["authors"], *(p.stem for p in folder.glob("*.md")), *reserved]
    numbers = [_memo_number(n) for n in names if isinstance(n, str) and MEMO_ID.fullmatch(n)]
    return max(numbers, default=0) + 1


def _publish(
    folder: Path, ledger_path: Path, ledger: dict[str, Any], data: bytes, *, kind: str, number: int,
    entry: dict[str, Any] | None,
) -> str:
    """Create the memo under the first free id from `number`, journalling the reservation first.

    A name taken between the folder scan and the create moves to the next id (and moves the
    reservation with it), as the write path always did; the taken file is never claimed.
    """
    while True:
        memo_id = _memo_id(kind, number)
        if entry is not None:
            entry["memo_id"] = memo_id
            _save(ledger_path, ledger, require_directory_sync=os.name == "posix")
        try:
            _create(folder / f"{memo_id}.md", data)
            return memo_id
        except FileExistsError:
            number += 1


def _request_keys(
    folder: Path, body: str, entry: Any, target: tuple[Path, str] | None, *, kind: str, author: str,
    supersedes: str | None, expected_revision: str | None,
) -> tuple[bytes, str, str, str]:
    """The memo's bytes, digest, identity and content keys, for `body` or the form `entry` journalled."""
    bodies = [body]
    if entry is not None and target is not None and target[0].parent == folder:
        # v0.15.0 journalled a local correction with a bare frontmatter target.
        bodies.append(body.replace(f"supersedes: {target[1]}\n",
                                   f"supersedes: {target[0].name}\n", 1))
    for candidate in bodies:
        data = candidate.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        identity = hashlib.sha256(json.dumps(
            [digest, kind, author, supersedes, expected_revision], separators=(",", ":"),
        ).encode()).hexdigest()
        content = hashlib.sha256(json.dumps(
            [digest, kind, author, supersedes], separators=(",", ":"),
        ).encode()).hexdigest()
        if entry is None or (isinstance(entry, dict) and (
            entry.get("content") == content if entry.get("target_forgotten") else entry.get("identity") == identity
        )):
            break
    return data, digest, identity, content


def _republish(
    folder: Path, ledger_path: Path, ledger: dict[str, Any], data: bytes, entry: dict[str, Any], memo_id: str,
    path: Path, current: bytes | None, state: str, *, kind: str, author: str, supersedes: str | None,
    expected_revision: str | None, has_successor: Callable[[str, str | None], bool] | None,
    target: tuple[Path, str] | None, successor_folders: Sequence[Path], validity_error: str | None,
) -> dict[str, Any] | str:
    """Publish a reservation that never confirmed its file: the new memo id, or the refusal."""
    if validity_error is not None:
        return {"refused": validity_error}
    # Never confirmed: the file under the reserved name, if any, is not provably ours, so
    # it is left alone and the reservation moves to the next free id.
    conflict = _target_conflict(
        folder, supersedes, expected_revision, has_successor,
        # Rows under the reserved name are the request's own memo only while no file
        # holds that name; a file there is somebody else's, and so is any claim it makes.
        own=memo_id if current is None and not path.is_symlink() else None, located=target,
        successor_folders=successor_folders,
    )
    if conflict:
        return conflict
    folder.mkdir(parents=True, exist_ok=True)
    if current is not None and len(current) < len(data) and data.startswith(current):
        # The start of this very memo: an exclusive create cut short (the fallback where
        # links are missing). Publishing again would leave a second, partial copy.
        return _conflict("memo_changed", "the request's memo was left incomplete; retry cannot overwrite it")
    authors = ledger["authors"]
    free = not path.exists() and not path.is_symlink()
    if not free and state == _PREPARED and authors.get(memo_id) == author:
        # A ledger from before this module wrote `authors` only after the create recorded
        # the reservation as authored; the file there is not ours, so that row goes too.
        del authors[memo_id]
    number = _memo_number(memo_id) if free else _next_number(folder, ledger)
    return _publish(folder, ledger_path, ledger, data, kind=kind, number=number, entry=entry)


def write_memo(
    folder: Path, ledger_path: Path, body: str, *, kind: str, author: str,
    supersedes: str | None, request_id: str | None, expected_revision: str | None,
    include_receipt: bool, has_successor: Callable[[str, str | None], bool] | None = None,
    target: tuple[Path, str] | None = None, successor_folders: Sequence[Path] = (),
    settled_by: str | None = None, settle_note: Mapping[str, Any] | None = None,
    validity_error: str | None = None,
) -> dict[str, Any]:
    """Write `body` as a memo. Call while holding the store's write lane.

    `target` locates `supersedes` (`_target_conflict`); a correction without it is `target_missing`.
    `settled_by` names the rule whose pair `supersedes` is, recorded in the ledger's `settled` map
    beside the memo's author, so every edge settled at write time can be listed later.
    `settle_note` is the answer's `settle` note of a settling write, journalled with its request, so a
    retry answers what the first call did rather than inferring it from `supersedes`.
    `validity_error` blocks publication while allowing recovery of a previously published memo.

    Replies `{memo_id}` (legacy calls), `{memo_id, receipt}` when a receipt is asked for or a
    `request_id` or `expected_revision` is given, `{refused}` for a malformed `request_id` or
    `expected_revision`, and `{refused, conflict}` for a precondition: `request_mismatch`,
    `revision_without_target`, `target_missing`, `revision_mismatch`, `stale_target`,
    `memo_missing` or `memo_changed` (docs/MEMO_CORRECTIONS.md).
    """
    if request_id is not None and (not isinstance(request_id, str) or not request_id.strip()
                                   or len(request_id) > REQUEST_ID_MAX_LEN):
        return {"refused": f"request_id must be a nonempty string of at most {REQUEST_ID_MAX_LEN} characters"}
    if expected_revision is not None and not _REVISION.fullmatch(expected_revision):
        return {"refused": "expected_revision must be a lowercase SHA-256 digest"}
    ledger = load_ledger(ledger_path)
    if validity_error is None:
        sweep_staged(folder)
    authors = ledger["authors"]
    requests = ledger.setdefault("requests", {})
    entry = requests.get(request_id) if request_id is not None else None
    if validity_error is not None and entry is None:
        return {"refused": validity_error}
    data, digest, identity, content = _request_keys(
        folder, body, entry, target, kind=kind, author=author, supersedes=supersedes,
        expected_revision=expected_revision,
    )
    replayed = entry is not None
    changed = True
    if entry is not None:
        if isinstance(entry, dict) and entry.get("erased"):
            # Forgotten: nothing of the memo is left to compare a retry with, and every retry
            # gets this answer, whatever its text.
            return _conflict("memo_missing", "the request's memo was explicitly forgotten; retry cannot recreate it")
        if not isinstance(entry, dict) or (
            entry.get("content") != content if entry.get("target_forgotten") else entry.get("identity") != identity
        ):
            return _conflict("request_mismatch", "request_id was already used for different content or preconditions")
        memo_id = entry.get("memo_id")
        state = entry.get("state")
        # A completed write is authored; a reservation that never completed (prepared, or
        # cancelled before completing) may be unauthored, or authored by this author.
        owner = authors.get(memo_id, _ABSENT) if isinstance(memo_id, str) else _ABSENT
        owner_ok = owner == author if state == _WRITTEN else owner is _ABSENT or owner == author
        if not isinstance(memo_id, str) or not MEMO_ID.fullmatch(memo_id) or state not in _STATES or not owner_ok:
            raise ValueError("invalid memo request reservation")
        if state == _CANCELLED:
            return _conflict("memo_missing", "the request's memo was explicitly forgotten; retry cannot recreate it")
        path = folder / f"{memo_id}.md"
        current = _read_regular(path)
        ours = current is not None and hashlib.sha256(current).hexdigest() == digest
        if state == _WRITTEN:
            if path.is_symlink() or (path.exists() and not ours):
                return _conflict("memo_changed", "the request's memo changed; retry cannot overwrite it")
            if not path.exists():
                return _conflict("memo_missing", "the request's memo was removed; retry cannot recreate it")
            changed = False  # a pure replay of a completed write rewrites nothing
        elif not ours:
            republished = _republish(
                folder, ledger_path, ledger, data, entry, memo_id, path, current, state, kind=kind, author=author,
                supersedes=supersedes, expected_revision=expected_revision, has_successor=has_successor,
                target=target, successor_folders=successor_folders, validity_error=validity_error,
            )
            if isinstance(republished, dict):
                return republished
            memo_id = republished
    else:
        conflict = _target_conflict(
            folder, supersedes, expected_revision, has_successor, located=target,
            successor_folders=successor_folders,
        )
        if conflict:
            return conflict
        folder.mkdir(parents=True, exist_ok=True)
        if request_id is not None:
            entry = {"identity": identity, "content": content, "state": _PREPARED}
            if supersedes is not None:
                # A memo id of this folder, or another folder's qualified id, which no forget here
                # names: which correction a forget must re-key.
                entry["supersedes"] = supersedes
            if settle_note is not None:
                entry["settle"] = dict(settle_note)
            requests[request_id] = entry
        memo_id = _publish(folder, ledger_path, ledger, data, kind=kind, number=_next_number(folder, ledger), entry=entry)
    if changed:
        authors[memo_id] = author
        if settled_by is not None:
            ledger.setdefault("settled", {})[memo_id] = settled_by
        if entry is not None:
            entry["state"] = _WRITTEN
            entry["at"] = time.time()
        _prune(requests, time.time())
        if not requests:
            ledger.pop("requests", None)  # a ledger that never journalled a request keeps its shape
        _save(ledger_path, ledger)
    result: dict[str, Any] = {"memo_id": memo_id}
    if include_receipt or request_id is not None or expected_revision is not None:
        result["receipt"] = {"revision": _indexed_revision(data), "supersedes": supersedes,
                             "write_state": "written", "replayed": replayed}
    return result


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
