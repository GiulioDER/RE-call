"""The audit records a forget keeps of the assistant memos it deletes, for a re-run that finds no rows."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recall.store import PgVectorStore

#: The audit event a forget writes, just before deleting them, for the assistant memos it removes.
MEMO_JOURNAL_EVENT = "forget_memo_journal"


def record_memo_journals(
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


def recorded_memo_journals(store: PgVectorStore, names: list[str]) -> set[str]:
    """The `names` this store recorded deleting as assistant memos (`record_memo_journals`)."""
    recorded = getattr(store, "recorded_memo_journals", None)
    return set(recorded(names)) if callable(recorded) and names else set()
