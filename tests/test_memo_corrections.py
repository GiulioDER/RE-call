"""Correction invariants exercised through the existing write and MCP consumers.

Red proof against b7f5d9c032791477f046ebc374eb77a2233b052f: the original nineteen cases plus
test_assistant_surface.py::test_the_published_tools_are_the_contract and
test_assistant_surface.py::test_remember_then_search_answers_in_the_compact_view produced
20 intended assertion failures and one passing legacy control, zero errors. The five existing
production files were restored byte for byte from a persistent journal before the green run.
New-node prefix: tests/test_memo_corrections.py::. Baseline failure targets:
receipt/index/readiness nodes: missing receipt; idempotency/recovery nodes: duplicate memo or
missing durable reservation; revision/stale/concurrent nodes: missing conflict; MCP node:
missing optional parameters. The two existing contract nodes reject the old tool schema and
missing revision projection respectively. The compatibility adapter discards
only parameters absent from the baseline signature: old code reaches the real write path and
fails behavioral assertions, never collection or unexpected-keyword errors.

Audit regressions BUG-001 and DAT-002: seven cases failed at intended assertions against
139b138b6152c09a2c18082c8b3806a9bf3ec68a, with zero setup or collection errors. They exercise
explicit forget after interrupted publication, cancellation-save failure, real search revisions
for CRLF/BOM/NUL targets, and receipt parity with the actual stored hash for BOM/NUL text.
The two raw-byte replay controls also failed their intended memo_changed assertions with the
plausible mutation replacing the raw replay digest by revision(path); a persistent journal
restored the fixed production bytes and verified their SHA-256 before the final green run.
"""
from __future__ import annotations

import errno
import hashlib
import inspect
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from recall.lite import LiteStore
from recall.lite.calibration import auto_calibrate
from recall_mcp.assistant import AssistantMemos
from tests.test_lite_calibration import ContentWordEmbedder, _store
from tests.test_assistant_surface import _published, _serve_both, envs as base_envs


@pytest.fixture
def serving(tmp_path):
    store = _store(tmp_path, 48)
    assert auto_calibrate(store, ContentWordEmbedder()).artifact.certified
    yield store, AssistantMemos(tmp_path / "memos", index_root=tmp_path)
    store.close()


def remember(store, memos, text="The user drinks tea.", **kwargs):
    offered = inspect.signature(memos.remember).parameters
    return memos.remember(store, ContentWordEmbedder(), text,
                          **{k: v for k, v in kwargs.items() if k in offered})


def initial(store, memos):
    result = remember(store, memos)
    path = memos.path_of(result["memo_id"])
    return result["memo_id"], hashlib.sha256(path.read_bytes()).hexdigest()


def test_legacy_reply_is_unchanged(serving):
    """Compatibility control: existing clients still receive exactly the old success shape."""
    store, memos = serving
    assert remember(store, memos) == {"memo_id": "note-0001"}


def test_write_receipt_distinguishes_persistence_indexing_and_readiness(serving):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `write receipt missing`: the reply had no receipt.
    Target: write_memo's receipt and AssistantMemos.remember's index and readiness checks.
    """
    store, memos = serving
    result = remember(store, memos, include_receipt=True)
    receipt = result.get("receipt", {})
    assert receipt.get("write_state") == "written", "write receipt missing"
    assert receipt.get("index_state") == "indexed", "written memo was not verified in the index"
    assert receipt.get("calibration_status") == "certified"
    assert receipt.get("retrieval_ready") is True
    assert receipt["revision"] == hashlib.sha256(memos.path_of(result["memo_id"]).read_bytes()).hexdigest()


def test_idempotent_retry_uses_the_original_memo(serving):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `retry allocated another memo` (note-0002 for note-0001).
    Target: the request journal lookup in write_memo.
    """
    store, memos = serving
    first = remember(store, memos, request_id="write-1")
    second = remember(store, memos, request_id="write-1")
    assert second["memo_id"] == first["memo_id"], "retry allocated another memo"
    assert second["receipt"]["replayed"] is True
    assert len(list(memos.folder.glob("*.md"))) == 1


def test_legacy_writes_preserve_request_identities(serving):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `legacy write discarded the request journal` (note-0003 for
    note-0001). Target: write_memo keeping `requests` when a legacy write saves the ledger.
    """
    store, memos = serving
    first = remember(store, memos, request_id="write-1")
    remember(store, memos, "Another independent fact.")
    retry = remember(store, memos, request_id="write-1")
    assert retry["memo_id"] == first["memo_id"], "legacy write discarded the request journal"
    assert len(list(memos.folder.glob("*.md"))) == 2


@pytest.mark.parametrize("stage", ["before_publish", "after_publish"])
def test_prepared_request_survives_interrupted_publication(serving, monkeypatch, stage):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `interrupted write lost its durable identity` for both stages.
    Target: the prepared reservation that _publish saves before _create.
    """
    from recall.lite import memo_requests
    store, memos = serving
    create, save = memo_requests._create, memo_requests._save
    def broken_create(*args):
        raise OSError("injected interruption before memo publication")
    def broken_save(path, ledger, **kwargs):
        if ledger.get("requests", {}).get("interrupted", {}).get("state") == "written":
            raise OSError("injected interruption after memo publication")
        return save(path, ledger, **kwargs)
    monkeypatch.setattr(memo_requests, "_create", broken_create if stage == "before_publish" else create)
    monkeypatch.setattr(memo_requests, "_save", broken_save if stage == "after_publish" else save)
    try:
        remember(store, memos, request_id="interrupted")
    except OSError:
        pass
    ledger = json.loads(memos.ledger_path.read_text())
    entry = ledger.get("requests", {}).get("interrupted")
    assert entry is not None and entry["state"] == "prepared", "interrupted write lost its durable identity"
    monkeypatch.setattr(memo_requests, "_create", create)
    monkeypatch.setattr(memo_requests, "_save", save)
    result = remember(store, memos, request_id="interrupted")
    assert result["memo_id"] == entry["memo_id"]
    assert result["receipt"]["index_state"] == "indexed"
    assert len(list(memos.folder.glob("*.md"))) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX directory fsync")
def test_reservation_sync_failure_leaves_a_retryable_request(tmp_path, monkeypatch):
    """Cites red_proofs.toml#memo-reservation-requires-directory-sync."""
    import os
    import stat

    from recall.lite.memo_requests import write_memo

    ledger_path = tmp_path / ".recall-authors.json"
    real_fsync = os.fsync

    def fail_directory_sync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "injected journal directory sync failure")
        real_fsync(fd)

    def publish():
        return write_memo(
            tmp_path, ledger_path, "A synthetic memo.\n", kind="note", author="assistant",
            supersedes=None, request_id="sync-failure", expected_revision=None, include_receipt=True,
        )

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_directory_sync)
        with pytest.raises(OSError, match="injected journal directory sync failure"):
            publish()

    entry = json.loads(ledger_path.read_text(encoding="utf-8"))["requests"]["sync-failure"]
    assert entry["state"] == "prepared"
    assert list(tmp_path.glob("*.md")) == []
    result = publish()
    assert result["memo_id"] == entry["memo_id"]
    assert result["receipt"]["replayed"] is True
    assert [path.stem for path in tmp_path.glob("*.md")] == [entry["memo_id"]]


def test_calibration_inspection_failure_does_not_erase_indexing_success(serving, monkeypatch):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `calibration inspection erased successful indexing` (no
    index_state). Target: the separate calibration try block in AssistantMemos.remember.
    """
    store, memos = serving
    def broken():
        raise RuntimeError("injected calibration inspection failure")
    monkeypatch.setattr(store, "resolve_calibration", broken)
    result = remember(store, memos, include_receipt=True)
    receipt = result.get("receipt", {})
    assert receipt.get("index_state") == "indexed", "calibration inspection erased successful indexing"
    assert receipt["calibration_status"] == "unavailable" and receipt["retrieval_ready"] is False


@pytest.mark.parametrize("change", ["text", "target", "revision"])
def test_request_identity_cannot_be_reused_for_another_write(serving, change):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `request identity accepted different intent` for all three
    changes. Target: the identity comparison in write_memo.
    """
    store, memos = serving
    target, revision = initial(store, memos)
    other, _ = initial(store, memos)
    kwargs = dict(request_id="correction-1", supersedes=target, expected_revision=revision)
    remember(store, memos, "The user drinks coffee.", **kwargs)
    text = "The user drinks coffee."
    if change == "text":
        text = "The user drinks water."
    elif change == "target":
        kwargs["supersedes"] = other
    else:
        kwargs["expected_revision"] = "0" * 64
    result = remember(store, memos, text, **kwargs)
    assert result.get("conflict") == "request_mismatch", "request identity accepted different intent"
    assert len(list(memos.folder.glob("*.md"))) == 3


def test_revision_precondition_refuses_an_edited_target(serving):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `an edited target was replaced` (no conflict).
    Target: the expected_revision check in _target_conflict.
    """
    store, memos = serving
    target, revision = initial(store, memos)
    memos.path_of(target).write_text("The user drinks water.\n", encoding="utf-8")
    result = remember(store, memos, "The user drinks coffee.", supersedes=target, expected_revision=revision)
    assert result.get("conflict") == "revision_mismatch", "an edited target was replaced"
    assert len(list(memos.folder.glob("*.md"))) == 1


def test_a_second_correction_cannot_fork_an_already_replaced_target(serving):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `a stale target acquired competing successors` (no
    conflict). Target: the successor scan in _target_conflict.
    """
    store, memos = serving
    target, _ = initial(store, memos)
    remember(store, memos, "The user drinks coffee.", supersedes=target)
    result = remember(store, memos, "The user drinks water.", supersedes=target)
    assert result.get("conflict") == "stale_target", "a stale target acquired competing successors"
    assert len(list(memos.folder.glob("*.md"))) == 2


def test_correction_retry_remains_idempotent_after_another_successor(serving):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `retry lost the original correction identity` (note-0004
    for note-0002). Target: write_memo replaying a written entry before any target check.
    """
    store, memos = serving
    target, revision = initial(store, memos)
    first = remember(store, memos, "The user drinks coffee.", supersedes=target,
                     expected_revision=revision, request_id="correct-1")
    remember(store, memos, "The user drinks water.", supersedes=first["memo_id"])
    retry = remember(store, memos, "The user drinks coffee.", supersedes=target,
                     expected_revision=revision, request_id="correct-1")
    assert retry.get("memo_id") == first["memo_id"], "retry lost the original correction identity"
    assert len(list(memos.folder.glob("*.md"))) == 3


def test_refresh_failure_can_be_retried_without_a_duplicate(serving, monkeypatch):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `refresh retry duplicated the stored memo` (2 files for 1).
    Target: the receipt-enabled refresh path of AssistantMemos.remember plus the journal.
    """
    store, memos = serving
    refresh = memos.refresh
    def broken(*args, **kwargs):
        raise RuntimeError("injected refresh failure")
    monkeypatch.setattr(memos, "refresh", broken)
    try:
        first = remember(store, memos, request_id="recover-1")
    except RuntimeError:
        first = None  # baseline reaches the real, legacy raising refresh boundary
    monkeypatch.setattr(memos, "refresh", refresh)
    second = remember(store, memos, request_id="recover-1")
    assert len(list(memos.folder.glob("*.md"))) == 1, "refresh retry duplicated the stored memo"
    assert first["receipt"]["index_state"] == "failed"
    assert first["receipt"]["retrieval_ready"] is False
    assert second["receipt"]["index_state"] == "indexed"


@pytest.mark.parametrize("change", ["edit", "forget"])
def test_retry_never_overwrites_or_resurrects_a_changed_memo(serving, change):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `retry ignored a later edit or deletion` for edit and forget.
    Target: the memo_changed and memo_missing branches of write_memo.
    """
    store, memos = serving
    first = remember(store, memos, request_id="durable-1")
    path = memos.path_of(first["memo_id"])
    if change == "edit":
        path.write_text("Human changed this memo.\n", encoding="utf-8")
    else:
        memos.forget(store, ContentWordEmbedder(), first["memo_id"])
    result = remember(store, memos, request_id="durable-1")
    assert result.get("conflict") == ("memo_changed" if change == "edit" else "memo_missing"), "retry ignored a later edit or deletion"
    assert len(list(memos.folder.glob("*.md"))) == (1 if change == "edit" else 0)


def test_two_clients_cannot_install_competing_corrections(serving):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `two clients installed competing corrections` (2 for 1).
    Target: _target_conflict run under the store's write lane.
    """
    store, memos = serving
    target, revision = initial(store, memos)
    def correct(drink):
        with LiteStore(store.path, dim=ContentWordEmbedder.dim) as client:
            return remember(client, memos, f"The user drinks {drink}.", supersedes=target,
                            expected_revision=revision, request_id=f"concurrent-{drink}")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(correct, ["coffee", "water"]))
    assert sum("memo_id" in result for result in results) == 1, "two clients installed competing corrections"
    assert len(list(memos.folder.glob("*.md"))) == 2


def test_cold_store_receipt_does_not_claim_trusted_readiness(tmp_path):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `cold-store write hid its indexing result` (no index_state).
    Target: AssistantMemos.remember's receipt on an uncalibrated store.
    """
    with LiteStore(tmp_path / "memory.db", dim=ContentWordEmbedder.dim) as store:
        memos = AssistantMemos(tmp_path / "memos", index_root=tmp_path)
        result = remember(store, memos, include_receipt=True)
        receipt = result.get("receipt", {})
        assert receipt.get("index_state") == "indexed", "cold-store write hid its indexing result"
        assert receipt.get("calibration_status") == "missing"
        assert receipt.get("retrieval_ready") is False, "uncalibrated write claimed trusted readiness"


def test_mcp_exposes_optional_guards_and_indexed_revision(tmp_path, monkeypatch):
    """Red: baseline b7f5d9c (no request journal, MemoFolder.write allocating ids itself) failed `MCP omitted optional correction guards` (request_id,
    expected_revision, include_receipt absent). Target: the recall_remember registration in
    recall_mcp/server.py and SearchHit.revision.
    """
    envs = base_envs.__wrapped__(tmp_path, monkeypatch)
    published = _published(envs[0])
    fields = published["recall_remember"]["parameters"]["properties"]
    assert {"request_id", "expected_revision", "include_receipt"} <= set(fields), "MCP omitted optional correction guards"
    async def body(a, p, state):
        first = json.loads(await a("recall_remember", text="The user drink tea, every morning."))
        full = json.loads(await p("recall_search", query="user drink tea"))
        compact = json.loads(await a("recall_search", query="user drink tea"))
        expected = hashlib.sha256((tmp_path / "memos" / f"{first['memo_id']}.md").read_bytes()).hexdigest()
        assert full["hits"][0].get("revision") == expected, "search did not expose the indexed revision"
        assert compact["hits"][0].get("revision") == expected, "compact search lost the correction precondition"
    _serve_both(envs, body)


def test_forget_cancels_a_published_but_uncommitted_request(serving, monkeypatch):
    """BUG-001: baseline 139b138b recreates the memo after a successful explicit forget."""
    from recall.lite import memo_requests
    store, memos = serving
    save = memo_requests._save
    def interrupted(path, ledger, **kwargs):
        if ledger.get("requests", {}).get("interrupted", {}).get("state") == "written":
            raise OSError("injected final journal save failure")
        return save(path, ledger, **kwargs)
    monkeypatch.setattr(memo_requests, "_save", interrupted)
    with pytest.raises(OSError, match="final journal save"):
        remember(store, memos, request_id="interrupted")
    monkeypatch.setattr(memo_requests, "_save", save)
    entry = json.loads(memos.ledger_path.read_text())["requests"]["interrupted"]
    assert entry["state"] == "prepared" and memos.path_of(entry["memo_id"]).exists()
    memos.refresh(store, ContentWordEmbedder())
    assert memos.forget(store, ContentWordEmbedder(), entry["memo_id"])["deleted"] == 1
    result = remember(store, memos, request_id="interrupted")
    assert result.get("conflict") == "memo_missing", "retry resurrected an explicitly forgotten prepared memo"
    assert not memos.path_of(entry["memo_id"]).exists()
    assert str(memos.path_of(entry["memo_id"])) not in store.source_raw_hashes()


def test_forget_persists_cancellation_before_unlinking(serving, monkeypatch):
    """BUG-001: baseline 139b138b deletes without durable cancellation, so no error is raised."""
    from recall.lite import memo_requests
    store, memos = serving
    first = remember(store, memos, request_id="cancel-save")
    save = memo_requests._save
    def unavailable(path, ledger):
        if ledger.get("requests", {}).get("cancel-save", {}).get("state") == "cancelled":
            raise OSError("injected cancellation save failure")
        return save(path, ledger)
    monkeypatch.setattr(memo_requests, "_save", unavailable)
    with pytest.raises(OSError, match="cancellation save"):
        memos.forget(store, ContentWordEmbedder(), first["memo_id"])
    assert memos.path_of(first["memo_id"]).exists(), "failed cancellation unlinked the memo"


@pytest.mark.parametrize("encoding", ["crlf", "bom", "nul"])
def test_search_revision_can_correct_the_same_indexed_markdown(tmp_path, monkeypatch, encoding):
    """DAT-002: baseline 139b138b rejects the real search revision as revision_mismatch."""
    envs = base_envs.__wrapped__(tmp_path, monkeypatch)
    async def body(a, p, state):
        first = json.loads(await a("recall_remember", text="The user drink tea, every morning."))
        path = tmp_path / "memos" / f"{first['memo_id']}.md"
        raw = path.read_bytes()
        changed = {"crlf": raw.replace(b"\n", b"\r\n"), "bom": b"\xef\xbb\xbf" + raw,
                   "nul": raw.replace(b"tea", b"t\x00ea")}[encoding]
        path.write_bytes(changed)
        AssistantMemos(path.parent, index_root=tmp_path).refresh(state["store"], state["embedder"])
        full = json.loads(await p("recall_search", query="user drink tea"))
        compact = json.loads(await a("recall_search", query="user drink tea"))
        matching = [h for h in full["hits"] if h["source"].endswith(f"memos/{path.name}")]
        assert matching, [h["source"] for h in full["hits"]]
        hit = matching[0]
        small = next(h for h in compact["hits"] if h["memo_id"] == first["memo_id"])
        assert small["revision"] == hit["revision"]
        corrected = json.loads(await a("recall_remember", text="The user drinks coffee.",
                                       supersedes=first["memo_id"], expected_revision=hit["revision"]))
        assert "memo_id" in corrected, "unchanged indexed Markdown rejected its published revision"
    _serve_both(envs, body)


@pytest.mark.parametrize("text", ["\ufeffThe user drinks tea.", "The user drinks t\x00ea."])
def test_receipt_revision_matches_the_indexed_markdown_representation(serving, text):
    """DAT-002: baseline 139b138b reports failed indexing for successfully indexed BOM/NUL text."""
    store, memos = serving
    result = remember(store, memos, text, request_id="normalized-receipt")
    receipt = result["receipt"]
    indexed = store.source_raw_hashes()[str(memos.path_of(result["memo_id"]))]
    assert receipt["revision"] == indexed, "write receipt differs from the indexed Markdown revision"
    assert receipt["index_state"] == "indexed" and receipt["retrieval_ready"] is True
    replay = remember(store, memos, text, request_id="normalized-receipt")
    assert replay["memo_id"] == result["memo_id"] and replay["receipt"]["replayed"]


@pytest.mark.parametrize("change", ["crlf", "bom"])
def test_replay_protects_raw_bytes_even_when_indexed_revision_is_unchanged(serving, change):
    """DAT-002 control: mutating the replay raw digest to revision(path) must expose an edit."""
    store, memos = serving
    first = remember(store, memos, request_id="raw-byte-guard")
    path = memos.path_of(first["memo_id"])
    raw = path.read_bytes()
    edited = raw.replace(b"\n", b"\r\n") if change == "crlf" else b"\xef\xbb\xbf" + raw
    path.write_bytes(edited)
    result = remember(store, memos, request_id="raw-byte-guard")
    assert result.get("conflict") == "memo_changed", "replay ignored a raw-byte edit with the same indexed revision"
    assert path.read_bytes() == edited


# Review fixes on PR 947. Each docstring names the baseline (561ba05ae, the PR head) or the
# mutation, the production symbol, and the failure seen; the runs are recorded in the PR.


def _attempt(store, memos, text="The user drinks tea.", **kwargs):
    """`remember`, with an exception returned as the reply so the assertion is what fails."""
    try:
        return remember(store, memos, text, **kwargs)
    except OSError as exc:
        return {"raised": repr(exc)}


@pytest.mark.parametrize("code", [errno.EPERM, errno.EINVAL])
@pytest.mark.parametrize("request_id", [None, "no-links"])
def test_publication_falls_back_where_the_filesystem_has_no_hard_links(serving, monkeypatch, code, request_id):
    """Finding 1. Red: baseline 561ba05ae, memo_requests._create calls os.link with no fallback,
    so the reply is the raised OSError and `a filesystem without hard links refused the memo`
    fails. Target: the `_link_unsupported` fallback to `_create_exclusive` in `_create`.
    """
    from recall.lite import memo_requests
    store, memos = serving
    def no_links(src, dst, *args, **kwargs):
        raise OSError(code, "hard links are not supported here")
    monkeypatch.setattr(memo_requests.os, "link", no_links)
    result = _attempt(store, memos, request_id=request_id)
    assert "memo_id" in result, f"a filesystem without hard links refused the memo: {result}"
    assert memos.path_of(result["memo_id"]).read_text(encoding="utf-8") == "The user drinks tea.\n"
    assert not list(memos.folder.glob(".recall-memo-*")), "the staged copy was left behind"


def test_a_real_link_failure_is_not_taken_for_a_missing_feature(serving, monkeypatch):
    """Finding 1 control. Red: mutation of `_link_unsupported` to `return True` (fall back on
    every OSError) writes the memo, and `pytest.raises` fails with DID NOT RAISE OSError.
    Target: `_link_unsupported` in recall/lite/memo_requests.py.
    """
    from recall.lite import memo_requests
    store, memos = serving
    def broken_disk(src, dst, *args, **kwargs):
        raise OSError(errno.EIO, "injected I/O error")
    monkeypatch.setattr(memo_requests.os, "link", broken_disk)
    with pytest.raises(OSError, match="injected I/O error"):
        remember(store, memos)
    assert not list(memos.folder.glob("*.md")), "an I/O error still published a memo"


def _take_the_name_first(monkeypatch, name="note-0001.md"):
    """Make a person's file appear under `name` between the folder scan and the create."""
    from recall.lite import memo_requests
    create = memo_requests._create
    def racing(path, body):
        if path.name == name and not path.exists():
            path.write_bytes(b"A person's own note.\n")
        return create(path, body)
    monkeypatch.setattr(memo_requests, "_create", racing)


@pytest.mark.parametrize("request_id", [None, "race-1"])
def test_a_name_taken_during_the_write_moves_to_the_next_id_without_claiming_it(serving, monkeypatch, request_id):
    """Findings 2 and 3. Red: baseline 561ba05ae lets the FileExistsError out of write_memo (the
    old retry loop was gone), so the reply is the exception and `the write did not move past a
    taken name` fails, for the legacy and the guarded path alike. Target: the FileExistsError
    retry in `_publish`, and `authors` being written only after `_create` returns.
    """
    store, memos = serving
    _take_the_name_first(monkeypatch)
    result = _attempt(store, memos, request_id=request_id)
    assert result.get("memo_id") == "note-0002", f"the write did not move past a taken name: {result}"
    assert (memos.folder / "note-0001.md").read_bytes() == b"A person's own note.\n"
    assert "note-0001" not in memos.authors(), "the assistant was recorded as author of a person's file"
    if request_id is not None:
        entry = json.loads(memos.ledger_path.read_text())["requests"][request_id]
        assert (entry["memo_id"], entry["state"]) == ("note-0002", "written")
        assert remember(store, memos, request_id=request_id)["memo_id"] == "note-0002"


def test_a_reservation_is_not_authorship_until_the_memo_exists(serving, monkeypatch):
    """Finding 2. Red: baseline 561ba05ae saves `authors[memo_id]` with the prepared reservation,
    so `a reservation claimed authorship` fails; after a person takes the name, its retry
    returned memo_changed for ever. Target: write_memo's prepared-replay branch and `_publish`.
    """
    from recall.lite import memo_requests
    store, memos = serving
    create = memo_requests._create
    def interrupted(path, body):
        raise OSError("injected interruption before memo publication")
    monkeypatch.setattr(memo_requests, "_create", interrupted)
    with pytest.raises(OSError, match="before memo publication"):
        remember(store, memos, request_id="reserved")
    entry = json.loads(memos.ledger_path.read_text())["requests"]["reserved"]
    assert entry["memo_id"] not in memos.authors(), "a reservation claimed authorship"
    monkeypatch.setattr(memo_requests, "_create", create)
    taken = memos.path_of(entry["memo_id"])
    taken.write_bytes(b"A person's own note.\n")
    result = remember(store, memos, request_id="reserved")
    assert result.get("memo_id") not in (None, entry["memo_id"]), f"the retry is stuck on a taken name: {result}"
    assert taken.read_bytes() == b"A person's own note.\n"
    assert entry["memo_id"] not in memos.authors()


def test_a_legacy_reservation_moved_off_a_persons_file_stops_claiming_it(serving, monkeypatch):
    """CCA DAT-001 (run 20261027T111547Z). PR 947 journalled `authors[memo_id]` with the prepared
    reservation, before the file existed. When the retry moves such a reservation off a file a
    person put under that name, the stale row must go with it, or the person's file stays recorded
    as the assistant's and can be superseded as one. Red: master 23f1820d4 moves the reservation
    but keeps `authors[old_id]`, so `a person's file is still credited to the assistant` fails.
    Target: write_memo's prepared, not-ours replay branch in recall/lite/memo_requests.py.
    """
    from recall.lite import memo_requests
    store, memos = serving
    create = memo_requests._create
    def interrupted(path, body):
        raise OSError("injected interruption before memo publication")
    monkeypatch.setattr(memo_requests, "_create", interrupted)
    with pytest.raises(OSError, match="before memo publication"):
        remember(store, memos, request_id="legacy")
    monkeypatch.setattr(memo_requests, "_create", create)
    ledger = json.loads(memos.ledger_path.read_text())
    reserved = ledger["requests"]["legacy"]["memo_id"]
    ledger["authors"][reserved] = "assistant"  # what PR 947 wrote with the reservation
    memos.ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    taken = memos.path_of(reserved)
    taken.write_bytes(b"A person's own note.\n")
    result = remember(store, memos, request_id="legacy")
    assert result.get("memo_id") not in (None, reserved), f"the retry is stuck on a taken name: {result}"
    assert taken.read_bytes() == b"A person's own note.\n"
    assert reserved not in memos.authors(), "a person's file is still credited to the assistant"
    refused = remember(store, memos, "The user drinks coffee.", supersedes=reserved)
    assert "refused" in refused, f"a person's file was superseded as an assistant memo: {refused}"
    assert taken.read_bytes() == b"A person's own note.\n"


def _interrupt_the_create(monkeypatch, store, memos, request_id, cut=None):
    """Fail the first create of `request_id`, leaving `cut(body)` under the reserved name if given."""
    from recall.lite import memo_requests
    create = memo_requests._create
    def interrupted(path, body):
        if cut is not None:
            path.write_bytes(cut(body))
        raise OSError("injected interruption during memo publication")
    monkeypatch.setattr(memo_requests, "_create", interrupted)
    with pytest.raises(OSError, match="during memo publication"):
        remember(store, memos, request_id=request_id)
    monkeypatch.setattr(memo_requests, "_create", create)
    return json.loads(memos.ledger_path.read_text())["requests"][request_id]["memo_id"]


def test_a_retry_over_its_own_cut_short_memo_does_not_publish_a_second_copy(serving, monkeypatch):
    """CCA STAKES-002 (deferred run 20261027T114603Z). Where links are missing, the exclusive create
    makes the name visible before the bytes, so a crash can leave the start of the memo under the
    reserved name. Red: 6aa87eae reads it as somebody else's file and publishes the memo
    again at the next id, so `a second copy was published` fails. Target: write_memo's prepared,
    not-ours replay branch in recall/lite/memo_requests.py.
    """
    store, memos = serving
    reserved = _interrupt_the_create(monkeypatch, store, memos, "cut-short", cut=lambda body: body[: len(body) // 2])
    result = _attempt(store, memos, request_id="cut-short")
    assert sorted(p.stem for p in memos.folder.glob("*.md")) == [reserved], f"a second copy was published: {result}"
    assert result.get("conflict") == "memo_changed", f"the retry did not refuse: {result}"
    memos.path_of(reserved).unlink()  # the documented remedy: delete the partial file
    assert remember(store, memos, request_id="cut-short")["memo_id"] == reserved
    assert memos.path_of(reserved).read_text(encoding="utf-8") == "The user drinks tea.\n"


def test_a_directory_under_the_reserved_name_moves_the_retry_on(serving, monkeypatch):
    """CCA BUG-002 (deferred run 20261027T114603Z). Red: 6aa87eae reads the reserved name's
    bytes unguarded, so a directory there raises IsADirectoryError on every retry and `the retry is
    stuck on a directory` fails. Target: the `ours` read in write_memo (`_read_regular`).
    """
    store, memos = serving
    reserved = _interrupt_the_create(monkeypatch, store, memos, "dir-taken")
    memos.path_of(reserved).mkdir()
    result = _attempt(store, memos, request_id="dir-taken")
    assert result.get("memo_id") not in (None, reserved), f"the retry is stuck on a directory: {result}"
    assert memos.path_of(reserved).is_dir()


def test_a_folder_without_hard_links_is_not_staged_again(serving, monkeypatch):
    """CCA PERF-001 (deferred run 20261027T114603Z). Red: 6aa87eae stages, fsyncs and tries
    os.link on every write, so two writes make two link attempts and `every write tried a link
    again` fails. Target: `_NO_LINK_FOLDERS` in memo_requests._create.
    """
    from recall.lite import memo_requests
    store, memos = serving
    attempts = []
    def no_links(src, dst, *args, **kwargs):
        attempts.append(dst)
        raise OSError(errno.EPERM, "hard links are not supported here")
    monkeypatch.setattr(memo_requests.os, "link", no_links)
    first = remember(store, memos, "The user drinks tea.")
    second = remember(store, memos, "The user drinks coffee.")
    assert "memo_id" in first and "memo_id" in second
    assert len(attempts) == 1, f"every write tried a link again: {len(attempts)} attempts"
    assert memos.path_of(second["memo_id"]).read_text(encoding="utf-8") == "The user drinks coffee.\n"


@pytest.mark.parametrize("closes_first", [False, True])
def test_a_failed_fdopen_closes_the_descriptor(tmp_path, monkeypatch, closes_first):
    """CCA ENV-001 (deferred run 20261027T114603Z). Red, closes_first=False: 6aa87eae leaves the
    descriptor from os.open unclosed when os.fdopen raises (on Windows that open handle then makes
    the cleanup unlink fail), so `the descriptor leaked` fails. Red, closes_first=True (io.open
    closed it before failing): the mutation of an unguarded `os.close(fd)` in the fdopen handler
    raises EBADF, so `pytest.raises(MemoryError)` fails. Target: memo_requests._create_exclusive.
    """
    import os
    from recall.lite import memo_requests
    opened = []
    real_open = os.open
    def tracking_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.append(fd)
        return fd
    def failing_fdopen(fd, *args, **kwargs):
        if closes_first:
            os.close(fd)
        raise MemoryError("injected fdopen failure")
    monkeypatch.setattr(memo_requests.os, "open", tracking_open)
    monkeypatch.setattr(memo_requests.os, "fdopen", failing_fdopen)
    path = tmp_path / "note-0001.md"
    with pytest.raises(MemoryError, match="injected fdopen failure"):
        memo_requests._create_exclusive(path, b"The user drinks tea.\n")
    monkeypatch.undo()
    leaked = []
    for fd in opened:
        try:
            os.fstat(fd)
        except OSError:
            continue
        leaked.append(fd)
        os.close(fd)
    assert not leaked, "the descriptor leaked when os.fdopen failed"
    assert not path.exists()


@pytest.mark.parametrize("unrelated", ["latin1", "directory"])
def test_an_unreadable_file_does_not_block_a_correction(serving, unrelated):
    """Finding 4. Red: baseline 561ba05ae reads every memo with read_text(encoding="utf-8"), so
    a Latin-1 file raises UnicodeDecodeError and a directory named `*.md` raises
    IsADirectoryError, and `an unrelated file blocked the correction` fails. Target: the
    tolerant read in `_target_conflict`.
    """
    store, memos = serving
    target, revision = initial(store, memos)
    if unrelated == "latin1":
        (memos.folder / "caf.md").write_bytes(b"Caf\xe9 au lait, a person's own note.\n")
    else:
        (memos.folder / "folder.md").mkdir()
    try:
        result = remember(store, memos, "The user drinks coffee.", supersedes=target, expected_revision=revision)
    except (OSError, UnicodeDecodeError) as exc:
        result = {"raised": repr(exc)}
    assert "memo_id" in result, f"an unrelated file blocked the correction: {result}"


def test_a_successor_in_a_non_utf8_file_still_makes_the_target_stale(serving):
    """Finding 4 control. Red: mutation of `_target_conflict` to skip any file that is not valid
    UTF-8 (decode with errors="strict" inside a try that continues) lets the correction through,
    and `a declared successor was missed` fails. Target: `errors="replace"` in `_target_conflict`.
    """
    store, memos = serving
    target, _ = initial(store, memos)
    (memos.folder / "caf.md").write_bytes(f"---\nsupersedes: {target}.md\n---\nCaf\xe9.\n".encode("latin-1"))
    result = remember(store, memos, "The user drinks coffee.", supersedes=target)
    assert result.get("conflict") == "stale_target", f"a declared successor was missed: {result}"


def test_a_correction_parses_only_files_that_can_declare_a_successor(serving, monkeypatch):
    """Finding 7. Red: baseline 561ba05ae calls parse_document on every memo, so with five plain
    memos and one correction `the successor scan parsed files that declare nothing` fails (7 for
    1). Target: the `b"supersedes"` prefilter in `_target_conflict`.
    """
    from recall.lite import memo_requests
    store, memos = serving
    target, _ = initial(store, memos)
    for n in range(4):
        remember(store, memos, f"Unrelated fact number {n}.")
    remember(store, memos, "The user drinks coffee.", supersedes=target)
    parsed = []
    parse = memo_requests.parse_document
    monkeypatch.setattr(memo_requests, "parse_document", lambda text: parsed.append(text) or parse(text))
    other = remember(store, memos, "Another unrelated fact.")
    assert "memo_id" in other
    target2 = other["memo_id"]
    remember(store, memos, "A correction of the unrelated fact.", supersedes=target2)
    assert len(parsed) == 1, f"the successor scan parsed files that declare nothing: {len(parsed)}"


def test_completed_requests_are_pruned_past_their_retention(serving, monkeypatch):
    """Finding 6. Red: baseline 561ba05ae never prunes the journal, so both `an expired request
    stayed in the journal` and the count bound fail. Target: `_prune` in write_memo's final save.
    """
    from recall.lite import memo_requests
    store, memos = serving
    for n in range(3):
        remember(store, memos, f"Fact number {n}.", request_id=f"old-{n}")
    ledger = json.loads(memos.ledger_path.read_text())
    now = time.time()
    ledger["requests"]["old-0"]["at"] = 0  # completed in 1970: far past any retention
    ledger["requests"]["old-1"]["at"] = now - 100
    ledger["requests"]["old-2"]["at"] = now - 50
    ledger["requests"]["held"] = {"identity": "0" * 64, "memo_id": "note-0099", "state": "prepared"}
    memos.ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    monkeypatch.setattr(memo_requests, "REQUEST_RETENTION_COUNT", 2, raising=False)
    remember(store, memos, "A newer fact.", request_id="new")
    requests = json.loads(memos.ledger_path.read_text())["requests"]
    assert "old-0" not in requests, "an expired request stayed in the journal"
    assert set(requests) == {"old-2", "new", "held"}, f"the journal kept more than its bound: {sorted(requests)}"
    assert memos.authors().keys() >= {"note-0001", "note-0002", "note-0003", "note-0100"}


def test_a_pure_replay_rewrites_nothing(serving, monkeypatch):
    """Finding 6. Red: baseline 561ba05ae rewrites the whole journal on every replay, so
    `a replay of a completed write rewrote the journal` fails (1 save for 0). Target: the
    `changed = False` branch for a written entry in write_memo.
    """
    from recall.lite import memo_requests
    store, memos = serving
    first = remember(store, memos, request_id="once")
    saves = []
    save = memo_requests._save
    monkeypatch.setattr(memo_requests, "_save", lambda path, ledger: saves.append(path) or save(path, ledger))
    assert remember(store, memos, request_id="once")["memo_id"] == first["memo_id"]
    assert saves == [], "a replay of a completed write rewrote the journal"


def test_a_failed_unlink_leaves_the_request_finishable(serving, monkeypatch):
    """Finding 8. Red: baseline 561ba05ae saves the cancellation and then fails to unlink, so the
    retry returns memo_missing and `a memo still on disk was read as forgotten` fails. Target:
    `restore_requests` in MemoFolder.delete. Since a forget drops the request's hashes, restore
    puts the whole entry back: restoring only the state, as before, fails the same assertion
    (mutation run 2026-10-19 against the journal erasure).
    """
    import pathlib
    store, memos = serving
    first = remember(store, memos, request_id="held-open")
    path = memos.path_of(first["memo_id"])
    unlink = pathlib.Path.unlink
    def held(self, *args, **kwargs):
        if self == path:
            raise PermissionError("injected: another program holds the file")
        return unlink(self, *args, **kwargs)
    monkeypatch.setattr(pathlib.Path, "unlink", held)
    with pytest.raises(PermissionError, match="holds the file"):
        memos.forget(store, ContentWordEmbedder(), first["memo_id"])
    monkeypatch.setattr(pathlib.Path, "unlink", unlink)
    assert path.exists()
    retry = remember(store, memos, request_id="held-open")
    assert retry.get("memo_id") == first["memo_id"], f"a memo still on disk was read as forgotten: {retry}"


def test_the_receipt_looks_up_only_its_own_source(serving, monkeypatch):
    """Finding 10. Red: baseline 561ba05ae reads `store.source_raw_hashes()` for every source, so
    with that call refused the receipt reports `failed` and `the receipt read every source`
    fails. Target: `LiteStore.source_raw_hash` in AssistantMemos.remember.
    """
    store, memos = serving
    whole = store.source_raw_hashes
    def every_source():
        if sys._getframe(1).f_code.co_filename.endswith("assistant.py"):
            raise AssertionError("injected: the receipt read the whole-store hash map")
        return whole()
    monkeypatch.setattr(store, "source_raw_hashes", every_source)
    result = remember(store, memos, include_receipt=True)
    assert result["receipt"].get("index_state") == "indexed", f"the receipt read every source: {result}"


def _door(code):
    return {"subject": "user", "predicate": "door_code", "object": code}


def _journal_hashes(memos):
    """Every SHA-256-shaped token the request journal holds."""
    return set(re.findall(r"[0-9a-f]{64}", memos.ledger_path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("forgotten", ["corrected", "correction"])
def test_forget_leaves_no_hash_of_the_memo_in_the_journal(serving, tmp_path, forgotten):
    """Acceptance finding 1 (2026-10-19). Invariant: once a memo is forgotten, the request journal
    holds no hash derived from its bytes, and replay protection holds. Failure mode: the journal
    kept the forgotten request's identity and its correction's (whose revision precondition hashes
    the corrected memo), unsalted SHA-256 over the memo, so 0000 to 9999 run through the memo
    template recovered a forgotten door code. A token is derived from a memo's value when the same
    requests, written in a twin folder with that one value changed, journal a different token.

    Red: against 86ea5b62d (PR 950's three commits on master 67ebebf74, this fix's production files
    reverted), both cases fail `a hash of the forgotten memo is still in the journal`: [corrected]
    keeps the request's identity and its correction's, [correction] the correction's own. Each
    mutation of the fix is red at the named assertion: a correction of the forgotten memo erased
    like the memo's own request (`cancel_requests`), `the surviving request no longer replays`
    [corrected]; the content check skipped for a forgotten target (`write_memo`), `the surviving
    request id took other content` [corrected]; the erased branch removed (`write_memo`), `a retry
    of the forgotten request was answered by its text` [both].
    """
    from recall.lite.assistant_memos import MemoFolder
    store, memos = serving
    # At the memo folder's own path under its root: a correction names its target by that path.
    twin = MemoFolder(tmp_path / "twin" / "memos", index_root=tmp_path / "twin")
    codes = {"corrected": ("4512", "4513"), "correction": ("9031", "9032")}[forgotten]
    first_code = codes[0] if forgotten == "corrected" else "4512"
    second_code = codes[0] if forgotten == "correction" else "9031"
    first = remember(store, memos, f"The user door code is {first_code}.", fact=_door(first_code), request_id="first")
    second = remember(store, memos, f"The user door code is {second_code}.", fact=_door(second_code),
                      supersedes=first["memo_id"], expected_revision=first["receipt"]["revision"],
                      request_id="second")
    twin_first_code = codes[1] if forgotten == "corrected" else first_code
    twin_second_code = codes[1] if forgotten == "correction" else second_code
    t1 = twin.write(f"The user door code is {twin_first_code}.", fact=_door(twin_first_code), request_id="first")
    twin.write(f"The user door code is {twin_second_code}.", fact=_door(twin_second_code), supersedes=t1["memo_id"],
               expected_revision=t1["receipt"]["revision"], request_id="second")
    derived = _journal_hashes(memos) - _journal_hashes(twin)
    assert derived, "the scenario must journal hashes derived from the value it forgets"

    gone, kept = (first, second) if forgotten == "corrected" else (second, first)
    gone_key, kept_key = ("first", "second") if forgotten == "corrected" else ("second", "first")
    assert memos.forget(store, ContentWordEmbedder(), gone["memo_id"])["deleted"] == 1
    assert not derived & _journal_hashes(memos), "a hash of the forgotten memo is still in the journal"

    retry_args = {"first": dict(fact=_door(first_code)),
                  "second": dict(fact=_door(second_code), supersedes=first["memo_id"],
                                 expected_revision=first["receipt"]["revision"])}
    text = {"first": f"The user door code is {first_code}.", "second": f"The user door code is {second_code}."}
    same = remember(store, memos, text[gone_key], request_id=gone_key, **retry_args[gone_key])
    other = remember(store, memos, "The user door code is 0000.", request_id=gone_key, **retry_args[gone_key])
    assert same.get("conflict") == other.get("conflict") == "memo_missing", (
        f"a retry of the forgotten request was answered by its text: {same} / {other}")
    replay = remember(store, memos, text[kept_key], request_id=kept_key, **retry_args[kept_key])
    assert replay.get("memo_id") == kept["memo_id"], f"the surviving request no longer replays: {replay}"
    reused = remember(store, memos, "The user door code is 0000.", request_id=kept_key, **retry_args[kept_key])
    assert reused.get("conflict") == "request_mismatch", f"the surviving request id took other content: {reused}"
    assert sorted(p.name for p in memos.folder.glob("*.md")) == [f"{kept['memo_id']}.md"]


def test_forget_deletes_a_published_memo_that_was_never_indexed(serving, monkeypatch):
    """Acceptance finding 2 (2026-10-19). Invariant: a memo published and never indexed (a crash
    after publication, no refresh since, as with auto refresh off) is forgotten like any other: its
    file is deleted and its request cancelled, so the retry cannot store it. Failure mode:
    `recall_forget_memo` raised `No matching source(s) found` and left the file and the prepared
    request, and the retry then completed the write.

    Red: against 86ea5b62d, `forget refused a published memo that was never indexed: forget of
    note-0001 incomplete: No matching source(s) found`. With the erased branch of `write_memo`
    removed, `the retry was not refused as a forgotten memo` (it got request_mismatch).
    """
    from recall.lite import memo_requests
    store, memos = serving
    save = memo_requests._save
    def interrupted(path, ledger, **kwargs):
        if ledger.get("requests", {}).get("unindexed", {}).get("state") == "written":
            raise OSError("injected final journal save failure")
        return save(path, ledger, **kwargs)
    monkeypatch.setattr(memo_requests, "_save", interrupted)
    with pytest.raises(OSError, match="final journal save"):
        remember(store, memos, "The user door code is 4512.", fact=_door("4512"), request_id="unindexed")
    monkeypatch.setattr(memo_requests, "_save", save)
    entry = json.loads(memos.ledger_path.read_text())["requests"]["unindexed"]
    path = memos.path_of(entry["memo_id"])
    assert entry["state"] == "prepared" and path.exists()
    assert str(path) not in store.source_raw_hashes(), "the scenario needs a memo no row names"
    try:
        forgot = memos.forget(store, ContentWordEmbedder(), entry["memo_id"])
    except RuntimeError as exc:
        pytest.fail(f"forget refused a published memo that was never indexed: {exc}")
    assert forgot["deleted"] == 1 and not path.exists(), forgot
    retry = remember(store, memos, "The user door code is 4512.", fact=_door("4512"), request_id="unindexed")
    assert retry.get("conflict") == "memo_missing", f"the retry was not refused as a forgotten memo: {retry}"
    assert not path.exists() and str(path) not in store.source_raw_hashes()


def test_forget_refuses_a_memo_indexed_from_another_path(serving):
    """The guard the previous test narrows. Invariant: a memo whose rows name its file under the
    index root, but not its absolute path (indexed from another path), is not deleted by a forget
    that could not reach those rows. Failure mode: treating every memo the forget found no rows
    for as never indexed, which deletes the file while its text stays served.

    Passes against 86ea5b62d, which refused every forget that found no rows. Red with the guard
    removed from `AssistantMemos.forget` (`_indexed_under_its_file` replaced by False): `forget
    deleted the file of a memo still served from another path`.

    `forget` refuses before it asks the eraser, whose own guard is asked directly.
    red_proofs.toml#assistant-erasure-name-read-without-the-store
    """
    from recall.memory_lifecycle import ErasureRequestInvalid

    store, memos = serving
    written = remember(store, memos, "The user door code is 4512.")
    path = memos.path_of(written["memo_id"])
    elsewhere = str(path.parent.parent / "moved" / path.name)
    with store._write():
        store._conn.execute("UPDATE chunks SET source = ? WHERE source = ?", (elsewhere, str(path)))
    assert not store.sources_for_identifiers([str(path)]) and store.sources_for_identifiers([elsewhere])
    refused = ["", ""]
    try:
        memos.forget(store, ContentWordEmbedder(), written["memo_id"])
    except (ErasureRequestInvalid, RuntimeError) as exc:
        refused[0] = str(exc)
    try:
        memos.forget_result(store, written["memo_id"])
    except RuntimeError as exc:
        refused[1] = str(exc)
    assert path.exists() and "is ambiguous" in refused[0] and "incomplete" in refused[1], (
        f"forget deleted the file of a memo still served from another path (refusals: {refused!r})")


# -- CCA DEEP run 20261027T132712Z (PR 947): each docstring names its red proof (0dd4d135 or a mutation)


def test_a_correction_of_a_target_that_is_no_longer_utf8_is_refused_not_raised(serving):
    """CCA ENV-001. Red: 0dd4d135 hashes the target with a strict UTF-8 decode, so a target a
    person re-saved in cp1252 raises UnicodeDecodeError and `the correction raised` fails.
    Target: the revision check in `_target_conflict`.
    """
    store, memos = serving
    memo_id, rev = initial(store, memos)
    memos.path_of(memo_id).write_bytes("The user drinks café au lait.\n".encode("cp1252"))
    try:
        result = remember(store, memos, "The user drinks coffee.", supersedes=memo_id, expected_revision=rev)
    except UnicodeDecodeError as exc:
        result = {"raised": repr(exc)}
    assert result.get("conflict") == "revision_mismatch", f"the correction raised: {result}"


def test_a_ledger_that_cannot_be_read_stops_forget_before_any_row_is_erased(serving):
    """CCA STAKES-004. Red: 0dd4d135 erases the memo's rows first and only then fails on the
    ledger, so the file stays while its rows are gone and `the forget erased rows` fails.
    Target: the order in `AssistantMemos.forget` (recall_mcp/assistant.py).
    """
    store, memos = serving
    written = remember(store, memos, request_id="kept")
    path = memos.path_of(written["memo_id"])
    ledger = json.loads(memos.ledger_path.read_text(encoding="utf-8"))
    ledger["requests"] = ["not a journal"]
    memos.ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    with pytest.raises(ValueError):
        memos.forget(store, ContentWordEmbedder(), written["memo_id"])
    assert path.exists()
    assert store.source_raw_hash(str(path)) is not None, "the forget erased rows before failing"


def test_a_staging_file_left_by_a_crash_does_not_survive_a_forget(serving):
    """CCA STAKES-002. A crash inside `_create` leaves the whole memo in a staging file. Red:
    0dd4d135 never removes `.recall-memo-*.tmp`, so `a staging copy survived` fails. Target:
    `sweep_staged`, called by `write_memo` and `MemoFolder.unlink_cancelled`.
    """
    store, memos = serving
    written = remember(store, memos)
    left = memos.folder / ".recall-memo-crashed.tmp"
    left.write_text("The user drinks tea.\n", encoding="utf-8")
    memos.forget(store, ContentWordEmbedder(), written["memo_id"])
    assert not list(memos.folder.glob(".recall-memo-*")), "a staging copy survived the forget"


def test_forget_warns_when_staged_memo_cleanup_fails(serving, monkeypatch):
    """red_proofs.toml#memo-forget-staging-cleanup-warning"""
    store, memos = serving
    written = remember(store, memos)
    path = memos.path_of(written["memo_id"])
    left = memos.folder / ".recall-memo-crashed.tmp"
    left.write_text("Synthetic staging marker.", encoding="utf-8")
    unlink = type(left).unlink

    def fail_staged_unlink(candidate, *args, **kwargs):
        if candidate == left:
            raise OSError("synthetic staged memo cleanup failure")
        return unlink(candidate, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(left), "unlink", fail_staged_unlink)
        result = memos.forget(store, ContentWordEmbedder(), written["memo_id"])

    assert result["deleted"] == 1
    assert not path.exists()
    assert "staged memo cleanup failed" in result.get("warning", "")


def test_forget_keeps_cleanup_warning_when_refresh_fails(serving, monkeypatch):
    """red_proofs.toml#memo-forget-refresh-preserves-cleanup-warning"""
    from recall.lite import assistant_memos as memo_folder

    store, memos = serving
    memo_id = remember(store, memos)["memo_id"]
    path = memos.path_of(memo_id)

    def fail_refresh(*args, **kwargs):
        assert not path.exists()
        raise RuntimeError("synthetic memo refresh failure")

    monkeypatch.setattr(memo_folder, "sweep_staged", lambda _folder: False)
    monkeypatch.setattr(memos, "refresh", fail_refresh)
    try:
        result = memos.forget(store, ContentWordEmbedder(), memo_id)
    except RuntimeError as exc:
        assert str(exc) == "synthetic memo refresh failure"
        result = {"warning": str(exc)}

    assert not path.exists()
    warning = result.get("warning", "")
    assert "staged memo cleanup failed" in warning
    assert "follow-up refresh failed" in warning
    assert "synthetic memo refresh failure" not in warning
    assert result == {"deleted": 1, "memo_id": memo_id, "facts_retracted": 0, "warning": warning}


@pytest.mark.parametrize(
    ("cleanup", "expected_detail"),
    [("staging", "staged memo cleanup failed"), ("checkpoint", "write-ahead log")],
    ids=["staging", "checkpoint"],
)
def test_unindexed_memo_forget_reports_the_completed_deletion(serving, monkeypatch, cleanup, expected_detail):
    """red_proofs.toml#memo-forget-reports-unindexed-deletion"""
    from recall.lite import assistant_memos as memo_folder

    store, memos = serving
    memo_id = "note-0001"
    path = memos.path_of(memo_id)
    assert path is not None
    path.parent.mkdir(exist_ok=True)
    path.write_text("Synthetic memo.\n", encoding="utf-8")
    assert str(path) not in store.source_raw_hashes()

    if cleanup == "staging":
        monkeypatch.setattr(memo_folder, "sweep_staged", lambda _folder: False)
    else:
        monkeypatch.setattr(store, "checkpoint", lambda: False)

    result = memos.forget(store, ContentWordEmbedder(), memo_id)

    assert not path.exists()
    warning = result.get("warning", "")
    assert result == {"deleted": 1, "memo_id": memo_id, "facts_retracted": 0, "warning": warning}
    assert expected_detail in warning
    accurate_summary = warning.startswith("Deleted the memo file. No indexed chunks matched.")
    assert accurate_summary, "the warning must describe the completed deletion"
    assert str(path) not in warning


def test_mcp_forget_warns_when_the_erase_checkpoint_is_blocked(tmp_path, monkeypatch):
    """red_proofs.toml#memo-forget-sqlite-cleanup-warning"""
    envs = base_envs.__wrapped__(tmp_path, monkeypatch)

    async def body(assistant, _plain, state):
        written = json.loads(await assistant("recall_remember", text="The user drinks tea."))
        memo_id = written["memo_id"]
        path = tmp_path / "memos" / f"{memo_id}.md"
        store = state["store"]
        assert store.source_raw_hash(str(path)) is not None

        with monkeypatch.context() as patch:
            patch.setattr(store, "checkpoint", lambda: False)
            result = json.loads(await assistant("recall_forget_memo", memo_id=memo_id))

        assert result["deleted"] == 1
        assert not path.exists()
        assert store.source_raw_hash(str(path)) is None
        assert "write-ahead log" in result.get("warning", "")

    _serve_both(envs, body)


def test_a_successor_the_store_resolves_makes_the_target_stale(serving):
    """CCA STAKES-001. A person's memo naming the target in another case is a successor to the
    store, which folds case. Red: 0dd4d135 compares exact keys in the folder only, so a second
    correction is installed and `a second successor was installed` fails. Target: the
    `has_successor` check (`AssistantMemos._indexed_successor`) in `_target_conflict`.
    """
    store, memos = serving
    memo_id, _ = initial(store, memos)
    (memos.folder / "my-correction.md").write_text(
        f"---\nsupersedes: {memo_id.upper()}\n---\nThe user drinks coffee now.\n", encoding="utf-8")
    memos.refresh(store, ContentWordEmbedder())
    result = remember(store, memos, "The user drinks green tea.", supersedes=memo_id)
    assert result.get("conflict") == "stale_target", f"a second successor was installed: {result}"


def test_a_revision_precondition_needs_the_read_scope(serving):
    """CCA SEC-002. Red: 0dd4d135 compares the revision for a caller without the read scope, so
    a right guess installs the correction and `a writer confirmed a guess` fails. Target: the
    `read_facts` check at the top of `AssistantMemos.remember`.
    """
    store, memos = serving
    memo_id, rev = initial(store, memos)
    result = memos.remember(store, ContentWordEmbedder(), "The user drinks coffee.", supersedes=memo_id,
                            expected_revision=rev, read_facts=False)
    assert result.get("conflict") == "revision_requires_read", f"a writer confirmed a guess: {result}"
    assert len(list(memos.folder.glob("*.md"))) == 1


def test_a_retry_is_not_made_stale_by_its_own_indexed_memo(serving, monkeypatch):
    """CCA STAKES-001 refinement. A correction published and indexed whose journal update failed
    stays prepared; with its file then removed by hand, its retry must republish rather than be
    refused by its own rows. Red: the mutation of `_indexed_successor` that ignores `own` refuses
    it as stale_target, so `the retry was refused by its own memo` fails. Target: the `own`
    exclusion in `AssistantMemos._indexed_successor`.
    """
    from recall.lite import memo_requests
    store, memos = serving
    target, _ = initial(store, memos)
    save = memo_requests._save
    def final_save_fails(path, ledger, **kwargs):
        if ledger.get("requests", {}).get("fix-1", {}).get("state") == "written":
            raise OSError("injected final journal save failure")
        return save(path, ledger, **kwargs)
    monkeypatch.setattr(memo_requests, "_save", final_save_fails)
    with pytest.raises(OSError, match="final journal save"):
        remember(store, memos, "The user drinks coffee.", supersedes=target, request_id="fix-1")
    monkeypatch.setattr(memo_requests, "_save", save)
    memos.refresh(store, ContentWordEmbedder())
    entry = json.loads(memos.ledger_path.read_text(encoding="utf-8"))["requests"]["fix-1"]
    memos.path_of(entry["memo_id"]).unlink()
    result = remember(store, memos, "The user drinks coffee.", supersedes=target, request_id="fix-1")
    assert result.get("memo_id") == entry["memo_id"], f"the retry was refused by its own memo: {result}"


def test_a_persons_file_under_the_reserved_name_still_makes_the_target_stale(serving, monkeypatch):
    """CCA STAKES-001 refinement, the other side. A person's file under an interrupted correction's
    reserved name that supersedes the target (in another case, which the folder scan misses) is a
    successor, not the request's own memo. Red: the mutation passing `own=memo_id` whatever holds
    the reserved name excludes it, so the retry installs a second successor and `the person's
    successor was ignored` fails. Target: the `own=` argument on write_memo's prepared-retry path.
    """
    store, memos = serving
    target, _ = initial(store, memos)
    from recall.lite import memo_requests
    create = memo_requests._create
    def interrupted(path, body):
        raise OSError("injected interruption during memo publication")
    monkeypatch.setattr(memo_requests, "_create", interrupted)
    with pytest.raises(OSError, match="during memo publication"):
        remember(store, memos, "The user drinks coffee.", supersedes=target, request_id="fix-2")
    monkeypatch.setattr(memo_requests, "_create", create)
    reserved = json.loads(memos.ledger_path.read_text(encoding="utf-8"))["requests"]["fix-2"]["memo_id"]
    memos.path_of(reserved).write_text(
        f"---\nsupersedes: {target.upper()}\n---\nThe user drinks water.\n", encoding="utf-8")
    memos.refresh(store, ContentWordEmbedder())
    result = remember(store, memos, "The user drinks coffee.", supersedes=target, request_id="fix-2")
    assert result.get("conflict") == "stale_target", f"the person's successor was ignored: {result}"
