# Reliable corrections through the assistant surface

The existing `recall_remember` tool accepts three optional parameters. Calls that omit them retain
the exact legacy `{memo_id}` success reply and raising refresh failures. One check is new for them
too: a `supersedes` target that is not an assistant memo is refused (`no memo ...`), one whose file
is gone returns `target_missing`, and one that already has a successor returns `stale_target`, on
legacy calls as on guarded ones. A completed request, or an interrupted one whose memo is
already in place, can replay without rechecking the supersession target.

* `request_id`: an opaque string with at least one non-whitespace character and at most 128 code
  points; over MCP an empty string means no `request_id`. Reuse it only for the same
  text, fact, kind, dates, scope, supersession target and revision precondition. The memo folder journals
  its reserved memo id and request hash before publication. On POSIX, the reserved memo is
  published after its journal directory sync succeeds. If the sync fails, the same request can
  retry publication. A retry finishes the original write and refreshes that memo instead of
  allocating another one. Reusing an id for different intent
  returns `conflict="request_mismatch"`. After an upgrade that tightens the validity grammar
  or the form of a scope, a matching retry
  returns a receipt for the same memo id and revision when its published bytes are still on
  disk. The receipt reports the current indexing and calibration status. Publishing a memo
  requires dates the current reader accepts and a scope that does not open with an exception
  ([Memo scope](API.md#memo-scope)). Request metadata contains hashes and ids, never
  memo text.
* `expected_revision`: the lowercase SHA-256 digest of the indexed memo representation. Pass it
  together with `supersedes`. Search hits, including the compact assistant view, carry `revision`
  from the indexed source's content hash, never a fresh filesystem read beside stale search text.
  Sources without an indexed content hash report null. A changed target returns
  `conflict="revision_mismatch"` before writing anything.
  Markdown uses the existing index normalization: one leading UTF-8 BOM and NUL characters are
  removed, and CRLF/CR newlines become LF. Representation-only changes do not change this revision.
* `include_receipt`: request a detailed reply without an idempotency key. A request id or revision
  precondition also enables receipts automatically.

A refusal writes nothing. A malformed `request_id` or `expected_revision`, and a target that is not
an assistant memo, reply `{"refused": "<reason>"}`; a refused precondition replies
`{"refused": "<reason>", "conflict": "<code>"}` with one of these codes:

| `conflict` | When |
|---|---|
| `request_mismatch` | the `request_id` was used for other text, fact, kind, dates, scope, target or precondition |
| `revision_without_target` | `expected_revision` without `supersedes` |
| `revision_requires_read` | `expected_revision` from a caller without the read scope |
| `target_missing` | the target's file is gone |
| `revision_mismatch` | the target changed since its revision was read, or can no longer be read as UTF-8 |
| `stale_target` | a document already supersedes the target |
| `memo_missing` | the request's memo was forgotten, or removed after it was written |
| `memo_changed` | the request's memo was edited after it was written, or left incomplete by a crash |

```json
{
  "memo_id": "pref-0043",
  "receipt": {
    "revision": "<SHA-256 of the indexed memo representation>",
    "supersedes": "pref-0042",
    "write_state": "written",
    "replayed": false,
    "index_state": "indexed",
    "calibration_status": "certified",
    "retrieval_ready": true
  }
}
```

| Receipt field | Values |
|---|---|
| `revision` | the SHA-256 of the memo as the index normalizes it |
| `supersedes` | the target memo id, or null |
| `write_state` | `written` |
| `replayed` | true when `request_id` matched a journalled request (completed, or interrupted and finished by this call) |
| `index_state` | `indexed`, or `failed` when the refresh raised or the indexed hash differs from `revision` (the second case sets no `error_type` from indexing) |
| `calibration_status` | the store's calibration status (lite reports `certified`, `uncertified`, `stale` or `missing`), or `unavailable` |
| `retrieval_ready` | `index_state` is `indexed` and the calibration is `certified` |
| `error_type` | the exception type a fail-closed step caught, never its message |
| `fact_key` | for a memo stating a `fact`, as `docs/API.md` describes under `recall_remember` |

`retrieval_ready` describes indexing plus the store's calibration readiness. It does not establish
that this memo answers a query, is currently valid, or passes that query's other trust checks.
Every read still passes through trusted search. A small store can report a written, indexed memo
while its calibration is missing and `retrieval_ready` is false. This adds no onboarding mode.

A failed refresh on a receipt-enabled call returns the persisted memo id with
`index_state="failed"`, unavailable calibration readiness, and an exception type without its
message. Retry with the same request id to finish indexing. A failure to inspect calibration
preserves successful indexing and reports unavailable readiness. Persistence failures still raise.

The request journal lives in the folder's `.recall-authors.json` (ledger version 2). A release of
RE-call older than the journal that writes a memo into the same folder rewrites that file without
it, so a later retry of a request it dropped can publish a second memo, or recreate one that was
forgotten. Keep one release writing a memo folder. A ledger newer than this release reads is
refused rather than rewritten.

Only an existing assistant-authored memo can be a correction target: one of the writer's folder,
by its memo id, or one of another assistant's memo folder under the same index root (each agent
with a folder of its own), by the id search names it by (`agent-b/note-0001`), whose authorship
that folder's ledger decides. The memo names its target by the target's path under the index root,
since a bare `note-0001.md` matches every folder's `note-0001`. `recall_forget_memo` still forgets
only the writer's own folder's memos. A memo that already has a successor is refused as
`stale_target`, including on legacy calls: any memo of the writer's folder or the target's that
names it in `supersedes`, whoever wrote it, and any indexed document under the index root that the store
resolves as its successor (case and markdown extension aside, a forgotten successor included).
`expected_revision` needs the read scope: from a caller without it, comparing it with the target
would confirm guesses of a memo the caller may not read, so it is refused as
`revision_requires_read`. The write lane checks this
before installing a correction, so two clients of the same SQLite file cannot install competing
corrections. Idempotent replays retain the original id even if that memo subsequently acquired a
successor; a replay never removes supersession metadata or makes the old memo current again.

A completed request's edited or removed memo is refused rather than overwritten or recreated.
Replay checks raw bytes independently of the indexed revision, so even a representation-only edit
is protected. Explicit forgetting durably cancels request reservations before it erases anything,
including an interrupted request whose file was published but whose final journal update failed. If
cancellation cannot be saved, forgetting raises before erasing anything and leaves the file present;
if the erasure itself fails, the cancellation is undone. A crash while publishing can leave a staging file (`.recall-memo-*.tmp`) beside the memos;
the next write or forget under the write lane removes it. A memo that was published but never
indexed (a crash after publication with no refresh since) is forgotten the same way, unless another
stored memory has its name or its text, or the source policy does not let the caller erase it.
A prepared request without a published
memo can finish after rechecking correction preconditions; use explicit forgetting for deletion, since
a direct filesystem deletion in that interrupted state cannot be distinguished from non-publication.
Forgetting a memo under the id a still-unpublished request reserved cancels that request too: a
retry then returns `memo_missing` instead of publishing. Erasure wins on purpose, because letting the
retry go ahead by comparing bytes would let an edited copy of a forgotten memo be published again.
The authorship ledger retains reservations and request identities when legacy calls write new memos.

Forgetting also drops every hash the journal derived from the memo's bytes, since an unsalted hash of a
short value in a known template can be reversed by enumeration. The memo's own requests keep only their
memo id, state and time, and every retry of one is refused as `memo_missing`, whatever its text. A
correction that named the memo as its target loses the hash of its revision precondition and keeps a hash
of its own content: its retry is still replayed when the reply was lost, and an unfinished one is refused
as `target_missing`.

The same erasure follows a memo that leaves the index any other way: `recall forget` and the
`recall_forget` tool erase the hashes of every memo they forget, whether or not its file is still on
disk, and the next index (the server's refresh, `recall lite refresh`, `recall index`) that prunes a
memo deleted by hand erases them before it deletes the rows. A memo deleted by hand that was never
indexed is not pruned, so its hashes stay until it is forgotten by name. A PostgreSQL generation store
is the exception for a memo stored under its `file://` address: its hashes go only when `recall_forget` or
`recall_withdraw` erases it by its id or its path, or `recall_forget_memo` by its id, while its file is on
disk. They stay when the file was
deleted by hand first, and when the memo is erased by its `file://` address, as `recall forget` and
`recall withdraw` do in a terminal.

A reservation is not authorship. The ledger records the assistant as author only once its file
exists, so a file somebody else puts in the folder under a reserved name is never claimed: the
write, or the retry of an interrupted one, moves to the next free id and leaves that file alone.
Two cases are the exception, because they cannot be told apart from the request's own interrupted
publication: a file whose bytes are exactly the memo is taken as that memo, and a file holding only
the start of it (an exclusive create cut short) refuses the retry as `memo_changed` rather than
leave a second, partial copy; delete that partial file and the same retry finishes the memo under
its reserved id.
A memo is published with a hard link where the filesystem has them, and with an exclusive create
otherwise (FAT32 and exFAT, many network shares); neither replaces an existing file. A memo of the
folder that cannot be read, or is not UTF-8, does not block a correction; one that declares a
successor in another ASCII-compatible encoding (Latin-1, say) still counts, while a UTF-16 file is
not read for one.

The request journal is bounded. A prepared request is kept until it completes or is forgotten. A
completed or cancelled request is kept for at least 30 days while it is among the newest 1,000;
once a later write prunes it, its request id is treated as new. Retry within that window.

Old memos are retained for historical inspection. This workflow does not infer supersession from
prose or rewrite imported notes. On a lite store, the refresh that indexes a new memo may propose a
predecessor for a person to accept ([LITE.md](LITE.md#supersession-proposals)); it never writes the
edge itself. For those corrections, use the existing `recall_report_stale`
review queue and the dashboard or reviewed rewrite commands. No migration or model call is added.
