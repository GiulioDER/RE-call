# Approval of agent-written supersession

A `supersedes:` declaration that arrives through the MCP tools `recall_ingest` or `recall_index` is stored and held for a person's approval, within the limits in [the security model](../SECURITY_MODEL.md). Until then both memories are served, and the answer names the pair.

## Reach it

Write a note that declares `supersedes: <an indexed memo>` and send it through `recall_ingest`, or save it under `RECALL_INDEX_ROOT` and call `recall_index`. The receipt says a declaration waits, and the next `recall_search` lists the pair in `held_supersessions`.

A trusted local stdio client with form support can relay the person's answer to the `recall_approve_supersession` dialog. With HTTP or a client without forms, the operator uses the CLI against the same corpus. Use the deployment's operator connection and route settings. Set `--tenant` from `operator_context.tenant` and, when `operator_context.table` is present, set `--table` from that field. Run `recall supersession list` to see each declaration, what it would replace, and its full revision. After reviewing one declaration, run `recall supersession approve <source> --revision <revision>` with the same store settings and the full revision shown for that source. This works on Lite, on a PostgreSQL table and on generation stores.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_supersession_hold.py tests/test_supersession_policy.py tests/test_supersession_route_change.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim. The PostgreSQL cases skip without `RECALL_TEST_DSN`: a run that skipped them proves Lite only.

## Gotchas

- Under a source policy, `recall supersession list` shows only what the operator described by `RECALL_PRINCIPAL`, `RECALL_CLEARANCE`, and `RECALL_EGRESS_ALLOWED=1` for a rule that sets `allow_egress`, may read. Set `RECALL_EGRESS_ALLOWED` for `recall supersession list` and `approve` only: it also lets other commands send text the policy covers to hosted models. A reference that does not give the target's own folder is offered only to a caller the policy lets read every source its rules name. Otherwise, if the target is in a folder, write the reference with that folder and index the note again through `recall_index` or `recall_ingest`, so that it is held for review. A declaration indexed under an earlier policy appears after the source is indexed again; on a generation store, if the note's text has not changed, only once the new generation is promoted.
- A note written straight into the memory folder is not held when the folder refresh or `recall index` first picks it up. That is the documented limit, and one test records it (`docs/SECURITY_MODEL.md`).
- The first `recall_index` of a folder of your own notes holds every declaration in it. In a terminal, `recall supersession approve --all` displays the batch and asks you to confirm those exact revisions. Pass source names to `approve` without `--revision` to review only those declarations in the terminal. Running `recall index` later leaves an existing hold in place while the note keeps its path and its declaration.
- Declarations indexed before this feature stay in effect. For a staged upload on a PostgreSQL v1 generation store, that lasts while its text is unchanged: an edit is held like any other.
- If a declaration changes after review, approval of that revision is refused. List the declarations again and review the new revision. For staged uploads on PostgreSQL v1 generation stores, an edit also holds that revision's declaration when its targets are unchanged. The PostgreSQL cases cover approval before the build, during validation, and while the edited revision is ready.
- The PostgreSQL cases check that a rebuild holds a declaration with a malformed approval stamp and keeps a genuinely unstamped legacy declaration in effect while its text stays the same. They also check that a restored upload cannot inherit approval from an older ready generation and that approval during validation or while ready releases only the reviewed targets.
- A "no" in the dialog leaves the declaration held. Remove the line, or delete the file and forget the note, to stop it being listed. If you forget the note but leave the file in its folder, a later `recall index` or folder refresh can put the declaration into effect ([the security model](../SECURITY_MODEL.md) says when).
- An uploaded memo whose write-time proposal a person accepts (`recall_decide_supersession`) gets its `supersedes:` line written, and that line is then held like any other upload's: approve it too.
