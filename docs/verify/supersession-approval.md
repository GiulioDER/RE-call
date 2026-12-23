# Approval of agent-written supersession

A `supersedes:` declaration that arrives through the MCP tools `recall_ingest` or `recall_index` is stored and has no effect until a person approves it. Until then both memories are served, and the answer names the pair.

## Reach it

Write a note that declares `supersedes: <an indexed memo>` and send it through `recall_ingest`, or save it under `RECALL_INDEX_ROOT` and call `recall_index`. The receipt says a declaration waits, and the next `recall_search` lists the pair in `held_supersessions`. A person then runs `recall supersession list` and `recall supersession approve <source>`, or answers the dialog the agent opens with `recall_approve_supersession`. It works on Lite, on a PostgreSQL table and on generation stores.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_supersession_hold.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim. The PostgreSQL cases skip without `RECALL_TEST_DSN`: a run that skipped them proves Lite only.

## Gotchas

- A note written straight into the memory folder is not held when the folder refresh or `recall index` picks it up. That is the documented limit, and one test records it (`docs/SECURITY_MODEL.md`).
- The first `recall_index` of a folder of your own notes holds every declaration in it. Approve them with `recall supersession approve --all`, or index the folder with `recall index`.
- Declarations indexed before this feature stay in effect.
- An approval is refused when the note's text changed after it was listed. List again and approve the new text.
- A "no" in the dialog leaves the declaration held. Remove the line, or forget the note, to stop it being listed.
- An uploaded memo whose write-time proposal a person accepts (`recall_decide_supersession`) gets its `supersedes:` line written, and that line is then held like any other upload's: approve it too.
