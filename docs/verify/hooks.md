# Claude Code and Codex hooks

The Claude Code and Codex hooks: prompt-time and write-time memory, auditor briefs, hosted sync, and session close.

## Reach it

A client runs `recall-hooks <event>` (or `recall-codex-hooks`) from the hook entries the plugin installs.

The local hook brief leads with applicable accepted lessons, then bugs at exact or changed
symbols, followed by file-level history. A lesson that is superseded, may be superseded or is
outside its validity window follows the bugs. The hook keeps this order even when the prompt names files.
The standalone local whole-file brief (`python -m cca_checks bugs brief --files <path>`) sorts bugs
by severity before recency within each match level. In either scope, the brief reports how many
lessons the shared three-lesson cap omitted and flags whether any of those omissions had unclear
supersession. The notice fits within the existing text budget. A separate notice counts selected
lines omitted by the size cap.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m pytest -q tests/test_hooks*.py tests/test_recall_hooks*.py tests/test_auditor*.py tests/test_hosted*.py tests/test_prompt_time*.py tests/test_write_time*.py tests/test_general_knowledge*.py tests/test_memory_refresh.py tests/test_pr530_hook_payload.py tests/test_pr538_relay_safety.py tests/test_pr579_*.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- A hook returns 0 whatever happens, so a broken hook is silent in the client; the tests are where it shows.
- The write-time hook prints a memo's scope as a `Scope:` line above its text. The two tests that read it from a store, in `tests/test_write_time_legacy_store.py`, skip without `RECALL_TEST_DSN`.
