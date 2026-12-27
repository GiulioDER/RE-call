# Forget requests in a conversation

When a user says in a stored conversation that something should be forgotten, the memories they mean are hidden
at once and stay hidden until a person erases them or shows them again.

**Sub-features:**

- `scan`: finds the user's requests in one conversation and, with `--yes`, hides what they name.
- `list`, `confirm`, `dismiss`: a person sees the waiting requests and decides each one.
- `recall_request_forget`: the MCP tool that asks the person in the client's dialog.
- The note: an answer says that something related to the question was asked to be forgotten.
- The prompt hook's pointer to the tool.

## Reach it

Set `RECALL_FORGET_REQUESTS=1`. Then call `recall.forget_requests.scan_conversation` from the application that
stores the conversation, or run `recall forget-requests scan <file.json>`. In an MCP client the agent calls
`recall_request_forget`.

## Drive it

Run from the checkout root; the block exits 0 when the feature works. Its lite tests certify their own store, so
they drive the real search, command, tool and hook; the PostgreSQL ones need the checkout's own database.

```verify
python -m pytest -q tests/test_forget_requests.py tests/test_forget_requests_surfaces.py tests/test_forget_requests_postgres.py tests/test_forget_request_rules.py tests/test_hidden_sources.py tests/test_hidden_sources_derived.py
```

By hand, on a store whose calibration is certified:

- **Preview.** `recall forget-requests scan talk.json` says `would hide` and ends with `DRY RUN`; a search still
  lists the memory.
- **Hide.** Add `--yes`. The same search no longer lists it, and its advice carries the note.
- **Decide.** `recall forget-requests list` shows the id. `confirm <id>` prints the memories; `confirm <id> --yes`
  erases them, and `recall forget <memory>` then reports `not found`. `dismiss <id> --yes` on another request
  brings its memories back into search.

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- The default embedder of `control_recall.py` never certifies, so there `scan` reports that the memory has no
  certified trust cutoff and hides nothing. That is the feature working.
- A request matches words, not meaning: "forget my address" does not find "I live at 12 Elm Street".
- `recall index` does not look for requests, whatever a file says.
- The prompt hook leaves hidden memo files out only when the requests are in a lite store.
- Unsetting `RECALL_FORGET_REQUESTS` does not show hidden memories. Dismiss the request.
- A confirmed memory whose file is still in the folder follows the rules of [forget](forget.md).
