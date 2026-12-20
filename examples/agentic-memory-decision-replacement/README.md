# Agentic memory decision replacement

Save a decision, replace it explicitly, then ask a question the notes leave open.
[Tool calls and results](tool-calls.json) contains the seven exact MCP requests from the test and
the returned fields that show the memo IDs, revision, verdicts, and evidence. The run used RE-call
0.18.0, three MCP connections, and one local SQLite store with 40 fictional seed notes.

For the same staging question on another MCP server, see the
[MemorySync comparison and raw results](memorysync-comparison/README.md).

## Reproduce the sequence

1. Use the [handoff fixture setup](../claude-codex-handoff/README.md#set-up-the-demo) to seed a
   disposable project, connect its Lite store over MCP, and enable the `handoffs` memo folder.
2. Run calls 1 through 3 in [tool-calls.json](tool-calls.json). The first call saves the decision.
   The evidence lookup names its source. The search returns the original memo's `revision`.
3. Reconnect to the same store for call 4. Set `supersedes` to the memo ID from call 1 and
   `expected_revision` to that memo's revision from call 3. Use your run's values.
4. Reconnect again and run calls 5 through 7. Call 5 repeats the first evidence query. Call 6 checks
   how search labels both memos. Call 7 asks who approved the audit.

## Observed results

| Check | Result |
| --- | --- |
| Lookup after the original save | `note-0001` supplied `make staging-audit` and `artifacts/juniper-staging-audit.json`. |
| Same lookup after the replacement | Current evidence cited `note-0002` for `make staging-verify` and `artifacts/juniper-staging-verify.json`. |
| Search after the replacement | Search showed `note-0002` with verdict `ok` and marked `note-0001` as `superseded`. The original memo stayed on disk. |
| Approval lookup | The tool returned `decision: answer` and the audit memo `note-0002`. The memo names the command and report path. The approver remains unknown. |

In this run, `query_support.status` was `not_checked` for the approval lookup. Read the
returned note before making a claim about a specific detail. [The Why RE-call guide](https://re-call.dev/why.html#tested-agentic-memory)
shows this example in context.
