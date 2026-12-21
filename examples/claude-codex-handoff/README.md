# Claude Code to Codex memory handoff

Save a decision in Claude Code and retrieve it with its source in a fresh Codex session.
Both clients use the same local RE-call Lite store.

## Set up the demo

1. From this checkout, write the [40 fictional notes](seed_notes.json) into a new demo project.

   ```sh
   python examples/claude-codex-handoff/seed_notes.py ../recall-handoff-demo/notes
   cd ../recall-handoff-demo
   git init
   ```

2. Open each CLI once to initialize its local configuration. Install
   [RE-call Lite](../../docs/LITE.md) and run this from the demo project.

   ```sh
   recall --embedder fastembed setup --lite --memory ./notes
   ```

3. Run `claude mcp list` and `codex mcp list` in the project. Verify that both RE-call
   registrations use the same SQLite database and absolute notes path. Create a
   `handoffs` directory inside the indexed notes folder. In the Claude Code project's
   RE-call MCP registration, add `RECALL_ASSISTANT_MEMOS` to the server's environment
   with the absolute path to that directory. Restart Claude Code in the project.
   The [shared-memory guide](https://re-call.dev/shared-claude-code-codex-memory.html#setup)
   shows where to add the setting.

## 1. Save in Claude Code

```text
Use recall_remember to save this project decision: For the Juniper demo, run make staging-audit before staging. The audit report is artifacts/juniper-staging-audit.json.
```

Approve the write if asked and keep the returned memo ID.

## 2. Retrieve in a fresh Codex session

Open a new Codex session in the same project and paste this prompt.

```text
Use recall_evidence and give the source memo. For the Juniper demo, what command runs the staging audit and where is its report?
```

Check the MCP result for `make staging-audit`, the report path
`artifacts/juniper-staging-audit.json`, and the same memo ID Claude Code returned.
The test returned `note-0001`. The ID depends on what the store already holds.

To reproduce the control, use the Codex prompt in a separate session before the Claude Code
save. In the test, the earlier lookup returned neither the command nor the report path.

## What was tested

The handoff ran on 20 December 2026 with Claude Code 2.1.323, Codex CLI 0.167.2, and
RE-call 0.18.0. Scripted model responses directed the real CLI clients to call
`recall_remember` and `recall_evidence`. The test verified the database write and the
source returned in a separate thread.

The [unscripted CLI handoff](../../docs/results/claude-codex-unscripted-handoff/README.md)
records a separate run with real provider responses, exact prompts, CLI token counts, and
sanitized MCP traces.
