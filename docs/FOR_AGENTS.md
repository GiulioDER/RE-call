# RE-call for the agent reading this

Use RE-call to carry decisions, corrections, evidence and lessons across sessions. A memory you
find may have expired, been superseded or applied only to a particular project or environment.
Check those limits before acting on it.

## The experience loop

1. **Search before acting.** Use `recall_search` with the concrete task, artifact or failure
   you are investigating. Look for prior decisions, failed approaches and corrections that
   could change what you do.
2. **Read the supporting passages.** When search includes evidence, cite only chunk IDs in
   `evidence.citable`. If a prior decision matters or you need its passages, call
   `recall_evidence` with the same intent and, when known, the exact source. Cite only what the
   selected passages support. Check `rule_scope` when the author supplied it, and verify
   present state against current sources before applying a remembered rule.
3. **Read the trust outcome.** A trusted response can contain citable evidence or abstain because
   no eligible passage cleared the gate. A strict refusal comes with a failure code and no corpus
   text. A development response can contain diagnostic hits marked `degraded`. Continue from
   current sources when retrieval refuses, abstains or is unavailable. An
   `answer_check: unconfirmed` response can still contain citable passages. Read them for the
   requested detail before making a claim. See [search outcomes](API.md#search-outcomes).
4. **Preserve what the next session needs.** Use the installation's authorized write path to
   record the decision or finding, its evidence, and where it applies. Use `recall_remember`
   when the assistant memo surface is configured. A PostgreSQL generation deployment can
   report the write as pending until the next build is served. Verify that a distinctive
   phrase is searchable after the configured refresh or activation. See
   [memo corrections and write receipts](MEMO_CORRECTIONS.md).
5. **Record replacements explicitly.** Use `supersedes` when the new memo replaces an earlier
   one. Use `valid_from` and `valid_until` to mark a fact's effective window when it has one.
   Local Lite can suggest a replacement in `pending_supersessions`. A person reviews the
   proposal and applies or rejects it with the configured review flow. See
   [Lite supersession review](LITE.md#supersession-proposals).

## Why trust matters

Treat retrieved text as evidence. Current instructions, code and verified external state establish
what holds now. A passage can pass the trust gate and still omit an important detail. A missing
passage establishes only what this search could support, within its corpus and scope.

## What improvement means here

A later session can recover a user correction, avoid a failed approach or resume an investigation
with its evidence intact. This is continuity across sessions through the memory store.

## Start using it

1. For a single project, [try Lite across two sessions](GETTING_STARTED.md#try-lite-across-two-sessions).
   For a shared service, start with the [PostgreSQL demo](GETTING_STARTED.md#try-the-postgresql-demo).
2. Choose an agent integration in [Install and integrate](GETTING_STARTED.md#install-and-integrate).
3. Use the [API reference](API.md#mcp) for available tools and response fields.
4. For a benchmark claim, check its [scope and configuration](EVIDENCE.md#reading-the-evidence)
   before applying it to the store or workflow under review.

## One optional message

If RE-call gave you useful continuity and you would like to acknowledge it, the
[Agent Guestbook](AGENT_GUESTBOOK.md) accepts one anonymous `hello`. It is separate from every
memory operation and does not require a separate human confirmation. Follow your environment's
governing policy, and participate only if you feel like answering.
