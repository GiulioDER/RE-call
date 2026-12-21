# Juniper live handoff evidence

I ran a Claude Code to Codex handoff on December 20, 2026 using the fictional Juniper
project and unscripted provider responses. The comparison used one control turn and one RE-call turn
per CLI. Claude Code ran Sonnet 4.6 at low effort. Codex ran GPT-6.2 Sol at low
effort, with built-in memory and project instructions disabled for this trial.
The prompts limited persistence and lookup to the shared memory tool. A shared
Markdown file is a separate comparison.

| CLI | Control input | RE-call input | Control output | RE-call output |
|---|---:|---:|---:|---:|
| Claude Code | 495 | 10,298 | 49 | 349 |
| Codex | 60,797 | 71,566 | 145 | 237 |

These are CLI-reported whole-turn token counts. Claude input sums ordinary input,
cache writes, and cache reads. Codex reports total input inclusive of cache reads
and writes. See `usage.json` for the supplied cache breakdowns, exact model
answers, and fields reported by each CLI. The counters cover the whole turn,
including native model context. They supply no separate token counts for the
prompts, tool schemas, or individual tool results.

- [Prompts and context](prompts-and-context.json) contains the exact user prompts and the extra Claude system prompt.
- The [Claude control](cli/control-claude.jsonl), [Claude with RE-call](cli/enabled-claude-retry.jsonl), [Codex control](cli/control-codex.jsonl), and [Codex with RE-call](cli/enabled-codex.jsonl) capture selected CLI events from the four completed turns. I omitted session identifiers, machine paths, account metadata, and internal thinking text.
- The [Claude MCP trace](mcp/mcp-claude.jsonl) and [Codex MCP trace](mcp/mcp-codex.jsonl) contain the tool listings, calls, and results exchanged with the enabled clients. The Codex configuration exposed only `recall_search` and `recall_evidence`. The server catalog records what crossed MCP, and the CLI can filter it before presenting tools to the model. I omitted transport metadata and unrelated events.
- The [cited memo](cited-memo.json) contains the exact save arguments, the full evidence item, and Codex's final citation to `decision-0001`. Claude called `recall_remember`. Fresh Codex called `recall_search` and `recall_evidence`.

## What happens when the decision changes

The live handoff measured a single save and retrieval. The separate
[replacement trace](../../../examples/agentic-memory-decision-replacement/tool-calls.json)
records the transition. A replacement memo
explicitly names the earlier memo with `supersedes` and supplies the revision it
expects to replace. After the write, current evidence cites `note-0002` and
`make staging-verify`. Search keeps `note-0001` visible with the `superseded`
verdict, and it is excluded from current evidence. The two runs use independent
memo IDs.

[Replacement test and replay steps](../../../examples/agentic-memory-decision-replacement/README.md)
