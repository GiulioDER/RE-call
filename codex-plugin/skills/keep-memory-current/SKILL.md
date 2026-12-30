---
name: keep-memory-current
description: Load this project's memory when you start, and write back what you learned before you stop. Use at the beginning of a work session, when finishing a task or about to end a session, after debugging something non-obvious, after a decision that took argument to reach, and whenever you catch yourself thinking "I should remember this". Also use when a memory turns out to be wrong.
---

# Keep memory current

A memory store is only worth what the next session can find in it. Two moments decide that, and
they are the two this skill is about: what you load when you start, and what you write when you
stop.

The second one decays first and costs the most. A session that solves something hard and ends
without recording it has not saved anyone the hour; it has spent the hour on that project's behalf
and thrown away the receipt.

## When you start

**Read the hub, then search before you act.** The hub is the index file the project loads into
context (commonly `MEMORY.md`); it carries current state and pointers, not the content. Reading it
tells you what exists. It does not tell you what applies.

An index line is a pointer, not the memo. Being able to quote the one-line hook is not having read
the entry, and compression drops scope first — which is the part that decides whether the memo
applies to what you are about to do.

Before acting on anything the project may already have an opinion about, search. The companion
skill `check-memory-before-acting` covers how to phrase that search: search for the **hazard**, not
the task.

## When you stop

Let the client's `SessionEnd` lifecycle run before considering the session closed. The repo-owned
`recall_hooks.mcp_cleanup` implementation closes only this session's MCP transports: Claude uses
`CLAUDE_PID`, while Codex uses its client process identity; transports to a remote host
additionally carry the per-session `RECALL_MCP_SESSION_ID`, with `RECALL_MCP_CLIENT` retained as a
legacy fallback. If you close manually, treat an ownership refusal as a signal to fix the identity
wiring, never as permission to kill by command line or age.

### One fact per memo, with the cost that bought it

A memo that records only the conclusion cannot be retired later. Write the fact, why it is true,
how to apply it, and what it cost to learn — the hour, outage, or wrong release.

If the memo's main rule or finding holds only in some place, add `scope:` to the front matter: where
it applies, and the nearest place someone might wrongly apply it. Say where it applies before any
exception: "Applies in every case except when X", never "Except when X". Keep it on one line of at
most 500 characters, and do not start it with a quote. Leave it out when you know of no limit. Do
not repeat the topic, and do not use it for limits of a side detail or for status.

### Delete what turns out to be wrong

A stale memory is worse than an absent one. Prefer correcting it in place and say that it was
corrected: "This was true until X changed" tells the next reader which direction to distrust.

### Re-index, or the memo is invisible

An unindexed memo is a file, not memory. Re-index it as part of stopping, then verify with a search
for a distinctive phrase from the memo. A row count only says something was written; a search says
the next session can find it.

### When a new memo changes an older one

If you know which memo the new one replaces, declare it: `supersedes: <older memo>` in the new
memo's frontmatter. A declaration written through `recall_ingest` or `recall_index` waits for a
person: until they approve it, both memos are served and searches list the pair under
`held_supersessions`. Tell the person, and call `recall_approve_supersession` if the tool is
available; otherwise ask them to run `recall supersession list`. Never run the approval command
yourself.

If you do not know which memo it replaces, RE-call may propose one: the search after you write lists
it under `pending_supersessions` with evidence from both memos, and the prompt hook can supply the
claim reference. Call `recall_decide_supersession` if the tool is available. The person sees the
evidence and decides in a form dialog. If that path is unavailable, ask the person to run
`recall lite review list` against the same Lite store.

## What good looks like

At the end of a session, answer:

- What did I learn that was not obvious at the start?
- Is it written where the next session will search?
- Did I check, by searching, that it comes back?
- Did I correct anything that was wrong?

If the answer to the first is "nothing", write nothing rather than padding the store.
