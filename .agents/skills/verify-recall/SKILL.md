---
name: verify-recall
description: Verify changes to RE-call indexing, search, trust, supersession, Lite refresh, forget, or MCP tools through the real CLI and stdio server. Use before reporting that a change to one of those features works.
---

# Verify RE-call

Read [the verification workflow](../../../.claude/skills/verify-recall/SKILL.md) and the applicable recipe in its feature index. From the repository root, use the existing control CLI to drive the feature on a disposable Lite store, capture the resulting state, and retain the evidence when cleaning up.

Use the hashing embedder for offline verification. Its output can prove refusal behavior, ranking, and supersession as described in the recipes. A claim about certified trust requires a certified run.
