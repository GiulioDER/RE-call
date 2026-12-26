* `recall supersession` and the MCP tool `recall_approve_supersession` now work under a source
  policy. Both refused, so a declaration held there could never be approved. They list and approve
  only a declaration whose note, and every memory it would replace, the caller may read under the
  current policy, and do not mention the rest.
* The README and the `keep-memory-current` skills for Claude Code and Codex now say that a
  `supersedes:` declaration written through `recall_ingest` or `recall_index` waits for a person.
