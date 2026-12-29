* `recall supersession` and the MCP tool `recall_approve_supersession` now work under a source
  policy. Both refused, so a declaration held there could never be approved. They list and approve
  only a declaration whose note, and every memory it would replace, the caller may read under the
  current policy, and do not mention the rest. A reference that does not give the
  target's own folder is offered only to a caller the policy lets read every source its rules name.
  Otherwise, if the target is in a folder, write the reference with that folder and index the note
  again through `recall_index` or `recall_ingest`, so that it is held for review.
* Under a source policy, the MCP tool `recall_resolve_reference` matches a reference only among
  the memories the caller may read, and answers `dangling` for one that names a folder when no
  readable memory is at that path. It could answer with a readable memory of the same name in another
  folder. It also judges each memory by its path in the indexed folder, as search does, so it no
  longer answers `dangling` for a readable memory when the policy names relative paths.
* The README and the `keep-memory-current` skills for Claude Code and Codex now say that a
  `supersedes:` declaration written through `recall_ingest` or `recall_index` waits for a person.
* The dialog of `recall_decide_supersession` now asks the question first, then shows what comes from
  the two memories under separate headings, with every line taken from a memory marked `>`. The
  dialog of the new `recall_approve_supersession` has the same form.
