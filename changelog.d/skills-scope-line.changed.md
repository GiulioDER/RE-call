* The `keep-memory-current` and `re-call` skills, in the Claude and Codex plugins, now tell an agent
  when to add a [`scope:` line](docs/API.md#memo-scope) to a memo it writes: when the main rule or
  finding holds only in some place, naming where it applies and the nearest place it might wrongly be
  applied, on one line, and not for a side detail or for status. Whether the extra parameter changes how small models
  write memos has not been measured.
