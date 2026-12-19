* `recall generation promote` and `rollback` record what the activation changed: which memos were
  added, removed, changed state (for example `current` to `superseded`, or expired since the last
  activation) or changed content. The counts are printed, and one `generation_state_changes` event
  goes to the audit table, with ids and states but no memo name or text. See `docs/GENERATIONS.md`.
