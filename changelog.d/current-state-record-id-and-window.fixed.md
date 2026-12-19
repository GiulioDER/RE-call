* A current state record's `state_id` now covers everything the record holds. Two records that
  differed only in validity dates, chunk ids, successors or diagnostics shared one id, so a client
  comparing ids at one `as_of` could miss the change. Ids from `project_current_state`, and from
  `recall_current_state` without a source policy, change once with this release.
* When one chunk of a source has no validity end and another has one, current state now reads the
  source as open ended. It took the dated end, and could report the source `expired`. A missing
  start is read the same way.
