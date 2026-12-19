* `recall.declared_keys` now trusts a fact listing only when its `served_state` is `ok`. A caller that
  passed a listing with a missing or an unknown state got a `current` receipt or a memo to supersede,
  as if the listing had been checked. The MCP write path always sets one of the known states, so its
  answers do not change.
