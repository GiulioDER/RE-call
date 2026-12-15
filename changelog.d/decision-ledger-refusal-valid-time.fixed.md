* A decision ledger refusal record now stores `valid_time`, the caller's `now`, as a decision record
  already did. Before, a refused search under `now` without `known_as_of` did not say which instant
  it was judged against, and query review mode recorded it as a `serving_call` with its screened
  query, where the same search answered is a `historical_replay` with the query withheld.
