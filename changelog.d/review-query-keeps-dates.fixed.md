* Review mode of the decision ledger no longer reads the date and hour of `what changed on
  2026-12-12 10:30` as a phone number. That query is now recorded whole with status `complete`, so it
  reaches the review queue; before, its date and hour were redacted and the queue left it out.
  `1985-03-12-1234` is still redacted, as one longer number. `+45 2012-12-12` is now kept, although
  it can be a phone number. Other digit runs, such as a dotted date with its hour, can still be
  redacted, as before.
