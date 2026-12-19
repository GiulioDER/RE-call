* Review mode of the decision ledger no longer reads a date as part of a phone number. A query such
  as `what changed on 2026-12-12 10:30` is now recorded whole with status `complete`, so it reaches
  the review queue; before, the date and its hour were redacted and the queue left the query out.
  Text beside a date is screened as if no date stood there. A number written in the form of a date,
  such as `2012-12-12`, is kept as one. Other digit runs, dotted dates included, are redacted as
  before.
