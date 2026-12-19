* `recall provenance erase --yes` now also erases the observations that measured a value it erases, on
  PostgreSQL and on a lite store. Before, such a value stayed readable in `recall_fact_observations`,
  which no command could rewrite. The observation's value and the hash of the probe's output are
  removed, and the report and its preview count them as `observations_redacted`. An erased observation
  keeps refusing every claim of its key that holds at the instant it was observed, the true value
  included, until it expires or `recall observations remove` takes it back, so a value it had refuted
  does not return. `recall forget` and `recall_withdraw` leave observations alone. A value that an
  earlier erase, a forget or a withdrawal already took out of the ledger can stay in an observation,
  and repeating the erase does not remove it: see the upgrade notes.
