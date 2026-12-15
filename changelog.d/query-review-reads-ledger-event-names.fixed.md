* `recall query-review` now selects review rows by the event names and the review version the
  decision ledger writes, read from the ledger itself. Before, the command kept its own copy of
  both, so renaming an event or bumping the version would have hidden every new review row from
  `sample` and made `record` refuse it as ineligible.
