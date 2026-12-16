* A finished fact delivery stays finished. The in memory and PostgreSQL materialization outboxes kept
  the lease token after a delivery was marked, so the same worker could turn `applied` back into
  `failed` and the event was delivered again. Marking a delivery now ends its lease, as it already did
  on SQLite, and a second mark with that token is refused as a lost lease.
