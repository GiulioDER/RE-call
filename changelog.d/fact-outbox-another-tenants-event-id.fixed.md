* The PostgreSQL materialization outbox now refuses an event id that another tenant's queued event
  holds, as the SQLite one did and the guide says, and one that a concurrent writer of the same
  tenant has just used for a different event. It reported the event as queued and dropped it, so it
  was never delivered. `enqueue` raises the same `ValueError` as for a changed event under a stored
  id, without naming the other tenant, and a fact application whose event cannot be queued is
  refused with `LEDGER_UNAVAILABLE` and asserts nothing. The ledger's own event ids hash the tenant
  and the application, so this concerns ids given by a caller.
