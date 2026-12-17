* `MaterializationRecovery.reconcile` works on a database whose time zone is not UTC. The outboxes
  compared the text of an event's `created_at`, so an event read back in another zone was refused as
  a "materialization event collision". They now store the instant in UTC and compare instants, so
  events queued before this release match too.
