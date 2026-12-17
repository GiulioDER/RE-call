* Migration 0042 repairs the PostgreSQL delivery queue after an erase. Run `recall schema apply` before
  serving this version; a server whose database has not reached 0042 refuses to start. Stop every
  process of 0.18.0 or earlier that queues or delivers events first: it can queue or send an erased
  event again. The migration deletes, in each tenant that had an erase, the queued events its ledger no
  longer holds. Then repeat any `recall forget` or `recall provenance erase` that failed. An error that
  0.18.0 or earlier left on a correctly erased event stays: `docs/MIGRATIONS.md` says how to clear it.
