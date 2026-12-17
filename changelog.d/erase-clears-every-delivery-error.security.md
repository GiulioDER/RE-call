* A forget that erases something now clears every delivery error of the tenant in
  `recall_fact_materialization_outbox`, on PostgreSQL and SQLite. It cleared only the errors of the
  events it rewrote, so an error recorded for one event that quoted another event's value kept that
  value. The events stay queued, and their next failure is recorded again. On SQLite, as on PostgreSQL,
  a delivery that fails after an erase made while it ran leaves a fixed note instead of its error. No
  migration is needed; restart the delivery workers, because one of an earlier version overwrites the note.
