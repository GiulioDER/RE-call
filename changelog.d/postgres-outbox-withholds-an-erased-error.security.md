* On PostgreSQL, a delivery that fails after an erase no longer writes the erased text back. When two
  memos support a fact and one is forgotten while the event is being delivered, the materializer still
  holds that memo's evidence card, and an error quoting it was recorded in `last_error` of
  `recall_fact_materialization_outbox` after the erase had cleared that column. The erase now leaves a
  fixed note there for an event a worker has claimed, and a failed delivery keeps the note in place of
  its error. The next attempt records its own error as usual. No migration is needed; restart the
  delivery workers, because one of an earlier version overwrites the note. An error recorded this way
  before stays until an erase rewrites the same event: to remove it, stop the delivery workers and set
  `last_error` to NULL in the tenant's rows, in a session with `recall.tenant_id` set.
