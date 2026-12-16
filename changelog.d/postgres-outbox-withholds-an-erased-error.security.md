* On PostgreSQL, a delivery that fails after an erase no longer writes the erased text back. When two
  memos support a fact and one is forgotten while the event is being delivered, the materializer still
  holds that memo's evidence card, and an error quoting it was recorded in `last_error` of
  `recall_fact_materialization_outbox` after the erase had cleared that column. The erase now leaves a
  fixed note there for an event in delivery, and the failed delivery keeps the note. The next attempt
  records its own error as usual. No migration is needed. Errors recorded this way by an earlier version
  stay, and a later forget does not clear them: set `last_error` to NULL in the tenant's rows, as
  described for failed deliveries in this section.
