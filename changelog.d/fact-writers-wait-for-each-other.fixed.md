* A PostgreSQL fact writer waits up to 300 seconds for the writer ahead of it. The statement timeout used
  to end that wait. So a forget that met a rebuild of the current facts longer than 60 seconds deleted the
  memo, kept its fact values and reported `facts_redacted: -1`; a forget's retraction, an application or an
  outbox enqueue gave up after 15 seconds. `RECALL_STATEMENT_TIMEOUT_MS` still limits each statement's own
  work.
