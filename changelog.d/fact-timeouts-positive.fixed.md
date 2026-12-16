* `PostgresCurrentFacts`, `PostgresFactRedactor` and `PostgresObservationStore` refuse a
  `statement_timeout_ms` below 1, as the fact ledger does. PostgreSQL reads 0 as no timeout.
