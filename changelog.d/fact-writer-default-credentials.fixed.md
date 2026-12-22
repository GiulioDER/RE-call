* Fact writes, retractions, redactions and reading current facts (`recall_current_facts`) now
  refuse a `RECALL_FACT_WRITE_DSN` that points the published `recall:recall` credentials at a
  non-local host, before connecting, as the server already refuses such a serving DSN. A forget
  then stops with nothing deleted, and an index of the legacy PostgreSQL table that prunes a memo
  or makes one lose chunks stops with the rows kept. Set a real password, or
  `RECALL_ALLOW_INSECURE_DSN=1` on a private network where you accept the risk.
