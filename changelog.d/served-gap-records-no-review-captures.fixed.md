* `recall calibration served-gap` no longer records its labelled calibration searches as query
  review captures on a tenant listed in `RECALL_QUERY_REVIEW_TENANTS`. It already turned the
  decision ledger off, but review mode applies even when the ledger is off, so the diagnostic's
  queries were captured as if a user had asked them.
