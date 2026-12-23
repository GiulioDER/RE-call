* On PostgreSQL, `recall_sum_receipt_items` no longer fails on an eligible receipt when
  `RECALL_DECISION_LEDGER=1` is set or the tenant is listed in `RECALL_QUERY_REVIEW_TENANTS`, and the
  search it makes is now recorded. The tool ran its search inside a read-only transaction, so the audit
  row was refused and the check that the source is complete then raised. It now pins the index
  generation only, as `recall_search` does.
