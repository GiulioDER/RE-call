* On PostgreSQL, `recall_sum_receipt_items` no longer fails on an eligible receipt when
  `RECALL_DECISION_LEDGER=1` is set or the tenant is listed in `RECALL_QUERY_REVIEW_TENANTS`, and the
  search it makes is now recorded. The tool writes the audit row after the read snapshot closes.
  The evidence and completeness checks still see the same receipt if erasure commits mid-request.
