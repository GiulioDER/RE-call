* On PostgreSQL, erasing facts (`recall_forget`, `recall_withdraw`, `recall provenance erase`) now also
  clears the error text of a failed delivery in `recall_fact_materialization_outbox`. That text may
  quote the fact value, and an erase reported success while it stayed. An error an earlier erase
  left is cleared by the tenant's next forget that erases something, or by
  `recall provenance erase --yes`, which also erases every fact value of the tenant for good. To remove
  it at once and keep the facts, set `last_error` to NULL in the tenant's outbox rows. Run
  `SELECT set_config('recall.tenant_id', '<tenant>', false);` in the same session first:
  the table forces row level security, so without the tenant setting the UPDATE matches no rows and
  reports nothing.
