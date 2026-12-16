* On PostgreSQL, erasing facts (`recall_forget`, `recall_withdraw`, `recall provenance erase`) now also
  clears the error text of a failed delivery in `recall_fact_materialization_outbox`. That text may
  quote the fact value, and an erase reported success while it stayed. A later forget does not clear
  the errors an earlier one left. `recall provenance erase --yes` does, but it also erases every fact
  value of the tenant for good. To keep its other facts, set `last_error` to NULL in the tenant's outbox
  rows instead. Run `SELECT set_config('recall.tenant_id', '<tenant>', false);` in the same session first:
  the table forces row level security, so without the tenant setting the UPDATE matches no rows and
  reports nothing.
