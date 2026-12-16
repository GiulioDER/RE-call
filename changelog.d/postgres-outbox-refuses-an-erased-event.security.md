* On PostgreSQL, `recall_fact_materialization_outbox` now refuses an event read before facts were erased
  (`recall_forget`, `recall_withdraw`, `recall provenance erase`) with a `ValueError`. Such an event, for
  example one passed to `MaterializationRecovery.reconcile`, put the erased value back in the outbox and
  it was delivered. Read `ledger.events` again and repeat the call.
