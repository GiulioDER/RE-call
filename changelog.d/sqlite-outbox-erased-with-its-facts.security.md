* On a lite store, erasing facts (`recall_forget`, `recall_withdraw`, `recall provenance erase`) now
  also drops the queued deliveries of the erased events from a `SQLiteMaterializationOutbox` kept in
  the store's own file, and that outbox refuses an event read before the erase. It kept the fact
  values and the evidence text, and the next delivery sent them, after an erase reported success.
  Call `MaterializationRecovery.reconcile(ledger.events)` to queue the redacted events. On a store
  erased by 0.18.0 or earlier, repeat any earlier forget to drop what it left queued. Do not run the
  tenant erase only for this, because it erases every fact value of the tenant for good. Once a
  redaction of the tenant was recorded, or on a tenant erase, a queued event that belongs to a ledger in another
  file is dropped too. An outbox in a file of its own is not reached. A delivery pass that meets an
  event erased since it began now skips it, on PostgreSQL too, where it used to stop: see [the
  guide](docs/PROVENANCE_CONTROLLER.md#forgetting-erases-fact-values).
