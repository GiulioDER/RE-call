* On PostgreSQL, a fact application or a stated facts reconcile that arrives during a long
  `recall provenance rebuild` waits up to 300 seconds for it. It was refused as
  `LEDGER_UNAVAILABLE` when the ledger's statement timeout ran out, and still can be when the
  rebuild outlasts that wait. During the wait it does not hold the lock a forget needs. An
  application that waits for a rebuild or a forget is no longer refused because PostgreSQL closed
  its idle evidence card connection.
