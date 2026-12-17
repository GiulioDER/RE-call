* `recall_forget` and `recall_withdraw` that give up waiting for the tenant's fact applications or
  another erasure now answer `erasure_lock_busy` and release the idempotency key, so the same call
  can be sent again. They answered a bare tool error and kept the key, although nothing was deleted.
* `recall provenance erase --yes` on PostgreSQL waits for running fact applications, as a forget
  does. A fact applied during the erase could keep its value.
* A command that PostgreSQL stops at a lock or statement time limit says so and suggests a retry,
  where it told the user to check the database configuration.
* The help of `recall provenance rebuild` says that a rebuild can correct wrong answers, when an
  older build filed a row wrongly.
