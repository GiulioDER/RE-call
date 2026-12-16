* On PostgreSQL, forgetting or withdrawing a memo that no fact rests on, and a `generation gc` that
  retracts nothing, now read the tenant's fact history once instead of twice in that step. They hold
  the lock every fact application waits for, so on a long history the second read delayed those too.
