* The error for events missing from the fact ledger gives their number. It listed their ids, and an
  id from before an erasure is a hash of the erased value.
* `ControlPlane` refuses a `statement_timeout_ms` below 1. PostgreSQL reads 0 as no timeout.
