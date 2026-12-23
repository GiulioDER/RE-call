* When the check of a separate fact writer cannot reach a database, the refusal now names the
  connection that failed, the serving DSN or `RECALL_FACT_WRITE_DSN`, and the class of the error.
  It named `RECALL_FACT_WRITE_DSN` for both, so an unreachable serving database sent the operator to
  the wrong setting. The message still holds no host, user or password.
