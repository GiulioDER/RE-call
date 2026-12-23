* `recall dashboard` refuses a `--db-dsn-file` that holds the published `recall:recall` credentials
  for a non-local host, before it opens a connection, as most other commands that open a database
  do. It also refuses a DSN that names a connection service (`service=NAME`), whatever its host,
  unless the DSN itself holds both a user and a password other than the published pair, or
  `PGSERVICE` names the same service, in which case the resolved values are checked as above. Set a
  real password, or `RECALL_ALLOW_INSECURE_DSN=1` on a private network where you accept the risk;
  that setting turns off both refusals. The published credentials check does not affect a database
  reached with `--tunnel`, because it is on this machine's address.
