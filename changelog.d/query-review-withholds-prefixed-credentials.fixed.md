* Query review mode now withholds a query holding a credential the source policy's `secret`
  rule recognizes: a prefixed name such as `DB_PASSWORD=...`, `AWS_SECRET_ACCESS_KEY=...` or
  `client_secret: ...`, `PGPASSWORD=...`, a JSON password field, an authorization header with a
  known scheme or a token shaped credential, a URL query credential and URL userinfo. Before, the
  ledger kept its own credential pattern, which missed a name with a prefix, so such a query was
  recorded as complete and `query-review sample --include-query` printed it.
