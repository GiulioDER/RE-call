* The CLI no longer runs the PostgreSQL credential check on a lite store's `sqlite:///` address.
  The check reads a DSN with libpq's parser, and it let a lite address through only because
  psycopg rejected it with one particular exception class. In a process where psycopg had been
  imported twice (a test run under coverage measuring a `recall.lite` module was one), the
  rejection arrived as another class and every lite command stopped with
  `OperationalError: missing "=" after "sqlite:///..."`. A lite store carries no credentials, so
  there is nothing for the check to judge; PostgreSQL DSNs are checked as before.
