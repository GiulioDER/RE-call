* Migration 0045 makes PostgreSQL recognise an erased value by `redacted: true` alone. Run
  `recall schema apply` before serving this version; a server whose database has not reached 0045
  refuses to start. It rewrites no row and needs no new grants. A lite file needs no migration.
