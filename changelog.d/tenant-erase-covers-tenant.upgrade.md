* Migration 0044 makes PostgreSQL check that a tenant erase covers the whole tenant. Run
  `recall schema apply` before serving this version; a server whose database has not reached 0044
  refuses to start. It rewrites no row and needs no new grants. A lite file needs no migration.
