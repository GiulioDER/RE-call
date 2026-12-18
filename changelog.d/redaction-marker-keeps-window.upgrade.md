* Migration 0043 lets a redaction marker keep the erased fact's validity window on PostgreSQL. Run
  `recall schema apply` before serving this version; a server whose database has not reached 0043
  refuses to start. The migration rewrites no row. A lite file is upgraded when its fact tables are
  next opened. Stop every process of an earlier version that writes the database or the lite file
  before the first forget by this version: it ignores the kept window, so its forgets and fact
  applications file current facts under the old rule, and its `recall provenance erase` leaves the
  window in place. Nothing stops it from opening an upgraded lite file. If one wrote afterwards,
  then once every writer runs this version, run
  `recall --serving-dsn <dsn> --tenant <tenant> provenance rebuild` once per tenant. The rebuild
  cannot restore the window of a fact the earlier version forgot. Repeating a tenant erase the older
  process made removes the windows it left, but permanently erases every fact value the tenant holds,
  including facts applied since.
