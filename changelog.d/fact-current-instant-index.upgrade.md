* Migration 0041 adds an index for reading the current facts at an instant. Run
  `recall schema apply` before serving this version; a server whose database has not reached 0041
  refuses to start.
* Rebuild the current facts once per tenant if an older build wrote them. Rows it misfiled keep
  hiding a value that is current again: one superseded by a fact whose value was later erased and
  which was withdrawn, where the withdrawal is stamped before the assertion it names. After the
  migration, and after every writer runs this version, run
  `recall --serving-dsn <dsn> --tenant <tenant> provenance rebuild` for each tenant, with
  `RECALL_FACT_WRITE_DSN` set on an install with a separate controller role. For a lite store, pass
  `--serving-dsn sqlite:///<path>`. An older build that rebuilds later misfiles the rows again. To
  find the affected tenants, add `--check --verify`, which exits 1 on a difference. `--check` alone
  compares only counts and does not see them, and `--reconcile` does not repair them, because their
  events are already filed.
