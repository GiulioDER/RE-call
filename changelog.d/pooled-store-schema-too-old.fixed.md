* A store opened with `pool_size` against a database without RE-call's schema now raises
  `SchemaTooOld` telling the operator to run `recall schema apply`, instead of a generic pool
  timeout after the pool silently retried the failing connection setup.
