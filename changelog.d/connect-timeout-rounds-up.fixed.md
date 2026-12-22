* A connection timeout below one second no longer becomes an unlimited wait. `SharedPool` cut
  `connect_timeout_s` to whole seconds, so `0.5` reached PostgreSQL's client library as `0`, which
  means no limit. `SharedPool`, `PgVectorStore`, `ControlPlane` and `CalibrationRepository` now round
  the value up to whole seconds and refuse zero, a negative value, NaN and infinity with a
  `ValueError`. `PgVectorStore(connect_timeout_s=None)` still sends no timeout of its own.
