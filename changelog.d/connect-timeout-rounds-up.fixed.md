* A connection timeout below one second is no longer dropped. `SharedPool` cut `connect_timeout_s`
  to whole seconds, so `0.5` reached psycopg as `0`, which psycopg 3.3.4 replaces with its own
  130 second default. `SharedPool`, `PgVectorStore`, `ControlPlane` and `CalibrationRepository` now round
  the value up to whole seconds and refuse zero, a negative value, NaN and infinity with a
  `ValueError`. `PgVectorStore(connect_timeout_s=None)` still sends no timeout of its own.
