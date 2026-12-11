* `SharedPool.stats()` no longer raises `AttributeError` when `close()` runs on another thread while the stats are being read; it reads the pool once and reports the telemetry of the pool it saw.
