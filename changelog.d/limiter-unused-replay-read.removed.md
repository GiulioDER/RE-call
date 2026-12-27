* Removed `RedisRateLimiter.get_idempotency_result` and the `operation` keyword from
  `RedisRateLimiter.store_idempotency_result`. Only a test called the getter, and the Redis writer
  did not use the keyword. MCP mutation replay behavior and the stored Redis result format are
  unchanged.
