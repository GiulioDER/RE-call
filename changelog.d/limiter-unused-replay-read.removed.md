* `RedisRateLimiter.get_idempotency_result` is gone, and `store_idempotency_result` no longer takes
  `operation`. Nothing in RE-call called the first or read the second: a repeated request is answered
  inside `check`, which already refuses a key reused for another operation. No behavior changes.
