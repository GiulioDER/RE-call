* The Hermes provider no longer refuses to start its RE-call server on a host booted less than a
  minute ago. Its restart cooldown read a provider that had never started as one started at
  monotonic time zero, which counts from boot, so a prefetch that asked for the first start got no
  memory. This was the cause of an intermittent failure of
  `test_the_first_prefetch_waits_for_a_starting_server` on fresh CI runners.
