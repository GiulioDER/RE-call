* **A probe whose `context` holds a TOML date-time is answered.** `recall_observe_fact` recorded the
  observation and then raised an error instead of answering, and `recall observe` failed too. The
  date-time is now read as its ISO 8601 text. The fact key and the probe's digest do not change.
