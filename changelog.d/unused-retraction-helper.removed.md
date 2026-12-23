* Remove `recall.fact_retraction.prepare_retraction`, which nothing in RE-call called. It took no
  redactor, so a caller retracted a forgotten memo's facts but could not erase their values from
  the ledger. Use `prepare_fact_erasure` from the same module, which returns `retract`, `redact`
  and `withdrew`.
