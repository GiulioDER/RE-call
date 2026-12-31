* An evidence card whose structured fact holds integer mapping keys or a tuple is now stored. The
  SQLite and lite card stores refused it with a `TypeError` or a false `evidence card identity
  collision`, and PostgreSQL refused it the second time it was stored. Durable stores now compare
  cards using JSON string keys for fact mappings and arrays for fact tuples. Storage comparisons
  preserve source and link text as written. Card IDs apply Unicode NFC normalization. SQLite and
  Lite still refuse writes of cards containing NaN and now also refuse either sign of infinity.
  Both failures report a JSON encoding error. Previously stored cards containing infinity remain
  readable. PostgreSQL's `jsonb` storage continues to refuse NaN and either sign of infinity.
