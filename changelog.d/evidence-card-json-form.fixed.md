* An evidence card whose structured fact holds integer mapping keys or a tuple is now stored. The
  SQLite and lite card stores refused it with a `TypeError` or a false `evidence card identity
  collision`, and PostgreSQL refused it the second time it was stored. Every durable card store now
  compares cards in the JSON form that the card id covers. SQLite and Lite still refuse writes of
  cards containing NaN and now also refuse either sign of infinity. Both failures report a JSON
  encoding error. Previously stored cards containing infinity remain readable. PostgreSQL's
  `jsonb` storage continues to refuse NaN and either sign of infinity.
