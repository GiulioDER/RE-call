* An evidence card whose structured fact holds integer mapping keys or a tuple is now stored. The
  SQLite and lite card stores refused it with a `TypeError` or a false `evidence card identity
  collision`, and PostgreSQL refused it the second time it was stored. Every durable card store now
  compares cards in the JSON form that the card id covers. On SQLite and lite, a card that holds a
  non-finite number is still refused, with an error that names the cause.
