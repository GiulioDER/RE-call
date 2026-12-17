* A fact ledger in a SQLite file, a lite store's included, now refuses an event that carries an evidence
  card of another tenant or generation, as PostgreSQL already did. Code that called the ledger directly
  could store such an event, and an append-only ledger cannot correct it afterwards. A memo
  whose stored event already holds such a card can still be forgotten.
