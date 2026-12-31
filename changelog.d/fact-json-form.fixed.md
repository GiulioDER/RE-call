* Fact ledgers and the SQLite materialization outbox now accept facts with mixed integer and string
  keys. The in-memory evidence card store accepts a repeated card in its JSON form. Fact application
  requests and evidence card stores refuse a Python `datetime` nested in a fact value.
