* `recall provenance rebuild` writes the current facts of all conflict keys in bulk instead of key
  by key, and an index serves reads of the current facts at an instant. A lite file gets the index
  when its fact ledger is next opened, or at its next `recall provenance rebuild`. A command that
  only reads the file, such as `recall provenance current`, does not add it.
