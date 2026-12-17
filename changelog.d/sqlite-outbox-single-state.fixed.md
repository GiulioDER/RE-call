* Two processes can now share one SQLite materialization outbox. `SQLiteMaterializationOutbox` kept
  its own copy of the queue in memory, so a process that had opened the file before another one
  queued or claimed an event got an error when it marked the delivery, and could reset the recorded
  attempts. The table is now the only state.
