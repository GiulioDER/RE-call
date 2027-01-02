* Erasing a file-backed assistant memo now also cleans up its shadow-store rows and pending migration
  events. A refusal after part of a batch completes preserves the retry key for reconciliation.
