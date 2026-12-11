* `recall_search` and `recall_evidence` no longer serve related items from another generation
  than their ranked hits. The related expansion reads in its own snapshot, so a generation
  promoted between the two reads used to put items from the next generation beside hits from the
  previous one. The related items are now dropped and `related_diagnostics` reports
  `related_generation_mismatch`, as the query-aware neighbours of `recall_evidence` already did.
