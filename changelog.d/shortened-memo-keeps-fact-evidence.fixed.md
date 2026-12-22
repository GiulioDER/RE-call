* A memo that was shortened, indexed again and later removed from disk no longer loses its facts
  for good when another memo stating the same fact is forgotten. Indexing now records the chunk ids
  a memo loses under its own absolute source, as a prune already did for a deleted memo, so its
  evidence cards stay valid until that memo itself is forgotten. If the record cannot be written,
  the index fails and the memo's old rows stay in place. This covers lite stores and the legacy
  table; chunks lost before this release have no record and still count as forgotten, and rows
  another root held for the same project file are not recorded. On the legacy PostgreSQL table, with
  `RECALL_FACT_WRITE_DSN` set, an index that makes a memo lose chunks now connects with it, as an
  index that prunes already did, and stops with the rows kept if it is refused, cannot be reached or
  names another database. Forgetting a pruned memo that no evidence card cites by its absolute
  source now deletes the stored tool receipts naming that source; its root-relative name does not.
