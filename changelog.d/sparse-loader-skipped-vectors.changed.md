* `scripts/load_sparse.py` exits with status 1 when a vector in the artifact has no chunk in the
  table for the tenant, says so on stderr, and does not write that vector. Index the corpus before
  loading: a load that ran first used to keep its vectors for the chunks indexed later, and now has
  to be run again after indexing. A load into the wrong tenant used to exit 0 and look complete
  although no search could return its vectors. The `done` event reports `written` and `skipped`
  beside `sent` and `rows_in_table`.
