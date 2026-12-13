* Lite index and refresh now recheck the embedder binding under the write lock. Indexing
  finishes upkeep even if writing the summary fails. Prune override help describes the
  configured cutoff and its minimum file count.
* Search help documents the out-of-scope exit code.
* PostgreSQL erase and writable rebuild require the controller and serving DSNs to select
  the same database and pass the public-schema relation preflight. The same
  guard covers store-based fact erasure and retraction, including generation garbage collection.
  Reconcile help explains which rows are repaired.
* Lite refresh avoids redundant corpus inspection. Review returns a failure exit if the
  decision requires reconciliation.
