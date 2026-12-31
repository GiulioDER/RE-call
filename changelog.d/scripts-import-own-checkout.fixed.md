* **Eight maintainer scripts read the checkout they are run from.** `attest_corpus`,
  `audit_atomic_fact_auxiliary_view`, `check_hnsw_recall`, `contract_new` (which `scripts/new`
  runs), `encode_sparse`, `fact_identity_normalisation_check`, `load_sparse` and
  `run_production_atomic_fact_fresh_audit` imported whichever `recall` was installed, so in a
  second worktree, with an editable install of the first, they ran the first checkout's code.
