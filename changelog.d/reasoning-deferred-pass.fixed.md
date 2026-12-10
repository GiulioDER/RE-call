* `recall_reasoning_audit` reads its projection, its proposals and its query from one generation.
  A promotion during the audit could report one generation's id beside another's trust state.
* `recall_reasoning_query`, `recall_query_construction_challenge` and the service's
  `graph_first_retrieval` refuse an invalid argument before they read the store; pinning one
  generation for the call had moved that read ahead of the argument checks.
* `recall_apply_fact` reads each cited card's chunk once, not twice, each time it checks the card,
  and resolves all its cited cards over one database connection instead of one connection per card.
* A reasoning query on a store bound through its generation binding reports that generation on
  its primary retrieval, rather than `legacy`.
* With the benchmark pin on, the atomic rescue shadow no longer deep copies the result of a query
  it does not sample, so `atomic_rescue_shadow_ms` no longer counts that copy.
* The `round_index` error of `recall_query_construction_challenge` states the range from the
  configured round limit instead of a fixed "0 or 1".
