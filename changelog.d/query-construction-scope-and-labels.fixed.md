* `recall_query_construction_challenge` keeps to the caller's `source`. With `source` set and
  `graph_expansion` `one_hop`, the graph hop ran over the whole store, so trusted neighbours from
  other files came back in a source scoped answer.
* An expanded retrieval judged under a different trust state than the initial one is no longer
  merged into it. The merged answer reports the initial retrieval's trust state, so evidence from a
  degraded retrieval was served as trusted. `recall_query_construction_challenge` and the
  service's `graph_first_retrieval` now drop such a candidate, counted under
  `provider_failures`; `recall_reasoning_query` expansions share the same check.
* `recall_query_construction_challenge` and the service's `graph_first_retrieval` read one
  generation for the whole call. A promotion between the first read and a retrieval surfaced as a
  generic tool error, or silently dropped every expanded retrieval.
* `recall_query_construction_challenge` reports the same graph diagnostic keys on every round:
  a round with no new trusted seed omitted the three `relation_*` counts.
* `recall_reasoning_proposals` and `recall reasoning proposals --include-extracted` say that
  `include_extracted` always refuses. They described the refusal as happening only when nothing was
  recorded, and the error told the caller to run `recall extract run`, which cannot change it.
