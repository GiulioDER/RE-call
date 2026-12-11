* `recall_evidence` keeps the cosine and confidence of a trusted ranked hit that the related
  expansion, or a query-aware neighbour read, also returns. Such a hit used to be marked as related,
  so its scores were reported as `None`. An item the expansion alone added still reports `None`, and
  so does a ranked hit the trust gate demoted that a neighbour read admits. With
  `RECALL_QUERY_AWARE_EVIDENCE` on, the neighbour reads of one evidence bundle also share one store
  snapshot instead of opening one per anchor.
