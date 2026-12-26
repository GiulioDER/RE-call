* **The hosted text re-ranker respects a caller's egress permission.** With a source policy
  configured, `RECALL_RERANK=1` and `RECALL_RERANK_MODEL=voyage` or `voyage:<model>`, every search
  through the re-ranker sent the query and the text of all its candidates to Voyage, including for a
  caller the operator had not allowed to send content off the host. The candidates were limited to
  the sources that caller may read, except for a search made without passing the configured policy,
  which sent candidates from the whole tenant. Both are now sent only for a caller with
  `egress_allowed`, and never when the configured policy was not passed. Any other search is ordered
  by the local cross-encoder that already covers a Voyage outage, or keeps its fused order when an
  application supplied a `VoyageReranker` alone. That cross-encoder now scores one search at a time
  in each process, so other searches that need it wait, during a Voyage outage too.
  The same rule now covers a hosted re-ranker inside
  `TimedReranker` and a `VisionReranker` passed to `trusted_search`, and an application's own
  re-ranker class can declare `on_host()` to be covered too. MCP over stdio carries no such claim,
  so there the local cross-encoder is used once a source policy is configured. Each search whose
  hosted re-ranker is withheld counts in `recall_rerank_withheld_total`. The promotion harness
  and benchmark searches made through `research_search` refuse to run when the rule would withhold
  their re-ranker; a benchmark that calls the retriever directly, or uses the classes in
  `benchmarks/voyage_rerank.py`, is not covered. Without a source policy nothing changes. See
  [the security model](docs/SECURITY_MODEL.md#cloud-embeddings-are-a-real-egress-boundary).
