* **The hosted answerability judge respects a caller's egress permission.** With a source policy
  configured and `RECALL_ANSWERABILITY_JUDGE=1`, `recall_search`, `recall_evidence`,
  `recall_reasoning_query` and `recall search` sent the query and the cited passages to OpenRouter
  for every caller, including one the operator had not allowed to send content off the host. They now
  send them only for a caller with `egress_allowed`, or with `RECALL_EGRESS_ALLOWED=1` for
  `recall search`. Any other caller is answered on the calibrated threshold alone, in `gate` mode
  too, with `query_support` reported as `not_checked`. MCP over stdio carries no such claim, so there
  the judge no longer runs once a source policy is configured. A search made without
  passing the configured policy, as the in-process agent tools did, is no longer judged either.
  Without a source policy nothing changes. See [the security model](docs/SECURITY_MODEL.md#cloud-embeddings-are-a-real-egress-boundary).
