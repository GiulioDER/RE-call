* **The hosted answerability judge respects a caller's egress permission.** With a source policy
  configured and `RECALL_ANSWERABILITY_JUDGE=1`, `recall_search`, `recall_evidence` and
  `recall search` sent the query and the cited passages to OpenRouter for every caller, including
  one the operator had not allowed to send content off the host. In `gate` mode those three,
  `recall_reasoning_query`, `recall_reasoning_audit`, `recall_query_construction_challenge`,
  `recall_sql_plan`, `recall_sum_receipt_items`, `recall_apply_fact`, `recall provenance apply` and
  `recall reasoning query`, `trace` and `audit` also sent the query and the top hits of a trusted
  retrieval with an `ok` or `low_confidence` top hit, cited or not, for every caller. Both are now
  sent only for a caller with `egress_allowed`, or with `RECALL_EGRESS_ALLOWED=1` for the CLI
  commands. Any other caller is answered on the calibrated threshold alone, in `gate` mode too, with
  `query_support` reported as `not_checked`. MCP over stdio carries no such claim, so there the judge
  no longer runs once a source policy is configured.
  A search made without passing the configured policy, as the in-process agent tools did, is no
  longer judged either.
  Without a source policy nothing changes. See [the security model](docs/SECURITY_MODEL.md#cloud-embeddings-are-a-real-egress-boundary).
