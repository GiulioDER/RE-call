* **Reasoning respects a caller's egress permission before calling a hosted model.** With a source
  policy configured, `recall_reasoning_query` and `recall reasoning query` and `trace` sent the query
  and retrieved passages to the configured answer model, and `evidence_proof` to its proof model, for
  every caller, including one the operator had not allowed to send content off the host. They now do
  so only for a caller with `egress_allowed`, or with `RECALL_EGRESS_ALLOWED=1` on the command line,
  or when the model's base URL is `localhost` or a loopback address, as Ollama's default is. The same
  rule covers the configured query expansion model. A model name that Ollama runs on its cloud (tag
  `cloud`, or a tag ending in `-cloud`) counts as hosted even at such an address. When the model is
  withheld, the answer and the proof report `egress_not_allowed`, the evidence is still returned, and
  expansion makes no model call. MCP over stdio carries no `egress_allowed` claim, so there only a
  local model runs once a source policy is configured. A provider object passed to `reasoning_query`
  in Python counts as hosted unless its `is_local` is `True`. While `RECALL_SOURCE_POLICY_FILE` is
  set, a caller that does not pass the loaded policy reaches only a model on this host. Without a
  source policy, the same callers reach the same models as before. With or without one, a model on
  this host is now reached directly, without the proxy variables of the environment. See
  [the security model](docs/SECURITY_MODEL.md#cloud-embeddings-are-a-real-egress-boundary).
