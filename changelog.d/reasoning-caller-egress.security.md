* **Reasoning respects a caller's egress permission before calling a hosted model.** With a source
  policy configured, `recall_reasoning_query` and `recall reasoning query` and `trace` sent the query
  and retrieved passages to the configured answer or expansion model, and `evidence_proof` to its
  proof model, for every caller, including one the operator had not allowed to send content off the
  host. They now do so only for a caller with `egress_allowed`, or with `RECALL_EGRESS_ALLOWED=1` on
  the command line, or when the model's base URL is `localhost` or a loopback address, as Ollama's
  default is. A model on this host is reached directly, without the proxy variables of the environment.
  Otherwise the answer and the proof report `egress_not_allowed`, the evidence is still
  returned, and expansion makes no model call. MCP over stdio carries no such claim, so there only a
  local model runs once a source policy is configured. A provider object passed to `reasoning_query`
  in Python counts as hosted unless its `is_local` is `True`. Without a source policy nothing
  changes. See [the security model](docs/SECURITY_MODEL.md#cloud-embeddings-are-a-real-egress-boundary).
