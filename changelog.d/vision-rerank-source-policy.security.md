* **Vision ordering no longer sends images when a configured source policy was not applied.** With
  `RECALL_VISION_RERANK` set, a library call of `search_memory` that passed no access context sent the
  query and the eligible image originals to OpenRouter even while `RECALL_SOURCE_POLICY_FILE` was set.
  They are now sent under a source policy only when the search passes that policy and a caller with
  `egress_allowed`; any other image search keeps its order. The MCP server already passed both and is
  not affected. Without a source policy nothing changes. See
  [the security model](docs/SECURITY_MODEL.md#cloud-embeddings-are-a-real-egress-boundary).
