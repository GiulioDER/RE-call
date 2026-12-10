* Verify ECS secret rollout versions from batched task descriptions, avoiding a separate tag
  request for every task.
* Semantic lint reuses cached passage embeddings without storing new ones and skips temporary
  indexing when the corpus has no eligible closed decision.
* Clarify when setup saves its answers and how the generated memory starter's type field is used.
