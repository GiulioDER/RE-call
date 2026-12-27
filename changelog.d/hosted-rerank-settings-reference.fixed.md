* **The settings reference describes the hosted text re-ranker.** `docs/ENVIRONMENT.md` and
  `.env.example` did not say that `RECALL_RERANK_MODEL=voyage` sends the query and its candidates'
  text to Voyage, or that a source policy limits this to callers allowed egress. The security model
  now says that only a search that would use the hosted re-ranker falls back to the local
  cross-encoder. No behaviour changes.
