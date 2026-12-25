* The answer and proof providers no longer send the older `RECALL_REASONING_API_KEY` to a server it
  does not belong to. With `RECALL_REASONING_ANSWER_PROVIDER=openai`, a setup that named a private
  gateway in `RECALL_REASONING_BASE_URL` kept its key but sent it, with the retrieved evidence, to
  OpenRouter. The key now brings its own base URL and timeout, as the documentation already said. When
  the request would go to another server than `RECALL_REASONING_BASE_URL` names, the setup is
  refused: set `RECALL_REASONING_ANSWER_API_KEY`, or `RECALL_REASONING_PROOF_API_KEY` for proof.
