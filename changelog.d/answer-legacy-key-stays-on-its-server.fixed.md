* When `RECALL_REASONING_BASE_URL` is set, the answer and proof providers send the older
  `RECALL_REASONING_API_KEY` only to the server it names. With
  `RECALL_REASONING_ANSWER_PROVIDER=openai`, a setup that named a private gateway there kept its key
  but sent it, with the retrieved evidence, to OpenRouter. With that provider the key now brings its
  own base URL and timeout, as the documentation already said, and that base URL must use https
  unless it names this machine (`localhost` or a loopback address). When the request would go to
  another server than `RECALL_REASONING_BASE_URL` names, the setup is refused: set
  `RECALL_REASONING_ANSWER_API_KEY`, or `RECALL_REASONING_PROOF_API_KEY` for proof.
