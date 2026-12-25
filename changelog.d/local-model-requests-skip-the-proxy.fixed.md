* The `openai` and `openrouter` answer and proof providers, query expansion and the model check in
  `recall setup` no longer send a plain http request through the proxy named by `HTTP_PROXY`. A
  request for a local model server went there, with the API key and the text readable by the proxy,
  unless `NO_PROXY` listed the server. It now goes straight to the server. An https request still
  uses `HTTPS_PROXY`, which sees neither.
