* The answer and proof providers, query expansion and the model check in `recall setup` no longer
  send a plain http request through the proxy named by `HTTP_PROXY`. It goes straight to its server,
  on this machine or on the local network. The proxy could read the text, and in the setup check the
  API key. A setup that reaches a model server on the local network only through that proxy stops
  working: give the server https, or a route that needs no proxy. An https request to another
  machine still uses `HTTPS_PROXY`.
* The `ollama` answer provider refuses a plain http base URL outside this machine, the local network
  and Tailscale, as the other providers do. Use https there. If the server is on the local network
  but its name is not recognized, use its IP address or a one-word name.
