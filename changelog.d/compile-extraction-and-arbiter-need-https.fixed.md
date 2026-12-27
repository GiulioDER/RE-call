* The compiled graph, the `openai` extraction engine and the supersession arbiter follow the rule of
  the answer providers for their base URL: https, except for this machine, and for a server on the
  local network or Tailscale that needs no key, when its key is set to `unused-local-key`. Any other
  plain http address is refused. Their plain http requests go straight to the server instead of
  through the proxy named by `HTTP_PROXY`, and the extraction engine and the arbiter do not follow a
  redirect from it: set the base URL to the final address.
