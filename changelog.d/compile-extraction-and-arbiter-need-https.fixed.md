* The compiled graph, the `openai` extraction engine and the supersession arbiter follow the rule of
  the answer providers for their base URL: https, except for this machine, and for a server on the
  local network or Tailscale that needs no key, when its key is set to `unused-local-key`. Any other
  plain http address is refused. Their requests over plain http, or to a server on this machine,
  go straight to the server instead of through the environment's proxy, and the extraction engine and
  the arbiter do not follow a redirect from such a server: set the base URL to the final address.
