* The answer and proof providers and query expansion no longer send an API key over plain http to
  another machine. A base URL of that kind was accepted, so the key and the retrieved evidence crossed
  the network unencrypted. It is now refused: use https. Plain http still works for this machine, and
  for a server on the local network or Tailscale that needs no key, when its key is set to
  `unused-local-key`, the value `recall setup` writes for a local server.
