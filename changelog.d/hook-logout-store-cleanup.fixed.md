* `recall-hooks logout` attempts cleanup in the keychain, fallback credential file, and access-token
  cache before reporting results. When cleanup fails, it reports confirmed progress on stdout,
  writes one diagnostic per failed store to stderr, and exits with status 1.
