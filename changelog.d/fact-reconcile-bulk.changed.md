* Filing a batch of fact events, as `recall provenance rebuild --reconcile` does, reads the events
  and the facts they name, and writes the current facts of all the conflict keys it changes, in bulk
  instead of key by key. A read of restated facts no longer costs one query per key.
