* Successor expansion keeps the caller's scope. A `trusted_search` scoped to a folder or a facet,
  with `successor_expansion` enabled, fetched a superseded hit's successor by its source alone, so
  a successor outside the named folder or facet entered the pool and could be served as an `ok`
  hit. The successor is now searched inside the same folder, facet and prefix scope; a successor
  outside it is not fetched. Searches under a source security policy were not affected, since they
  never run the expansion.
* The served query embedder keeps its fingerprint. The timing wrapper the MCP server puts around
  the query embedder did not pass on the loaded model's observed artifact, so a profile-less
  embedder that names one (a local or pinned `st:` model) fingerprinted differently through the
  wrapper. With atomic rescue active, the rescue lineage check then failed: every search was
  refused under the default `refuse` policy, or ran without rescue under `skip`.
