* A trusted search in dependency `enforce` mode no longer builds the whole current state
  projection to read its dependency graph. The new `recall.current_state.project_dependency_state`
  reads the same rows and graph and returns the same dependency projection. It still builds each
  source's authored state, which the dependency projection is built from, but skips each source's
  served record and the projection id the trust gate discarded. Over 2000 in-memory sources the read fell
  from 362 to 941 ms to 226 to 306 ms per search.
