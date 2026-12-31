* Repository reviews can compare two committed revisions with the architecture checker.
  The report shows changed runtime imports with source lines, layer changes, differences in the
  detected cycle diagnostic, and verification recipes for features reached by static import paths.
  Diagnostics identify unavailable revisions and explain when shallow or unrelated histories have no
  merge base.
  The comparison refuses conflicting source names before building a snapshot.
  Reports use UTF-8 so Unicode source paths survive redirected output.
  The comparison reports runtime lazy imports whose maintained target is absent from the scanned graph.
  The comparison refuses a graph that omits tracked Python sources under a maintained package root.
  Comparison disables Git transports and reads only local objects.
  Comparison requires the `analysis` extra.
