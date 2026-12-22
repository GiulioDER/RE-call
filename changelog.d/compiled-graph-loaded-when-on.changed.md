* The MCP server no longer loads numpy or the compiled graph's artifact code while the compiled graph
  is off, which is the default. Importing the server, validating its settings, and the compiled graph
  check of a search or a graph expansion all leave them unloaded. A tenant in `shadow` or `active`
  mode loads them on first use. pgvector 0.4.0 still imports numpy itself; 0.5.0 does not.
