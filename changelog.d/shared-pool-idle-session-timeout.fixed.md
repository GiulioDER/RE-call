* The MCP server no longer fails after a quiet period on a PostgreSQL whose
  `idle_session_timeout` is set. The server closed the pooled connections while they were idle, and
  the next search or read was handed a dead one and raised. The shared pool now turns that timeout
  off on its own connections, which adds no round trip to a search.
