* An edited staged upload on a PostgreSQL v1 generation store needs its own supersession
  approval. Until then, the memory it had replaced is current again. An unchanged revision keeps
  its approval when rebuilt, and a declaration indexed before approvals existed stays in effect
  while its text is unchanged.
