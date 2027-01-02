* An edited staged upload on a PostgreSQL v1 generation store needs its own supersession
  approval. Until then, the memory it had replaced is current again. An unchanged revision keeps
  its approval when rebuilt, and a declaration indexed before approvals existed stays in effect
  while its text is unchanged.
  A rebuild leaves malformed approval timestamps held and limits inherited approval to the active
  generation and its current ready candidates. Approval of part of a hold carries those reviewed
  targets through a rebuild of the same revision.
