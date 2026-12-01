# An index is identified by its whole pipeline, and replaced rather than changed

A PostgreSQL deployment serves immutable **Generations**, each identified by its **Pipeline
fingerprint**: the embedder's provider, model, revision and dimension, the chunker and its
configuration, and the text search configuration. A change to any of them builds a new
**Generation**, which is validated and then promoted; promotion swaps the active pointer in one
transaction, a search pins that pointer, and rollback restores the previous **Generation**.
`docs/GENERATIONS.md` describes the lifecycle.

## Considered Options

- **Treat equal vector dimensions as compatible.** Rejected: pgvector computes a cosine between
  any two vectors of the same size, so two different models with the same dimension return a
  confidently ranked list that means nothing, and no error says so.
- **Change the served index in place.** Rejected for serving: a search could then read a mix of
  old and new **Chunks**, and there would be no previous index to roll back to.
