* The PostgreSQL images RE-call sets up now carry pgvector 1.0.0 and stay on Debian bookworm. The
  plain `pg18` tag moved to trixie, whose C library may sort some text differently, so an existing
  database opened on it logs a collation mismatch and asks for its text indexes to be rebuilt. A
  database first created between 2026-12-08 and this release may be on trixie and log the mismatch
  once it moves to bookworm: [the dependency guide](docs/DEPENDENCIES.md) has the two statements to
  run.
