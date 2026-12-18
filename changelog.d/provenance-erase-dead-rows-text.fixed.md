* `recall forget` and `recall provenance erase` no longer tell a PostgreSQL operator to VACUUM the
  fact tables, which only marks the space of the erased values reusable. Their help and their
  `--vacuum` refusals now say that the dead row versions stay in the table files until the tables
  are rewritten, which `recall schema compact` does on PostgreSQL 19 or later (on older servers the
  operator rewrites them), as `docs/PRODUCTION.md` states.
