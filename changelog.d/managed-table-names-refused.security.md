* `recall schema grants` and `recall.schema.serving_grants` refuse a `--table` that names a relation
  RE-call manages itself, in any letter case. Before, `--table recall_schema_migrations` printed a
  grant of `INSERT`, `UPDATE` and `DELETE` on the migration ledger to the serving role, and the
  read-only control-plane tables and the fact ledger could be opened the same way. `recall schema`
  `status`, `plan`, `apply` and `compact`, and the serving schema check, refuse the same names. If
  you applied such grants, see [the role split](docs/MIGRATIONS.md#role-split) for the revoke.
