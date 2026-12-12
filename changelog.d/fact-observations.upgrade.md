* Migration 0037 adds the append-only `recall_fact_observations` table and its append function.
  Run `recall schema apply` before serving this version; a server whose database has not reached 0037
  refuses to start.
