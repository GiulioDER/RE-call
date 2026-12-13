* Lite index rechecks the embedder binding under the write lock and finishes upkeep after an output failure.
* Lite refresh check avoids redundant corpus inspection. Review exits 1 when a decision requires reconciliation.
* PostgreSQL erase and writable rebuild verify the controller database and fact relations, and use pinned operation sessions when a separate controller DSN is configured.
* Prune and reconcile help describe the configured limits and repair behavior. Search help documents the out-of-scope exit code.
