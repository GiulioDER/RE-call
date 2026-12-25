# PostgreSQL store, schema and receipts

The pgvector store, mutations, receipts, pool and versioned migrations.

## Reach it

Run `recall schema --help`; `recall schema status` against a database.

## Drive it

Run from the checkout root; the block exits 0 when the feature works.

```verify
python -m recall.cli schema --help >/dev/null
python -m pytest -q tests/test_registry_schema_check.py tests/test_store_cosines_for.py
```

## Evidence

The walk's report lists each block it ran with its exit code, and prints a failing block's command and the tail of its output. Keep that report, or the output of the block run by hand, with the claim.

## Gotchas

- One database per tenant (`docs/TENANT_DATABASES.md`) is proved by `tests/test_tenant_databases.py`. Its two restore tests also need `pg_dump` and `pg_restore` of the server's major version, and skip without them unless `RECALL_TEST_REQUIRE_PG_DUMP=1`.
- Nearly every store test needs PostgreSQL and skips without `RECALL_TEST_DSN`; start one with `eval "$(scripts/session-db.sh up)"`.
