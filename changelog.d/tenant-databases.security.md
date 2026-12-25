* A new guide, [one database per tenant](docs/TENANT_DATABASES.md), sets up PostgreSQL so that a stolen
  serving credential reaches one tenant's data and no other's. In the shared setup that credential
  reads every tenant, which stays true and documented. The guide needs no new setting, command or
  migration. It covers setup, upgrade, restore, a check to run after each, and what still reaches every
  tenant. For a planned replacement, it closes the old database to clients before the final dump, so
  no write is lost, and only the account that takes a dump can read the file. CI runs
  its SQL and attacks it with the raw credentials on PostgreSQL 16 to 19, after a migration and after
  a restore.
