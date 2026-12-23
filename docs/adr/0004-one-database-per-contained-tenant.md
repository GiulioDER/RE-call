# Containing a tenant's credential takes a database of its own

Date: 2026-12-23

In the shared setup one serving role holds every tenant's rows, and row level security trusts the
session variable that role sets. A stolen serving credential therefore reads the whole corpus. The
supported way to contain it is one database and one set of login roles per tenant, on one cluster,
each server given only its own tenant's DSNs. [TENANT_DATABASES.md](../TENANT_DATABASES.md) is the
setup. The shared setup stays supported, with its limit unchanged.

## Considered Options

- **Bind the tenant to the login role inside row level security.** Rejected: it needs a migration
  that rewrites every policy (27 on 2026-12-23) and a mapping from role to tenant, and it changes
  existing deployments, where one role serves many tenants. The six `SECURITY DEFINER` functions take
  the tenant as an argument and run as their owner, so each would need its own check. One policy or
  function missed later reopens the boundary without an error, while the right to connect is one
  check that PostgreSQL makes before any statement runs.
- **One schema per tenant in one database.** Rejected: the migrations and the `SECURITY DEFINER`
  functions name the `public` schema, so this is a rewrite, and tenants would still share one
  database's catalog.
- **One cluster per tenant.** Stronger, and the same guide sets it up. Not required, because it
  multiplies the operating cost to protect against the superuser and the host, which the database
  boundary does not claim to cover.

## Consequences

- No product code, setting or migration: the existing DSN settings are enough.
- PostgreSQL lets every role connect to a new database, and a dump does not carry that privilege. The
  boundary therefore depends on the setup and restore steps, so the guide ends each with a check, and
  the tests run the guide's own SQL.
- A tenant's owner can put code in its database, and a restore as a superuser would run it with the
  whole cluster in reach. The guide restores as the tenant's owner and keeps the superuser out of a
  tenant's database after its creation, except for `pg_dump`.
- A server process serves one tenant, and features that need several tenants in one database are not
  available in this setup.
