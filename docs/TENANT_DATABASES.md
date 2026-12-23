# One database per tenant

This guide sets up PostgreSQL so that a stolen serving credential reaches one tenant's data and no
other's, and PostgreSQL enforces it. Each tenant gets its own database, its own login roles and its
own server process. It uses only settings and commands RE-call already has.

In the default shared setup, one serving role reads every tenant's rows, and whoever holds its
credential can choose the tenant. That setup stays supported and its limit has not changed: see
[RLS bounds application mistakes](SECURITY_MODEL.md#rls-bounds-application-mistakes-not-a-compromised-serving-role).
Choose this one when one tenant's stolen credential must not expose the others. The alternatives are
compared in [ADR 0004](adr/0004-one-database-per-contained-tenant.md).

## What each tenant gets

The example tenant is `acme`. Keep the names in this pattern, because the check in
[step 5](#5-check-the-boundary) reads them: lower case letters, digits and underscores only.

| Object | Name | Used by |
|---|---|---|
| Database | `recall_acme` | this tenant only |
| Owner role | `recall_acme_owner` | `RECALL_MIGRATION_DSN`, in the migration job only |
| Serving role | `recall_acme_server` | `RECALL_SERVING_DSN`, in this tenant's server |
| Fact writer role | `recall_acme_writer` | `RECALL_FACT_WRITE_DSN`, in this tenant's server |

You need PostgreSQL 16 or later with pgvector, `psql`, `pg_dump` and `pg_restore` of the server's
major version or newer, and a superuser. Use a cluster that holds only tenant databases built this
way: PostgreSQL lets every role connect to a new database unless someone revokes that, so any other
database on the cluster starts open to every tenant's credentials.

The commands below read the administrator's address from `ADMIN`. Keep passwords in a
[password file](https://www.postgresql.org/docs/current/libpq-pgpass.html), not in the command.
`PGSSLMODE` makes every client verify the server before it sends a password; `PGSSLROOTCERT` names
the certificate authority to trust.

```bash
export ADMIN=postgresql://postgres@db.example.com:5432
export PGSSLMODE=verify-full
export PGSSLROOTCERT=/etc/recall/db-ca.crt
```

⚠️ **Inside a tenant's database, the superuser installs pgvector in step 3 and takes backups, and
does nothing else.** Whoever holds the tenant's owner credential can put functions there, in a
constraint or a trigger for example, and those run with the rights of whoever sets them off. If a
superuser does, the thief gets the whole cluster. Do everything else as the tenant's owner.

## 1. Prepare the cluster, once

Every role must prove its password. A `trust` rule lets whoever reaches it log in as any role, the
superuser included, and then nothing below holds. The official PostgreSQL container ships `trust`
rules for connections from inside the container; start it with
`POSTGRES_INITDB_ARGS="--auth-local=scram-sha-256 --auth-host=scram-sha-256"` to avoid them. In
`psql "$ADMIN/postgres"`, this must return no rows:

```sql
SELECT line_number, type, database, user_name, address, auth_method
FROM pg_hba_file_rules
WHERE auth_method = 'trust' OR error IS NOT NULL;
```

Then close the two databases every cluster starts with. If another role, such as a monitoring agent,
connects to `postgres`, grant it `CONNECT` by name.

```sql
REVOKE CONNECT, TEMPORARY ON DATABASE postgres FROM PUBLIC;
REVOKE CONNECT, TEMPORARY ON DATABASE template1 FROM PUBLIC;
```

## 2. Create the tenant's roles

In `psql "$ADMIN/postgres"`:

```sql
CREATE ROLE recall_acme_owner LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE NOREPLICATION NOINHERIT CONNECTION LIMIT 5;
CREATE ROLE recall_acme_server LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE NOREPLICATION NOINHERIT CONNECTION LIMIT 20;
CREATE ROLE recall_acme_writer LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE NOREPLICATION NOINHERIT CONNECTION LIMIT 10;
```

Give each its own long random password. `\password` hashes it in the client, so the server never
logs it:

```text
\password recall_acme_owner
\password recall_acme_server
\password recall_acme_writer
```

The connection limits stop one tenant from taking every connection on the cluster, as long as the
limits of all tenants together stay below `max_connections` (100 by default, so two tenants with
these limits). Raise them if you raise `RECALL_POOL_SIZE` (8 by default) or run more than one server
for the tenant.

Never grant a tenant role membership in another role, and never reuse a role for two tenants.

## 3. Create the tenant's database

The database is created closed and opened only after `PUBLIC` has lost its default right to connect,
so no other tenant can hold a session from before the revoke. In `psql "$ADMIN/postgres"`:

```sql
CREATE DATABASE recall_acme TEMPLATE template0 ALLOW_CONNECTIONS false;
REVOKE ALL ON DATABASE recall_acme FROM PUBLIC;
ALTER DATABASE recall_acme ALLOW_CONNECTIONS true;
```

pgvector needs a superuser to install. The tenant's own roles get the database only after that, so
nothing of theirs is in it while the superuser works there. In `psql "$ADMIN/recall_acme"`:

```sql
CREATE EXTENSION vector;
ALTER DATABASE recall_acme OWNER TO recall_acme_owner;
GRANT CONNECT ON DATABASE recall_acme TO recall_acme_server, recall_acme_writer;
```

## 4. Create the schema and grant the roles

Run the migration as the tenant's owner, then apply the grants the installed version prints. Choose
the embedder the tenant will use, because it sets the vector dimension.

```bash
export RECALL_MIGRATION_DSN=postgresql://recall_acme_owner@db.example.com:5432/recall_acme
recall --embedder fastembed schema apply
recall schema grants --role recall_acme_server --strict | psql -v ON_ERROR_STOP=1 "$RECALL_MIGRATION_DSN"
recall schema grants --role recall_acme_writer --controller | psql -v ON_ERROR_STOP=1 "$RECALL_MIGRATION_DSN"
```

## 5. Check the boundary

Run this in `psql "$ADMIN/postgres"` after every setup, migration and restore. It must return no
rows. Each row names a tenant role that reaches further than its own database or has no connection
limit, or a tenant database that is open to every role.

```sql
WITH tenant_role AS (
    SELECT oid, rolname, rolconnlimit,
           regexp_replace(rolname, '_(owner|server|writer)$', '') AS home,
           rolsuper OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolreplication AS elevated
    FROM pg_roles
    WHERE rolname ~ '^recall_.+_(owner|server|writer)$'
)
SELECT rolname::text AS role, 'can connect to ' || datname AS problem
FROM tenant_role CROSS JOIN pg_database
WHERE datallowconn AND datname <> home
  AND has_database_privilege(tenant_role.oid, pg_database.oid, 'CONNECT')
UNION ALL
SELECT DISTINCT 'PUBLIC', 'can connect to ' || datname
FROM tenant_role JOIN pg_database ON datname = home
WHERE has_database_privilege('public', pg_database.oid, 'CONNECT')
UNION ALL
SELECT rolname, 'has an administrative attribute' FROM tenant_role WHERE elevated
UNION ALL
SELECT rolname, 'has no connection limit' FROM tenant_role WHERE rolconnlimit = -1
UNION ALL
SELECT rolname, 'is a member of ' || pg_get_userbyid(roleid)
FROM tenant_role JOIN pg_auth_members ON member = tenant_role.oid;
```

This one lists every other role that has an administrative attribute or can connect to a tenant's
database. Each must be an administrator you know:

```sql
SELECT rolname::text AS role, rolsuper AS superuser, rolcanlogin AS can_log_in
FROM pg_roles
WHERE rolname !~ '^(pg_.+|recall_.+_(owner|server|writer))$'
  AND (rolsuper OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolreplication
       OR EXISTS (SELECT FROM pg_database
                  WHERE datname ~ '^recall_' AND has_database_privilege(pg_roles.oid, pg_database.oid, 'CONNECT')));
```

Then try it as an attacker would. With another tenant's serving password, this must fail with
`permission denied for database`:

```bash
psql "postgresql://recall_globex_server@db.example.com:5432/recall_acme" -c "SELECT 1"
```

## 6. Run the tenant's own server

One process serves one tenant. Give it that tenant's credentials and nothing that reaches further:

```bash
export RECALL_ENV=production
export RECALL_TENANT=acme
export PGSSLROOTCERT=/etc/recall/db-ca.crt
export RECALL_SERVING_DSN='postgresql://recall_acme_server:<password>@db.example.com:5432/recall_acme?sslmode=verify-full'
export RECALL_FACT_WRITE_DSN='postgresql://recall_acme_writer:<password>@db.example.com:5432/recall_acme?sslmode=verify-full'
```

Building, calibrating and promoting the corpus works as in
[FIRST_CALIBRATION.md](FIRST_CALIBRATION.md), and HTTP authentication as in [AUTH.md](AUTH.md), with
this tenant's credentials. A stolen database credential is contained by the steps above. A stolen
**process** gives up everything it can read, so check each of these too:

| Setting or store | Keep it to one tenant |
|---|---|
| `RECALL_MIGRATION_DSN`, the superuser's password | Never in a server. Only the migration job holds them. |
| `RECALL_FACT_WRITE_DSN` | This tenant's writer role. RE-call refuses a fact operation when it names another database than the serving DSN. |
| `RECALL_OIDC_TENANTS`, `RECALL_AUTH_TOKENS_FILE` | Name this tenant only. |
| `RECALL_REDIS_URL` | Its own Redis, or a Redis user limited to its own keys, which start with `RECALL_RATE_LIMIT_KEY_PREFIX`: give each tenant its own prefix. A shared one lets a stolen URL read and replace stored results of other tenants' keyed calls and spend their budgets. |
| `RECALL_EMBED_CACHE`, `RECALL_INDEX_ROOT`, ledgers and other files | Run each server as its own operating system user or container, with its own paths. |
| Object storage, secret store, embedding provider key | An identity that reads this tenant's objects and secrets only; a provider key of its own if its usage or logs matter. |

## Upgrade

A migration runs once per tenant database. For each tenant, repeat
[step 4](#4-create-the-schema-and-grant-the-roles) with the new version, then run the check in
[step 5](#5-check-the-boundary). Upgrade a tenant's database before you start its new server: RE-call
refuses to serve a schema at another version.

To upgrade pgvector, back up and [restore](#back-up-and-restore) into a new database, which gets the
installed version. `ALTER EXTENSION vector UPDATE` needs a superuser in a database that the tenant's
owner has already used.

## Back up and restore

Back up as a superuser. The tenant's owner cannot: row level security applies to it, and `pg_dump`
stops with an error rather than leave rows out. Keep PostgreSQL and `pg_dump` on their current minor
release: older ones had defects that let a database's owner run code during a dump
([CVE-2024-7348](https://www.postgresql.org/support/security/CVE-2024-7348/)).

```bash
pg_dump --format=custom --file=recall_acme.dump "$ADMIN/recall_acme"
```

⚠️ **The dump does not carry the boundary.** It holds the tenant's tables and their grants. It does
not hold the roles, which belong to the cluster, and `pg_restore` leaves out the right to connect
unless you pass `--create`. Restored into a database made with a plain `CREATE DATABASE`, it finishes
without an error and every other tenant's credential can connect. With `--create`, the revoke runs
last, after all the data has loaded. So restore into a database made by step 3:

1. If the old database is still there, move it aside:
   `ALTER DATABASE recall_acme RENAME TO recall_acme_old`. The check reports it until you drop it.
2. On a new cluster, run steps 1 and 2 first.
3. Run [step 3](#3-create-the-tenants-database), both blocks.
4. Load the dump as the tenant's owner, never as a superuser. Loading rows runs any function the
   owner role put in a constraint, so a dump taken after that role was stolen would run the thief's
   code as whoever restores it. `--no-comments` is there because the owner may not comment on the
   `vector` extension:

   ```bash
   export RECALL_MIGRATION_DSN=postgresql://recall_acme_owner@db.example.com:5432/recall_acme
   pg_restore --exit-on-error --no-comments --dbname="$RECALL_MIGRATION_DSN" recall_acme.dump
   ```

5. Run [step 4](#4-create-the-schema-and-grant-the-roles), then the check in
   [step 5](#5-check-the-boundary), before you start the server.

## If a tenant's credential is stolen

Treat everything in that tenant's database as disclosed and possibly changed. The thief can also
change the role's own password and its session defaults, so reset both. The serving and the writer
credential sit in the same process, so do this for both roles. In `psql "$ADMIN/postgres"`:

```sql
ALTER ROLE recall_acme_server NOLOGIN;
SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = 'recall_acme_server';
ALTER ROLE recall_acme_server RESET ALL;
ALTER ROLE recall_acme_server IN DATABASE recall_acme RESET ALL;
```

Set a new password with `\password recall_acme_server`, then `ALTER ROLE recall_acme_server LOGIN`.

**If it was the owner's credential,** new passwords are not enough. The thief may have left functions,
triggers, grants and database settings behind, and these work without any password. A function of the
owner's can even set the owner's new password to one the thief knows, so no tenant role may log in
until the old database is closed:

1. Run the SQL block above for all three roles, and leave all three `NOLOGIN` until step 3. Do not open
   the database as a superuser, and do not back it up to restore from.
2. In `psql "$ADMIN/postgres"`, move the old database aside and close it. If the rename says that other
   users are accessing the database, a session is still open: end it first.

   ```text
   ALTER DATABASE recall_acme RENAME TO recall_acme_old;
   ALTER DATABASE recall_acme_old ALLOW_CONNECTIONS false;
   ```

3. Set the three new passwords and allow the logins again.
4. Follow [Back up and restore](#back-up-and-restore) from its third step, with a dump from before the
   theft. Without one, run steps 3 to 5 of this guide and index the tenant's sources again.
5. Drop `recall_acme_old` when you no longer need it as evidence.

## What this does not cover

**These still reach every tenant:** a superuser, whoever controls the database host or its storage,
and any backup or snapshot of the whole cluster. A tenant's owner role reaches all of that tenant's
data and schema, but no other tenant's, as long as no superuser runs what that role left in the
database.

**A stolen credential can still learn about its neighbours.** PostgreSQL shows every role the names
of all databases and roles on the cluster, so use opaque tenant names if the customer list is
confidential. It also shows who is connected to which database, the settings stored for each role and
database, and per database activity counters, such as rows read and transactions committed. It does
not show the text of other roles' queries.

**It can still slow its neighbours down.** Tenants share the cluster's CPU, memory, disk and
connections. Connection limits bound only the last of these.

**What it costs to run:**

- One server process and one connection pool per tenant: 8 connections each by default, plus short
  separate connections for some operations. PostgreSQL allows 100 in total by default.
- One migration, one backup and one check per tenant. An empty migrated database took 9.7 MB on disk
  (PostgreSQL 18, pgvector 0.8.7, 2026-12-23).
- Nothing that needs several tenants in one database: one server for many tenants, and
  [federated retrieval](FEDERATED_RETRIEVAL.md) across them.
- There is no command that moves a tenant out of a shared database. Index its sources again in the
  new database; its fact history does not come along.

**What the tests cover.** `tests/test_tenant_databases.py` runs the SQL on this page and attacks it
with the raw credentials, on PostgreSQL 16 to 19 in CI, including after a migration and a restore. It
has not been tested on a managed service, where the administrator is not a superuser and some of
these statements may be refused, with a connection pooler, with the enterprise control plane, or with
a physical backup, a replica or `pg_upgrade`. No independent party has assessed it.
