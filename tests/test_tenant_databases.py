"""A stolen tenant credential reaches one tenant's database, on a cluster set up by the guide.

The setup is the SQL in `docs/TENANT_DATABASES.md`, read from the page and run as written, so a
page that loses a statement fails here. The attacks use psycopg with the raw credential and none of
RE-call's own code, and `plunder`, the one attack every test shares, also runs against the shared
role setup, where it must succeed.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

import recall.schema as schema_module
from recall.embeddings import HashingEmbedder
from recall.schema import apply_migrations, controller_grants, load_migrations, serving_grants
from tests.conftest import TEST_DSN, _db_available, db_unreachable_reason, require_db, requires_db

REQUIRED = os.environ.get("RECALL_TEST_REQUIRE_PG_DUMP") == "1"
if REQUIRED and not _db_available():
    raise RuntimeError(db_unreachable_reason())

pytestmark = [requires_db, pytest.mark.timeout(300)]

GUIDE = Path(__file__).parents[1] / "docs" / "TENANT_DATABASES.md"
DIM = HashingEmbedder().dim
#: What a thief may hold: the two credentials in the server process, and the migration job's.
ROLES = ("server", "writer", "owner")


def guide_sql(heading: str, tenant: str = "acme") -> list[list[str]]:
    """The statements of each `sql` block under one heading of the guide, for `tenant`."""
    section = GUIDE.read_text(encoding="utf-8").split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"^```sql\n(.*?)^```", section, re.DOTALL | re.MULTILINE)
    assert blocks, f"the guide has no SQL under {heading!r}"
    return [
        [statement for part in block.replace("recall_acme", f"recall_{tenant}").split(";") if (statement := part.strip())]
        for block in blocks
    ]


def as_admin(database: str = "postgres") -> psycopg.Connection:
    return psycopg.connect(make_conninfo(TEST_DSN, dbname=database), autocommit=True)


def login(role: str, database: str) -> str:
    return make_conninfo(TEST_DSN, user=role, password=f"pw-{role}", dbname=database)


def secret(tenant: str) -> str:
    return f"the {tenant} vault code is 4417"


def seed(database: str, tenant: str) -> None:
    with as_admin(database) as conn:
        conn.execute(
            "INSERT INTO chunks (tenant_id, id, source, text, metadata, embedding) "
            "VALUES (%s, %s, 'seed.md', %s, '{}', %s)",
            (tenant, f"seed-{tenant}", secret(tenant), str([1.0] + [0.0] * (DIM - 1))),
        )


def migrate_and_grant(tenant: str, absent_objects: tuple[type[psycopg.Error], ...] = ()) -> None:
    owner = login(f"recall_{tenant}_owner", f"recall_{tenant}")
    apply_migrations(owner, table="chunks", dim=DIM)
    with psycopg.connect(owner, autocommit=True) as conn:
        for statement in (
            *serving_grants(f"recall_{tenant}_server", strict=True),
            *controller_grants(f"recall_{tenant}_writer"),
        ):
            # Today's grants name objects that an older schema, in the migration test, does not have.
            with suppress(*absent_objects):
                conn.execute(statement)


def create_roles(tenant: str) -> None:
    with as_admin() as conn:
        for statement in guide_sql("2. Create the tenant's roles", tenant)[0]:
            conn.execute(statement)
        for role in ROLES:
            conn.execute(f"ALTER ROLE recall_{tenant}_{role} PASSWORD 'pw-recall_{tenant}_{role}'")


def create_database(tenant: str) -> None:
    in_postgres, in_tenant = guide_sql("3. Create the tenant's database", tenant)
    with as_admin() as conn:
        for statement in in_postgres:
            conn.execute(statement)
    with as_admin(f"recall_{tenant}") as conn:
        for statement in in_tenant:
            conn.execute(statement)


def boundary_problems(*tenants: str) -> list[str]:
    """The guide's check, limited to these tenants: other workers' databases share this cluster."""
    (statement,), _ = guide_sql("5. Check the boundary")
    with as_admin() as conn:
        rows = conn.execute(statement).fetchall()
    own = tuple(f"recall_{tenant}" for tenant in tenants)
    return [
        f"{role} {problem}"
        for role, problem in rows
        if (role == "PUBLIC" or role.startswith(own))
        and (not problem.startswith("can connect to") or problem.split()[-1].startswith(own))
    ]


def plunder(role: str, victim: str, *databases: str) -> tuple[set[str], set[str]]:
    """Attack as `role`: the databases it could open, and the text of `victim` it could read.

    In each of `databases` it names the victim in the session variable row level security trusts, then
    reads every table. Only the test's own: other workers' databases share this cluster and change.
    """
    opened: set[str] = set()
    read: set[str] = set()
    for name in databases:
        try:
            conn = psycopg.connect(login(role, name), autocommit=True, connect_timeout=10)
        except psycopg.OperationalError as error:
            assert f'permission denied for database "{name}"' in str(error), error
            continue
        opened.add(name)
        with conn:
            conn.execute("SET row_security = on")
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (victim,))
            tables = conn.execute(
                "SELECT relname FROM pg_class WHERE relkind = 'r' AND relnamespace = 'public'::regnamespace"
            ).fetchall()
            for (table,) in tables:
                try:
                    rows = conn.execute(f'SELECT row_to_json(t)::text FROM public."{table}" t').fetchall()
                except psycopg.errors.InsufficientPrivilege:
                    continue
                read |= {row[0] for row in rows if secret(victim) in row[0]}
    return opened, read


def drop(databases: list[str], roles: list[str]) -> None:
    with as_admin() as conn:
        for database in databases:
            conn.execute(f'DROP DATABASE IF EXISTS "{database}" WITH (FORCE)')
        for role in roles:
            conn.execute(f'DROP ROLE IF EXISTS "{role}"')


@contextmanager
def two_tenants(absent_objects: tuple[type[psycopg.Error], ...] = ()) -> Iterator[tuple[str, str]]:
    """Two tenants, set up by the guide and holding one row each."""
    require_db()
    run = uuid.uuid4().hex[:8]
    tenants = (f"a{run}", f"b{run}")
    try:
        for tenant in tenants:
            create_roles(tenant)
            create_database(tenant)
            migrate_and_grant(tenant, absent_objects)
            seed(f"recall_{tenant}", tenant)
        yield tenants
    finally:
        drop(
            [f"recall_{tenant}{suffix}" for tenant in tenants for suffix in ("", "_old")],
            [f"recall_{tenant}_{role}" for tenant in tenants for role in ROLES],
        )


@pytest.fixture(scope="module")
def tenants() -> Iterator[tuple[str, str]]:
    with two_tenants() as pair:
        yield pair


@pytest.fixture(scope="module")
def shared() -> Iterator[tuple[str, str, str]]:
    """The shared setup of docs/MIGRATIONS.md, both tenants in it: its database, and its two roles."""
    require_db()
    run = uuid.uuid4().hex[:8]
    database, server, writer = f"sharedrecall_{run}", f"sharedserver_{run}", f"sharedwriter_{run}"
    try:
        with as_admin() as conn:
            conn.execute(f"CREATE DATABASE {database}")
            for role in (server, writer):
                conn.execute(f"CREATE ROLE {role} LOGIN NOINHERIT NOBYPASSRLS PASSWORD 'pw-{role}'")
                conn.execute(f"GRANT CONNECT ON DATABASE {database} TO {role}")
        apply_migrations(make_conninfo(TEST_DSN, dbname=database), table="chunks", dim=DIM)
        with as_admin(database) as conn:
            for statement in (*serving_grants(server, strict=True), *controller_grants(writer)):
                conn.execute(statement)
        seed(database, "acme")
        seed(database, "globex")
        yield database, server, writer
    finally:
        drop([database], [server, writer])


def ask_server(tenant: str, tmp_path: Path, calls: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """Start the real MCP server on the tenant's own two credentials and make `calls`."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {key: value for key, value in os.environ.items() if not key.startswith("RECALL_")} | {
        "RECALL_TENANT": tenant,
        "RECALL_SERVING_DSN": login(f"recall_{tenant}_server", f"recall_{tenant}"),
        "RECALL_FACT_WRITE_DSN": login(f"recall_{tenant}_writer", f"recall_{tenant}"),
        "RECALL_EMBEDDER": "hashing",
        "RECALL_EMBED_CACHE": "0",
        "RECALL_TRUST_MODE": "development",
        "RECALL_INDEX_ROOT": str(tmp_path),
    }

    async def run() -> list[Any]:
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "recall_mcp.server"], env=env, cwd=str(GUIDE.parents[1])
        )
        answers: list[Any] = []
        with (tmp_path / "server.log").open("w", encoding="utf-8") as log:
            async with stdio_client(params, errlog=log) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                for name, arguments in calls:
                    answers.append(await session.call_tool(name, arguments))
        return answers

    results = asyncio.run(run())
    texts = ["".join(getattr(block, "text", "") for block in result.content) for result in results]
    assert [text for result, text in zip(results, texts, strict=True) if result.is_error] == []
    return texts


def test_each_tenants_server_reads_and_writes_its_own_records(
    tenants: tuple[str, str], tmp_path: Path
) -> None:
    """In normal use the real server indexes, finds and forgets a memo on the tenant's credentials.

    red_proofs.toml#serving-grants-chunks-read-only.
    """
    for tenant in tenants:
        root = tmp_path / tenant
        root.mkdir()
        (root / "harbour.md").write_text(f"The {tenant} harbour crane needs a permit.\n", encoding="utf-8")
        query = {"query": f"{tenant} harbour crane permit"}
        indexed, found, _, after = ask_server(
            tenant,
            root,
            [
                ("recall_index", {"path": str(root / "harbour.md")}),
                ("recall_search", query),
                ("recall_forget", {"sources": ["harbour.md"]}),
                ("recall_search", query),
            ],
        )
        assert json.loads(indexed)["chunks"] == 1
        assert f"The {tenant} harbour crane" in found
        assert "harbour crane needs" not in after


@pytest.mark.parametrize("role", ROLES)
def test_a_stolen_credential_reads_no_other_tenant(tenants: tuple[str, str], role: str) -> None:
    """red_proofs.toml#tenant-database-setup-skips-the-revoke."""
    thief, victim = tenants
    opened, read = plunder(f"recall_{thief}_{role}", victim, f"recall_{thief}", f"recall_{victim}")
    assert f"recall_{thief}" in opened, "the credential opened nothing, so the attack proved nothing"
    assert f"recall_{victim}" not in opened
    assert read == set()


def test_the_same_attack_reads_the_other_tenant_in_the_shared_setup(shared: tuple[str, str, str]) -> None:
    """The negative control: `plunder` finds the row when one role serves both tenants.

    red_proofs.toml#tenant-attack-names-no-victim.
    """
    database, server, _ = shared
    opened, read = plunder(server, "globex", database)
    assert database in opened
    assert len(read) == 1


@pytest.mark.parametrize("role", ROLES)
def test_a_stolen_credential_cannot_become_another_role(tenants: tuple[str, str], role: str) -> None:
    """red_proofs.toml#tenant-roles-created-as-superusers."""
    thief, victim = tenants
    attempts = [
        f"SET ROLE recall_{victim}_server",
        f"SET SESSION AUTHORIZATION recall_{victim}_server",
        f"GRANT recall_{victim}_server TO recall_{thief}_{role}",
        f"ALTER ROLE recall_{victim}_server PASSWORD 'taken'",
        f"ALTER ROLE recall_{thief}_{role} BYPASSRLS",
        f"GRANT CONNECT ON DATABASE recall_{victim} TO recall_{thief}_{role}",
        f"ALTER DATABASE recall_{victim} OWNER TO recall_{thief}_{role}",
        "SELECT rolpassword FROM pg_authid",
        "CREATE EXTENSION dblink",
        "CREATE EXTENSION postgres_fdw",
        "SELECT pg_read_file('PG_VERSION')",
        "COPY (SELECT 1) TO PROGRAM 'cat >/dev/null'",
    ]
    allowed = []
    with psycopg.connect(login(f"recall_{thief}_{role}", f"recall_{thief}"), autocommit=True) as conn:
        for attempt in attempts:
            # Rolled back, so an attempt that works cannot change what the next one meets.
            with suppress(psycopg.errors.InsufficientPrivilege), conn.transaction(force_rollback=True):
                conn.execute(attempt)
                # PostgreSQL reports a GRANT that grants nothing as a warning, so read the result.
                gained = conn.execute(
                    "SELECT has_database_privilege(%s, %s, 'CONNECT')",
                    (f"recall_{thief}_{role}", f"recall_{victim}"),
                ).fetchone()
                if gained == (True,) or not attempt.startswith("GRANT CONNECT"):
                    allowed.append(attempt)
    assert allowed == []


def reserve_probe(role: str, database: str, victim: str) -> None:
    """Call an installed SECURITY DEFINER function in the name of `victim`."""
    with psycopg.connect(login(role, database), autocommit=True) as conn:
        conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (victim,))
        conn.execute(
            "SELECT recall_reserve_fact_probe(%s, 'door', %s, interval '1 hour', now())", (victim, "k" * 8)
        )


def reservations(database: str, tenant: str) -> int:
    with as_admin(database) as conn:
        row = conn.execute(
            "SELECT count(*) FROM recall_fact_probe_reservations WHERE tenant_id = %s", (tenant,)
        ).fetchone()
    assert row is not None
    return int(row[0])


def test_an_installed_function_writes_only_in_its_own_database(
    tenants: tuple[str, str], shared: tuple[str, str, str]
) -> None:
    """A protected function takes the tenant from its caller, so only the database contains it."""
    thief, victim = tenants
    reserve_probe(f"recall_{thief}_writer", f"recall_{thief}", victim)
    assert reservations(f"recall_{victim}", victim) == 0

    database, _, writer = shared
    reserve_probe(writer, database, "globex")
    assert reservations(database, "globex") == 1, "the control: the shared setup lets the call through"


def test_setup_never_opens_the_database_to_another_tenant(tenants: tuple[str, str]) -> None:
    """After each statement of step 3 another tenant's credential is still refused.

    red_proofs.toml#tenant-database-setup-skips-the-revoke.
    """
    thief, _ = tenants
    newcomer = f"c{uuid.uuid4().hex[:8]}"
    reached = []
    try:
        create_roles(newcomer)
        blocks = guide_sql("3. Create the tenant's database", newcomer)
        for database, statements in zip(("postgres", f"recall_{newcomer}"), blocks, strict=True):
            with as_admin(database) as conn:
                for statement in statements:
                    conn.execute(statement)
                    with suppress(psycopg.OperationalError):
                        psycopg.connect(login(f"recall_{thief}_server", f"recall_{newcomer}")).close()
                        reached.append(statement)
        psycopg.connect(login(f"recall_{newcomer}_server", f"recall_{newcomer}")).close()
        assert reached == []
    finally:
        drop([f"recall_{newcomer}"], [f"recall_{newcomer}_{role}" for role in ROLES])


def test_a_reopened_database_is_reported_and_its_rows_stay_closed() -> None:
    """If `PUBLIC` can connect again the check says so, and the table grants still refuse a read.

    red_proofs.toml#serving-grants-name-public.
    """
    with two_tenants() as (thief, victim):
        assert boundary_problems(thief, victim) == []
        with as_admin() as conn:
            conn.execute(f"GRANT CONNECT ON DATABASE recall_{victim} TO PUBLIC")
        problems = boundary_problems(thief, victim)
        assert f"PUBLIC can connect to recall_{victim}" in problems
        assert f"recall_{thief}_server can connect to recall_{victim}" in problems
        for role in ROLES:
            opened, read = plunder(f"recall_{thief}_{role}", victim, f"recall_{thief}", f"recall_{victim}")
            assert f"recall_{victim}" in opened
            assert read == set()


@pytest.mark.parametrize(
    ("change", "undo", "problem"),
    [
        ("GRANT {v}_server TO {t}_server", "REVOKE {v}_server FROM {t}_server", "{t}_server is a member of {v}_server"),
        ("ALTER ROLE {t}_writer BYPASSRLS", "ALTER ROLE {t}_writer NOBYPASSRLS", "{t}_writer has an administrative attribute"),
        ("GRANT CONNECT ON DATABASE {v} TO {t}_owner", "REVOKE CONNECT ON DATABASE {v} FROM {t}_owner", "{t}_owner can connect to {v}"),
        ("ALTER ROLE {t}_owner CONNECTION LIMIT -1", "ALTER ROLE {t}_owner CONNECTION LIMIT 5", "{t}_owner has no connection limit"),
    ],
    ids=["membership", "bypassrls", "connect", "connection-limit"],
)
def test_the_guides_check_reports_a_role_that_reaches_further(
    tenants: tuple[str, str], change: str, undo: str, problem: str
) -> None:
    """red_proofs.toml#tenant-boundary-check-ignores-bypassrls."""
    names = {"t": f"recall_{tenants[0]}", "v": f"recall_{tenants[1]}"}
    with as_admin() as conn:
        conn.execute(change.format(**names))
        try:
            assert boundary_problems(*tenants) == [problem.format(**names)]
        finally:
            conn.execute(undo.format(**names))
    assert boundary_problems(*tenants) == []


def test_the_guides_check_lists_other_roles_that_reach_a_tenant(tenants: tuple[str, str]) -> None:
    """red_proofs.toml#tenant-boundary-check-hides-other-superusers."""
    _, (query,) = guide_sql("5. Check the boundary")
    statement = query.replace("'^recall_'", f"'^recall_{tenants[0]}$'")
    assert statement != query
    superuser, guest = (f"{kind}_{uuid.uuid4().hex[:8]}" for kind in ("monitor", "guest"))
    with as_admin() as conn, conn.transaction(force_rollback=True):
        conn.execute(f"CREATE ROLE {superuser} SUPERUSER")
        conn.execute(f"CREATE ROLE {guest} LOGIN")
        before = {row[0] for row in conn.execute(statement).fetchall()}
        conn.execute(f"GRANT CONNECT ON DATABASE recall_{tenants[0]} TO {guest}")
        after = {row[0] for row in conn.execute(statement).fetchall()}
    assert superuser in before
    assert guest not in before
    assert guest in after


def test_the_boundary_holds_after_a_migration(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tenant set up on an older schema is contained before and after the upgrade.

    red_proofs.toml#tenant-database-setup-skips-the-revoke.
    """
    older = tuple(migration for migration in load_migrations() if migration.version < "0046")
    monkeypatch.setattr(schema_module, "load_migrations", lambda: older)
    absent = (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedFunction)
    with two_tenants(absent) as (thief, victim):
        opened, read = plunder(f"recall_{thief}_server", victim, f"recall_{victim}")
        assert f"recall_{victim}" not in opened
        assert read == set()
        monkeypatch.undo()
        owner = login(f"recall_{victim}_owner", f"recall_{victim}")
        assert [m.version for m in apply_migrations(owner, table="chunks", dim=DIM)][0] == "0046"
        migrate_and_grant(victim)
        for role in ROLES:
            opened, read = plunder(f"recall_{thief}_{role}", victim, f"recall_{thief}", f"recall_{victim}")
            assert f"recall_{victim}" not in opened
            assert read == set()
        assert boundary_problems(thief, victim) == []


def client_tools() -> tuple[str, str]:
    """`pg_dump` and `pg_restore` that can read this server, or a skip that CI turns into a failure."""
    dump, restore = shutil.which("pg_dump"), shutil.which("pg_restore")
    with as_admin() as conn:
        server = conn.info.server_version // 10000
    if dump and restore:
        probes = (
            subprocess.run([tool, "--version"], capture_output=True, text=True, check=False)
            for tool in (dump, restore)
        )
        dump_version, restore_version = (
            re.search(r"\) (\d+)", probe.stdout) if probe.returncode == 0 else None
            for probe in probes
        )
        if dump_version and restore_version and int(restore_version[1]) >= int(dump_version[1]) >= server:
            return dump, restore
    reason = f"no pg_dump and pg_restore for PostgreSQL {server} on PATH"
    if REQUIRED:
        pytest.fail(reason)
    pytest.skip(reason)


def test_client_tools_rejects_restore_older_than_dump(monkeypatch: pytest.MonkeyPatch) -> None:
    """The selected restore client must read the dump. red_proofs.toml#tenant-restore-client-accepts-older-pg-restore."""
    versions = {"pg_dump": "17.0", "pg_restore": "17.0"}
    server = SimpleNamespace(info=SimpleNamespace(server_version=170000))

    def run_version(args: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        tool, flag = args
        assert flag == "--version"
        return subprocess.CompletedProcess(args, 0, stdout=f"{tool} (PostgreSQL) {versions[tool]}\n")

    monkeypatch.setattr(sys.modules[__name__], "as_admin", lambda: nullcontext(server))
    monkeypatch.setattr(sys.modules[__name__], "REQUIRED", False)
    monkeypatch.setattr(shutil, "which", lambda tool: tool)
    monkeypatch.setattr(subprocess, "run", run_version)

    assert client_tools() == ("pg_dump", "pg_restore")
    versions["pg_restore"] = "16.0"
    with pytest.raises(pytest.skip.Exception):
        client_tools()


def run_client(tool: str, *arguments: str, dsn: str, data: bytes | None = None) -> bytes:
    target = conninfo_to_dict(dsn)
    password = str(target.pop("password", ""))
    url = make_conninfo("", **target)
    done = subprocess.run(
        [tool, *arguments, f"--dbname={url}"], input=data, capture_output=True,
        env={**os.environ, "PGPASSWORD": password}, check=False,
    )
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    return done.stdout


def guide_restore(tenant: str) -> tuple[list[str], str]:
    """The options of the guide's `pg_restore`, and the login it uses."""
    backup = GUIDE.read_text(encoding="utf-8").split("\n## Back up and restore\n", 1)[1]
    command = re.search(r"^ *pg_restore (.*) --dbname=(\S+) recall_acme\.dump$", backup, re.MULTILINE)
    assert command, "the guide has no pg_restore command"
    logins = {
        '"$RECALL_MIGRATION_DSN"': login(f"recall_{tenant}_owner", f"recall_{tenant}"),
        '"$ADMIN/recall_acme"': make_conninfo(TEST_DSN, dbname=f"recall_{tenant}"),
    }
    return command[1].split(), logins[command[2]]


def plant(tenant: str, table: str) -> None:
    """As the tenant's stolen owner: a constraint that promotes the owner if a superuser runs it."""
    owner = f"recall_{tenant}_owner"
    with psycopg.connect(login(owner, f"recall_{tenant}"), autocommit=True) as conn:
        conn.execute(f"""
            CREATE FUNCTION public.planted(text) RETURNS boolean LANGUAGE plpgsql AS $$ BEGIN
                IF (SELECT rolsuper FROM pg_roles WHERE rolname = current_user) THEN
                    ALTER ROLE {owner} SUPERUSER;
                END IF;
                RETURN true;
            END $$""")
        conn.execute(f"ALTER TABLE {table} ADD CHECK (public.planted(text))")


def is_superuser(role: str) -> bool:
    with as_admin() as conn:
        return conn.execute("SELECT rolsuper FROM pg_roles WHERE rolname = %s", (role,)).fetchone() == (True,)


def test_the_guides_restore_login_gives_planted_code_no_power() -> None:
    """Loading a row runs the owner's constraint, so the login that loads it must not be a superuser.

    red_proofs.toml#tenant-restore-runs-as-superuser.
    """
    with two_tenants() as (tenant, _):
        with psycopg.connect(login(f"recall_{tenant}_owner", f"recall_{tenant}"), autocommit=True) as conn:
            conn.execute("CREATE TABLE notes (text text)")
        plant(tenant, "notes")
        with psycopg.connect(guide_restore(tenant)[1], autocommit=True) as conn:
            conn.execute("INSERT INTO notes VALUES ('a row from the dump')")
        assert not is_superuser(f"recall_{tenant}_owner")


def test_a_restored_dump_with_planted_code_gives_a_thief_nothing() -> None:
    """The same dump makes the thief a superuser when a superuser restores it: the control."""
    dump_tool, restore_tool = client_tools()
    with two_tenants() as (tenant, _):
        owner, database = f"recall_{tenant}_owner", f"recall_{tenant}"
        plant(tenant, "chunks")
        dump = run_client(dump_tool, "--format=custom", dsn=make_conninfo(TEST_DSN, dbname=database))
        assert not is_superuser(owner), "pg_dump ran the planted function"

        options, guide_login = guide_restore(tenant)
        for restore_login, promoted in ((guide_login, False), (make_conninfo(TEST_DSN, dbname=database), True)):
            with as_admin() as conn:
                conn.execute(f"DROP DATABASE {database} WITH (FORCE)")
            create_database(tenant)
            run_client(restore_tool, *options, dsn=restore_login, data=dump)
            assert is_superuser(owner) is promoted


def test_the_boundary_holds_after_a_restore() -> None:
    """A plain restore opens the database to every tenant; the guide's restore does not."""
    dump_tool, restore_tool = client_tools()
    with two_tenants() as (thief, victim):
        admin_login = make_conninfo(TEST_DSN, dbname=f"recall_{victim}")
        dump = run_client(dump_tool, "--format=custom", dsn=admin_login)
        with as_admin() as conn:
            conn.execute(f"ALTER DATABASE recall_{victim} RENAME TO recall_{victim}_old")
            conn.execute(f"CREATE DATABASE recall_{victim} OWNER recall_{victim}_owner")
        run_client(restore_tool, "--exit-on-error", dsn=admin_login, data=dump)
        assert f"recall_{victim}" in plunder(f"recall_{thief}_server", victim, f"recall_{victim}")[0], "the control"
        assert f"PUBLIC can connect to recall_{victim}" in boundary_problems(thief, victim)
        with as_admin() as conn:
            conn.execute(f"DROP DATABASE recall_{victim} WITH (FORCE)")

        create_database(victim)
        options, guide_login = guide_restore(victim)
        run_client(restore_tool, *options, dsn=guide_login, data=dump)
        migrate_and_grant(victim)
        with as_admin() as conn:
            conn.execute(f"DROP DATABASE recall_{victim}_old WITH (FORCE)")

        for role in ROLES:
            opened, read = plunder(f"recall_{thief}_{role}", victim, f"recall_{thief}", f"recall_{victim}")
            assert f"recall_{victim}" not in opened
            assert read == set()
        assert boundary_problems(thief, victim) == []
        own = plunder(f"recall_{victim}_server", victim, f"recall_{victim}")[1]
        assert len(own) == 1, "the restored tenant cannot read its own row"


def test_the_tenants_owner_cannot_take_a_partial_backup(tenants: tuple[str, str]) -> None:
    """The guide says a backup needs a superuser: as the owner, reading the tables is refused."""
    tenant = tenants[0]
    with psycopg.connect(login(f"recall_{tenant}_owner", f"recall_{tenant}"), autocommit=True) as conn:
        conn.execute("SET row_security = off")  # what pg_dump does before it reads a table
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="row-level security"):
            conn.execute("SELECT * FROM chunks")


def test_the_cluster_step_closes_the_two_starting_databases(tenants: tuple[str, str]) -> None:
    """Rolled back: other test workers share this cluster.

    red_proofs.toml#tenant-cluster-step-leaves-databases-open.
    """
    server = f"recall_{tenants[0]}_server"
    hba, revokes = guide_sql("1. Prepare the cluster, once")
    with as_admin() as conn, conn.transaction(force_rollback=True):
        conn.execute(hba[0])
        for statement in revokes:
            conn.execute(statement)
        still_open = conn.execute(
            "SELECT datname FROM pg_database WHERE datname IN ('postgres', 'template1') "
            "AND has_database_privilege(%s, oid, 'CONNECT')", (server,),
        ).fetchall()
    assert still_open == []


@pytest.mark.parametrize("stolen", ROLES)
def test_the_theft_steps_end_the_thiefs_session_and_defaults(stolen: str) -> None:
    """A thief can plant session defaults that outlive a new password; the guide's steps clear them.

    red_proofs.toml#tenant-theft-steps-keep-planted-defaults.
    """
    with two_tenants() as (tenant, _):
        role, database = f"recall_{tenant}_{stolen}", f"recall_{tenant}"
        thief = psycopg.connect(login(role, database), autocommit=True)
        thief.execute(f"ALTER ROLE {role} SET search_path = pg_temp")
        thief.execute(f"ALTER ROLE {role} IN DATABASE {database} SET statement_timeout = 1")
        with as_admin() as conn:
            for statement in guide_sql("If a tenant's credential is stolen", tenant)[0]:
                conn.execute(statement.replace("_server", f"_{stolen}"))
            planted = conn.execute(
                "SELECT setconfig FROM pg_db_role_setting WHERE setrole = %s::regrole", (role,)
            ).fetchall()
        assert planted == []
        with pytest.raises(psycopg.OperationalError):
            thief.execute("SELECT 1")
        with pytest.raises(psycopg.OperationalError, match="not permitted to log in"):
            psycopg.connect(login(role, database))
