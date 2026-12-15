"""`recall doctor`: one command that says which of the six things is wrong.

**Why this exists.** Six independent failures in this product present to the user as one of two
symptoms, and neither symptom names its cause:

| What is actually wrong | What the user sees |
|---|---|
| `recall-mcp` is not on the PATH the agent client sees | the tools are absent |
| the MCP server is registered but not approved by the client | the tools are absent (NOT checked here: `claude mcp list` is the only thing that reports approval state) |
| the database is unreachable | the tools are absent (startup raised into a log nobody reads) |
| migrations are pending | the tools are absent |
| the table or tenant names a corpus nobody indexed | `0 relevant memory hit(s)` |
| the corpus is uncalibrated and the server is strict | `DEGRADED:INDEX_NOT_READY` |

Only the last of those names itself. The fifth is the worst, because a well-formed empty answer is
indistinguishable from an empty corpus, and it was live on the documented quickstart-to-plugin path
until 2026-08-25: the plugin collected a DSN, a tenant and a trust mode, `recall quickstart` had
written to `quickstart_chunks`, and nothing anywhere read a table. One session measured
`recall_search` returning zero hits against a database that held the corpus, with no error printed
by anything.

A person hitting any of these has no ordering to work through and no command to run. That is what
this is: **it inspects, it explains, and it writes nothing at all.**

Four decisions, each of which is a place this would otherwise go wrong.

**It never constructs an embedder.** `resolve_embedder("fastembed")` downloads a model on a cold
cache, and a diagnostic that takes minutes and 130 MB of network before its first line is one
people stop running. The embedder is reported by NAME and its backend by importability; the vector
width comes from the database, which is where the width that actually matters lives.

**It reads the database rather than the configuration wherever both could answer.** A config file
records what somebody intended; `pg_attribute` and `count(*)` record what is true. The whole value
of the corpus check is that it can contradict the configuration.

**It never writes, not even a fix it is certain of.** Every check carries the command that repairs
it, and the operator runs it. A doctor that repairs is a doctor nobody can run to find out what is
wrong, because running it changes the answer.

**Exit status separates blocked from imperfect.** A missing calibration and an unapproved MCP
server are warnings: the product works, less well. An unreachable database is a failure. Exiting
non-zero on every imperfection would make the exit code useless in a script, which is the only
place an exit code is read.
"""

from __future__ import annotations

import importlib  # exposed for compatibility with doctor dependency probe tests
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from recall.capabilities import probe, requirements_for
from recall.doctor_corpus import (
    STATEMENT_TIMEOUT_MS,
    _corpus_checks,
    _embedding_width,
    _generation_corpus_check,
    managed_table_repair,
)
from recall.doctor_corpus import (
    _chunk_tables as _chunk_tables,
)
from recall.doctor_result import MARKERS as MARKERS
from recall.doctor_result import Check, Status, repair_command
from recall.store import (
    DEFAULT_TABLE,
    DEFAULT_TENANT,
    TENANT_GUC,
    redacted_dsn,
    scrub_dsn_secrets,
)

__all__ = [
    "Check",
    "Report",
    "Status",
    "run_checks",
]

#: Console scripts a working install places on PATH. `recall-mcp` and `recall-hooks` are the two
#: the Claude Code plugin invokes BY BARE NAME: a plugin's manifest is written once and shipped to
#: every machine, so it cannot name an interpreter, and a marketplace install with no
#: `pip install recall-rag` behind it fails to spawn its own server with nothing said about why.
CONSOLE_SCRIPTS = ("recall", "recall-mcp", "recall-hooks")


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, check: Check) -> Check:
        self.checks.append(check)
        return check

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def warned(self) -> list[Check]:
        return [c for c in self.checks if c.status == "warn"]

    def exit_code(self) -> int:
        """Non-zero only when something is BLOCKED, never merely imperfect.

        An uncalibrated corpus and an unregistered client are `warn`, because the product works
        without them. If this returned 1 for those, every CI job that ran it would have to ignore
        the exit code, which is the same as not having one.
        """
        return 1 if self.failed else 0

    def render(self) -> str:
        lines = [c.render() for c in self.checks]
        lines.append("")
        if self.failed:
            lines.append(
                f"{len(self.failed)} blocking problem(s). Fix the first one and run this again: "
                "later checks are skipped when an earlier one makes them unanswerable."
            )
        elif self.warned:
            lines.append(f"Nothing is blocked. {len(self.warned)} thing(s) could be better.")
        else:
            lines.append("Everything this can check is healthy.")
        return "\n".join(lines)


def _python_check() -> Check:
    version = ".".join(str(p) for p in sys.version_info[:3])
    if sys.version_info < (3, 11, 5):
        return Check(
            "python",
            "fail",
            f"{version} at {sys.executable}; recall needs 3.11.5 or newer",
            "install recall into an interpreter running Python 3.11.5 or newer",
        )
    return Check("python", "ok", f"{version} at {sys.executable}")


def _package_check() -> Check:
    from recall.version import __version__

    return Check("recall package", "ok", f"{__version__} from {Path(__file__).parent}")


def _console_scripts_check() -> Check:
    """⛔ The check that explains a plugin install with no tools, and nothing else does.

    `shutil.which` resolves against this process's PATH, which is not necessarily the client's.
    That weakens the check in one direction only, and the useful direction: an absent script here
    is conclusive, while a present one is merely likely. It is stated that way rather than
    overclaimed.
    """
    missing = [name for name in CONSOLE_SCRIPTS if shutil.which(name) is None]
    if not missing:
        return Check(
            "console scripts",
            "ok",
            f"{', '.join(CONSOLE_SCRIPTS)} all resolve on PATH",
        )
    return Check(
        "console scripts",
        "fail",
        f"not on PATH: {', '.join(missing)}. The Claude Code plugin invokes recall-mcp and "
        "recall-hooks by bare name, so it cannot start them",
        'pip install "recall-rag[fastembed]" into the interpreter whose scripts directory is on '
        "PATH, or add that scripts directory to PATH",
    )


def _embedder_check(embedder_name: str) -> Check:
    """Report the embedder without building one, because building one downloads a model.

    A cold `fastembed` costs about 130 MB and a first-run wait. A diagnostic people will not wait
    for is a diagnostic people do not run, so this answers the question that can be answered
    cheaply (is the backend even installed?) and leaves the width to the database check, which
    reads the width that is actually in force.
    """
    # Keep the importlib module exposed for callers that patch the standard probe during tests.
    _ = importlib.util.find_spec
    requirements = requirements_for(embedder_name)
    if not requirements:
        # `hashing` and anything unrecognised. Hashing needs nothing; an unknown spelling is the
        # CLI's error to raise when it resolves, not this command's to guess at.
        return Check("embedder", "ok", f"{embedder_name} (no optional backend needed)")
    for requirement in requirements:
        diagnostic = probe(requirement)
        if not diagnostic.ok:
            extra = requirement.package or requirement.target
            return Check(
                "embedder",
                "fail",
                f"{embedder_name} needs {requirement.name!r}: {diagnostic.detail}",
                diagnostic.remediation or f'pip install "recall-rag[{extra}]"',
            )
    names = ", ".join(requirement.target for requirement in requirements)
    return Check("embedder", "ok", f"{embedder_name} ({names} available; not loaded)")


def _docker_check() -> Check:
    from recall.quickstart import docker_unavailable_reason

    reason = docker_unavailable_reason()
    if reason:
        return Check(
            "docker",
            "warn",
            reason.splitlines()[0],
            "only needed for `recall quickstart` and the managed stack; an existing PostgreSQL "
            "with pgvector works without it",
        )
    return Check("docker", "ok", "available")


def _connect(dsn: str, *, tenant: str | None = None) -> Any:
    """Open the diagnostic connection in the same tenant context every real reader uses.

    ⛔ **Setting the GUC is not optional, and omitting it made this command LIE.** The chunk table
    carries `ENABLE` and `FORCE ROW LEVEL SECURITY` with
    `USING (tenant_id = current_setting('recall.tenant_id', true))`. Two-argument `current_setting`
    returns NULL when the GUC is unset, so the predicate is NULL for every row and every row is
    invisible: no error, just zero. `PgVectorStore._prepare` sets it on every connection it opens
    and `recall.pool` sets it on every checkout. This function did not.

    Measured 2026-08-26, one database holding one chunk, same table and tenant, two roles:

        role recall      (superuser)                OK    corpus  1 chunk(s)       exit 0
        role doctorprobe (NOSUPERUSER NOBYPASSRLS)  FAIL  corpus  holds NO chunks  exit 1

    FORCE means even the table owner is subject, so the false answer appeared on exactly the roles
    `docs/MIGRATIONS.md` tells operators to serve with. Every doctor test used a fake connection,
    and `docker-compose.yml` ships `POSTGRES_USER=recall`, the cluster superuser, so nothing saw it.

    🔑 **Why this was a P1 rather than a wrong number: the repair it printed was
    `recall index <folder>`, and `recall index` PRUNES sources that have vanished from disk.** A
    user on a correctly hardened install was told their full corpus was empty and handed a command
    that can delete it.

    `autocommit` because every statement here is a read and nothing needs a shared snapshot; it
    also keeps a failed statement from poisoning the rest of the report, and makes the per-scan
    `SET LOCAL` scope the way its comment claims rather than surviving to the end of an enclosing
    transaction.
    """
    import psycopg

    conn = psycopg.connect(dsn, connect_timeout=5, autocommit=True)
    try:
        conn.execute(f"SET statement_timeout = {STATEMENT_TIMEOUT_MS}")
        if tenant is not None:
            conn.execute(f"SELECT set_config('{TENANT_GUC}', %s, false)", (tenant,))
    except BaseException:  # BROAD-CATCH: cleanup-only
        conn.close()
        raise
    return conn


def _database_checks(dsn: str, conn: Any) -> Iterator[Check]:
    """Facts about the server, given a connection the caller already opened.

    ⚠️ Takes the connection rather than opening one, and that is not tidiness. This and
    `_corpus_checks` used to open one each, so a database that was down cost the reader TWO connect
    timeouts back to back before the first line appeared. The one person guaranteed to be on that
    path is the one whose database is broken, which is the entire audience for this command.

    The DSN is still passed, for the redacted display name only. `redacted_dsn` is what keeps a
    real password out of the reader's scrollback, and a connection object cannot be asked for the
    string that made it without recovering the password with it.
    """
    from recall.schema import PGVECTOR_MIN_VERSION, pgvector_version_problem

    version = conn.execute("SELECT version()").fetchone()
    assert version is not None
    yield Check("database", "ok", f"{version[0].split(',')[0]} at {redacted_dsn(dsn)}")

    installed = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    if installed is None:
        available = conn.execute(
            "SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"
        ).fetchone()
        yield Check(
            "pgvector",
            "fail",
            "the vector extension is not installed in this database"
            + ("" if available else ", and the server does not ship it"),
            # ⚠️ Worded to AGREE with `recall/wizard/database.py::_check_vector`, the other
            # command that reports on this exact condition. Two commands giving an operator two
            # different repairs for one state is the confusion this project keeps paying for.
            # Deduplicating the two modules is a design change and is filed separately; making the
            # strings agree needed no design decision, so it is done here.
            "run `CREATE EXTENSION vector;` in this database, then re-run"
            if available
            else (
                "install the pgvector package for this PostgreSQL (for example `apt install "
                "postgresql-16-pgvector`), or use an image that carries it such as "
                "pgvector/pgvector:pg18, then `CREATE EXTENSION vector;`. On a managed or remote "
                "server this is a job for whoever administers it."
            ),
        )
    elif problem := pgvector_version_problem(str(installed[0])):
        yield Check(
            "pgvector",
            "fail",
            problem,
            f"install a pgvector package of {'.'.join(map(str, PGVECTOR_MIN_VERSION))} or newer "
            "for this PostgreSQL, then run `ALTER EXTENSION vector UPDATE;` in this database",
        )
    else:
        yield Check("pgvector", "ok", f"extension version {installed[0]}")


def _stemmer_check(conn: Any, tenant: str, generation_id: str) -> Check:
    """Whether this server stems words the way the server that built the active generation did.

    The trust gate refuses a drifted generation with LINEAGE_MISMATCH; this names the cause and
    the repair before a search meets it.
    """
    from recall.generation_store import stemmer_probes

    row = stemmer_probes(conn, tenant, generation_id)
    if row is None or row[0] is None:
        return Check(
            "text stemmer",
            "ok",
            f"generation {generation_id} predates the stemmer record; rebuild it after any "
            "PostgreSQL major upgrade",
        )
    if row[0] != row[1]:
        return Check(
            "text stemmer",
            "fail",
            f"generation {generation_id} was stemmed by a different PostgreSQL text search "
            "stemmer than this server's, so strict search refuses it with LINEAGE_MISMATCH",
            "build and promote a new generation on this server (`recall generation build`), "
            "then calibrate and publish it",
        )
    return Check("text stemmer", "ok", f"this server stems as generation {generation_id} was built")


def _generation_calibration_check(
    dsn: str, tenant: str, generation_id: str, *, strict: bool, conn: Any = None
) -> Check:
    """The calibration bound to the tenant's active generation, which is what the server serves by.

    A generation tenant's calibration lives in the database (`recall calibration calibrate
    --generation ... --publish`), never in the legacy `calibration.json` that `_calibration_check`
    reads, so on such a tenant that check reported "none fitted" beside a certified calibration.
    Still a warning when not certified, for the reason `_calibration_check` gives.
    """
    from recall.generations import GenerationManager

    status = GenerationManager(dsn, tenant).calibration_status_for(generation_id, conn=conn)
    if status == "certified":
        return Check("calibration", "ok", f"certified for active generation {generation_id}")
    return Check(
        "calibration",
        "warn",
        f"{status} for active generation {generation_id}"
        + (
            ", and this server is STRICT, so it will refuse queries until a certified one is published"
            if strict
            else ", and this server is in development mode, so queries answer as DEGRADED"
        ),
        repair_command(
            "calibration calibrate --queries <labelled queries.json> --publish",
            before=(("--tenant", tenant),), after=(("--generation", generation_id),),
        ),
    )


def _calibration_check(embedder_name: str, *, strict: bool, dsn: str) -> Check:
    """A missing calibration is a WARNING in every mode, and the docs are why.

    ⚠️ **This returned `fail` under the default mode, which made five published sentences false.**
    `README.md`, `docs/API.md`, `recall/cli_commands/doctor_cmd.py`, `site/troubleshooting.html`
    and `CHANGELOG.md` all promise the exit code means BLOCKED and that "a missing calibration will
    not fail a script". `RECALL_TRUST_MODE` defaults to strict, so an ordinary uncalibrated install
    exited 1 and every one of those sentences was wrong.

    Of the two ways to reconcile that, the docs describe the better behaviour and the code was
    changed to match. An uncalibrated corpus is the honest starting state of every fresh install:
    `recall quickstart` builds one deliberately. Exiting non-zero on it would make the exit code
    fire on the common case, and a code that fires on the common case is one every script learns
    to ignore, which is the same as not having one. The strictness is still REPORTED, because it
    is what decides whether queries are refused.

    `strict` is passed in rather than re-derived: the rule lives in `TrustPolicy.from_env`, and
    this module had hand-rolled it twice (F22).
    """
    from recall.calibration import load_for, resolved_path

    try:
        # Named in every outcome: with RECALL_CALIBRATION unset the file is relative to the
        # working directory, so the same check run from two directories reads two files.
        where = resolved_path()
        calibration = load_for(embedder_name)
    except Exception as exc:  # BROAD-CATCH: fail-open
        return Check(
            "calibration",
            "warn",
            f"could not be read: {scrub_dsn_secrets(f'{type(exc).__name__}: {exc}', dsn)}",
        )
    if calibration is None:
        return Check(
            "calibration",
            "warn",
            f"none fitted for {embedder_name!r} at {where}"
            + (
                ", and this server is STRICT, so it will refuse every query until one is published"
                if strict
                else ", and this server is in development mode, so queries answer as DEGRADED"
            ),
            "recall wizard   (builds, calibrates and publishes a generation)",
        )
    return Check(
        "calibration", "ok",
        f"legacy file measurement, threshold {calibration.threshold:.3f} for {embedder_name} at {where}. "
        "Strict PostgreSQL retrieval requires a published generation calibration",
    )


def _migration_check(dsn: str, *, table: str, dim: int | None, conn: Any = None) -> Check:
    """Ask `schema_status` whether migrations are pending, which is what the server refuses on.

    ⛔ **The check named `schema` never asked this, and "migrations are pending" is one of the six
    symptoms this module's own docstring says the command separates.** The MCP server's lifespan
    (`recall_mcp/server_lifespan.py`) calls `schema_status` at startup and raises `SchemaTooOld`, which an MCP client renders as a
    server with no tools. So a user in exactly that state ran the diagnostic written for it and was
    told the schema was fine.

    `schema_status` runs only SELECTs on the diagnostic connection.
    """
    from recall.schema import (
        ManagedTableName, MigrationChecksumMismatch, SchemaError, schema_status,
    )

    if dim is None:
        return Check(
            "migrations",
            "skip",
            "skipped: this table records no embedding width, so the migration check has no "
            "dimension to ask about",
        )
    try:
        status = schema_status(dsn, table=table, dim=dim, conn=conn)
    except ManagedTableName as exc:
        return Check("migrations", "fail", str(exc), managed_table_repair(table))
    except SchemaError as exc:
        # SchemaTooNew and MigrationChecksumMismatch both land here. The first means the install
        # and the database disagree about who is ahead; the second has its own repair below.
        # Reporting the exception verbatim is more useful than any summary this function could
        # write.
        return Check(
            "migrations",
            "fail",
            f"{type(exc).__name__}: {scrub_dsn_secrets(str(exc), dsn)}",
            (
                # Another recall version would not help: the applied migration and this
                # install's file of the same number disagree about their bytes.
                "a migration file changed after this database applied it, or the database was "
                "edited by hand; find which before changing anything, and never re-stamp the "
                "checksum over a schema that may differ"
                if isinstance(exc, MigrationChecksumMismatch)
                else "upgrade or downgrade recall so it matches this database, then re-run"
            ),
        )
    except Exception as exc:  # BROAD-CATCH: fail-open
        return Check(
            "migrations",
            "warn",
            f"could not be read: {scrub_dsn_secrets(f'{type(exc).__name__}: {exc}', dsn)}",
        )
    if status.compatible:
        return Check("migrations", "ok", f"{table!r} is at the schema this install expects")
    pending = [m.version for m in status.pending]
    return Check(
        "migrations",
        "fail",
        f"{len(pending)} migration(s) pending on {table!r}: {pending}. The MCP server refuses to "
        "start in this state, which a client shows as a server with no tools",
        f"recall --table {table} --migration-dsn <owner dsn> schema apply",
    )


def _claude_code_checks(project_root: Path) -> Iterator[Check]:
    import json

    from recall.claude_code import claude_code_detected, client_config_path

    if not claude_code_detected():
        yield Check("claude code", "skip", "no Claude Code install found on this machine")
        return
    config = client_config_path()
    if not config.is_file():
        yield Check(
            "claude code",
            "warn",
            f"detected, but {config} does not exist yet",
            "recall setup   (registers the MCP server and installs the session hooks)",
        )
        return
    try:
        document = json.loads(config.read_text(encoding="utf-8"))
    except Exception as exc:  # BROAD-CATCH: fail-open
        yield Check("claude code", "warn", f"{config} could not be parsed: {type(exc).__name__}")
        return
    if not isinstance(document, dict) or not isinstance(document.get("projects", {}), dict):
        yield Check("claude code", "warn", f"{config} has an invalid document or projects shape")
        return
    recall_servers: set[str] = set()
    invalid = False
    for key, project in document.get("projects", {}).items():
        try:
            matches = Path(key).resolve() == project_root.resolve()
        except (OSError, ValueError):
            matches = False
        if not matches:
            continue
        if not isinstance(project, dict) or not isinstance(project.get("mcpServers", {}), dict):
            yield Check("claude code", "warn", f"{config} has an invalid project or mcpServers shape")
            invalid = True
            continue
        for name, block in project.get("mcpServers", {}).items():
            try:
                if _is_recall_server(block):
                    recall_servers.add(name)
            except ValueError:
                yield Check("claude code", "warn", f"{config} has invalid MCP args for {name!r}")
                invalid = True
    if recall_servers:
        yield Check(
            "claude code",
            "ok",
            f"MCP server(s) registered for this project: {', '.join(sorted(recall_servers))}",
        )
    elif not invalid:
        yield Check(
            "claude code",
            "warn",
            f"no recall MCP server in the LOCAL scope of {project_root}. A plugin install or a "
            "user-scope server lives elsewhere in the client config and is not checked here, so "
            "this is not proof that nothing is registered",
            "claude mcp list   (names the scope and the approval state, which this cannot), "
            "then recall setup or /plugin marketplace add GiulioDER/RE-call",
        )


def _is_recall_server(block: object) -> bool:
    """Recognise a recall server block however it was written.

    Three spellings are in the wild and all three are ours: `recall-mcp` as a console script, and
    `python -m recall_mcp.server` written either by the wizard or by hand. Matching only the first
    would report a hand-registered server as absent, which is the false negative that sends
    somebody re-running an installer that already worked.
    """
    if not isinstance(block, dict):
        return False
    from recall.wizard.wiring import is_frozen_mcp_launcher

    command = str(block.get("command", ""))
    argv = block.get("args", [])
    if not isinstance(argv, (list, tuple)) or any(not isinstance(arg, str) for arg in argv):
        raise ValueError("MCP args must be a sequence of strings")
    args = " ".join(argv)
    return "recall-mcp" in command or "recall_mcp" in args or is_frozen_mcp_launcher(command, argv)


def _server_config_check(table: str, tenant: str) -> Check | None:
    configured_table = os.environ.get("RECALL_TABLE")
    configured_tenant = os.environ.get("RECALL_TENANT")
    if configured_table is None and configured_tenant is None:
        return None
    server_table = (configured_table or "").strip() or DEFAULT_TABLE
    server_tenant = DEFAULT_TENANT if configured_tenant is None else configured_tenant
    if (server_table, server_tenant) == (table, tenant):
        return None
    return Check(
        "server config", "warn",
        f"this report is for {table!r}/{tenant!r}, but RECALL_TABLE/RECALL_TENANT in this "
        f"environment point the MCP server at {server_table!r}/{server_tenant!r}",
        repair_command("doctor", before=(("--table", server_table), ("--tenant", server_tenant))),
    )


def _trust_mode_check(strict: bool) -> Check:
    return Check(
        "trust mode",
        "ok",
        "strict (refuses an uncalibrated corpus)"
        if strict
        else "development (answers an uncalibrated corpus as DEGRADED)",
    )


def _add_database_report(
    report: Report, dsn: str, *, table: str, tenant: str, uses_generation: bool, strict: bool
) -> Check | None:
    """Add the database, corpus and migration checks; return the generation calibration check.

    ONE connection for the server facts and the corpus counts both, opened here so an unreachable
    database is reported once and waited for once. See `_database_checks`.
    """
    generation_calibration: Check | None = None
    try:
        conn = _connect(dsn, tenant=tenant)
    except Exception as exc:  # BROAD-CATCH: fail-open
        # ⛔ `scrub_dsn_secrets`, not only `redacted_dsn`, and the difference is a real leak.
        # `redacted_dsn` cleans the string WE format; the password can be inside the EXCEPTION,
        # which psycopg builds from the connection string it was handed. `scrub_dsn_secrets`
        # documents two measured cases: a password containing `%` comes back verbatim inside
        # `invalid percent-encoded token`, and a malformed DSN is echoed whole. This command's
        # output is the single most likely thing in this package to be pasted into a bug report.
        detail = scrub_dsn_secrets(f"{type(exc).__name__}: {exc}", dsn)
        report.add(
            Check(
                "database",
                "fail",
                f"cannot connect to {redacted_dsn(dsn)}: {detail}",
                "start one with `recall quickstart`, or pass --serving-dsn / set "
                "RECALL_SERVING_DSN",
            )
        )
        report.add(Check("corpus", "skip", "skipped: the database is unreachable"))
    else:
        # Post-connect failures still need a scrubbed report, for example on a partial schema.
        try:
            with conn:
                for check in _database_checks(dsn, conn):
                    report.add(check)
                if uses_generation:
                    corpus, generation_id = _generation_corpus_check(conn, tenant)
                    report.add(corpus)
                    if generation_id is not None:
                        report.add(_stemmer_check(conn, tenant, generation_id))
                        generation_calibration = _generation_calibration_check(
                            dsn, tenant, generation_id, strict=strict, conn=conn
                        )
                else:
                    for check in _corpus_checks(conn, table=table, tenant=tenant):
                        report.add(check)
                report.add(_migration_check_for(conn, dsn, table=table))
        except Exception as exc:  # BROAD-CATCH: fail-open
            report.add(
                Check(
                    "database",
                    "fail",
                    "a check failed against the database: "
                    + scrub_dsn_secrets(f"{type(exc).__name__}: {exc}", dsn),
                    "re-run with --json for the checks that did complete, and report this message",
                )
            )
    return generation_calibration


def run_checks(
    *,
    dsn: str,
    embedder: str,
    table: str = DEFAULT_TABLE,
    tenant: str = DEFAULT_TENANT,
    trust_mode: str | None = None,
    project_root: Path | None = None,
) -> Report:
    """Every check, in dependency order, writing nothing.

    Ordered so that a failure explains the skips beneath it rather than producing a second page of
    unrelated red: there is no useful corpus answer while the database is unreachable, and saying
    "skipped: the database is unreachable" is more honest than saying "0 chunks".
    """
    if not table.isidentifier():
        raise ValueError(f"table {table!r} is not a valid SQL identifier")

    from recall.trust_policy import TrustPolicy

    # F22: the RECALL_TRUST_MODE rule lives in ONE place. This module had re-derived it twice, and
    # `recall/_env.py` records that the same literal was re-implemented eleven times before the
    # project made delegation the rule.
    policy = TrustPolicy.from_env(
        {**os.environ, "RECALL_TRUST_MODE": trust_mode} if trust_mode is not None else None
    )

    report = Report()
    report.add(_python_check())
    report.add(_package_check())
    report.add(_console_scripts_check())
    report.add(_embedder_check(embedder))
    from recall.lite import is_lite_dsn

    config_check = _server_config_check(table, tenant)
    if config_check is not None:
        report.add(config_check)

    if is_lite_dsn(dsn):
        # One SQLite file: no Docker, no server, no migrations, no row-level security. The file
        # is read read-only, so this command still writes nothing.
        report.add(Check("docker", "skip", "not needed: the lite store is one SQLite file"))
        for check in _lite_checks(dsn, tenant=tenant, table=table):
            report.add(check)
        report.add(_trust_mode_check(policy.strict))
        for check in _claude_code_checks(Path(project_root or Path.cwd()).resolve()):
            report.add(check)
        return report
    report.add(_docker_check())

    from recall._env import strict_bool
    from recall.runtime_route import resolve_runtime_route

    enterprise_setting = "RECALL_ENTERPRISE_CONTROL_PLANE"
    try:
        enterprise = strict_bool(os.environ.get(enterprise_setting), name=enterprise_setting)
        route = resolve_runtime_route(enterprise=enterprise)
    except ValueError as exc:
        report.add(Check(
            "index route", "fail", str(exc),
            "correct RECALL_ENV, RECALL_INDEX_MODE or RECALL_ENTERPRISE_CONTROL_PLANE",
        ))
        report.add(Check("corpus", "skip", "skipped: the PostgreSQL route is invalid"))
        return report
    uses_generation = route.uses_generation and not route.enterprise
    if route.enterprise:
        report.add(Check(
            "index route", "ok",
            f"enterprise physical-table diagnostic for {table!r}/{tenant!r}. "
            "Use recall-enterprise status with --tenant to check the registered route",
        ))
    generation_calibration = _add_database_report(
        report, dsn, table=table, tenant=tenant, uses_generation=uses_generation,
        strict=policy.strict,
    )

    report.add(_trust_mode_check(policy.strict))
    if uses_generation:
        report.add(generation_calibration or Check(
            "calibration", "skip", "skipped: the active generation could not be checked",
        ))
    elif route.enterprise:
        report.add(Check("calibration", "skip", "use recall-enterprise readiness to check enterprise calibration"))
    else:
        report.add(_calibration_check(embedder, strict=policy.strict, dsn=dsn))
    for check in _claude_code_checks(Path(project_root or Path.cwd()).resolve()):
        report.add(check)
    return report


def _lite_checks(dsn: str, *, tenant: str, table: str = DEFAULT_TABLE) -> Iterator[Check]:
    """The lite store's file, corpus and calibration, from a read-only look at the file."""
    from recall.calibration_v2 import CalibrationStatus
    from recall.lite import LiteStoreError, lite_dsn_path
    from recall.lite.inspect import inspect_lite_file

    if table != DEFAULT_TABLE:
        yield Check(
            "database", "fail", f"a lite store has one table, {DEFAULT_TABLE!r}; got {table!r}",
            repair_command("doctor", before=(("--table", DEFAULT_TABLE), ("--tenant", tenant))),
        )
        yield Check("corpus", "skip", "skipped: the requested table is unsupported")
        return
    try:
        lite_path = lite_dsn_path(dsn)
    except LiteStoreError as exc:
        # The server refuses this DSN; reporting "no file yet" would send the user to `recall index`.
        yield Check("database", "fail", str(exc), "set RECALL_SERVING_DSN (or RECALL_DSN) to sqlite:///<absolute path>")
        yield Check("corpus", "skip", "skipped: the lite store address is refused")
        return
    found = inspect_lite_file(lite_path)
    if not found.exists:
        yield Check(
            "database",
            "warn",
            f"lite store: no file yet at {found.path}",
            "recall index <your memory folder>   (creates the file, indexes it and calibrates it)",
        )
        yield Check("corpus", "skip", "skipped: there is no store file yet")
        return
    if found.error is not None:
        yield Check(
            "database",
            "fail",
            f"lite store {found.path} cannot be read: {found.error}",
            "point RECALL_SERVING_DSN at another file, or move this one aside and re-index",
        )
        yield Check("corpus", "skip", "skipped: the store file is unreadable")
        return
    yield Check("database", "ok", f"lite store {found.path} (SQLite, no server needed)")
    if found.tenant is not None and found.tenant != tenant:
        yield Check(
            "corpus",
            "fail",
            f"the file holds tenant {found.tenant!r}, this command asked for {tenant!r}",
            repair_command("doctor", before=(("--tenant", found.tenant),)),
        )
        return
    if not found.chunks:
        yield Check("corpus", "warn", "the store is empty", "recall index <your memory folder>")
    else:
        yield Check(
            "corpus", "ok", f"{found.chunks} chunk(s) from {found.sources} source(s), {found.dim}-wide embeddings"
        )
    if found.calibration is CalibrationStatus.CERTIFIED and found.carried_delta is not None:
        yield Check(
            "calibration",
            "ok",
            f"carried forward: the memory changed by {found.carried_delta:.0%} of its sources since the fit "
            f"and its threshold {found.threshold:.3f} still re-verifies (separability {found.separability:.3f})",
        )
    elif found.calibration is CalibrationStatus.CERTIFIED:
        yield Check(
            "calibration",
            "ok",
            f"certified for this corpus: threshold {found.threshold:.3f}, separability {found.separability:.3f}",
        )
    elif found.calibration is CalibrationStatus.MISSING:
        yield Check(
            "calibration",
            "warn",
            "none yet: strict search refuses until memory holds enough text to test itself (about 20 memos)",
            "recall index <your memory folder>   (calibrates automatically after indexing)",
        )
    elif found.calibration is CalibrationStatus.STALE and found.stale_for_model is not None:
        # Both names come from the store file, so they are filtered before a terminal prints them.
        from recall.trust import terminal_safe

        # Same name, other or unusable width: naming the model twice would contradict itself.
        detail = (
            f"fitted for the model {terminal_safe(found.stale_for_model)} with a width that does not "
            "match the store's, so strict search refuses it"
            if found.stale_for_model == found.embedder_model
            else f"fitted for the model {terminal_safe(found.stale_for_model)}, but the store is bound to "
            f"{terminal_safe(found.embedder_model or '')}, so strict search refuses it"
        )
        yield Check(
            "calibration",
            "warn",
            detail,
            "recall index <your memory folder>   (refits it with the store's model)",
        )
    elif found.calibration is CalibrationStatus.STALE and found.uncertified_waiting:
        # Indexing does not refit such a store yet, so `recall index` is not offered (CCA DOC-001).
        from recall.calibration_v2 import DEFAULT_MAX_CORPUS_DELTA

        yield Check(
            "calibration",
            "warn",
            "fitted to an earlier version of the memory and did not certify, so strict search refuses",
            f"indexing refits it once memory has grown or shrunk by {DEFAULT_MAX_CORPUS_DELTA:.0%} since that "
            "fit; recall_calibration_run (MCP) fits it now",
        )
    elif found.calibration is CalibrationStatus.STALE:
        yield Check(
            "calibration",
            "warn",
            "fitted to an earlier version of the memory, and its threshold no longer re-verifies on this one",
            "recall index <your memory folder>   (refits it)",
        )
    else:
        yield Check(
            "calibration",
            "warn",
            "fitted to this corpus and did not certify, so strict search refuses",
            "add more memos and re-index; or RECALL_TRUST_MODE=development to inspect results as DEGRADED",
        )
    yield _lite_refresh_check(found.path)


def _lite_refresh_check(path: Path) -> Check:
    """The last refresh of the memo folder (automatic or `recall lite refresh`), from its state file."""
    from recall.lite.refresh import read_state, snapshot

    state = read_state(path)
    last, success, roots = state.get("last"), state.get("last_success"), state.get("roots")
    if not isinstance(last, dict):
        return Check("refresh", "skip", "no refresh of the memo folder recorded yet")
    when, reason = last.get("finished_utc"), last.get("reason")
    outcome = last.get("outcome")
    if outcome != "failed":
        return Check("refresh", "ok", f"last refresh {outcome} at {when}: {reason}")
    # A failure is over once the folder is back to what the last success indexed (a revert, or a
    # person's refresh): a refresh that finds nothing changed writes nothing to say so.
    superseded = (
        isinstance(success, dict)
        and isinstance(roots, list)
        and all(isinstance(r, str) for r in roots)
        and snapshot(roots).fingerprint == success.get("fingerprint")
    )
    if not superseded:
        return Check(
            "refresh",
            "warn",
            f"the last refresh failed at {when}, so newer memos are not searchable: {reason}",
            "recall lite refresh --check   (then fix the cause, or run `recall lite refresh` by hand)",
        )
    return Check("refresh", "ok", f"last refresh {outcome} at {when}: {reason}")


def _migration_check_for(conn: Any, dsn: str, *, table: str) -> Check:
    """Read the table's declared vector width, then ask `schema_status` about it.

    Reuse the read-only diagnostics session and its per-statement execution bound.
    """
    return _migration_check(dsn, table=table, dim=_embedding_width(conn, table), conn=conn)
