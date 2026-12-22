"""One config file in, one report out: the entry point CI and the installer both drive.

Headless because the interesting question about the wizard is whether the pipeline works, and a GUI
answers none of it. A CI job can run this against a throwaway container and get the same answer a
user gets, which is the only way the install path stays honest between releases.

Four decisions worth stating, because each is a place a driver usually gets it wrong:

**A missing or malformed config is refused by name.** The reader is a first-run installer or a CI
log, and neither can act on a `KeyError` raised inside a module they have never heard of. That
applies to a wrong VALUE as much as an absent key: an unknown embedder, a root that is a file and an
unreachable database are the three most likely first-run conditions, and all three used to arrive as
tracebacks while this docstring claimed otherwise.

**One corpus failing does not abort the others, and the report is never lost.** They are independent,
and a driver that dies on the second of three leaves the user with less than one that names which
corpus failed and why. Crucially this holds for a crash and not only for a refusal: `promote` retires
whatever the tenant was serving, so a driver that throws away the report after promoting `docs`
leaves nobody able to say which generation is now active.

**A REFUSED corpus, a FAILED corpus and a DEGRADED corpus are three outcomes, not two.** A refusal is
a configuration problem the user must act on, before anything was built. A failure is a crash partway
through, which may have left irreversible work behind. A degraded corpus built, validated, did not
certify, and was deliberately not promoted.

**"Degraded" is only a working install if something is still serving.** On an upgrade the previous
generation keeps answering, so a named limitation is the whole story. On a FIRST install there is no
previous generation, the tenant answers nothing, and under production trust a query raises
`NoActiveGeneration` from outside `trusted_search`'s try block, so the caller gets a raw exception
with no failure code and no advice. Those two states rendered identically, under the heading "install
complete", with a reason that said "whatever this tenant was serving still serves" about an empty
tenant. `ok` now turns on whether the tenant can answer, not merely on whether a build finished.

The schema is applied at the embedder's own dimension, because the vector dimension is welded to the
table: a hardcoded one produces a schema no chosen embedder fits, discovered as an insert error
minutes into the first build.
"""

from __future__ import annotations

import importlib.util
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from recall.embeddings import HASHING_ALIASES
from recall.store import redacted_dsn, scrub_dsn_secrets
from recall.wizard.corpora import (
    CorpusPlan,
    default_plan,
)
from recall.wizard.headless_config import (
    ConfigRefusal,
    HeadlessConfig,
    _OPTIONAL as _OPTIONAL,
    _REQUIRED as _REQUIRED,
    _ROOT_KEYS as _ROOT_KEYS,
    load_config,
)
from recall.wizard.pipeline import CorpusOutcome, PipelineRefusal
from recall.wizard.stack import (
    COMPOSE_NAME as _COMPOSE_NAME,
    DOCKERFILE_NAME,
    _versioned_dockerfile_name,
    StackSpec,
    bring_up,
    choose_port,
    compose_document,
    existing_port,
    existing_tenants,
    host_dsn,
    source_install_note,
    wait_for_database,
    write_compose,
)
from recall.wizard.state import WizardState, config_digest, load_state, save_state
from recall.wizard.headless_report import Failure, HeadlessReport, Refusal
from recall.wizard.headless_services import LegacyIndex, _RealServices, _Services, _failed_smoke
from recall.wizard.headless_services import _rescue_base_env, _rescue_env  # noqa: F401  # re-exported: public names of this module
from recall.wizard.wiring import (
    ServerBlock,
    SmokeResult,
    UnservableTenant,
    LocalScopeRegistration,
    _managed_env_values,
    claude_config_path as _default_claude_config_path,
    install_client_extras,
    register_local_scope,
    server_blocks,
    write_project_files,
    write_runtime_profile,
)

__all__ = [
    "ConfigRefusal",
    "Failure",
    "HeadlessConfig",
    "HeadlessReport",
    "LegacyIndex",
    "PipelineRefusal",
    "Refusal",
    "load_config",
    "run_headless",
]


def _database_identity(dsn: str) -> tuple[str, int | None, str]:
    """Host, port and database name — what decides whether two DSNs reach the same database."""
    parts = urlsplit(dsn)
    port = parse_qs(parts.query).get("port", [""])[-1] or parts.port or os.environ.get("PGPORT") or "5432"
    return (parts.hostname or "", int(port), parts.path)


def _embedder_dim(config: HeadlessConfig, wiring: _Services) -> int:
    """The embedder's dimension, or a refusal naming `embedder` when it cannot be resolved."""
    try:
        return wiring.dim()
    except PipelineRefusal:
        raise
    except Exception as exc:  # BROAD-CATCH: error-translation
        raise ConfigRefusal(
            f"embedder {config.embedder!r} could not be resolved: {type(exc).__name__}: {exc}",
            ("embedder",),
        ) from exc


def _prepare(config: HeadlessConfig, wiring: _Services) -> None:
    """Everything that must succeed before the first corpus is built, refusing by name.

    Split out so every failure between reading the config and starting work becomes a
    `PipelineRefusal` rather than a traceback from a module the operator has never heard of. The
    DSN is redacted in every message: a connection failure is exactly when an operator wants the
    DSN in the log, and exactly when printing it verbatim writes the password to disk. Measured,
    a password containing `%` reached the terminal verbatim inside `invalid percent-encoded token`.
    """
    if _database_identity(config.resolved_dsn) != _database_identity(config.resolved_migration_dsn):
        raise ConfigRefusal(
            f"dsn and migration_dsn name different databases ({redacted_dsn(config.resolved_dsn)} and "
            f"{redacted_dsn(config.resolved_migration_dsn)}). The schema would be applied to one and every "
            "chunk written to the other, whose vector width was never checked — discovered after "
            "a full build, at calibration.",
            ("dsn", "migration_dsn"),
        )

    two_role = urlsplit(config.resolved_dsn).username != urlsplit(config.resolved_migration_dsn).username
    if two_role and not config.serving_role:
        raise ConfigRefusal(
            "dsn and migration_dsn authenticate as different roles, which is the two-role "
            "deployment, but serving_role is absent. No migration emits a GRANT to a serving role, so the serving "
            "role would own no privileges on the tables just created and every query would fail "
            "with permission denied. Set serving_role to the role dsn authenticates as, or run "
            "`recall schema grants --role <role>` yourself.",
            ("serving_role",),
        )

    if config.fact_write_dsn:
        serving_username = urlsplit(config.resolved_dsn).username
        migration_username = urlsplit(config.resolved_migration_dsn).username
        fact_username = urlsplit(config.fact_write_dsn).username
        if (
            not serving_username
            or not migration_username
            or not fact_username
            or serving_username == migration_username
            or fact_username in {serving_username, migration_username}
        ):
            raise ConfigRefusal(
                "strict fact control requires three distinct PostgreSQL roles: serving, migration, "
                "and controller. A serving or migration owner cannot be made a read-only serving "
                "role with table grants, and reusing either role would make the boundary illusory.",
                ("fact_write_dsn",),
            )
        if _database_identity(config.resolved_dsn) != _database_identity(config.fact_write_dsn):
            raise ConfigRefusal(
                f"dsn and fact_write_dsn name different databases ({redacted_dsn(config.resolved_dsn)} "
                f"and {redacted_dsn(config.fact_write_dsn)}). The controller would authorize facts "
                "against one database while the serving process reads another.",
                ("dsn", "fact_write_dsn"),
            )

    dim = _embedder_dim(config, wiring)

    try:
        wiring.apply_schema(config.resolved_migration_dsn, dim=dim)
    except PipelineRefusal:
        raise
    except Exception as exc:  # BROAD-CATCH: error-translation
        raise ConfigRefusal(
            scrub_dsn_secrets(
                f"cannot prepare the schema at {redacted_dsn(config.resolved_migration_dsn)} for embedder "
                f"{config.embedder!r} (vector width {dim}): {type(exc).__name__}: {exc}",
                config.resolved_migration_dsn,
                config.resolved_dsn,
            ),
            ("migration_dsn",),
        ) from exc

    if config.serving_role:
        try:
            wiring.grant(config.resolved_migration_dsn, role=config.serving_role)
        except PipelineRefusal:
            raise
        except Exception as exc:  # BROAD-CATCH: error-translation
            raise ConfigRefusal(
                scrub_dsn_secrets(
                    f"cannot grant the serving role {config.serving_role!r} at "
                    f"{redacted_dsn(config.resolved_migration_dsn)}: {type(exc).__name__}: {exc}",
                    config.resolved_migration_dsn,
                    config.resolved_dsn,
                ),
                ("serving_role",),
            ) from exc

    if config.fact_write_dsn:
        try:
            wiring.configure_fact_boundary(
                config.resolved_migration_dsn,
                serving_role=config.serving_role or urlsplit(config.resolved_dsn).username,
                controller_dsn=config.fact_write_dsn,
            )
        except PipelineRefusal:
            raise
        except Exception as exc:  # BROAD-CATCH: error-translation
            raise ConfigRefusal(
                scrub_dsn_secrets(
                    f"cannot configure the isolated fact controller at "
                    f"{redacted_dsn(config.resolved_migration_dsn)}: {type(exc).__name__}: {exc}",
                    config.resolved_migration_dsn,
                    config.fact_write_dsn,
                ),
                ("fact_write_dsn",),
            ) from exc


#: Re-exported from `stack`, which owns it now. Two definitions of this name is what made
#: "+ Add project" refuse on every real install; see `recall.wizard.stack.COMPOSE_NAME`.
COMPOSE_NAME = _COMPOSE_NAME


def compose_project_for(data_root: Path, project: str) -> str:
    """A Compose project name unique to THIS install.

    ⚠️ A fixed name does not work, and the first real end-to-end run proved it. Compose namespaces
    containers by project, so a constant `recall-desktop` collides with anything else using that
    name: the run failed with `Found orphan containers (recall-desktop-recall-docs-1, ...)` against
    services left by the SHIPPED `docker-compose.desktop.yml`, and it would collide the same way
    with a second install on the same machine. Two installs would then fight over one namespace and
    each would see the other's containers as orphans to remove.

    Keyed on the LOCATION as well as the project, because "myproject" installed in two places is two
    installs, and the location is what the user actually chose.
    """
    import hashlib

    digest = hashlib.sha256(data_root.as_posix().encode("utf-8")).hexdigest()[:8]
    # Compose restricts project names to lowercase alphanumerics, hyphen and underscore.
    scope = "".join(
        char for char in project.lower() if (char.isascii() and char.isalnum()) or char in "-_"
    ) or "recall"
    return f"recall-{scope}-{digest}"


def _provisional_env(tenants: tuple[str, ...], *, dsn: str, embedder: str) -> dict[str, dict[str, str]]:
    """Enough environment to WRITE the stack before the corpora have been driven.

    The real trust posture per tenant is not knowable yet: it depends on what certified and what was
    promoted, which is the whole output of the run. So the first compose is written with development
    trust and rewritten at the wiring stage from `server_blocks`, which is the single source for it.
    Only `db` is started from this first version, so nothing ever runs against the provisional value.
    """
    return {
        tenant: {
            "RECALL_DSN": dsn,
            "RECALL_EMBEDDER": embedder,
            "RECALL_TENANT": tenant,
            "RECALL_TRUST_MODE": "development",
        }
        for tenant in tenants
    }


def _check_existing_database_storage(compose_path: Path, replacement: dict[str, object]) -> None:
    """Refuse a rewrite that could serve a different database at the existing endpoint."""
    try:
        original = json.loads(compose_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    except (OSError, ValueError) as exc:
        raise ConfigRefusal(
            f"cannot verify database storage in {compose_path}; refusing to overwrite it: {exc}",
            keys=("data_root",),
        ) from exc

    def storage(document: object) -> tuple[object, object, object]:
        if not isinstance(document, dict):
            raise ValueError("compose is not an object")
        return (document["name"], document["services"]["db"]["volumes"],
                document["volumes"]["pgdata"])

    try:
        compatible = storage(original) == storage(replacement)
    except (KeyError, TypeError, ValueError):
        compatible = False
    if not compatible:
        raise ConfigRefusal(
            f"database storage in {compose_path} differs from this install. Nothing was changed. "
            "Back up the existing database and explicitly migrate its storage before re-provisioning; "
            "an ordinary rerun cannot move it safely.",
            keys=("data_root",),
        )


def _write_stack(
    compose_path: Path,
    spec: StackSpec,
    *,
    provisional: bool,
    managed_tenants: tuple[str, ...] = (),
) -> None:
    """Update this run's services while retaining other projects and stack settings.

    A provisional environment is for new services only. Replacing an existing
    production environment before readiness would persist a different serving route
    if the run failed. Final outcomes replace only the tenants this run manages.
    """
    document = compose_document(spec)
    _check_existing_database_storage(compose_path, document)
    dockerfile_name = DOCKERFILE_NAME
    if compose_path.exists():
        try:
            existing = json.loads(compose_path.read_text(encoding="utf-8"))
            services = existing.get("services") if isinstance(existing, dict) else None
            if not isinstance(services, dict) or "db" not in services:
                raise ValueError("the existing stack has no service mapping with a database")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigRefusal(
                f"cannot preserve the existing stack at {compose_path}: {exc}", ("data_root",)
            ) from exc
        generated = document["services"]
        assert isinstance(generated, dict)
        # Existing services may still build an older image from the shared recipe.
        # Keep that recipe intact, including when readiness or preparation fails.
        dockerfile_name = _versioned_dockerfile_name(spec.recall_image)
        for name, service in generated.items():
            if name != "db" and isinstance(service, dict):
                build = service.get("build")
                assert isinstance(build, dict)
                build["dockerfile"] = dockerfile_name
        if not provisional:
            for tenant in managed_tenants:
                services.pop(f"recall-{tenant}", None)
        for name, service in generated.items():
            if name == "db" or (provisional and name in services):
                continue
            services[name] = service
        document = {**document, **existing, "services": services}
    try:
        write_compose(compose_path, document, dockerfile_name=dockerfile_name)
    except RuntimeError as exc:
        raise ConfigRefusal(str(exc), ("data_root",)) from exc


def _provision(
    config: HeadlessConfig,
    plan: CorpusPlan,
    progress: Callable[[str], None] | None,
) -> HeadlessConfig:
    """Create the database at the user's chosen location and return a config that can reach it.

    Only when `data_root` is set. With a `dsn` the caller already has a database and this does
    nothing, which is how CI drives the rest of the pipeline without Docker.

    The port is READ BACK from an existing compose file when there is one. It must be stable across
    runs: `runtime.json` names this file and the UI connects through whatever it publishes, so
    re-choosing would repoint the store out from under the UI and the agent at once.
    """
    if config.data_root is None:
        return config

    if os.environ.get("RECALL_EMBED_PROFILE", "").strip():
        # The stack's services run in the image, which cannot see a local profile's model path on
        # this machine, and a hosted profile would need its API key written into the compose file.
        raise ConfigRefusal(
            "RECALL_EMBED_PROFILE is set, and the Docker image this install runs cannot reproduce "
            "an embedding profile. Unset it, or install against an existing database with `dsn`.",
            ("data_root",),
        )

    if config.embedder not in {*HASHING_ALIASES, "fastembed"} and not (
        config.embedder.startswith("fastembed:")
    ):
        raise ConfigRefusal(
            f"embedder {config.embedder!r} is not supported by the managed Docker image. "
            "Use hashing or fastembed (optionally fastembed:<model>), or supply dsn for an "
            "existing database whose host environment provides the backend and credentials.",
            ("embedder", "data_root"),
        )

    compose_path = config.data_root / COMPOSE_NAME
    compose_project = compose_project_for(config.data_root, config.project)
    try:
        port = existing_port(compose_path) or choose_port()
    except RuntimeError as exc:
        raise ConfigRefusal(
            f"cannot choose a database port for data_root {config.data_root}: {exc}",
            ("data_root",),
        ) from exc
    dsn = host_dsn(port)
    tenants = tuple(spec.tenant for spec in plan.corpora)

    if progress:
        # Says where the stack is CONFIGURED, not where the database file sits, because those are
        # no longer the same place: the database lives on a Docker named volume rather than under
        # `data_root`. See `compose_document` for the measured reason. Naming the data root here as
        # if it held the database would be a claim the code stopped creating.
        progress(f"stack: {config.data_root}, database on volume, port {port}")
        if (note := source_install_note()) is not None:
            progress(note)
    # A data_root that cannot be created or written (read-only, unelevated, or on Windows a path
    # that is an existing file) is a config problem, so it is refused by name, not a traceback.
    try:
        _write_stack(
            compose_path,
            StackSpec(
                data_root=config.data_root,
                port=port,
                tenants=tenants,
                env=_provisional_env(tenants, dsn=dsn, embedder=config.embedder),
                project_name=compose_project,
            ),
            provisional=True,
        )
    except OSError as exc:
        raise ConfigRefusal(
            f"cannot write the stack into data_root {config.data_root}: {exc.strerror or exc}",
            ("data_root",),
        ) from exc
    # `db` only. The recall image is built later and the store must not wait for it.
    try:
        bring_up(compose_path, project_name=compose_project, services=("db",))
    except RuntimeError as exc:
        raise ConfigRefusal(
            f"could not start the database for {config.data_root}: {exc}. Check that Docker "
            "Desktop is running.",
            ("data_root",),
        ) from exc
    # ⚠️ `--wait` is NOT enough: the healthcheck is `pg_isready` inside the container, which the
    # temporary server the postgres entrypoint runs during initdb also answers. Poll the address
    # the caller will actually use.
    try:
        wait_for_database(dsn)
    except RuntimeError as exc:
        raise ConfigRefusal(f"the database started but never accepted a connection: {exc}",
                            ("data_root",)) from exc
    if progress:
        progress("database: ready")

    return replace(config, dsn=dsn, migration_dsn=dsn)


def _step_reporter(
    tenant: str, progress: Callable[[str], None] | None
) -> Callable[[str], None] | None:
    """Prefix each build step with the corpus it belongs to.

    A named factory rather than a lambda inside the loop, because binding the loop variable in a
    closure would report every corpus's steps under the last tenant's name, and that is a bug the
    output would not obviously reveal: the steps are identical for every corpus.
    """
    if progress is None:
        return None
    return lambda message: progress(f"{tenant}: {message}")


def _atomic_rescue_env(config: HeadlessConfig) -> tuple[dict[str, str], str]:
    """The atomic rescue settings to build and serve the corpora under, and a note when it is off.

    On by default (owner decision 2026-11-15), because the rescue finds a one-sentence answer
    inside a long chunk: active, its artifacts under `<project_root>/.recall/atomic`. A mode or root
    this shell sets is used as it is; a mistyped mode is refused before anything is built, since a
    server refuses to start on it. Without the `atomic` dependencies, or without a place for the
    artifacts, the rescue stays off, because active without an artifact refuses every search.

    When `data_root` provisions the Docker stack, the desktop app's uploads and calibrations run in
    those containers, which cannot reach a host artifact root (a bind mount is how a database here
    was corrupted, `recall.wizard.stack`), so they promote generations with no artifact. There the
    host servers also get RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip: a search answers without a missing
    artifact, and the server builds it (`recall_mcp.rescue_builder`, docs/DESKTOP_ATOMIC_RESCUE_DESIGN.md).
    The desktop app never calls `recall_forget`, so forgets come from the host servers and the CLI.
    """
    from recall.atomic_artifact import AtomicRescueArtifactError, atomic_rescue_when_missing
    from recall.rescue_build import MODE_ENV, WHEN_MISSING_ENV, RescueSettingError, rescue_settings

    try:
        values, note = rescue_settings(
            (config.project_root / ".recall" / "atomic").resolve() if config.project_root else None,
        )
    except RescueSettingError as exc:
        # Named by key, as every other config refusal is.
        raise ConfigRefusal(str(exc), (exc.key,)) from exc
    if config.data_root is not None and values.get(MODE_ENV, "off").lower() == "active":
        when_missing = os.environ.get(WHEN_MISSING_ENV, "").strip()
        if (
            when_missing
            and config.project_root is not None
            and when_missing == _managed_env_values(config.project_root / ".env").get(WHEN_MISSING_ENV)
        ):
            # The previous run's, which a re-run from the project directory loads from its `.env`
            # (written by `_cli_rescue_env`), not a shell choice: taken as one, it registered refuse
            # where the desktop stack needs skip (CCA ENV-001; ENV-003 is the per-tenant mode's).
            when_missing = ""
        values[WHEN_MISSING_ENV] = when_missing or "skip"
        try:
            atomic_rescue_when_missing(values)
        except AtomicRescueArtifactError as exc:
            raise ConfigRefusal(str(exc), (WHEN_MISSING_ENV,)) from exc
    return values, note


def _with_rescue(
    blocks: tuple[ServerBlock, ...], outcomes: list[CorpusOutcome], atomic_env: dict[str, str]
) -> None:
    """Register the rescue on each server whose generation this run built an artifact for.

    Every other server that would be active is pinned off, whatever the client's environment
    says: the memory tenant has no generation, a tenant served by an earlier generation may have no
    artifact, and active mode refuses every search on either. Under
    RECALL_ATOMIC_RESCUE_WHEN_MISSING=skip a missing artifact does not refuse, so every server with
    a generation is registered active, with or without one: its searches answer without the rescue
    until the server builds it (`recall_mcp.rescue_builder`), and only the memory tenant is pinned
    off. Another mode (`shadow`, `off`) is registered as this shell set it. The root is registered
    on all of them, so a forget through any server erases what the rescue keeps. Pin the missing
    policy even outside the desktop stack so the launcher cannot inherit a different setting.
    """
    from recall.atomic_artifact import atomic_rescue_when_missing
    from recall.rescue_build import MODE_ENV, ROOT_ENV, WHEN_MISSING_ENV

    built = {outcome.tenant for outcome in outcomes if outcome.atomic}
    when_missing = atomic_rescue_when_missing(atomic_env)
    if when_missing == "skip":
        # A missing artifact no longer refuses, so only a tenant with no generation (the memory
        # tenant) is pinned off: active with no generation identity raises before any artifact.
        built = {outcome.tenant for outcome in outcomes}
    configured = atomic_env.get(MODE_ENV, "off")
    for block in blocks:
        active = configured.lower() == "active"
        block.env[MODE_ENV] = "off" if active and block.tenant not in built else configured
        if ROOT_ENV in atomic_env:
            block.env[ROOT_ENV] = atomic_env[ROOT_ENV]
        block.env[WHEN_MISSING_ENV] = when_missing


def _cli_rescue_env(blocks: tuple[ServerBlock, ...]) -> dict[str, str]:
    """The rescue settings for the project `.env`, so a `recall generation promote` run there builds.

    Per tenant, since one `.env` serves every tenant of the project and only some are active. A
    tenant pinned off is written too: without its entry the CLI fell back to whatever
    RECALL_ATOMIC_RESCUE_MODE the shell exports, where its server does not (CCA ENV-003).
    """
    from recall.rescue_build import MODE_BY_TENANT_ENV, MODE_ENV, ROOT_ENV, WHEN_MISSING_ENV

    modes = ",".join(f"{block.tenant}:{block.env[MODE_ENV]}" for block in blocks if MODE_ENV in block.env)
    root = next((block.env[ROOT_ENV] for block in blocks if ROOT_ENV in block.env), "")
    when_missing = next((block.env[WHEN_MISSING_ENV] for block in blocks if WHEN_MISSING_ENV in block.env), "")
    return {
        **({MODE_BY_TENANT_ENV: modes} if modes else {}),
        **({ROOT_ENV: root} if root else {}),
        **({WHEN_MISSING_ENV: when_missing} if when_missing else {}),
    }


@dataclass
class _Corpora:
    """What the corpus phases produced, and the resumable state they keep current."""

    state: WizardState
    state_path: Path | None
    progress: Callable[[str], None] | None
    outcomes: list[CorpusOutcome] = field(default_factory=list)
    refused: list[Refusal] = field(default_factory=list)
    failures: list[Failure] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    indexed: list[LegacyIndex] = field(default_factory=list)

    def remember(self) -> None:
        """Written after EVERY corpus, not at the end. The end is what a crashed run never reaches.

        A write failure is reported and swallowed. The state file is an OPTIMISATION: losing it
        costs a rebuild, while raising here would throw away a completed corpus because a directory
        was read-only, which is the more expensive of the two by a wide margin. The default path
        sits beside the operator's config, which they may well not own.
        """
        if self.state_path is None:
            return
        try:
            save_state(self.state_path, self.state)
        except OSError as exc:
            if self.progress:
                self.progress(
                    f"note: could not write {self.state_path} ({exc.strerror or exc}); this run cannot "
                    "be resumed, but nothing already built is lost"
                )


def _corpus_plan(config: HeadlessConfig) -> CorpusPlan:
    """The corpora this config describes, refused by name before anything is provisioned."""
    try:
        plan = default_plan(
            embedder=config.embedder,
            docs_root=config.docs_root,
            code_root=config.code_root,
            memory_root=config.memory_root,
            project=config.project,
        )
    except PipelineRefusal:
        raise
    except (ValueError, TypeError) as exc:
        # `CorpusSpec.__post_init__` and `default_plan` raise plain value errors that name the
        # PATH, and the operator needs to be told which config key holds it.
        raise ConfigRefusal(f"the corpus plan is not buildable from this config: {exc}") from exc

    # `project_root` exists only to register MCP servers, and every one runs
    # `python -m recall_mcp.server`, which imports `mcp` at its top. Without the extra each server
    # dies on start, so this is refused before the build rather than reported after it.
    if config.project_root is not None and importlib.util.find_spec("mcp") is None:
        raise ConfigRefusal(
            "project_root is set, so the wizard registers MCP servers, but this Python lacks the "
            "`mcp` extra they need to start: run pip install \"recall-rag[mcp]\" and re-run.",
            ("project_root",),
        )
    return plan


def _build_calibrated(
    plan: CorpusPlan,
    config: HeadlessConfig,
    wiring: _Services,
    corpora: _Corpora,
    progress: Callable[[str], None] | None,
) -> None:
    """Build, calibrate and promote each calibrated corpus, or reuse what a previous run promoted."""
    for spec in plan.calibrated:
        # Inside the try, because asking the database can fail too, and by then an earlier corpus
        # of this run may already be promoted: that report is the one that must not be lost.
        try:
            recorded = corpora.state.outcome_for(spec.tenant)
            if recorded is not None and wiring.active_generation(spec.tenant) != recorded.generation_id:
                # The state file says what a previous run promoted, not what the database holds
                # now. A purged volume, a recreated database or a later promote all keep the config
                # digest, and reusing the record then wired strict servers over a tenant with no
                # such generation and still reported the install complete. So the database is
                # asked, and a stale record is rebuilt rather than trusted.
                if progress:
                    progress(
                        f"{spec.tenant}: the recorded generation {recorded.generation_id} is no "
                        "longer active in the database; rebuilding"
                    )
                recorded = None
            if recorded is not None:
                # Only a PROMOTED outcome is recorded, so this cannot silently reuse a degraded
                # corpus: that one was left unpromoted precisely so re-running would retry it.
                if isinstance(wiring, _RealServices):
                    # Its `atomic` says what the earlier run built, under that run's root and mode,
                    # which the digest does not cover: built again under this run's (an artifact in
                    # force costs a lookup), so `_with_rescue` registers what holds now (CCA DAT-004).
                    try:
                        atomic = wiring._rescue_builder(spec.tenant)(recorded.generation_id) or ""
                    except Exception as exc:  # BROAD-CATCH: fail-closed
                        # The generation is already serving: dropped to `failures`, whatever the
                        # cause, it would lose its server. Served with the rescue pinned off instead,
                        # or under `skip` active, built by its server (`_with_rescue`). Named by type
                        # only: a psycopg error can quote the password, and progress is printed.
                        atomic = ""
                        if progress:
                            from recall.atomic_artifact import atomic_rescue_when_missing

                            skip = atomic_rescue_when_missing(wiring.atomic_env) == "skip"
                            consequence = (
                                "its searches answer without it until its server builds it"
                                if skip
                                else "it stays off"
                            )
                            progress(
                                f"{spec.tenant}: atomic rescue not rebuilt ({type(exc).__name__}); {consequence}"
                            )
                    recorded = replace(recorded, atomic=atomic)
                corpora.outcomes.append(recorded)
                corpora.reused.append(spec.tenant)
                if progress:
                    progress(f"{spec.tenant}: reused from a previous run")
                continue
            outcome = wiring.run(spec, progress=_step_reporter(spec.tenant, progress))
            corpora.outcomes.append(outcome)
            corpora.state = corpora.state.with_outcome(outcome)
            corpora.remember()
        except PipelineRefusal as exc:
            # Reported, not raised. The remaining corpora are independent and a user with one
            # working corpus is better off than a user with a traceback.
            corpora.refused.append(
                Refusal(tenant=spec.tenant, reason=scrub_dsn_secrets(str(exc), config.resolved_dsn, config.resolved_migration_dsn))
            )
        except Exception as exc:  # noqa: BLE001 - see below  # BROAD-CATCH: fail-open
            # Everything else, for the same reason and one more: `promote` is irreversible and
            # retires whatever the tenant was serving, so losing the report loses the only record
            # of which generations are now active. `Exception`, not `BaseException`, so
            # KeyboardInterrupt and SystemExit still stop the run.
            #
            # Scrubbed: this is the path a psycopg error takes, and a psycopg error can quote the
            # password back at you.
            corpora.failures.append(
                Failure(
                    tenant=spec.tenant,
                    error=scrub_dsn_secrets(
                        f"{type(exc).__name__}: {exc}", config.resolved_dsn, config.resolved_migration_dsn
                    ),
                )
            )


def _index_uncalibrated(
    plan: CorpusPlan,
    config: HeadlessConfig,
    wiring: _Services,
    corpora: _Corpora,
    progress: Callable[[str], None] | None,
) -> None:
    """Index each uncalibrated corpus into the legacy table, or reuse what a previous run indexed."""
    # The uncalibrated corpora. Driven, not skipped: `memory` is a third of the install, and a
    # report that says "skipped" for it describes an install nobody finished.
    for spec in plan.corpora:
        if spec.calibrated:
            continue
        try:
            previous = corpora.state.indexed_for(spec.tenant)
            # The database is asked, as the calibrated loop asks it, because a removed volume keeps
            # the digest. Services without the probe (test doubles) keep the record as before.
            has_rows = getattr(wiring, "has_legacy_rows", None)
            if previous is not None and previous.chunks and has_rows is not None and not has_rows(
                spec.tenant
            ):
                if progress:
                    progress(f"{spec.tenant}: the recorded index has no rows in the database; re-indexing")
                previous = None
            if previous is not None:
                corpora.indexed.append(previous)
                corpora.reused.append(spec.tenant)
                if progress:
                    progress(f"{spec.tenant}: reused from a previous run")
                continue
            if progress:
                progress(f"{spec.tenant}: index")
            entry = wiring.index_legacy(spec)
            corpora.indexed.append(entry)
            corpora.state = corpora.state.with_indexed(entry)
            corpora.remember()
        except PipelineRefusal as exc:
            corpora.refused.append(
                Refusal(
                    tenant=spec.tenant,
                    reason=scrub_dsn_secrets(str(exc), config.resolved_dsn, config.resolved_migration_dsn),
                )
            )
        except Exception as exc:  # noqa: BLE001 - same reasoning as the calibrated loop above  # BROAD-CATCH: fail-open
            corpora.failures.append(
                Failure(
                    tenant=spec.tenant,
                    error=scrub_dsn_secrets(
                        f"{type(exc).__name__}: {exc}", config.resolved_dsn, config.resolved_migration_dsn
                    ),
                )
            )


def _serve(
    plan: CorpusPlan,
    config: HeadlessConfig,
    corpora: _Corpora,
    embedding_env: dict[str, str],
    atomic_env: dict[str, str],
) -> tuple[tuple[ServerBlock, ...], tuple[UnservableTenant, ...]]:
    """The server for each tenant that can answer, and the tenants left without one."""
    # The wiring. Written from what ACTUALLY happened, not from the plan: a tenant with nothing
    # promoted and nothing serving gets no server, because a production server over it would raise
    # `NoActiveGeneration` on every query rather than refuse with a failure code.
    promoted = frozenset(o.tenant for o in corpora.outcomes if o.promoted)
    serving = promoted | frozenset(
        o.tenant for o in corpora.outcomes if o.previously_serving
    ) | frozenset(i.tenant for i in corpora.indexed)
    blocks, unservable = server_blocks(
        plan,
        dsn=config.resolved_dsn,
        promoted=promoted,
        serving=serving,
        fact_write_dsn=config.fact_write_dsn,
        embedding_env=embedding_env,
    )
    _with_rescue(blocks, corpora.outcomes, atomic_env)
    return blocks, unservable


def _rewrite_stack(
    config: HeadlessConfig,
    plan: CorpusPlan,
    blocks: tuple[ServerBlock, ...],
    corpora: _Corpora,
    preexisting_tenants: frozenset[str],
    profile_path: Path | None,
    progress: Callable[[str], None] | None,
) -> tuple[Path, ...]:
    """The final stack and the desktop profile, when this run provisioned one; the files written."""
    files: tuple[Path, ...] = ()

    # Rewrite the stack with the REAL trust posture, now that it is known, and hand the desktop UI
    # its profile. The first compose was written with development trust because certification had
    # not happened yet; only `db` was ever started from it, so nothing ran against the provisional
    # value. `server_blocks` stays the single source, so the agent's server and the UI's service
    # cannot end up on different rules for one corpus.
    if config.data_root is not None and blocks:
        compose_path = config.data_root / COMPOSE_NAME
        compose_project = compose_project_for(config.data_root, config.project)
        try:
            port = existing_port(compose_path) or choose_port()
            failed_tenants = {entry.tenant for entry in corpora.refused} | {
                entry.tenant for entry in corpora.failures
            }
            preserve_failed = preexisting_tenants & failed_tenants
            _write_stack(
                compose_path,
                StackSpec(
                    data_root=config.data_root,
                    port=port,
                    tenants=tuple(block.tenant for block in blocks),
                    env={block.tenant: dict(block.env) for block in blocks},
                    project_name=compose_project,
                ),
                provisional=False,
                managed_tenants=tuple(
                    spec.tenant for spec in plan.corpora if spec.tenant not in preserve_failed
                ),
            )
            profile_written = write_runtime_profile(
                compose_path=compose_path,
                project=config.project,
                compose_project=compose_project,
                path=profile_path,
            )
            files = (*files, compose_path, profile_written)
            if progress:
                progress(f"desktop: {profile_written}")
        except PipelineRefusal:
            # A refusal of the stack rewrite keeps propagating as before; only write and validation
            # errors below become a reported failure.
            raise
        except (OSError, ValueError) as exc:
            # Reported, not raised. The corpora are built and promoted by now; losing that because
            # a profile could not be written would be the expensive half of the trade. The install
            # works from the CLI and the agent either way; only the UI handoff is missing. A
            # ValueError (an undecodable file, a profile that fails validation) is the same case.
            corpora.failures.append(
                Failure(
                    tenant="desktop",
                    error=f"could not write {getattr(exc, 'filename', None) or 'the desktop profile'}: "
                    f"{getattr(exc, 'strerror', None) or exc}",
                )
            )
    return files


def _register(
    config: HeadlessConfig,
    plan: CorpusPlan,
    blocks: tuple[ServerBlock, ...],
    files: tuple[Path, ...],
    failures: list[Failure],
    claude_config_path: Path | None,
    progress: Callable[[str], None] | None,
) -> tuple[LocalScopeRegistration | None, tuple[tuple[str, str], ...], tuple[Path, ...]]:
    """Register the servers with every client and write the project files.

    Returns the registration, the client report lines, and `files` with the project files appended.
    """
    assert config.project_root is not None
    # Bound before the `try`: its failure path asks whether registration itself raised.
    registration: LocalScopeRegistration | None = None
    if progress:
        progress("wiring: MCP servers (local scope)")
    # ⚠️ **LOCAL scope, and deliberately no `.mcp.json`.** Project-scoped servers are gated: the
    # client asks for approval in an interactive session and the tools are silently absent
    # until it is answered — measured, 2 of 310 tracked projects had any approval recorded.
    # This installer exists for people who are not Claude Code experts, so an invisible gate
    # between "the installer said it worked" and "the tools are there" is the product failing.
    #
    # Writing BOTH would be worse than either. Precedence is local, then project, then user,
    # ordered HIGHEST FIRST, and entries are not merged, so the local entry written here already
    # beats a `.mcp.json` of the same name: that file would be inert weight that still has to be
    # trusted, explained and kept in step, and whoever later found the tools missing would delete
    # it and see nothing change.
    #
    # 🔁 This comment said the opposite until the local-scope switch was audited. It was written
    # for USER scope, where a project file genuinely does win (2 beats 3), and stayed behind when
    # the code moved to local (1). Correct sentence, wrong scope, and nothing failed.
    #
    # A missing `mcp` extra is refused by `_corpus_plan`, before the build.
    try:
        registration = register_local_scope(
            blocks,
            project_root=config.project_root,
            config_path=claude_config_path,
        )
        wrote = write_project_files(
            project_root=config.project_root,
            dsn=config.resolved_dsn,
            embedder=config.embedder,
            memory_dir=config.memory_root,
            rescue_env=_cli_rescue_env(blocks),
        )
        # APPENDED, never assigned. This line read `files = tuple(wrote)` from the commit that
        # introduced it, when the wiring was the only thing that wrote anything and replacing an
        # empty tuple was the same as extending it. `eab977ac` then added the stack and desktop
        # branch ABOVE it, correctly appending, and this assignment silently threw both away on
        # every install that sets `data_root` and `project_root`, which is exactly the ordinary
        # install the `clean-install` job drives.
        #
        # What was lost is the half the operator cannot recover by looking: `runtime.json` is
        # written to `%APPDATA%/RE-call` or `~/.recall`, outside `data_root` and outside
        # `project_root` both, so the report naming it is the ONLY thing that says where the
        # desktop UI was pointed. A directory listing of the install does not contain it.
        files = (*files, *wrote)
    except (OSError, ValueError) as exc:
        # Reported, not raised. Every corpus is already built and promoted by now; throwing that
        # away because a directory is read-only would be the expensive half of the trade. A
        # ValueError is the same case: a CLAUDE.md saved in a legacy codepage fails to decode.
        #
        # The FAILING FILE is named from the exception rather than assumed. This block covers
        # `~/.claude.json`, `.env`, `CLAUDE.md` and `MEMORY.md`, and an earlier version of
        # this message blamed one of them for all four, which would have sent an operator to
        # check a file that was written correctly.
        blamed = getattr(exc, "filename", None) or f"the project files in {config.project_root}"
        error = f"could not write {blamed}: {getattr(exc, 'strerror', None) or exc}"
        failures.append(Failure(tenant="wiring", error=error))
        if registration is None:
            # `register_local_scope` itself raised. Recorded as a skipped registration, so the
            # report says why nothing was registered instead of claiming `project_root` is unset.
            registration = LocalScopeRegistration(
                config_path=claude_config_path or _default_claude_config_path(),
                skipped_reason=error,
            )
    if progress:
        progress("wiring: hooks, skills and Codex")
    # The hooks read the writable memory tenant, the one `recall setup` points them at.
    writable = {spec.tenant for spec in plan.corpora if spec.writable}
    clients = install_client_extras(
        blocks,
        project_root=config.project_root,
        hook_block=next((block for block in blocks if block.tenant in writable), None),
        write_time=True,
        memory_root=config.memory_root,
    )
    return registration, clients, files


def _smoke(
    config: HeadlessConfig,
    wiring: _Services,
    blocks: tuple[ServerBlock, ...],
    progress: Callable[[str], None] | None,
) -> tuple[SmokeResult, ...]:
    """One query through each server the wiring produced."""
    # The verification half. Run for every block the wiring produced, and deliberately NOT gated on
    # the registration: whether a client has been told about a server is a different question from
    # whether the corpus behind it answers, and the moment registration is refused is exactly when
    # the operator most needs to know which half failed.
    smoke: tuple[SmokeResult, ...] = ()
    if blocks:
        results: list[SmokeResult] = []
        for block in blocks:
            if progress:
                progress(f"{block.tenant}: smoke")
            try:
                results.append(wiring.smoke(block))
            except Exception as exc:  # noqa: BLE001 - a smoke test must never be the thing that  # BROAD-CATCH: fail-open
                # aborts an install. Its whole job is to report, and an unexpected failure inside
                # it is still a report about this server rather than a reason to lose the run.
                results.append(_failed_smoke(config, block.tenant, "", exc))
        smoke = tuple(results)
    return smoke


def run_headless(
    config: HeadlessConfig,
    *,
    services: _Services | None = None,
    progress: Callable[[str], None] | None = None,
    state_path: Path | None = None,
    fresh: bool = False,
    profile_path: Path | None = None,
    #: Claude Code's own config, where the local-scope servers are recorded.
    #: ⚠️ Threaded rather than defaulted deep inside, for the same reason `profile_path` is: the
    #: default is a USER-GLOBAL file, and the first test run that reached it wrote five junk
    #: entries into the real one. A caller that does not want to touch the user's client — every
    #: test — passes a path of its own.
    claude_config_path: Path | None = None,
) -> HeadlessReport:
    """Apply the schema, then drive every calibrated corpus, reporting rather than aborting.

    `state_path` makes the run resumable: a corpus a previous run promoted under the same
    configuration is reused instead of rebuilt, and the state is written after EVERY corpus so a run
    that dies part-way keeps what it finished. `fresh=True` ignores any recorded state. With
    `state_path` unset the behaviour is exactly as before, which keeps every existing caller and
    test honest about what they are exercising.
    """
    plan = _corpus_plan(config)

    # Remember what existed before provisioning adds temporary service entries.
    # A caught rebuild failure cannot establish that an installed scope stopped serving.
    preexisting_tenants = (
        frozenset(existing_tenants(config.data_root / COMPOSE_NAME))
        if config.data_root is not None else frozenset()
    )
    wiring = services if services is not None else _RealServices(config)
    # Resolved BEFORE provisioning, so a host without the embedder's extra is refused before a
    # compose file is written, an image pulled or a database started.
    _embedder_dim(config, wiring)
    # The database, at the user's chosen location, before anything tries to reach one.
    config = _provision(config, plan, progress)
    if isinstance(wiring, _RealServices):
        # Re-pointed rather than rebuilt, so the embedder resolved above is the one that indexes.
        wiring.config = config
    _prepare(config, wiring)
    # Before any corpus is built, so a profile the servers could not reproduce is refused by name
    # rather than after the whole build.
    try:
        embedding_env = wiring.server_embedding_env()
    except ValueError as exc:
        raise ConfigRefusal(
            f"RECALL_EMBED_PROFILE cannot be reproduced in the registered servers: {exc}",
            ("embedder",),
        ) from exc
    atomic_env, atomic_note = _atomic_rescue_env(config)
    if isinstance(wiring, _RealServices):
        wiring.atomic_env = atomic_env

    # Resumable state, keyed on a digest of the config fields that would invalidate finished work.
    # `WizardState(digest=...)` with no recorded corpora is the no-state case, so the loops below do
    # not branch on whether resuming is enabled.
    digest = config_digest(config)
    state = (
        WizardState(digest=digest)
        if fresh or state_path is None
        else load_state(state_path, digest=digest)
    )
    corpora = _Corpora(state=state, state_path=state_path, progress=progress)
    _build_calibrated(plan, config, wiring, corpora, progress)
    _index_uncalibrated(plan, config, wiring, corpora, progress)

    blocks, unservable = _serve(plan, config, corpora, embedding_env, atomic_env)
    files =_rewrite_stack(config, plan, blocks, corpora, preexisting_tenants, profile_path, progress)

    # Bound before the branch: the no-`project_root` path reaches the report too, and an unbound
    # name there would turn a written install into a NameError at the moment it reports success.
    registration: LocalScopeRegistration | None = None
    clients: tuple[tuple[str, str], ...] = ()
    unregistered_servers: tuple[ServerBlock, ...] = ()
    if config.project_root is not None:
        registration, clients, files = _register(
            config, plan, blocks, files, corpora.failures, claude_config_path, progress
        )
    else:
        unregistered_servers, blocks = blocks, ()

    smoke = _smoke(config, wiring, blocks, progress)

    return HeadlessReport(
        outcomes=tuple(corpora.outcomes),
        refused=tuple(corpora.refused),
        failures=tuple(corpora.failures),
        indexed=tuple(corpora.indexed),
        reused=tuple(corpora.reused),
        servers=blocks,
        registration=registration,
        clients=clients,
        unservable=unservable,
        files_written=files,
        smoke=smoke,
        atomic_note=atomic_note,
        unregistered_servers=unregistered_servers,
    )
