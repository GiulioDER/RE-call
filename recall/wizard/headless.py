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
import textwrap
from collections.abc import Callable
from dataclasses import MISSING, dataclass, field, fields, replace
from pathlib import Path
from typing import Protocol
from urllib.parse import parse_qs, unquote, urlsplit

from recall.calibration_v2 import CalibrationRepository
from recall.embeddings import HASHING_ALIASES, Embedder, resolve_embedder
from recall.generations import GenerationManager
from recall.store import redacted_dsn, require_secure_dsn, scrub_dsn_secrets
from recall.wizard.corpora import (
    DEFAULT_PROJECT,
    RELATIVE_ROOT,
    CorpusPlan,
    CorpusSpec,
    default_plan,
)
from recall.wizard.pipeline import CorpusOutcome, PipelineRefusal, run_corpus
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

#: Width of the tenant column, and the continuation indent derived from it. Both were unnamed
#: literals repeated six times, which meant a tenant longer than the number silently broke every
#: column and a reason containing a newline lost its indent entirely.
_TENANT_COLUMN = 8
_GUTTER = 2

#: What `recall` resolves when none of these is set: `runtime_route.resolve_runtime_route` takes
#: development and, under it, the legacy route; `TrustPolicy.from_env` takes strict.
_CLI_ROUTE_DEFAULTS = (
    ("RECALL_ENV", "development"),
    ("RECALL_INDEX_MODE", "legacy"),
    ("RECALL_TRUST_MODE", "strict"),
)


@dataclass(frozen=True)
class HeadlessConfig:
    """Everything the driver needs. No REQUIRED field has a default it could guess wrong.

    **`dsn` and `data_root` are alternatives, and exactly one must be present.** `dsn` points at a
    database somebody else provisioned, which is how CI drives this. `data_root` says "make me one,
    here", which is what a person installing on Windows wants and what the desktop UI then shares.
    Accepting both would mean ignoring one, and a setting that is accepted and discarded is the
    defect this branch has already fixed twice.
    """

    embedder: str
    corpus_version: str
    docs_root: Path
    code_root: Path
    memory_root: Path
    #: An existing database. Absent when `data_root` is set and the wizard provisions one.
    dsn: str | None = None
    #: The DDL owner. Defaults to `dsn` when the two are the same principal, which is the ordinary
    #: single-role install.
    migration_dsn: str | None = None
    #: Where the user wants their index kept. Provisions the stack the desktop UI also uses, so
    #: both surfaces reach ONE store. Absolute, because a relative location resolves against
    #: whatever directory the installer happened to run from.
    data_root: Path | None = None
    #: The project scope. It names the tenants (`{project}-docs` and so on) AND is stamped on every
    #: chunk as provenance, because for the person installing this they are one idea: "my project".
    project: str = DEFAULT_PROJECT
    #: Optional: the role the SERVING dsn authenticates as, when it differs from the DDL owner.
    #: No migration emits a GRANT, because the role name is a deployment decision the packaged SQL
    #: cannot know, so a two-role install has to be told the name or it will not work.
    serving_role: str | None = None
    #: Optional isolated controller DSN. When present, preparation installs the strict serving
    #: grants and the controller grants, then passes this DSN only to the registered MCP servers.
    fact_write_dsn: str | None = None
    #: Optional: the project this install belongs to. It is the `cwd` every registered server is
    #: launched from, and where `.env`, the `CLAUDE.md` block and `MEMORY.md` are written. Optional
    #: rather than derived from the config's own directory, because editing an operator's project
    #: files in a guessed location is a side effect they cannot predict, and a config may well live
    #: somewhere temporary. When absent the report says the wiring was skipped and names the key.
    project_root: Path | None = None

    @property
    def resolved_dsn(self) -> str:
        """The serving DSN, after the database has been resolved.

        `dsn` is genuinely optional on the way IN, because `data_root` is the alternative. It is
        never optional by the time anything connects, and this property is where that invariant is
        stated once instead of being narrowed at every call site. Reaching it unresolved is a
        programming error in the driver, not a user's configuration mistake, so it raises rather
        than refusing.
        """
        if not self.dsn:
            raise RuntimeError(
                "the database has not been resolved yet; `run_headless` provisions it from "
                "`data_root` before anything connects"
            )
        return self.dsn

    @property
    def resolved_migration_dsn(self) -> str:
        """The DDL owner, which defaults to the serving DSN on a single-role install."""
        return self.migration_dsn or self.resolved_dsn


#: Every key the config must carry, DERIVED from the fields that have no default rather than
#: retyped. The hand-written copy was one of five listings of the same vocabulary, and a key added
#: to `HeadlessConfig` without a matching entry became a silently optional key.
_REQUIRED = tuple(f.name for f in fields(HeadlessConfig) if f.default is MISSING)
_OPTIONAL = tuple(f.name for f in fields(HeadlessConfig) if f.default is not MISSING)
_ROOT_KEYS = tuple(name for name in _REQUIRED if name.endswith("_root"))


class ConfigRefusal(PipelineRefusal):
    """A refusal about the config file, carrying the offending keys as data.

    The keys are an attribute and not only prose because the prose lists EVERY required key, so a
    test matching the message against one key name matched no matter which key the message actually
    blamed. Eight parametrised assertions passed against a mutation that named `dsn` for every
    absent key. Assert on `.keys`.
    """

    def __init__(self, message: str, keys: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.keys = keys


@dataclass(frozen=True)
class Refusal:
    """A corpus the driver could not even attempt, and the reason. Nothing was built."""

    tenant: str
    reason: str


@dataclass(frozen=True)
class LegacyIndex:
    """An uncalibrated corpus written into the legacy `chunks` table, and what it wrote.

    Reported with its counts rather than as a skip, because `memory` is a third of the install and
    the report used to assert it had been "indexed into the legacy chunks table" while the driver
    did nothing at all with it. Counts are the difference between a claim and a result.
    """

    tenant: str
    files: int
    chunks: int


@dataclass(frozen=True)
class Failure:
    """A corpus that crashed partway through, and may have left irreversible work behind.

    Distinct from `Refusal` because the two demand different things of the reader: a refusal is a
    configuration problem with nothing to clean up, while a failure means the run got far enough to
    build, and possibly far enough to promote an earlier corpus and retire its predecessor.
    """

    tenant: str
    error: str


@dataclass(frozen=True)
class HeadlessReport:
    """What happened to every corpus in the plan."""

    outcomes: tuple[CorpusOutcome, ...] = ()
    refused: tuple[Refusal, ...] = ()
    failures: tuple[Failure, ...] = ()
    #: Uncalibrated corpora, indexed into the legacy `chunks` table. `memory` has no generation, so
    #: handing it to `run_corpus` would produce a promoted generation nothing can calibrate, but it
    #: still has to be INDEXED or its server answers nothing.
    indexed: tuple[LegacyIndex, ...] = ()
    #: Tenants taken from a previous run's recorded state rather than rebuilt. Reported, because
    #: "this took four seconds" and "this took eleven minutes" should not look identical, and an
    #: operator who expected a rebuild needs to see that they did not get one.
    reused: tuple[str, ...] = ()
    #: What was done about registering these servers with Claude Code. None when no wiring ran at
    #: all. Carried on the report because "the servers are configured" and "the servers will load"
    #: are different claims, and only the second one is what the user wanted.
    registration: LocalScopeRegistration | None = None
    #: `(client, line)` for the hooks, skills and Codex servers installed beside the registration.
    clients: tuple[tuple[str, str], ...] = ()
    #: MCP servers the wizard registered, and the tenants deliberately left without one.
    servers: tuple[ServerBlock, ...] = ()
    unservable: tuple[UnservableTenant, ...] = ()
    #: One query put through each configured server. This is the difference between "a config was
    #: written" and "the install answers", and it checks `server_blocks`'s reasoning against the
    #: database rather than trusting it.
    smoke: tuple[SmokeResult, ...] = ()
    #: Every file this run created or edited, from EVERY step, not just the wiring. Named because
    #: an operator cannot find these by looking: the project edits are block-scoped so they merge
    #: rather than replace, and a block-scoped edit is invisible in a directory listing, while
    #: `runtime.json` is written to the user's config directory, outside both `data_root` and
    #: `project_root`. Each step APPENDS. A step that assigns drops the steps before it, which is
    #: how the compose file and the desktop profile went unreported on every ordinary install.
    files_written: tuple[Path, ...] = ()
    #: Why the atomic rescue is off for every tenant, or "" when it was decided per tenant.
    atomic_note: str = ""
    #: Serving decisions are also needed by the desktop when client registration was skipped.
    unregistered_servers: tuple[ServerBlock, ...] = field(default=(), repr=False)

    @property
    def unserved(self) -> tuple[str, ...]:
        """Tenants left unable to answer: not promoted, and with nothing serving before this run."""
        return tuple(
            o.tenant for o in self.outcomes if not o.promoted and not o.previously_serving
        )

    @property
    def ok(self) -> bool:
        """True when every corpus in the plan can answer a query.

        A DEGRADED corpus counts as ok only when the tenant has a previous generation still
        serving. A degraded FIRST install is not a working install with a limitation, it is a
        tenant that answers nothing, and exit 0 is the only thing CI reads.

        A server whose smoke query RAISED is also not ok, whatever the corpora did. That is the
        whole point of running one: the corpora can all be built and promoted correctly and the
        configuration still be unable to reach them.

        **And an install nothing was registered with is not ok either.** The servers go into Claude
        Code's own config at local scope, and into the project's `.codex/config.toml` for Codex;
        when neither write happened there is no other place a client will find them: not now, and
        not after a restart. The corpora would be perfect and
        the user would meet an assistant with no recall tools and nothing naming the cause, which is
        this project's recurring failure and the reason the exit code has to carry it.
        """
        raised = any(s.error for s in self.smoke)
        unregistered = self.registration is not None and (
            (not self.registration.recorded and not self.codex_registered)
            or bool(self.registration.conflicts)
        )
        return not (self.refused or self.failures or self.unserved or raised or unregistered)

    @property
    def codex_registered(self) -> bool:
        """Whether the servers went into this project's `.codex/config.toml` for Codex."""
        return any(client == "codex" and text.startswith("registered ") for client, text in self.clients)

    @property
    def degraded(self) -> tuple[str, ...]:
        return tuple(o.tenant for o in self.outcomes if not o.certified)

    def render(self) -> str:
        """The text a headless caller reads. Every corpus in the plan appears, including skips."""
        tenants = [
            *(o.tenant for o in self.outcomes),
            *(r.tenant for r in self.refused),
            *(f.tenant for f in self.failures),
            *(i.tenant for i in self.indexed),
        ]
        width = max([_TENANT_COLUMN, *(len(t) for t in tenants)]) if tenants else _TENANT_COLUMN
        indent = " " * (_GUTTER + width + 1)

        def detail(text: str) -> str:
            """Wrapped and re-indented, so a multi-sentence reason keeps the column it started in."""
            return textwrap.indent(textwrap.fill(text, 96), indent)

        lines: list[str] = []
        for outcome in self.outcomes:
            head = f"{' ' * _GUTTER}{outcome.tenant:<{width}} "
            note = "  [reused from a previous run]" if outcome.tenant in self.reused else ""
            if outcome.certified:
                lines.append(
                    f"{head}certified and promoted  "
                    f"({outcome.answerable} answerable / {outcome.unanswerable} unanswerable, "
                    f"{outcome.generation_id}){note}"
                )
            else:
                lines.append(f"{head}DEGRADED, not promoted  {outcome.generation_id}")
                # `degraded_reason` is guaranteed non-empty by `CorpusOutcome.__post_init__`; the
                # fallback is here so a future producer that bypasses it cannot print "None" as
                # the operator's advice, which is what shipped before that invariant existed.
                lines.append(
                    detail(outcome.degraded_reason or "no reason recorded (this is a defect)")
                )
            if outcome.unverified_embedder:
                lines.append(
                    detail("note: no verifiable embedder identity, generation is unverified")
                )
            if outcome.atomic:
                lines.append(detail(f"atomic rescue: {outcome.atomic}"))
        if self.atomic_note:
            lines.append(f"{' ' * _GUTTER}{self.atomic_note}")
        for refusal in self.refused:
            lines.append(f"{' ' * _GUTTER}{refusal.tenant:<{width}} REFUSED")
            lines.append(detail(refusal.reason))
        for failure in self.failures:
            lines.append(f"{' ' * _GUTTER}{failure.tenant:<{width}} FAILED")
            lines.append(detail(failure.error))
        for entry in self.indexed:
            # Counts, because this line used to assert the corpus was "indexed into the legacy
            # chunks table" while the driver did nothing with it at all. A count cannot be claimed
            # without doing the work.
            lines.append(
                f"{' ' * _GUTTER}{entry.tenant:<{width}} indexed  "
                f"({entry.chunks} chunks from {entry.files} files, legacy chunks table)"
            )
            if not entry.chunks:
                # Says what is true of the CORPUS, and stops there.
                #
                # 🔁 Corrected twice, in opposite directions, which is why it now says less. The
                # first version claimed this tenant's server "carries RECALL_TRUST_MODE=development"
                # when the wizard wrote no `.mcp.json` at all. The replacement said the wizard "does
                # not write that configuration" — true when written, and false by the time Phase 4
                # landed: the first real install printed that sentence three lines above a server
                # block showing exactly that setting, so the report contradicted itself.
                #
                # The server lines below report themselves, and they report what actually happened
                # rather than what this line predicts. A sentence about a neighbouring section is a
                # sentence that goes stale when the neighbour changes.
                lines.append(
                    detail(
                        "the directory was empty, which is normal on a first install: this tenant "
                        "is writable and fills up as you use it, and it is never calibrated."
                    )
                )

        for block in self.servers:
            # RECALL_DSN is omitted deliberately: it carries the password, and this report is what
            # a CI job prints into a log. The variables that are shown are the ones an operator
            # needs to sanity-check, and the DSN is the one they already know.
            # A hosted embedding profile's API key rides in the block too (the registered server
            # needs it), so a credential-named variable is shown as set, never by value.
            shown = ", ".join(
                f"{k}=<set>" if k.endswith(_CREDENTIAL_SUFFIXES) else f"{k}={v}"
                for k, v in block.env.items()
                if k not in {"RECALL_DSN", "RECALL_FACT_WRITE_DSN"}
            )
            lines.append(f"{' ' * _GUTTER}{block.name:<{width}} server   ({shown})")
            lines.append(detail(block.rationale))
            # The project `.env` carries only the DSN and the embedder, and the CLI defaults to
            # tenant `default` on the legacy route, so without this line a `recall search` in the
            # project reads an empty corpus. Only the settings that differ from the CLI's own
            # defaults are named, which keeps the line short enough to paste.
            route = " ".join(
                f"{key}={block.env[key]}"
                for key, default in _CLI_ROUTE_DEFAULTS
                if block.env.get(key, default) != default
            )
            command = f"recall --tenant {block.tenant} search \"<query>\""
            lines.append(f"{indent}cli: {route + ' ' if route else ''}{command}")
        for missing in self.unservable:
            lines.append(f"{' ' * _GUTTER}{missing.tenant:<{width}} NO SERVER")
            lines.append(detail(missing.reason))
        for result in self.smoke:
            head = f"{' ' * _GUTTER}{result.tenant:<{width}} "
            if result.error:
                lines.append(f"{head}SMOKE FAILED")
                lines.append(
                    detail(
                        f"a query through this server's own configuration raised: {result.error}. "
                        "The corpus may be fine; this server cannot reach it."
                    )
                )
            elif result.empty:
                lines.append(f"{head}smoke skipped")
                lines.append(
                    detail("no indexed rows to draw a query from, which is normal for a fresh tenant")
                )
            else:
                verdict = "abstained" if result.abstained else f"{result.hits} hits"
                # An abstention is NOT a failure: it is a trust decision the gate is entitled to
                # make. What the smoke test proves is that the query reached the gate at all.
                lines.append(
                    f"{head}smoke ok  ({verdict}, trust={result.trust_state}"
                    f"{', ' + result.failure_code if result.failure_code else ''})"
                )
        for written in self.files_written:
            lines.append(f"{' ' * _GUTTER}wrote {written}")
        # ⚠️ Reported ALWAYS, both ways. Servers the client has not been told about load no tools
        # and explain nothing, so the "registered" line is the one that says the install is actually
        # usable, and the skip line is the one that stops a user concluding recall is broken when
        # the client simply never heard of it.
        if self.registration is not None:
            if self.registration.recorded:
                lines.append(
                    f"{' ' * _GUTTER}registered {', '.join(self.registration.registered)} at local "
                    f"scope in {self.registration.config_path}"
                )
                lines.append(
                    f"{' ' * _GUTTER}they load in this project only and need no approval; restart "
                    f"Claude Code to pick them up"
                )
                # ⚠️ The path is NAMED because the entry is keyed by it. Moving or renaming the
                # project orphans the registration silently, which is the same shape as the memory
                # store this project has already lost to a directory rename.
                for key in self.registration.project_keys:
                    lines.append(f"{' ' * _GUTTER}  keyed to {key}")
            else:
                lines.append(
                    detail(
                        f"the MCP servers were NOT registered with Claude Code: "
                        f"{self.registration.skipped_reason}. The corpora are built and reachable, "
                        + (
                            "and Codex is configured for them (below)."
                            if self.codex_registered
                            else "but no client is configured to reach them yet."
                        )
                    )
                )
            # A refused name is the one thing here a user must act on, so it is never folded into
            # the success line: their first install keeps working and their second one has no
            # servers, which looks like the second install silently failing.
            for name, where in self.registration.conflicts:
                lines.append(
                    detail(
                        f"{name} is already registered by something else ({where}) and was left "
                        f"alone. Server names are `{{project}}-{{kind}}`, so re-run with a "
                        f"different `project` in the config to give this install its own."
                    )
                )
        for client, text in self.clients:
            lines.append(f"{' ' * _GUTTER}{client}: {text}")
        if self.registration is None and (self.outcomes or self.indexed):
            lines.append(
                detail(
                    "no MCP configuration was written: the config has no `project_root`, so nothing "
                    "serves these corpora yet. This command will not guess a location to put one "
                    "in. Set `project_root` and re-run; the corpora are recorded and will be reused."
                )
            )

        if self.ok:
            head = "install complete"
        elif self.registration is not None and self.registration.conflicts:
            head = "install incomplete: some MCP servers were not registered"
        elif (
            self.registration is not None
            and not self.registration.recorded
            and not self.codex_registered
            and not (self.refused or self.failures or self.unserved)
        ):
            # Named separately because every corpus succeeded: blaming one of them would send the
            # operator to rebuild an index that is already correct.
            head = (
                "install incomplete: the corpora are built, but no client was registered, so no "
                "recall tools will appear"
            )
        elif self.unserved and not (self.refused or self.failures):
            head = (
                "install incomplete: "
                f"{', '.join(self.unserved)} has no generation serving and will answer nothing"
            )
        else:
            head = "install incomplete: a corpus was refused or failed"
        return "\n".join([head, *lines])


#: Variable-name endings the install report never prints the value of.
_CREDENTIAL_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")


class _Services(Protocol):
    """The side-effecting operations, injected so the driver is testable without a database."""

    def dim(self) -> int: ...
    def apply_schema(self, dsn: str, *, dim: int) -> None: ...
    def grant(self, dsn: str, *, role: str) -> None: ...
    def configure_fact_boundary(
        self, dsn: str, *, serving_role: str | None, controller_dsn: str
    ) -> None: ...
    def run(
        self, spec: CorpusSpec, *, progress: Callable[[str], None] | None = None
    ) -> CorpusOutcome: ...
    def index_legacy(self, spec: CorpusSpec) -> LegacyIndex: ...
    def active_generation(self, tenant: str) -> str | None: ...
    def server_embedding_env(self) -> dict[str, str]: ...
    def smoke(self, block: ServerBlock) -> SmokeResult: ...


@dataclass
class _RealServices:
    """The production wiring. Constructed lazily so importing this module opens no connection."""

    config: HeadlessConfig
    #: `init=False` so it is not a public constructor keyword, and `compare=False` so two services
    #: built from one config do not start equal and become unequal the moment one is used.
    _embedder: Embedder | None = field(default=None, repr=False, compare=False, init=False)
    #: The atomic rescue settings the corpora are built and served under (`_atomic_rescue_env`).
    atomic_env: dict[str, str] = field(default_factory=dict, compare=False, init=False)

    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = resolve_embedder(self.config.embedder)
        return self._embedder

    def dim(self) -> int:
        """Asked of the wiring, so the ONE embedder it holds answers it.

        `run_headless` used to call `resolve_embedder` itself for the dimension and throw the
        instance away, so a real install built two embedders — two eagerly-loaded ONNX sessions for
        the default local model — and an injected fake still triggered a real model load, which is
        the opposite of what injecting services is for.
        """
        return self.embedder().dim

    def server_embedding_env(self) -> dict[str, str]:
        """The settings a server needs to resolve the embedder this run builds with.

        Clear an inherited profile unless `RECALL_EMBED_PROFILE` is set. Otherwise send the profile
        and what it needs (a hosted
        profile's key, a local profile's model path and `RECALL_MODEL_SHA256`), exactly as
        `recall setup --lite` writes them, refusing when they cannot be reproduced. Without it
        the registered servers resolved the plain `RECALL_EMBEDDER` while the corpora were built
        under the profile.
        """
        if not os.environ.get("RECALL_EMBED_PROFILE", "").strip():
            return {"RECALL_EMBED_PROFILE": ""}
        from recall.lite.setup import _embedding_environment

        values = _embedding_environment(
            self.embedder(), self.config.embedder, registration_required=True
        )
        return dict(values or {})

    def active_generation(self, tenant: str) -> str | None:
        """The generation `tenant` serves now in the configured database, or None if it serves none."""
        from recall.generation_types import NoActiveGeneration

        try:
            return GenerationManager(
                self.config.resolved_dsn, tenant, actor="recall-wizard"
            ).active_generation_id()
        except NoActiveGeneration:
            return None

    def apply_schema(self, dsn: str, *, dim: int) -> None:
        from recall.schema import apply_migrations

        apply_migrations(dsn, dim=dim)

    def grant(self, dsn: str, *, role: str) -> None:
        """Grant the serving role its privileges, over the DDL-owner connection that can.

        No migration emits a GRANT (`recall.schema.serving_grants` says so and says why), and
        `serving_grants` had exactly one caller in the package: a CLI subcommand that only PRINTS
        the SQL. So a two-role install — the deployment the two DSN keys exist for — completed
        "successfully" and then failed at the first query with `permission denied`. It cannot fail
        locally or in CI, where both DSNs are the same superuser.
        """
        import psycopg

        from recall.schema import serving_grants

        with psycopg.connect(dsn, connect_timeout=10) as conn, conn.transaction():
            for statement in serving_grants(role):
                conn.execute(statement)

    def configure_fact_boundary(
        self, dsn: str, *, serving_role: str | None, controller_dsn: str
    ) -> None:
        """Install the strict two-role fact boundary over the DDL-owner connection."""
        # Guarded here as well as by the CLI, because the desktop installer calls `run_headless`
        # directly, and this DSN's password is what the LOGIN role below is created with.
        require_secure_dsn(controller_dsn)
        if not serving_role:
            raise ValueError("serving_role is required")
        controller_parts = urlsplit(controller_dsn)
        controller_role = controller_parts.username
        controller_password = unquote(controller_parts.password) if controller_parts.password else None
        if controller_parts.scheme not in {"postgresql", "postgres"} or not controller_role:
            raise ValueError(
                "fact_write_dsn must be a PostgreSQL URL with a controller username"
            )
        if not controller_role.isidentifier():
            raise ValueError("the fact controller username must be a valid PostgreSQL role name")
        if controller_password is None:
            raise ValueError(
                "fact_write_dsn must include a password when the wizard creates a controller role"
            )
        import psycopg
        from psycopg import sql

        from recall.schema import controller_grants, serving_grants

        with psycopg.connect(dsn, connect_timeout=10) as conn:
            role_state = conn.execute(
                "SELECT rolcanlogin FROM pg_roles WHERE rolname = %s",
                (controller_role,),
            ).fetchone()
            conn.commit()
            if role_state is not None and not role_state[0]:
                raise ValueError(
                    f"controller role {controller_role!r} exists but cannot LOGIN; refusing to "
                    "alter an existing role implicitly"
                )
            if role_state is not None:
                with psycopg.connect(controller_dsn, connect_timeout=10) as controller:
                    controller.execute("SELECT 1")
            if role_state is None:
                # Hashed here, so the statement carries a SCRAM verifier rather than the password:
                # a server that logs DDL, or shows it in pg_stat_activity, would otherwise record
                # the plaintext. The server stores a verifier either way, so login is unchanged.
                verifier = conn.pgconn.encrypt_password(
                    controller_password.encode(), controller_role.encode(), b"scram-sha-256"
                ).decode()
                with conn.transaction():
                    conn.execute(
                        sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                            sql.Identifier(controller_role), sql.Literal(verifier)
                        )
                    )
                # Verified BEFORE anything is granted to it. PostgreSQL refuses `DROP ROLE` for a
                # role that still holds privileges, so when the grants committed first this
                # rollback raised DependentObjectsStillExist, hid the real login failure and left
                # a LOGIN role holding the fact-ledger grants behind.
                try:
                    with psycopg.connect(controller_dsn, connect_timeout=10) as controller:
                        controller.execute("SELECT 1")
                except Exception as login_error:  # BROAD-CATCH: fail-closed
                    try:
                        with psycopg.connect(dsn, autocommit=True, connect_timeout=10) as cleanup:
                            cleanup.execute(
                                sql.SQL("DROP ROLE IF EXISTS {}").format(
                                    sql.Identifier(controller_role)
                                )
                            )
                    except Exception as cleanup_error:  # BROAD-CATCH: fail-closed
                        # The login failure is the cause the operator must see; the failed
                        # cleanup rides along with it rather than replacing it.
                        login_error.add_note(
                            f"also could not remove the new role {controller_role!r}: "
                            f"{scrub_dsn_secrets(str(cleanup_error))}"
                        )
                    raise
            with conn.transaction():
                for statement in serving_grants(serving_role, strict=True):
                    conn.execute(statement)
                for statement in controller_grants(controller_role):
                    conn.execute(statement)

    def index_legacy(self, spec: CorpusSpec) -> LegacyIndex:
        """Index an uncalibrated corpus into the legacy `chunks` table, under ITS OWN tenant.

        `recall.setup.index_memory_directory` exists and is deliberately not used: it swallows
        every exception to print a suggestion, which is right for an interactive scaffolder and
        wrong for a driver whose report is the only thing a CI job reads.

        The directory is created when absent, because `memory_corpus`'s docstring says the wizard
        creates it and `CorpusSpec` deliberately permits an absent root on that basis. A fresh
        install therefore gets an empty, working memory tenant rather than a refusal.
        """
        from recall.cache import default_cache
        from recall.index import Indexer, chunk_text
        from recall.store import DEFAULT_TABLE, PgVectorStore

        spec.root.mkdir(parents=True, exist_ok=True)
        embedder = self.embedder()
        with PgVectorStore(
            self.config.resolved_dsn, dim=embedder.dim, table=DEFAULT_TABLE, tenant=spec.tenant
        ) as store:
            store.check_schema()
            with default_cache() as cache:
                stats = Indexer(store, embedder, chunker=chunk_text, cache=cache).index_path(
                    spec.root, glob=spec.glob
                )
        return LegacyIndex(tenant=spec.tenant, files=stats.files, chunks=stats.chunks)

    def has_legacy_rows(self, tenant: str) -> bool:
        """Whether `tenant` holds any row in the legacy `chunks` table of the configured database.

        Asked before a recorded legacy index is reused, for the reason `active_generation` is asked
        for a generation: a removed volume or a recreated database keeps the config digest, so the
        state file alone would report an empty tenant as indexed.
        """
        import psycopg

        with psycopg.connect(self.config.resolved_dsn, connect_timeout=10) as conn:
            conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (tenant,))
            row = conn.execute(
                "SELECT 1 FROM chunks WHERE tenant_id = %s LIMIT 1", (tenant,)
            ).fetchone()
        return row is not None

    def smoke(self, block: ServerBlock) -> SmokeResult:
        """Run a host-side smoke search for one configured tenant.

        The store is chosen from the BLOCK's own `RECALL_ENV`, mirroring the `generation_mode`
        branch in `recall_mcp.server` that selects `GenerationStore`, because the point is to
        exercise the configured store and trust settings. This search uses the wizard's embedder.
        It does not start the configured MCP process or establish container runtime compatibility.

        The query is drawn from the tenant's OWN indexed text. A fixed question would abstain on
        every corpus and prove only that nothing raised; a phrase the corpus actually contains can
        produce a hit, so an empty result is informative instead of expected.
        """
        import psycopg

        from recall.generation_store import GenerationStore
        from recall.store import DEFAULT_TABLE, PgVectorStore
        from recall.trust import trusted_search
        from recall.trust_policy import TrustPolicy

        production = block.env.get("RECALL_ENV") == "production"
        table = "recall_chunks_v1" if production else DEFAULT_TABLE
        # Written out per branch rather than interpolated: a query built by f-string is the shape
        # that goes wrong later, even when today's value is a constant.
        statement = (
            "SELECT text FROM recall_chunks_v1 WHERE tenant_id = %s LIMIT 1"
            if production
            else "SELECT text FROM chunks WHERE tenant_id = %s LIMIT 1"
        )
        try:
            with psycopg.connect(self.config.resolved_dsn, connect_timeout=10) as conn:
                conn.execute("SELECT set_config('recall.tenant_id', %s, false)", (block.tenant,))
                row = conn.execute(statement, (block.tenant,)).fetchone()
        except Exception as exc:  # noqa: BLE001 - a failure to look is a failure, and it is reported  # BROAD-CATCH: error-translation
            return _failed_smoke(self.config, block.tenant, "", exc)

        if not row or not str(row[0]).strip():
            return SmokeResult(
                tenant=block.tenant,
                query="",
                hits=0,
                abstained=True,
                trust_state="unknown",
                failure_code=None,
                empty=True,
            )

        # A short phrase, not the whole chunk: a chunk-length query is a different retrieval problem
        # and would not resemble anything a user types.
        query = " ".join(str(row[0]).split()[:8])
        embedder = self.embedder()
        try:
            # Annotated as the base, matching `recall_mcp/server.py`'s own `store: PgVectorStore`.
            # `GenerationStore` subclasses it, and `trusted_search` takes the base.
            store: PgVectorStore
            if production:
                store = GenerationStore(self.config.resolved_dsn, dim=embedder.dim, tenant=block.tenant)
            else:
                store = PgVectorStore(
                    self.config.resolved_dsn, dim=embedder.dim, table=table, tenant=block.tenant
                )
            with store:
                # ⚠️ **The BLOCK's trust mode, not this process's.** `trusted_search` resolves its
                # policy from `TrustPolicy.from_env()` when none is passed, which reads the WIZARD's
                # environment — and the wizard sets no `RECALL_TRUST_MODE`, so every smoke ran
                # strict regardless of what the server being smoke-tested was configured with.
                #
                # Measured on a clean install: `default-memory` is written with
                # `RECALL_TRUST_MODE=development` and its smoke reported
                # `TrustRefusal: INDEX_NOT_READY: refused in strict trust mode`, then the run
                # concluded "install incomplete". The corpus was fine and the server as configured
                # would have answered it; the check was testing a configuration nobody runs, while
                # its own message says "a query through this server's own configuration".
                result = trusted_search(
                    store, embedder, query, k=5, policy=TrustPolicy.from_env(block.env),
                    # And its atomic rescue, which reads the environment the same way.
                    env={**_rescue_base_env(), **block.env},
                )
        except Exception as exc:  # noqa: BLE001 - THIS is the failure the smoke test exists for  # BROAD-CATCH: error-translation
            return _failed_smoke(self.config, block.tenant, query, exc)

        return SmokeResult(
            tenant=block.tenant,
            query=query,
            hits=len(result.hits),
            abstained=result.abstained,
            trust_state=result.trust_state,
            failure_code=result.failure_code,
        )

    def run(
        self, spec: CorpusSpec, *, progress: Callable[[str], None] | None = None
    ) -> CorpusOutcome:
        return run_corpus(
            spec,
            # `development` for the BUILD, and the corpus's own value for SERVING. A production
            # build requires a verifiable embedder identity, which the wizard's embedders do not
            # have; a calibrated corpus is nonetheless served with `RECALL_ENV=production` and
            # `RECALL_INDEX_MODE=generation`, because the runtime route (`RECALL_INDEX_MODE`, or its
            # `RECALL_ENV` compatibility default when unset) is what selects the generation store,
            # and the server block pins both. The two coexist
            # because each MCP server gets its own env block. (This comment used to blame a file://
            # manifest. Nothing gates file:// on the environment — see `_BUILD_ENVIRONMENTS` in
            # pipeline.py for the correction.)
            #
            # ⛔ **`serving_environment` is not cosmetic here: without it the certification gate ran
            # on nothing the wizard produces.** `promote` keyed on the build environment, which is
            # `development` for every corpus this installer creates, so every real first install
            # took the ungated branch and was then served as production. Passing the spec's own
            # value makes the installed path the gated one.
            manager=GenerationManager(
                self.config.resolved_dsn,
                spec.tenant,
                actor="recall-wizard",
                environment="development",
                serving_environment=spec.serving_environment,
            ),
            calibrations=CalibrationRepository(self.config.resolved_dsn, spec.tenant),
            embedder=self.embedder(),
            corpus_version=self.config.corpus_version,
            project=self.config.project,
            progress=progress,
            rescue=self._rescue_builder(spec.tenant),
        )

    def _rescue_builder(self, tenant: str) -> Callable[[str], str | None] | None:
        """Build a certified generation's atomic rescue, and its compiled graph when that is on for
        the tenant, under the settings its server gets."""
        from recall.compiled_graph.service import compiled_graph_mode
        from recall.lite.atomic import MODE_ENV

        env = {**_rescue_base_env(), **self.atomic_env}
        rescue_active = self.atomic_env.get(MODE_ENV, "").lower() == "active"
        try:
            graph_on = compiled_graph_mode(env, tenant) != "off"
        except ValueError:
            # A malformed mode is reported by the build itself, which never raises.
            graph_on = True
        if not rescue_active and not graph_on:
            return None
        if not rescue_active:
            # Only the compiled graph: the rescue's own gate would read the process's mode from
            # `env` and could refuse a rescue that `atomic_env` turned off.
            from recall.compiled_graph.service import ensure_for_generation

            def compile_only(generation_id: str) -> None:
                # It never raises and logs its own failure; the promotion goes on either way.
                ensure_for_generation(self.config.resolved_dsn, tenant, generation_id, self.embedder, env)

            return compile_only
        from recall.generation_rescue import ensure_for_promotion

        return lambda generation_id: ensure_for_promotion(
            self.config.resolved_dsn, tenant, generation_id, self.embedder, env=env
        )


def _rescue_base_env() -> dict[str, str]:
    """This process's environment without RECALL_ATOMIC_RESCUE_MODE_BY_TENANT: the base of the
    rescue builder's and the smoke test's. A re-run from the project directory holds the previous
    run's, from the `.env` the CLI loads, and it would override the mode this run registers (CCA
    ENV-003)."""
    from recall.lite.atomic import MODE_BY_TENANT_ENV

    return {key: value for key, value in os.environ.items() if key != MODE_BY_TENANT_ENV}


def _failed_smoke(config: HeadlessConfig, tenant: str, query: str, exc: Exception) -> SmokeResult:
    """The smoke result for a query that raised, scrubbed of every DSN the run holds."""
    return SmokeResult(
        tenant=tenant,
        query=query,
        hits=0,
        abstained=True,
        trust_state="unknown",
        failure_code=None,
        error=scrub_dsn_secrets(
            f"{type(exc).__name__}: {exc}", config.resolved_dsn, config.resolved_migration_dsn
        ),
    )


def _database_identity(dsn: str) -> tuple[str, int | None, str]:
    """Host, port and database name — what decides whether two DSNs reach the same database."""
    parts = urlsplit(dsn)
    port = parse_qs(parts.query).get("port", [""])[-1] or parts.port or os.environ.get("PGPORT") or "5432"
    return (parts.hostname or "", int(port), parts.path)


def load_config(path: str | Path) -> HeadlessConfig:
    """Read and validate the config, naming the key at fault rather than the line number."""
    location = Path(path)
    try:
        raw = json.loads(location.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        hint = ""
        if "Invalid \\escape" in str(exc):
            # The commonest way a Windows operator writes this file, and the message names neither
            # backslashes nor paths.
            hint = (
                " On Windows write paths with doubled backslashes (C:\\\\corpus\\\\docs) or with "
                "forward slashes (C:/corpus/docs)."
            )
        raise ConfigRefusal(f"cannot read the wizard config {location}: {exc}.{hint}") from exc
    except OSError as exc:
        raise ConfigRefusal(f"cannot read the wizard config {location}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigRefusal(
            f"the wizard config {location} must be a JSON object, not {type(raw).__name__}"
        )

    # A typo in a key name was silently discarded, so `"tabel"` looked like it had been applied.
    unknown = tuple(sorted(set(raw) - set(_REQUIRED) - set(_OPTIONAL)))
    if unknown:
        raise ConfigRefusal(
            f"the wizard config {location} has unknown keys: {', '.join(unknown)}. "
            f"Known keys are {', '.join((*_REQUIRED, *_OPTIONAL))}.",
            unknown,
        )

    # Type-checked, not stringified. `str(raw.get(key, ""))` read `null` as "None", `0` as "0" and
    # `false` as "False", all non-empty, so every non-string JSON value passed this check and was
    # then coerced into that garbage — or reached `Path()` and raised a bare `TypeError` out of the
    # very function whose docstring promises to name the key at fault.
    missing = tuple(
        key for key in _REQUIRED if not isinstance(raw.get(key), str) or not raw[key].strip()
    )
    if missing:
        raise ConfigRefusal(
            f"the wizard config {location} is missing, or has a non-string value for, "
            f"{', '.join(missing)}. Every one of {', '.join(_REQUIRED)} is required as a "
            "non-empty string; none has a default the wizard could guess without being wrong "
            "somewhere.",
            missing,
        )

    for key in _ROOT_KEYS:
        # Checked here as well as in `CorpusSpec`, because that refusal names the PATH and this
        # reader needs to be told which config KEY holds it.
        if not Path(raw[key]).is_absolute():
            raise ConfigRefusal(
                f"{key} must be an absolute path on this platform, not {raw[key]!r}: {RELATIVE_ROOT}",
                (key,),
            )

    for key in _OPTIONAL:
        if key in raw and raw[key] is not None and not isinstance(raw[key], str):
            raise ConfigRefusal(
                f"{key} must be a string or absent, not {type(raw[key]).__name__}", (key,)
            )

    # Checked with the same rule as the required roots, and for the same reason: a relative path
    # here resolves against the wizard's own working directory, so the file would land somewhere
    # that depends on where the command happened to be run from.
    for optional_root, consequence in (
        ("project_root", "the MCP configuration would land somewhere unpredictable"),
        ("data_root", "the user's index would land somewhere they did not choose"),
    ):
        if raw.get(optional_root) and not Path(raw[optional_root]).is_absolute():
            raise ConfigRefusal(
                f"{optional_root} must be an absolute path on this platform, not "
                f"{raw[optional_root]!r}: {consequence}.",
                (optional_root,),
            )

    # `project_root` is the one root the wizard WRITES into, and it is checked HERE because the
    # writing happens last. Every corpus is built, calibrated, promoted and registered before
    # `write_project_files` is reached, so a bad value discovered there costs the whole install:
    # measured in CI, thirty minutes of work followed by `could not write .../project/.env: No such
    # file or directory` and `install incomplete`. The cheap check has to run before the expensive
    # work, not after it.
    #
    # Two conditions, deliberately answered differently, because they are different mistakes:
    #
    # * **The path exists and is not a directory.** Refused by name, like every other root, and the
    #   module docstring already calls this out as one of the three likeliest first-run conditions.
    #
    # * **The path is absent and so is its PARENT.** That is a typo, not an intent. Somebody who
    #   means `C:/Users/me/myapp` does not have `C:/Users/me` missing, so creating the whole tree
    #   would manufacture directories nobody named. A missing LEAF is the ordinary first install
    #   and is created by `write_project_files`, which is why only the parent is required here.
    project_root_raw = raw.get("project_root")
    if project_root_raw:
        candidate = Path(project_root_raw)
        if candidate.exists():
            if not candidate.is_dir():
                raise ConfigRefusal(
                    f"project_root {project_root_raw!r} exists and is not a directory. The wizard "
                    "writes .env and a CLAUDE.md block inside it, and neither can be written "
                    "underneath a file.",
                    ("project_root",),
                )
        elif not candidate.parent.is_dir():
            raise ConfigRefusal(
                f"project_root {project_root_raw!r} does not exist and neither does its parent "
                f"{str(candidate.parent)!r}. The wizard creates the last directory of a project "
                "root, because that is an ordinary first install; it does not create the tree "
                "above it, because a missing parent is a mistyped path rather than a place you "
                "meant to put a project. Create the parent, or correct the path.",
                ("project_root",),
            )
        # For the same reason: a `.env` there that still turns the removed entailment judge on is
        # refused by `write_project_files` too, but only after the whole build.
        from recall.setup import _removed_entailment_problem

        problem = _removed_entailment_problem(candidate / ".env")
        if problem is not None:
            raise ConfigRefusal(problem, ("project_root",))

    # `dsn` and `data_root` are ALTERNATIVES, and the refusal names both keys.
    #
    # Accepting both would mean silently ignoring one, which is the exact defect already fixed
    # twice on this branch: a setting taken and discarded looks applied and is not. Accepting
    # neither would leave the driver with nowhere to write, discovered as a connection error.
    has_dsn = bool(raw.get("dsn"))
    has_data_root = bool(raw.get("data_root"))
    if has_dsn and has_data_root:
        raise ConfigRefusal(
            "dsn and data_root cannot both be set. `dsn` uses a database somebody else "
            "provisioned, which is how CI drives this; `data_root` provisions one at a location "
            "the user chose, which is what an install does. Setting both means one is ignored, and "
            "you would not be able to tell which.",
            ("dsn", "data_root"),
        )
    if not has_dsn and not has_data_root:
        raise ConfigRefusal(
            "one of dsn or data_root is required: either point at an existing database, or say "
            "where the wizard should create one.",
            ("dsn", "data_root"),
        )
    if has_data_root and raw.get("migration_dsn"):
        raise ConfigRefusal(
            "migration_dsn cannot be set alongside data_root: the wizard provisions the database "
            "and owns both credentials, so a DDL address supplied here would be ignored.",
            ("migration_dsn", "data_root"),
        )

    # Stripped once, here, because `tenant_for` strips it to name the tenants while the desktop
    # profile and every chunk's provenance took the padded value, which names no tenant.
    project = (raw.get("project") or DEFAULT_PROJECT).strip()
    if not project:
        raise ConfigRefusal("project must not be blank", ("project",))

    return HeadlessConfig(
        embedder=raw["embedder"],
        corpus_version=raw["corpus_version"],
        docs_root=Path(raw["docs_root"]),
        code_root=Path(raw["code_root"]),
        memory_root=Path(raw["memory_root"]),
        dsn=raw.get("dsn") or None,
        # Defaulted to `dsn`, not left None. The ordinary install has one role, and requiring the
        # same string twice is a way to get them different by typo.
        migration_dsn=raw.get("migration_dsn") or raw.get("dsn") or None,
        data_root=Path(raw["data_root"]) if raw.get("data_root") else None,
        project=project,
        serving_role=raw.get("serving_role") or None,
        fact_write_dsn=raw.get("fact_write_dsn") or None,
        project_root=Path(raw["project_root"]) if raw.get("project_root") else None,
    )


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
            "deployment, but serving_role is absent. No migration emits a GRANT, so the serving "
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
    from recall.atomic_rescue import AtomicRescueArtifactError, atomic_rescue_when_missing
    from recall.lite.atomic import MODE_ENV, WHEN_MISSING_ENV, RescueSettingError, rescue_settings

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
    from recall.atomic_rescue import atomic_rescue_when_missing
    from recall.lite.atomic import MODE_ENV, ROOT_ENV, WHEN_MISSING_ENV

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
        block.env[WHEN_MISSING_ENV] = atomic_env.get(WHEN_MISSING_ENV, when_missing)


def _cli_rescue_env(blocks: tuple[ServerBlock, ...]) -> dict[str, str]:
    """The rescue settings for the project `.env`, so a `recall generation promote` run there builds.

    Per tenant, since one `.env` serves every tenant of the project and only some are active. A
    tenant pinned off is written too: without its entry the CLI fell back to whatever
    RECALL_ATOMIC_RESCUE_MODE the shell exports, where its server does not (CCA ENV-003).
    """
    from recall.lite.atomic import MODE_BY_TENANT_ENV, MODE_ENV, ROOT_ENV, WHEN_MISSING_ENV

    modes = ",".join(f"{block.tenant}:{block.env[MODE_ENV]}" for block in blocks if MODE_ENV in block.env)
    root = next((block.env[ROOT_ENV] for block in blocks if ROOT_ENV in block.env), "")
    when_missing = next((block.env[WHEN_MISSING_ENV] for block in blocks if WHEN_MISSING_ENV in block.env), "")
    return {
        **({MODE_BY_TENANT_ENV: modes} if modes else {}),
        **({ROOT_ENV: root} if root else {}),
        **({WHEN_MISSING_ENV: when_missing} if when_missing else {}),
    }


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

    def _remember() -> None:
        """Written after EVERY corpus, not at the end. The end is what a crashed run never reaches.

        A write failure is reported and swallowed. The state file is an OPTIMISATION: losing it
        costs a rebuild, while raising here would throw away a completed corpus because a directory
        was read-only, which is the more expensive of the two by a wide margin. The default path
        sits beside the operator's config, which they may well not own.
        """
        if state_path is None:
            return
        try:
            save_state(state_path, state)
        except OSError as exc:
            if progress:
                progress(
                    f"note: could not write {state_path} ({exc.strerror or exc}); this run cannot "
                    "be resumed, but nothing already built is lost"
                )

    outcomes: list[CorpusOutcome] = []
    refused: list[Refusal] = []
    failures: list[Failure] = []
    reused: list[str] = []
    for spec in plan.calibrated:
        # Inside the try, because asking the database can fail too, and by then an earlier corpus
        # of this run may already be promoted: that report is the one that must not be lost.
        try:
            recorded = state.outcome_for(spec.tenant)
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
                    builder = wiring._rescue_builder(spec.tenant)
                    try:
                        atomic = (builder(recorded.generation_id) or "") if builder else ""
                    except Exception as exc:  # BROAD-CATCH: fail-closed
                        # The generation is already serving: dropped to `failures`, whatever the
                        # cause, it would lose its server. Served with the rescue pinned off instead,
                        # or under `skip` active, built by its server (`_with_rescue`). Named by type
                        # only: a psycopg error can quote the password, and progress is printed.
                        atomic = ""
                        if progress:
                            from recall.atomic_rescue import atomic_rescue_when_missing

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
                outcomes.append(recorded)
                reused.append(spec.tenant)
                if progress:
                    progress(f"{spec.tenant}: reused from a previous run")
                continue
            outcome = wiring.run(spec, progress=_step_reporter(spec.tenant, progress))
            outcomes.append(outcome)
            state = state.with_outcome(outcome)
            _remember()
        except PipelineRefusal as exc:
            # Reported, not raised. The remaining corpora are independent and a user with one
            # working corpus is better off than a user with a traceback.
            refused.append(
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
            failures.append(
                Failure(
                    tenant=spec.tenant,
                    error=scrub_dsn_secrets(
                        f"{type(exc).__name__}: {exc}", config.resolved_dsn, config.resolved_migration_dsn
                    ),
                )
            )

    # The uncalibrated corpora. Driven, not skipped: `memory` is a third of the install, and a
    # report that says "skipped" for it describes an install nobody finished.
    indexed: list[LegacyIndex] = []
    for spec in plan.corpora:
        if spec.calibrated:
            continue
        try:
            previous = state.indexed_for(spec.tenant)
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
                indexed.append(previous)
                reused.append(spec.tenant)
                if progress:
                    progress(f"{spec.tenant}: reused from a previous run")
                continue
            if progress:
                progress(f"{spec.tenant}: index")
            entry = wiring.index_legacy(spec)
            indexed.append(entry)
            state = state.with_indexed(entry)
            _remember()
        except PipelineRefusal as exc:
            refused.append(
                Refusal(
                    tenant=spec.tenant,
                    reason=scrub_dsn_secrets(str(exc), config.resolved_dsn, config.resolved_migration_dsn),
                )
            )
        except Exception as exc:  # noqa: BLE001 - same reasoning as the calibrated loop above  # BROAD-CATCH: fail-open
            failures.append(
                Failure(
                    tenant=spec.tenant,
                    error=scrub_dsn_secrets(
                        f"{type(exc).__name__}: {exc}", config.resolved_dsn, config.resolved_migration_dsn
                    ),
                )
            )

    # The wiring. Written from what ACTUALLY happened, not from the plan: a tenant with nothing
    # promoted and nothing serving gets no server, because a production server over it would raise
    # `NoActiveGeneration` on every query rather than refuse with a failure code.
    promoted = frozenset(o.tenant for o in outcomes if o.promoted)
    serving = promoted | frozenset(
        o.tenant for o in outcomes if o.previously_serving
    ) | frozenset(i.tenant for i in indexed)
    blocks, unservable = server_blocks(
        plan,
        dsn=config.resolved_dsn,
        promoted=promoted,
        serving=serving,
        fact_write_dsn=config.fact_write_dsn,
        embedding_env=embedding_env,
    )
    _with_rescue(blocks, outcomes, atomic_env)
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
            failed_tenants = {entry.tenant for entry in refused} | {
                entry.tenant for entry in failures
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
            failures.append(
                Failure(
                    tenant="desktop",
                    error=f"could not write {getattr(exc, 'filename', None) or 'the desktop profile'}: "
                    f"{getattr(exc, 'strerror', None) or exc}",
                )
            )

    # Bound before the branch, not inside the `try`: the failure path and the no-`project_root`
    # path both reach the report, and an unbound name there would turn a written install into a
    # NameError at the moment it reports success.
    registration: LocalScopeRegistration | None = None
    clients: tuple[tuple[str, str], ...] = ()
    unregistered_servers: tuple[ServerBlock, ...] = ()
    if config.project_root is not None:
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
        # A missing `mcp` extra is refused at the top of this function, before the build.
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
    else:
        unregistered_servers, blocks = blocks, ()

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

    return HeadlessReport(
        outcomes=tuple(outcomes),
        refused=tuple(refused),
        failures=tuple(failures),
        indexed=tuple(indexed),
        reused=tuple(reused),
        servers=blocks,
        registration=registration,
        clients=clients,
        unservable=unservable,
        files_written=files,
        smoke=smoke,
        atomic_note=atomic_note,
        unregistered_servers=unregistered_servers,
    )
