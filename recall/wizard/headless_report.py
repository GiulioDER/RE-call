"""The report a headless install returns, and the text it renders for the operator.

Split from `recall.wizard.headless`, which re-exports every public name here, so the run and the
report can be read apart: the run decides what happened, and this module only says it.
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from recall.wizard.headless_services import LegacyIndex
from recall.wizard.pipeline import CorpusOutcome
from recall.wizard.wiring import LocalScopeRegistration, ServerBlock, SmokeResult, UnservableTenant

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

#: Variable-name endings the install report never prints the value of.
_CREDENTIAL_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_PASSWD")


@dataclass(frozen=True)
class Refusal:
    """A corpus the driver could not even attempt, and the reason. Nothing was built."""

    tenant: str
    reason: str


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

        return "\n".join(
            [
                self._headline(),
                *self._corpus_lines(width, detail),
                *self._server_lines(width, indent, detail),
                *self._wiring_lines(detail),
            ]
        )

    def _corpus_lines(self, width: int, detail: Callable[[str], str]) -> list[str]:
        """One entry per corpus: built, refused, failed or indexed."""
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
        return lines

    def _server_lines(self, width: int, indent: str, detail: Callable[[str], str]) -> list[str]:
        """The servers registered, the tenants left without one, and each smoke query."""
        lines: list[str] = []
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
        return lines

    def _wiring_lines(self, detail: Callable[[str], str]) -> list[str]:
        """The files written, and what was done about registering the servers with each client."""
        lines: list[str] = []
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
        return lines

    def _headline(self) -> str:
        """The first line: whether the install is complete and, when it is not, why."""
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
        return head
