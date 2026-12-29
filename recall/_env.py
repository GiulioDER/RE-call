"""Minimal, dependency-free `.env` loader for local dev.

Reads ``KEY=VALUE`` lines from a `.env` file into ``os.environ`` WITHOUT overriding variables that
are already set. The `.env` file is gitignored — it is for local secrets (e.g. VOYAGE_API_KEY),
never committed. Entry points call ``load_dotenv()`` so those keys are picked up.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from contextvars import ContextVar, Token
from pathlib import Path


#: What `recall.setup._quote_env` writes, mapped back. Keep the two in step: a value this cannot
#: undo is a value the writer must not produce.
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "r": "\r"}


def _unquote(raw: str) -> str:
    """Undo the quoting `_quote_env` applies, and nothing else.

    This used to be `val.strip().strip('"').strip("'")`, which is wrong in two ways at once on a
    value the writer escaped. It leaves the backslashes in place, so `my model \\"quoted\\"` comes
    back carrying them; and `str.strip` removes EVERY trailing quote it finds, including the one
    that belonged to an escape, so the value also loses a character off the end. A model id or a
    base URL containing a quote therefore did not survive the trip it had just made.

    A line that is NOT a matched quoted pair keeps the old lenient behaviour, stripping a stray
    outer quote. That is deliberate: a first version of this returned such a line untouched, which
    reads better in isolation but silently changes how an existing hand-written `.env` is
    interpreted. Somebody upgrading with `RECALL_SERVING_DSN="postgresql://...` and no closing
    quote had a working file, and this function's job is to fix the round trip the writer broke,
    not to start rejecting files that worked yesterday.
    """
    val = raw.strip()
    if val.startswith("#") and raw[:1].isspace():
        # `KEY= # comment` is an empty value, as python-dotenv reads it from 1.2.4 on (the
        # benchmark loaders use it); `KEY=#x`, with no space, stays the value `#x`.
        return ""
    if len(val) < 2 or val[0] != val[-1] or val[0] not in "\"'":
        return val.strip('"').strip("'")
    inner = val[1:-1]
    if val[0] == "'":
        # `_quote_env` never emits single quotes, so there is nothing to unescape inside them.
        return inner
    out: list[str] = []
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == "\\" and i + 1 < len(inner):
            nxt = inner[i + 1]
            # An unrecognised escape keeps both characters rather than silently eating the
            # backslash: this parser's job is fidelity, not interpretation.
            out.append(_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def load_dotenv(path: str | Path = ".env") -> None:
    """Apply a `.env` ALL-OR-NOTHING: parse the whole file, then set the variables.

    This used to assign into `os.environ` inside the parse loop, one key at a time. A malformed
    line therefore left every earlier key applied and every later one dropped, and because the
    caller treats a failure as "no .env", that half-configured state was silent. Measured
    consequence: a file whose second line held a NUL byte set `VOYAGE_API_KEY` (live, billing)
    while `RECALL_SERVING_DSN` never arrived, so the DSN fell back to the local default, passed
    the insecure-DSN guard because it is local, and indexed into the wrong database.

    A NUL is the realistic trigger, from a `.env` truncated by a crash mid-write: it is valid
    UTF-8, so `read_text` succeeds and `os.environ.__setitem__` is what raises.

    Two things a first version of this rewrite got wrong, found by audit, both from checking
    a key's fate too late:

    * A key already in `os.environ` was never going to be applied, so it must not be able to
      fail the whole file. The first version ran the NUL check on every parsed key regardless,
      so a corrupt byte on a line that would have been SKIPPED anyway still discarded a file
      that previously loaded completely.
    * A key repeated in the file used to resolve to its FIRST occurrence — the incremental
      version applied line 1, then skipped line 2 because the key was already set. Collecting
      into a dict and assigning `pending[key] = val` on every line silently flipped that to
      LAST-wins, with no test covering a repeated key to catch it. `recall/setup.py` appends
      its block to the end of an existing `.env`, so this is not a hypothetical: a hand-written
      line above the block used to win and would have started losing to it.

    Both are fixed the same way: decide whether a line matters (not already exported, not
    already claimed by an earlier line in this file) BEFORE parsing its content for validity.
    """
    p = Path(path)
    if not p.exists():
        return
    pending: dict[str, str] = {}
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if os.name == "nt":
            key = key.upper()
        val = _unquote(val)
        if not key or key in os.environ or key in pending:
            # An exported variable always wins over the file, and so does the file's OWN
            # first occurrence of a key — checked before validity, so a line that was never
            # going to apply cannot fail one that already has.
            continue
        if "\x00" in key or "\x00" in val:
            raise ValueError(f"{p}: embedded null character in {key!r}")
        pending[key] = val
    applied: list[str] = []
    try:
        for key, val in pending.items():
            os.environ[key] = val
            applied.append(key)
    except (OSError, ValueError):
        for key in reversed(applied):
            del os.environ[key]
        raise


def refuse_current_directory_executables() -> None:
    """Stop every child this process starts from running an executable found in the working directory.

    Windows CreateProcess searches the current directory before PATH for a bare name such as `git`,
    `docker` or `powershell`, so a `git.exe` committed at the root of a repository somebody cloned
    would run in place of git. This variable turns that search off for every child this process
    starts; elsewhere it is inert. Every console script calls it first (M2,
    `tests/test_entry_points_refuse_cwd_executables.py`); `recall_hooks` sets the variable inline
    rather than import this package on every hook. The wizard also calls it where it runs `docker`,
    `wsl`, `systeminfo` or `nvidia-smi`, since other callers reach those functions. CreateProcess and
    `shutil.which` read this process's environment, so a child `env=` would not do.
    """
    os.environ["NoDefaultCurrentDirectoryInExePath"] = "1"


#: The values `truthy` reads as true, after strip and lower.
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def truthy(raw: str | None) -> bool:
    """The one affirmative-boolean vocabulary for environment values.

    `{"1", "true", "yes", "on"}` after strip+lower, and nothing else. This literal set was
    re-implemented at least eleven times across the product packages; sites with the plain
    semantics delegate here so the vocabulary cannot fork. Because anything unrecognised reads
    as false, a security opt-out such as `recall.dsn_security._env_opt_out` delegates here too:
    a typo keeps the guard. Strict readers, which refuse an unrecognised value instead of
    reading it as false (`strict_bool` below, and the three-way readers that list their own
    false values too), differ on purpose and keep their own checks.
    """
    return raw is not None and raw.strip().lower() in _TRUE_VALUES


#: The values `strict_bool` reads as false. `recall setup` used to write `RECALL_ENTAILMENT="0"`
#: into every generated `.env`, so this set is what a configuration left over from that wizard
#: holds, and it must keep being accepted without a word.
_FALSE_VALUES = frozenset({"0", "false", "no", "off", ""})

#: The refusal `refuse_removed_entailment` raises. A module constant so the CLI, the MCP server
#: and the tests quote one sentence.
REMOVED_ENTAILMENT_MESSAGE = (
    "RECALL_ENTAILMENT: the entailment judge was removed after recall-rag 0.14.0; unset "
    "RECALL_ENTAILMENT (results are no longer filtered by it)"
)


def refuse_removed_entailment(env: "Mapping[str, str] | None" = None) -> None:
    """Refuse a configuration that still asks for the removed entailment judge.

    The QNLI judge that `RECALL_ENTAILMENT` switched on has been removed. A deployment that set it
    to a true value was relying on a STRICTER filter: hits the judge rejected were demoted and the
    search could abstain. Ignoring the variable silently would therefore WIDEN what that
    deployment is served, with nothing to say so, which is the one failure a trust layer must not
    have. So a true value refuses, loudly, at every CLI command that applied the judge (search,
    demo, code, quickstart, through `recall.cli_commands._shared._refuse_removed_entailment`), at
    MCP server startup, and where `recall setup` and `recall wizard` would rewrite a `.env` holding
    it (`recall.setup._removed_entailment_problem`); all of them share this one helper so they
    cannot drift.

    A false value (`"0"`, `"false"`, `"no"`, `"off"`, empty) or an unset variable is accepted
    silently: it asked for nothing that has gone. Any other value refuses as well, as it did
    before the removal (the old resolver raised on a non boolean), because a typo cannot be read
    as either intent. `RECALL_ENTAILMENT_MODEL` and `RECALL_ENTAILMENT_REVISION` only ever chose
    the judge's weights, so on their own they change nothing and are ignored.
    """
    source = os.environ if env is None else env
    raw = source.get("RECALL_ENTAILMENT")
    if raw is None or raw.strip().lower() in _FALSE_VALUES:
        return
    raise ValueError(REMOVED_ENTAILMENT_MESSAGE)


#: The paths a generation-scoped dense query can take; see `recall.generation_store`.
GENERATION_DENSE_SEARCH_VALUES = frozenset({"exact", "hnsw"})


def parse_generation_dense_search(raw: str | None) -> str:
    """`RECALL_GENERATION_DENSE_SEARCH`, normalised: unset or empty means `exact`.

    One parser for the store, which reads it on every query, and for MCP startup validation, so a
    value startup admits is exactly one a query accepts. Case and surrounding whitespace are
    ignored, as for the other mode keys; anything else refuses, naming the variable.
    """
    value = (raw or "").strip().lower() or "exact"
    if value not in GENERATION_DENSE_SEARCH_VALUES:
        raise ValueError(
            f"RECALL_GENERATION_DENSE_SEARCH={raw!r} is not one of "
            f"{sorted(GENERATION_DENSE_SEARCH_VALUES)}"
        )
    return value


def strict_bool(raw: str | None, *, name: str) -> bool:
    """Parse a security sensitive boolean and reject typos instead of treating them as false."""
    value = "" if raw is None else raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"{name}={raw!r} is not a boolean; expected true or false")


def upcoming_evidence_enabled(env: Mapping[str, str]) -> bool:
    """`RECALL_UPCOMING_EVIDENCE`: on when unset or blank; a value that is not a boolean is refused."""
    raw = env.get("RECALL_UPCOMING_EVIDENCE", "").strip() or "on"
    return strict_bool(raw, name="RECALL_UPCOMING_EVIDENCE")


def env_is_production(env: "dict[str, str] | None" = None) -> bool:
    """True when RECALL_ENV names production, normalised with strip+lower.

    The `.strip()` is the point: production-gate sites were split between `.lower()` and
    `.strip().lower()`, so a padded value (a trailing space from a systemd EnvironmentFile or
    a Windows `set`) read as production at some gates and development at others — one
    deployment across two policy sets. One helper keeps every gate reading the same value.
    """
    import os

    source = env if env is not None else os.environ
    return source.get("RECALL_ENV", "development").strip().lower() == "production"


_ATOMIC_RESCUE_MODES = ("off", "shadow", "active")


def atomic_rescue_mode(source: Mapping[str, str]) -> str:
    """`RECALL_ATOMIC_RESCUE_MODE` stripped and lower cased; unset means off.

    Startup validation, the trusted search's retriever and the reasoning path's shadow all read
    the mode here. Startup and the retriever refuse a value outside `_ATOMIC_RESCUE_MODES`; a
    reader that only compares it with `shadow` treats any other value as no shadow.
    """
    return source.get("RECALL_ATOMIC_RESCUE_MODE", "off").strip().lower()


def atomic_rescue_modes_by_tenant(source: Mapping[str, str]) -> dict[str, str]:
    """Parse `RECALL_ATOMIC_RESCUE_MODE_BY_TENANT` (`tenant:mode,...`) into a tenant to mode map.

    The rescue mode is otherwise process-wide, so one process could not serve a tenant whose
    generation has a rescue artifact beside one whose generation has none: the second tenant's
    every search fails on the missing manifest. Each entry splits on its LAST colon, as
    `RECALL_OIDC_SUBJECT_TENANTS` does; a malformed or repeated entry refuses at startup. A tenant
    the server does not serve is not refused, because one host `.env` can feed several
    single-tenant servers; the server warns about it at startup instead
    (`unserved_atomic_rescue_tenants`).
    """
    return modes_by_tenant(source, "RECALL_ATOMIC_RESCUE_MODE_BY_TENANT", _ATOMIC_RESCUE_MODES)


def modes_by_tenant(source: Mapping[str, str], name: str, allowed: tuple[str, ...]) -> dict[str, str]:
    """Parse the `tenant:mode,...` variable `name`; a malformed or repeated entry raises.

    Each entry splits on its LAST colon, because a tenant name may contain one.
    """
    modes: dict[str, str] = {}
    for entry in (item.strip() for item in source.get(name, "").split(",")):
        if not entry:
            continue
        tenant, _, mode = entry.rpartition(":")
        tenant, mode = tenant.strip(), mode.strip().lower()
        if not tenant or mode not in allowed:
            raise ValueError(f"{name} entry {entry!r} is malformed; expected tenant:{'|'.join(allowed)}")
        if tenant in modes:
            raise ValueError(f"{name} names tenant {tenant!r} twice")
        modes[tenant] = mode
    return modes


def tenant_retrieval_environment(values: Mapping[str, str], tenant: str | None) -> dict[str, str]:
    """`values` with the atomic rescue mode replaced by `tenant`'s override, when it has one."""
    resolved = dict(values)
    override = atomic_rescue_modes_by_tenant(values).get(tenant) if tenant is not None else None
    if override is not None:
        resolved["RECALL_ATOMIC_RESCUE_MODE"] = override
    return resolved

_RUNTIME_ENVIRONMENT: ContextVar[Mapping[str, str] | None] = ContextVar(
    "recall_runtime_environment", default=None
)


def activate_runtime_environment(env: Mapping[str, str]) -> Token[Mapping[str, str] | None]:
    """Bind the adapter's validated environment to the current execution context."""
    return _RUNTIME_ENVIRONMENT.set(env)


def reset_runtime_environment(token: Token[Mapping[str, str] | None]) -> None:
    """Restore the environment previously bound to this execution context."""
    _RUNTIME_ENVIRONMENT.reset(token)


def runtime_environment() -> Mapping[str, str]:
    """Return the bound environment or the process environment outside an adapter."""
    env = _RUNTIME_ENVIRONMENT.get()
    return os.environ if env is None else env
