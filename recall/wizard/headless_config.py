"""Load and validate the headless wizard's JSON configuration."""

from __future__ import annotations

import json
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any

from recall.wizard.corpora import DEFAULT_PROJECT, RELATIVE_ROOT
from recall.wizard.pipeline import PipelineRefusal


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
    #: No migration emits a GRANT to a serving role, because the role name is a deployment decision the packaged SQL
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


def load_config(path: str | Path) -> HeadlessConfig:
    """Read and validate the config, naming the key at fault rather than the line number."""
    location = Path(path)
    raw = _read_raw(location)
    _refuse_unknown_keys(raw, location)
    _refuse_missing_required(raw, location)
    _refuse_malformed_values(raw)
    _refuse_unusable_project_root(raw)
    _refuse_conflicting_database(raw)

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


def _read_raw(location: Path) -> dict[str, Any]:
    """The config file parsed as a JSON object, or a refusal naming why it could not be read."""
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
    return raw


def _refuse_unknown_keys(raw: dict[str, Any], location: Path) -> None:
    # A typo in a key name was silently discarded, so `"tabel"` looked like it had been applied.
    unknown = tuple(sorted(set(raw) - set(_REQUIRED) - set(_OPTIONAL)))
    if unknown:
        raise ConfigRefusal(
            f"the wizard config {location} has unknown keys: {', '.join(unknown)}. "
            f"Known keys are {', '.join((*_REQUIRED, *_OPTIONAL))}.",
            unknown,
        )


def _refuse_missing_required(raw: dict[str, Any], location: Path) -> None:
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


def _refuse_malformed_values(raw: dict[str, Any]) -> None:
    """Relative roots and non-string optional values, each refused by the key that holds it."""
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


def _refuse_unusable_project_root(raw: dict[str, Any]) -> None:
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
        from recall.setup_files import _removed_entailment_problem

        problem = _removed_entailment_problem(candidate / ".env")
        if problem is not None:
            raise ConfigRefusal(problem, ("project_root",))


def _refuse_conflicting_database(raw: dict[str, Any]) -> None:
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
