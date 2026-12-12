"""CLI registration and handlers for the repeatable install wizard."""

from __future__ import annotations

import argparse
import itertools
import os
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

from recall.store import DEFAULT_TABLE, DEFAULT_TENANT, require_secure_dsn

def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _register_wizard(sub)


def _register_wizard(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # The headless installer path. Separate from `setup`, which is the interactive configuration
    # interview: this one takes a corpus from a directory to a calibrated, promoted generation and
    # is what CI drives against a throwaway container.
    p_wizard = sub.add_parser(
        "wizard",
        help="install recall: ask what is needed and build it, or run a saved JSON config",
        # ⚠️ `help=` shows in `recall --help`; `description=` is what `recall wizard --help` shows,
        # and without one this subcommand printed a bare usage line and its flags. So the command
        # most likely to be reached by somebody unsure whether they wanted `setup` instead was the
        # one that explained itself least. It says how it DIFFERS from `setup` rather than what it
        # does, because a reader at this prompt has already seen both names and is choosing.
        description=(
            "Install recall as a repeatable pipeline: provision the database stack, build and "
            "calibrate every corpus, publish its calibration, promote a generation, and register "
            "the MCP servers. Answers become a JSON config that can be replayed or driven "
            "headlessly by CI. `recall setup` configures the installation; it does not "
            "calibrate, and it does not build or promote a generation."
        ),
    )
    p_wizard.set_defaults(_opens_db=True, func=_cmd_wizard)
    p_wizard.add_argument(
        "--headless",
        action="store_true",
        help="do not ask anything; run --config unattended. Required whenever --config is given, "
        "because that path builds, calibrates and promotes without prompting.",
    )
    p_wizard.add_argument(
        "--config",
        required=False,
        help="JSON config to run. Omit it to be asked the questions instead, in which case the "
        "answers are WRITTEN to a config file and that file is what runs, so the install is "
        "repeatable. Required keys: embedder, corpus_version, docs_root, code_root, "
        "memory_root (roots must be absolute), and exactly one of data_root (a Docker stack the "
        "wizard creates) or dsn (an existing database). Optional: project; project_root, the "
        "project whose MCP client config gets the servers (without it none is registered); and, "
        "with dsn only, migration_dsn (defaults to dsn), serving_role, which is required when dsn "
        "and migration_dsn authenticate as different roles, because no migration emits a GRANT, "
        "and fact_write_dsn.",
    )
    p_wizard.add_argument(
        "--state",
        default=None,
        help="resumable state file (default: the config path with a .state.json suffix). A corpus a "
        "previous run PROMOTED under the same configuration is reused rather than rebuilt, and the "
        "file is written after every corpus. A degraded corpus is always retried. File changes "
        "under a corpus root are not detected: pass --fresh after editing a corpus.",
    )
    p_wizard.add_argument(
        "--fresh",
        action="store_true",
        help="ignore any recorded state and rebuild every corpus. Needed after editing a corpus, "
        "because the recorded state covers the configuration and not the files.",
    )
    p_wizard.add_argument(
        "--no-state",
        action="store_true",
        help="do not read or write a state file at all.",
    )
    p_wizard.add_argument(
        "--gui",
        action="store_true",
        help="ask the questions in a window instead of the terminal. Same questions, same config "
        "file, same engine; needs the desktop extra. `recall-install` opens it directly.",
    )


def _cmd_wizard(args: argparse.Namespace) -> None:
    from recall.wizard import headless

    _refuse_wizard_global_flags(args)

    # ⚠️ The interactive path WRITES a config and then runs that file, rather than running the
    # answers directly. One engine, and the user keeps an artefact they can re-run, hand to
    # somebody else, or put in CI. An interactive flow that installed from memory would be a
    # second installer that drifts from the first.
    if args.gui:
        # ⚠️ Returns rather than falling through. The graphical installer asks the questions,
        # writes the config AND runs it, so continuing into the terminal flow below would ask
        # every question a second time and install twice.
        _run_wizard_gui(args)
        return

    if args.config is None:
        _ask_and_save_wizard_config(args)

    _refuse_wizard_run_flags(args)
    _run_wizard_config(args, headless)


def _refuse_wizard_global_flags(args: argparse.Namespace) -> None:
    # Global flags whose value would only seem to apply: every path below builds with the config's
    # embedder and DSNs and never reads these, so they are refused before any question is asked.
    # Typed flags only, since each one defaults from the environment.
    for flag, given in (
        ("--embedder", getattr(args, "embedder_given", False)),
        ("--serving-dsn", getattr(args, "dsn_given", False)),
        ("--migration-dsn", getattr(args, "migration_dsn_given", False)),
    ):
        if given:
            raise SystemExit(
                f"`recall wizard` does not accept {flag}: the embedder and the DSNs come from the "
                f"config file, so {flag} would be ignored rather than applied. Set it in the config "
                "instead."
            )


def _run_wizard_gui(args: argparse.Namespace) -> None:
    if args.config is not None:
        raise SystemExit(
            "`--gui` asks the questions itself, so there is nothing for `--config` to do. "
            "Run `recall wizard --headless --config <file>` to replay a saved config, or "
            "`recall wizard --gui` to be asked."
        )
    from recall.desktop.main import install_main

    # ⚠️ Neither `return install_main(...)` nor an unconditional `raise SystemExit(...)`.
    # `main()` is typed to return None, so returning the status is a type error; raising it
    # unconditionally makes a SUCCESSFUL run exit through an exception, which no other
    # branch of this function does and which broke the test asserting the terminal flow does
    # not also run. A non-zero status still has to reach the shell.
    install_status = install_main([])
    if install_status:
        raise SystemExit(install_status)


def _ask_and_save_wizard_config(args: argparse.Namespace) -> None:
    """Ask the questions, save the answers as a config file, and point `args` at it to run."""
    from recall.wizard.interactive import (
        InteractiveRefusal,
        ask_config,
        stdin_prompter,
        write_config,
    )

    if args.headless:
        raise SystemExit(
            "`--headless` needs `--config <file>`: there is nothing to run unattended "
            "without one. Omit --headless to be asked the questions."
        )
    default_root = Path.home() / ".recall"
    try:
        prompter = stdin_prompter()
        document = ask_config(prompter, default_root=default_root)
        # Beside the stack when there is one: `recall uninstall --data-root` reads
        # `<data_root>/wizard.json` and nowhere else, as the desktop installer writes it, so a
        # config saved under ~/.recall for another data folder could never be found again, and
        # a second install would overwrite the first one's.
        save_root = Path(str(document.get("data_root") or default_root)).expanduser()
        target = Path(
            prompter.ask(
                "\nWhere should this configuration be saved?",
                default=str(save_root / "wizard.json"),
            )
        ).expanduser()
        try:
            if target.is_file():
                _keep_previous_wizard_config(target)
            config_written = write_config(document, target)
        except OSError as exc:
            # After the whole interview: a folder or an unwritable path typed at the save
            # prompt is the person's to fix, so it ends with the path, not a traceback.
            raise SystemExit(
                f"\ncannot save the configuration to {target}: {exc.strerror or exc}; "
                "nothing was installed. Re-run `recall wizard` and choose another path."
            ) from exc
    except InteractiveRefusal as exc:
        raise SystemExit(str(exc)) from exc
    except (KeyboardInterrupt, EOFError):
        # Ctrl-C during an interview is a person changing their mind, not a crash. Nothing
        # has been built at this point, so say so rather than printing a traceback.
        raise SystemExit("\ncancelled; nothing was installed") from None
    print(f"\nsaved {config_written}\nrunning it now; re-run with:")
    print(f"  recall wizard --headless --config {config_written}\n")
    args.config = str(config_written)
    # The person just answered every question, so running is precisely what they asked for.
    # Setting it here rather than relaxing the guard below keeps that guard meaning exactly
    # what it always meant: a config supplied on the command line still needs `--headless`.
    args.headless = True


def _keep_previous_wizard_config(target: Path) -> None:
    # The file at the default target is also `recall uninstall`'s record of an
    # earlier install, so a re-run keeps it rather than replacing it (CCA
    # STAKES-010). Exclusive creation, so an earlier backup is never overwritten,
    # and owner-only, because the file can hold a DSN password.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    previous = target.read_bytes()
    for attempt in itertools.count():
        suffix = stamp if attempt == 0 else f"{stamp}.{attempt}"
        backup = target.with_name(f"{target.name}.{suffix}")
        try:
            # O_BINARY: without it Windows would rewrite every newline.
            fd = os.open(
                backup,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                0o600,
            )
        except FileExistsError:
            continue
        with os.fdopen(fd, "wb") as handle:
            handle.write(previous)
        break
    print(f"\nkept the previous configuration as {backup}")


def _refuse_wizard_run_flags(args: argparse.Namespace) -> None:
    # ⚠️ **Preserved deliberately, and I removed it once by accident.** A `--config` the user
    # typed still requires `--headless`, because `recall wizard --config x` builds, calibrates
    # and PROMOTES, and doing that without the word "headless" anywhere is the wrong surprise
    # for an installer. Implying it from `--config` looked like a convenience and quietly
    # overturned a decision that had a test guarding it.
    if not args.headless:
        raise SystemExit(
            "`recall wizard --config <file>` runs unattended: it builds, calibrates and "
            "promotes. Say so with `--headless`, or run `recall wizard` with no arguments to "
            "be asked the questions instead."
        )
    # Accepted and silently discarded before. The tenants come from the plan and the table from
    # the migrator's default, so `recall --tenant myproject --table probe wizard ...` promoted
    # into `docs` and migrated the real `chunks` while looking like it had done neither.
    for flag, value, default in (
        ("--tenant", args.tenant, DEFAULT_TENANT),
        ("--table", args.table, DEFAULT_TABLE),
    ):
        if value != default:
            raise SystemExit(
                f"`recall wizard` does not accept {flag}: the tenants come from the corpus "
                f"plan and the table from the migrator, so {flag} {value!r} would be ignored "
                "rather than applied. Remove it."
            )


def _run_wizard_config(args: argparse.Namespace, headless: ModuleType) -> None:
    """Check the config's DSNs and the machine, run the config, and exit with its outcome.

    `headless` is `recall.wizard.headless`, imported by `_cmd_wizard` before its first check.
    """
    try:
        wizard_config = headless.load_config(args.config)
        # The DSNs this command ACTUALLY uses, which the global guard in `main` cannot see. Both,
        # because `migration_dsn` is the DDL owner and is the more privileged of the two.
        # Only the DSNs actually PRESENT. With `data_root` the wizard provisions the database
        # itself and there is no address yet to check; the one it creates is on 127.0.0.1, which
        # is the case `require_secure_dsn` exists to permit. Checking a value that is None here
        # would refuse every desktop install for having no remote credentials to object to.
        for key, value in (
            ("dsn", wizard_config.dsn),
            ("migration_dsn", wizard_config.migration_dsn),
            # The wizard creates a LOGIN role with this DSN's password and hands it to every
            # MCP server, so published credentials here are refused like the other two (CCA
            # SEC-005).
            ("fact_write_dsn", wizard_config.fact_write_dsn),
        ):
            if not value:
                continue
            try:
                require_secure_dsn(value)
            except PermissionError as exc:
                raise SystemExit(f"the wizard config's {key} is refused: {exc}") from exc
        # Before anything is written or started: a Microsoft Store Python indexes nothing and
        # still reports success, and a missing Docker or Compose plugin otherwise fails only after
        # the stack file exists. An existing database (`dsn`) needs no Docker.
        from recall.wizard.probe import install_blockers

        if found := install_blockers(needs_docker=wizard_config.data_root is not None):
            raise SystemExit(
                "recall wizard cannot install on this machine yet:\n- " + "\n- ".join(found)
            )
        # Derived from the config path rather than required, so resumability is on by default
        # without a new mandatory key. `--no-state` opts out entirely; a run that cannot write
        # beside its config should say so rather than have the driver guess.
        wizard_state = (
            None
            if args.no_state
            else Path(args.state)
            if args.state
            else Path(args.config).with_suffix(".state.json")
        )
        wizard_report = headless.run_headless(
            wizard_config,
            progress=lambda step: print(step),
            state_path=wizard_state,
            fresh=args.fresh,
        )
    except headless.PipelineRefusal as exc:
        # A refusal is an operator-actionable message, not a traceback. It is raised before
        # any corpus is built, so there is nothing to clean up either.
        raise SystemExit(str(exc)) from exc
    except ValueError as exc:
        # Anything the wizard's own modules did not spell as a refusal. `PipelineRefusal` is a
        # `ValueError`, so it is caught above; this is the backstop for a value error raised
        # deeper, which used to reach a first-run installer as a stack trace.
        #
        # `TypeError` is deliberately NOT caught. `load_config` now type-checks every key, so a
        # TypeError here is a programming error, and absorbing it into "cannot run with this
        # config" would point the operator at their file for a defect in ours. An earlier
        # version did catch it, and immediately masked a real signature mismatch in a test
        # while returning the exit code that test expected.
        raise SystemExit(f"the wizard cannot run with this config: {exc}") from exc
    print(wizard_report.render())
    # Exit 1 when a corpus was REFUSED or FAILED, and when a corpus is degraded with nothing
    # serving behind it: that tenant answers nothing, so it is not a working install. A
    # degraded corpus over an existing generation IS exit 0, because the predecessor keeps
    # answering and the limitation is named. `HeadlessReport.ok` holds that distinction; CI
    # reads the exit code and nothing else.
    raise SystemExit(0 if wizard_report.ok else 1)


