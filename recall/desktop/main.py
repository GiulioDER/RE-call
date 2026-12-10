"""CLI entry point for the RE-call Windows desktop application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from recall._env import refuse_current_directory_executables
from recall.desktop.models import RuntimeMode, RuntimeProfile
from recall.desktop.profiles import load_profile
from recall.desktop.ui import run_app


def install_main(argv: list[str] | None = None) -> int:
    """Open the graphical installer.

    The window is built in `recall/desktop/install_ui.py` and launched through `ui.run_window`, the
    same launcher the main desktop window uses. That matters for one specific reason: it is the code
    that decides whether to reuse an existing `QApplication`, so the installer can be opened from
    inside the running desktop app instead of crashing with "A QApplication instance already
    exists".
    """
    refuse_current_directory_executables()
    parser = argparse.ArgumentParser(prog="recall-install")
    parser.add_argument(
        "--data-root",
        default=None,
        help="the folder suggested for recall's data (default: ~/.recall)",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="build the window off-screen, exercise the engine's imports and exit. Proves a "
        "packaged build is complete without a person having to click anything.",
    )
    args = parser.parse_args(argv)

    if args.selftest:
        return _selftest()

    from pathlib import Path

    from recall.desktop.install_ui import InstallerWindow
    from recall.desktop.ui import run_window

    if InstallerWindow is None:
        raise SystemExit(
            "the graphical installer needs PySide6. Install it with "
            '`pip install "recall-rag[desktop]"`, or run `recall wizard` to be asked the same '
            "questions in the terminal."
        )
    # ⛔ **A lambda, not `InstallerWindow(...)` directly, and the difference is the whole bug.**
    # Python evaluates an argument before the call, so passing the window built it before
    # `run_window` had created the QApplication. Qt aborts the process for that, which is what the
    # published 0.9.7 installer did on first launch: one line of stderr and no window. The launcher
    # now takes a factory so the ordering cannot be decided here. See `ui.application_and_window`.
    default_root = Path(args.data_root) if args.data_root else None
    return run_window(lambda: InstallerWindow(default_root=default_root))



def _model_cache_root() -> Path | None:
    """Find a cache containing the default model, including incomplete target downloads.

    An unrelated model says nothing about whether this one was provisioned. A target directory
    counts even when broken: its load failure must remain visible rather than becoming a skip.

    Only the directory an unpinned `FastEmbedEmbedder` loads from is probed. A model in the
    temp directory or a Hugging Face cache is one the installer would not use, so a self-test
    loading it could pass offline where the installer fails, or fail on a cache nothing reads.
    """
    from recall.embedding_providers.local import default_fastembed_cache_dir

    path = default_fastembed_cache_dir()
    target = "models--qdrant--bge-small-en-v1.5-onnx-q"
    if path is not None and path.is_dir():
        if any(child.name.lower() == target and child.is_dir() for child in path.iterdir()):
            return path
    return None


def _model_cache_exists() -> bool:
    """Whether the default self-test model has a local cache entry."""
    return _model_cache_root() is not None


async def _selftest_mcp(root: Path) -> None:
    """Run the frozen command written to a scratch client config over real MCP stdio."""
    import asyncio
    import json

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from recall.desktop.runtime import _tool_result
    from recall.lite.setup import lite_dsn
    from recall.wizard.wiring import ServerBlock, register_local_scope

    name = "installer-selftest"
    database = root / "memory.db"
    client_config = root / ".claude.json"
    client_config.write_text("{}", encoding="utf-8")
    block = ServerBlock(name, name, {
        "RECALL_DSN": lite_dsn(database),
        "RECALL_EMBEDDER": "hashing",
        "RECALL_ENV": "development",
        "RECALL_EMBED_CACHE": "off",
    }, "disposable installer self-test store")
    registration = register_local_scope((block,), project_root=root, config_path=client_config)
    if registration.registered != (name,):
        raise RuntimeError(f"MCP registration failed: {registration.skipped_reason}")
    document = json.loads(client_config.read_text(encoding="utf-8"))
    entry = document["projects"][registration.project_keys[0]]["mcpServers"][name]
    params = StdioServerParameters(**entry)
    async with asyncio.timeout(60):
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            result = await session.call_tool("recall_stats", {})
    stats = _tool_result(result)
    if not database.is_file() or not isinstance(stats, dict) or stats.get("chunks") != 0:
        raise RuntimeError("MCP recall_stats did not read the scratch store")


def _selftest() -> int:
    """Prove a packaged build can actually do the thing it exists to do, without a person.

    ⛔ **A frozen bundle's characteristic failure is `ModuleNotFoundError` at the moment of use.**
    PyInstaller finds imports by static analysis, and this codebase imports lazily nearly
    everywhere — `from recall.wizard.headless import run_headless` inside a function, and so on down
    the whole engine. So a bundle missing half of recall starts fine, draws its window, and dies the
    instant somebody presses Install. `--help` proves nothing about that: it exits at argparse,
    before any of it is reached.

    This reaches everything the first click reaches: the window, the question plan, the config
    builder, and the engine's own entry points. It stops short of `app.exec()`, so it can run
    unattended in CI, and short of provisioning anything, so it changes nothing.
    """
    import os
    import tempfile
    from pathlib import Path

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    failures: list[str] = []

    try:
        from recall.desktop.install_ui import InstallerWindow
        from recall.desktop.ui import run_window  # noqa: F401 - the launcher must be importable
        from recall.wizard.questions import build_config, question_plan
        # The engine, reached only from inside a callback in normal use, which is exactly why a
        # bundle can be missing it and look healthy.
        from recall.wizard.headless import load_config, run_headless  # noqa: F401
        from recall.wizard.pipeline import run_corpus  # noqa: F401 - imported to prove the bundle carries it
        from recall.wizard.uninstall import plan_uninstall  # noqa: F401 - imported to prove the bundle carries it

        # ⛔ **The native payload, which is the half that was never checked.** PyInstaller's
        # characteristic failure is a missing binary extension, and every binary in this bundle
        # lives behind these three imports: fastembed pulls onnxruntime's DLLs and tokenizers'
        # compiled core. The pure-Python imports above cannot fail in a way these would not.
        #
        # This is the branch the first Install click reaches — `resolve_embedder(...)` in
        # `install_ui._test_dsn` and again in `run_headless` — and the spec's own excludes comment
        # says why it matters: "an installer that cannot embed cannot install". Until this line
        # existed, a bundle missing all three passed the selftest and died on that click.
        import fastembed  # noqa: F401
        import onnxruntime  # noqa: F401 - imported to prove the bundle carries it
        import tokenizers  # noqa: F401 - imported to prove the bundle carries it
    except Exception as exc:  # noqa: BLE001 - the whole point is to name what is missing  # BROAD-CATCH: fail-open
        print(f"selftest: import failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    try:
        # ⛔ **Built through the SHIPPED launcher, not by a sequence written here.**
        # This block used to construct a `QApplication` and then a window itself, in that order.
        # The order is right, and it is not the order `install_main` used, so this check passed
        # against the 0.9.7 bundle that aborted the instant somebody double-clicked it: it
        # rehearsed a launch nothing shipped. `application_and_window` is the code the entry point
        # runs, minus the event loop, so a wrong ordering fails here instead of on a user's desktop.
        from recall.desktop.ui import application_and_window

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _app, window = application_and_window(lambda: InstallerWindow(default_root=root))
            try:
                plan = question_plan(default_root=root)
                if set(window._fields) != {question.key for question in plan}:
                    failures.append("the form does not render the question plan")
                document = build_config(window._answers())
                for key in ("docs_root", "code_root", "memory_root", "corpus_version"):
                    if key not in document:
                        failures.append(f"the config it builds is missing {key}")
            finally:
                window.close()
    except Exception as exc:  # noqa: BLE001  # BROAD-CATCH: fail-open
        print(f"selftest: building the window failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if getattr(sys, "frozen", False):
        _selftest_frozen(failures)

    _selftest_embedder(failures)

    if failures:
        for failure in failures:
            print(f"selftest: {failure}", file=sys.stderr)
        return 1
    print("selftest: ok")
    return 0


def _selftest_frozen(failures: list[str]) -> None:
    """In a frozen bundle, check the Docker recipe pins and start MCP over real stdio."""
    import asyncio
    import tempfile

    from recall.wizard.stack import _FASTEMBED_RUNTIME_PACKAGES, dockerfile_text

    recipe = dockerfile_text()
    if any(f'"{name}==' not in recipe for name in _FASTEMBED_RUNTIME_PACKAGES):
        failures.append("the wizard Docker recipe is missing the bundled FastEmbed runtime versions")

    # A source install can omit the MCP extra. The frozen bundle ships it.
    try:
        with tempfile.TemporaryDirectory(prefix="recall installer ") as raw:
            asyncio.run(_selftest_mcp(Path(raw)))
    except Exception as exc:  # noqa: BLE001  # BROAD-CATCH: error-translation
        from recall.desktop.runtime import _legible

        failures.append(f"frozen MCP stdio failed: {_legible(exc)}")
    else:
        print("selftest: frozen MCP stdio started from the client configuration; recall_stats passed")


def _selftest_embedder(failures: list[str]) -> None:
    """Load the default model from its local cache only, or say why it was not loaded."""
    # Load and probe the same native backend as the installer, but explicitly prohibit downloads.
    # The string resolver cannot express local_files_only. Only an absent TARGET cache skips;
    # an incomplete target or broken native runtime must fail, even on an offline machine.
    if _model_cache_exists():
        try:
            from fastembed import TextEmbedding

            cache_root = _model_cache_root()
            if cache_root is None:
                raise RuntimeError("the default model cache is no longer available")
            model = TextEmbedding(
                model_name="BAAI/bge-small-en-v1.5",
                cache_dir=str(cache_root),
                local_files_only=True,
            )
            dim = len(next(iter(model.embed(["probe"]))))
            if dim <= 0:
                failures.append(f"the fastembed embedder resolved to a non-positive dimension {dim}")
        except Exception as exc:  # noqa: BLE001 - naming the failure is the point  # BROAD-CATCH: error-translation
            failures.append(f"the fastembed embedder would not resolve: {type(exc).__name__}: {exc}")
    else:
        print(
            "selftest: no local model cache for BAAI/bge-small-en-v1.5, so the embedder was NOT "
            "resolved; the fastembed, "
            "onnxruntime and tokenizers imports above are what covered the engine here",
            file=sys.stderr,
        )


def _qt_confirm(title: str, text: str, detail: str) -> bool:
    """Ask in a dialog, defaulting to No. The plan goes in verbatim, never summarised."""
    from PySide6.QtWidgets import QApplication, QMessageBox

    QApplication.instance() or QApplication([])
    box = QMessageBox()
    box.setWindowTitle(title)
    box.setText(text)
    box.setDetailedText(detail)
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
    box.setDefaultButton(QMessageBox.StandardButton.No)
    return bool(getattr(box, "exec")() == QMessageBox.StandardButton.Yes)


def _qt_notify(title: str, text: str) -> None:
    """Report an outcome, falling back to stderr when there is no desktop extra to report in."""
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        QApplication.instance() or QApplication([])
        QMessageBox.information(None, title, text)
    except Exception:  # noqa: BLE001 - a missing desktop extra must not hide the reason  # BROAD-CATCH: fail-open
        print(f"{title}: {text}", file=sys.stderr)


def _qt_choose_folder(title: str, start: str) -> str:
    """Ask for a directory. Returns "" when the person cancels, which is a decision.

    Separate from `_qt_confirm` because it runs BEFORE there is anything to confirm: the plan
    cannot be rendered until a folder is chosen, and offering a confirmation first would be
    confirming a removal nobody has described yet.
    """
    from PySide6.QtWidgets import QApplication, QFileDialog

    QApplication.instance() or QApplication([])
    return str(QFileDialog.getExistingDirectory(None, title, start) or "")


def uninstall_main(
    argv: list[str] | None = None,
    *,
    confirm: Any = None,
    notify: Any = None,
    choose: Any = None,
    runner: Any = None,
) -> int:
    """Show what an uninstall would remove, and do it only after somebody agrees.

    ⚠️ **The plan is rendered into the dialog, not summarised.** This removes containers and
    rewrites the MCP client's configuration; a confirmation that says "are you sure?" without
    saying what it is sure about is a confirmation of nothing. `UninstallPlan.render` produces the
    exact text the terminal prints, so the two surfaces cannot come to disagree about what is going
    and what is staying — including that the folders being indexed are kept, which on a default
    install is the fact the person most needs to see.

    `confirm` and `notify` are injected for the same reason `InstallerWindow` takes its
    collaborators: the decision logic here is what needs testing, and it should not require a
    dialog to exercise. The Qt implementations are the defaults.
    """
    refuse_current_directory_executables()
    parser = argparse.ArgumentParser(prog="recall-uninstall")
    parser.add_argument(
        "--data-root",
        default=None,
        help="the data folder chosen during installation, recorded in its wizard.json. Omit it and "
        "you are asked to pick the folder.",
    )
    parser.add_argument(
        "--purge-data",
        action="store_true",
        help="also remove the database volume holding the built indexes",
    )
    args = parser.parse_args(argv)

    from pathlib import Path

    from recall.wizard.uninstall import UninstallRefusal, execute, plan_uninstall

    ask = confirm or _qt_confirm
    tell = notify or _qt_notify
    pick = choose or _qt_choose_folder

    # ⛔ **`--data-root` cannot be required, and requiring it made this unreachable.** A Start Menu
    # shortcut or a double-clicked exe passes no arguments, so the argparse error went to a stderr
    # nobody sees and the process exited 2 — an uninstaller that appears to do nothing at all. The
    # audience that needed a window to install is the same audience here.
    chosen = args.data_root or pick("Which recall install should be removed?", str(Path.home() / ".recall"))
    if not chosen:
        # Cancelling the picker is a decision, not a failure.
        return 0

    try:
        plan = plan_uninstall(
            data_root=Path(chosen).expanduser(),
            purge_data=args.purge_data,
            # ⚠️ A seam, not a feature: `plan_uninstall` and `execute` already take one, and
            # without it these tests run real `docker` against the developer's machine, where the
            # result depends on whether a daemon is up. Two of them passed only because a failing
            # teardown was being silently discarded, so the false green was load-bearing.
            **({"runner": runner} if runner is not None else {}),
        )
    except UninstallRefusal as exc:
        # ⚠️ Shown, not raised. Pointing this at the wrong folder is the ordinary mistake, and a
        # frozen binary has nowhere to print a traceback that anybody will ever read.
        tell("Cannot uninstall", str(exc))
        return 1

    if not ask("Uninstall recall", "Remove this recall install?", plan.render()):
        return 0
    try:
        report = execute(
            plan, purge_data=args.purge_data, **({"runner": runner} if runner is not None else {})
        )
    except (UninstallRefusal, OSError) as exc:
        tell("Cannot uninstall", str(exc))
        return 1
    tell("Uninstall finished", report.render())
    return int(bool(report.failed))


def main(argv: list[str] | None = None) -> int:
    refuse_current_directory_executables()
    parser = argparse.ArgumentParser(prog="recall-desktop")
    parser.add_argument("--profile", help="path to a runtime profile JSON")
    args = parser.parse_args(argv)
    profile = load_profile()
    profile_path = None
    if args.profile:
        from pathlib import Path

        from recall.desktop.profiles import load_profile as load_from_path

        profile_path = Path(args.profile)
        profile = load_from_path(profile_path)
    if profile is None:
        profile = RuntimeProfile(mode=RuntimeMode.DOCKER, compose_file="docker-compose.desktop.yml")
    # The path goes with the profile, so Settings saves to the file the next launch reads.
    return run_app(profile, profile_path)


if __name__ == "__main__":
    raise SystemExit(main())
