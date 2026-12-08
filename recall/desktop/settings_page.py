"""Build the Settings page and handle its runtime controls."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from recall.desktop.install_ui import _dimension_for
from recall.desktop.models import EMBEDDING_PROFILE_ENV_KEYS, RuntimeMode, RuntimeProfile
from recall.desktop.profiles import save_profile
from recall.desktop.runtime import DockerRuntime, RuntimeErrorBase, RuntimeManager
from recall.wizard.database import probe_database
from recall.wizard.questions import DEFAULT_EMBEDDER


#: Where a release's installer is, named because no control in this app installs one.
_RELEASES_PAGE = "github.com/GiulioDER/RE-call/releases"


class SettingsPageMixin:
    if TYPE_CHECKING:
        profile: RuntimeProfile
        runtime: RuntimeManager
        _profile_path: Path | None
        reconnect_button: QPushButton
        status: QLabel

        def _add_page_watermark(self, page: QWidget) -> None: ...
        def _current_version(self) -> str: ...
        def _run(self, fn: Any, done: Any, failed: Any | None = None) -> None: ...
        def _safe(self, message: str) -> str: ...
        def _set_runtime_state(self, connected: bool) -> None: ...
        def _runtime_failed(self, message: str) -> None: ...
        def _check_update_safely(self) -> Any: ...
        def _update_checked(self, release: Any) -> None: ...

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        title = QLabel("SETTINGS")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        updates = QGroupBox("RE-call updates")
        updates.setObjectName("watermarkGroup")
        update_layout = QHBoxLayout(updates)
        update_main = QVBoxLayout()
        self.update_result_label = QLabel("No release check has been run from this page.")
        self.update_result_label.setObjectName("mutedLabel")
        self.update_result_label.setWordWrap(True)
        update_actions = QHBoxLayout()
        self.check_update_button = QPushButton("Check for updates")
        self.check_update_button.clicked.connect(self._check_update_from_settings)
        # ⚠️ **Not "Apply update", because it applies no release.** It restarts the stack on the
        # images already on disk; it never applied a release, though the page said "Applying
        # RE-call <version>". Only the managed stack has anything to restart, so only it shows this.
        self.restart_stack_button = QPushButton("Restart stack (pinned images)")
        self.restart_stack_button.setVisible(isinstance(self.runtime, DockerRuntime))
        self.restart_stack_button.clicked.connect(self._restart_stack_from_settings)
        update_actions.addWidget(self.check_update_button)
        update_actions.addWidget(self.restart_stack_button)
        update_actions.addStretch()
        update_main.addLayout(update_actions)
        update_layout.addLayout(update_main, 2)
        update_info = QVBoxLayout()
        self.version_label = QLabel(f"Client version: {self._current_version()}")
        update_info.addWidget(self.version_label)
        self.update_result_label.setMaximumWidth(250)
        update_info.addWidget(self.update_result_label)
        update_info.addStretch()
        update_layout.addLayout(update_info, 1)
        layout.addWidget(updates)

        layout.addWidget(self._build_database_group())

        info = QGroupBox("Runtime information")
        info.setObjectName("watermarkGroup")
        info_layout = QHBoxLayout(info)
        info_form = QFormLayout()
        info_form.addRow("Endpoint / compose", QLabel(self.profile.endpoint or self.profile.compose_file or "Not configured"))
        info_layout.addLayout(info_form, 2)
        runtime_info = QVBoxLayout()
        runtime_caption = QLabel("Runtime")
        runtime_caption.setObjectName("mutedLabel")
        runtime_info.addWidget(runtime_caption)
        runtime_value = QLabel(self.profile.mode.value)
        runtime_value.setObjectName("successLabel")
        runtime_info.addWidget(runtime_value)
        runtime_info.addStretch()
        info_layout.addLayout(runtime_info, 1)
        layout.addWidget(info)
        layout.addStretch()
        self._add_page_watermark(page)
        return page

    #: Display text for each runtime, in the order the settings page offers them. The stored
    #: value is the enum; this is only what a person reads.
    _MODE_LABELS = {
        RuntimeMode.DOCKER: "Managed Docker stack (RE-call installs and runs PostgreSQL)",
        RuntimeMode.LOCAL_DATABASE: "A PostgreSQL I already run (no Docker)",
        RuntimeMode.VPS_MCP: "A remote RE-call server (MCP endpoint)",
    }


    def _build_database_group(self) -> QWidget:
        """Where the install options that already existed become selectable.

        The engine has always accepted a database somebody else runs — `HeadlessConfig` takes
        `dsn` as the alternative to `data_root`, and with it set no compose file is written at
        all. Nothing in this window could say so, so Docker was the only reachable choice.
        """
        box = QGroupBox("Database")
        box.setObjectName("watermarkGroup")
        outer = QVBoxLayout(box)
        form = QFormLayout()

        self.mode_combo = QComboBox()
        for mode, label in self._MODE_LABELS.items():
            if self._can_configure(mode):
                self.mode_combo.addItem(label, mode)
        current = self.mode_combo.findData(self.profile.mode)
        if current >= 0:
            self.mode_combo.setCurrentIndex(current)
        self.mode_combo.currentIndexChanged.connect(self._database_mode_changed)
        form.addRow("Runtime", self.mode_combo)

        self.dsn_edit = QLineEdit(self.profile.dsn or "")
        self.dsn_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.dsn_edit.setPlaceholderText("postgresql://user:password@127.0.0.1:5432/recall")
        form.addRow("Connection", self.dsn_edit)

        # Prefilled with what the server would use today, so a profile from before this field
        # existed shows its real embedder rather than an empty box.
        self.embedder_edit = QLineEdit(
            self.profile.embedder or os.environ.get("RECALL_EMBEDDER") or DEFAULT_EMBEDDER
        )
        self.embedder_edit.setPlaceholderText("the embedder this database was built with")
        form.addRow("Embedder", self.embedder_edit)
        outer.addLayout(form)

        actions = QHBoxLayout()
        self.test_database_button = QPushButton("Test connection")
        self.test_database_button.clicked.connect(self._test_database)
        self.save_database_button = QPushButton("Save")
        self.save_database_button.clicked.connect(self._save_database)
        actions.addWidget(self.test_database_button)
        actions.addWidget(self.save_database_button)
        actions.addStretch()
        outer.addLayout(actions)

        # Names exactly what `_probe` checks. It promised permission to create tables too, which
        # is never checked: this page points the app at an install, it does not migrate one.
        self.database_status = QLabel(
            "Not tested. `Test connection` checks the server, the pgvector extension, and "
            "whether an existing index matches the embedder above."
        )
        self.database_status.setObjectName("mutedLabel")
        self.database_status.setWordWrap(True)
        outer.addWidget(self.database_status)

        self._database_mode_changed()
        return box

    def _can_configure(self, mode: RuntimeMode) -> bool:
        """Whether Save could write a profile in `mode` from what this page holds.

        A Docker profile needs a compose file and a remote one an endpoint, and this page has a
        field for neither, so offering them without one ended in "Could not save: a VPS MCP
        profile needs an endpoint". They are offered when the profile already carries the value,
        which Save keeps; the installer writes the compose file, and an endpoint is set in
        `runtime.json`.
        """
        if mode is RuntimeMode.DOCKER:
            return bool(self.profile.compose_file)
        if mode is RuntimeMode.VPS_MCP:
            return bool(self.profile.endpoint)
        return True

    def _selected_mode(self) -> RuntimeMode:
        """The chosen runtime, as the ENUM rather than whatever Qt handed back.

        ⛔ **Qt stores a `StrEnum` as a plain `str`.** Measured: `addItem(label,
        RuntimeMode.DOCKER)` then `itemData(0)` returns `'docker'`, type `str`. So
        `currentData() is RuntimeMode.DOCKER` is permanently False while
        `currentData() == RuntimeMode.DOCKER` is True, and identity is the comparison this file
        uses everywhere else for enums.

        Three call sites read that as "not the local-database mode", so the connection field
        never enabled, the test button never enabled, and Save took the branch that stores no
        DSN. Every one of them looked right. Converting once here means the rest of the class
        can keep comparing with `is`, which is what the reader expects.
        """
        return RuntimeMode(self.mode_combo.currentData())

    def _database_mode_changed(self) -> None:
        """Only one runtime takes a connection string, so only that one offers the field."""
        mode = self._selected_mode()
        needs_dsn = mode is RuntimeMode.LOCAL_DATABASE
        self.dsn_edit.setEnabled(needs_dsn)
        self.embedder_edit.setEnabled(needs_dsn)
        self.test_database_button.setEnabled(needs_dsn)
        if not needs_dsn:
            self.database_status.setText(
                f"{self._MODE_LABELS[mode]} does not use a connection string."
            )

    def _database_settings(self) -> tuple[RuntimeMode, str, str] | None:
        """The chosen mode, DSN and embedder, or None after reporting why not."""
        mode = self._selected_mode()
        dsn = self.dsn_edit.text().strip()
        embedder = self.embedder_edit.text().strip()
        if mode is RuntimeMode.LOCAL_DATABASE and not dsn:
            self.database_status.setText("Enter a connection string first.")
            return None
        if mode is RuntimeMode.LOCAL_DATABASE and not embedder:
            self.database_status.setText("Name the embedder this database was built with first.")
            return None
        return mode, dsn, embedder

    def _probe(self, dsn: str, embedder: str) -> Any:
        """The checks the status label names, including the embedder one.

        The dimension was never passed, so "whether an existing index matches this embedder" was
        promised and skipped. Resolving the embedder can load a model, which is why this runs on
        the pool and never on the GUI thread.
        """
        settings = self.profile.server_env_by_tenant
        if dsn == self.profile.dsn and settings:
            # The wizard built all its corpora with the same embedding profile.
            env = next(iter(settings.values())) if embedder == self.profile.embedder else {"RECALL_EMBED_PROFILE": ""}
            dimension = _dimension_for(embedder, env={**os.environ, **env})
        else:
            dimension = _dimension_for(embedder)
        if dimension is None:
            raise RuntimeErrorBase(
                f"the embedder {embedder!r} could not be resolved, so the index cannot be compared "
                f"with it"
            )
        return probe_database(dsn, expected_dimension=dimension, require_create=False)

    def _test_database(self) -> None:
        settings = self._database_settings()
        if settings is None:
            return
        _mode, dsn, embedder = settings
        self.test_database_button.setEnabled(False)
        self.database_status.setText("Testing...")
        # ⚠️ On the pool, never inline. `probe_database` opens a network connection, and a
        # database that is merely unreachable takes its whole timeout to say so — on the GUI
        # thread that is the window freezing with no way to tell it apart from a crash.
        self._run(
            lambda: self._probe(dsn, embedder),
            self._database_tested,
            self._database_test_failed,
        )

    def _database_tested(self, report: Any) -> None:
        self.test_database_button.setEnabled(True)
        self.database_status.setText(report.render())

    def _database_test_failed(self, message: str) -> None:
        self.test_database_button.setEnabled(True)
        self.database_status.setText(f"Could not test the connection: {self._safe(message)}")

    def _save_database(self) -> None:
        settings = self._database_settings()
        if settings is None:
            return
        mode, dsn, embedder = settings
        self.save_database_button.setEnabled(False)
        if mode is not RuntimeMode.LOCAL_DATABASE:
            self._persist_profile(mode, None, None)
            return
        self.database_status.setText("Checking the database before saving...")
        # Tested before it is written, deliberately. A profile that names a database nothing can
        # serve from is the silent-nothing failure with an extra step: the app restarts, the
        # runtime fails, and the setting that caused it looks like the one the user chose.
        self._run(
            lambda: self._probe(dsn, embedder),
            lambda report: self._save_checked(report, mode, dsn, embedder),
            self._database_save_failed,
        )

    def _save_checked(self, report: Any, mode: RuntimeMode, dsn: str, embedder: str) -> None:
        if not report.usable:
            self.save_database_button.setEnabled(True)
            self.database_status.setText(
                "Not saved, because this database cannot serve RE-call yet.\n" + report.render()
            )
            return
        self._persist_profile(mode, dsn, embedder)

    def _persist_profile(self, mode: RuntimeMode, dsn: str | None, embedder: str | None) -> None:
        server_env = self.profile.server_env_by_tenant
        if mode is not RuntimeMode.LOCAL_DATABASE or dsn != self.profile.dsn:
            server_env = {}
        elif embedder != self.profile.embedder:
            server_env = {
                tenant: {
                    "RECALL_EMBED_PROFILE": "",
                    **{key: value for key, value in env.items() if key not in EMBEDDING_PROFILE_ENV_KEYS},
                }
                for tenant, env in server_env.items()
            }
        try:
            updated = replace(
                self.profile, mode=mode, dsn=dsn, embedder=embedder, server_env_by_tenant=server_env,
            )
            save_profile(updated, self._profile_path)
        except (OSError, ValueError) as exc:
            self.save_database_button.setEnabled(True)
            self.database_status.setText(f"Could not save: {self._safe(str(exc))}")
            return
        self.profile = updated
        self.save_database_button.setEnabled(True)
        # ⚠️ Says RESTART, because this window built its runtime at startup and does not rebuild
        # it. Reporting "saved" alone would leave the user watching the old runtime and
        # concluding the setting did nothing.
        self.database_status.setText(
            f"Saved. {self._MODE_LABELS[mode]}.\nRestart RE-call for it to take effect."
        )

    def _database_save_failed(self, message: str) -> None:
        self.save_database_button.setEnabled(True)
        self.database_status.setText(f"Could not save: {self._safe(message)}")

    def _check_update_from_settings(self) -> None:
        self.check_update_button.setEnabled(False)
        self.update_result_label.setText("Checking signed release metadata…")
        self._run(self._check_update_safely, self._settings_update_done, self._settings_update_failed)

    def _settings_update_done(self, release: Any) -> None:
        self.check_update_button.setEnabled(True)
        self._update_checked(release)
        if release is None:
            self.update_result_label.setText("No update information is available.")
            return
        self.update_result_label.setText(
            f"Latest release: {release.version} ({release.asset_name or 'installer asset'}). "
            f"This app does not install releases: run the installer from {_RELEASES_PAGE}."
        )

    def _settings_update_failed(self, message: str) -> None:
        self.check_update_button.setEnabled(True)
        self.update_result_label.setText(f"Update check failed: {message}")

    def _restart_stack_from_settings(self) -> None:
        runtime = self.runtime
        if not isinstance(runtime, DockerRuntime):
            return
        self.restart_stack_button.setEnabled(False)
        self.update_result_label.setText(
            "Restarting the stack on the images already on disk…"
        )
        self._run(runtime.restart_with_pinned_images, self._stack_restarted, self._stack_restart_failed)

    def _stack_restarted(self, result: Any) -> None:
        self._set_runtime_state(True)
        self.reconnect_button.setVisible(False)
        self.restart_stack_button.setEnabled(True)
        self.update_result_label.setText(
            "Stack restarted on the images its compose file pins, and its health checked. "
            "This installs no new RE-call release."
        )
        self.status.setText("RE-call stack restarted.")

    def _stack_restart_failed(self, message: str) -> None:
        self._runtime_failed(message)
        self.restart_stack_button.setEnabled(True)
        self.update_result_label.setText(f"The restart or readiness check failed: {message}")
