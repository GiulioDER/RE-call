"""The calibration page's behaviour: which corpora it lists, reading their calibration status,
and running or publishing a calibration for the selected row.

A mixin of `recall.desktop.main_window.MainWindow`, split out as a pure move, with the builder of
the page's widgets, `_build_calibration_page`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from recall.desktop.models import CalibrationSnapshot, RuntimeProfile
from recall.desktop.runtime import RuntimeManager
from recall.desktop.table_widgets import _FocuslessItemDelegate


class CalibrationPageMixin:
    if TYPE_CHECKING:  # what this mixin uses of the window it is mixed into
        profile: RuntimeProfile
        runtime: RuntimeManager
        calibration_table: QTableWidget
        calibration_page_status: QLabel
        _project_names: list[str]
        _calibration_targets_by_row: list[tuple[str, str, str]]
        _calibration_results: dict[str, Any]
        _calibration_running: bool
        _calibration_refreshing: bool
        _calibration_refresh_pending: bool

        def _add_table_watermark(self, table: QTableWidget, stack: QGridLayout) -> None: ...

        def _can_serve_shared(self) -> bool: ...

        def _run(self, fn: Any, done: Any, failed: Any | None = None) -> None: ...

    def _build_calibration_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        title = QLabel("CORPUS CALIBRATION")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        safety = QLabel(
            "Select one row at a time. Run calibration test creates a draft only. It does not activate a new threshold. Review the draft before publishing it."
        )
        safety.setObjectName("warningLabel")
        safety.setWordWrap(True)
        layout.addWidget(safety)
        self.calibration_table = QTableWidget(0, 6)
        self.calibration_table.setObjectName("calibrationTable")
        self.calibration_table.setHorizontalHeaderLabels(
            ["PROJECT", "CORPUS", "STATUS", "LAST CALIBRATED", "CORPUS FINGERPRINT", "ACTIONS"]
        )
        self.calibration_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.calibration_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.calibration_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.calibration_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.calibration_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.calibration_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Fixed)
        self.calibration_table.setColumnWidth(5, 190)
        self.calibration_table.verticalHeader().setVisible(False)
        self.calibration_table.verticalHeader().setDefaultSectionSize(64)
        self.calibration_table.setShowGrid(False)
        self.calibration_table.setItemDelegate(
            _FocuslessItemDelegate(self.calibration_table, hide_selection=True)
        )
        self.calibration_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.calibration_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.calibration_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.calibration_table.itemSelectionChanged.connect(self._sync_calibration_action_surfaces)
        table_frame = QWidget()
        table_stack = QGridLayout(table_frame)
        table_stack.setContentsMargins(0, 0, 0, 0)
        table_stack.setSpacing(0)
        self._add_table_watermark(self.calibration_table, table_stack)
        table_stack.addWidget(self.calibration_table, 0, 0)

        refresh_actions = QFrame()
        refresh_actions.setObjectName("queueActions")
        refresh_layout = QHBoxLayout(refresh_actions)
        refresh_layout.setContentsMargins(6, 5, 6, 5)
        refresh_layout.setSpacing(6)
        self.refresh_calibration_button = QPushButton("Refresh")
        self.refresh_calibration_button.clicked.connect(self._refresh_calibration_table)
        refresh_layout.addWidget(self.refresh_calibration_button)
        table_stack.addWidget(
            refresh_actions,
            0,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
        )

        run_actions = QFrame()
        run_actions.setObjectName("queueActions")
        run_layout = QHBoxLayout(run_actions)
        run_layout.setContentsMargins(6, 5, 6, 5)
        run_layout.setSpacing(6)
        self.run_selected_calibration_button = QPushButton("Run")
        self.run_selected_calibration_button.clicked.connect(self._run_selected_calibration)
        run_layout.addWidget(self.run_selected_calibration_button)
        table_stack.addWidget(
            run_actions,
            0,
            0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
        )
        layout.addWidget(table_frame, 1)
        self.calibration_page_status = QLabel("")
        self.calibration_page_status.setObjectName("mutedLabel")
        layout.addWidget(self.calibration_page_status)
        return page

    def _calibration_targets(self) -> list[tuple[str, str, str]]:
        """Enumerate candidate corpus rows. The status read resolves availability.

        ⚠️ **The Memory row used to read the DOCS tenant.** `("Memory", "docs")` meant two rows
        showed the same corpus under different names, so the Memory row reported a calibration
        belonging to something else — and it read as reassuring, because the docs corpus is the
        one that certifies. The memory corpus is deliberately never calibrated, so its honest
        status is "missing"; showing another corpus's certification in its place is worse than
        showing nothing.

        "All projects" appears only when the runtime can serve that scope, for the same reason
        the scope selector hides it: the wizard provisions no `user-*` tenant.
        """
        projects = [(name, name) for name in self._project_names]
        if self._can_serve_shared():
            projects.append(("All projects", self.profile.shared_profile))
        targets: list[tuple[str, str, str]] = []
        for label, project in projects:
            for corpus, suffix in (
                ("Documents", "docs"),
                ("Code", "code"),
                ("Memory", "memory"),
            ):
                targets.append((label, corpus, f"{project}-{suffix}"))
        return targets

    def _refresh_calibration_table(self) -> None:
        if self._calibration_refreshing:
            self._calibration_refresh_pending = self._calibration_targets() != self._calibration_targets_by_row
            return
        if self._calibration_running:
            self.calibration_page_status.setText("A calibration is already running. Wait for it to finish before refreshing.")
            return
        targets = self._calibration_targets()
        self._calibration_targets_by_row = targets
        self.calibration_table.setRowCount(len(targets))
        for row, (project, corpus, physical_tenant) in enumerate(targets):
            for column, value in enumerate((project, corpus, "Checking…", "", "")):
                self.calibration_table.setItem(row, column, QTableWidgetItem(value))
            self._set_calibration_actions(row, physical_tenant, None)
        if targets:
            self.calibration_table.selectRow(0)
        self._calibration_refreshing = True
        self._set_calibration_controls_enabled(False)
        self.calibration_page_status.setText("Reading calibration artifacts and corpus metadata…")
        self._run(self._fetch_calibrations, self._calibrations_loaded, self._calibration_failed)

    def _fetch_calibrations(self) -> list[tuple[int, str, Any]]:
        cache: dict[str, Any] = {}
        results: list[tuple[int, str, Any]] = []
        for row, (_project, _corpus, physical_tenant) in enumerate(self._calibration_targets_by_row):
            if physical_tenant not in cache:
                try:
                    cache[physical_tenant] = self.runtime.calibration_status(physical_tenant)
                except Exception as exc:  # noqa: BLE001  # BROAD-CATCH: error-translation
                    cache[physical_tenant] = CalibrationSnapshot(
                        tenant=physical_tenant, generation_id=None, status="unavailable", raw={"error": str(exc)},
                    )
            results.append((row, physical_tenant, cache[physical_tenant]))
        return results

    def _calibrations_loaded(self, results: list[tuple[int, str, Any]]) -> None:
        self._calibration_refreshing = False
        for row, physical_tenant, snapshot in results:
            self._calibration_results[physical_tenant] = snapshot
            self._populate_calibration_row(row, physical_tenant, snapshot)
        self.calibration_page_status.setText("")
        self._set_calibration_controls_enabled(True)
        self._resume_calibration_refresh()

    def _calibration_failed(self, message: str) -> None:
        self._calibration_refreshing = False
        self._calibration_running = False
        self._set_calibration_controls_enabled(True)
        self.calibration_page_status.setText(f"Calibration status unavailable: {message}")
        self._resume_calibration_refresh()

    def _resume_calibration_refresh(self) -> None:
        if self._calibration_refresh_pending:
            self._calibration_refresh_pending = False
            self._refresh_calibration_table()

    def _populate_calibration_row(self, row: int, physical_tenant: str, snapshot: Any) -> None:
        raw = getattr(snapshot, "raw", {}) or {}
        status = str(getattr(snapshot, "status", "unknown"))
        if self._needs_calibration(snapshot):
            status = "RECALIBRATION SUGGESTED"
        elif status == "certified":
            status = "CERTIFIED"
        last = raw.get("published_at") or raw.get("calibrated_at") or raw.get("created_at") or "Not calibrated"
        fingerprint = raw.get("corpus_fingerprint") or "Not available"
        status_item = QTableWidgetItem(status)
        if error := raw.get("error"):
            status_item.setToolTip(str(error))
        self.calibration_table.setItem(row, 2, status_item)
        self.calibration_table.setItem(row, 3, QTableWidgetItem(str(last)))
        self.calibration_table.setItem(row, 4, QTableWidgetItem(str(fingerprint)))
        self._set_calibration_actions(row, physical_tenant, snapshot)

    def _needs_calibration(self, snapshot: Any) -> bool:
        status = str(getattr(snapshot, "status", "unknown")).lower()
        raw = getattr(snapshot, "raw", {}) or {}
        if raw.get("corpus_changed") is True or raw.get("stale") is True:
            return True
        active_generation = raw.get("active_generation_id") or raw.get("current_generation_id")
        if active_generation and getattr(snapshot, "generation_id", None) and active_generation != snapshot.generation_id:
            return True
        active_fingerprint = raw.get("active_corpus_fingerprint") or raw.get("current_corpus_fingerprint")
        if active_fingerprint and raw.get("corpus_fingerprint") and active_fingerprint != raw.get("corpus_fingerprint"):
            return True
        return status in {"missing", "stale", "rejected", "superseded"}

    def _set_calibration_actions(self, row: int, physical_tenant: str, snapshot: Any) -> None:
        cell = QWidget()
        cell.setObjectName("calibrationActionsCell")
        actions = QHBoxLayout(cell)
        actions.setContentsMargins(8, 10, 8, 10)
        actions.setSpacing(8)
        cell.setMinimumWidth(190)
        run = QPushButton("Run")
        run.setObjectName("tableActionButton")
        run.setFixedSize(62, 40)
        run.setEnabled(getattr(snapshot, "status", None) != "unavailable")
        run.clicked.connect(lambda _checked=False, target_row=row: self._run_calibration_row(target_row))
        actions.addWidget(run)
        publish = QPushButton("Publish")
        publish.setObjectName("tableActionButton")
        publish.setFixedSize(86, 40)
        publish.setEnabled(bool(getattr(snapshot, "calibration_id", None)))
        publish.clicked.connect(
            lambda _checked=False, target_row=row: self._publish_calibration_row(target_row)
        )
        actions.addWidget(publish)
        self.calibration_table.setCellWidget(row, 5, cell)
        self._sync_calibration_action_surfaces()

    def _sync_calibration_action_surfaces(self) -> None:
        for row in range(self.calibration_table.rowCount()):
            cell = self.calibration_table.cellWidget(row, 5)
            if cell is None:
                continue
            cell.setStyleSheet("background: transparent;")

    def _run_calibration_row(self, row: int) -> None:
        if row >= len(self._calibration_targets_by_row):
            return
        if self._calibration_refreshing:
            return
        if self._calibration_running:
            self.calibration_page_status.setText("Another calibration is already running. Wait for it to finish.")
            return
        project, corpus, physical_tenant = self._calibration_targets_by_row[row]
        snapshot = self._calibration_results.get(physical_tenant)
        if getattr(snapshot, "status", None) == "unavailable":
            self.calibration_page_status.setText(f"Calibration status unavailable for {physical_tenant}.")
            return
        confirmation = QMessageBox.question(
            self,
            "Start calibration test?",
            f"Run a calibration test for {project} / {corpus}?\n\nThis creates a draft artifact and uses runtime resources. It will not activate anything until you review and publish the draft.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmation != QMessageBox.StandardButton.Yes:
            self.calibration_page_status.setText("Calibration test cancelled. No artifact was changed.")
            return
        self._calibration_running = True
        self._set_calibration_controls_enabled(False)
        self.calibration_page_status.setText(f"Running real calibration for {corpus} in {physical_tenant}…")
        self._run(
            lambda: self.runtime.run_calibration(physical_tenant),
            lambda snapshot: self._calibration_row_done(row, physical_tenant, snapshot),
            self._calibration_failed,
        )

    def _calibration_row_done(
        self, row: int, physical_tenant: str, snapshot: Any, *, published: bool = False,
    ) -> None:
        self._calibration_running = False
        self._calibration_results[physical_tenant] = snapshot
        self._populate_calibration_row(row, physical_tenant, snapshot)
        self._set_calibration_controls_enabled(True)
        self.calibration_page_status.setText(
            f"Calibration published for {physical_tenant}." if published else
            f"Calibration draft created for {physical_tenant}. Publish it after reviewing the result."
        )

    def _publish_calibration_row(self, row: int) -> None:
        if row >= len(self._calibration_targets_by_row):
            return
        if self._calibration_refreshing:
            return
        _project, corpus, physical_tenant = self._calibration_targets_by_row[row]
        snapshot = self._calibration_results.get(physical_tenant)
        calibration_id = getattr(snapshot, "calibration_id", None)
        if not calibration_id:
            self.calibration_page_status.setText(f"Run calibration for {corpus} before publishing.")
            return
        if self._calibration_running:
            self.calibration_page_status.setText("Another calibration is already running. Wait for it to finish.")
            return
        confirmation = QMessageBox.question(
            self,
            "Publish calibration draft?",
            f"Publish the calibration draft for {corpus} in {physical_tenant}?\n\nPublishing activates this calibration for retrieval. Confirm only after reviewing the draft results.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmation != QMessageBox.StandardButton.Yes:
            self.calibration_page_status.setText("Publish cancelled. The draft remains unchanged.")
            return
        self._calibration_running = True
        self._set_calibration_controls_enabled(False)
        self._run(
            lambda: self.runtime.publish_calibration(physical_tenant, calibration_id),
            lambda result: self._calibration_row_done(row, physical_tenant, result, published=True),
            self._calibration_failed,
        )

    def _run_selected_calibration(self) -> None:
        row = self.calibration_table.currentRow()
        if row < 0:
            self.calibration_page_status.setText("Select one corpus row before starting calibration.")
            return
        self._run_calibration_row(row)

    def _set_calibration_controls_enabled(self, enabled: bool) -> None:
        self.calibration_table.setEnabled(enabled)
