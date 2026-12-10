"""The Files page, shown as MAIN: its widgets, the file queue table, drops and the local scan.

A mixin of `recall.desktop.main_window.MainWindow`, split out as a pure move. A test patches a name
HERE (`collect_files`, say): these methods read this module's globals, so a patch on
`recall.desktop.main_window.<name>` changes nothing they call.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from recall.desktop.models import RuntimeProfile, SourceCategory
from recall.desktop.sources import (
    CLAUDE_MEMORY_FILENAMES,
    CODE_EXTENSIONS,
    DOCUMENT_EXTENSIONS,
    collect_files,
    default_scan_roots,
    scan_files,
    classify,
    display_type,
)
from recall.desktop.table_widgets import _FileHeader, _FocuslessItemDelegate


def _format_summary() -> str:
    suffixes = sorted(
        suffix.removeprefix(".").upper()
        for suffix in DOCUMENT_EXTENSIONS | CODE_EXTENSIONS
    )
    midpoint = (len(suffixes) + 1) // 2
    first_line = ", ".join(suffixes[:midpoint])
    second_line = ", ".join(suffixes[midpoint:])
    return f"Available formats: {first_line}\n{second_line}"


class _DropZone(QFrame):
    dropped = Signal(list)

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.setObjectName("dropZone")
        layout = QVBoxLayout(self)
        layout.setSpacing(4)
        label = QLabel("DROP FILES HERE")
        label.setObjectName("dropTitle")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(label)
        hint = QLabel(_format_summary())
        hint.setObjectName("dropHint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setWordWrap(False)
        hint.setMinimumWidth(0)
        hint.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(hint)
        note = QLabel("Unsupported files will be skipped")
        note.setObjectName("dropNote")
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        note.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(note)
        self.setMinimumHeight(180)

    def dragEnterEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            self.setProperty("dragActive", True)
            self.style().unpolish(self)
            self.style().polish(self)
            event.acceptProposedAction()

    def dragMoveEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: Any) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.dropped.emit(paths)
        self._clear_drag_state()
        event.acceptProposedAction()

    def dragLeaveEvent(self, event: Any) -> None:
        self._clear_drag_state()
        event.accept()

    def _clear_drag_state(self) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)


class _HiddenSortItem(QTableWidgetItem):
    """Keep a sortable value without painting a duplicate behind a cell widget."""

    _SORT_ROLE = Qt.ItemDataRole.UserRole + 1

    def __init__(self, sort_value: str) -> None:
        super().__init__("")
        self.setData(self._SORT_ROLE, sort_value.casefold())

    def __lt__(self, other: QTableWidgetItem) -> bool:
        left = str(self.data(self._SORT_ROLE) or "")
        right = str(other.data(self._SORT_ROLE) or "")
        return left < right


class FilesPageMixin:
    if TYPE_CHECKING:  # what this mixin uses of the window it is mixed into
        profile: RuntimeProfile
        pending_files: list[tuple[Path, SourceCategory]]
        pending_scopes: list[dict[str, Any]]
        _project_names: list[str]

        def _add_table_watermark(self, table: QTableWidget, stack: QGridLayout) -> None: ...
        def _job_failed(self, message: str) -> None: ...
        def _populate_scopes(self, tenants: list[str]) -> None: ...
        def _reconnect(self) -> None: ...
        def _run(self, fn: Any, done: Any, failed: Any | None = None) -> None: ...
        def _scope_changed(self, index: int) -> None: ...
        def _scope_data(self) -> dict[str, Any]: ...
        def _scope_label(self, scope: dict[str, Any]) -> str: ...
        def _start_embedding(self) -> None: ...

    def _build_files_page(self) -> QWidget:
        page = QWidget()
        queue_outer = QVBoxLayout(page)
        queue_outer.setContentsMargins(0, 0, 0, 0)
        queue_outer.setSpacing(10)

        controls = QHBoxLayout()
        controls.setSpacing(10)
        controls.addWidget(QLabel("Default project"))
        self.scope = QComboBox()
        self.scope.setMinimumWidth(230)
        self._populate_scopes(self._project_names)
        self.scope.currentIndexChanged.connect(self._scope_changed)
        controls.addWidget(self.scope)
        controls.addWidget(QLabel("New files use this project; adjust tenants per row"))
        self.start_button = QPushButton("Start indexing")
        self.start_button.setObjectName("startButton")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self._start_embedding)
        controls.addStretch()
        queue_outer.addLayout(controls)

        zone = _DropZone()
        zone.dropped.connect(self._accept_drop)
        queue_outer.addWidget(zone)

        self._build_files_table()
        table_frame = QWidget()
        table_stack = QGridLayout(table_frame)
        table_stack.setContentsMargins(0, 0, 0, 0)
        table_stack.setSpacing(0)
        self._add_table_watermark(self.files, table_stack)
        table_stack.addWidget(self.files, 0, 0)
        actions = QFrame()
        actions.setObjectName("queueActions")
        action_layout = QHBoxLayout(actions)
        action_layout.setContentsMargins(6, 5, 6, 5)
        action_layout.setSpacing(6)
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse)
        clear = QPushButton("Clear")
        clear.clicked.connect(self._clear_files)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel_selected_files)
        action_layout.addWidget(browse)
        action_layout.addWidget(clear)
        action_layout.addWidget(self.cancel_button)
        table_stack.addWidget(
            actions,
            0,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
        )
        start_holder = QFrame()
        start_holder.setObjectName("queueActions")
        start_layout = QHBoxLayout(start_holder)
        start_layout.setContentsMargins(6, 5, 6, 5)
        self.scan_button = QPushButton("Scan")
        self.scan_button.setToolTip(
            "Scan Documents, Desktop, Downloads, and Claude memory folders for new sources"
        )
        self.scan_button.clicked.connect(self._scan_requested)
        start_layout.addWidget(self.scan_button)
        start_layout.addWidget(self.start_button)
        table_stack.addWidget(
            start_holder,
            0,
            0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
        )
        queue_outer.addWidget(table_frame, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        queue_outer.addWidget(self.progress)

        queue_outer.addLayout(self._build_files_footer())
        return page

    def _build_files_table(self) -> None:
        """Create the queue table, its header and its sort indicator."""
        self.files = QTableWidget(0, 3)
        self.files.setObjectName("filesTable")
        self.files.setHorizontalHeaderLabels(["FILE NAME", "TENANT", "TYPE"])
        self.files.setHorizontalHeader(_FileHeader(self.files))
        self.files.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.files.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.files.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.files.setColumnWidth(1, 210)
        self.files.setColumnWidth(2, 78)
        self.files.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.files.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.files.setItemDelegate(_FocuslessItemDelegate(self.files))
        self.files.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.files.verticalHeader().setVisible(False)
        self.files.verticalHeader().setDefaultSectionSize(42)
        self.files.setShowGrid(False)
        self.files.setCornerButtonEnabled(False)
        self.files.setSortingEnabled(True)
        self.files.horizontalHeader().setSortIndicatorShown(True)
        self.files.horizontalHeader().setMinimumHeight(46)
        self.files.horizontalHeader().sortIndicatorChanged.connect(self._update_file_sort_indicator)
        self._update_file_sort_indicator(
            self.files.horizontalHeader().sortIndicatorSection(),
            self.files.horizontalHeader().sortIndicatorOrder(),
        )

    def _build_files_footer(self) -> QHBoxLayout:
        """The status line, the reconnect button and the runtime indicator under the queue."""
        footer = QHBoxLayout()
        self.status = QLabel("Connect to a runtime to begin.")
        # PlainText, not Qt's default AutoText: this label reports user-supplied names (a
        # project typed into "+ Add project") and error text, and AutoText renders anything
        # that looks like markup AS markup. A status line that can be visually rewritten by
        # its own subject is worth nothing, and this is the line that says "not provisioned".
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setObjectName("status")
        footer.addWidget(self.status, 1)
        self.reconnect_button = QPushButton("Reconnect")
        self.reconnect_button.setObjectName("reconnectButton")
        self.reconnect_button.clicked.connect(self._reconnect)
        self.reconnect_button.setVisible(True)
        footer.addWidget(self.reconnect_button)
        runtime_status = QFrame()
        runtime_status.setObjectName("runtimeStatus")
        runtime_status.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        runtime_layout = QHBoxLayout(runtime_status)
        runtime_layout.setContentsMargins(8, 4, 8, 4)
        self.connection_light = QLabel()
        self.connection_light.setObjectName("connectionLight")
        runtime_layout.addWidget(self.connection_light)
        self.runtime_label = QLabel()
        self.runtime_label.setObjectName("runtimeLabel")
        self.runtime_label.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        runtime_layout.addWidget(self.runtime_label)
        footer.addWidget(runtime_status)
        return footer

    def _accept_drop(self, raw_paths: list[str]) -> None:
        scope = dict(self._scope_data())
        self._run(
            lambda: collect_files([Path(raw_path) for raw_path in raw_paths], None),
            lambda files: self._drop_collected(files, scope),
        )

    def _drop_collected(self, files: tuple[Path, ...], scope: dict[str, Any]) -> None:
        detected: list[tuple[Path, SourceCategory]] = []
        for path in files:
            category = classify(path) or SourceCategory.MEMORY
            detected.append((path, category))
        if not detected:
            self.status.setText(
                "No supported files were found. Use UTF-8 text or code files (.md, .txt, .py, .js, and similar)."
            )
            return
        default_scope = scope
        self.pending_files.extend(detected)
        self.pending_scopes.extend(dict(default_scope) for _ in detected)
        self._refresh_table()
        self.start_button.setEnabled(True)
        self.status.setText(f"{len(detected)} file(s) added. Confirm the tenant, then start indexing.")

    def _browse(self) -> None:
        chosen, _ = QFileDialog.getOpenFileNames(self, "Choose source files")
        if chosen:
            self._accept_drop(chosen)

    def _scan_requested(self) -> None:
        confirmation = QMessageBox.question(
            self,
            "Scan local sources",
            "Search Documents, Desktop, Downloads, and Claude memory folders for supported files?\n\n"
            "Files are added to the queue for review. Nothing is indexed until you press Start indexing.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmation != QMessageBox.StandardButton.Yes:
            self.status.setText("Local scan cancelled. The queue is unchanged.")
            return
        self.scan_button.setEnabled(False)
        self.scan_button.setText("Scanning…")
        self.status.setText("Scanning the selected local folders…")
        self._run(self._scan_local_sources, self._scan_completed, self._scan_failed)

    def _scan_local_sources(self) -> list[tuple[Path, SourceCategory]]:
        queued = {
            str(path.expanduser().resolve()).casefold()
            for path, _category in self.pending_files
        }
        detected: list[tuple[Path, SourceCategory]] = []
        for path in scan_files(default_scan_roots()):
            key = str(path.expanduser().resolve()).casefold()
            if key in queued:
                continue
            filename = path.name.casefold()
            category = (
                SourceCategory.MEMORY
                if filename in CLAUDE_MEMORY_FILENAMES
                or any(part.casefold() in {"memory", "memories"} for part in path.parts[:-1])
                else classify(path)
            )
            if category is not None:
                detected.append((path, category))
                queued.add(key)
        return detected

    def _scan_completed(self, detected: list[tuple[Path, SourceCategory]]) -> None:
        self.scan_button.setEnabled(True)
        self.scan_button.setText("Scan")
        if not detected:
            self.status.setText(
                "No new supported files found in the selected local folders."
            )
            return
        default_scope = dict(self._scope_data())
        self.pending_files.extend(detected)
        self.pending_scopes.extend(dict(default_scope) for _ in detected)
        self._refresh_table()
        self.start_button.setEnabled(True)
        self.status.setText(
            f"Scan added {len(detected)} new file(s) to the queue. "
            "Review the project, then start indexing. RE-call checks source fingerprints during indexing."
        )

    def _scan_failed(self, message: str) -> None:
        self.scan_button.setEnabled(True)
        self.scan_button.setText("Scan")
        self._job_failed(message)

    def _refresh_table(self) -> None:
        header = self.files.horizontalHeader()
        sorting = self.files.isSortingEnabled()
        sort_column = header.sortIndicatorSection()
        sort_order = header.sortIndicatorOrder()
        self.files.setSortingEnabled(False)
        self.files.setRowCount(0)
        for pending_index, (path, category) in enumerate(self.pending_files):
            scope = self._pending_scope(pending_index)
            tenant = self._scope_label(scope)
            row = self.files.rowCount()
            self.files.insertRow(row)
            file_item = QTableWidgetItem(path.name)
            file_item.setData(Qt.ItemDataRole.UserRole, pending_index)
            self.files.setItem(row, 0, file_item)
            self.files.setItem(row, 1, _HiddenSortItem(tenant))
            self.files.setItem(row, 2, QTableWidgetItem(display_type(path, category)))
            tenant_combo = QComboBox()
            tenant_combo.setObjectName("tenantCellCombo")
            tenant_combo.addItems(self._tenant_options())
            tenant_combo.blockSignals(True)
            tenant_combo.setCurrentText(tenant)
            tenant_combo.blockSignals(False)
            tenant_combo.setFixedHeight(42)
            tenant_combo.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            tenant_combo.currentTextChanged.connect(
                lambda value, index=pending_index: self._tenant_changed(index, value)
            )
            self.files.setCellWidget(row, 1, tenant_combo)
        self.files.setSortingEnabled(sorting)
        if sorting and sort_column >= 0:
            self.files.sortItems(sort_column, sort_order)

    def _update_file_sort_indicator(self, section: int, order: Qt.SortOrder) -> None:
        header = self.files.horizontalHeader()
        header.blockSignals(True)
        header.setSortIndicatorShown(order == Qt.SortOrder.AscendingOrder)
        if isinstance(header, _FileHeader):
            header.setDescendingSection(
                section if order == Qt.SortOrder.DescendingOrder else -1
            )
        for column, label in enumerate(("FILE NAME", "TENANT", "TYPE")):
            item = self.files.horizontalHeaderItem(column)
            if item is None:
                continue
            item.setText(label)
        header.blockSignals(False)

    def _tenant_options(self) -> list[str]:
        return [*self._project_names, "All projects (shared memory)"]

    def _scope_from_label(self, label: str) -> dict[str, Any]:
        shared = label == "All projects (shared memory)"
        return {
            "tenant": self.profile.shared_profile if shared else label,
            "shared": shared,
        }

    def _pending_scope(self, pending_index: int) -> dict[str, Any]:
        if pending_index < len(self.pending_scopes):
            return self.pending_scopes[pending_index]
        return dict(self._scope_data())

    def _pending_index_for_row(self, row: int) -> int | None:
        item = self.files.item(row, 0)
        if item is None:
            return None
        value = item.data(Qt.ItemDataRole.UserRole)
        return value if isinstance(value, int) else None

    def _selected_pending_indices(self) -> list[int]:
        indices = {
            pending_index
            for selected in self.files.selectionModel().selectedRows()
            if (pending_index := self._pending_index_for_row(selected.row())) is not None
        }
        return sorted(indices)

    def _select_pending_indices(self, pending_indices: set[int]) -> None:
        selection = self.files.selectionModel()
        selection.clearSelection()
        for row in range(self.files.rowCount()):
            pending_index = self._pending_index_for_row(row)
            if pending_index not in pending_indices:
                continue
            model_index = self.files.model().index(row, 0)
            selection.select(
                model_index,
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )

    def _tenant_changed(self, pending_index: int, label: str) -> None:
        if not 0 <= pending_index < len(self.pending_files):
            return
        selected_indices = set(self._selected_pending_indices())
        targets = selected_indices if pending_index in selected_indices else {pending_index}
        scope = self._scope_from_label(label)
        for target in targets:
            while len(self.pending_scopes) <= target:
                self.pending_scopes.append(dict(self._scope_data()))
            self.pending_scopes[target] = dict(scope)
        self._refresh_table()
        self._select_pending_indices(targets)
        self.status.setText(
            f"Tenant changed for {len(targets)} file{'s' if len(targets) != 1 else ''}."
        )

    def _clear_files(self) -> None:
        self.pending_files.clear()
        self.pending_scopes.clear()
        self.files.setRowCount(0)
        self.start_button.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("Drop files to create an indexing queue.")

    def _cancel_selected_files(self) -> None:
        pending_indices = self._selected_pending_indices()
        if not pending_indices:
            self.status.setText("Select one or more queued files before cancelling.")
            return
        count = len(pending_indices)
        confirmation = QMessageBox.question(
            self,
            "Confirm",
            f"Cancel and remove {count} selected file{'s' if count != 1 else ''} from the queue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmation != QMessageBox.StandardButton.Yes:
            self.status.setText("Cancellation cancelled. The queue is unchanged.")
            return
        for pending_index in reversed(pending_indices):
            if 0 <= pending_index < len(self.pending_files):
                del self.pending_files[pending_index]
                if pending_index < len(self.pending_scopes):
                    del self.pending_scopes[pending_index]
        self._refresh_table()
        self.start_button.setEnabled(bool(self.pending_files))
        if not self.pending_files:
            self.progress.setValue(0)
        self.status.setText(f"Removed {count} file{'s' if count != 1 else ''} from the queue.")
