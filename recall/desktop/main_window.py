"""The desktop window and its widgets: `MainWindow`, the drop zone, table headers, watermarks.

Imported by `recall.desktop.ui` only when PySide6 is present, so this module imports Qt directly.

Moved out of `recall.desktop.ui` (desktop UI split). `recall.desktop.ui` re-imports every name, so
`recall.desktop.ui.<name>` keeps resolving. A test patches a name HERE: the window reads this
module's globals, so a patch on `recall.desktop.ui.<name>` succeeds and changes nothing it calls.
"""

from __future__ import annotations

from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from PySide6.QtCore import QEvent, QItemSelectionModel, QObject, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QInputDialog,
    QGridLayout,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from recall.desktop.calibration_page import CalibrationPageMixin
from recall.desktop.github_page import GithubPageMixin
from recall.desktop.settings_page import SettingsPageMixin, _RELEASES_PAGE
from recall.desktop.table_widgets import _FileHeader, _FocuslessItemDelegate
from recall.desktop.models import (
    RuntimeProfile,
    SourceCategory,
    SourceSelection,
)
from recall.desktop.runtime import (
    _CORPUS_SUFFIXES,
    DockerRuntime,
    LocalDatabaseRuntime,
    RuntimeManager,
    RuntimeErrorBase,
    create_runtime,
)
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
from recall.desktop.github import GithubImport
from recall.desktop.uploads import upload_batches
from recall.desktop.jobs import CLOSE_WAIT_MS
from recall.desktop.jobs import Job as _Worker
from recall.store import scrub_dsn_secrets


def _project_name(value: str) -> str:
    """Show one project entry for a project's corpus scopes.

    ⚠️ **This listed `("-docs", "-code")` and missed `-memory`** — the same omission, in the
    same words, that `runtime.py` records having made in three places at once. It survived here
    because nothing pinned the two files together. With memory tenants now real, a runtime that
    returns raw tenant names (the base `RuntimeManager.list_tenants` does, from `recall_tenants`)
    yields a phantom project called `<project>-memory`, and the calibration page then builds
    `<project>-memory-docs` from it.
    """
    text = value.strip()
    for suffix in _CORPUS_SUFFIXES:
        if text.endswith(suffix):
            return text[: -len(suffix)]
    return text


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


class _TableWatermark(QLabel):
    """Scale a table watermark to the available cell without cropping it."""

    def __init__(self, source: QPixmap) -> None:
        super().__init__()
        self._source = source
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def resizeEvent(self, event: Any) -> None:
        available = min(max(0, self.width() - 40), max(0, self.height() - 40), 420)
        if available > 0:
            self.setPixmap(
                self._source.scaled(
                    available,
                    available,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        super().resizeEvent(event)


class _PageWatermark(_TableWatermark):
    """Keep a centered watermark fitted to a full tab page."""

    def __init__(self, page: QWidget, source: QPixmap) -> None:
        super().__init__(source)
        self._page = page
        page.installEventFilter(self)
        self.setGeometry(page.rect())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._page and event.type() == QEvent.Type.Resize:
            self.setGeometry(self._page.rect())
        return bool(super().eventFilter(watched, event))


# ⛔ **Moved to `recall/desktop/jobs.py`, not copied.** The graphical installer needs the same
# runnable with a progress channel, and the two properties that make a queued cross-thread
# signal actually arrive are a race when they are wrong — they work often enough to look
# correct, so a second copy would not fail visibly. The measurements and the reasoning live in
# that module's docstring; `_run` below still explains why it holds the reference, because that
# is where a reader of this file will look.
_CLOSE_WAIT_MS = CLOSE_WAIT_MS


class MainWindow(CalibrationPageMixin, SettingsPageMixin, GithubPageMixin, QMainWindow):
    def __init__(
        self,
        profile: RuntimeProfile,
        runtime: RuntimeManager | None = None,
        *,
        profile_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.profile = profile
        #: The file this profile was read from, and so the one Save writes. None is the default
        #: `runtime.json`. Saving there under `--profile X` was a save the next launch never read.
        self._profile_path = profile_path
        self.runtime = runtime or create_runtime(profile)
        self.pool = QThreadPool(self)
        #: Live workers. Holding them is what makes `_run`'s callbacks arrive at all; see the
        #: measurement in `_run`. Entries are removed when their job reports.
        self._workers: list[Any] = []
        self.pending_files: list[tuple[Path, SourceCategory]] = []
        self.pending_scopes: list[dict[str, Any]] = []
        self._project_names: list[str] = [self.profile.default_tenant]
        self._last_scope_index = 0
        self._calibration_targets_by_row: list[tuple[str, str, str]] = []
        self._calibration_results: dict[str, Any] = {}
        self._calibration_running = False
        self._calibration_refreshing = False
        self._calibration_refresh_pending = False
        self.github_pending: list[tuple[Path, SourceCategory]] = []
        self.github_root: Path | None = None
        self.github_import: GithubImport | None = None
        self.setWindowTitle("RE-call")
        self.resize(980, 760)
        self._build_ui()

    def _add_table_watermark(self, table: QTableWidget, stack: QGridLayout) -> None:
        """Place a quiet centered RE-call watermark behind a table's content."""
        table.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        table.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        table.setAutoFillBackground(False)
        table.viewport().setAutoFillBackground(False)
        watermark_path = Path(__file__).with_name("assets") / "re_call_watermark.png"
        pixmap = QPixmap(str(watermark_path))
        if pixmap.isNull():
            return
        watermark = _TableWatermark(pixmap)
        watermark.setObjectName("tableWatermark")
        watermark.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        effect = QGraphicsOpacityEffect(watermark)
        effect.setOpacity(0.11)
        watermark.setGraphicsEffect(effect)
        stack.addWidget(watermark, 0, 0)

    def _add_page_watermark(self, page: QWidget) -> None:
        """Place the same restrained watermark behind a settings-style page."""
        watermark_path = Path(__file__).with_name("assets") / "re_call_watermark.png"
        pixmap = QPixmap(str(watermark_path))
        if pixmap.isNull():
            return
        watermark = _PageWatermark(page, pixmap)
        watermark.setObjectName("tableWatermark")
        watermark.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        effect = QGraphicsOpacityEffect(watermark)
        effect.setOpacity(0.08)
        watermark.setGraphicsEffect(effect)
        watermark.lower()
        watermark.show()

    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
                QMainWindow, QWidget { background: #0e100f; color: #f4f1e8; font-family: "Segoe UI Variable Text", "Segoe UI"; font-size: 13px; }
                QLabel { color: #b6b7ac; }
                QLabel#tableWatermark { background: transparent; }
                QLabel#runtimeLabel { color: #b6b7ac; font-family: "Consolas"; font-size: 11px; }
                QLabel#status { color: #b6b7ac; font-size: 12px; }
                QFrame#dropZone { background: #141714; border: 1px dashed #465047; border-radius: 4px; padding: 18px; }
                QFrame#dropZone:hover, QFrame#dropZone[dragActive="true"] { border-color: #d7a52a; background: #191b15; }
                QFrame#dropZone QLabel { background: transparent; }
                QLabel#dropTitle { color: #f4f1e8; font-family: "Segoe UI Variable Display", "Segoe UI"; font-size: 24px; font-weight: 700; letter-spacing: 0.4px; }
                QLabel#dropHint { color: #b6b7ac; font-size: 10px; line-height: 1.2; }
                QLabel#dropNote { color: #8d9186; font-size: 12px; }
                QPushButton { background: #171a17; color: #f4f1e8; border: 1px solid #465047; border-radius: 3px; padding: 0px 16px; min-height: 40px; font-family: "Segoe UI Variable Text", "Segoe UI"; font-size: 13px; font-weight: 600; }
                QPushButton:hover { background: #20241f; border-color: #d7a52a; }
                QPushButton:pressed { background: #2a2415; border-color: #f0be4a; }
                QPushButton:disabled { background: #141614; color: #70766d; border-color: #2c322c; }
                QPushButton:focus, QComboBox:focus, QLineEdit:focus, QCheckBox:focus { outline: none; border: 1px solid #f0be4a; }
                QPushButton#navButton { background: #131613; color: #d9d6cc; border-color: #465047; border-radius: 3px; padding: 0px; min-height: 34px; max-height: 34px; font-family: "Segoe UI Variable Text", "Segoe UI"; font-size: 12px; font-weight: 700; letter-spacing: 0.4px; }
                QPushButton#navButton:hover { background: rgba(215, 165, 42, 0.10); border-color: #d7a52a; color: #f4f1e8; }
                QPushButton#navButton:checked, QPushButton#downloadButton { background: rgba(215, 165, 42, 0.22); border-color: #d7a52a; color: #f4f1e8; min-height: 34px; max-height: 34px; padding: 0px; }
                QPushButton#navButton:checked:hover, QPushButton#downloadButton:hover { background: rgba(215, 165, 42, 0.32); border-color: #f0be4a; color: #ffffff; }
                QPushButton#downloadButton:pressed { background: rgba(215, 165, 42, 0.42); border-color: #f0be4a; color: #ffffff; }
                QPushButton#downloadButton:disabled { background: rgba(215, 165, 42, 0.08); border-color: #5f4d25; color: #8b7850; }
                QPushButton#githubSecondaryButton { min-height: 34px; max-height: 34px; padding: 0px; }
                QPushButton#startButton { background: #d7a52a; color: #11130f; border-color: #d7a52a; padding: 0px 18px; min-height: 40px; font-weight: 700; }
                QPushButton#startButton:hover { background: #f0be4a; border-color: #f0be4a; }
                QPushButton#startButton:pressed { background: #b8871d; border-color: #b8871d; }
                QPushButton#startButton:disabled { background: #2b2618; color: #8b7850; border-color: #5f4d25; }
                QComboBox { background: #141714; color: #f4f1e8; border: 1px solid #465047; border-radius: 3px; padding: 0px 12px; min-height: 40px; min-width: 120px; }
                QComboBox:hover, QComboBox:focus { border-color: #d7a52a; }
                QComboBox#tenantCellCombo { background: transparent; border: 0; border-radius: 0; padding: 2px 6px; min-width: 0; }
                QComboBox#tenantCellCombo:hover, QComboBox#tenantCellCombo:focus { background: transparent; border: 0; outline: none; }
                QComboBox#tenantCellCombo::drop-down { background: transparent; border: 0; width: 18px; }
                QComboBox QAbstractItemView { background: #1a1d1a; color: #f4f1e8; selection-background-color: #d7a52a; selection-color: #11130f; border: 1px solid #465047; }
                QTableWidget { background: #111411; color: #f4f1e8; border: 1px solid #465047; border-radius: 4px; gridline-color: #2a2f2a; selection-background-color: #3a301b; selection-color: #f4f1e8; padding: 4px; font-size: 13px; }
                QTableWidget::item { color: #f4f1e8; padding: 9px 10px; border: 0; }
                QTableWidget::item:selected { background: #3a301b; color: #f4f1e8; }
                QTableWidget#calibrationTable { selection-background-color: transparent; }
                QTableWidget#calibrationTable::item:selected, QTableWidget#calibrationTable::item:focus { background: transparent; border: 0; outline: none; }
                QTableWidget#filesTable, QTableWidget#githubTable, QTableWidget#calibrationTable { background: transparent; }
                QTableWidget#filesTable::item, QTableWidget#githubTable::item, QTableWidget#calibrationTable::item { background: transparent; }
                QHeaderView::section { background: #1a1d1a; color: #d7d2c4; font-family: "Consolas"; font-size: 11px; font-weight: 700; letter-spacing: 1px; padding: 10px; border: 0; }
                QTableWidget#filesTable QHeaderView, QTableWidget#githubTable QHeaderView { background: transparent; }
                QTableWidget#filesTable QHeaderView::section, QTableWidget#githubTable QHeaderView::section { background: transparent; }
                QTableCornerButton::section { background: transparent; border: 0; }
                QFrame#queueActions { background: #151815; border: 1px solid #465047; border-radius: 3px; }
                QFrame#queueActions QPushButton { padding: 0px 14px; }
                QWidget#calibrationActionsCell { background: transparent; }
                QPushButton#tableActionButton { padding: 0px 10px; min-height: 32px; font-size: 12px; }
                QPushButton#tableActionButton:focus { outline: none; border: 1px solid #f0be4a; background: #20241f; }
                QProgressBar { background: #141714; color: #f4f1e8; border: 1px solid #465047; border-radius: 3px; height: 18px; text-align: center; }
                QProgressBar::chunk { background: #d7a52a; border-radius: 2px; }
                QScrollBar:vertical { background: #111411; width: 12px; margin: 0; }
                QScrollBar::handle:vertical { background: #465047; border-radius: 2px; min-height: 28px; }
                QScrollBar::handle:vertical:hover { background: #697267; }
                QFrame#runtimeStatus { background: #151815; border: 1px solid #465047; border-radius: 3px; padding: 5px 10px; }
                QFrame#runtimeStatus QLabel#runtimeLabel { background: transparent; }
                QPushButton#reconnectButton { color: #f0be4a; border-color: #8e6c20; padding: 0px 14px; }
                QLabel#connectionLight { min-width: 10px; max-width: 10px; min-height: 10px; max-height: 10px; border-radius: 5px; }
                QGroupBox { color: #f4f1e8; border: 1px solid #465047; border-radius: 4px; margin-top: 14px; padding: 16px; }
                QGroupBox#watermarkGroup { background: transparent; }
                QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 7px; color: #d7a52a; font-size: 12px; font-weight: 700; }
                QLineEdit { background: #141714; color: #f4f1e8; border: 1px solid #465047; border-radius: 3px; padding: 0px 12px; min-height: 40px; }
                QLineEdit::placeholder { color: #8d9186; }
                QCheckBox { color: #f4f1e8; spacing: 8px; min-height: 32px; }
                QCheckBox::indicator { width: 17px; height: 17px; }
                QTableWidget#calibrationTable { border-radius: 4px; }
                QLabel#pageTitle { color: #f4f1e8; font-family: "Segoe UI Variable Display", "Segoe UI"; font-size: 24px; font-weight: 700; letter-spacing: 0.3px; }
                QLabel#pageIntro { color: #b6b7ac; font-size: 13px; }
                QLabel#warningLabel { color: #d9b35a; background: #211b0e; border: 1px solid #80621c; border-radius: 3px; padding: 12px; }
                QLabel#successLabel { color: #63d39e; }
                QLabel#mutedLabel { color: #8d9186; }
                """
        )
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(12)
        header = QHBoxLayout()
        header.setSpacing(8)
        header.addStretch()
        self.main_button = self._make_nav_button("MAIN", 0)
        self.github_button = self._make_nav_button("GITHUB", 1)
        self.calibration_button = self._make_nav_button("CALIBRATION", 2)
        self.settings_button = self._make_nav_button("SETTINGS", 3)
        header.addWidget(self.main_button)
        header.addWidget(self.github_button)
        header.addWidget(self.calibration_button)
        header.addWidget(self.settings_button)
        outer.addLayout(header)

        self.pages = QStackedWidget()
        self.pages.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.queue_page = QWidget()
        queue_outer = QVBoxLayout(self.queue_page)
        queue_outer.setContentsMargins(0, 0, 0, 0)
        queue_outer.setSpacing(10)
        self.pages.addWidget(self.queue_page)
        outer.addWidget(self.pages, 1)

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
        queue_outer.addLayout(footer)
        self._set_runtime_state(False)
        self.github_page = self._build_github_page()
        self.calibration_page = self._build_calibration_page()
        self.settings_page = self._build_settings_page()
        self.pages.addWidget(self.github_page)
        self.pages.addWidget(self.calibration_page)
        self.pages.addWidget(self.settings_page)
        self.setCentralWidget(root)
        self._run(self._prepare_runtime, self._runtime_ready, self._runtime_failed)
        self.update_timer = QTimer(self)
        self.update_timer.setInterval(6 * 60 * 60 * 1000)
        self.update_timer.timeout.connect(lambda: self._run(self._check_update_safely, self._update_checked))
        # `update_enabled: false` in runtime.json stops the checks the app makes by itself, here
        # and in `_runtime_ready`. "Check for updates" on the Settings page still works, because
        # pressing it is the user asking.
        if self.profile.update_enabled:
            self.update_timer.start()

    def _make_nav_button(self, label: str, page_index: int) -> QPushButton:
        button = QPushButton(label)
        button.setObjectName("navButton")
        button.setCheckable(True)
        button.setFixedSize(112, 34)
        button.clicked.connect(lambda _checked=False: self._show_page(page_index))
        return button

    def _show_page(self, page_index: int) -> None:
        self.pages.setCurrentIndex(page_index)
        for index, button in (
            (0, self.main_button),
            (1, self.github_button),
            (2, self.calibration_button),
            (3, self.settings_button),
        ):
            button.setChecked(index == page_index)
        if page_index == 2:
            self._refresh_calibration_table()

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

    def _safe(self, message: str) -> str:
        """Anything derived from a connection attempt, with this DSN's password removed.

        ⚠️ **These two paths carry an EXCEPTION, not a report.** `probe_database` scrubs what it
        returns, so the ordinary failures arrive clean; these handlers fire when the probe
        itself raised, and `_Worker` hands on a bare `str(exc)`. The label is on screen, in
        screenshots, and in whatever a user pastes into an issue.

        The comment that used to sit here simply asserted "Redacted" and nothing did any
        redacting. That is worse than no comment, because it stops the next reader looking.
        """
        return scrub_dsn_secrets(message, self.dsn_edit.text().strip())

    def _current_version(self) -> str:
        try:
            return version("recall-rag")
        except PackageNotFoundError:
            return "0.0.0"

    def _scope_data(self) -> dict[str, Any]:
        data = self.scope.currentData()
        if isinstance(data, dict):
            return data
        return {"tenant": self.profile.default_tenant, "shared": bool(data)}

    def _can_serve_shared(self) -> bool:
        """Whether the shared "all projects" scope actually exists in this stack.

        Asked of the runtime rather than assumed, because the answer differs by install: the
        legacy compose defines `recall-user-docs`/`recall-user-code`, and a wizard-generated
        stack defines neither. Offering a scope nothing can serve is the same defect class as a
        status line claiming a save that did not happen — the menu asserts a capability.

        Any runtime that cannot answer the question keeps the entry. A VPS server resolves the
        scope remotely and this process cannot know what it holds, so hiding on ignorance would
        remove a working choice; only a definite "no service for this scope" hides it.
        """
        resolve = getattr(self.runtime, "_service_for_tenant", None)
        if resolve is None:
            return True
        for kind in ("docs", "code", "memory"):
            try:
                resolve(f"{self.profile.shared_profile}-{kind}")
            except Exception:  # noqa: BLE001 - any refusal means "not servable", not a crash  # BROAD-CATCH: fail-closed
                continue
            return True
        return False

    def _populate_scopes(self, tenants: list[str]) -> None:
        names: list[str] = []
        for raw in tenants:
            name = _project_name(str(raw))
            if name and name != self.profile.shared_profile and name not in names:
                names.append(name)
        if self.profile.default_tenant not in names:
            names.insert(0, self.profile.default_tenant)
        self._project_names = names
        if hasattr(self, "github_tenant_combo"):
            self._populate_github_tenants(names)
        self.scope.blockSignals(True)
        self.scope.clear()
        for name in names:
            self.scope.addItem(name, {"tenant": name, "shared": False})
        # ⚠️ Offered only when the runtime can actually serve it. The wizard provisions
        # `<project>-*` and never a `user-*` scope, so on every wizard install this entry
        # resolved to a tenant with no MCP service: a permanent menu item that refused whenever
        # anyone picked it. The legacy `docker-compose.desktop.yml` DOES define
        # `recall-user-docs` and `recall-user-code`, which is why it looked fine there.
        if self._can_serve_shared():
            self.scope.addItem(
                "All projects (shared memory)",
                {"tenant": self.profile.shared_profile, "shared": True},
            )
        self.scope.addItem("+ Add project", {"action": "add"})
        preferred = self.scope.findText(self.profile.default_tenant)
        self.scope.setCurrentIndex(preferred if preferred >= 0 else 0)
        self._last_scope_index = self.scope.currentIndex()
        self.scope.blockSignals(False)

    def _provision_project(self, name: str) -> None:
        """Actually create the project, rather than only offering its name.

        "+ Add project" used to append a string to this combo box and stop. The scope then
        pointed at a tenant with no compose service, no MCP server block and no corpus, so it
        did not survive a restart and anything reaching the runtime with it was refused — a
        failure that arrived later, worded as a problem with a "tenant scope".

        The corpora are NOT built or calibrated here. That takes minutes and the user has asked
        for somewhere to put files, not for an index of files they have not chosen yet; the
        queue page fills it and the calibration page certifies it. So the project arrives real
        but empty and uncalibrated, and this says so instead of implying it is ready.

        Docker only, and the message names the runtime in use, because it said "on a remote
        server" in local database mode too. `RuntimeManager._call_for` discards the tenant
        argument, so in VPS mode the scope is a field sent to a remote server and provisioning it
        is that server's business. In local database mode there is no step to run: each tenant
        gets its own server process (`LocalDatabaseRuntime._gateway_for`) and indexing writes its
        rows, but `recall_tenants` reports only the default project, so the name is not offered
        again after a restart.
        """
        if isinstance(self.runtime, LocalDatabaseRuntime):
            self.status.setText(
                f"Project {name!r} is selected for this session. Indexing writes it to this "
                f"database as {name}-docs, {name}-code and {name}-memory; nothing is created "
                f"before then. Calibrate it on the CALIBRATION page before trusting search. "
                f"After a restart, add it again to select it."
            )
            return
        if not isinstance(self.runtime, DockerRuntime):
            self.status.setText(
                f"Project {name!r} is selected for this session. This app cannot create a "
                f"project on a remote server; the scope has to exist there."
            )
            return

        compose_file = self.profile.compose_file
        if not compose_file:
            self.status.setText(
                f"Cannot create {name!r}: this profile names no compose file, so there is no "
                f"stack to add it to."
            )
            return

        # ⚠️ **On the worker pool, not the GUI thread.** This ran `add_project` and a full
        # `runtime.start()` inline in a `currentIndexChanged` slot, so the window stopped
        # repainting and Windows marked it "(Not Responding)" for the length of a compose
        # `up --wait` — which, on a first start, includes building the image. Every other
        # long operation in this class already goes through `_run`; this was the only one that
        # did not. Four auditors found it.
        self.status.setText(f"Creating project {name!r}…")
        self.scope.setEnabled(False)
        self._run(
            lambda: self._do_provision(name, compose_file),
            lambda outcome: self._provision_done(name, outcome),
            lambda message: self._provision_failed(name, message),
        )

    def _do_provision(self, name: str, compose_file: str) -> tuple[object, str]:
        """Worker half: create the project and bring the stack back up. No Qt here.

        Returns `(added, start_error)`. ⚠️ **Creating and starting are separate outcomes, and
        collapsing them lost a state the user has to be told about.** Once `add_project`
        returns, the compose file HAS been written and the tenants exist; if the restart then
        fails, "cannot create" is false and dropping the name from the selector strands the
        user — a retry finds the tenants already present, reports "already exists", and never
        starts anything.
        """
        # Hand over the compose path the profile ACTUALLY records, not just its directory.
        # Passing the parent alone discarded the filename and let `add_project` guess it,
        # and the guess was wrong: the installer writes `docker-compose.recall.yml`.
        from recall.wizard.projects import add_project

        stack_file = Path(compose_file).resolve()
        added = add_project(stack_file.parent, name, compose_path=stack_file)
        try:
            # Unconditionally, not only when something was created: a retry after a failed
            # start finds nothing to add, and skipping the start there is what left the user
            # with no route back to a running stack. `start()` is idempotent.
            self.runtime.start()
        except Exception as exc:  # noqa: BLE001 - reported, not handled; see the docstring  # BROAD-CATCH: error-translation
            return added, str(exc)
        return added, ""

    def _provision_done(self, name: str, outcome: tuple[object, str]) -> None:
        self.scope.setEnabled(True)
        added, start_error = outcome
        created = getattr(added, "tenants", ())

        if start_error:
            # The project EXISTS — the compose file was written before the start was attempted.
            # Saying "cannot create" here would be a claim about a state the code did create,
            # and the name stays in the selector so a retry can start it.
            where = getattr(added, "compose_path", None)
            self.status.setText(
                f"Project {name!r} was written to {where.name if where else 'the stack'}, but "
                f"the stack did not come back up: {start_error}. The project exists; it will "
                f"be there on the next connect."
            )
            return

        if not created:
            self.status.setText(f"Project {name!r} already exists in this stack; selected it.")
            return

        # Names the pages as the navigation labels them. This said "the Queue page", which the
        # user cannot find: the buttons are MAIN, GITHUB, CALIBRATION, CONFIG, SETTINGS, and
        # `queue_page` is only the internal name of the one shown as MAIN. (Finding DOC-005.)
        self.status.setText(
            f"Created project {name!r} ({len(created)} corpora). It is empty and not yet "
            f"calibrated: add files on the MAIN page, then calibrate it on the CALIBRATION "
            f"page before trusting search."
        )

    def _provision_failed(self, name: str, message: str) -> None:
        self.scope.setEnabled(True)
        # Every failure shape lands here, including the ones `_Worker` converts from arbitrary
        # exceptions. The previous inline version caught only `RuntimeErrorBase`, while
        # `runtime.start()` reaches the MCP client and can raise types that are not.
        self.status.setText(f"Cannot create {name!r}: {message}")
        self._forget_project(name)

    def _forget_project(self, name: str) -> None:
        """Drop a name that was added to the combo box but could not be provisioned."""
        if name in self._project_names:
            self._project_names.remove(name)
        self._populate_scopes(self._project_names)

    def _scope_changed(self, index: int) -> None:
        data = self.scope.itemData(index)
        if isinstance(data, dict) and data.get("action") == "add":
            previous_scope_index = self._last_scope_index
            name, accepted = QInputDialog.getText(self, "Add project", "Project name")
            clean_name = _project_name(name) if accepted else ""
            if clean_name:
                provisioned = clean_name in self._project_names
                if not provisioned:
                    self._project_names.append(clean_name)
                    self._populate_scopes(self._project_names)
                selected = self.scope.findText(clean_name)
                if selected >= 0:
                    self.scope.setCurrentIndex(selected)
                else:
                    # The name was REFUSED by `_populate_scopes`, which drops anything equal to
                    # the shared profile and then resets the index to the default project. So
                    # the user is now on a scope they did not choose. Saying "is selected" here
                    # would be an affirmative false claim about the live write target, and the
                    # next drop would ingest into the default corpus.
                    self.scope.blockSignals(True)
                    self.scope.setCurrentIndex(previous_scope_index)
                    self._last_scope_index = previous_scope_index
                    self.scope.blockSignals(False)
                    self.status.setText(
                        f"{clean_name!r} is reserved for the shared scope, which is already "
                        f"listed as 'All projects (shared memory)'. Selection unchanged."
                    )
                    return
                if not provisioned:
                    self._provision_project(clean_name)
            else:
                self.scope.blockSignals(True)
                self.scope.setCurrentIndex(self._last_scope_index)
                self.scope.blockSignals(False)
            return
        self._last_scope_index = index
        self._refresh_table()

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

    def _scope_label(self, scope: dict[str, Any]) -> str:
        if bool(scope.get("shared")):
            return "All projects (shared memory)"
        return str(scope.get("tenant") or self.profile.default_tenant)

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

    def _prepare_runtime(self) -> list[str]:
        self.runtime.start()
        return self.runtime.list_tenants()

    def _reconnect(self) -> None:
        self.reconnect_button.setEnabled(False)
        self.reconnect_button.setText("Searching…")
        self.status.setText("Searching for the RE-call runtime…")
        self._run(self._prepare_runtime, self._runtime_ready, self._runtime_failed)

    def _start_embedding(self) -> None:
        groups: dict[tuple[SourceCategory, str, bool], list[Path]] = {}
        for pending_index, (path, category) in enumerate(self.pending_files):
            scope = self._pending_scope(pending_index)
            tenant = str(scope.get("tenant") or self.profile.default_tenant)
            shared = bool(scope.get("shared"))
            groups.setdefault((category, tenant, shared), []).append(path)
        self.start_button.setEnabled(False)
        self.start_button.setText("Indexing…")
        self.progress.setValue(10)
        self.status.setText("Indexing is running…")
        def ingest() -> list[Any]:
            jobs = []
            completed = 0
            try:
                for (category, tenant, shared), paths in groups.items():
                    for batch in upload_batches(paths):
                        job = self.runtime.start_ingest(
                            SourceSelection(
                                category, batch, tenant, shared,
                                shared_profile=self.profile.shared_profile,
                            )
                        )
                        jobs.append(job)
                        if job.state == "completed":
                            completed += len(batch)
            except Exception as exc:  # BROAD-CATCH: error-translation
                if not jobs:
                    raise
                raise RuntimeErrorBase(
                    f"{completed} files completed before indexing stopped: {exc}"
                ) from exc
            return jobs

        self._run(ingest, self._job_done)

    def _run(self, fn: Any, done: Any, failed: Any | None = None) -> None:
        """Run `fn` on the pool and deliver its result to `done` (or `failed`).

        ⚠️ **The worker must be KEPT, or the callback is delivered by luck.** `_Worker` is a
        `QRunnable` with `autoDelete` on, so the moment `run()` returns Qt destroys it — taking
        `_WorkerSignals` with it and purging the queued cross-thread call before it is
        delivered. Measured on PySide6 6.11 with five identical jobs: **1 of 5 arrived** as this
        was written, **5 of 5** with a reference held. Zero in another run, because it is a
        garbage-collection race rather than a deterministic failure, which is worse: it works
        often enough to look correct.

        This affects every caller — connect, ingest, calibration, the GitHub download — not
        just the one that exposed it. It surfaced because provisioning disables the scope
        selector and re-enables it only from these callbacks, so a lost signal left the control
        disabled for good.
        """
        worker = _Worker(fn)
        worker.setAutoDelete(False)
        self._workers.append(worker)

        def _release(_: Any = None) -> None:
            # Idempotent: both signals are connected to it, and only one ever fires, but a
            # double release must not raise inside a Qt slot.
            if worker in self._workers:
                self._workers.remove(worker)

        worker.signals.done.connect(done)
        worker.signals.failed.connect(failed or (lambda message: self._job_failed(message)))
        worker.signals.done.connect(_release)
        worker.signals.failed.connect(_release)
        self.pool.start(worker)

    def _runtime_ready(self, result: Any) -> None:
        tenants = result if isinstance(result, list) else []
        self._populate_scopes(tenants or [self.profile.default_tenant])
        if self.pending_files:
            self._refresh_table()
        self._set_runtime_state(True)
        self.reconnect_button.setEnabled(True)
        self.reconnect_button.setText("Reconnect")
        self.reconnect_button.setVisible(False)
        self.runtime_label.setText(f"Runtime: {self.profile.mode.value} ready")
        self.status.setText("Runtime ready. Drop a source to begin.")
        if self.profile.update_enabled:
            self._run(self._check_update_safely, self._update_checked)

    def _runtime_failed(self, message: str) -> None:
        self._set_runtime_state(False)
        self.reconnect_button.setEnabled(True)
        self.reconnect_button.setText("Reconnect")
        self.reconnect_button.setVisible(True)
        self.status.setText(f"Runtime unavailable: {message}")

    def _set_runtime_state(self, connected: bool) -> None:
        color = "#39d98a" if connected else "#ef6262"
        self.connection_light.setStyleSheet(f"background: {color}; border-radius: 5px;")
        state = "ready" if connected else "disconnected"
        self.runtime_label.setText(f"Runtime: {self.profile.mode.value} {state}")

    def _check_update_safely(self) -> Any:
        try:
            return self.runtime.check_update()
        except Exception:  # noqa: BLE001  # BROAD-CATCH: fail-open
            return None

    def _update_checked(self, release: Any) -> None:
        if release is None:
            return
        from recall.desktop.updates import is_newer

        current = self._current_version()
        newer = is_newer(current, release.version)
        if newer:
            # Says where the release is, because nothing in this app installs it.
            self.status.setText(
                f"RE-call {release.version} is available. Run its installer from "
                f"{_RELEASES_PAGE} to update."
            )
        elif hasattr(self, "update_result_label"):
            self.update_result_label.setText(f"RE-call {current} is up to date.")

    def _job_done(self, result: Any) -> None:
        self.start_button.setEnabled(True)
        self.start_button.setText("Start indexing")
        self.progress.setValue(100)
        if isinstance(result, list):
            self.status.setText(f"Indexed {len(result)} source group(s).")
        else:
            self.status.setText(getattr(result, "message", "Indexing completed."))

    def _job_failed(self, message: str) -> None:
        self.start_button.setEnabled(True)
        self.start_button.setText("Start indexing")
        self.status.setText(message)
        QMessageBox.warning(self, "RE-call", message)

    def closeEvent(self, event: Any) -> None:
        """Close, always, and never wait longer than a person will.

        ⛔ **`waitForDone()` with no argument waits FOREVER.** A provisioning worker sits inside
        `docker compose up`, whose timeout is `_SLOW_VERB_TIMEOUT` — 1800 seconds. So closing
        the window during a first install froze the whole application for up to half an hour,
        unresponsive, with no indication that anything was happening. On Windows that is the
        state the OS offers to kill for you, and killing it mid-provision is how a stack ends up
        half-created.

        It also made `test_provisioning_is_dispatched_to_the_pool_not_the_gui_thread` flaky
        rather than failing: the wait only exceeds the test timeout when Docker happens to be
        busy, so it passed on a quiet machine and hung on a loaded one. Found while running the
        suite against a database for the first time, which is not where the defect was.

        **Bounded, and closing regardless.** The work is in subprocesses with their own
        timeouts; abandoning the wait does not abandon the install, and Docker finishes what it
        started. The workers are retained in `self._workers` with `setAutoDelete(False)`, so a
        still-running one cannot be destroyed underneath its own signals — the same retention
        that fixed the garbage-collection race documented in `_run`.
        """
        try:
            finished = self.pool.waitForDone(_CLOSE_WAIT_MS)
            if not finished:
                # Reported rather than silent. Something is still running and the user is
                # entitled to know that closing the window did not stop it.
                print(
                    f"recall: closing while {self.pool.activeThreadCount()} background task(s) "
                    "are still running; they continue in Docker and will finish on their own."
                )
            self.runtime.stop()
        finally:
            event.accept()
