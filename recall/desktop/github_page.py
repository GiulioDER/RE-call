"""Build the GitHub import page and transfer approved files to the upload queue."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from recall.desktop.github import GithubImport, download_repository
from recall.desktop.models import RuntimeProfile, SourceCategory
from recall.desktop.sources import display_type
from recall.desktop.table_widgets import _FileHeader, _FocuslessItemDelegate


class GithubPageMixin:
    if TYPE_CHECKING:
        profile: RuntimeProfile
        _project_names: list[str]
        github_import: GithubImport | None
        github_pending: list[tuple[Path, SourceCategory]]
        github_root: Path | None
        pending_files: list[tuple[Path, SourceCategory]]
        pending_scopes: list[dict[str, Any]]
        start_button: QPushButton
        status: QLabel

        def _add_table_watermark(self, table: QTableWidget, stack: QGridLayout) -> None: ...
        def _refresh_table(self) -> None: ...
        def _run(self, fn: Any, done: Any, failed: Any | None = None) -> None: ...
        def _scope_label(self, scope: dict[str, Any]) -> str: ...
        def _show_page(self, page_index: int) -> None: ...

    def _build_github_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        title = QLabel("GITHUB")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        intro = QLabel(
            "Download a public repository into a local review queue. Choose what to import, "
            "approve the files, then start indexing from Main."
        )
        intro.setObjectName("pageIntro")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        source_group = QGroupBox("Repository source")
        source_form = QFormLayout(source_group)
        self.github_url_edit = QLineEdit()
        self.github_url_edit.setPlaceholderText("https://github.com/owner/repository")
        self.github_scope_combo = QComboBox()
        self.github_scope_combo.addItems(["Full repository", "Code only", "Documents only"])
        self.github_tenant_combo = QComboBox()
        self._populate_github_tenants(self._project_names)
        source_form.addRow("Repository URL", self.github_url_edit)
        source_form.addRow("Import scope", self.github_scope_combo)
        source_form.addRow("Project", self.github_tenant_combo)
        layout.addWidget(source_group)

        self.github_table = QTableWidget(0, 3)
        self.github_table.setObjectName("githubTable")
        self.github_table.setHorizontalHeaderLabels(["FILE NAME", "TENANT", "TYPE"])
        self.github_table.setHorizontalHeader(_FileHeader(self.github_table))
        self.github_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.github_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.github_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.github_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.github_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.github_table.setItemDelegate(_FocuslessItemDelegate(self.github_table))
        self.github_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.github_table.verticalHeader().setVisible(False)
        self.github_table.verticalHeader().setDefaultSectionSize(36)
        self.github_table.setShowGrid(False)
        self.github_table.setCornerButtonEnabled(False)
        github_table_frame = QWidget()
        github_table_stack = QGridLayout(github_table_frame)
        github_table_stack.setContentsMargins(0, 0, 0, 0)
        github_table_stack.setSpacing(0)
        self._add_table_watermark(self.github_table, github_table_stack)
        github_table_stack.addWidget(self.github_table, 0, 0)
        layout.addWidget(github_table_frame, 1)

        actions = QHBoxLayout()
        self.github_download_button = QPushButton("DOWNLOAD")
        self.github_download_button.setObjectName("downloadButton")
        self.github_download_button.setFixedSize(112, 34)
        self.github_download_button.clicked.connect(self._download_github)
        self.github_clear_button = QPushButton("Clear")
        self.github_clear_button.setObjectName("githubSecondaryButton")
        self.github_clear_button.setFixedSize(112, 34)
        self.github_clear_button.clicked.connect(self._clear_github)
        self.github_approve_button = QPushButton("Approve files and open queue")
        self.github_approve_button.setEnabled(False)
        self.github_approve_button.clicked.connect(self._approve_github)
        actions.addWidget(self.github_download_button)
        actions.addWidget(self.github_clear_button)
        actions.addStretch()
        actions.addWidget(self.github_approve_button)
        layout.addLayout(actions)

        self.github_status = QLabel("Enter a repository URL to begin.")
        self.github_status.setObjectName("status")
        self.github_status.setWordWrap(True)
        layout.addWidget(self.github_status)
        return page

    def _populate_github_tenants(self, tenants: list[str]) -> None:
        if not hasattr(self, "github_tenant_combo"):
            return
        current = self.github_tenant_combo.currentData()
        self.github_tenant_combo.blockSignals(True)
        self.github_tenant_combo.clear()
        for name in tenants:
            self.github_tenant_combo.addItem(name, {"tenant": name, "shared": False})
        self.github_tenant_combo.addItem(
            "All projects (shared memory)",
            {"tenant": self.profile.shared_profile, "shared": True},
        )
        preferred = 0
        if isinstance(current, dict):
            for index in range(self.github_tenant_combo.count()):
                if self.github_tenant_combo.itemData(index) == current:
                    preferred = index
                    break
        self.github_tenant_combo.setCurrentIndex(preferred)
        self.github_tenant_combo.blockSignals(False)

    def _github_scope_category(self) -> SourceCategory | None:
        choice = self.github_scope_combo.currentText()
        if choice == "Code only":
            return SourceCategory.CODE
        if choice == "Documents only":
            return SourceCategory.DOCUMENTS
        return None

    def _github_scope_data(self) -> dict[str, Any]:
        data = self.github_tenant_combo.currentData()
        if isinstance(data, dict):
            return dict(data)
        return {"tenant": self.profile.default_tenant, "shared": False}

    def _download_github(self) -> None:
        url = self.github_url_edit.text().strip()
        if not url:
            self.github_status.setText("Enter a GitHub repository URL first.")
            self.github_url_edit.setFocus()
            return
        self.github_download_button.setEnabled(False)
        self.github_approve_button.setEnabled(False)
        self.github_download_button.setText("Downloading…")
        self.github_status.setText("Downloading repository and filtering supported files…")
        category = self._github_scope_category()
        self._run(
            lambda: download_repository(url, category),
            self._github_downloaded,
            self._github_download_failed,
        )

    def _github_downloaded(self, result: GithubImport) -> None:
        self.github_download_button.setEnabled(True)
        self.github_download_button.setText("DOWNLOAD")
        self.github_import = result
        self.github_root = result.root
        self.github_pending = list(result.files)
        self._refresh_github_table()
        self.github_approve_button.setEnabled(bool(self.github_pending))
        self.github_status.setText(
            f"Downloaded {len(self.github_pending)} supported file(s) from "
            f"{result.owner}/{result.repository}. Review the list, then approve it."
        )

    def _github_download_failed(self, message: str) -> None:
        self.github_download_button.setEnabled(True)
        self.github_download_button.setText("DOWNLOAD")
        self.github_approve_button.setEnabled(False)
        self.github_status.setText(message)
        QMessageBox.warning(self, "GitHub download", message)

    def _refresh_github_table(self) -> None:
        tenant = self._scope_label(self._github_scope_data())
        self.github_table.setRowCount(0)
        for path, category in self.github_pending:
            row = self.github_table.rowCount()
            self.github_table.insertRow(row)
            relative = path.name
            if self.github_root is not None:
                try:
                    relative = str(path.relative_to(self.github_root))
                except ValueError:
                    relative = path.name
            self.github_table.setItem(row, 0, QTableWidgetItem(relative))
            self.github_table.setItem(row, 1, QTableWidgetItem(tenant))
            self.github_table.setItem(row, 2, QTableWidgetItem(display_type(path, category)))

    def _clear_github(self) -> None:
        self.github_import = None
        self.github_root = None
        self.github_pending.clear()
        self.github_table.setRowCount(0)
        self.github_approve_button.setEnabled(False)
        self.github_status.setText("Enter a repository URL to begin.")

    def _approve_github(self) -> None:
        if not self.github_pending:
            self.github_status.setText("Download a repository before approving files.")
            return
        scope = self._github_scope_data()
        count = len(self.github_pending)
        self.pending_files.extend(self.github_pending)
        self.pending_scopes.extend(dict(scope) for _ in self.github_pending)
        self._refresh_table()
        self.start_button.setEnabled(True)
        self.status.setText(
            f"{count} GitHub file(s) approved. Review the Main queue, then start indexing."
        )
        self._show_page(0)
