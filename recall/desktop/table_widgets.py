"""Qt table header, focus delegate and watermarks shared by the desktop pages."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QEvent, QObject, QPoint, Qt
from PySide6.QtGui import QColor, QPixmap, QPolygon
from PySide6.QtWidgets import QHeaderView, QLabel, QStyle, QStyleOptionHeader, QStyledItemDelegate, QWidget


class _FocuslessItemDelegate(QStyledItemDelegate):
    """Keep selected table rows highlighted without drawing Qt focus boxes."""

    def __init__(self, parent: QWidget | None = None, *, hide_selection: bool = False) -> None:
        super().__init__(parent)
        self._hide_selection = hide_selection

    def paint(self, painter: Any, option: Any, index: Any) -> None:
        option.state &= ~QStyle.StateFlag.State_HasFocus
        if self._hide_selection:
            option.state &= ~QStyle.StateFlag.State_Selected
        super().paint(painter, option, index)


class _FileHeader(QHeaderView):
    """Keep the descending marker native-sized while placing it below the label."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._descending_section = -1
        self.setSectionsClickable(True)
        self.setSortIndicatorShown(True)

    def setDescendingSection(self, section: int) -> None:
        self._descending_section = section
        self.viewport().update()

    def paintSection(self, painter: Any, rect: Any, logical_index: int) -> None:
        super().paintSection(painter, rect, logical_index)
        if logical_index != self._descending_section:
            return

        option = QStyleOptionHeader()
        option.rect = rect
        option.section = logical_index
        option.orientation = Qt.Orientation.Horizontal
        option.sortIndicator = QStyleOptionHeader.SortIndicator.SortDown
        mark_size = self.style().pixelMetric(QStyle.PixelMetric.PM_HeaderMarkSize, option, self)
        mark_size = max(6, mark_size)
        y = rect.bottom() - mark_size - 4
        center_x = rect.center().x()
        half = max(3, mark_size // 2)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#d7d2c4"))
        painter.drawPolygon(
            QPolygon(
                [
                    QPoint(center_x - half, y),
                    QPoint(center_x + half, y),
                    QPoint(center_x, y + half),
                ]
            )
        )
        painter.restore()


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
