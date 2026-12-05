"""Left-hand frame list: file names, drag-reordering, context-menu removal."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QAbstractItemView, QListWidget, QListWidgetItem, \
    QMenu


class FrameListWidget(QListWidget):
    """Scrollable list of the selected input frames (file names only).

    Rows can be reordered by dragging (the frames are time-ordered frames of
    a transit, so the order matters) and removed via the right-click context
    menu.  Items carry the resolved file path in their ``Qt.UserRole`` data.
    """

    #: Emitted after the list contents or their order changed.
    order_changed = pyqtSignal()
    #: Emitted after at least one frame was removed from the list.
    frames_removed = pyqtSignal(list)  # removed paths

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)

    # ------------------------------------------------------------------ #
    # Frame management
    # ------------------------------------------------------------------ #
    def add_frames(self, paths: list[Path]) -> int:
        """Append frames (skipping duplicates); returns how many were added."""
        existing = {self.item(i).data(Qt.UserRole) for i in range(self.count())}
        added = 0
        for path in paths:
            key = str(Path(path).resolve())
            if key in existing:
                continue
            item = QListWidgetItem(Path(path).name)
            item.setData(Qt.UserRole, key)
            item.setToolTip(str(key))
            self.addItem(item)
            existing.add(key)
            added += 1
        if added:
            self.order_changed.emit()
        return added

    def frames(self) -> list[Path]:
        """Return the frame paths in the current visual (time) order."""
        return [Path(self.item(i).data(Qt.UserRole))
                for i in range(self.count())]

    def remove_selected(self) -> None:
        """Remove the currently selected rows (context-menu action)."""
        removed = [Path(item.data(Qt.UserRole))
                   for item in self.selectedItems()]
        for item in self.selectedItems():
            self.takeItem(self.row(item))
        if removed:
            self.frames_removed.emit(removed)
            self.order_changed.emit()

    # ------------------------------------------------------------------ #
    # Events
    # ------------------------------------------------------------------ #
    def dropEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().dropEvent(event)
        self.order_changed.emit()

    def _show_context_menu(self, pos) -> None:
        if self.itemAt(pos) is None:
            return
        menu = QMenu(self)
        remove_action = menu.addAction("Remove from list")
        if menu.exec_(self.mapToGlobal(pos)) == remove_action:
            self.remove_selected()
