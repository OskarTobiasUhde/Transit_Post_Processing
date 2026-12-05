"""Main window of the sattransit GUI.

Layout
------
- Menu bar (top): "Set Home Folder…" and "Add Images…" via native OS dialogs.
- Left: scrollable list of the selected frames (file names), drag to reorder,
  right-click to remove; the current frame is highlighted.
- Centre: the current frame with zoom/pan and ROI drawing (ImageView).
- Bottom centre: ◀ / ▶ buttons to step through frames (arrow keys work too);
  bottom right: the "Process" button that runs the guided pipeline and writes
  satellite-centred crops to ``<home folder>/output``.
"""

from __future__ import annotations

import logging
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QAction, QApplication, QDockWidget, QHBoxLayout, \
    QMainWindow, QMessageBox, QPushButton, QShortcut, QWidget

from ..guided import GuidedOptions, GuidedReport
from ..image_io import load_frame
from ..types import Roi
from .frame_list import FrameListWidget
from .image_view import ImageView
from .worker import ProcessWorker
from ..util import stretch_to_uint8

LOGGER = logging.getLogger(__name__)

TIFF_FILTER = "TIFF images (*.tif *.tiff);;All files (*)"
# Number of decoded display images kept in the LRU cache (frames are large).
_DISPLAY_CACHE_SIZE = 12


class MainWindow(QMainWindow):
    """Top-level application window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("sattransit — satellite transit post-processing")
        self.resize(1200, 800)

        # --- application state ------------------------------------------
        self.home_dir: Path | None = None
        self.current_index: int = -1
        self.rois_by_path: dict[str, Roi] = {}  # key: resolved path string
        self._syncing_list = False  # guard against highlight recursion
        self._worker: ProcessWorker | None = None
        self._display_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()

        # --- widgets ------------------------------------------------------
        self.image_view = ImageView(self)
        self.setCentralWidget(self.image_view)

        self.frame_list = FrameListWidget(self)
        self.frame_list.currentRowChanged.connect(self._on_list_row_changed)
        self.frame_list.order_changed.connect(self._on_order_changed)
        self.frame_list.frames_removed.connect(self._on_frames_removed)
        left_dock = QDockWidget("Frames (time order)", self)
        left_dock.setWidget(self.frame_list)
        left_dock.setFeatures(QDockWidget.DockWidgetFloatable
                              | QDockWidget.DockWidgetMovable)
        self.addDockWidget(Qt.LeftDockWidgetArea, left_dock)

        self._build_bottom_bar()
        self._build_menu_bar()
        self._build_shortcuts()

        self.image_view.roi_drawn.connect(self._on_roi_drawn)
        self._update_status()

    # ------------------------------------------------------------------ #
    # UI construction
    # ------------------------------------------------------------------ #
    def _build_menu_bar(self) -> None:
        menu = self.menuBar().addMenu("&File")

        home_action = QAction("Set Home Folder…", self)
        home_action.triggered.connect(self._set_home_folder)
        menu.addAction(home_action)

        add_action = QAction("Add Images…", self)
        add_action.triggered.connect(self._add_images)
        menu.addAction(add_action)

        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self.close)
        menu.addAction(quit_action)

    def _build_bottom_bar(self) -> None:
        bar = QWidget(self)
        layout = QHBoxLayout(bar)

        # centred prev/next navigation buttons
        self.prev_button = QPushButton("◀")
        self.prev_button.setToolTip("Previous frame (Left arrow key)")
        self.prev_button.clicked.connect(self.prev_frame)
        self.next_button = QPushButton("▶")
        self.next_button.setToolTip("Next frame (Right arrow key)")
        self.next_button.clicked.connect(self.next_frame)

        # bottom-right process button
        self.process_button = QPushButton("Process")
        self.process_button.setToolTip(
            "Detect the satellite inside every drawn box and write 128x128 "
            "crops to <home folder>/output")
        self.process_button.clicked.connect(self._process)

        layout.addStretch(1)
        layout.addWidget(self.prev_button)
        layout.addWidget(self.next_button)
        layout.addStretch(1)
        layout.addWidget(self.process_button)

        # Embed view + bar in a container; the view stretches, the bar sits
        # at the bottom of the window.
        container = QWidget(self)
        from PyQt5.QtWidgets import QVBoxLayout  # local import for clarity
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.addWidget(self.image_view, 1)
        vbox.addWidget(bar)
        self.setCentralWidget(container)

    def _build_shortcuts(self) -> None:
        """Window-wide keyboard shortcuts (work regardless of widget focus)."""
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=self.prev_frame)
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=self.next_frame)
        QShortcut(QKeySequence(Qt.Key_Plus), self,
                  activated=lambda: self.image_view.zoom_in())
        QShortcut(QKeySequence(Qt.Key_Equal), self,
                  activated=lambda: self.image_view.zoom_in())  # unshifted '+'
        QShortcut(QKeySequence(Qt.Key_Minus), self,
                  activated=lambda: self.image_view.zoom_out())

    # ------------------------------------------------------------------ #
    # Menu actions
    # ------------------------------------------------------------------ #
    def _set_home_folder(self) -> None:
        start = str(self.home_dir) if self.home_dir else ""
        chosen = _existing_directory_dialog(self, "Set home folder", start)
        if chosen:
            self.home_dir = Path(chosen)
            self._update_status()

    def _add_images(self) -> None:
        start = str(self.home_dir) if self.home_dir else ""
        files = _open_files_dialog(self, "Add input images", start, TIFF_FILTER)
        if not files:
            return
        added = self.frame_list.add_frames([Path(f) for f in files])
        LOGGER.info("added %d frame(s)", added)
        if self.current_index < 0 and self.frame_list.count() > 0:
            self.frame_list.setCurrentRow(0)  # triggers display
        self._update_status()

    # ------------------------------------------------------------------ #
    # Frame navigation & display
    # ------------------------------------------------------------------ #
    def prev_frame(self) -> None:
        self._step(-1)

    def next_frame(self) -> None:
        self._step(+1)

    def _step(self, direction: int) -> None:
        count = self.frame_list.count()
        if count == 0:
            return
        target = min(max(self.current_index + direction, 0), count - 1)
        if target != self.current_index:
            self.frame_list.setCurrentRow(target)  # triggers display

    def _on_list_row_changed(self, row: int) -> None:
        if self._syncing_list:
            return
        self.current_index = row
        self._display_frame(row)

    def _on_order_changed(self) -> None:
        # ROIs are keyed by file path, so reordering keeps them intact.
        count = self.frame_list.count()
        if count == 0:
            self.current_index = -1
            self.image_view.set_image(np.zeros((1, 1), dtype=np.uint8))
            self.image_view.set_roi(None)
            self.image_view.reset_zoom()
        elif not (0 <= self.current_index < count):
            self.current_index = min(max(self.current_index, 0), count - 1)
        self._display_frame(self.current_index)
        self._update_status()

    def _on_frames_removed(self, removed: list) -> None:
        for path in removed:
            self.rois_by_path.pop(str(Path(path).resolve()), None)
            self._display_cache.pop(str(Path(path).resolve()), None)

    def _display_frame(self, index: int) -> None:
        """Show frame ``index``; resets magnification and restores its ROI."""
        if not (0 <= index < self.frame_list.count()):
            return
        path = self.frame_list.frames()[index]
        image = self._display_image(path)
        self.image_view.set_image(image)
        # A frame change always resets the magnification to the full image.
        self.image_view.reset_zoom()
        self.image_view.set_roi(self.rois_by_path.get(str(path.resolve())))
        # Keep the list highlight in sync with the displayed frame.
        if self.frame_list.currentRow() != index:
            self._syncing_list = True
            self.frame_list.setCurrentRow(index)
            self._syncing_list = False
        self._update_status()

    def _display_image(self, path: Path) -> np.ndarray:
        """Load a frame and percentile-stretch it to a displayable uint8 image."""
        key = str(path.resolve())
        cached = self._display_cache.get(key)
        if cached is not None:
            self._display_cache.move_to_end(key)
            return cached
        frame = load_frame(path)
        display = self._to_display(frame)
        self._display_cache[key] = display
        while len(self._display_cache) > _DISPLAY_CACHE_SIZE:
            self._display_cache.popitem(last=False)
        return display

    @staticmethod
    def _to_display(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return stretch_to_uint8(frame)
        # colour frame: stretch each channel independently
        return np.stack([stretch_to_uint8(frame[..., c])
                         for c in range(frame.shape[2])], axis=-1)

    # ------------------------------------------------------------------ #
    # ROI handling
    # ------------------------------------------------------------------ #
    def _on_roi_drawn(self, x: float, y: float, w: float, h: float) -> None:
        if not (0 <= self.current_index < self.frame_list.count()):
            return
        path = self.frame_list.frames()[self.current_index]
        self.rois_by_path[str(path.resolve())] = Roi(x, y, w, h)
        self.image_view.set_roi(self.rois_by_path[str(path.resolve())])
        self._update_status()

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def _missing_rois(self) -> list[int]:
        frames = self.frame_list.frames()
        return [i for i, p in enumerate(frames)
                if str(p.resolve()) not in self.rois_by_path]

    def _process(self) -> None:
        frames = self.frame_list.frames()
        if self.home_dir is None:
            QMessageBox.warning(self, "Process",
                                "Set a home folder first (File → Set Home "
                                "Folder…).")
            return
        if not frames:
            QMessageBox.warning(self, "Process", "No input images selected.")
            return
        missing = self._missing_rois()
        if missing:
            QMessageBox.warning(
                self, "Process",
                f"Draw a bounding box for every frame first. Missing: "
                f"{', '.join(str(m + 1) for m in missing)}")
            return
        rois = {i: self.rois_by_path[str(p.resolve())]
                for i, p in enumerate(frames)}
        output_dir = self.home_dir / "output"
        self.process_button.setEnabled(False)
        self.process_button.setText("Processing…")
        self._worker = ProcessWorker(frames, rois, output_dir, GuidedOptions(),
                                     parent=self)
        self._worker.finished_ok.connect(self._on_processed)
        self._worker.failed.connect(self._on_process_failed)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker.start()

    def _on_processed(self, report: GuidedReport) -> None:
        self._worker = None  # allow a new run; re-enables the Process button
        self.process_button.setText("Process")
        sources = {"detection": 0, "refined": 0, "model": 0, "roi-centre": 0}
        for r in report.results:
            sources[r.position_source] = sources.get(r.position_source, 0) + 1
        rms = f"{report.rms_residual:.2f} px" if report.rms_residual is not None \
            else "n/a"
        summary = (f"Wrote {report.n_written}/{len(report.frames)} satellite-"
                   f"centred crops to\n{report.output_dir}\n\n"
                   f"Positions: {sources['detection']} blob-detected, "
                   f"{sources['refined']} sub-pixel refined, "
                   f"{sources['roi-centre']} ROI-centre fallback\n"
                   f"Trajectory fit RMS: {rms}")
        if report.warnings:
            summary += "\n\nWarnings:\n- " + "\n- ".join(report.warnings[:10])
        _information(self, "Processing finished", summary)
        self._update_status()

    def _on_process_failed(self, message: str) -> None:
        self._worker = None  # allow a new run; re-enables the Process button
        self.process_button.setText("Process")
        _critical(self, "Processing failed", message)
        self._update_status()

    # ------------------------------------------------------------------ #
    # Status bar / window lifecycle
    # ------------------------------------------------------------------ #
    def _update_status(self) -> None:
        n_frames = self.frame_list.count()
        n_rois = len(self.frame_list.frames()) - len(self._missing_rois()) \
            if n_frames else 0
        home = str(self.home_dir) if self.home_dir else "(not set)"
        current = self.current_index + 1 if self.current_index >= 0 else 0
        self.statusBar().showMessage(
            f"Home: {home}   |   Frames: {n_frames}   |   Frame {current}/"
            f"{n_frames}   |   Boxes drawn: {n_rois}/{n_frames}")
        ready = (self.home_dir is not None and n_frames > 0
                 and n_rois == n_frames and self._worker is None)
        self.process_button.setEnabled(ready)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        # Wait briefly for a running worker so output files are not truncated.
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(10_000)
        event.accept()


# ---------------------------------------------------------------------- #
# Native dialog wrappers (kept thin for testability)
# ---------------------------------------------------------------------- #
def _existing_directory_dialog(parent, title: str, start: str) -> str:
    """Native OS folder-selection dialog."""
    from PyQt5.QtWidgets import QFileDialog
    return QFileDialog.getExistingDirectory(parent, title, start)


def _open_files_dialog(parent, title: str, start: str,
                       file_filter: str) -> list[str]:
    """Native OS multi-file-selection dialog."""
    from PyQt5.QtWidgets import QFileDialog
    files, _ = QFileDialog.getOpenFileNames(parent, title, start, file_filter)
    return files


def _information(parent, title: str, text: str) -> None:
    """Modal info message box."""
    QMessageBox.information(parent, title, text)


def _critical(parent, title: str, text: str) -> None:
    """Modal error message box."""
    QMessageBox.critical(parent, title, text)


def main(argv: list[str] | None = None) -> int:
    """Application entry point: create the GUI and run the event loop."""
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    app = QApplication(list(argv) if argv is not None else sys.argv[1:])
    window = MainWindow()
    window.show()
    return app.exec_()
