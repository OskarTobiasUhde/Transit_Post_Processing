"""Interactive image view: zoom, pan and ROI drawing for transit frames.

The view hosts a :class:`QGraphicsScene` with one pixmap item (the current
frame) plus overlay rectangle items for the user-drawn bounding box.  All
ROI coordinates are reported in *original image pixels*; because the pixmap
item sits at scene position (0, 0) with unit scale, scene coordinates equal
image pixel coordinates.

Mouse / keyboard controls
-------------------------
- ``Ctrl`` + mouse wheel ....... zoom in/out, anchored at the cursor
- ``+`` / ``-`` ................ zoom in/out, anchored at the view centre
- mouse wheel .................. scroll up/down in the magnified image
- ``Shift`` + mouse wheel ...... scroll left/right in the magnified image
- middle mouse button drag ..... pan the visible section
- left mouse button drag ....... draw the satellite bounding box (ROI)
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QGraphicsPixmapItem, QGraphicsRectItem, \
    QGraphicsScene, QGraphicsView

from ..types import Roi

# Zoom bounds relative to the initial fit (avoid infinite zoom in/out).
_MIN_SCALE = 0.02
_MAX_SCALE = 64.0
_ZOOM_STEP = 1.25


class ImageView(QGraphicsView):
    """Frame display with zoom/pan and ROI rubber-band drawing."""

    #: Emitted on left-button release with the box in image pixels (x, y, w, h).
    roi_drawn = pyqtSignal(float, float, float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._roi_item: QGraphicsRectItem | None = None
        self._temp_item: QGraphicsRectItem | None = None
        self._image_size: tuple[int, int] = (0, 0)  # (width, height)
        self._drawing = False
        self._draw_start = QPointF()
        self._panning = False
        self._pan_start = QPoint()
        self.setRenderHint(QPainter.Antialiasing)
        # Ctrl+wheel zooms under the mouse cursor; `+`/`-` re-anchor to the
        # view centre (see _zoom_centered) and are registered as window
        # shortcuts by MainWindow so they work regardless of keyboard focus.
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.NoDrag)

    # ------------------------------------------------------------------ #
    # Image display
    # ------------------------------------------------------------------ #
    def set_image(self, image: np.ndarray) -> None:
        """Display a display-ready uint8 array (2-D gray or 3-D RGB)."""
        qimage = self._to_qimage(image)
        pixmap = QPixmap.fromImage(qimage)
        self._image_size = (image.shape[1], image.shape[0])
        self._scene.clear()
        self._pixmap_item = QGraphicsPixmapItem(pixmap)
        self._scene.addItem(self._pixmap_item)
        self._roi_item = None
        self._temp_item = None
        self._drawing = False
        self.setSceneRect(QRectF(0, 0, self._image_size[0], self._image_size[1]))

    def reset_zoom(self) -> None:
        """Fit the whole image into the view (used on every frame change)."""
        self.resetTransform()
        if self._pixmap_item is not None:
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)

    def set_roi(self, roi: Roi | None) -> None:
        """Draw the stored bounding box for the current frame (or clear it)."""
        if self._roi_item is not None:
            self._scene.removeItem(self._roi_item)
            self._roi_item = None
        if roi is None or self._pixmap_item is None:
            return
        pen = QPen(QColor(255, 60, 60), 0)  # width 0: cosmetic 1-px at any zoom
        self._roi_item = QGraphicsRectItem(QRectF(roi.x, roi.y, roi.w, roi.h))
        self._roi_item.setPen(pen)
        self._roi_item.setBrush(QColor(255, 60, 60, 28))
        self._scene.addItem(self._roi_item)

    @property
    def image_size(self) -> tuple[int, int]:
        return self._image_size

    # ------------------------------------------------------------------ #
    # Zoom helpers
    # ------------------------------------------------------------------ #
    def _zoom(self, factor: float) -> None:
        """Apply one zoom step, clamped to sensible bounds."""
        current = self.transform().m11()
        if factor > 1.0 and current * factor > _MAX_SCALE:
            return
        if factor < 1.0 and current * factor < _MIN_SCALE:
            return
        self.scale(factor, factor)

    def _zoom_centered(self, factor: float) -> None:
        """Zoom anchored at the viewport centre (for the +/− keys)."""
        anchor = self.transformationAnchor()
        self.setTransformationAnchor(QGraphicsView.AnchorViewCenter)
        self._zoom(factor)
        self.setTransformationAnchor(anchor)

    def zoom_in(self) -> None:
        """One zoom-in step, anchored at the view centre (``+`` shortcut)."""
        self._zoom_centered(_ZOOM_STEP)

    def zoom_out(self) -> None:
        """One zoom-out step, anchored at the view centre (``-`` shortcut)."""
        self._zoom_centered(1.0 / _ZOOM_STEP)

    # ------------------------------------------------------------------ #
    # Event handling
    # ------------------------------------------------------------------ #
    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._pixmap_item is None:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if event.modifiers() & Qt.ControlModifier:
            # Ctrl + wheel: zoom in/out anchored under the mouse cursor.
            self._zoom(_ZOOM_STEP if delta > 0 else 1.0 / _ZOOM_STEP)
            event.accept()
        elif event.modifiers() & Qt.ShiftModifier:
            # Shift + wheel: scroll the magnified image left/right.
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - delta)
            event.accept()
        else:
            super().wheelEvent(event)  # default: vertical scrolling

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if event.button() == Qt.MiddleButton and self._pixmap_item is not None:
            # Middle-button drag pans the visible section of the image.
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if (event.button() == Qt.LeftButton and self._pixmap_item is not None
                and self._pixmap_item.contains(self.mapToScene(event.pos()))):
            # Left-button drag starts a new ROI rubber band.
            self._drawing = True
            self._draw_start = self.mapToScene(event.pos())
            pen = QPen(QColor(60, 220, 60), 0, Qt.DashLine)
            self._temp_item = QGraphicsRectItem(QRectF(self._draw_start,
                                                       self._draw_start))
            self._temp_item.setPen(pen)
            self._scene.addItem(self._temp_item)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._panning:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        if self._drawing and self._temp_item is not None:
            current = self.mapToScene(event.pos())
            self._temp_item.setRect(QRectF(self._draw_start, current).normalized())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if event.button() == Qt.MiddleButton and self._panning:
            self._panning = False
            self.unsetCursor()
            event.accept()
            return
        if event.button() == Qt.LeftButton and self._drawing:
            self._drawing = False
            rect = QRectF(self._draw_start, self.mapToScene(event.pos())).normalized()
            if self._temp_item is not None:
                self._scene.removeItem(self._temp_item)
                self._temp_item = None
            # Clamp to the image bounds and require a minimal box size.
            w, h = self._image_size
            rect = rect.intersected(QRectF(0, 0, w, h))
            if rect.width() >= 2 and rect.height() >= 2:
                self.roi_drawn.emit(rect.x(), rect.y(), rect.width(), rect.height())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # ------------------------------------------------------------------ #
    # numpy -> QImage conversion
    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_qimage(image: np.ndarray) -> QImage:
        """Wrap a contiguous uint8 array as a deep-copied QImage."""
        arr = np.ascontiguousarray(image)
        if arr.ndim == 2:
            h, w = arr.shape
            qimage = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            h, w = arr.shape[:2]
            qimage = QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888)
        else:
            raise ValueError(f"unsupported display image shape {arr.shape}")
        return qimage.copy()  # own the pixel data beyond the numpy buffer
