"""Offscreen GUI smoke tests (Qt runs with QT_QPA_PLATFORM=offscreen)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile

from sattransit.guided import GuidedOptions, run_guided
from sattransit.types import Roi


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def window(qapp):
    from sattransit.gui.app import MainWindow
    win = MainWindow()
    yield win
    win.close()


@pytest.fixture()
def frame_paths(tmp_path):
    """Three tiny synthetic TIFF frames with a moving dark dot."""
    paths = []
    rng = np.random.default_rng(0)
    for i in range(3):
        img = np.full((96, 96), 0.6, dtype=np.float32)
        img += rng.normal(0.0, 0.01, img.shape)
        cx, cy = 20 + 20 * i, 40
        img[int(cy) - 3:int(cy) + 3, int(cx) - 3:int(cx) + 3] = 0.1
        path = tmp_path / f"frame_{i}.tif"
        tifffile.imwrite(path, (np.clip(img, 0, 1) * 255).astype(np.uint8))
        paths.append(path)
    return paths


def test_main_window_boots(window):
    assert window.frame_list.count() == 0
    assert not window.process_button.isEnabled()


def test_add_frames_and_navigate(window, frame_paths):
    added = window.frame_list.add_frames(frame_paths)
    assert added == 3
    window.frame_list.setCurrentRow(0)
    assert window.current_index == 0
    assert window.image_view.image_size == (96, 96)

    window.next_frame()
    assert window.current_index == 1
    window.next_frame()
    window.next_frame()  # clamped at the end
    assert window.current_index == 2
    window.prev_frame()
    assert window.current_index == 1
    # the list highlight follows the displayed frame
    assert window.frame_list.currentRow() == 1


def test_roi_drawn_is_stored_per_frame(window, frame_paths):
    window.frame_list.add_frames(frame_paths)
    window.frame_list.setCurrentRow(0)
    window.image_view.roi_drawn.emit(10.0, 12.0, 40.0, 30.0)
    assert window.rois_by_path[str(frame_paths[0].resolve())] == Roi(10, 12, 40, 30)
    window.next_frame()
    window.image_view.roi_drawn.emit(20.0, 22.0, 50.0, 30.0)
    assert len(window.rois_by_path) == 2
    assert window._missing_rois() == [2]


def test_remove_frames_keeps_rois_of_remaining(window, frame_paths):
    window.frame_list.add_frames(frame_paths)
    window.frame_list.setCurrentRow(0)
    window.image_view.roi_drawn.emit(0.0, 0.0, 20.0, 20.0)
    window.next_frame()
    window.image_view.roi_drawn.emit(5.0, 5.0, 20.0, 20.0)
    window.next_frame()
    window.image_view.roi_drawn.emit(9.0, 9.0, 20.0, 20.0)
    # remove the middle frame (row 1)
    window.frame_list.setCurrentRow(1)
    window.frame_list.remove_selected()
    assert window.frame_list.count() == 2
    assert str(frame_paths[1].resolve()) not in window.rois_by_path
    assert str(frame_paths[0].resolve()) in window.rois_by_path
    assert str(frame_paths[2].resolve()) in window.rois_by_path


def test_duplicate_frames_are_ignored(window, frame_paths):
    assert window.frame_list.add_frames(frame_paths) == 3
    assert window.frame_list.add_frames(frame_paths[:2]) == 0
    assert window.frame_list.count() == 3


def test_image_view_zoom_and_reset(window, qapp, frame_paths):
    from PyQt5.QtCore import QRectF
    window.frame_list.add_frames(frame_paths)
    window.frame_list.setCurrentRow(0)
    window.image_view.reset_zoom()
    scale0 = window.image_view.transform().m11()
    window.image_view._zoom(1.25)
    assert window.image_view.transform().m11() > scale0
    window.next_frame()
    # switching frames resets the magnification to the full image
    assert window.image_view.transform().m11() == pytest.approx(scale0)
    window.image_view.set_roi(Roi(4, 4, 20, 20))
    assert window.image_view._roi_item is not None
    # scene coordinates equal image pixel coordinates
    assert window.image_view._roi_item.rect() == QRectF(4, 4, 20, 20)


def test_process_worker_runs_pipeline(qapp, frame_paths, tmp_path):
    from PyQt5.QtCore import Qt
    from sattransit.gui.worker import ProcessWorker
    rois = {i: Roi(x=round(20 + 20 * i) - 20, y=20, w=40, h=40)
            for i in range(3)}
    out_dir = tmp_path / "output"
    results, errors = [], []
    worker = ProcessWorker(frame_paths, rois, out_dir, GuidedOptions(box_size=32))
    # No Qt event loop runs in this test, so queued (default) connections to
    # plain callables are never delivered; use explicit direct connections.
    worker.finished_ok.connect(lambda r: results.append(r), Qt.DirectConnection)
    worker.failed.connect(lambda m: errors.append(m), Qt.DirectConnection)
    worker.start()
    assert worker.wait(60_000)
    assert not errors, errors
    assert len(results) == 1
    report = results[0]
    assert report.n_written == 3
    assert len(list(out_dir.glob("frame_*.tiff"))) == 3
    assert (out_dir / "_report.json").exists()


def test_guided_via_gui_state(window, qapp, frame_paths, tmp_path):
    """Full flow through MainWindow state: frames -> ROIs -> run_guided."""
    window.frame_list.add_frames(frame_paths)
    window.home_dir = tmp_path
    for i, path in enumerate(frame_paths):
        window.frame_list.setCurrentRow(i)
        window.image_view.roi_drawn.emit(float(20 + 20 * i - 20), 20.0,
                                         40.0, 40.0)
    assert window._missing_rois() == []
    assert window.process_button.isEnabled()
    frames = window.frame_list.frames()
    rois = {i: window.rois_by_path[str(p.resolve())]
            for i, p in enumerate(frames)}
    report = run_guided(frames, rois, tmp_path / "output",
                        GuidedOptions(box_size=32))
    assert report.n_written == 3


def test_process_button_reenables_after_run(window, qapp, frame_paths,
                                            tmp_path, monkeypatch):
    """After a finished run the Process button must be usable again."""
    monkeypatch.setattr("sattransit.gui.app._information",
                        lambda *a, **k: None)
    window.frame_list.add_frames(frame_paths)
    window.home_dir = tmp_path
    for i in range(3):
        window.frame_list.setCurrentRow(i)
        window.image_view.roi_drawn.emit(float(20 * i), 20.0, 40.0, 40.0)
    window._process()
    assert not window.process_button.isEnabled()  # while running
    assert window._worker.wait(60_000)
    qapp.processEvents()  # deliver the queued finished_ok signal
    assert window._worker is None
    assert window.process_button.isEnabled()


def test_zoom_in_out_methods(window, frame_paths):
    """`+`/`-` shortcut targets zoom symmetrically around the current fit."""
    window.frame_list.add_frames(frame_paths)
    window.frame_list.setCurrentRow(0)
    window.image_view.reset_zoom()
    scale0 = window.image_view.transform().m11()
    window.image_view.zoom_in()
    assert window.image_view.transform().m11() > scale0
    window.image_view.zoom_out()
    assert window.image_view.transform().m11() == pytest.approx(scale0)


def test_cv2_qt_plugin_path_is_sanitized(monkeypatch):
    """cv2's bundled Qt must not hijack PyQt5's platform-plugin lookup.

    Importing cv2 exports QT_QPA_PLATFORM_PLUGIN_PATH into ``cv2/qt/plugins``;
    loading an ``xcb`` plugin built against that different Qt library aborts
    the whole application at QApplication creation.
    """
    import cv2
    from sattransit import gui

    # simulate the pollution that `import cv2` performs
    monkeypatch.setenv("QT_QPA_PLATFORM_PLUGIN_PATH",
                       str(Path(cv2.__file__).parent / "qt" / "plugins"))
    gui._sanitize_qt_plugin_paths()
    assert "cv2" not in (os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH") or "")

    # a user-set path pointing elsewhere is preserved
    monkeypatch.setenv("QT_QPA_PLATFORM_PLUGIN_PATH", "/opt/my/qt/plugins")
    gui._sanitize_qt_plugin_paths()
    assert os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] == "/opt/my/qt/plugins"
