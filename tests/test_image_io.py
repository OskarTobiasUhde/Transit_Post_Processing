"""Tests for TIFF discovery, layout handling and cropping."""

from __future__ import annotations

import numpy as np
import tifffile

from sattransit.image_io import crop_box, find_tiff_frames, load_frame


def test_find_tiff_frames_natural_order(tmp_path):
    for name in ("frame_10.tif", "frame_2.tif", "frame_1.tif", "notes.txt",
                 "frame_0020.tiff", "other_3.png"):
        (tmp_path / name).write_bytes(b"")
    frames = find_tiff_frames(tmp_path)
    assert [f.name for f in frames] == [
        "frame_1.tif", "frame_2.tif", "frame_10.tif", "frame_0020.tiff"]


def test_load_frame_squeezes_single_page(tmp_path):
    data = np.arange(35, dtype=np.uint16).reshape(5, 7)
    tifffile.imwrite(tmp_path / "a.tif", data.reshape(1, 5, 7))
    assert np.array_equal(load_frame(tmp_path / "a.tif"), data)


def test_crop_box_inside_and_padded():
    img = np.arange(100, dtype=np.float32).reshape(10, 10)
    crop = crop_box(img, 5.0, 5.0, 4)
    assert crop.shape == (4, 4)
    assert crop[1, 1] == img[4, 4]
    corner = crop_box(img, 1.0, 1.0, 4)
    assert corner.shape == (4, 4)
    assert corner[1, 1] == img[0, 0]
    assert corner[0, 0] == img[1, 1]  # reflect padding
