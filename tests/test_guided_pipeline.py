"""End-to-end tests for the guided (ROI-based) pipeline over synthetic TIFFs."""

from __future__ import annotations

import numpy as np
import pytest

from sattransit.guided import GuidedError, GuidedOptions, run_guided
from sattransit.image_io import load_frame
from sattransit.types import Roi
from tests.synthetic import make_transit_frames

TOLERANCE_PX = 2.0


def _rois_from_truth(truth, half: int = 30) -> dict[int, Roi]:
    """Build a generous 2*half x 2*half ROI around every true position."""
    return {i: Roi(x=round(tx - half), y=round(ty - half), w=2 * half, h=2 * half)
            for i, (tx, ty) in enumerate(truth)}


def test_guided_dark_satellite_with_wobble(tmp_path):
    frames_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    truth = make_transit_frames(frames_dir, n_frames=14, wobble=1.3, seed=7)
    frames = sorted(frames_dir.glob("*.tif"))
    rois = _rois_from_truth(truth)

    report = run_guided(frames, rois, out_dir, GuidedOptions(box_size=64))

    assert report.n_written == 14
    assert len(report.results) == 14
    for res in report.results:
        tx, ty = truth[res.index]
        assert abs(res.position[0] - tx) <= TOLERANCE_PX
        assert abs(res.position[1] - ty) <= TOLERANCE_PX
        assert res.position_source in ("detection", "refined")

    first = load_frame(out_dir / "frame_000.tiff")
    assert first.shape == (64, 64)
    ys, xs = np.unravel_index(int(np.argmin(first)), first.shape)
    assert abs(xs - 31.5) <= 10 and abs(ys - 31.5) <= 10  # satellite near centre
    assert (out_dir / "_overview.png").exists()
    assert (out_dir / "_trail.png").exists()
    assert (out_dir / "_report.json").exists()


def test_guided_roi_constrains_detection(tmp_path):
    """A spurious blob outside all ROIs must never be picked up."""
    frames_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    truth = make_transit_frames(frames_dir, n_frames=12, wobble=0.8,
                                flash_blob_at=(280.0, 200.0), dtype=np.uint16,
                                seed=5)
    frames = sorted(frames_dir.glob("*.tif"))
    rois = _rois_from_truth(truth)

    report = run_guided(frames, rois, out_dir, GuidedOptions(box_size=48))

    # every detection stays inside its ROI: no candidate near the flash blob
    for det in report.detections:
        assert not (abs(det.x - 280.0) < 5 and abs(det.y - 200.0) < 5)
    crop = load_frame(out_dir / "frame_005.tiff")
    assert crop.dtype == np.uint16
    assert crop.shape == (48, 48)
    for res in report.results:
        tx, ty = truth[res.index]
        assert abs(res.position[0] - tx) <= TOLERANCE_PX
        assert abs(res.position[1] - ty) <= TOLERANCE_PX


def test_guided_falls_back_to_roi_centre(tmp_path):
    """A single frame has an identical global 'background', so no blob is
    detectable and no signal cluster exists; the ROI centre must then be
    used as the satellite position."""
    frames_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    truth = make_transit_frames(frames_dir, n_frames=1, seed=1)
    frames = sorted(frames_dir.glob("*.tif"))
    roi = Roi(x=10, y=20, w=50, h=40)

    report = run_guided(frames, {0: roi}, out_dir, GuidedOptions(box_size=32))

    assert report.n_written == 1
    res = report.results[0]
    assert res.position_source == "roi-centre"
    assert res.detection is None
    assert res.position == roi.center
    assert load_frame(out_dir / "frame_000.tiff").shape == (32, 32)
    assert any("ROI centre" in w for w in report.warnings)


def test_guided_consolidates_off_line_frames(tmp_path):
    """Frames whose ROI is far off the satellite path (no signal at all) are
    consolidated onto the fitted straight-line trajectory."""
    frames_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    truth = make_transit_frames(frames_dir, n_frames=14, seed=4)
    frames = sorted(frames_dir.glob("*.tif"))
    rois = {}
    for i, (tx, ty) in enumerate(truth):
        if i in (2, 7, 11):  # simulate badly drawn boxes: ~80 px off
            rois[i] = Roi(x=round(tx - 80 - 30), y=round(ty - 30), w=60, h=60)
        else:
            rois[i] = Roi(x=round(tx - 30), y=round(ty - 30), w=60, h=60)

    report = run_guided(frames, rois, out_dir, GuidedOptions(box_size=64))

    assert report.n_written == 14
    by_src = {}
    for res in report.results:
        by_src.setdefault(res.position_source, []).append(res.index)
    assert set(by_src.get("model", [])) == {2, 7, 11}
    for res in report.results:
        tx, ty = truth[res.index]
        assert abs(res.position[0] - tx) <= TOLERANCE_PX
        assert abs(res.position[1] - ty) <= TOLERANCE_PX


def test_guided_requires_roi_for_every_frame(tmp_path):
    frames_dir = tmp_path / "in"
    truth = make_transit_frames(frames_dir, n_frames=4, seed=2)
    frames = sorted(frames_dir.glob("*.tif"))
    with pytest.raises(GuidedError, match="bounding box"):
        run_guided(frames, {0: Roi(0, 0, 50, 50)}, tmp_path / "out",
                   GuidedOptions())


def test_guided_requires_frames(tmp_path):
    with pytest.raises(GuidedError, match="no input frames"):
        run_guided([], {}, tmp_path / "out", GuidedOptions())


def test_refinement_recovers_offset_roi_centres(tmp_path):
    """With blob detection disabled and deliberately off-centre ROIs, the
    template-based sub-pixel refinement must still recover the true
    satellite positions (the 'similar object across frames' property)."""
    frames_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    truth = make_transit_frames(frames_dir, n_frames=14, wobble=1.0, seed=9)
    frames = sorted(frames_dir.glob("*.tif"))
    # ROIs centred ~(6, -5) px away from the satellite, detection disabled
    rois = {i: Roi(x=round(tx + 6 - 30), y=round(ty - 5 - 30), w=60, h=60)
            for i, (tx, ty) in enumerate(truth)}
    opts = GuidedOptions(box_size=64, snr_threshold=1e9)  # never detect

    report = run_guided(frames, rois, out_dir, opts)

    assert report.n_written == 14
    for res in report.results:
        tx, ty = truth[res.index]
        assert res.position_source == "refined"
        assert abs(res.position[0] - tx) <= TOLERANCE_PX
        assert abs(res.position[1] - ty) <= TOLERANCE_PX


def test_subpixel_crop_lands_on_centre(tmp_path):
    """A fractional satellite position must land exactly on the crop centre."""
    from sattransit.image_io import crop_box_subpixel
    img = np.zeros((201, 201), dtype=np.float32)
    img[100, 100] = 1.0  # single bright pixel at (100, 100)
    crop = crop_box_subpixel(img, 100.5, 100.25, 128)
    assert crop.shape == (128, 128)
    yy, xx = np.mgrid[0:128, 0:128]
    w = np.maximum(crop, 0)
    cx = float((w * xx).sum() / w.sum())
    cy = float((w * yy).sum() / w.sum())
    assert cx == pytest.approx(63.5 - 0.5, abs=0.05)   # 100 - 100.5 + 63.5
    assert cy == pytest.approx(63.5 - 0.25, abs=0.05)  # 100 - 100.25 + 63.5
